"""Bidirectional Transformer denoiser for masked diffusion.

Differences from a GPT decoder:
  * no causal mask: every position attends to every non-PAD position;
  * the model predicts the clean token at MASK positions given the whole noisy sequence;
  * no timestep input: for absorbing-state diffusion the optimal denoiser does not depend on t
    (Ou et al. 2024, "RADD"); the mask ratio is visible in the input itself.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..config import ModelConfig
from ..special_tokens import NEVER_PREDICT_IDS


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


def rope_tables(seq_len: int, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    pos = torch.arange(seq_len).float()
    freqs = torch.outer(pos, inv)  # (S, Dh/2)
    emb = torch.cat([freqs, freqs], dim=-1)  # (S, Dh)
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, S, Dh); cos/sin: (S, Dh)
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos.to(x.dtype) + rotated * sin.to(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout
        self.qk_norm = cfg.qk_norm
        if cfg.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, cfg.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, cfg.norm_eps)

    def forward(self, x, cos, sin, attn_mask):
        B, S, D = x.shape
        q, k, v = self.qkv(x).view(B, S, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        return self.out(y.transpose(1, 2).reshape(B, S, D))


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        h = cfg.ffn_hidden
        self.gate_up = nn.Linear(cfg.d_model, 2 * h, bias=False)
        self.down = nn.Linear(h, cfg.d_model, bias=False)

    def forward(self, x):
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, attn_mask):
        x = x + self.drop(self.attn(self.norm1(x), cos, sin, attn_mask))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class CerebreDenoiser(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.cfg = cfg
        self.static_mask = False  # set True by scripts/train_tpu.py
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        cos, sin = rope_tables(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        bias = torch.zeros(cfg.vocab_size)
        bias[NEVER_PREDICT_IDS] = float("-inf")
        self.register_buffer("logit_bias", bias, persistent=False)
        self._init_weights()

    def _init_weights(self):
        std = 0.02
        resid_std = std / math.sqrt(2 * self.cfg.n_layers)
        for name, p in self.named_parameters():
            if p.dim() < 2:
                continue
            if name.endswith("attn.out.weight") or name.endswith("ffn.down.weight"):
                nn.init.normal_(p, 0.0, resid_std)
            else:
                nn.init.normal_(p, 0.0, std)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def hidden(self, input_ids: torch.Tensor, key_padding: torch.Tensor | None = None) -> torch.Tensor:
        """input_ids: (B, S). key_padding: (B, S) bool, True = real token (attendable)."""
        B, S = input_ids.shape
        attn_mask = None
        # static_mask (TPU): always apply the given mask. Checking key_padding.all() would force a device->host
        # sync every step on XLA, and switching between mask / no mask would compile two graphs.
        if key_padding is not None and (self.static_mask or not bool(key_padding.all())):
            attn_mask = key_padding[:, None, None, :]  # (B,1,1,S) broadcast over heads and queries
        cos, sin = self.rope_cos[:S], self.rope_sin[:S]
        x = self.embed(input_ids)
        for blk in self.blocks:
            if self.cfg.gradient_checkpointing and self.training:
                x = checkpoint(blk, x, cos, sin, attn_mask, use_reentrant=False)
            else:
                x = blk(x, cos, sin, attn_mask)
        return self.norm_f(x)

    def logits_from_hidden(self, h: torch.Tensor) -> torch.Tensor:
        """Output head tied to the input embedding. Logits are returned in fp32 for a stable softmax;
        the matmul itself runs in fp32 (head_fp32) or in the autocast dtype (faster on tensor cores)."""
        if self.cfg.head_fp32:
            with torch.autocast(device_type=h.device.type, enabled=False):
                logits = h.float() @ self.embed.weight.float().t()
        else:
            logits = (h @ self.embed.weight.t()).float()
        return logits + self.logit_bias

    def forward(self, input_ids, key_padding=None, positions: slice | None = None):
        """Returns fp32 logits (B, S, V), or (B, len(positions), V) for a static slice.

        Logits are computed for every position (static shapes). Data-dependent shapes such as
        h[mask] make the MPS backend compile and cache a new graph per shape, which leaks memory.
        """
        h = self.hidden(input_ids, key_padding)
        if positions is not None:
            h = h[:, positions]
        return self.logits_from_hidden(h)
