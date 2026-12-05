"""Masked-diffusion training objective (MDLM / LLaDA).

NELBO (continuous time, linear schedule alpha_t = 1 - t):
    L = E_t E_{x_t} [ (1/t) * (1/L) * sum_i 1[x_t^i = MASK] * -log p_theta(x_0^i | x_t) ]

L is the number of maskable tokens in the sequence (whole sequence for pretraining,
response length for SFT). With weighting="none" the 1/t factor is dropped
(experimental: lower variance, no longer a likelihood bound).

All tensors are dense (B, S[, V]) so shapes are static on MPS.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def diffusion_loss(
    logits: torch.Tensor,        # (B, S, V)
    x0: torch.Tensor,            # (B, S) clean ids
    is_masked: torch.Tensor,     # (B, S) bool
    t: torch.Tensor,             # (B,)
    n_maskable: torch.Tensor,    # (B,)
    token_weight: torch.Tensor | None = None,  # (B, S), e.g. down-weight EOS fill
    weighting: str = "elbo",
) -> tuple[torch.Tensor, dict]:
    B, S, V = logits.shape
    targets = torch.where(is_masked, x0, torch.full_like(x0, -100))
    ce = F.cross_entropy(logits.reshape(-1, V).float(), targets.reshape(-1), reduction="none",
                         ignore_index=-100).view(B, S)
    w = is_masked.float() / n_maskable.clamp(min=1).float()[:, None]
    if weighting == "elbo":
        w = w / t[:, None]
    elif weighting != "none":
        raise ValueError(weighting)
    if token_weight is not None:
        w = w * token_weight
    loss = (ce * w).sum() / B
    with torch.no_grad():
        m = is_masked.float()
        n = m.sum().clamp(min=1)
        acc = ((logits.argmax(-1) == x0).float() * m).sum() / n
        stats = {"masked_ce": (ce * m).sum() / n, "masked_acc": acc, "n_masked": m.sum()}
    return loss, stats
