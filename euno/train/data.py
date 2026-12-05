"""Batch sources for pretraining (token stream) and SFT (chat examples).

Shapes are kept to a small fixed set (MPS compiles one graph per shape):
  pretraining: (micro_batch, 512), rare random-length batches use multiples of 64;
  SFT: sequences are bucketed to multiples of 64 tokens, micro-batch = tokens_per_micro // bucket.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..special_tokens import ASSISTANT_ID, BOS_ID, EOS_ID, MASK_ID, NEVER_PREDICT_IDS, PAD_ID


def _never_predict(x: torch.Tensor) -> torch.Tensor:
    return torch.isin(x, torch.tensor(NEVER_PREDICT_IDS))


class Batch(dict):
    """x0, maskable, key_padding (or None), token_weight (or None), n_maskable."""


class PretrainStream:
    def __init__(self, data_dir: str, split: str, mix: dict[str, float], micro_batch: int,
                 seq_len: int, seed: int, random_length_prob: float = 0.0):
        """data_dir may list several folders separated by commas (e.g. data prepared by parallel jobs);
        every `{source}_{split}.bin` found is used, sampled in proportion to its length."""
        dirs = [d for d in str(data_dir).split(",") if d]
        self.arrs, self.part_p, weights = {}, {}, []
        for src, w in mix.items():
            parts = [np.memmap(Path(d, f"{src}_{split}.bin"), dtype=np.uint16, mode="r")
                     for d in dirs if Path(d, f"{src}_{split}.bin").exists()]
            parts = [a for a in parts if len(a) > seq_len + 1]
            if not parts or w <= 0:
                continue
            self.arrs[src] = parts
            sizes = np.array([len(a) for a in parts], dtype=float)
            self.part_p[src] = sizes / sizes.sum()
            weights.append(w)
        if not self.arrs:
            raise FileNotFoundError(f"no token files for split={split} in {data_dir}")
        self.names = list(self.arrs)
        self.p = np.array(weights) / sum(weights)
        self.B, self.S = micro_batch, seq_len
        self.rp = random_length_prob
        self.rng = np.random.default_rng(seed)

    def next(self) -> Batch:
        S = self.S
        if self.rp > 0 and self.rng.random() < self.rp:
            S = int(self.rng.choice(np.arange(64, self.S, 64)))  # LLaDA-style short sequences
        srcs = self.rng.choice(len(self.names), size=self.B, p=self.p)
        rows = []
        for si in srcs:
            name = self.names[si]
            parts = self.arrs[name]
            arr = parts[0] if len(parts) == 1 else parts[int(self.rng.choice(len(parts), p=self.part_p[name]))]
            off = int(self.rng.integers(0, len(arr) - S - 1))
            rows.append(np.asarray(arr[off:off + S], dtype=np.int64))
        x0 = torch.from_numpy(np.stack(rows))
        maskable = ~_never_predict(x0)
        return Batch(x0=x0, maskable=maskable, key_padding=None, token_weight=None,
                     n_maskable=torch.full((self.B,), S))

    def fixed_batches(self, n: int, seed: int = 999) -> list[Batch]:
        """Deterministic validation windows."""
        saved = self.rng
        self.rng = np.random.default_rng(seed)
        rp, self.rp = self.rp, 0.0
        out = [self.next() for _ in range(n)]
        self.rng, self.rp = saved, rp
        return out

    def state_dict(self):
        return {"rng": self.rng.bit_generator.state}

    def load_state_dict(self, d):
        self.rng.bit_generator.state = d["rng"]


def build_sft_example(tok, turns: list[dict], seq_len: int, max_resp: int, canvas_multiple: int):
    """Returns (context_ids, canvas_ids, n_real_resp) or None if it doesn't fit."""
    resp = tok.encode(" " + turns[-1]["text"].strip()) + [EOS_ID]
    if len(resp) > max_resp:
        return None
    canvas_len = min(max_resp, -(-len(resp) // canvas_multiple) * canvas_multiple)
    canvas = resp + [EOS_ID] * (canvas_len - len(resp))
    ctx = tok.encode_context(turns[:-1], seq_len - canvas_len)
    if len(ctx) + canvas_len > seq_len:
        return None
    return ctx, canvas, len(resp)


class SFTData:
    def __init__(self, path: str, tok, seq_len: int, tokens_per_micro: int, seed: int,
                 max_resp: int = 192, canvas_multiple: int = 32, bucket: int = 64,
                 eos_fill_weight: float = 0.3, prompt_drop_prob: float = 0.1):
        self.S, self.bucket = seq_len, bucket
        self.eos_fill_weight, self.prompt_drop_prob = eos_fill_weight, prompt_drop_prob
        self.tokens_per_micro = tokens_per_micro
        self.buckets: dict[int, list] = {}
        self.dropped = 0
        for line in open(path):
            r = json.loads(line)
            ex = build_sft_example(tok, r["turns"], seq_len, max_resp, canvas_multiple)
            if ex is None:
                self.dropped += 1
                continue
            L = len(ex[0]) + len(ex[1])
            b = min(seq_len, -(-L // bucket) * bucket)
            self.buckets.setdefault(b, []).append(ex)
        self.keys = sorted(self.buckets)
        sizes = np.array([len(self.buckets[k]) for k in self.keys], dtype=float)
        self.p = sizes / sizes.sum()
        self.n = int(sizes.sum())
        self.rng = np.random.default_rng(seed)

    def _collate(self, exs, L, rng) -> Batch:
        B = len(exs)
        x0 = torch.full((B, L), PAD_ID, dtype=torch.long)
        maskable = torch.zeros(B, L, dtype=torch.bool)
        kp = torch.zeros(B, L, dtype=torch.bool)
        tw = torch.ones(B, L)
        nm = torch.zeros(B)
        for i, (ctx, canvas, n_real) in enumerate(exs):
            ctx = list(ctx)
            if rng is not None and rng.random() < self.prompt_drop_prob and len(ctx) > 2:
                ctx = [BOS_ID] + [MASK_ID] * (len(ctx) - 2) + [ASSISTANT_ID]  # unconditional (CFG)
            seq = ctx + canvas
            x0[i, :len(seq)] = torch.tensor(seq)
            kp[i, :len(seq)] = True
            c = len(ctx)
            maskable[i, c:len(seq)] = True
            tw[i, c + n_real:len(seq)] = self.eos_fill_weight  # extra EOS fill after the real EOS
            nm[i] = len(canvas)
        return Batch(x0=x0, maskable=maskable, key_padding=kp, token_weight=tw, n_maskable=nm)

    def micro_batch_for(self, L: int) -> int:
        return max(1, self.tokens_per_micro // L)

    def next(self) -> Batch:
        L = self.keys[int(self.rng.choice(len(self.keys), p=self.p))]
        pool = self.buckets[L]
        idx = self.rng.integers(0, len(pool), size=self.micro_batch_for(L))
        return self._collate([pool[i] for i in idx], L, self.rng)

    def fixed_batches(self, n: int, seed: int = 999) -> list[Batch]:
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(n):
            L = self.keys[int(rng.choice(len(self.keys), p=self.p))]
            pool = self.buckets[L]
            idx = rng.integers(0, len(pool), size=self.micro_batch_for(L))
            out.append(self._collate([pool[i] for i in idx], L, None))
        return out

    def state_dict(self):
        return {"rng": self.rng.bit_generator.state}

    def load_state_dict(self, d):
        self.rng.bit_generator.state = d["rng"]
