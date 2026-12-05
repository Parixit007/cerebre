"""Forward (corruption) process of absorbing-state masked diffusion.

q(x_t^i | x_0^i) = alpha_t * delta(x_0^i) + (1 - alpha_t) * delta(MASK),   alpha_t = 1 - t (linear)

so each maskable token is independently replaced by MASK with probability t.
"""
from __future__ import annotations

import torch

from ..special_tokens import MASK_ID


def sample_t(batch: int, eps: float, device, generator: torch.Generator | None = None) -> torch.Tensor:
    """Stratified (low-discrepancy) t in [eps, 1], one per sequence (MDLM variance reduction)."""
    u = torch.rand(1, generator=generator).item()
    t = (u + torch.arange(batch, dtype=torch.float32) / batch) % 1.0
    t = eps + (1.0 - eps) * t
    return t.to(device)


def fixed_grid_t(batch: int, eps: float, device) -> torch.Tensor:
    """Deterministic, evenly spaced t for comparable validation losses."""
    t = (torch.arange(batch, dtype=torch.float32) + 0.5) / batch
    return (eps + (1.0 - eps) * t).to(device)


def corrupt(
    x0: torch.Tensor,
    t: torch.Tensor,
    maskable: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """x0: (B,S) clean ids; t: (B,); maskable: (B,S) bool (False for prompt / PAD).
    Returns (x_t, is_masked)."""
    # Random numbers drawn on CPU so masks are reproducible across devices given a seed.
    r = torch.rand(x0.shape, generator=generator).to(x0.device)
    is_masked = (r < t[:, None]) & maskable
    xt = torch.where(is_masked, torch.full_like(x0, MASK_ID), x0)
    return xt, is_masked
