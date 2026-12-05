"""Atomic checkpointing: write to a temp file, then rename (a crash never corrupts the last good file)."""
from __future__ import annotations

import os
from pathlib import Path

import torch


def atomic_save(obj, path: str | Path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_weights_fp16(state: dict, path: str | Path, meta: dict):
    """Compact inference-only weights (~200 MB for the 100M model)."""
    atomic_save({"model": {k: v.detach().to("cpu", torch.float16) for k, v in state.items()}, "meta": meta}, path)


def load(path: str | Path):
    return torch.load(path, map_location="cpu", weights_only=False)
