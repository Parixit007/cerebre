"""Load a trained Cerebre model and chat with it (shared by the CLI and the evaluation script)."""
from __future__ import annotations

import time
from pathlib import Path

import torch

from .config import config_from_dict
from .diffusion.sampler import SampleConfig, generate
from .model import CerebreDenoiser
from .special_tokens import MASK_ID
from .tokenizer import CerebreTokenizer
from .train.checkpoint import load


def load_model(path: str | Path, device: str | None = None, weights: str = "ema"):
    """weights: "ema" (smoothed, best once training is underway) or "raw" (better very early on).
    fp16 snapshot files only contain EMA weights."""
    ck = load(path)
    meta = ck.get("meta", {})
    cfg = config_from_dict(meta.get("config") or ck["config"])
    if "meta" in ck:
        state = ck["model"]
    else:
        state = ck["model"] if weights == "raw" else (ck.get("ema_state") or ck["model"])
        meta = {"step": ck.get("step"), "tokens_seen": ck.get("tokens_seen"), "config": ck.get("config")}
    dev = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    model = CerebreDenoiser(cfg.model)
    model.load_state_dict({k: v.float() for k, v in state.items()})
    model.to(dev).eval()
    return model, cfg, meta


class Chat:
    def __init__(self, model, tok: CerebreTokenizer, sample_cfg: SampleConfig, max_context: int = 320):
        self.model, self.tok, self.cfg = model, tok, sample_cfg
        self.max_context = max_context
        self.history: list[dict] = []

    def reset(self):
        self.history = []

    def render(self, ids: list[int]) -> str:
        """Partially denoised canvas as text, with masked slots shown as '░'.
        Consecutive unmasked tokens are decoded together so multi-byte characters stay intact."""
        out, run = [], []
        for i in ids:
            if i == MASK_ID:
                if run:
                    out.append(self.tok.decode(run))
                    run = []
                out.append("░")
            else:
                run.append(i)
        if run:
            out.append(self.tok.decode(run))
        return "".join(out)

    def reply(self, user_text: str, trace: list | None = None) -> tuple[str, float]:
        self.history.append({"role": "user", "text": user_text})
        budget = min(self.max_context, self.model.cfg.max_seq_len - self.cfg.gen_len)
        ctx = self.tok.encode_context(self.history, budget)
        t0 = time.time()
        ids = generate(self.model, ctx, self.cfg, trace=trace)
        if self.model.embed.weight.device.type == "mps":
            torch.mps.synchronize()
        dt = time.time() - t0
        text = self.tok.decode(ids).strip()
        self.history.append({"role": "assistant", "text": text})
        return text, dt
