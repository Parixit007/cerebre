"""Phase 1 MPS benchmark: training throughput and peak memory for a model config.

Run each configuration in its own process so memory numbers are clean:
    python scripts/benchmark.py --model configs/model_p2.yaml --precision bf16 --micro-batch 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.78")  # ~10 GB hard cap on a 16 GB Mac
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.70")

import psutil
import torch

from cerebre.config import load_config
from cerebre.diffusion import corrupt, diffusion_loss, sample_t
from cerebre.model import CerebreDenoiser


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--minutes", type=float, default=0.0, help="if >0, run this long and log throughput per minute (thermal curve)")
    args = ap.parse_args()

    cfg = load_config(args.model)
    cfg.model.gradient_checkpointing = args.grad_ckpt
    dev = torch.device("mps")
    torch.manual_seed(0)
    model = CerebreDenoiser(cfg.model).to(dev)
    try:
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
        fused = True
    except Exception:
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        fused = False
    B, S = args.micro_batch, args.seq_len
    g = torch.Generator().manual_seed(0)
    x0 = torch.randint(8, cfg.model.vocab_size, (B, S)).to(dev)
    maskable = torch.ones(B, S, dtype=torch.bool, device=dev)
    nm = torch.full((B,), S, device=dev)
    ac = torch.autocast("mps", dtype=torch.bfloat16, enabled=args.precision == "bf16")
    proc = psutil.Process()
    peak_driver = 0
    peak_rss = 0

    def step():
        nonlocal peak_driver, peak_rss
        t = sample_t(B, 1e-3, dev, g)
        xt, mk = corrupt(x0, t, maskable, g)
        with ac:
            logits = model(xt)
        loss, _ = diffusion_loss(logits, x0, mk, t, nm)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.mps.synchronize()
        peak_driver = max(peak_driver, torch.mps.driver_allocated_memory())
        peak_rss = max(peak_rss, proc.memory_info().rss)
        return loss.item()

    for _ in range(args.warmup):
        loss = step()
    result = {
        "model": Path(args.model).stem, "params_M": round(model.num_params() / 1e6, 2),
        "precision": args.precision, "micro_batch": B, "seq_len": S, "grad_ckpt": args.grad_ckpt,
        "fused_adamw": fused,
    }
    if args.minutes > 0:
        curve = []
        t_end = time.time() + 60 * args.minutes
        while time.time() < t_end:
            t0, n = time.time(), 0
            while time.time() - t0 < 60:
                loss = step()
                n += 1
            curve.append(round(n * B * S / (time.time() - t0)))
            print(json.dumps({"minute": len(curve), "tok_s": curve[-1],
                              "driver_GB": round(torch.mps.driver_allocated_memory() / 1e9, 2)}), flush=True)
        result["tok_s_per_minute"] = curve
    else:
        t0 = time.time()
        for _ in range(args.steps):
            loss = step()
        dt = time.time() - t0
        tok_s = args.steps * B * S / dt
        result.update({
            "tok_s": round(tok_s), "M_tok_per_hour": round(tok_s * 3600 / 1e6, 2),
            "sec_per_step": round(dt / args.steps, 3),
        })
    result.update({
        "loss": round(loss, 3),
        "peak_mps_driver_GB": round(peak_driver / 1e9, 2),
        "peak_rss_GB": round(peak_rss / 1e9, 2),
        "recommended_max_GB": round(torch.mps.recommended_max_memory() / 1e9, 2),
    })
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
