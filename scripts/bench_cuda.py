"""CUDA training-speed benchmark (used on Kaggle T4s): which speed-ups actually help?

    python scripts/bench_cuda.py --variant base          # one variant, prints one JSON line
    python scripts/bench_cuda.py --all                   # every variant, each in a fresh process

Measures a realistic micro-batch (forward + backward, fp16 autocast + GradScaler, optimizer step
every --accum micro-batches) on one GPU with the P2 model, after warm-up/compilation.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VARIANTS = {  # name -> (head_fp32, compile mode)
    "base": (True, None),
    "head16": (False, None),
    "head16_compile_model": (False, "model"),
    "head16_compile_blocks": (False, "blocks"),
}


def bench(name: str, micro: int, accum: int, iters: int, data_dir: str | None) -> dict:
    import torch
    from cerebre.config import load_config
    from cerebre.diffusion.forward import corrupt, sample_t
    from cerebre.diffusion.loss import diffusion_loss
    from cerebre.model.transformer import CerebreDenoiser

    head_fp32, mode = VARIANTS[name]
    cfg = load_config(str(ROOT / "configs/model_p2.yaml"))
    cfg.model.head_fp32 = head_fp32
    torch.manual_seed(0)
    dev = torch.device("cuda")
    model = CerebreDenoiser(cfg.model).to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    fwd = model
    t_compile = time.time()
    if mode == "model":
        fwd = torch.compile(model)
    elif mode == "blocks":
        for blk in model.blocks:
            blk.compile()
    gen = torch.Generator().manual_seed(0)
    S, V = 512, cfg.model.vocab_size

    stream = None
    if data_dir:
        from cerebre.train.data import PretrainStream
        stream = PretrainStream(data_dir, "train", {"fineweb_edu": 0.62, "enwiki": 0.32, "simplewiki": 0.06},
                                micro, S, seed=0)

    def micro_step(i):
        x0 = stream.next()["x0"] if stream else torch.randint(8, V, (micro, S), generator=gen)
        x0 = x0.to(dev)
        maskable = torch.ones_like(x0, dtype=torch.bool)
        t = sample_t(micro, 1e-3, dev, gen)
        xt, mk = corrupt(x0, t, maskable, gen)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = fwd(xt)
        loss, _ = diffusion_loss(logits, x0, mk, t, torch.full((micro,), S, device=dev))
        scaler.scale(loss / accum).backward()
        if (i + 1) % accum == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        return loss

    first = float(micro_step(0))  # includes compilation
    torch.cuda.synchronize()
    warm_s = time.time() - t_compile
    for i in range(1, accum):
        micro_step(i)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for i in range(iters):
        micro_step(i)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / iters
    out = {"variant": name, "data": bool(stream), "micro": micro, "ms_per_micro": round(dt * 1000, 1),
           "tok_s_per_gpu": round(micro * S / dt), "first_loss": round(first, 4),
           "warmup_compile_s": round(warm_s, 1), "peak_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
    if stream:  # data loading alone
        t0 = time.time()
        for _ in range(50):
            stream.next()
        out["data_ms_per_micro"] = round((time.time() - t0) / 50 * 1000, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--micro", type=int, default=16)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--data-dir", default=None, help="real token folders (comma-separated) to time data loading")
    a = ap.parse_args()
    if a.all:
        for k, name in enumerate(VARIANTS, 1):
            print(f"[{k}/{len(VARIANTS)}] {name} ...", flush=True)
            cmd = [sys.executable, __file__, "--variant", name, "--micro", str(a.micro), "--accum", str(a.accum),
                   "--iters", str(a.iters)]
            if a.data_dir and name == "base":
                cmd += ["--data-dir", a.data_dir]
            subprocess.run(cmd, check=False)
        return
    import torch
    print(json.dumps({"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                      **bench(a.variant, a.micro, a.accum, a.iters, a.data_dir)}), flush=True)


if __name__ == "__main__":
    main()
