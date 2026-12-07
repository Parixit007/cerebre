"""GPU test for a training laptop: does the model fit, how fast does it train, does it generate sensibly?

    .venv\\Scripts\\python.exe scripts\\laptop\\gpu_test.py --weights runs\\pretrain_kaggle\\ema_step020944_fp16.pt

1. Loads the checkpoint on the GPU and writes two short continuations (sanity check of weights + sampler on CUDA).
2. Trains for a few steps at several micro-batch sizes, with and without gradient checkpointing, and reports
   tokens/second, peak GPU memory and GPU temperature (random tokens: this measures speed, not learning).
Prints one JSON line per configuration so results are easy to compare.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch


def gpu_temp() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return None


def generation_test(weights: str):
    from cerebre.diffusion.sampler import SampleConfig, generate
    from cerebre.inference import load_model
    from cerebre.tokenizer import CerebreTokenizer
    model, _, meta = load_model(ROOT / weights, "cuda")
    tok = CerebreTokenizer(ROOT / "data/tokenizer/tokenizer.json")
    sc = SampleConfig(gen_len=64, steps=64, block_len=32, temperature=0.6, top_p=0.9, repetition_penalty=1.2, seed=1)
    for prompt in ["Isaac Newton was", "Refraction is the bending of"]:
        torch.cuda.synchronize(); t0 = time.time()
        ids = generate(model, tok.encode(prompt), sc)
        torch.cuda.synchronize(); dt = time.time() - t0
        print(json.dumps({"test": "generate", "step": meta.get("step"), "seconds": round(dt, 2),
                          "text": prompt + tok.decode(ids)}), flush=True)
    del model
    torch.cuda.empty_cache()


def train_bench(micro: int, ckpt: bool, steps: int, accum: int, precision: str) -> dict:
    from cerebre.config import load_config
    from cerebre.diffusion.forward import corrupt, sample_t
    from cerebre.diffusion.loss import diffusion_loss
    from cerebre.model.transformer import CerebreDenoiser
    cfg = load_config(str(ROOT / "configs/model_p2.yaml"))
    cfg.model.head_fp32 = False
    cfg.model.gradient_checkpointing = ckpt
    dev = torch.device("cuda")
    torch.manual_seed(0)
    model = CerebreDenoiser(cfg.model).to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    gen = torch.Generator().manual_seed(0)
    S, V = 512, cfg.model.vocab_size
    torch.cuda.reset_peak_memory_stats()

    def micro_step(i):
        x0 = torch.randint(8, V, (micro, S), generator=gen).to(dev)
        t = sample_t(micro, 1e-3, dev, gen)
        xt, mk = corrupt(x0, t, torch.ones_like(x0, dtype=torch.bool), gen)
        with torch.autocast("cuda", dtype=dtype):
            logits = model(xt)
        loss, _ = diffusion_loss(logits, x0, mk, t, torch.full((micro,), S, device=dev))
        scaler.scale(loss / accum).backward()
        if (i + 1) % accum == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)

    try:
        for i in range(accum):  # warm-up
            micro_step(i)
        torch.cuda.synchronize(); t0 = time.time()
        for i in range(steps * accum):
            micro_step(i)
        torch.cuda.synchronize(); dt = time.time() - t0
        n = steps * accum * micro * S
        return {"micro": micro, "grad_ckpt": ckpt, "precision": precision, "tok_s": round(n / dt),
                "peak_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2), "gpu_temp_C": gpu_temp()}
    except torch.OutOfMemoryError:
        return {"micro": micro, "grad_ckpt": ckpt, "precision": precision, "result": "out of memory"}
    finally:
        del model, opt
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/pretrain_kaggle/ema_step020944_fp16.pt")
    ap.add_argument("--steps", type=int, default=3, help="optimizer steps per configuration (after warm-up)")
    ap.add_argument("--accum", type=int, default=4)
    args = ap.parse_args()
    p = torch.cuda.get_device_properties(0)
    print(json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": p.name,
                      "memory_GB": round(p.total_memory / 1e9, 2), "bf16": torch.cuda.is_bf16_supported(),
                      "gpu_temp_C": gpu_temp()}), flush=True)
    generation_test(args.weights)
    for micro, ckpt in [(2, False), (4, False), (8, False), (4, True), (8, True), (16, True)]:
        print(json.dumps(train_bench(micro, ckpt, args.steps, args.accum, "bf16")), flush=True)


if __name__ == "__main__":
    main()
