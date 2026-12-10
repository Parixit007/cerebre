"""Cerebre trainer (pretraining and SFT). Resumes automatically from runs/<run_name>/ckpt_last.pt.

    .venv/bin/python scripts/train.py configs/model_p7.yaml configs/train_sft.yaml

GPU / Apple-silicon trainer; pretraining of the 700M model runs on TPU (scripts/train_tpu.py).

Ctrl-C saves a checkpoint and exits cleanly; run the same command again to resume.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.78")  # ~10 GB hard cap (16 GB Mac)
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.70")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import contextlib
import copy
import json
import math
import random
import signal
import time

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

from cerebre.config import config_from_dict, load_config
from cerebre.diffusion import corrupt, diffusion_loss, fixed_grid_t, sample_t
from cerebre.diffusion.sampler import SampleConfig, generate
from cerebre.model import CerebreDenoiser
from cerebre.tokenizer import CerebreTokenizer
from cerebre.train import monitor
from cerebre.train.thermal import DieTemperature
from cerebre.train.checkpoint import atomic_save, load, save_weights_fp16
from cerebre.train.data import PretrainStream, SFTData

STOP = False


def _on_signal(signum, frame):
    global STOP
    STOP = True
    print(f"\n[signal {signum}] finishing current step, saving checkpoint...", flush=True)


def lr_at(step: int, tc) -> float:
    """Warmup-Stable-Decay: linear warmup, constant, linear decay over the final decay_frac."""
    if step < tc.warmup_steps:
        return tc.lr * (step + 1) / tc.warmup_steps
    decay_start = int(tc.total_steps * (1 - tc.decay_frac))
    if step < decay_start:
        return tc.lr
    frac = min(1.0, (step - decay_start) / max(1, tc.total_steps - decay_start))
    return tc.lr * (1 - frac * (1 - tc.min_lr_ratio))


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class DutyCycle:
    """Keeps the fanless laptop cool:
    * caps GPU busy time to gpu_duty of wall time (pause after every micro-batch);
    * rests rest_minutes after every work_minutes;
    * thermal guard: if the hottest die sensor reaches temp_pause_c, wait until it is <= temp_resume_c.
    """

    def __init__(self, tc, log):
        self.duty, self.work, self.rest = tc.gpu_duty, tc.work_minutes * 60, tc.rest_minutes * 60
        self.pause_c, self.resume_c = tc.temp_pause_c, tc.temp_resume_c
        self.log = log
        self.work_start = time.time()
        self.busy = 0.0
        self.rested = 0.0
        self.sensor = DieTemperature()
        self.last_temp = None
        if not self.sensor.ok:
            log({"event": "warning", "msg": "die temperature sensors unavailable; thermal guard disabled"})

    def temp(self):
        if self.sensor.ok:
            self.last_temp = self.sensor.read()
        return self.last_temp

    def after_busy(self, busy_seconds: float):
        self.busy += busy_seconds
        t = self.temp()  # read right after GPU work: this is the peak, not the cooled-down value
        self.peak_temp = max(getattr(self, "peak_temp", 0.0), t or 0.0)
        if 0 < self.duty < 1:
            pause = busy_seconds * (1 - self.duty) / self.duty
            time.sleep(pause)
            self.rested += pause
        if t is not None and t >= self.pause_c:
            start = time.time()
            self.log({"event": "thermal_pause", "die_c": round(t, 1)})
            while not STOP:
                time.sleep(5.0)
                t = self.temp()
                if t is None or t <= self.resume_c:
                    break
            waited = time.time() - start
            self.rested += waited
            self.log({"event": "thermal_resume", "die_c": round(t or 0, 1), "waited_s": round(waited)})

    def maybe_rest(self, on_rest=None):
        if self.rest <= 0 or time.time() - self.work_start < self.work:
            return
        if on_rest:
            on_rest()
        self.log({"event": "rest", "seconds": self.rest, "die_c": round(self.temp() or 0, 1), **monitor.snapshot()})
        end = time.time() + self.rest
        while time.time() < end and not STOP:
            time.sleep(1.0)
        self.rested += self.rest
        self.work_start = time.time()


def to_dev(batch, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}


def forward_loss(model, batch, t, gen, cfg, ac):
    xt, mk = corrupt(batch["x0"], t, batch["maskable"], gen)
    with ac:
        logits = model(xt, key_padding=batch["key_padding"])
    return diffusion_loss(logits, batch["x0"], mk, t, batch["n_maskable"], batch["token_weight"],
                          cfg.diffusion.loss_weighting)


@torch.no_grad()
def evaluate(model, batches, cfg, dev, ac):
    model.eval()
    g = torch.Generator().manual_seed(4321)
    tot, ce, acc = 0.0, 0.0, 0.0
    for b in batches:
        b = to_dev(b, dev)
        B = b["x0"].shape[0]
        t = fixed_grid_t(B, cfg.diffusion.t_eps, dev)
        loss, st = forward_loss(model, b, t, g, cfg, ac)
        tot += loss.item()
        ce += st["masked_ce"].item()
        acc += st["masked_acc"].item()
    model.train()
    n = len(batches)
    return {"nelbo": tot / n, "masked_ce": ce / n, "masked_acc": acc / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--max-steps-this-run", type=int, default=0, help="stop after N steps (smoke tests)")
    ap.add_argument("--max-hours", type=float, default=0.0, help="save and exit after this long (Kaggle 12 h limit)")
    args = ap.parse_args()
    t_start = time.time()
    cfg = load_config(*args.configs)
    tc = cfg.train
    # ---- devices / distributed (torchrun sets WORLD_SIZE, RANK, LOCAL_RANK) ----
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    forced = os.environ.get("CEREBRE_DEVICE")  # e.g. "cpu" to test the multi-process path on a Mac
    if forced:
        dev = torch.device(forced)
    elif torch.cuda.is_available():
        dev = torch.device("cuda", local_rank)
        torch.cuda.set_device(dev)
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")
    ddp = world > 1
    if ddp:
        dist.init_process_group(backend="nccl" if dev.type == "cuda" else "gloo")
    main_proc = rank == 0

    run_dir = Path(tc.out_dir, tc.run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "ckpt_last.pt"
    log_f = open(run_dir / "log.jsonl", "a") if main_proc else None

    def log(d):
        if not main_proc:
            return
        d = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **d}
        log_f.write(json.dumps(d) + "\n")
        log_f.flush()
        print(json.dumps(d), flush=True)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    seed_everything(tc.seed + rank)

    tok = CerebreTokenizer(tc.tokenizer)
    assert tok.vocab_size == cfg.model.vocab_size, (tok.vocab_size, cfg.model.vocab_size)
    model = CerebreDenoiser(cfg.model).to(dev)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tc.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=tc.lr, betas=(tc.beta1, tc.beta2), fused=dev.type in ("mps", "cuda"))
    ema = [p.detach().clone() for p in model.parameters()]

    if tc.stage == "pretrain":
        data = PretrainStream(tc.data_dir, "train", tc.data_mix, tc.micro_batch, tc.seq_len, tc.seed + 1000 * rank,
                              cfg.diffusion.random_length_prob)
        val_batches = PretrainStream(tc.data_dir, "val", tc.data_mix, tc.micro_batch, tc.seq_len,
                                     tc.seed).fixed_batches(tc.eval_batches)
    else:
        data = SFTData(tc.sft_train, tok, tc.seq_len, tc.tokens_per_micro, tc.seed + 1000 * rank,
                       eos_fill_weight=cfg.diffusion.eos_fill_weight,
                       prompt_drop_prob=cfg.diffusion.prompt_drop_prob)
        val_batches = SFTData(tc.sft_val, tok, tc.seq_len, tc.tokens_per_micro, tc.seed,
                              eos_fill_weight=cfg.diffusion.eos_fill_weight,
                              prompt_drop_prob=0.0).fixed_batches(tc.eval_batches)
        log({"event": "sft_data", "train_examples": data.n, "dropped_too_long": data.dropped,
             "buckets": {k: len(v) for k, v in data.buckets.items()}})

    step, tokens_seen, best_val, bad_evals = 0, 0, float("inf"), 0
    gen = torch.Generator().manual_seed(tc.seed + 1000 * rank)
    if ckpt_path.exists():
        ck = load(ckpt_path)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        saved_ema = ck["ema"] if "ema" in ck else [ck["ema_state"][n] for n, _ in model.named_parameters()]
        for e, s in zip(ema, saved_ema):
            e.copy_(s.to(dev))
        step, tokens_seen, best_val = ck["step"], ck["tokens_seen"], ck["best_val"]
        bad_evals = ck.get("bad_evals", 0)
        if ddp:  # each rank draws its own stream; reseed deterministically from (seed, rank, step)
            data.rng = np.random.default_rng([tc.seed, rank, step])
            gen.manual_seed(tc.seed + 1000 * rank + step)
        else:
            data.load_state_dict(ck["data"])
            gen.set_state(ck["gen_state"])
            torch.set_rng_state(ck["torch_rng"])
        log({"event": "resumed", "step": step, "tokens_seen": tokens_seen, "world_size": world})
    elif tc.init_from:
        ck = load(tc.init_from)
        src = ck.get("ema_state") or ck["model"]
        model.load_state_dict({k: v.float() for k, v in src.items()})
        for e, p in zip(ema, model.parameters()):
            e.copy_(p.detach())
        log({"event": "init_from", "path": tc.init_from})
    else:
        if main_proc:
            (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
        log({"event": "start", "params_M": round(model.num_params() / 1e6, 2), "config_hash": cfg.hash(),
             "device": str(dev), "world_size": world, "torch": torch.__version__})

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(tc.precision)
    ac = torch.autocast(dev.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None)
    # fp16 (T4 GPUs have no bf16) needs loss scaling; bf16/fp32 do not.
    scaler = torch.amp.GradScaler(dev.type, enabled=(tc.precision == "fp16" and dev.type == "cuda"))
    if ckpt_path.exists() and "scaler" in ck and scaler.is_enabled():
        scaler.load_state_dict(ck["scaler"])
    params = list(model.parameters())
    if tc.compile == "blocks":  # one compiled graph shared by all blocks: fast to compile, fuses norms/RoPE/SwiGLU
        torch._dynamo.config.cache_size_limit = 32  # eval/sampling shapes add a few graphs
        for blk in model.blocks:
            blk.compile()
    ddp_model = DDP(model, device_ids=[local_rank] if dev.type == "cuda" else None) if ddp else model
    train_model = torch.compile(ddp_model) if tc.compile in (True, "model") else ddp_model

    def ema_state():
        return {k: e for (k, _), e in zip(model.named_parameters(), ema)}

    def save_ckpt():
        if not main_proc:
            return
        atomic_save({
            "model": model.state_dict(), "opt": opt.state_dict(),
            "ema_state": {k: v.cpu() for k, v in ema_state().items()},
            "step": step, "tokens_seen": tokens_seen, "best_val": best_val, "bad_evals": bad_evals,
            "data": data.state_dict(), "gen_state": gen.get_state(), "torch_rng": torch.get_rng_state(),
            "scaler": scaler.state_dict(), "config": cfg.to_dict(),
        }, ckpt_path)
        log({"event": "checkpoint", "step": step})

    def with_ema(fn):
        backup = [p.detach().clone() for p in params]
        for p, e in zip(params, ema):
            p.data.copy_(e)
        try:
            return fn()
        finally:
            for p, b in zip(params, backup):
                p.data.copy_(b)

    def samples():
        model.eval()
        out = []
        for i, prompt in enumerate(tc.sample_prompts):
            if tc.stage == "pretrain":
                ctx, n = tok.encode(prompt), 64
            else:
                ctx, n = tok.encode_context([{"role": "user", "text": prompt}], 300), 128
            ids = generate(model, ctx, SampleConfig(gen_len=n, steps=n // 2, seed=i), dev)
            out.append({"prompt": prompt, "output": tok.decode(ids)})
        model.train()
        return out

    duty = DutyCycle(tc, log)
    model.train()
    last_ckpt = time.time()
    run_start_step = step
    t_window, tok_window, busy_window = time.time(), 0, 0.0
    def should_stop() -> bool:
        """All ranks must agree, or the next gradient all-reduce deadlocks."""
        # A file named STOP in the run folder also ends the run cleanly (a remote Windows machine has no Ctrl-C).
        stop = (STOP or (args.max_hours > 0 and time.time() - t_start > args.max_hours * 3600)
                or (run_dir / "STOP").exists())
        if ddp:
            flag = torch.tensor([1.0 if stop else 0.0], device=dev)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            stop = flag.item() > 0
        return stop

    while step < tc.total_steps and not should_stop():
        lr = lr_at(step, tc)
        for gp in opt.param_groups:
            gp["lr"] = lr
        loss_sum, ce_sum, acc_sum = 0.0, torch.zeros((), device=dev), torch.zeros((), device=dev)
        for micro in range(tc.grad_accum):
            if STOP and not ddp:
                break
            t0 = time.time()
            b = to_dev(data.next(), dev)
            B = b["x0"].shape[0]
            t = sample_t(B, cfg.diffusion.t_eps, dev, gen)
            last_micro = micro == tc.grad_accum - 1
            sync_ctx = ddp_model.no_sync() if (ddp and not last_micro) else contextlib.nullcontext()
            with sync_ctx:  # all-reduce gradients only once per optimizer step
                loss, st = forward_loss(train_model, b, t, gen, cfg, ac)
                scaler.scale(loss / tc.grad_accum).backward()
            ce_sum += st["masked_ce"].detach()
            acc_sum += st["masked_acc"].detach()
            loss_sum += loss.item()  # also synchronizes, so busy time below is real GPU time
            n_tok = int(b["key_padding"].sum()) if b["key_padding"] is not None else b["x0"].numel()
            tokens_seen += n_tok * world
            tok_window += b["x0"].numel() * world
            busy = time.time() - t0
            busy_window += busy
            duty.after_busy(busy)
        if STOP and not ddp:  # interrupted mid-accumulation: drop the partial gradient, save and exit
            opt.zero_grad(set_to_none=True)
            break
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(params, tc.grad_clip).item()
        if not math.isfinite(gnorm):
            log({"event": "nonfinite_grad", "step": step, "scale": scaler.get_scale() if scaler.is_enabled() else None})
            if scaler.is_enabled():
                scaler.update()  # lowers the loss scale; the step is skipped
            opt.zero_grad(set_to_none=True)
            continue
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        torch._foreach_lerp_(ema, [p.detach() for p in params], 1 - tc.ema_decay)
        step += 1

        if step % tc.log_every == 0 and main_proc:
            wall = time.time() - t_window
            log({"step": step, "loss": round(loss_sum / tc.grad_accum, 4),
                 "masked_ce": round(ce_sum.item() / tc.grad_accum, 4),
                 "masked_acc": round(acc_sum.item() / tc.grad_accum, 4),
                 "lr": round(lr, 7), "grad_norm": round(gnorm, 3), "tokens_seen": tokens_seen,
                 "tok_s_wall": round(tok_window / wall), "tok_s_busy": round(tok_window / max(busy_window, 1e-6)),
                 "die_c_peak": round(getattr(duty, "peak_temp", 0.0), 1), **monitor.snapshot()})
            duty.peak_temp = 0.0
            t_window, tok_window, busy_window = time.time(), 0, 0.0
        if step % tc.eval_every == 0 and main_proc:
            raw = evaluate(model, val_batches, cfg, dev, ac)
            ev = with_ema(lambda: evaluate(model, val_batches, cfg, dev, ac))
            improved = ev["nelbo"] < best_val
            if improved:
                best_val, bad_evals = ev["nelbo"], 0
                save_weights_fp16(ema_state(), run_dir / "best_ema_fp16.pt", {"step": step, "val": ev, "config": cfg.to_dict()})
            else:
                bad_evals += 1
            log({"event": "eval", "step": step, "val_raw": raw, "val_ema": ev, "best": best_val,
                 "bits_per_token_ema": round(ev["nelbo"] / math.log(2), 4)})
            if tc.early_stop_patience and bad_evals >= tc.early_stop_patience:
                log({"event": "early_stop", "step": step})
                _on_signal("early_stop", None)  # picked up by should_stop() on every rank
        if tc.sample_prompts and step % tc.sample_every == 0 and main_proc:
            s = with_ema(samples)
            with open(run_dir / "samples.jsonl", "a") as f:
                f.write(json.dumps({"step": step, "samples": s}) + "\n")
            log({"event": "samples", "step": step, "first": s[0]})
        if step % tc.snapshot_every_steps == 0 and main_proc:
            save_weights_fp16(ema_state(), run_dir / f"ema_step{step:06d}_fp16.pt", {"step": step, "config": cfg.to_dict()})
        if time.time() - last_ckpt > tc.ckpt_every_minutes * 60:
            save_ckpt()
            last_ckpt = time.time()
        if args.max_steps_this_run and step - run_start_step >= args.max_steps_this_run:
            break
        duty.maybe_rest(on_rest=torch.mps.empty_cache if dev.type == "mps" else None)

    save_ckpt()
    if main_proc:
        save_weights_fp16(ema_state(), run_dir / "last_ema_fp16.pt", {"step": step, "config": cfg.to_dict()})
    log({"event": "stopped", "step": step, "tokens_seen": tokens_seen, "hours": round((time.time() - t_start) / 3600, 2)})
    if main_proc and (run_dir / "STOP").exists():
        (run_dir / "STOP").unlink()  # consumed: the next start runs normally
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
