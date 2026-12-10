"""Cerebre pretraining on TPU with PyTorch/XLA (Kaggle "TPU v5e-8": 8 chips with 16 GB each).

    PJRT_DEVICE=TPU python scripts/train_tpu.py configs/model_p7.yaml configs/train_tpu_p7.yaml override.yaml \
        --tokens-per-step 524288 --max-hours 8.6 [--max-steps-this-run N] [--eval-first]

Same model, loss, learning-rate schedule and checkpoint format as scripts/train.py (the GPU / Apple-silicon
trainer), so a checkpoint can move between the two.

TPU-specific choices:
  * one process per chip; gradients are averaged across chips once per optimizer step;
  * global batch = chips x micro_batch x seq_len x accumulation (--tokens-per-step); one compiled graph per
    micro-batch, run `accumulation` times;
  * every batch has the full (micro_batch, seq_len) shape, because XLA compiles one graph per shape: the rare
    short "random length" sequences are padded and hidden from attention and from the loss;
  * bf16 autocast and no loss scaling (TPUs compute in bf16 natively);
  * gradient checkpointing through torch_xla's own checkpoint (torch's saves no memory under XLA);
  * EMA weights optionally in host RAM on the main process (ema_on_host), which frees chip memory;
  * no host syncs inside a step: values are read back only on logging steps;
  * validation uses fixed windows and masks, so the numbers are comparable across checkpoints;
  * text samples are generated on the CPU from a copy of the EMA weights.

Test on a machine without a TPU (one CPU process standing in for the chips):
    CEREBRE_FAKE_XLA=1 python scripts/train_tpu.py <configs> --tokens-per-step 1024
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import yaml

from cerebre.config import load_config
from cerebre.diffusion import corrupt, diffusion_loss, fixed_grid_t, sample_t
from cerebre.diffusion.sampler import SampleConfig, generate
from cerebre.model import CerebreDenoiser
from cerebre.special_tokens import PAD_ID
from cerebre.tokenizer import CerebreTokenizer
from cerebre.train.checkpoint import atomic_save, load, save_weights_fp16
from cerebre.train.data import PretrainStream

FAKE = os.environ.get("CEREBRE_FAKE_XLA") == "1"
OPT_FLAGS = ("foreach", "fused", "capturable", "differentiable")  # optimizer implementation switches, not hyperparameters


class FakeXM:
    """Single-process stand-in for torch_xla.core.xla_model, for testing on a CPU."""

    @staticmethod
    def xla_device():
        return torch.device("cpu")

    @staticmethod
    def mark_step():
        pass

    @staticmethod
    def reduce_gradients(opt):
        pass

    @staticmethod
    def mesh_reduce(tag, data, reduce_fn):
        return reduce_fn([data])

    @staticmethod
    def rendezvous(tag):
        pass


def xla_modules():
    if FAKE:
        return FakeXM, 0, 1, None
    import torch_xla.core.xla_model as xm
    import torch_xla.debug.metrics as met
    import torch_xla.runtime as xr
    return xm, xr.global_ordinal(), xr.world_size(), met


def lr_at(step: int, tc) -> float:
    """Identical to scripts/train.py: warmup, constant, linear decay over the final decay_frac."""
    if step < tc.warmup_steps:
        return tc.lr * (step + 1) / tc.warmup_steps
    decay_start = int(tc.total_steps * (1 - tc.decay_frac))
    if step < decay_start:
        return tc.lr
    frac = min(1.0, (step - decay_start) / max(1, tc.total_steps - decay_start))
    return tc.lr * (1 - frac * (1 - tc.min_lr_ratio))


def cpu_batch(data: PretrainStream, S: int, eps: float, gen: torch.Generator) -> tuple[dict, int]:
    """Next training micro-batch with a fixed (B, S) shape, corrupted on the CPU. Returns (tensors, real tokens)."""
    b = data.next()
    x0, maskable = b["x0"], b["maskable"]
    B, s = x0.shape
    kp = torch.ones(B, S, dtype=torch.bool)
    if s < S:  # short sequence: pad to S; padding is not attended to and not in the loss (n_maskable stays s)
        x0 = torch.cat([x0, torch.full((B, S - s), PAD_ID, dtype=x0.dtype)], 1)
        maskable = torch.cat([maskable, torch.zeros(B, S - s, dtype=torch.bool)], 1)
        kp[:, s:] = False
    t = sample_t(B, eps, "cpu", gen)
    xt, mk = corrupt(x0, t, maskable, gen)
    return {"x0": x0, "xt": xt, "mk": mk, "t": t, "n": b["n_maskable"], "kp": kp}, B * s


def to_cpu(o):
    if torch.is_tensor(o):
        return o.detach().cpu()
    if isinstance(o, dict):
        return {k: to_cpu(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return type(o)(to_cpu(v) for v in o)
    return o


def main_worker(index: int, args):
    xm, rank, world, met = xla_modules()
    main_proc = rank == 0
    t_start = time.time()
    cfg = load_config(*args.configs)
    tc = cfg.train
    dev = xm.xla_device()
    S, micro = tc.seq_len, tc.micro_batch
    accum = args.tokens_per_step // (world * micro * S)
    assert accum >= 1 and accum * world * micro * S == args.tokens_per_step, \
        f"{args.tokens_per_step} tokens/step is not a multiple of {world} chips x {micro} x {S}"

    run_dir = Path(tc.out_dir, tc.run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "ckpt_last.pt"
    log_f = open(run_dir / "log.jsonl", "a") if main_proc else None

    def log(d):
        if main_proc:
            d = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **d}
            log_f.write(json.dumps(d) + "\n")
            log_f.flush()
            print(json.dumps(d), flush=True)

    def compiles() -> int:
        if met is None:
            return 0
        d = met.metric_data("CompileTime")
        return int(d[0]) if d else 0

    torch.manual_seed(tc.seed)  # identical initial weights on every chip (only matters without a checkpoint)
    tok = CerebreTokenizer(tc.tokenizer)
    assert tok.vocab_size == cfg.model.vocab_size
    model = CerebreDenoiser(cfg.model)
    model.static_mask = True
    if cfg.model.gradient_checkpointing and not FAKE:
        # torch.utils.checkpoint saves no memory under XLA (the compiler merges the recomputation back into the
        # forward pass); torch_xla's version puts an optimization barrier in between. It only supports reentrant mode,
        # and it puts the block's weights behind the barrier only when given a bound method (block.forward).
        import cerebre.model.transformer as transformer_mod
        from torch_xla.utils.checkpoint import checkpoint as xla_checkpoint

        def block_checkpoint(fn, *a, use_reentrant=True):
            return xla_checkpoint(fn.forward if isinstance(fn, torch.nn.Module) else fn, *a, use_reentrant=True)
        transformer_mod.checkpoint = block_checkpoint
    ck = load(ckpt_path) if ckpt_path.exists() else None
    if ck is not None:
        model.load_state_dict(ck["model"])
    model = model.to(dev).train()
    params = list(model.parameters())
    names = [n for n, _ in model.named_parameters()]
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tc.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=tc.lr, betas=(tc.beta1, tc.beta2), foreach=True)
    # EMA weights: on the chip (every process), or in host RAM on the main process only (ema_on_host), updated every
    # ema_every steps (frees 2.8 GB of each chip's 16 GB for the 700M model).
    host_ema = tc.ema_on_host
    if host_ema:
        ema = [p.detach().to("cpu", copy=True) for p in params] if main_proc else []
    else:
        ema = [p.detach().clone() for p in params]

    step, tokens_seen, best_val, bad_evals = 0, 0, float("inf"), 0
    gen = torch.Generator().manual_seed(tc.seed + 1000 * rank)
    data = PretrainStream(tc.data_dir, "train", tc.data_mix, micro, S, tc.seed + 1000 * rank,
                          cfg.diffusion.random_length_prob)
    saved_flags, scaler_state = None, None
    if ck is not None:
        saved_flags = [{k: g[k] for k in OPT_FLAGS if k in g} for g in ck["opt"]["param_groups"]]
        opt.load_state_dict(ck["opt"])
        for g in opt.param_groups:  # a GPU checkpoint may use the fused CUDA AdamW; on XLA use the foreach version
            g.update(foreach=True, fused=None, capturable=False)
        for st in opt.state.values():  # step counters on the CPU: AdamW then reads them without a device sync
            if "step" in st:
                st["step"] = st["step"].detach().to("cpu", torch.float32)
        saved_ema = ck["ema"] if "ema" in ck else [ck["ema_state"][n] for n in names]
        for e, s in zip(ema, saved_ema):
            e.copy_(s.to(e.device))
        step, tokens_seen, best_val = ck["step"], ck["tokens_seen"], ck["best_val"]
        bad_evals = ck.get("bad_evals", 0)
        scaler_state = ck.get("scaler")
        data.rng = np.random.default_rng([tc.seed, rank, step])  # same reseeding rule as the multi-GPU run
        gen.manual_seed(tc.seed + 1000 * rank + step)
        log({"event": "resumed", "step": step, "tokens_seen": tokens_seen, "world_size": world, "device": "tpu",
             "micro_batch": micro, "grad_accum": accum})
        del ck
    else:
        if main_proc:
            (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
        log({"event": "start", "params_M": round(model.num_params() / 1e6, 2), "config_hash": cfg.hash(),
             "device": "tpu", "world_size": world, "torch": torch.__version__})

    val_batches = None
    if main_proc:  # fixed windows (eval_batches x micro_batch sequences), so validation numbers are comparable
        val_batches = PretrainStream(tc.data_dir, "val", tc.data_mix, tc.micro_batch, S,
                                     tc.seed).fixed_batches(tc.eval_batches)

    use_amp = os.environ.get("CEREBRE_TPU_AMP", "1") == "1"

    def autocast():
        return torch.autocast("cpu" if FAKE else "xla", dtype=torch.bfloat16, enabled=use_amp)

    def ema_state() -> dict:
        return {n: e for n, e in zip(names, ema)}

    def save_ckpt():
        if not main_proc:
            return
        xm.mark_step()
        sd = to_cpu(opt.state_dict())
        if saved_flags:  # restore the GPU optimizer's own flags (fused CUDA AdamW) for the next GPU session
            for g, f in zip(sd["param_groups"], saved_flags):
                g.update(f)
        obj = {
            "model": to_cpu(model.state_dict()), "opt": sd, "ema_state": to_cpu(ema_state()),
            "step": step, "tokens_seen": tokens_seen, "best_val": best_val, "bad_evals": bad_evals,
            "data": data.state_dict(), "gen_state": gen.get_state(), "torch_rng": torch.get_rng_state(),
            "config": cfg.to_dict(),
        }
        if scaler_state is not None:
            obj["scaler"] = scaler_state
        atomic_save(obj, ckpt_path)
        log({"event": "checkpoint", "step": step})

    @torch.no_grad()
    def evaluate(weights: list[torch.Tensor] | None) -> dict:
        backup = None
        if weights is not None:
            backup = [p.detach().to("cpu", copy=True) if host_ema else p.detach().clone() for p in params]
            for p, w in zip(params, weights):
                p.data.copy_(w.to(dev))
        model.eval()
        g = torch.Generator().manual_seed(4321)  # same masks as scripts/train.py's evaluate()
        tot = torch.zeros((), device=dev)
        ce = torch.zeros((), device=dev)
        acc = torch.zeros((), device=dev)
        for b in val_batches:
            B = b["x0"].shape[0]
            t = fixed_grid_t(B, cfg.diffusion.t_eps, "cpu")
            xt, mk = corrupt(b["x0"], t, b["maskable"], g)
            kp = torch.ones_like(b["x0"], dtype=torch.bool)
            with autocast():
                logits = model(xt.to(dev), key_padding=kp.to(dev))
            loss, st = diffusion_loss(logits, b["x0"].to(dev), mk.to(dev), t.to(dev), b["n_maskable"].to(dev),
                                      None, cfg.diffusion.loss_weighting)
            tot, ce, acc = tot + loss, ce + st["masked_ce"], acc + st["masked_acc"]
            xm.mark_step()
        n = len(val_batches)
        out = {"nelbo": tot.item() / n, "masked_ce": ce.item() / n, "masked_acc": acc.item() / n}
        model.train()
        if backup is not None:
            for p, b_ in zip(params, backup):
                p.data.copy_(b_.to(dev))
            xm.mark_step()
        return out

    def samples() -> list[dict]:
        m = CerebreDenoiser(cfg.model)
        m.load_state_dict(to_cpu(ema_state()))
        m.eval()
        out = []
        for i, prompt in enumerate(tc.sample_prompts):
            ids = generate(m, tok.encode(prompt), SampleConfig(gen_len=64, steps=32, seed=i), torch.device("cpu"))
            out.append({"prompt": prompt, "output": tok.decode(ids)})
        return out

    run_start_step = step
    if args.eval_first and main_proc:  # validation before any training, e.g. on a new phase's data mix
        log({"event": "eval", "step": step, "at_start": True, "val_raw": evaluate(None), "val_ema": evaluate(ema)})
    last_ckpt = time.time()
    t_window, tok_window = time.time(), 0
    loss_acc = torch.zeros((), device=dev)
    ce_acc = torch.zeros((), device=dev)
    acc_acc = torch.zeros((), device=dev)
    gnorm = torch.zeros((), device=dev)
    n_acc = 0
    while step < tc.total_steps:
        lr = lr_at(step, tc)
        for gp in opt.param_groups:
            gp["lr"] = lr
        for _ in range(accum):
            cb, n_tok = cpu_batch(data, S, cfg.diffusion.t_eps, gen)
            b = {k: v.to(dev) for k, v in cb.items()}
            with autocast():
                logits = model(b["xt"], key_padding=b["kp"])
            loss, st = diffusion_loss(logits, b["x0"], b["mk"], b["t"], b["n"], None, cfg.diffusion.loss_weighting)
            (loss / accum).backward()
            if accum > 1:
                xm.mark_step()  # one compiled graph per micro-batch, run `accum` times (not one graph unrolled accum times)
            loss_acc = loss_acc + loss.detach()
            ce_acc = ce_acc + st["masked_ce"]
            acc_acc = acc_acc + st["masked_acc"]
            n_acc += 1
            tokens_seen += n_tok * world
            tok_window += micro * S * world
        xm.reduce_gradients(opt)  # average gradients over the chips
        gnorm = torch.nn.utils.clip_grad_norm_(params, tc.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if not host_ema:
            torch._foreach_lerp_(ema, [p.detach() for p in params], 1 - tc.ema_decay)
        xm.mark_step()
        step += 1
        if host_ema and main_proc and step % tc.ema_every == 0:
            torch._foreach_lerp_(ema, [p.detach().cpu() for p in params], 1 - tc.ema_decay ** tc.ema_every)

        if step % tc.log_every == 0:
            if main_proc:
                lv = loss_acc.item() / n_acc
                wall = time.time() - t_window
                log({"step": step, "loss": round(lv, 4), "masked_ce": round(ce_acc.item() / n_acc, 4),
                     "masked_acc": round(acc_acc.item() / n_acc, 4), "lr": round(lr, 7),
                     "grad_norm": round(gnorm.item(), 3), "tokens_seen": tokens_seen,
                     "tok_s_wall": round(tok_window / wall), "tok_s_busy": round(tok_window / wall),
                     "device": "tpu", "xla_compiles": compiles()})
                if not math.isfinite(lv):
                    log({"event": "nonfinite_loss", "step": step})
                    raise SystemExit("non-finite loss: stopping without saving (the last checkpoint stays good)")
            loss_acc = torch.zeros((), device=dev)
            ce_acc = torch.zeros((), device=dev)
            acc_acc = torch.zeros((), device=dev)
            n_acc = 0
            t_window, tok_window = time.time(), 0
        if step % tc.eval_every == 0 and main_proc:
            raw = evaluate(None)
            ev = evaluate(ema)
            if ev["nelbo"] < best_val:
                best_val, bad_evals = ev["nelbo"], 0
                save_weights_fp16(ema_state(), run_dir / "best_ema_fp16.pt",
                                  {"step": step, "val": ev, "config": cfg.to_dict()})
            else:
                bad_evals += 1
            log({"event": "eval", "step": step, "val_raw": raw, "val_ema": ev, "best": best_val,
                 "bits_per_token_ema": round(ev["nelbo"] / math.log(2), 4)})
        if tc.sample_prompts and step % tc.sample_every == 0 and main_proc:
            s = samples()
            with open(run_dir / "samples.jsonl", "a") as f:
                f.write(json.dumps({"step": step, "samples": s}) + "\n")
            log({"event": "samples", "step": step, "first": s[0]})
        if step % tc.snapshot_every_steps == 0 and main_proc:
            save_weights_fp16(ema_state(), run_dir / f"ema_step{step:06d}_fp16.pt",
                              {"step": step, "config": cfg.to_dict()})
        if step % tc.log_every == 0:
            # Every chip must stop at the same step, or the next gradient all-reduce waits forever.
            late = args.max_hours > 0 and time.time() - t_start > args.max_hours * 3600
            if xm.mesh_reduce("stop", bool(late), any):
                break
            if main_proc and time.time() - last_ckpt > tc.ckpt_every_minutes * 60:
                save_ckpt()
                last_ckpt = time.time()
        if args.max_steps_this_run and step - run_start_step >= args.max_steps_this_run:
            break

    save_ckpt()
    if main_proc:
        save_weights_fp16(ema_state(), run_dir / "last_ema_fp16.pt", {"step": step, "config": cfg.to_dict()})
        log({"event": "stopped", "step": step, "tokens_seen": tokens_seen,
             "hours": round((time.time() - t_start) / 3600, 2), "xla_compiles": compiles()})
    xm.rendezvous("done")



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--max-steps-this-run", type=int, default=0, help="stop after N steps")
    ap.add_argument("--max-hours", type=float, default=0.0, help="save and exit after this long (Kaggle TPU: 9 h)")
    ap.add_argument("--tokens-per-step", type=int, default=524_288, help="global batch in tokens")
    ap.add_argument("--eval-first", action="store_true", help="log a validation result before training")
    args = ap.parse_args()
    if FAKE:
        main_worker(0, args)
    else:
        import torch_xla.distributed.xla_multiprocessing as xmp
        xmp.spawn(main_worker, args=(args,))


if __name__ == "__main__":
    main()
