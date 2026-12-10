"""Kaggle TPU notebook (TPU v5e-8): pretraining of the 700M Cerebre model (configs/model_p7.yaml +
configs/train_tpu_p7.yaml), from scratch or continuing from an attached pretrain_p7 checkpoint, until the session's
time is up. The learning rate is constant after warmup, so the run can go on for as many sessions as there is time.

Inputs : dataset <owner>/euno-code, token data (euno-data-prep* kernel outputs), and from the second session on the
         previous session's output (a folder pretrain_p7 with ckpt_last.pt + log.jsonl).
Output : /kaggle/working/runs/pretrain_p7/: ckpt_last.pt (weights, optimizer, EMA), EMA weights (fp16), logs, samples.
TPUs need an identity-verified Kaggle account; without it Kaggle silently runs this on a CPU (checked below).
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import signal
import urllib.request
import zipfile
from pathlib import Path

MAX_HOURS = float(os.environ.get("CEREBRE_MAX_HOURS", "8.75"))  # Kaggle stops TPU sessions at 9 h (hard limit)
SAVE_MARGIN_H = 0.15        # the trainer stops this long before MAX_HOURS: final checkpoint (~11 GB) + tidy
HANG_MINUTES = 60           # no output at all for this long = stuck (e.g. one chip died, the rest wait forever)
MAX_RESTARTS = 2            # after a crash or hang, continue from the last checkpoint at most this many times
PROGRESS_TOPIC = ""         # optional: ntfy.sh topic for live progress (step, loss, speed); "" = off
RUN = "pretrain_p7"
CONFIGS = "configs/model_p7.yaml configs/train_tpu_p7.yaml"
TOKENS_PER_STEP = 524_288  # 8 chips x micro-batch x 1,024 x accumulation
MICRO = 4                   # per chip; halved automatically if a chip runs out of memory
KEEP_SNAPSHOTS = 1          # older EMA snapshots are dropped (Kaggle keeps at most 20 GB of output)
T0 = time.time()


def sh(cmd, check=True, env=None):
    print(f"\n$ {cmd}  [{(time.time() - T0) / 60:.1f} min]", flush=True)
    return subprocess.run(cmd, shell=True, check=check, executable="/bin/bash", env=env).returncode


def find_code() -> Path:
    hits = glob.glob("/kaggle/input/**/cerebre/__init__.py", recursive=True)
    if hits:
        return Path(hits[0]).parents[1]
    z = glob.glob("/kaggle/input/**/cerebre_code.zip", recursive=True)
    assert z, "euno-code dataset not attached"
    dst = Path("/kaggle/working/code")
    with zipfile.ZipFile(z[0]) as f:
        f.extractall(dst)
    return dst


def ensure_tpu():
    tpu = glob.glob("/dev/accel*") + glob.glob("/dev/vfio/[0-9]*")
    print("TPU devices:", tpu, "| CPUs:", os.cpu_count(), flush=True)
    if not tpu:
        raise SystemExit("No TPU attached: Kaggle ran this on a CPU. TPUs need an identity-verified account "
                         "(kaggle.com/settings -> Verify my account), then push again.")
    import importlib.util
    if importlib.util.find_spec("torch_xla") is None:  # don't import it here: this process must not touch the TPU
        import torch
        v = torch.__version__.split("+")[0]
        links = ("-f https://storage.googleapis.com/libtpu-releases/index.html "
                 "-f https://storage.googleapis.com/libtpu-wheels/index.html")
        if sh(f"{sys.executable} -m pip install -q 'torch_xla[tpu]=={v}' {links}", check=False) != 0:
            sh(f"{sys.executable} -m pip install -q -U torch 'torch_xla[tpu]' {links}")
    sh(f"{sys.executable} -c 'import torch, torch_xla; print(\"torch\", torch.__version__, \"torch_xla\", torch_xla.__version__)'")


# Settings torch_xla gives each of the 8 worker processes, but only when they are not set already (os.environ.setdefault).
# Kaggle's TPU machine presets TPU_PROCESS_ADDRESSES="local" for single-process use; every worker inherited it and
# libtpu refused to start ("Expected 8 worker addresses, got 1", 9 Dec). Clearing them lets torch_xla fill them in.
TPU_PER_PROCESS = ("TPU_PROCESS_ADDRESSES", "CLOUD_TPU_TASK_ID", "TPU_VISIBLE_CHIPS", "TPU_PROCESS_PORT")
TPU_BOUNDS = {8: "2,4,1", 4: "2,2,1", 1: "1,1,1"}  # chip layout of a v5e-8 / v5e-4 / single chip
PROBE = '''
import torch, torch_xla.core.xla_model as xm, torch_xla.runtime as xr
import torch_xla.distributed.xla_multiprocessing as xmp
def f(i):
    s = xm.all_reduce("sum", torch.ones(1, device=xm.xla_device()) * (xr.global_ordinal() + 1))
    xm.mark_step()
    if xr.global_ordinal() == 0:
        print(f"TPU PROBE OK: {xr.world_size()} processes, sum {s.item():.0f}", flush=True)
if __name__ == "__main__":
    xmp.spawn(f)
'''


def tpu_env() -> dict:
    """Environment under which xmp.spawn starts on every chip: tried with a tiny all-reduce, first one that works."""
    print("TPU settings found:", {k: v for k, v in sorted(os.environ.items())
                                  if k.startswith(("TPU_", "CLOUD_TPU", "PJRT_", "XLA_", "LIBTPU"))}, flush=True)
    chips = len(glob.glob("/dev/vfio/[0-9]*")) or len(glob.glob("/dev/accel*"))
    cleared = {k: v for k, v in os.environ.items() if k not in TPU_PER_PROCESS}
    cleared["PJRT_DEVICE"] = "TPU"
    if "CLOUD_TPU_TASK_ID" in os.environ:
        cleared.setdefault("TPU_WORKER_ID", "0")  # one host; torch_xla falls back to this for the worker id
    explicit = {**cleared, "TPU_CHIPS_PER_PROCESS_BOUNDS": "1,1,1",
                "TPU_PROCESS_BOUNDS": TPU_BOUNDS.get(chips, f"{chips},1,1"),
                "TPU_PROCESS_ADDRESSES": ",".join(f"localhost:{8476 + i}" for i in range(chips))}
    probe = Path("/kaggle/working/tpu_probe.py")
    probe.write_text(PROBE)
    for name, env in [("per-process settings cleared", cleared), ("explicit one-chip-per-process layout", explicit)]:
        print(f"\nTPU start-up test ({name}) ...", flush=True)
        p = subprocess.Popen([sys.executable, str(probe)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, start_new_session=True)
        try:
            out = p.communicate(timeout=600)[0]
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, 9)  # the whole group: spawned workers would otherwise keep holding the chips
            out = p.communicate()[0] + "\n(timed out after 10 min)"
        lines = [l for l in out.splitlines() if "UserWarning" not in l and "warnings.warn" not in l
                 and "process_state.cc" not in l]
        print("\n".join(lines[-12:]), flush=True)
        if f"TPU PROBE OK: {chips} processes, sum {chips * (chips + 1) // 2}" in out:
            print(f"TPU start-up works with: {name}", flush=True)
            probe.unlink()
            return env
    probe.unlink()
    raise SystemExit("TPU start-up failed with every tried setting (see above); nothing trained")


def log_step(run_dir: Path) -> int:
    """Step of the last checkpoint recorded in a run folder's log.jsonl, or -1."""
    step = -1
    if (run_dir / "log.jsonl").exists():
        for line in open(run_dir / "log.jsonl", errors="ignore"):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("event") in ("checkpoint", "stopped"):
                step = max(step, int(d["step"]))
    return step


def local_copy(dirs: list[str], sources: list[str]) -> list[str]:
    """Copy the token files of the sources in use to local disk once per session (random reads from /kaggle/input
    are slow)."""
    def used(p: Path) -> bool:
        return p.is_file() and (p.name == "meta.json" or any(p.name.startswith(f"{s}_") for s in sources))
    files = [p for d in dirs for p in Path(d).glob("*") if used(p)]
    need = sum(p.stat().st_size for p in files)
    if shutil.disk_usage("/tmp").free < need + 5e9:
        print("not enough local disk: reading from /kaggle/input", flush=True)
        return dirs
    out, t0 = [], time.time()
    for i, d in enumerate(dirs):
        dst = Path(f"/tmp/tokens/part{i}")
        dst.mkdir(parents=True, exist_ok=True)
        for p in Path(d).glob("*"):
            if used(p):
                shutil.copyfile(p, dst / p.name)
        out.append(str(dst))
    print(f"copied {need / 1e9:.1f} GB of token data in {(time.time() - t0) / 60:.1f} min", flush=True)
    return out


def hours_left() -> float:
    return MAX_HOURS - (time.time() - T0) / 3600


def post_progress(text: str):
    """Live progress to the tracker on the Mac (only when PROGRESS_TOPIC is set). Never fails the run."""
    if not PROGRESS_TOPIC:
        return
    try:
        urllib.request.urlopen(urllib.request.Request(f"https://ntfy.sh/{PROGRESS_TOPIC}", data=text.encode(),
                                                      headers={"Title": "Cerebre 700M"}), timeout=10)
    except Exception as e:
        print("progress post failed:", repr(e)[:100], flush=True)


def progress_line(chunk: str, state: dict) -> str | None:
    """Summary of new trainer output: last step line, last validation."""
    for line in chunk.splitlines():
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if "loss" in d and "step" in d:
            state["step"] = d
        elif d.get("event") == "eval":
            state["eval"] = d
    st = state.get("step")
    if not st:
        return None
    msg = (f"step {st['step']:,} | loss {st['loss']:.3f} | {st.get('tok_s_wall', 0):,} tok/s | "
           f"{st.get('tokens_seen', 0) / 1e9:.2f}B tokens | session {(time.time() - T0) / 3600:.1f} h")
    if state.get("eval"):
        msg += f" | val {state['eval']['val_ema']['nelbo']:.3f} @ {state['eval']['step']:,}"
    return msg


def train(configs: str, override: Path, log_file: Path, env: dict, extra: str) -> tuple[int, str]:
    """Run scripts/train_tpu.py once; returns its exit code and everything it printed. A watchdog kills the whole
    process group if nothing is printed for HANG_MINUTES; every 10 minutes a progress line goes to PROGRESS_TOPIC."""
    start = log_file.stat().st_size if log_file.exists() else 0
    cmd = (f"{sys.executable} scripts/train_tpu.py {configs} {override} {extra}"
           f" 2>&1 | tee -a {log_file}; exit ${{PIPESTATUS[0]}}")
    print(f"\n$ {cmd}  [{(time.time() - T0) / 60:.1f} min]", flush=True)
    proc = subprocess.Popen(cmd, shell=True, executable="/bin/bash", env=env, start_new_session=True)
    last_size, last_change, last_post, seen, state = start, time.time(), 0.0, start, {}
    while proc.poll() is None:
        time.sleep(30)
        size = log_file.stat().st_size if log_file.exists() else 0
        if size != last_size:
            last_size, last_change = size, time.time()
        elif time.time() - last_change > HANG_MINUTES * 60:
            print(f"no output for {HANG_MINUTES} min: stopping the stuck trainer", flush=True)
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            break
        if PROGRESS_TOPIC and time.time() - last_post > 600 and size > seen:
            with open(log_file, errors="ignore") as f:
                f.seek(seen)
                msg = progress_line(f.read(), state)
            seen, last_post = size, time.time()
            if msg:
                post_progress(msg)
    rc = proc.returncode
    with open(log_file, errors="ignore") as f:
        f.seek(start)
        return rc, f.read()


OOM = re.compile(r"RESOURCE_EXHAUSTED|out of memory|ran out of memory|exceeds the memory|allocat\w* .*HBM", re.I)


def train_big(candidates: list[Path], out_root: Path, base: str, env: dict) -> int:
    """From scratch, or from the newest attached pretrain_p7 checkpoint. If a chip runs out of memory, halve the
    micro-batch (the trainer doubles the accumulation, so the global batch stays the same). After any other crash or
    a hang, continue from the last checkpoint (at most MAX_RESTARTS times, and only if that checkpoint is newer)."""
    run_dir = out_root / RUN
    prev = [p for p in candidates if p.name == RUN]
    if prev and not (run_dir / "ckpt_last.pt").exists():
        src = max(prev, key=log_step)
        print("resuming from", src, f"(step {log_step(src)})", flush=True)
        shutil.copytree(src, run_dir, dirs_exist_ok=True)
    elif not prev:
        print("no pretrain_p7 checkpoint attached: starting from scratch", flush=True)
    micro, rc, restarts = MICRO, 0, 0
    post_progress(f"session started: from step {max(log_step(run_dir), 0):,}")
    while True:
        hours = hours_left() - SAVE_MARGIN_H
        if hours < 0.3:
            print(f"not enough time left ({hours:.2f} h)", flush=True)
            break
        override = out_root / "override.yaml"
        override.write_text(base + f"  micro_batch: {micro}\n")
        step = max(log_step(run_dir), 0)
        print(f"training from step {step} with micro-batch {micro} per chip ({hours:.2f} h)", flush=True)
        rc, out = train(CONFIGS, override, out_root / "stdout.txt", env,
                        f"--tokens-per-step {TOKENS_PER_STEP} --max-hours {hours:.2f}")
        if rc == 0:
            break
        if OOM.search(out) and micro > 1:
            micro //= 2
            print(f"a chip ran out of memory; retrying with micro-batch {micro}", flush=True)
            post_progress(f"out of memory: retrying with micro-batch {micro}")
            continue
        if restarts < MAX_RESTARTS and log_step(run_dir) > step:
            restarts += 1
            print(f"trainer failed (exit {rc}); continuing from the checkpoint at step {log_step(run_dir)}", flush=True)
            post_progress(f"trainer failed (exit {rc}); continuing from step {log_step(run_dir):,}")
            continue
        post_progress(f"trainer failed (exit {rc}) at step {log_step(run_dir):,}; stopping")
        break
    return rc


def tidy(out_root: Path):
    """Keep the output under Kaggle's 20 GB: drop older EMA snapshots, then the best-EMA copy if still too big."""
    run_dir = out_root / RUN
    snaps = sorted(run_dir.glob("ema_step*_fp16.pt"))
    for s in snaps[:max(len(snaps) - KEEP_SNAPSHOTS, 0)]:
        s.unlink()
    total = sum(p.stat().st_size for p in Path("/kaggle/working").rglob("*") if p.is_file())
    for p in [run_dir / "best_ema_fp16.pt", *sorted(run_dir.glob("ema_step*_fp16.pt"))]:
        if p.exists() and total > 19e9:
            total -= p.stat().st_size
            p.unlink()
    print(f"output: {total / 1e9:.1f} GB", flush=True)


def main():
    ensure_tpu()
    env = tpu_env()  # before copying data: stop early if the chips can't start
    code = find_code()
    os.chdir(code)
    sh(f"{sys.executable} -m pip install -q tokenizers==0.23.2 pyyaml psutil", check=False)

    import yaml
    mix = yaml.safe_load(open("configs/train_tpu_p7.yaml"))["train"]["data_mix"]
    dirs = sorted({str(Path(p).parent) for p in glob.glob("/kaggle/input/**/*_train.bin", recursive=True)})
    assert dirs, "token data not attached (euno-data-prep outputs)"
    for d in dirs:
        meta = Path(d, "meta.json")
        print("data:", d, json.load(open(meta)) if meta.exists() else "(no meta.json)", flush=True)
    missing = [s for s in mix if not glob.glob(f"/kaggle/input/**/{s}_train.bin", recursive=True)]
    if missing:
        raise SystemExit(f"token data missing for {missing}: attach the data notebooks that make them")
    data_dir = ",".join(local_copy(dirs, list(mix)))

    out_root = Path("/kaggle/working/runs")
    out_root.mkdir(parents=True, exist_ok=True)
    # Attached checkpoints (the previous session's output): any folder with ckpt_last.pt next to its log.jsonl;
    # only folders named pretrain_p7 are used.
    candidates = sorted({Path(p).parent for p in glob.glob("/kaggle/input/**/ckpt_last.pt", recursive=True)
                         if (Path(p).parent / "log.jsonl").exists()})
    for p in candidates:
        print(f"checkpoint candidate {p}: step {log_step(p)}", flush=True)
    base = ("train:\n"
            f"  out_dir: {out_root}\n"
            f"  data_dir: {data_dir}\n"
            f"  tokenizer: {code}/data/tokenizer/tokenizer.json\n"
            "  compile: false\n")
    rc = train_big(candidates, out_root, base, env)
    tidy(out_root)
    sh(f"ls -la {out_root / RUN}; tail -n 3 {out_root / RUN}/log.jsonl", check=False)
    print(f"exit code {rc}; session {(time.time() - T0) / 3600:.2f} h", flush=True)
    post_progress(f"session ended: step {log_step(out_root / RUN):,}, exit {rc}, {(time.time() - T0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
