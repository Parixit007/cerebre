"""Kaggle GPU notebook (2x T4): Cerebre Stage 1 pretraining, resumable across 12-hour sessions.

Inputs : dataset <owner>/euno-code, kernel output <owner>/euno-data-prep (tokens),
         and (from the 2nd run on) this kernel's own previous output (checkpoint to resume from).
Output : /kaggle/working/runs/pretrain_kaggle/  (ckpt_last.pt, EMA snapshots, logs, samples)
Each run trains for MAX_HOURS, saves, and exits; re-run the kernel to continue.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

MAX_HOURS = float(os.environ.get("CEREBRE_MAX_HOURS", "7.0"))  # Kaggle stops GPU sessions at 12 h; 7 h fits this week's quota
MAX_STEPS = 5000  # stop after this many training steps in this session (0 = no limit; MAX_HOURS still applies)
KEEP_SNAPSHOTS = 4
# "main": the 40,000-step Stage 1 run. "anneal": the high-quality phase after it (steps 40,000-43,000), which adds
# configs/train_kaggle_anneal.yaml; for that phase also list parixitsinghbalot/euno-data-prep-books under
# kernel_sources in kernel-metadata.json (it provides the openstax / books / fineweb_hq token files).
PHASE = "main"
RUN = "pretrain_kaggle"
T0 = time.time()


def sh(cmd, check=True):
    print(f"\n$ {cmd}  [{(time.time() - T0) / 60:.1f} min]", flush=True)
    return subprocess.run(cmd, shell=True, check=check, executable="/bin/bash").returncode


def find_code() -> Path:
    hits = [h for h in glob.glob("/kaggle/input/**/cerebre/__init__.py", recursive=True)]
    if hits:
        return Path(hits[0]).parents[1]
    z = glob.glob("/kaggle/input/**/cerebre_code.zip", recursive=True)
    assert z, "euno-code dataset not attached"
    dst = Path("/kaggle/working/code")
    with zipfile.ZipFile(z[0]) as f:
        f.extractall(dst)
    return dst


def local_copy(dirs: list[str]) -> list[str]:
    """/kaggle/input is slow for small random reads (measured: ~1.9 s per 16-window batch, more than the
    GPU step itself). Copy the token files to local disk once per session; the OS page cache then
    serves most reads from RAM."""
    files = [p for d in dirs for p in Path(d).glob("*") if p.is_file()]
    need = sum(p.stat().st_size for p in files)
    free = shutil.disk_usage("/tmp").free
    if free < need + 5e9:
        print(f"not enough local disk ({free / 1e9:.0f} GB free, need {need / 1e9:.1f} GB): reading from /kaggle/input",
              flush=True)
        return dirs
    out, done, t0, last = [], 0, time.time(), 0.0
    for i, d in enumerate(dirs):
        dst = Path(f"/tmp/tokens/part{i}")
        dst.mkdir(parents=True, exist_ok=True)
        for p in Path(d).glob("*"):
            if not p.is_file():
                continue
            with open(p, "rb") as fi, open(dst / p.name, "wb") as fo:
                while chunk := fi.read(64 << 20):
                    fo.write(chunk)
                    done += len(chunk)
                    if time.time() - last > 20:
                        last = time.time()
                        rate = done / max(last - t0, 1e-6)
                        print(f"copying token data to local disk: {done / 1e9:.1f}/{need / 1e9:.1f} GB "
                              f"({100 * done / need:.0f}%) | {rate / 1e6:.0f} MB/s | ETA {(need - done) / rate / 60:.1f} min",
                              flush=True)
        out.append(str(dst))
    print(f"copied {need / 1e9:.1f} GB in {(time.time() - t0) / 60:.1f} min", flush=True)
    return out


def main():
    code = find_code()
    os.chdir(code)
    sh(f"{sys.executable} -m pip install -q tokenizers==0.23.2 pyyaml psutil", check=False)
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv", check=False)
    import torch
    n_gpu = torch.cuda.device_count()
    print("torch", torch.__version__, "| GPUs:", n_gpu, flush=True)
    assert n_gpu >= 1, "no GPU: set the accelerator to GPU T4 x2"

    # Token data may come from several data-prep notebooks (parts A and B); use every folder found.
    dirs = sorted({str(Path(p).parent) for p in glob.glob("/kaggle/input/**/*_train.bin", recursive=True)})
    assert dirs, "token data not attached (euno-data-prep outputs)"
    for d in dirs:
        meta = Path(d, "meta.json")
        print("data:", d, json.load(open(meta)) if meta.exists() else "(no meta.json)", flush=True)
    data_dir = ",".join(local_copy(dirs))

    # Resume: copy the newest previous run directory (from this kernel's earlier output), if any.
    out_root = Path("/kaggle/working/runs")
    run_dir = out_root / RUN
    prev = sorted(glob.glob(f"/kaggle/input/**/runs/{RUN}/ckpt_last.pt", recursive=True),
                  key=lambda p: os.path.getmtime(p))
    if prev and not (run_dir / "ckpt_last.pt").exists():
        src = Path(prev[-1]).parent
        print("resuming from", src, flush=True)
        shutil.copytree(src, run_dir, dirs_exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Kaggle-specific overrides (paths, GPU count) written next to the run.
    per_gpu_micro, accum = 16, max(1, 16 // n_gpu)  # 131,072 tokens per step with 1 or 2 GPUs
    override = out_root / "kaggle_override.yaml"

    def write_override(micro, acc, compile_mode=None):
        override.write_text(
            "train:\n"
            f"  out_dir: {out_root}\n"
            f"  data_dir: {data_dir}\n"
            f"  tokenizer: {code}/data/tokenizer/tokenizer.json\n"
            f"  micro_batch: {micro}\n"
            f"  grad_accum: {acc}\n"
            + (f"  compile: {compile_mode}\n" if compile_mode is not None else ""))

    write_override(per_gpu_micro, accum)
    extra = "configs/train_kaggle_anneal.yaml " if PHASE == "anneal" else ""
    print("phase:", PHASE, flush=True)
    cmd = (f"{sys.executable} -m torch.distributed.run --standalone --nproc_per_node {n_gpu} "
           f"scripts/train.py configs/model_p2.yaml configs/train_kaggle.yaml {extra}{override} "
           + (f"--max-steps-this-run {MAX_STEPS} " if MAX_STEPS else "") +
           f"--max-hours {MAX_HOURS - (time.time() - T0) / 3600:.2f}")
    def run():
        return sh(cmd.rsplit("--max-hours", 1)[0] + f"--max-hours {MAX_HOURS - (time.time() - T0) / 3600:.2f}"
                  + f" 2>&1 | tee -a {out_root}/stdout.txt; exit ${{PIPESTATUS[0]}}", check=False)

    t_run = time.time()
    rc = run()
    stdout = Path(out_root, "stdout.txt").read_text(errors="ignore").lower()
    if rc != 0 and "out of memory" in stdout:
        print("OOM: retrying with micro-batch 8 (same tokens per step)", flush=True)
        write_override(per_gpu_micro // 2, accum * 2)
        rc = run()
    elif rc != 0 and time.time() - t_run < 1800:  # early crash: most likely torch.compile on this GPU/driver
        print("early failure: retrying without torch.compile", flush=True)
        write_override(per_gpu_micro, accum, compile_mode="false")
        rc = run()

    # Keep the output small: newest snapshots only (best/last EMA and ckpt_last always kept).
    snaps = sorted(run_dir.glob("ema_step*_fp16.pt"))
    for s in snaps[:-KEEP_SNAPSHOTS]:
        s.unlink()
    sh(f"ls -la {run_dir}; tail -n 5 {run_dir}/log.jsonl", check=False)
    print(f"exit code {rc}; session {(time.time() - T0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
