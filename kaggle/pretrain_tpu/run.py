"""Kaggle TPU notebook (TPU v5e-8): Cerebre Stage 1 pretraining on TPU, continuing the same run as the GPU notebook.

Inputs : dataset <owner>/euno-code, kernel outputs euno-data-prep(-tpu) (tokens) and euno-ckpt-relay (checkpoint).
Output : /kaggle/working/runs/pretrain_kaggle/  (ckpt_last.pt, EMA snapshots, logs, samples)
The checkpoint format is the same as on GPU, so the relay can hand it to either notebook next.
TPUs need an identity-verified Kaggle account; without it Kaggle silently runs this on a CPU (checked below).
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

MAX_HOURS = float(os.environ.get("CEREBRE_MAX_HOURS", "8.5"))  # Kaggle stops TPU sessions at 9 h
MAX_STEPS = 0  # stop after this many steps in this session (0 = no limit; MAX_HOURS still applies)
KEEP_SNAPSHOTS = 4
PHASE = "main"  # "anneal" after step 40,000 (also add euno-data-prep-books to kernel_sources)
RUN = "pretrain_kaggle"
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
    try:
        import torch_xla  # noqa: F401
    except ImportError:
        import torch
        v = torch.__version__.split("+")[0]
        links = ("-f https://storage.googleapis.com/libtpu-releases/index.html "
                 "-f https://storage.googleapis.com/libtpu-wheels/index.html")
        if sh(f"{sys.executable} -m pip install -q 'torch_xla[tpu]=={v}' {links}", check=False) != 0:
            sh(f"{sys.executable} -m pip install -q -U torch 'torch_xla[tpu]' {links}")
    sh(f"{sys.executable} -c 'import torch, torch_xla; print(\"torch\", torch.__version__, \"torch_xla\", torch_xla.__version__)'")


def local_copy(dirs: list[str]) -> list[str]:
    """Copy token files to local disk once per session (random reads from /kaggle/input are slow)."""
    files = [p for d in dirs for p in Path(d).glob("*") if p.is_file()]
    need = sum(p.stat().st_size for p in files)
    if shutil.disk_usage("/tmp").free < need + 5e9:
        print("not enough local disk: reading from /kaggle/input", flush=True)
        return dirs
    out, t0 = [], time.time()
    for i, d in enumerate(dirs):
        dst = Path(f"/tmp/tokens/part{i}")
        dst.mkdir(parents=True, exist_ok=True)
        for p in Path(d).glob("*"):
            if p.is_file():
                shutil.copyfile(p, dst / p.name)
        out.append(str(dst))
    print(f"copied {need / 1e9:.1f} GB of token data in {(time.time() - t0) / 60:.1f} min", flush=True)
    return out


def main():
    ensure_tpu()
    code = find_code()
    os.chdir(code)
    sh(f"{sys.executable} -m pip install -q tokenizers==0.23.2 pyyaml psutil", check=False)

    dirs = sorted({str(Path(p).parent) for p in glob.glob("/kaggle/input/**/*_train.bin", recursive=True)})
    assert dirs, "token data not attached (euno-data-prep outputs)"
    for d in dirs:
        meta = Path(d, "meta.json")
        print("data:", d, json.load(open(meta)) if meta.exists() else "(no meta.json)", flush=True)
    data_dir = ",".join(local_copy(dirs))

    out_root = Path("/kaggle/working/runs")
    run_dir = out_root / RUN
    prev = glob.glob(f"/kaggle/input/**/runs/{RUN}/ckpt_last.pt", recursive=True)
    if prev and not (run_dir / "ckpt_last.pt").exists():
        src = Path(sorted(prev, key=os.path.getmtime)[-1]).parent
        print("resuming from", src, flush=True)
        shutil.copytree(src, run_dir, dirs_exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    override = out_root / "kaggle_override.yaml"
    override.write_text("train:\n"
                        f"  out_dir: {out_root}\n"
                        f"  data_dir: {data_dir}\n"
                        f"  tokenizer: {code}/data/tokenizer/tokenizer.json\n"
                        "  micro_batch: 16\n"  # per chip; 8 chips x 16 x 512 x 2 accumulation = 131,072 tokens/step
                        "  compile: false\n")
    extra = "configs/train_kaggle_anneal.yaml " if PHASE == "anneal" else ""
    print("phase:", PHASE, flush=True)
    hours = MAX_HOURS - (time.time() - T0) / 3600
    cmd = (f"{sys.executable} scripts/train_tpu.py configs/model_p2.yaml configs/train_kaggle.yaml {extra}{override} "
           + (f"--max-steps-this-run {MAX_STEPS} " if MAX_STEPS else "") + f"--max-hours {hours:.2f}"
           + f" 2>&1 | tee -a {out_root}/stdout.txt; exit ${{PIPESTATUS[0]}}")
    rc = sh(cmd, check=False, env={**os.environ, "PJRT_DEVICE": "TPU"})

    snaps = sorted(run_dir.glob("ema_step*_fp16.pt"))
    for s in snaps[:-KEEP_SNAPSHOTS]:
        s.unlink()
    sh(f"ls -la {run_dir}; tail -n 5 {run_dir}/log.jsonl", check=False)
    print(f"exit code {rc}; session {(time.time() - T0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
