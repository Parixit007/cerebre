"""Kaggle GPU notebook: Cerebre training-speed benchmark on one T4 (about 15 minutes).

Compares the current setup against an fp16 output head and torch.compile; prints one JSON line per variant.
"""
import glob
import os
import subprocess
import sys
import zipfile
from pathlib import Path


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


code = find_code()
os.chdir(code)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyyaml"], check=False)
subprocess.run("nvidia-smi", shell=True, check=False)
dirs = sorted({str(Path(p).parent) for p in glob.glob("/kaggle/input/**/*_train.bin", recursive=True)})
cmd = [sys.executable, "scripts/bench_cuda.py", "--all"] + (["--data-dir", ",".join(dirs)] if dirs else [])
env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
subprocess.run(cmd, check=False, env=env)
print("bench done", flush=True)
