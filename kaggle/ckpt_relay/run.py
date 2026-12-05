"""Kaggle CPU notebook: copy the newest euno-pretrain run folder (checkpoint, logs, samples, best/last EMA) into this
notebook's output, so the next training session can take it as input without listing euno-pretrain as its own input
(a notebook that lists itself waited in the queue for hours)."""
import glob
import os
import shutil
from pathlib import Path

RUN = "pretrain_kaggle"
hits = sorted(glob.glob(f"/kaggle/input/**/runs/{RUN}/ckpt_last.pt", recursive=True), key=os.path.getmtime)
assert hits, "no ckpt_last.pt found in the attached euno-pretrain output"
src = Path(hits[-1]).parent
dst = Path("/kaggle/working/runs") / RUN
dst.mkdir(parents=True, exist_ok=True)
keep = ["ckpt_last.pt", "best_ema_fp16.pt", "last_ema_fp16.pt", "log.jsonl", "samples.jsonl", "config.yaml"]
for name in keep:
    if (src / name).exists():
        shutil.copy2(src / name, dst / name)
for snap in sorted(src.glob("ema_step*_fp16.pt"))[-1:]:  # newest snapshot only (output stays small)
    shutil.copy2(snap, dst / snap.name)
for p in sorted(dst.iterdir()):
    print(f"{p.name:28s} {p.stat().st_size / 1e6:9.1f} MB", flush=True)
print("relayed from", src, flush=True)
