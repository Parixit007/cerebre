"""Kaggle CPU notebook: copy the most advanced training run folder (checkpoint, logs, samples, best/last EMA) from the
attached training notebooks (GPU and TPU, possibly from a collaborator's account too) into this notebook's output,
so the next training session can take it as input. "Most advanced" = highest saved step, read from each log.jsonl.
(A training notebook that listed its own output as input waited in the queue for hours, hence this relay.)"""
import glob
import json
import os
import shutil
from pathlib import Path

RUN = "pretrain_kaggle"


def saved_step(run_dir: Path) -> int:
    """Step of the last checkpoint written in this run folder (from its log), or -1."""
    step = -1
    log = run_dir / "log.jsonl"
    if log.exists():
        for line in open(log, errors="ignore"):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("event") in ("checkpoint", "stopped"):
                step = max(step, int(d["step"]))
    return step


runs = [Path(p).parent for p in glob.glob(f"/kaggle/input/**/runs/{RUN}/ckpt_last.pt", recursive=True)]
assert runs, "no ckpt_last.pt found in the attached training notebooks"
for r in runs:
    print(f"candidate {r}: step {saved_step(r)}", flush=True)
src = max(runs, key=lambda r: (saved_step(r), os.path.getmtime(r / "ckpt_last.pt")))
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
print(f"relayed step {saved_step(dst)} from {src}", flush=True)
