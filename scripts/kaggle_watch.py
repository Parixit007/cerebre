"""Live progress view for Cerebre's Kaggle jobs (run it in a Terminal tab).

    .venv/bin/python scripts/kaggle_watch.py data     # both data-prep halves (parts A and B)
    .venv/bin/python scripts/kaggle_watch.py train    # euno-pretrain

Streams each kernel's live log (`kaggle kernels logs -f`), estimates progress and ETA,
and redraws a small dashboard every 2 s. Exits when every watched session has ended.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = str(ROOT / ".venv" / "bin" / "kaggle")
OWNER = "parixitsinghbalot"
PHASES = [("download", 0.03), ("clean_fineweb", 0.37), ("download_enwiki", 0.03), ("clean_enwiki", 0.17),
          ("tokenize", 0.40)]
DATA_PARTS = {  # kernel -> (fineweb shards, enwiki shards, expected train tokens)
    "euno-data-prep": (3, 12, 3.2e9),
    "euno-data-prep-tpu": (3, 12, 3.0e9),
}
TERMINAL = {"complete", "error", "cancelled", "canceled", "cancelacknowledged"}


def bar(frac: float, width: int = 32) -> str:
    frac = max(0.0, min(1.0, frac))
    full = int(frac * width)
    return "█" * full + "░" * (width - full) + f" {frac * 100:5.1f}%"


def hms(sec: float | None) -> str:
    if sec is None or sec != sec or sec < 0:
        return "--"
    sec = int(sec)
    return f"{sec // 3600}h{(sec % 3600) // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


class DataProgress:
    def __init__(self, fw_shards: int, en_shards: int, expected_tokens: float):
        self.fw_shards, self.en_shards, self.expected = fw_shards, en_shards, expected_tokens
        self.phase, self.eta_line = "starting", ""
        self.fw_dl, self.fw_clean, self.en_clean = 0, set(), set()
        self.tok, self.rows = {}, {}
        self.done = False

    def feed(self, line: str):
        if m := re.match(r"progress (\w+) (\d+)/(\d+) rows .*?(\| [\d,]+ rows/s \| ETA [\d.]+ min)?$", line):
            src, done, total = m.group(1), int(m.group(2)), int(m.group(3))
            if src != "simplewiki":
                self.rows[src] = done / max(total, 1)
            self.phase = "clean_enwiki" if src == "enwiki" else "clean_fineweb"
            self.eta_line = f"{src} {done:,}/{total:,} rows " + (m.group(4) or "")
        elif "downloaded fineweb shard" in line:
            self.fw_dl += 1
            self.phase = "download"
        elif m := re.match(r"fineweb_edu (\d+_\d+\.parquet) \{", line):
            self.fw_clean.add(m.group(1))
        elif "downloaded enwiki shards" in line:
            self.phase = "clean_enwiki"
        elif m := re.match(r"enwiki (train-\d+-of-\d+\.parquet) \{", line):
            self.en_clean.add(m.group(1))
        elif m := re.match(r"(\w+) (train|val) \S+ ([\d.]+)M tokens(.*)", line):
            if m.group(2) == "train":
                self.tok[m.group(1)] = float(m.group(3)) * 1e6
            self.phase = "tokenize"
            self.eta_line = f"{m.group(1)} {m.group(2)}{m.group(4)}"
        elif line.startswith("done in"):
            self.done, self.phase = True, "done"

    def fraction(self) -> float:
        if self.done:
            return 1.0
        after = [name for name, _ in PHASES]
        reached = after.index(self.phase) if self.phase in after else -1
        parts = {
            "download": min(1.0, self.fw_dl / self.fw_shards),
            "clean_fineweb": self.rows.get("fineweb_edu", len(self.fw_clean) / self.fw_shards),
            "download_enwiki": 1.0 if reached >= 3 else 0.0,
            "clean_enwiki": self.rows.get("enwiki", len(self.en_clean) / self.en_shards),
            "tokenize": min(1.0, sum(self.tok.values()) / self.expected),
        }
        for i, (name, _) in enumerate(PHASES):  # earlier phases are complete once a later one starts
            if i < reached:
                parts[name] = 1.0
        return sum(w * parts[name] for name, w in PHASES)

    def details(self) -> list[str]:
        return [f"phase {self.phase:<15} {self.eta_line}",
                f"fineweb dl {self.fw_dl}/{self.fw_shards} · wiki shards {len(self.en_clean)}/{self.en_shards} · "
                f"tokens {sum(self.tok.values()) / 1e9:.2f}B/~{self.expected / 1e9:.1f}B"]


def log_time(d: dict) -> float:
    try:
        return time.mktime(time.strptime(d["time"], "%Y-%m-%d %H:%M:%S"))
    except (KeyError, ValueError):
        return time.time()


class TrainProgress:
    def __init__(self, total_steps: int):
        self.total_steps = total_steps
        self.step, self.first_step, self.first_t = 0, None, None
        self.last, self.last_eval, self.done, self.last_t = {}, None, False, None

    def feed(self, line: str):
        if not line.startswith("{"):
            return
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            return
        if "step" in d and "loss" in d:
            self.step, self.last = d["step"], d
            t = log_time(d)
            if self.first_step is None or d["step"] < self.first_step:  # new session: restart the rate window
                self.first_step, self.first_t = d["step"], t
            self.last_t = t
        elif d.get("event") == "eval":
            self.last_eval = d
        elif d.get("event") in ("resumed", "start") and self.first_step is None:
            self.step = d.get("step", 0)
        elif d.get("event") == "stopped":
            self.done = True

    def fraction(self) -> float:
        return self.step / self.total_steps

    def details(self) -> list[str]:
        d = self.last
        out = [f"step {self.step:,}/{self.total_steps:,} · loss {d.get('loss', '--')} · masked acc "
               f"{d.get('masked_acc', '--')} · lr {d.get('lr', '--')}",
               f"{d.get('tok_s_wall', 0):,} tokens/s · {d.get('tokens_seen', 0) / 1e9:.2f}B tokens seen · "
               f"GPU mem peak {d.get('cuda_peak_GB', '--')} GB"]
        if self.last_eval:
            out.append(f"validation {self.last_eval['val_ema']['nelbo']:.3f} nelbo (EMA) at step {self.last_eval['step']}")
        eta = self.eta()
        if eta is not None:
            out.append(f"full run: ~{hms(eta)} of GPU time left at this speed")
        return out

    def eta(self):
        """Seconds of GPU time left, from the steps/second seen in the log's own timestamps
        (replaying old log lines at start-up no longer distorts it)."""
        if self.first_step is None or self.step <= self.first_step or not self.last_t or self.last_t <= self.first_t:
            return None
        rate = (self.step - self.first_step) / (self.last_t - self.first_t)
        return (self.total_steps - self.step) / rate


class Watch:
    """One kernel: live log stream + status poller + progress parser."""

    def __init__(self, slug: str, prog):
        self.slug, self.prog = slug, prog
        self.status, self.tail, self.lines = "checking…", deque(maxlen=4), deque()
        self.stream_note = ""
        self.frac0 = self.t_frac0 = None
        threading.Thread(target=self._poll, daemon=True).start()
        threading.Thread(target=self._stream, daemon=True).start()

    def _poll(self):
        while True:
            try:
                out = subprocess.run([KAGGLE, "kernels", "status", f"{OWNER}/{self.slug}"], capture_output=True,
                                     text=True, timeout=60).stdout
                m = re.search(r'status "(?:KernelWorkerStatus\.)?(\w+)"', out)
                self.status = m.group(1).lower() if m else out.strip()[-50:]
            except Exception as e:
                self.status = f"status error: {e}"
            time.sleep(60)

    def _stream(self):
        while self.status not in TERMINAL:  # reconnect if the log stream drops while the job runs
            proc = subprocess.Popen([KAGGLE, "kernels", "logs", "-f", f"{OWNER}/{self.slug}"],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                if "Server Error" in line or "Kaggle's side" in line or "try again later" in line:
                    self.stream_note = "log stream not available yet (Kaggle server hiccup) - retrying every 10 s"
                    continue
                self.stream_note = ""
                self.lines.append(line.rstrip("\n"))
            time.sleep(10)

    def update(self) -> float:
        while self.lines:
            ln = self.lines.popleft().strip()
            if ln:
                self.prog.feed(ln)
                self.tail.append(ln[: shutil.get_terminal_size().columns - 6])
        frac = self.prog.fraction()
        if self.frac0 is None and frac > 0:
            self.frac0, self.t_frac0 = frac, time.time()
        return frac

    def eta(self, frac: float):
        if hasattr(self.prog, "eta"):
            return self.prog.eta()
        if self.frac0 is None or frac <= self.frac0:
            return None
        return (time.time() - self.t_frac0) / (frac - self.frac0) * (1 - frac)

    def finished(self) -> bool:
        return self.prog.done or self.status in TERMINAL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["data", "train"])
    ap.add_argument("--total-steps", type=int, default=40000)
    args = ap.parse_args()
    if args.job == "data":
        watches = [Watch(slug, DataProgress(*plan)) for slug, plan in DATA_PARTS.items()]
    else:
        watches = [Watch("euno-pretrain", TrainProgress(args.total_steps))]
    t0 = time.time()
    while True:
        fracs = [w.update() for w in watches]
        out = ["\x1b[2J\x1b[H", f"Cerebre · Kaggle {args.job} progress   (watching {hms(time.time() - t0)}, Ctrl-C to close)\n"]
        for w, f in zip(watches, fracs):
            out.append(f"■ {w.slug}   [kaggle: {w.status}]")
            out.append(f"  {bar(f)}   ETA {hms(0 if w.finished() else w.eta(f))}")
            out += ["  " + d for d in w.prog.details()]
            if w.stream_note:
                out.append("  (" + w.stream_note + ")")
            out += ["    │ " + t for t in w.tail]
            out.append("")
        if len(watches) > 1:
            total = sum(fracs) / len(fracs)
            etas = [w.eta(f) for w, f in zip(watches, fracs) if not w.finished()]
            slowest = max((e for e in etas if e is not None), default=None)
            out.append(f"■ overall  {bar(total)}   ETA {hms(slowest if etas else 0)}")
        sys.stdout.write("\n".join(out) + "\n")
        sys.stdout.flush()
        if all(w.finished() for w in watches):
            print("\nAll watched Kaggle sessions have ended: " + ", ".join(f"{w.slug}={w.status}" for w in watches))
            break
        time.sleep(2)


if __name__ == "__main__":
    main()
