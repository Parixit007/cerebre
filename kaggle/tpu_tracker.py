"""Cerebre 700M on the Kaggle TPU: live tracker + automatic session chaining. Runs on the Mac.

    caffeinate -i .venv/bin/python kaggle/tpu_tracker.py           # watch, and push sessions automatically
    .venv/bin/python kaggle/tpu_tracker.py --no-auto                # watch only

Every 2 minutes:
  1. Before the first session: waits until every data notebook has finished, then pushes session 1.
  2. While a session is queued or running: how long it has waited / run, the session's time bar, an estimate of the
     tokens trained so far, and the live progress line if PROGRESS_TOPIC is set in kaggle/pretrain_tpu/run.py
     (Kaggle shows no logs of a running batch job).
  3. When a session ends: downloads only its small files (log, samples, stdout; never the 11 GB checkpoint), shows
     loss, validation, speed and a sample, and if the session made progress pushes the next one at once on the other
     notebook (euno-pretrain-tpu <-> euno-pretrain-tpu-b) with the finished session's output as its input. Kaggle
     allows one TPU job at a time and 9 h per session, so this keeps the queue occupied without a person in the loop.
     If a session made no progress, chaining stops and the tracker says why.
Before each push it uploads the code (euno-code dataset) if anything changed since the last upload.
State: runs/tpu_chain.json.  Session logs: runs/tpu_sessions/<n>/.  Ctrl-C stops the tracker, not the TPU job.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWNER = "parixitsinghbalot"
NOTEBOOKS = ["euno-pretrain-tpu", "euno-pretrain-tpu-b"]
DATA = ["euno-data-prep", "euno-data-prep-tpu", "euno-data-prep-books", "euno-data-prep-wiki-a",
        "euno-data-prep-wiki-b", "euno-data-prep-pg19-a", "euno-data-prep-pg19-b", "euno-data-prep-fineweb-c",
        "euno-data-prep-fineweb-d"]
SRC = ROOT / "kaggle" / "pretrain_tpu"
BUILD = ROOT / "kaggle" / "build" / "tpu_push"
KAGGLE = os.environ.get("KAGGLE_CMD", str(ROOT / ".venv" / "bin" / "kaggle"))
# Live progress channel (ntfy.sh topic). Kept in a git-ignored file, not in the public code: the tracker writes it
# into the copy of run.py it pushes. No file = live progress off.
TOPIC_FILE = Path(os.environ.get("CEREBRE_TOPIC_FILE", str(ROOT / "runs" / "ntfy_topic.txt")))
POLL_S = 120
PUSH_RETRY_S = 600
PARAMS = 704.7e6
TARGET_TOKENS = 20 * PARAMS  # compute-optimal (Chinchilla, ~20 tokens per parameter); training continues past it
WEEKLY_TPU_H = 20.0          # Kaggle's usual weekly TPU allowance (the account's Settings page has the exact number)
GUESS_TOK_S = 85_000         # until the first session has measured the real speed
DONE = {"COMPLETE", "ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED"}

G, Y, R, B, D, X = "\033[32m", "\033[33m", "\033[31m", "\033[1m", "\033[2m", "\033[0m"
SPARK = "▁▂▃▄▅▆▇█"


# ---------------------------------------------------------------------------------------------------------- Kaggle
def kg(args: list[str], timeout: float = 180) -> tuple[int, str]:
    try:
        r = subprocess.run([KAGGLE, *args], capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except (subprocess.TimeoutExpired, OSError) as e:
        return 1, f"{type(e).__name__}: {e}"


def status(kernel: str) -> str | None:
    """QUEUED / RUNNING / COMPLETE / ERROR / ..., or None if Kaggle can't be reached right now."""
    _, out = kg(["kernels", "status", f"{OWNER}/{kernel}"], timeout=60)
    m = re.search(r"KernelWorkerStatus\.([A-Z_]+)", out)
    return m.group(1) if m else None


def run_settings() -> dict:
    text = (SRC / "run.py").read_text()
    hours = re.search(r'CEREBRE_MAX_HOURS", "([\d.]+)"', text)
    topic = TOPIC_FILE.read_text().strip() if TOPIC_FILE.exists() else ""
    return {"hours": float(hours.group(1)) if hours else 8.75, "topic": topic}


def push(notebook: str, prev: str | None) -> tuple[bool, str]:
    """Push kaggle/pretrain_tpu/run.py as `notebook`, with the data notebooks (+ the previous session) as inputs."""
    meta = json.loads((SRC / "kernel-metadata.json").read_text())
    meta["id"], meta["title"] = f"{OWNER}/{notebook}", notebook
    meta["kernel_sources"] = [f"{OWNER}/{k}" for k in DATA] + ([f"{OWNER}/{prev}"] if prev else [])
    d = BUILD / notebook
    d.mkdir(parents=True, exist_ok=True)
    code = (SRC / "run.py").read_text()
    topic = run_settings()["topic"]
    if topic:
        assert re.fullmatch(r"[-_A-Za-z0-9]{8,64}", topic), "bad ntfy topic"
        code, n = re.subn(r'^PROGRESS_TOPIC = ""', f'PROGRESS_TOPIC = "{topic}"', code, flags=re.M)
        assert n == 1, "PROGRESS_TOPIC line not found in run.py"
    (d / "run.py").write_text(code)
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    rc, out = kg(["kernels", "push", "-p", str(d)], timeout=300)
    return ("successfully pushed" in out), out.splitlines()[-1] if out else f"exit {rc}"


def code_fingerprint() -> str:
    """Hash of everything kaggle/build_code_dataset.py packages (paths + contents), to upload only on change."""
    import hashlib
    sys.path.insert(0, str(ROOT / "kaggle"))
    import build_code_dataset as b
    h = hashlib.sha256()
    files = [p for d in b.INCLUDE_DIRS for p in sorted((ROOT / d).rglob("*"))
             if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"]
    for p in files + [ROOT / f for f in b.INCLUDE_FILES]:
        h.update(str(p.relative_to(ROOT)).encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def upload_code(st: dict) -> tuple[bool, str]:
    """Before a push: if the code changed since the last upload, rebuild and upload the euno-code dataset and wait
    until Kaggle serves the new version (the session reads its code from there)."""
    fp = code_fingerprint()
    if st.get("code_hash") == fp:
        return True, "code unchanged"
    r = subprocess.run([sys.executable, str(ROOT / "kaggle" / "build_code_dataset.py")], capture_output=True, text=True)
    if r.returncode:
        return False, "build_code_dataset failed: " + (r.stderr or r.stdout)[-200:]
    t0 = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    rc, out = kg(["datasets", "version", "-p", str(ROOT / "kaggle" / "build" / "euno-code"), "-m",
                  "tracker: code update before a session"], timeout=600)
    if "successful" not in out.lower() and "being created" not in out.lower():
        return False, "code upload failed: " + out[-200:]
    for _ in range(60):  # up to 10 minutes for Kaggle to process the new version
        time.sleep(10)
        _, files = kg(["datasets", "files", f"{OWNER}/euno-code"], timeout=60)
        dates = re.findall(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", files)
        if any(dt.datetime.fromisoformat(d) >= t0 - dt.timedelta(seconds=5) for d in dates):
            st["code_hash"] = fp
            return True, "code uploaded"
    return False, "new code version not visible on Kaggle after 10 min"


def fetch(notebook: str, dst: Path) -> bool:
    """Only the small files of the latest run (log, samples, stdout + Kaggle's own log)."""
    dst.mkdir(parents=True, exist_ok=True)
    rc, _ = kg(["kernels", "output", f"{OWNER}/{notebook}", "-p", str(dst), "--file-pattern",
                r"(log\.jsonl|samples\.jsonl|stdout\.txt)$"], timeout=600)
    return rc == 0 and any(dst.rglob("log.jsonl"))


def live_messages(topic: str) -> list[dict]:
    if not topic:
        return []
    try:  # curl, not urllib: the python.org Python on macOS doesn't use the system's certificates
        r = subprocess.run(["curl", "-s", "--max-time", "15", f"https://ntfy.sh/{topic}/json?poll=1&since=12h"],
                           capture_output=True, text=True, timeout=20)
        return [m for m in map(json.loads, r.stdout.splitlines()) if m.get("event") == "message"]
    except Exception:
        return []


def notify(text: str):
    """macOS notification (best effort)."""
    subprocess.run(["osascript", "-e", f'display notification "{text}" with title "Cerebre 700M"'],
                   capture_output=True)


# ------------------------------------------------------------------------------------------------------------ logs
def read_log(path: Path) -> list[dict]:
    out = []
    for line in open(path, errors="ignore"):
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def summarize(sess_dir: Path, prev_lines: int) -> dict:
    """Numbers for one finished session. Its log.jsonl starts as a copy of the previous session's (prev_lines lines),
    so this session's own events are the lines after that."""
    logs = list(sess_dir.rglob("log.jsonl"))
    if not logs:
        return {}
    ev = read_log(logs[0])
    mine = ev[prev_lines:]
    steps = [d for d in mine if "loss" in d and "step" in d]
    evals = [d for d in ev if d.get("event") == "eval" and not d.get("at_start")]
    ckpt = [d["step"] for d in ev if d.get("event") in ("checkpoint", "stopped")]  # whole run: last saved step
    speeds = sorted(d["tok_s_wall"] for d in steps[3:] if d.get("tok_s_wall"))
    samples = [d for d in mine if d.get("event") == "samples"]
    out_txt = "".join(p.read_text(errors="ignore") for p in sess_dir.rglob("stdout.txt"))
    return {
        "log_lines": len(ev),
        "step_start": mine[0].get("step", 0) if mine else (max(ckpt) if ckpt else 0),
        "step_end": max(ckpt) if ckpt else 0,
        "tokens_end": max([d.get("tokens_seen", 0) for d in ev] or [0]),
        "tok_s": speeds[len(speeds) // 2] if speeds else None,
        "val": evals[-1]["val_ema"]["nelbo"] if evals else None,
        "val_step": evals[-1]["step"] if evals else None,
        "losses": [d["loss"] for d in ev if "loss" in d and "step" in d],
        "vals": [(d["step"], d["val_ema"]["nelbo"]) for d in evals],
        "sample": (samples[-1]["step"], samples[-1]["first"]) if samples else None,
        "micro": next((d.get("grad_accum") for d in mine if d.get("event") in ("start", "resumed")), None),
        "oom": bool(re.search(r"RESOURCE_EXHAUSTED|out of memory", out_txt, re.I)),
    }


# --------------------------------------------------------------------------------------------------------- display
def bar(frac: float, width: int = 30) -> str:
    frac = min(max(frac, 0.0), 1.0)
    full = int(frac * width)
    part = " ▏▎▍▌▋▊▉"[int((frac * width - full) * 8)] if full < width else ""
    return f"{G}{'█' * full}{part}{X}{D}{'░' * (width - full - (1 if part else 0))}{X}"


def spark(vals: list[float], width: int = 40) -> str:
    if len(vals) < 2:
        return ""
    step = max(1, len(vals) // width)
    vals = [sum(vals[i:i + step]) / len(vals[i:i + step]) for i in range(0, len(vals), step)][-width:]
    lo, hi = min(vals), max(vals)
    return "".join(SPARK[int((v - lo) / (hi - lo + 1e-9) * (len(SPARK) - 1))] for v in vals)


def hm(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 3600}h {sec % 3600 // 60:02d}m"


def iso(t: float) -> str:
    return dt.datetime.fromtimestamp(t).isoformat(timespec="seconds")


def ts(s: str | None) -> float | None:
    return dt.datetime.fromisoformat(s).timestamp() if s else None


def week_start() -> float:
    """Kaggle quotas reset on Saturday 00:00 UTC."""
    now = dt.datetime.now(dt.timezone.utc)
    sat = (now - dt.timedelta(days=(now.weekday() - 5) % 7)).replace(hour=0, minute=0, second=0, microsecond=0)
    return sat.timestamp()


def render(st: dict, data: dict, live: list[dict], settings: dict, note: str) -> str:
    now = time.time()
    sess = st["sessions"]
    done = [s for s in sess if s.get("ended")]
    last = next((s for s in reversed(done) if s.get("summary")), None)
    sm = last["summary"] if last else {}
    tokens, step = sm.get("tokens_end", 0), sm.get("step_end", 0)
    tok_s = next((s["summary"]["tok_s"] for s in reversed(done) if s.get("summary", {}).get("tok_s")), None)
    cur = sess[-1] if sess and not sess[-1].get("ended") else None
    run_s = (now - ts(cur["started"])) if cur and cur.get("started") else 0
    est_now = tokens + run_s * (tok_s or GUESS_TOK_S) if cur and cur.get("started") else tokens
    wk = week_start()
    used_h = sum((min(ts(s["ended"]) if s.get("ended") else now, now) - max(ts(s["started"]), wk)) / 3600
                 for s in sess if s.get("started") and (ts(s["ended"]) if s.get("ended") else now) > wk)

    L = [f"{B}Cerebre 700M · Kaggle TPU v5e-8{X}   {time.strftime('%a %H:%M')}   "
         f"{'auto-continue ' + (G + 'on' if st.get('auto') else Y + 'off') + X}",
         "─" * 78]
    est = " (est.)" if cur and cur.get("started") else ""
    L.append(f"Trained       {B}{est_now / 1e9:5.2f}B tokens{X}{est}  {bar(est_now / TARGET_TOKENS)} "
             f"{100 * est_now / TARGET_TOKENS:4.1f}% of {TARGET_TOKENS / 1e9:.0f}B")
    L.append(f"{D}              {TARGET_TOKENS / 1e9:.0f}B = compute-optimal for 705M parameters; training continues past it{X}")
    if last:
        v = f"{sm['val']:.3f} at step {sm['val_step']:,}" if sm.get("val") else "-"
        L.append(f"Steps         {step:,}    validation (EMA) {v}")
        if sm.get("losses"):
            L.append(f"Loss          {spark(sm['losses'])}  {sm['losses'][0]:.2f} → {sm['losses'][-1]:.2f}")
        if len(sm.get("vals", [])) > 1:
            L.append(f"Validation    {spark([v for _, v in sm['vals']])}  {sm['vals'][0][1]:.2f} → {sm['vals'][-1][1]:.2f}")
    L.append(f"TPU time      ~{used_h:.1f} of ~{WEEKLY_TPU_H:.0f} h this week {D}(estimate; resets Sat 05:30 IST){X}")
    L.append("")

    if not sess:
        ready = sum(1 for k in DATA if data.get(k) == "COMPLETE")
        L.append(f"{B}Waiting for data{X}  {ready}/{len(DATA)} notebooks done  {bar(ready / len(DATA), 20)}")
        for k in DATA:
            s = data.get(k) or "?"
            c = G if s == "COMPLETE" else R if s == "ERROR" else Y
            L.append(f"   {c}{'✓' if s == 'COMPLETE' else '✗' if s == 'ERROR' else '…'}{X} {k:28s} {s.lower()}")
        L.append(f"{D}   Session 1 is pushed as soon as all of them are done.{X}")
    elif cur:
        L.append(f"{B}Now: session {cur['n']}{X} on {cur['notebook']}")
        if not cur.get("started"):
            waited = now - ts(cur["pushed"])
            prev = [hm(ts(s["started"]) - ts(s["pushed"])) for s in sess if s.get("started") and s is not cur]
            L.append(f"   {Y}QUEUED{X}   waiting {hm(waited)}" + (f"   {D}(earlier waits: {', '.join(prev[-4:])}){X}"
                                                                 if prev else ""))
        else:
            total = settings["hours"] * 3600
            L.append(f"   {G}RUNNING{X}  {hm(run_s)} of {hm(total)}  {bar(run_s / total, 26)}  "
                     f"ends ~{time.strftime('%a %H:%M', time.localtime(ts(cur['started']) + total))}")
            L.append(f"   ≈ +{run_s * (tok_s or GUESS_TOK_S) / 1e9:.2f}B tokens this session "
                     f"{D}(at {(tok_s or GUESS_TOK_S) / 1e3:.0f}k tokens/s{'' if tok_s else ', a guess until measured'}){X}")
        if live:
            m = live[-1]
            L.append(f"   live: {m['message']}  {D}({hm(now - m['time'])} ago){X}")
        elif not settings["topic"]:
            L.append(f"   {D}live numbers: off (Kaggle shows a running job's log only when it ends){X}")
    elif st.get("pending_push"):
        L.append(f"{Y}Next session not pushed yet:{X} {st.get('push_error', '')}  {D}(retrying every 10 min){X}")
    elif st.get("stopped_reason"):
        L.append(f"{R}Chaining stopped:{X} {st['stopped_reason']}")

    if done:
        L += ["", f"{B}Sessions{X}", f"   {'#':>2}  {'notebook':19s} {'queued':>8s} {'ran':>8s}  {'steps':>17s}  "
              f"{'tokens':>7s}  {'val':>6s}  {'tok/s':>6s}  result"]
        for s in sess[-8:]:
            q = hm(ts(s["started"]) - ts(s["pushed"])) if s.get("started") else "-"
            r_ = hm(ts(s["ended"]) - ts(s["started"])) if s.get("ended") and s.get("started") else "-"
            m = s.get("summary") or {}
            steps = f"{m.get('step_start', 0):,} → {m.get('step_end', 0):,}" if m else "-"
            L.append(f"   {s['n']:>2}  {s['notebook']:19s} {q:>8s} {r_:>8s}  {steps:>17s}  "
                     f"{m.get('tokens_end', 0) / 1e9:6.2f}B  {m['val'] if m.get('val') else 0:6.3f}  "
                     f"{(m.get('tok_s') or 0) / 1e3:5.0f}k  {s.get('status', '').lower() if s.get('ended') else 'now'}")
    if last and sm.get("sample"):
        step_s, smp = sm["sample"]
        txt = " ".join(smp["output"].split())[:150]
        L += ["", f"{B}Sample{X} at step {step_s:,}:  {D}{smp['prompt']}{X} {txt}"]
    if note:
        L += ["", note]
    L += ["", f"{D}State: runs/tpu_chain.json · logs: runs/tpu_sessions/ · Ctrl-C stops this tracker, "
              f"not the TPU job{X}"]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------------------ main
def step_once(st: dict, args, data: dict, now: float) -> str:
    """Advance the state machine by one poll. Returns a note for the screen."""
    sess = st["sessions"]
    if not sess:
        for k in DATA:
            if data.get(k) != "COMPLETE":
                s = status(k)
                if s:
                    data[k] = s
        if any(data.get(k) == "ERROR" for k in DATA):
            return f"{R}A data notebook failed: fix it before session 1 can start.{X}"
        if all(data.get(k) == "COMPLETE" for k in DATA) and st.get("auto"):
            ok, msg = upload_code(st)
            if not ok:
                return f"{R}{msg}{X}"
            ok, msg = push(NOTEBOOKS[0], None)
            if ok:
                sess.append({"n": 1, "notebook": NOTEBOOKS[0], "prev": None, "pushed": iso(now)})
                notify("Data ready: session 1 pushed to the TPU queue")
                return f"{G}Pushed session 1.{X}"
            return f"{R}Push failed:{X} {msg}"
        return ""

    cur = sess[-1]
    if not cur.get("ended"):
        s = status(cur["notebook"])
        if s is None:
            return f"{D}Kaggle not reachable right now; will try again.{X}"
        if s == "RUNNING" and not cur.get("started"):
            cur["started"] = iso(now)
            notify(f"Session {cur['n']} started on the TPU")
        if s in DONE:
            cur["started"] = cur.get("started") or iso(now)  # left the queue and finished between two polls
            cur["ended"], cur["status"] = iso(now), s
            d = Path(args.state).parent / "tpu_sessions" / str(cur["n"])
            prev = next((p["summary"] for p in reversed(sess[:-1]) if p.get("summary")), {})
            prev_end = prev.get("step_end", 0)
            cur["summary"] = summarize(d, prev.get("log_lines", 0)) if fetch(cur["notebook"], d) else {}
            progress = cur["summary"].get("step_end", 0) > prev_end
            m = cur["summary"]
            notify(f"Session {cur['n']} ended: step {m.get('step_end', 0):,}, "
                   f"val {m.get('val') or 0:.3f}" if progress else f"Session {cur['n']} ended without progress")
            if not progress:
                st["stopped_reason"] = (f"session {cur['n']} ended ({s.lower()}) without new steps; "
                                        f"see runs/tpu_sessions/{cur['n']}/ and Kaggle's log")
                return ""
            if st.get("auto"):
                st["pending_push"], st["next_try"] = True, 0
        cur["status"] = s
    if st.get("pending_push") and now >= st.get("next_try", 0):
        nb = NOTEBOOKS[(NOTEBOOKS.index(cur["notebook"]) + 1) % 2]
        ok, msg = upload_code(st)
        if ok:
            ok, msg = push(nb, cur["notebook"])
        if ok:
            sess.append({"n": cur["n"] + 1, "notebook": nb, "prev": cur["notebook"], "pushed": iso(now)})
            st["pending_push"], st["push_error"] = False, ""
            return f"{G}Pushed session {cur['n'] + 1} on {nb}.{X}"
        st["push_error"], st["next_try"] = msg, now + PUSH_RETRY_S
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-auto", action="store_true", help="watch only, never push")
    ap.add_argument("--once", action="store_true", help="one poll, print, exit (for testing)")
    ap.add_argument("--state", default=str(ROOT / "runs" / "tpu_chain.json"))
    args = ap.parse_args()
    state_path = Path(args.state)
    st = json.loads(state_path.read_text()) if state_path.exists() else {"sessions": []}
    st["auto"] = not args.no_auto
    data: dict = {}
    while True:
        now = time.time()
        note = ""
        try:
            note = step_once(st, args, data, now)
        except Exception as e:  # network trouble etc.: keep tracking
            note = f"{R}tracker error:{X} {type(e).__name__}: {str(e)[:120]}"
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(st, indent=1))
        settings = run_settings()
        screen = render(st, data, live_messages(settings["topic"]), settings, note)
        if args.once:
            print(screen)
            return
        sys.stdout.write("\033[2J\033[H" + screen + "\n")
        sys.stdout.flush()
        try:
            time.sleep(POLL_S)
        except KeyboardInterrupt:
            print("\ntracker stopped (the TPU job is not affected)")
            return


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\ntracker stopped (the TPU job is not affected)")
