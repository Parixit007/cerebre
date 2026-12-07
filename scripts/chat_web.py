"""Local web chat UI for Cerebre with a live view of the denoising process.

    .venv/bin/python scripts/chat_web.py            # then open http://127.0.0.1:7860
    .venv/bin/python scripts/chat_web.py --device cpu   # keep the GPU free for training

Works with any checkpoint, including early pretraining ones (which produce gibberish).
Only listens on 127.0.0.1 (this Mac) by default.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.3")  # small cap: training may share the GPU
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.25")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from cerebre.diffusion.sampler import SampleConfig, generate
from cerebre.inference import Chat, load_model
from cerebre.special_tokens import EOS_ID, MASK_ID
from cerebre.tokenizer import CerebreTokenizer

PAGE = ROOT / "cerebre" / "web" / "index.html"


def list_checkpoints() -> list[dict]:
    out = []
    for p in sorted((ROOT / "runs").glob("*/*.pt")):
        if p.name.endswith(".tmp"):
            continue
        kind = "full (raw or EMA)" if p.name == "ckpt_last.pt" else "EMA fp16"
        out.append({"path": str(p.relative_to(ROOT)), "run": p.parent.name, "name": p.name, "kind": kind,
                    "mtime": p.stat().st_mtime, "size_mb": round(p.stat().st_size / 1e6)})
    out.sort(key=lambda d: d["mtime"], reverse=True)
    return out


class State:
    def __init__(self, tok, device):
        self.tok, self.device = tok, device
        self.lock = threading.Lock()
        self.model = None
        self.info = {}

    def load(self, path: str, weights: str):
        t0 = time.time()
        if Path(path).name != "ckpt_last.pt":
            weights = "ema"  # fp16 snapshot files only contain EMA weights
        model, cfg, meta = load_model(ROOT / path, self.device, weights=weights)
        with self.lock:
            self.model = model
            if self.device == "mps":
                torch.mps.empty_cache()
            self.info = {"path": path, "weights": weights, "step": meta.get("step"),
                         "tokens_seen": meta.get("tokens_seen"), "stage": (cfg.train.stage if cfg else None),
                         "params_M": round(model.num_params() / 1e6, 1), "device": self.device,
                         "load_s": round(time.time() - t0, 1)}
        return self.info


def make_handler(state: State):
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            n = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = PAGE.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/status":
                self._json({"loaded": state.model is not None, **state.info})
            elif self.path == "/api/checkpoints":
                self._json(list_checkpoints())
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            try:
                req = self._body()
            except Exception:
                return self._json({"error": "bad json"}, 400)
            if self.path == "/api/load":
                try:
                    return self._json(state.load(req["path"], req.get("weights", "ema")))
                except Exception as e:
                    return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
            if self.path == "/api/generate":
                return self.generate(req)
            self._json({"error": "not found"}, 404)

        def generate(self, req):
            if state.model is None:
                return self._json({"error": "no model loaded"}, 400)
            s = req.get("settings", {})
            sc = SampleConfig(
                gen_len=int(s.get("gen_len", 160)), steps=int(s.get("steps", 64)),
                block_len=int(s.get("block_len", 32)), temperature=float(s.get("temperature", 0.7)),
                top_p=float(s.get("top_p", 0.9)), repetition_penalty=float(s.get("repetition_penalty", 1.2)),
                cfg_scale=float(s.get("cfg_scale", 0.0)), seed=s.get("seed"),
            )
            mode = req.get("mode", "chat")
            chat = Chat(state.model, state.tok, sc)
            if mode == "chat":
                chat.history = [{"role": t["role"], "text": t["text"]} for t in req.get("history", [])]
                chat.history.append({"role": "user", "text": req["message"]})
                budget = min(chat.max_context, state.model.cfg.max_seq_len - sc.gen_len)
                ctx = state.tok.encode_context(chat.history, budget)
            else:  # plain text continuation: what a pretraining checkpoint actually learned to do
                ctx = state.tok.encode(req["message"])

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            def send(event, data):
                self.wfile.write(f"event: {event}\ndata: {json.dumps(data)}\n\n".encode())
                self.wfile.flush()

            n_steps, eos_at = [0], [None]
            pending = []
            piece = {}  # token id -> display text (cached per request)

            def text_of(t):
                if t not in piece:
                    piece[t] = state.tok.decode([t])
                return piece[t]

            def on_commit(pos, toks, confs):
                pending.extend([p, t, round(c, 3)] for p, t, c in zip(pos, toks, confs))

            def on_step(frame, _):
                n_steps[0] += 1
                masked = sum(1 for t in frame if t == MASK_ID)
                if eos_at[0] is None and EOS_ID in frame:
                    eos_at[0] = frame.index(EOS_ID)
                commits = [[p, "" if t == EOS_ID else text_of(t), c, int(t == EOS_ID)] for p, t, c in pending]
                pending.clear()
                try:
                    send("step", {"step": n_steps[0], "commits": commits, "masked": masked, "eos_at": eos_at[0]})
                except (BrokenPipeError, ConnectionResetError):
                    raise InterruptedError

            try:
                send("start", {"total": min(sc.gen_len, state.model.cfg.max_seq_len - 2), "context_tokens": len(ctx),
                               "block_len": sc.block_len})
            except (BrokenPipeError, ConnectionResetError):
                return
            t0 = time.time()
            try:
                with state.lock:
                    ids = generate(state.model, ctx, sc, on_step=on_step, on_commit=on_commit)
                    if state.device == "mps":
                        torch.mps.synchronize()
                dt = time.time() - t0
                send("done", {"reply": state.tok.decode(ids).strip(), "seconds": round(dt, 2),
                              "steps": n_steps[0], "tokens": len(ids), "tok_s": round(len(ids) / max(dt, 1e-6), 1)})
            except InterruptedError:
                pass
            except Exception as e:
                try:
                    send("error", {"error": f"{type(e).__name__}: {e}"})
                except Exception:
                    pass

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="", help="default: most recent checkpoint under runs/")
    ap.add_argument("--weights", default="", choices=["", "ema", "raw"])
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    state = State(CerebreTokenizer(ROOT / args.tokenizer), args.device)
    ck = args.checkpoint or next((c["path"] for c in list_checkpoints()), "")
    if ck:
        # Very early in training the EMA average is still close to random init, so use raw weights.
        weights = args.weights or "ema"
        info = state.load(ck, weights)
        print(f"loaded {ck} ({weights} weights, step {info.get('step')}) on {args.device}")
    else:
        print("no checkpoint found under runs/ yet; the page can load one later")
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"Cerebre chat UI: http://{args.host}:{args.port}  (Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
