"""Terminal chat with Cerebre.

    .venv/bin/python scripts/chat.py runs/sft_p2/best_ema_fp16.pt [--show-steps]

Commands: /reset  /len N  /steps N  /temp X  /cfg X  /show  /quit
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cerebre.diffusion.sampler import SampleConfig
from cerebre.inference import Chat, load_model
from cerebre.tokenizer import CerebreTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--len", type=int, default=160)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--cfg", type=float, default=0.0)
    ap.add_argument("--show-steps", action="store_true", help="animate the denoising process")
    args = ap.parse_args()
    model, cfg, meta = load_model(args.checkpoint)
    tok = CerebreTokenizer(args.tokenizer)
    sc = SampleConfig(gen_len=args.len, steps=args.steps, temperature=args.temp, cfg_scale=args.cfg)
    chat = Chat(model, tok, sc)
    show = args.show_steps
    print(f"Cerebre ({model.num_params() / 1e6:.0f}M params, step {meta.get('step', '?')}). Type /quit to exit.\n")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text.startswith("/"):
            cmd, *rest = text.split()
            val = rest[0] if rest else None
            if cmd == "/quit":
                break
            elif cmd == "/reset":
                chat.reset(); print("(history cleared)")
            elif cmd == "/len" and val:
                sc.gen_len = int(val)
            elif cmd == "/steps" and val:
                sc.steps = int(val)
            elif cmd == "/temp" and val:
                sc.temperature = float(val)
            elif cmd == "/cfg" and val:
                sc.cfg_scale = float(val)
            elif cmd == "/show":
                show = not show
            print(f"(len={sc.gen_len} steps={sc.steps} temp={sc.temperature} cfg={sc.cfg_scale} show={show})")
            continue
        trace = [] if show else None
        reply, dt = chat.reply(text, trace)
        if show and trace:
            every = max(1, len(trace) // 12)
            for i, frame in enumerate(trace):
                if i % every == 0:
                    print(f"  step {i + 1:>3}: {chat.render(frame)[:300]}")
        print(f"cerebre> {reply}\n      ({dt:.1f}s)\n")


if __name__ == "__main__":
    main()
