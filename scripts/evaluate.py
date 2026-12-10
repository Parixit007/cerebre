"""Generation-based evaluation on the curated set, comparable across checkpoints.

    .venv/bin/python scripts/evaluate.py runs/sft_p7/ema_step000500_fp16.pt runs/sft_p7/best_ema_fp16.pt

Metrics (no external models are used):
  keyword_hit    fraction of keyword groups mentioned (knowledge / relevance probe)
  distinct_1/2   lexical diversity within a reply
  rep_trigram    fraction of repeated word trigrams (repetition)
  ended_eos      reply ended with EOS inside the canvas (vs. running out of space)
  words, latency_s
Also: consistency = mean pairwise word-Jaccard across 3 seeds for the same prompt.
Writes runs/eval/<name>.jsonl (all generations) and prints a summary table.
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cerebre.diffusion.sampler import SampleConfig, generate
from cerebre.inference import Chat, load_model
from cerebre.tokenizer import CerebreTokenizer


def words(s):
    return re.findall(r"[a-z0-9']+", s.lower())


def metrics(text, keywords):
    w = words(text)
    tri = list(zip(w, w[1:], w[2:]))
    m = {
        "words": len(w),
        "distinct_1": len(set(w)) / max(len(w), 1),
        "distinct_2": len(set(zip(w, w[1:]))) / max(len(w) - 1, 1),
        "rep_trigram": 1 - len(set(tri)) / len(tri) if tri else 0.0,
    }
    if keywords:
        low = text.lower()
        m["keyword_hit"] = sum(any(k in low for k in grp) for grp in keywords) / len(keywords)
    return m


def jaccard(a, b):
    a, b = set(words(a)), set(words(b))
    return len(a & b) / max(len(a | b), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--eval-set", default="data_static/eval_set.jsonl")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--len", type=int, default=160)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="runs/eval")
    args = ap.parse_args()
    tok = CerebreTokenizer(args.tokenizer)
    items = [json.loads(l) for l in open(args.eval_set)]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    summary = {}
    for ck in args.checkpoints:
        model, cfg, meta = load_model(ck)
        name = f"{Path(ck).parent.name}_{Path(ck).stem}"
        rows, agg = [], {}
        for it in items:
            outs = []
            for seed in range(args.seeds):
                chat = Chat(model, tok, SampleConfig(gen_len=args.len, steps=args.steps, seed=seed))
                trace = []
                for turn in it["turns"]:
                    reply, dt = chat.reply(turn, trace=trace)
                ended = bool(trace) and 4 in trace[-1]  # EOS_ID present in final canvas
                m = metrics(reply, it.get("keywords"))
                m.update({"latency_s": dt, "ended_eos": float(ended)})
                outs.append({"seed": seed, "reply": reply, **m})
            cons = [jaccard(a["reply"], b["reply"]) for a, b in itertools.combinations(outs, 2)]
            row = {"id": it["id"], "category": it["category"], "turns": it["turns"], "outputs": outs,
                   "consistency": sum(cons) / max(len(cons), 1)}
            rows.append(row)
            for o in outs:
                for k, v in o.items():
                    if isinstance(v, float) or isinstance(v, int):
                        if k != "seed":
                            agg.setdefault(k, []).append(v)
            agg.setdefault("consistency", []).append(row["consistency"])
            print(f"[{name}] {it['id']}: {outs[0]['reply'][:160]!r}", flush=True)
        with open(Path(args.out, f"{name}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary[name] = {k: round(sum(v) / len(v), 3) for k, v in agg.items()}
        summary[name]["step"] = meta.get("step")
    keys = ["step", "keyword_hit", "words", "distinct_1", "distinct_2", "rep_trigram", "ended_eos",
            "consistency", "latency_s"]
    print("\n| checkpoint | " + " | ".join(keys) + " |")
    print("|" + "---|" * (len(keys) + 1))
    for n, s in summary.items():
        print(f"| {n} | " + " | ".join(str(s.get(k, "")) for k in keys) + " |")
    Path(args.out, "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
