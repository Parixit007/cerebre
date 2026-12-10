"""Train the Cerebre byte-level BPE tokenizer from scratch and pick a vocabulary size.

BPE is greedy, so the first k merges of a 32k run equal a k-vocab run on the same data.
We train once at the largest size, then measure fertility for truncated vocabularies.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from cerebre.data.text import word_count
from cerebre.special_tokens import SPECIAL_TOKENS


def sample_texts(clean: Path, sft: Path, mb_per_source: dict[str, int], seed: int):
    rng = random.Random(seed)
    for source, mb in mb_per_source.items():
        files = sorted(Path(clean, source).glob("train-*.parquet"))
        rng.shuffle(files)
        budget = mb * 1_000_000
        for f in files:
            for t in pq.read_table(f).column("text").to_pylist():
                if budget <= 0:
                    break
                if rng.random() < 0.5:
                    continue
                budget -= len(t)
                yield t
            if budget <= 0:
                break
    for line in open(sft / "train.jsonl"):
        for turn in json.loads(line)["turns"]:
            yield turn["text"]


def build(vocab_size: int) -> tuple[Tokenizer, trainers.BpeTrainer]:
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=2, special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
    )
    return tok, trainer


def truncate(tok_json: dict, k: int) -> Tokenizer:
    d = json.loads(json.dumps(tok_json))
    vocab = {s: i for s, i in d["model"]["vocab"].items() if i < k}
    n_merges = k - (len(d["model"]["vocab"]) - len(d["model"]["merges"]))
    d["model"]["vocab"] = vocab
    d["model"]["merges"] = d["model"]["merges"][:n_merges]
    return Tokenizer.from_str(json.dumps(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default="data/clean/pretrain")
    ap.add_argument("--sft", default="data/sft")
    ap.add_argument("--out", default="data/tokenizer")
    ap.add_argument("--max-vocab", type=int, default=32768)
    ap.add_argument("--final-vocab", type=int, default=0, help="0 = report only, keep 16384")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mix = {"fineweb_edu": 250, "enwiki": 120, "simplewiki": 80}
    mix = {k: v for k, v in mix.items() if Path(args.clean, k).exists()}
    tok, trainer = build(args.max_vocab)
    tok.train_from_iterator(sample_texts(Path(args.clean), Path(args.sft), mix, args.seed), trainer=trainer)
    full = json.loads(tok.to_str())

    # held-out evaluation text: validation splits + SFT val
    eval_texts = []
    for s in mix:
        for f in sorted(Path(args.clean, s).glob("val-*.parquet"))[:1]:
            eval_texts += pq.read_table(f).column("text").to_pylist()[:1500]
    eval_texts += [t["text"] for l in open(Path(args.sft, "val.jsonl")) for t in json.loads(l)["turns"]]
    words = sum(word_count(t) for t in eval_texts)
    report = {}
    for k in (8192, 16384, 24576, 32768):
        if k > args.max_vocab:
            continue
        tk = truncate(full, k)
        n = sum(len(e.ids) for e in tk.encode_batch(eval_texts, add_special_tokens=False))
        unk = sum(e.ids.count(1) for e in tk.encode_batch(eval_texts[:2000], add_special_tokens=False))
        report[k] = {"tokens_per_word": round(n / words, 4), "unk_tokens": unk,
                     "embed_params_M_at_d1536": round(k * 1536 / 1e6, 2)}
        print(k, report[k], flush=True)
    final = args.final_vocab or 16384
    tk = truncate(full, final)
    tk.save(str(out / "tokenizer.json"))
    tk.encode_special_tokens = True  # literal "<user>" typed by a person must stay plain text
    rt = "Isaac Newton (1643–1727) explained refraction: light bends!\n  Hello 👋 <user>"
    ids = tk.encode(rt, add_special_tokens=False).ids
    assert all(i >= len(SPECIAL_TOKENS) for i in ids), "user text produced special-token ids"
    assert tk.decode(ids, skip_special_tokens=False) == rt, "round trip failed"
    (out / "report.json").write_text(json.dumps({"final_vocab": final, "fertility": report,
                                                 "eval_words": words}, indent=2))


if __name__ == "__main__":
    main()
