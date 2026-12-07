"""Tokenize cleaned pretraining text into flat uint16 token streams (documents separated by <eos>).

Output: data/tokens/pretrain/{source}_{split}.bin + meta.json
"""
from __future__ import annotations

import argparse
import json
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pyarrow.parquet as pq

from cerebre.special_tokens import EOS_ID
from cerebre.tokenizer import CerebreTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default="data/clean/pretrain")
    ap.add_argument("--out", default="data/tokens/pretrain")
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--sources", default="simplewiki,fineweb_edu,enwiki")
    args = ap.parse_args()
    tok = CerebreTokenizer(args.tokenizer)
    assert tok.vocab_size <= 65535
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    for source in args.sources.split(","):
        for split in ("train", "val"):
            files = sorted(Path(args.clean, source).glob(f"{split}-*.parquet"))
            if not files:
                continue
            path = out / f"{source}_{split}.bin"
            n_tok = n_doc = 0
            eos = np.array([EOS_ID], dtype=np.uint16)
            t0 = time.time()
            with open(path, "wb") as f:
                for k, fp in enumerate(files, 1):
                    texts = pq.read_table(fp).column("text").to_pylist()
                    # One large batch per file: the Rust tokenizer parallelises it across all cores.
                    ids = tok.encode_batch(texts)
                    parts = []
                    for doc in ids:
                        parts.append(np.asarray(doc, dtype=np.uint16))
                        parts.append(eos)
                    flat = np.concatenate(parts)
                    f.write(flat.tobytes())
                    n_tok += flat.size
                    n_doc += len(texts)
                    eta = (time.time() - t0) / k * (len(files) - k)
                    print(source, split, fp.name, f"{n_tok / 1e6:.1f}M tokens",
                          f"| file {k}/{len(files)} | ETA {eta / 60:.1f} min", flush=True)
            meta[f"{source}_{split}"] = {"tokens": n_tok, "docs": n_doc}
            meta_path.write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
