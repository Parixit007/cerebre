"""Kaggle CPU notebook: every book in PG-19 (Project Gutenberg books published before 1919, public domain) for the
700M model: novels, stories, history, science, travel, essays and more (~28,700 books, ~3.0B tokens in all).

Two copies run in parallel (4 vCPUs each): part A takes the even PG-19 shards, part B the odd ones.
Books are cut into ~1,600-token documents at paragraph breaks; 0.5% of books (whole books, chosen by ebook number)
go to validation.

Inputs : dataset <owner>/euno-code (code, tokenizer)
Output : /kaggle/working/tokens/pg19_{train,val}.bin + meta.json, pg19_books.csv (every book used), samples_pg19.txt
"""
import csv
import glob
import hashlib
import os
import random
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

PART = "A"
T0 = time.time()
VAL_FRAC = 0.005


def sh(cmd):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True)
    if r.returncode:
        raise SystemExit(f"failed ({r.returncode}): {cmd}")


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


def is_val(key: str) -> bool:
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < VAL_FRAC


def book_paragraphs(text: str):
    """PG-19 text is hard-wrapped at ~70 characters; rejoin lines into paragraphs."""
    for para in re.split(r"\n\s*\n", text):
        lines = [l.strip() for l in para.splitlines() if l.strip()]
        if lines:
            p = re.sub(r"[ \t ]+", " ", " ".join(lines)).strip().replace("_", "")
            if len(p) > 1:
                yield p


def pg19_docs(raw: Path, books: list):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files
    shards = sorted(f for f in list_repo_files("emozilla/pg19", repo_type="dataset")
                    if re.match(r"data/(train|validation|test)-\d+", f))
    mine = shards[0::2] if PART == "A" else shards[1::2]
    print(f"{len(shards)} PG-19 shards; part {PART} takes {len(mine)}", flush=True)
    for k, shard in enumerate(mine):
        path = hf_hub_download("emozilla/pg19", shard, repo_type="dataset", local_dir=str(raw))
        t = pq.read_table(path)
        cols = t.column_names
        n = 0
        for i in range(t.num_rows):
            text = t.column("text")[i].as_py()
            if len(text) < 20_000 or sum(c.isascii() for c in text[:20_000]) < 19_000:
                continue  # very short, or mostly non-English
            url = t.column("url")[i].as_py() if "url" in cols else ""
            m = re.search(r"/(\d+)/?$", url or "")
            ebook = m.group(1) if m else hashlib.md5(text[:2000].encode()).hexdigest()[:12]
            title = t.column("short_book_title")[i].as_py() if "short_book_title" in cols else ""
            books.append({"ebook": ebook, "title": (title or "")[:120],
                          "year": t.column("publication_date")[i].as_py() if "publication_date" in cols else ""})
            n += 1
            chunk, words, part = [], 0, 0
            for p in book_paragraphs(text):
                chunk.append(p)
                words += len(p.split())
                if words >= 1200:  # ~1,600-token documents, split at paragraph boundaries
                    yield "\n\n".join(chunk), f"pg/{ebook}/{part}"
                    chunk, words, part = [], 0, part + 1
            if words >= 150:
                yield "\n\n".join(chunk), f"pg/{ebook}/{part}"
        print(f"progress {k + 1}/{len(mine)} shards: {shard} {n} books (total {len(books):,}) | "
              f"{(time.time() - T0) / 60:.1f} min", flush=True)
        os.remove(path)


def write_source(name: str, docs, clean: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    (clean / name).mkdir(parents=True, exist_ok=True)
    bufs, counts, files, sample, seen = {"train": [], "val": []}, {"train": 0, "val": 0}, {"train": 0, "val": 0}, [], set()

    def flush(split):
        if bufs[split]:
            pq.write_table(pa.table({"text": bufs[split]}), clean / name / f"{split}-{files[split]:05d}.parquet",
                           compression="zstd")
            files[split] += 1
            bufs[split] = []

    for text, key in docs:
        h = hashlib.md5(text.encode()).digest()
        if h in seen:
            continue
        seen.add(h)
        split = "val" if is_val(key.rsplit("/", 1)[0]) else "train"  # whole books go to val, not pieces of them
        bufs[split].append(text)
        counts[split] += 1
        if len(sample) < 6 and split == "train" and random.random() < 0.0005:
            sample.append(text[:1500])
        if len(bufs[split]) >= 20_000:
            flush(split)
    flush("train"); flush("val")
    Path(f"/kaggle/working/tokens/samples_{name}.txt").write_text("\n\n=====\n\n".join(sample))
    print(f"{name}: {counts['train']:,} train / {counts['val']:,} val documents", flush=True)


def main():
    code = find_code()
    os.chdir(code)
    sh(f"{sys.executable} -m pip install -q tokenizers==0.23.2 huggingface_hub pyarrow")
    raw, clean, out = Path("/tmp/raw"), Path("/tmp/clean"), Path("/kaggle/working/tokens")
    out.mkdir(parents=True, exist_ok=True)
    books = []
    write_source("pg19", pg19_docs(raw, books), clean)
    with open(out / "pg19_books.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ebook", "title", "year"])
        w.writeheader()
        w.writerows(books)
    shutil.rmtree(raw, ignore_errors=True)
    sh(f"{sys.executable} scripts/tokenize_pretrain.py --clean {clean} --out {out} "
       f"--tokenizer data/tokenizer/tokenizer.json --sources pg19")
    shutil.rmtree(clean, ignore_errors=True)
    sh(f"ls -la {out} && cat {out}/meta.json")
    print(f"done in {(time.time() - T0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
