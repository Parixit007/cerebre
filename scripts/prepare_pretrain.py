"""Clean, filter, deduplicate and split the pretraining corpora.

Input : data/raw/{fineweb_edu,enwiki,simplewiki}/**.parquet
Output: data/clean/pretrain/{source}/{split}-NNNNN.parquet  (column: text)
        data/clean/pretrain/stats.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pyarrow as pa
import pyarrow.parquet as pq

from cerebre.data.text import normalize, quality_ok, split_bucket, word_count

WIKI_STOP_HEADINGS = {
    "References", "See also", "External links", "Notes", "Further reading", "Sources",
    "Bibliography", "Footnotes", "Citations", "Related pages", "Other websites", "Notes and references",
    "References and notes", "Works cited", "Gallery",
}
# enwikifull: whole articles (up to the reference sections), for the 500M model; same validation articles as enwiki
MAX_WORDS = {"enwiki": 400, "enwikifull": 10**7, "simplewiki": 1000, "fineweb_edu": 100_000}
VAL_FRAC = 0.005


def clean_wiki(title: str, text: str, max_words: int) -> tuple[str | None, str]:
    if title.startswith(("List of", "Lists of")) or "(disambiguation)" in title:
        return None, "list_or_disambig"
    if "may refer to:" in text[:400] or "may also refer to:" in text[:400]:
        return None, "list_or_disambig"
    kept, n = [], 0
    for line in text.split("\n"):
        s = line.strip()
        if s in WIKI_STOP_HEADINGS:
            break
        w = word_count(s)
        if n + w > max_words and n > 0:
            break
        kept.append(line)
        n += w
    body = normalize("\n".join(kept))
    return f"{title}\n\n{body}", "ok"


def process_rows(args):
    source, rows = args
    out, reasons = [], collections.Counter()
    for r in rows:
        if source in ("enwiki", "enwikifull", "simplewiki"):
            text, why = clean_wiki(r["title"], r["text"], MAX_WORDS[source])
            key = f"{source.replace('enwikifull', 'enwiki')}:{r['id']}"
            min_words = 40
        else:
            text, why = normalize(r["text"]), "ok"
            key = f"{source}:{r['id']}"
            min_words = 50
        if text is None:
            reasons[why] += 1
            continue
        ok, why = quality_ok(text, min_words=min_words)
        if not ok:
            reasons[why] += 1
            continue
        h = int(hashlib.md5(text.lower().encode()).hexdigest()[:16], 16)
        out.append((h, split_bucket(key, VAL_FRAC), text))
    return out, reasons


def columns(source: str) -> list[str]:
    return ["id", "title", "text"] if source != "fineweb_edu" else ["id", "text"]


def process_task(task):
    """Worker reads its own row groups (no parent-process bottleneck), cleans them, returns survivors."""
    source, path, rg_start, rg_end = task
    rows = pq.ParquetFile(path).read_row_groups(range(rg_start, rg_end), columns=columns(source)).to_pylist()
    out, reasons = process_rows((source, rows))
    return path, len(rows), out, reasons


def make_tasks(files: list[Path], source: str, groups_per_task: int = 5):
    tasks, rows_per_file = [], {}
    for f in files:
        md = pq.ParquetFile(f).metadata
        rows_per_file[str(f)] = md.num_rows
        for a in range(0, md.num_row_groups, groups_per_task):
            tasks.append((source, str(f), a, min(a + groups_per_task, md.num_row_groups)))
    return tasks, rows_per_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/clean/pretrain")
    ap.add_argument("--sources", default="simplewiki,enwiki,fineweb_edu")
    ap.add_argument("--workers", type=int, default=min(64, os.cpu_count() or 8))
    ap.add_argument("--max-files", type=int, default=0, help="per source; enwiki shards are ordered by article age")
    args = ap.parse_args()
    out_root = Path(args.out)
    seen: set[int] = set()
    stats = {}
    for source in args.sources.split(","):
        files = sorted(Path(args.raw, source).rglob("*.parquet"))
        files = [f for f in files if ".cache" not in f.parts]
        if args.max_files:
            files = files[:args.max_files]
        st = collections.Counter()
        writers: dict[str, list[str]] = {"train": [], "val": []}
        shard_idx = collections.Counter()
        (out_root / source).mkdir(parents=True, exist_ok=True)

        def flush(split, force=False):
            buf = writers[split]
            if buf and (force or len(buf) >= 50_000):
                p = out_root / source / f"{split}-{shard_idx[split]:05d}.parquet"
                pq.write_table(pa.table({"text": buf}), p, compression="zstd")
                shard_idx[split] += 1
                writers[split] = []

        tasks, rows_per_file = make_tasks(files, source)
        total_rows, done_rows = sum(rows_per_file.values()), 0
        left = {f: sum(1 for t in tasks if t[1] == f) for f in rows_per_file}
        t_src, t_print = time.time(), 0.0
        print(f"progress {source} 0/{total_rows} rows (0.0%) | {len(files)} files, {len(tasks)} tasks, "
              f"{args.workers} workers", flush=True)
        with Pool(args.workers) as pool:
            for path, n_rows, out, reasons in pool.imap(process_task, tasks, chunksize=1):
                done_rows += n_rows
                left[path] -= 1
                st.update({f"drop_{k}": v for k, v in reasons.items()})
                for h, split, text in out:
                    st["seen"] += 1
                    if h in seen:
                        st["drop_exact_dup"] += 1
                        continue
                    seen.add(h)
                    writers[split].append(text)
                    st[f"kept_{split}"] += 1
                    if st[f"kept_{split}"] % 50 == 0:  # sample 1/50 docs for a cheap word estimate
                        st[f"words_{split}"] += word_count(text)
                    flush(split)
                now = time.time()
                if now - t_print > 20 or done_rows == total_rows:
                    rate = done_rows / max(now - t_src, 1e-6)
                    eta = (total_rows - done_rows) / max(rate, 1e-6)
                    print(f"progress {source} {done_rows}/{total_rows} rows ({100 * done_rows / total_rows:.1f}%) "
                          f"| {rate:,.0f} rows/s | ETA {eta / 60:.1f} min", flush=True)
                    t_print = now
                if left[path] == 0:  # every task of this file is done
                    print(source, Path(path).name, dict(st), flush=True)
        flush("train", True)
        flush("val", True)
        st["words_train_estimate"] = st.pop("words_train", 0) * 50
        st["words_val_estimate"] = st.pop("words_val", 0) * 50
        stats[source] = dict(st)
    Path(out_root, f"stats_{args.sources.replace(',', '_')}.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
