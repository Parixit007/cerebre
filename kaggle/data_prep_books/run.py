"""Kaggle CPU notebook (euno-data-prep-books): extra high-quality text.

Sources (all legal to train on):
  fineweb_hq  FineWeb-Edu pages with the top educational scores (int_score >= 4) from shards 006-007. The 700M
              mix uses it at 5%; the same pages are also in euno-data-prep-fineweb-c (shards 6-9), so this works
              as an upsample of the best pages.
  openstax    OpenStax textbooks (English), CNXML from github.com/openstax/osbooks-*; only collections whose
              licence is CC BY (no NC/ND) are kept. Not in the 700M mix.
  books       a random sample of PG-19 books. Not in the 700M mix (euno-data-prep-pg19-a/b have every PG-19 book).

Inputs : dataset <owner>/euno-code (code, trained tokenizer)
Output : /kaggle/working/tokens/{openstax,books,fineweb_hq}_{train,val}.bin + meta.json + samples_*.txt
"""
import glob
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

T0 = time.time()
OPENSTAX_REPOS = [  # English textbooks only (Spanish/Polish editions and the playground repo are skipped)
    "additive-manufacturing", "american-government", "anatomy-physiology", "astronomy", "biology-bundle",
    "business-ethics", "business-law", "calculus-bundle", "chemistry-bundle", "college-algebra-bundle",
    "college-physics-bundle", "college-success-bundle", "contemporary-mathematics", "entrepreneurship",
    "foundations-information-systems", "introduction-anthropology", "introduction-business",
    "introduction-intellectual-property", "introduction-philosophy", "introduction-political-science",
    "introduction-python-programming", "introduction-sociology", "introductory-statistics-bundle",
    "life-liberty-and-pursuit-happiness", "lifespan-development", "microbiology", "neuroscience",
    "nursing-external-bundle", "organic-chemistry", "physics", "prealgebra-bundle", "principles-accounting-bundle",
    "principles-data-science", "principles-economics-bundle", "principles-finance", "principles-marketing",
    "principles-of-management-bundle", "psychology", "statistics", "university-physics-bundle", "us-history",
    "workplace-software-skills", "world-history", "writing-guide",
]
PG19_SHARD = "data/train-00000-of-00023-5263dc4323e881d2.parquet"
PG19_BOOKS = 1100            # ~111M tokens
FINEWEB_SHARDS = [6, 7]
CN, MM = "{http://cnx.rice.edu/cnxml}", "{http://www.w3.org/1998/Math/MathML}"


def sh(cmd, **kw):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, **kw)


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


def is_val(key: str, frac: float = 0.01) -> bool:
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


def norm(s: str) -> str:
    return re.sub(r"[ \t ]+", " ", s).strip()


# ---------------------------------------------------------------- OpenStax (CNXML -> plain text)
def local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def math_text(e) -> str:
    """Linearise MathML: x^2, a_i, (a)/(b), sqrt(x)."""
    t, k = local(e.tag), list(e)
    if t in ("annotation", "annotation-xml"):
        return ""
    if t in ("mi", "mn", "mo", "mtext", "ms"):
        return (e.text or "").strip()
    if t == "semantics":
        return math_text(k[0]) if k else ""
    if t == "msup" and len(k) == 2:
        return f"{math_text(k[0])}^{wrap(math_text(k[1]))}"
    if t == "msub" and len(k) == 2:
        return f"{math_text(k[0])}_{wrap(math_text(k[1]))}"
    if t == "msubsup" and len(k) == 3:
        return f"{math_text(k[0])}_{wrap(math_text(k[1]))}^{wrap(math_text(k[2]))}"
    if t == "mfrac" and len(k) == 2:
        return f"({math_text(k[0])})/({math_text(k[1])})"
    if t == "msqrt":
        return f"sqrt({''.join(math_text(c) for c in k)})"
    if t == "mroot" and len(k) == 2:
        return f"root{wrap(math_text(k[1]))}({math_text(k[0])})"
    return " ".join(x for x in (math_text(c) for c in k) if x) if t == "mtable" else "".join(math_text(c) for c in k)


def wrap(s: str) -> str:
    return s if len(s) <= 1 else f"({s})"


def inline(e) -> str:
    out = [e.text or ""]
    for ch in e:
        t = local(ch.tag)
        if ch.tag.startswith(MM) and t == "math":
            out.append(" " + math_text(ch) + " ")
        elif t in ("media", "image", "figure", "table", "iframe", "object"):
            pass
        elif t == "newline":
            out.append(" ")
        else:
            out.append(inline(ch))
        out.append(ch.tail or "")
    return "".join(out)


def walk(e, out: list):
    for ch in e:
        t = local(ch.tag)
        if "teacher" in (ch.get("class") or ""):  # notes for teachers, not textbook content
            continue
        if t in ("para", "title", "caption"):
            s = norm(inline(ch))
            if s:
                out.append(s)
        elif t == "item":
            s = norm(inline(ch))
            if s:
                out.append("- " + s)
        elif t == "definition":
            term = ch.find(f"{CN}term")
            meaning = ch.find(f"{CN}meaning")
            if term is not None and meaning is not None:
                out.append(f"{norm(inline(term))}: {norm(inline(meaning))}")
        elif t in ("table", "media", "image", "metadata"):
            continue
        elif t == "figure":
            cap = ch.find(f".//{CN}caption")
            if cap is not None and norm(inline(cap)):
                out.append(norm(inline(cap)))
        else:
            walk(ch, out)


def cnxml_to_text(path: Path) -> tuple[str, str]:
    root = ET.parse(path).getroot()
    title_el = root.find(f"{CN}title")
    title = norm(inline(title_el)) if title_el is not None else ""
    content = root.find(f"{CN}content")
    blocks = []
    if content is not None:
        walk(content, blocks)
    body = "\n\n".join(blocks)
    body = re.sub(r"\n\n(- [^\n]+)", r"\n\1", body)  # list items on consecutive lines
    return title, body


def openstax_docs(work: Path):
    stats = {"repos": 0, "collections_kept": [], "collections_skipped": [], "modules": 0}
    for repo in OPENSTAX_REPOS:
        dst = work / repo
        url = f"https://github.com/openstax/osbooks-{repo}.git"
        ok = sh(f"git clone -q --depth 1 --filter=blob:none --sparse {url} {dst} && cd {dst} && "
                f"git sparse-checkout set --no-cone '/collections/*' '/modules/*/index.cnxml'", check=False)
        if ok.returncode != 0:
            print("clone failed:", repo, flush=True)
            continue
        stats["repos"] += 1
        for col in sorted((dst / "collections").glob("*.xml")):
            text = col.read_text(errors="ignore")
            lic = re.search(r'license[^>]*url="([^"]+)"', text)
            lic = lic.group(1) if lic else ""
            name = col.stem.replace(".collection", "")
            if "/by/" not in lic:  # keep CC BY only (drops by-nc-sa, by-nd, unknown)
                stats["collections_skipped"].append(f"{name} ({lic or 'no licence'})")
                continue
            title = re.search(r"<md:title>([^<]+)</md:title>", text)
            book = title.group(1).strip() if title else name
            stats["collections_kept"].append(book)
            for mid in re.findall(r'<col:module document="(m\d+)"', text):
                f = dst / "modules" / mid / "index.cnxml"
                if not f.exists():
                    continue
                try:
                    mtitle, body = cnxml_to_text(f)
                except ET.ParseError:
                    continue
                if len(body.split()) < 60:
                    continue
                stats["modules"] += 1
                yield f"{book}: {mtitle}\n\n{body}", f"{name}/{mid}"
        shutil.rmtree(dst, ignore_errors=True)
    print("openstax:", json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in stats.items()}), flush=True)
    Path("/kaggle/working/tokens").mkdir(parents=True, exist_ok=True)
    Path("/kaggle/working/tokens/openstax_collections.json").write_text(json.dumps(stats, indent=1))


# ---------------------------------------------------------------- Project Gutenberg books (PG-19)
def book_paragraphs(text: str):
    """PG-19 text is hard-wrapped at ~70 characters; rejoin lines into paragraphs."""
    for para in re.split(r"\n\s*\n", text):
        lines = [l.strip() for l in para.splitlines() if l.strip()]
        if not lines:
            continue
        p = norm(" ".join(lines)).replace("_", "")
        if len(p) > 1:
            yield p


def book_docs(raw: Path):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("emozilla/pg19", PG19_SHARD, repo_type="dataset", local_dir=str(raw / "pg19"))
    t = pq.read_table(path, columns=["short_book_title", "publication_date", "text"])
    rows = list(range(t.num_rows))
    random.Random(0).shuffle(rows)
    titles, years, texts = t.column(0).to_pylist(), t.column(1).to_pylist(), t.column(2)
    kept = 0
    for i in rows:
        if kept >= PG19_BOOKS:
            break
        text = texts[i].as_py()
        if len(text) < 20_000 or sum(c.isascii() for c in text[:20_000]) < 19_000:  # skip tiny/non-English books
            continue
        kept += 1
        chunk, words, part = [], 0, 0
        for p in book_paragraphs(text):
            chunk.append(p)
            words += len(p.split())
            if words >= 1200:  # ~1,600-token documents, split at paragraph boundaries
                yield "\n\n".join(chunk), f"pg/{titles[i]}/{part}"
                chunk, words, part = [], 0, part + 1
        if words >= 150:
            yield "\n\n".join(chunk), f"pg/{titles[i]}/{part}"
    print(f"books: {kept} books ({min(years)}-{max(years)} publication years in shard)", flush=True)


# ---------------------------------------------------------------- FineWeb-Edu, top educational scores
def fineweb_docs(raw: Path):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    for i in FINEWEB_SHARDS:
        path = hf_hub_download("HuggingFaceFW/fineweb-edu", f"sample/10BT/{i:03d}_00000.parquet",
                               repo_type="dataset", local_dir=str(raw / "fw"))
        pf = pq.ParquetFile(path)
        n = kept = 0
        for batch in pf.iter_batches(columns=["text", "id", "int_score"], batch_size=20_000):
            for text, did, score in zip(*(batch.column(k).to_pylist() for k in range(3))):
                n += 1
                if score is not None and score >= 4 and len(text.split()) >= 100:
                    kept += 1
                    yield text.strip(), did
        print(f"fineweb shard {i:03d}: kept {kept:,} of {n:,} pages (int_score >= 4)", flush=True)
        os.remove(path)


# ---------------------------------------------------------------- write cleaned parquet, then tokenize
def write_source(name: str, docs, clean: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    (clean / name).mkdir(parents=True, exist_ok=True)
    bufs = {"train": [], "val": []}
    counts = {"train": 0, "val": 0}
    files = {"train": 0, "val": 0}
    sample = []
    seen = set()

    def flush(split):
        if bufs[split]:
            pq.write_table(pa.table({"text": bufs[split]}), clean / name / f"{split}-{files[split]:05d}.parquet")
            files[split] += 1
            bufs[split] = []

    t0 = time.time()
    for text, key in docs:
        h = hashlib.md5(text.encode()).digest()
        if h in seen:  # exact duplicates
            continue
        seen.add(h)
        split = "val" if is_val(key) else "train"
        bufs[split].append(text)
        counts[split] += 1
        if len(sample) < 3 and split == "train" and random.random() < 0.01:
            sample.append(text[:1500])
        if len(bufs[split]) >= 20_000:
            flush(split)
        if sum(counts.values()) % 20_000 == 0:
            print(f"{name}: {sum(counts.values()):,} docs | {(time.time() - t0) / 60:.1f} min", flush=True)
    flush("train"); flush("val")
    Path(f"/kaggle/working/tokens/samples_{name}.txt").write_text("\n\n=====\n\n".join(sample))
    print(f"{name}: {counts['train']:,} train / {counts['val']:,} val docs", flush=True)


def main():
    code = find_code()
    os.chdir(code)
    print(f"code: {code} | cpus: {os.cpu_count()}", flush=True)
    sh(f"{sys.executable} -m pip install -q tokenizers==0.23.2 huggingface_hub pyarrow")
    raw, clean, out = Path("/tmp/raw"), Path("/tmp/clean"), Path("/kaggle/working/tokens")
    out.mkdir(parents=True, exist_ok=True)
    write_source("openstax", openstax_docs(Path("/tmp/osbooks")), clean)
    write_source("books", book_docs(raw), clean)
    write_source("fineweb_hq", fineweb_docs(raw), clean)
    shutil.rmtree(raw, ignore_errors=True)
    sh(f"{sys.executable} scripts/tokenize_pretrain.py --clean {clean} --out {out} "
       f"--tokenizer data/tokenizer/tokenizer.json --sources openstax,books,fineweb_hq")
    shutil.rmtree(clean, ignore_errors=True)
    sh(f"ls -la {out} && cat {out}/meta.json")
    print(f"done in {(time.time() - T0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
