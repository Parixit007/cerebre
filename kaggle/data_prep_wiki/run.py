"""Kaggle CPU notebook: full English Wikipedia articles ("enwikifull") for Cerebre 700M.

Whole articles up to the reference sections (the older "enwiki" source keeps only the first ~400 words of each
article and is not in the 700M mix). Two copies run in parallel (4 vCPUs each):
  part A (euno-data-prep-wiki-a): shards 0-20 of wikimedia/wikipedia 20231101.en
  part B (euno-data-prep-wiki-b): shards 21-40
Validation articles are the same as enwiki's (split by article id), so nothing leaks between the two.

Inputs : dataset <owner>/euno-code (code, trained tokenizer)
Output : /kaggle/working/tokens/enwikifull_{train,val}.bin + meta.json + stats
"""
import glob
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

PART = "A"
SHARDS = {"A": range(0, 21), "B": range(21, 64)}[PART]
T0 = time.time()


def sh(cmd, **kw):
    print(f"\n$ {cmd}  [{(time.time() - T0) / 60:.1f} min]", flush=True)
    subprocess.run(cmd, shell=True, check=True, executable="/bin/bash", **kw)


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


def disk(path="/tmp"):
    u = shutil.disk_usage(path)
    return f"{u.free / 1e9:.0f} GB free of {u.total / 1e9:.0f} GB"


def main():
    code = find_code()
    os.chdir(code)
    print(f"part {PART} | code: {code} | cpus: {os.cpu_count()} | /tmp: {disk()}", flush=True)
    sh(f"{sys.executable} -m pip install -q tokenizers==0.23.2 ftfy datasketch huggingface_hub pyarrow")
    raw, clean, out = Path("/tmp/raw"), Path("/tmp/clean"), Path("/kaggle/working/tokens")
    from huggingface_hub import HfApi, hf_hub_download

    en = sorted(f.path for f in HfApi().list_repo_tree("wikimedia/wikipedia", repo_type="dataset",
                                                       path_in_repo="20231101.en") if f.path.endswith(".parquet"))
    mine = [en[i] for i in SHARDS if i < len(en)]
    print(f"{len(en)} English Wikipedia shards; this part takes {len(mine)}", flush=True)
    for path in mine:
        for attempt in range(5):
            try:
                hf_hub_download("wikimedia/wikipedia", path, repo_type="dataset", local_dir=str(raw / "enwikifull"))
                break
            except Exception as e:  # transient network errors
                print("retry", path, repr(e), flush=True)
                time.sleep(20)
        else:
            raise RuntimeError(f"download failed: {path}")
    print("downloaded |", disk(), flush=True)
    for d in raw.rglob(".cache"):
        shutil.rmtree(d, ignore_errors=True)
    sh(f"{sys.executable} scripts/prepare_pretrain.py --raw {raw} --out {clean} --sources enwikifull "
       f"--workers {os.cpu_count() or 4}")
    shutil.rmtree(raw, ignore_errors=True)
    sh(f"{sys.executable} scripts/tokenize_pretrain.py --clean {clean} --out {out} "
       f"--tokenizer data/tokenizer/tokenizer.json --sources enwikifull")
    for f in clean.glob("stats_*.json"):
        shutil.copy(f, out / f.name)
    shutil.rmtree(clean, ignore_errors=True)
    sh(f"ls -la {out} && cat {out}/meta.json")
    print(f"done in {(time.time() - T0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
