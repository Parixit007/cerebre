"""Kaggle CPU notebook: download + clean + tokenize one half of the Cerebre pretraining corpus.

Two copies run in parallel (Kaggle CPU sessions have only 4 vCPUs each):
  part A (euno-data-prep):     Simple Wikipedia + FineWeb-Edu shards 0-2 + English Wikipedia shards 0-11
  part B (euno-data-prep-tpu): FineWeb-Edu shards 3-5 + English Wikipedia shards 12-23
Later, for the 700M model: part C (euno-data-prep-fineweb-c) FineWeb-Edu shards 6-9, part D (-d) shards 10-13.
The trainer reads both outputs (PretrainStream accepts several data folders).

Inputs : dataset <owner>/euno-code (code, trained tokenizer)
Output : /kaggle/working/tokens/{source}_{split}.bin + meta.json + stats
"""
import glob
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

PART = "B"
PLAN = {
    "A": {"simplewiki": True, "fineweb": [0, 1, 2], "enwiki": range(0, 12)},
    "B": {"simplewiki": False, "fineweb": [3, 4, 5], "enwiki": range(12, 24)},
    "C": {"simplewiki": False, "fineweb": [6, 7, 8, 9], "enwiki": range(0)},
    "D": {"simplewiki": False, "fineweb": [10, 11, 12, 13], "enwiki": range(0)},
}[PART]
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
    mem_gb = int(open("/proc/meminfo").readline().split()[1]) / 1e6
    print(f"part {PART}: {PLAN} | code: {code} | cpus: {os.cpu_count()} | RAM: {mem_gb:.0f} GB | /tmp: {disk()}",
          flush=True)
    sh(f"{sys.executable} -m pip install -q tokenizers==0.23.2 ftfy datasketch huggingface_hub pyarrow")
    raw, clean, out = Path("/tmp/raw"), Path("/tmp/clean"), Path("/kaggle/working/tokens")
    workers = os.cpu_count() or 4

    from huggingface_hub import HfApi, hf_hub_download

    def fetch(repo, path, sub):
        for attempt in range(5):
            try:
                return hf_hub_download(repo, path, repo_type="dataset", local_dir=str(raw / sub))
            except Exception as e:  # transient network errors
                print("retry", path, repr(e), flush=True)
                time.sleep(20)
        raise RuntimeError(f"download failed: {path}")

    # 1) FineWeb-Edu (+ Simple Wikipedia in part A), cleaned together so exact-dup removal spans both
    sources = []
    if PLAN["simplewiki"]:
        fetch("wikimedia/wikipedia", "20231101.simple/train-00000-of-00001.parquet", "simplewiki")
        sources.append("simplewiki")
    for i in PLAN["fineweb"]:
        fetch("HuggingFaceFW/fineweb-edu", f"sample/10BT/{i:03d}_00000.parquet", "fineweb_edu")
        print("downloaded fineweb shard", i, "|", disk(), flush=True)
    sources.append("fineweb_edu")
    for d in raw.rglob(".cache"):
        shutil.rmtree(d, ignore_errors=True)
    sh(f"{sys.executable} scripts/prepare_pretrain.py --raw {raw} --out {clean} --sources {','.join(sources)} --workers {workers}")
    for s in sources:
        shutil.rmtree(raw / s, ignore_errors=True)

    # 2) English Wikipedia (shards are ordered by article age)
    if len(PLAN["enwiki"]) == 0:
        sources_tok = sources
    else:
        sources_tok = sources + ["enwiki"]
        enwiki(raw, clean, fetch, workers)
    shutil.rmtree(raw, ignore_errors=True)

    # 3) Tokenize with the tokenizer trained on the Mac (identical ids everywhere)
    sh(f"{sys.executable} scripts/tokenize_pretrain.py --clean {clean} --out {out} "
       f"--tokenizer data/tokenizer/tokenizer.json --sources {','.join(sources_tok)}")
    for f in clean.glob("stats_*.json"):
        shutil.copy(f, out / f.name)
    shutil.rmtree(clean, ignore_errors=True)
    sh(f"ls -la {out} && cat {out}/meta.json")
    print(f"done in {(time.time() - T0) / 3600:.2f} h", flush=True)


def enwiki(raw, clean, fetch, workers):
    from huggingface_hub import HfApi
    api = HfApi()
    en = sorted(f.path for f in api.list_repo_tree("wikimedia/wikipedia", repo_type="dataset",
                                                   path_in_repo="20231101.en") if f.path.endswith(".parquet"))
    for i in PLAN["enwiki"]:
        fetch("wikimedia/wikipedia", en[i], "enwiki")
    print("downloaded enwiki shards", list(PLAN["enwiki"]), flush=True)
    for d in raw.rglob(".cache"):
        shutil.rmtree(d, ignore_errors=True)
    sh(f"{sys.executable} scripts/prepare_pretrain.py --raw {raw} --out {clean} --sources enwiki --workers {workers}")


if __name__ == "__main__":
    main()
