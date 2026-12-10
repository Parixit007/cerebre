"""Package the Cerebre code + tokenizer + SFT data into kaggle/build/euno-code/ for `kaggle datasets create/version`.

The dataset contains a single zip (cerebre_code.zip) so folder structure survives the upload exactly.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle" / "build" / "euno-code"
INCLUDE_DIRS = ["cerebre", "scripts", "configs", "data_static", "kaggle/pretrain_tpu", "kaggle/data_prep"]
INCLUDE_FILES = ["pyproject.toml", "README.md", "docs/DESIGN.md", "data/tokenizer/tokenizer.json",
                 "data/tokenizer/report.json", "data/sft/train.jsonl", "data/sft/val.jsonl",
                 "data/sft/test.jsonl", "data/sft/stats.json"]


def main(owner: str):
    OUT.mkdir(parents=True, exist_ok=True)
    zpath = OUT / "cerebre_code.zip"
    n = 0
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for d in INCLUDE_DIRS:
            for p in sorted((ROOT / d).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                    z.write(p, p.relative_to(ROOT))
                    n += 1
        for f in INCLUDE_FILES:
            z.write(ROOT / f, f)
            n += 1
    (OUT / "dataset-metadata.json").write_text(json.dumps({
        "title": "euno-code", "id": f"{owner}/euno-code", "licenses": [{"name": "other"}],
        "subtitle": "Cerebre masked-diffusion LM: code, tokenizer and SFT data",
    }, indent=2))
    print(f"{n} files -> {zpath} ({zpath.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "parixitsinghbalot")
