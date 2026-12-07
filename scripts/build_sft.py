"""Build the conversational fine-tuning (SFT) set.

Sources
  identity   data_static/identity.jsonl        hand-written persona / greetings
  dolly      databricks-dolly-15k              human-written instructions (CC BY-SA 3.0)
  oasst2     OpenAssistant oasst2 (English)    human-written conversations (Apache-2.0)
  wikiqa     template questions over Wikipedia leads ("Who was X?", "Explain X.")

Output: data/sft/{train,val,test}.jsonl  records:
  {"id","source","turns":[{"role":"user"|"assistant","text"}...],"flags":[...]}
  The LAST assistant turn is the training target; earlier turns are context.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pyarrow.parquet as pq
from datasketch import MinHash, MinHashLSH

from cerebre.data.text import normalize, split_bucket, text_hash, truncate_words_at_sentence, word_count

MAX_RESP_WORDS = 140   # ~190 tokens, the response canvas limit
MIN_TRUNC_WORDS = 40
VAL, TEST = 0.03, 0.02
BAD_ASSISTANT = re.compile(r"```|\|\s*-{3,}|<\w+>|as an ai language model|i am an ai developed by|openai", re.I)


def fit_response(text: str, flags: list[str]) -> str | None:
    text = normalize(text)
    if not text:
        return None
    if word_count(text) <= MAX_RESP_WORDS:
        return text
    # Keep paragraph structure where possible: truncate at sentence boundary.
    t = truncate_words_at_sentence(text.replace("\n", " \n"), MAX_RESP_WORDS, MIN_TRUNC_WORDS)
    if t is None:
        return None
    flags.append("truncated")
    return re.sub(r" \n", "\n", t).strip()


def rec(source, key, turns, flags=()):
    return {"id": key, "source": source, "turns": turns, "flags": list(flags)}


# ---------------------------------------------------------------- sources
def load_identity(path: Path, rng: random.Random):
    out = []
    for i, line in enumerate(path.read_text().splitlines()):
        g = json.loads(line)
        for j, p in enumerate(g["prompts"]):
            for k, r in enumerate(g["responses"]):
                out.append(rec("identity", f"identity:{i}:{j}:{k}",
                               [{"role": "user", "text": p}, {"role": "assistant", "text": r}]))
    return out


def load_dolly(path: Path, st):
    out = []
    for i, line in enumerate(path.open()):
        d = json.loads(line)
        flags = []
        instr, ctx = normalize(d["instruction"]), normalize(d["context"])
        resp = fit_response(d["response"], flags)
        if not instr or not resp:
            st["dolly_drop_empty_or_long"] += 1
            continue
        if ctx:
            if word_count(ctx) > 220:
                st["dolly_drop_long_context"] += 1
                continue
            instr = f"{instr}\n\n{ctx}"
        if BAD_ASSISTANT.search(resp):
            st["dolly_drop_bad_pattern"] += 1
            continue
        out.append(rec("dolly", f"dolly:{i}", [{"role": "user", "text": instr},
                                               {"role": "assistant", "text": resp}], flags))
    return out


def load_oasst(paths: list[Path], st):
    msgs = {}
    for p in paths:
        for r in pq.read_table(p).to_pylist():
            msgs[r["message_id"]] = r
    children = collections.defaultdict(list)
    for m in msgs.values():
        if m["parent_id"]:
            children[m["parent_id"]].append(m)

    def good(m):
        return (m["lang"] == "en" and not m["deleted"] and m["review_result"] is not False
                and not m.get("synthetic"))

    def best(cands):
        cands = [c for c in cands if good(c)]
        if not cands:
            return None
        return min(cands, key=lambda c: (c["rank"] if c["rank"] is not None else 99))

    out = []
    roots = [m for m in msgs.values() if m["parent_id"] is None and good(m)]
    for root in roots:
        turns, node = [{"role": "user", "text": normalize(root["text"])}], root
        while True:
            a = best(children.get(node["message_id"], []))
            if a is None:
                break
            flags = []
            atext = fit_response(a["text"], flags)
            if atext is None or BAD_ASSISTANT.search(atext) or word_count(turns[-1]["text"]) > 250:
                st["oasst_stop_bad_or_long"] += 1
                break
            turns = turns + [{"role": "assistant", "text": atext}]
            out.append(rec("oasst2", f"oasst2:{root['message_tree_id']}:{len(turns)}", turns, flags))
            u = best(children.get(a["message_id"], []))
            if u is None:
                break
            turns = turns + [{"role": "user", "text": normalize(u["text"])}]
            node = u
    return out


_PAREN = re.compile(r"\s*\([^()]*\)")
_LIFE = re.compile(r"\(([^()]*\d{3,4}[^()]*[–-][^()]*\d{3,4}[^()]*)\)")
_BORN = re.compile(r"\([^()]*\b(born|b\.)\s[^()]*\d{3,4}[^()]*\)")
WHAT_TEMPLATES = ["What is {}?", "Explain {}.", "Tell me about {}.", "Can you explain {}?",
                  "What do you know about {}?", "Describe {}.", "what is {}", "explain {} to me"]
WHO_WAS = ["Who was {}?", "Tell me about {}.", "who was {}", "What is {} known for?", "Who is {}?"]
WHO_IS = ["Who is {}?", "Tell me about {}.", "who is {}", "What is {} known for?"]


def wiki_qa(clean_dir: Path, source: str, limit: int, rng: random.Random, st):
    out = []
    files = sorted(Path(clean_dir, source).glob("train-*.parquet"))
    for f in files:
        for text in pq.read_table(f).column("text").to_pylist():
            if len(out) >= limit:
                return out
            title, _, body = text.partition("\n\n")
            lead = body.split("\n\n")[0].split("\n")[0]
            if word_count(lead) < 25:
                st[f"{source}_qa_skip_short"] += 1
                continue
            first = lead[:300]
            if _LIFE.search(first):
                tpl = WHO_WAS
            elif _BORN.search(first):
                tpl = WHO_IS
            else:
                tpl = WHAT_TEMPLATES
            name = re.sub(r"\s*\(.*\)$", "", title).strip()
            if not name or len(name) > 60:
                continue
            ans = _PAREN.sub("", lead)
            ans = re.sub(r"\s+([,.;:])", r"\1", ans)
            ans = re.sub(r"([a-z])\.([A-Z][a-z])", r"\1. \2", ans)  # "right.The" -> "right. The"
            sents = [x for x in re.split(r"(?<=[.!?:])\s+", ans)]
            while sents and sents[-1].rstrip().endswith(":"):
                sents.pop()  # drop dangling "For example:" style endings
            ans = " ".join(sents)
            ans = truncate_words_at_sentence(ans, 110, 20)
            if ans is None:
                continue
            # Common nouns ("Refraction") are written lowercase in questions ("What is refraction?").
            low = name[:1].lower() + name[1:]
            if tpl is WHAT_TEMPLATES and re.search(r"[a-z,] " + re.escape(low) + r"\b", body):
                name = low
            q = rng.choice(tpl).format(name)
            out.append(rec("wikiqa", f"wikiqa:{source}:{title}",
                           [{"role": "user", "text": q}, {"role": "assistant", "text": ans}]))
    return out


# ---------------------------------------------------------------- pipeline
def minhash(text: str, perm=64) -> MinHash:
    m = MinHash(num_perm=perm)
    toks = re.findall(r"\w+", text.lower())
    for i in range(max(len(toks) - 4, 1)):
        m.update(" ".join(toks[i:i + 5]).encode())
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--clean", default="data/clean/pretrain")
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--wiki-simple", type=int, default=40000)
    ap.add_argument("--wiki-en", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--identity-repeat", type=int, default=8, help="upsample hand-written greetings/persona")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    st = collections.Counter()

    data = []
    data += load_identity(Path("data_static/identity.jsonl"), rng)
    data += load_dolly(Path(args.raw, "dolly/databricks-dolly-15k.jsonl"), st)
    data += load_oasst(sorted(Path(args.raw, "oasst2/data").glob("*.parquet")), st)
    data += wiki_qa(Path(args.clean), "simplewiki", args.wiki_simple, rng, st)
    if Path(args.clean, "enwiki").exists():
        data += wiki_qa(Path(args.clean), "enwiki", args.wiki_en, rng, st)
    st.update({f"loaded_{k}": v for k, v in collections.Counter(r["source"] for r in data).items()})

    # 1) exact dedup on (context, response)
    seen, uniq = set(), []
    for r in data:
        h = text_hash(" || ".join(t["text"] for t in r["turns"]))
        if h in seen:
            st["drop_exact_dup"] += 1
            continue
        seen.add(h)
        uniq.append(r)

    # 2) cap responses per identical prompt (one-to-many is normal in chat; just avoid domination)
    per_prompt = collections.Counter()
    capped = []
    for r in uniq:
        if r["source"] != "identity":
            k = text_hash(r["turns"][-2]["text"]) if len(r["turns"]) == 2 else None
            if k:
                per_prompt[k] += 1
                if per_prompt[k] > 5:
                    st["drop_prompt_cap"] += 1
                    continue
        capped.append(r)

    # 3) down-sample very frequent bland responses
    resp_count = collections.Counter(text_hash(r["turns"][-1]["text"]) for r in capped if r["source"] != "identity")
    kept_resp = collections.Counter()
    final = []
    for r in capped:
        if r["source"] != "identity":
            k = text_hash(r["turns"][-1]["text"])
            if resp_count[k] > 3:
                kept_resp[k] += 1
                if kept_resp[k] > 3:
                    st["drop_frequent_response"] += 1
                    continue
        final.append(r)

    # 4) split by conversation/document key (all turns of one OASST tree share a split)
    def group_key(r):
        p = r["id"].split(":")
        return ":".join(p[:2]) if r["source"] in ("oasst2",) else r["id"]

    for r in final:
        r["split"] = "train" if r["source"] == "identity" else split_bucket(group_key(r), VAL, TEST)

    # 5) near-duplicate leakage check: drop val/test items that near-duplicate a train item
    lsh = MinHashLSH(threshold=0.8, num_perm=64)
    for i, r in enumerate(final):
        if r["split"] == "train" and r["source"] != "identity":
            lsh.insert(str(i), minhash(" ".join(t["text"] for t in r["turns"][-2:])))
    out = []
    for i, r in enumerate(final):
        if r["split"] != "train" and lsh.query(minhash(" ".join(t["text"] for t in r["turns"][-2:]))):
            st[f"drop_near_dup_leak_{r['split']}"] += 1
            continue
        out.append(r)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    rng.shuffle(out)
    for split in ("train", "val", "test"):
        rows = [r for r in out if r["split"] == split]
        if split == "train" and args.identity_repeat > 1:
            rows += [r for r in rows if r["source"] == "identity"] * (args.identity_repeat - 1)
            rng.shuffle(rows)
        with open(Path(args.out, f"{split}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        st[f"final_{split}"] = len(rows)
        for src, n in collections.Counter(r["source"] for r in rows).items():
            st[f"final_{split}_{src}"] = n
        words = [word_count(r["turns"][-1]["text"]) for r in rows]
        if words:
            words.sort()
            st[f"resp_words_{split}_p50"] = words[len(words) // 2]
            st[f"resp_words_{split}_p95"] = words[int(len(words) * 0.95)]
    st["truncated_responses"] = sum("truncated" in r["flags"] for r in out)
    Path(args.out, "stats.json").write_text(json.dumps(dict(sorted(st.items())), indent=2))
    print(json.dumps(dict(sorted(st.items())), indent=2))


if __name__ == "__main__":
    main()
