"""Conservative text normalization and quality heuristics.

Keeps case, punctuation, digits, emoji and newlines; only repairs encoding damage and
normalizes whitespace / quote variants.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

import ftfy

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​‎‏﻿]")
_SPACES = re.compile(r"[ \t  -   　]+")
_MANY_NL = re.compile(r"\n{3,}")
_QUOTES = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'",
                         "“": '"', "”": '"', "„": '"', "′": "'", "″": '"'})
_WORD = re.compile(r"\w+", re.UNICODE)
_SENT_END = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[A-Z0-9\"'(])")


def normalize(text: str) -> str:
    if not text:
        return ""
    if any(c in text for c in "Ãâ€�"):  # likely mojibake; ftfy is slow, only run when needed
        text = ftfy.fix_text(text)
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_QUOTES)
    text = _CTRL.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(_SPACES.sub(" ", line).strip() for line in text.split("\n"))
    text = _MANY_NL.sub("\n\n", text)
    return text.strip()


def word_count(text: str) -> int:
    return len(_WORD.findall(text))


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENT_END.split(text) if s.strip()]


def truncate_words_at_sentence(text: str, max_words: int, min_words: int = 0) -> str | None:
    """Keep whole sentences up to max_words. Returns None if not even min_words fit."""
    out, n = [], 0
    for s in split_sentences(text):
        w = word_count(s)
        if n + w > max_words:
            break
        out.append(s)
        n += w
    if n < max(min_words, 1):
        return None
    return " ".join(out).strip()


def text_hash(text: str) -> str:
    key = re.sub(r"\W+", " ", text.lower()).strip()
    return hashlib.md5(key.encode()).hexdigest()


def quality_ok(text: str, min_words: int = 30) -> tuple[bool, str]:
    """Light heuristics for pretraining docs (sources are already curated)."""
    if not text:
        return False, "empty"
    n_words = word_count(text)
    if n_words < min_words:
        return False, "too_short"
    letters = sum(c.isalpha() for c in text)
    if letters / max(len(text), 1) < 0.6:
        return False, "low_alpha"
    lines = [l for l in text.split("\n") if l.strip()]
    if len(lines) > 5 and len(set(lines)) / len(lines) < 0.6:
        return False, "repeated_lines"
    if re.search(r"(.)\1{20,}", text):
        return False, "char_spam"
    return True, "ok"


def split_bucket(key: str, val_frac: float, test_frac: float = 0.0) -> str:
    """Deterministic split from a stable key (document id/title/conversation id)."""
    h = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < test_frac:
        return "test"
    if h < test_frac + val_frac:
        return "val"
    return "train"
