"""Cerebre tokenizer wrapper (byte-level BPE trained from scratch on our corpus) and chat formatting."""
from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer

from .special_tokens import ASSISTANT_ID, BOS_ID, EOS_ID, SPECIAL_TOKENS, USER_ID


class CerebreTokenizer:
    def __init__(self, path: str | Path):
        self.tok = Tokenizer.from_file(str(path))
        for i, s in enumerate(SPECIAL_TOKENS):
            assert self.tok.token_to_id(s) == i, f"special token {s} must have id {i}"
        self.vocab_size = self.tok.get_vocab_size()
        # Text never maps to special ids (prevents "<user>"/"<mask>" injection from chat input).
        self.tok.encode_special_tokens = True

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self.tok.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        return self.tok.decode(ids, skip_special_tokens=skip_special)

    # ---- chat format -------------------------------------------------------------
    #  <bos><user> text<eos><assistant> text<eos><user> ... <assistant> [response]<eos>
    def encode_turn(self, role: str, text: str) -> list[int]:
        rid = USER_ID if role == "user" else ASSISTANT_ID
        return [rid] + self.encode(" " + text.strip()) + [EOS_ID]

    def encode_context(self, turns: list[dict], max_tokens: int) -> list[int]:
        """Encode history ending with '<assistant>', dropping the oldest whole turns to fit."""
        enc = [self.encode_turn(t["role"], t["text"]) for t in turns]
        tail = [ASSISTANT_ID]
        budget = max_tokens - 1 - len(tail)
        kept = []
        for e in reversed(enc):
            if len(e) > budget:
                break
            kept.insert(0, e)
            budget -= len(e)
        if not kept and enc:  # the latest user turn alone is too long: keep its end
            kept = [[USER_ID] + enc[-1][-(max_tokens - 3):]]
        return [BOS_ID] + [i for e in kept for i in e] + tail
