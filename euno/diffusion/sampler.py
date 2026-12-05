"""Reverse-diffusion sampling for conditional generation.

Established pieces
  * start from a fully masked response region; the context (prompt) is never modified;
  * confidence-based decoding / low-confidence remasking (MaskGIT; LLaDA): at each step predict
    every masked position, commit the most confident predictions, leave the rest masked;
  * semi-autoregressive blocks (LLaDA, Block Diffusion): blocks are completed left to right,
    each with full bidirectional attention over the whole sequence;
  * classifier-free guidance with an unconditional (prompt-masked) pass (Nie et al. 2024).
Experimental / heuristic pieces (all optional)
  * repetition penalty and no-repeat-n-gram banning on committed response tokens;
  * min-length EOS ban and the EOS lock (everything after a committed EOS becomes EOS);
  * confidence-threshold parallel commits (Fast-dLLM style).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..special_tokens import EOS_ID, MASK_ID, PAD_ID


@dataclass
class SampleConfig:
    gen_len: int = 160
    steps: int = 80
    block_len: int = 32
    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.2
    no_repeat_ngram: int = 3
    cfg_scale: float = 0.0
    min_len: int = 2
    conf_threshold: float = 0.0  # >0: also commit every prediction above this confidence
    seed: int | None = None


def _top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits
    sorted_logits, idx = logits.sort(dim=-1, descending=True)
    cum = sorted_logits.softmax(-1).cumsum(-1)
    remove = cum - sorted_logits.softmax(-1) > top_p  # keep at least the top token
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    return torch.full_like(logits, float("-inf")).scatter(-1, idx, sorted_logits)


@torch.no_grad()
def generate(model, context: list[int], cfg: SampleConfig, device=None, trace: list | None = None,
             on_step=None, on_commit=None) -> list[int]:
    """Returns the generated response ids (without the final EOS).
    trace: if a list, every intermediate canvas is appended. on_step(canvas_ids, step): live callback.
    on_commit(positions, tokens, confidences): called each step with the newly committed response slots
    (positions relative to the response start), before on_step."""
    device = device or next(model.parameters()).device
    max_len = model.cfg.max_seq_len
    gen_len = min(cfg.gen_len, max_len - 2)
    context = context[-(max_len - gen_len):]
    C = len(context)
    # Pad to a multiple of 64 so the MPS backend only ever sees a handful of shapes.
    total = C + gen_len
    S = min(max_len, -(-total // 64) * 64)
    x = torch.tensor(context + [MASK_ID] * gen_len + [PAD_ID] * (S - total))[None]  # CPU master copy
    key_padding = torch.zeros(1, S, dtype=torch.bool)
    key_padding[0, :total] = True
    key_padding = key_padding.to(device)
    g = torch.Generator(device="cpu")
    if cfg.seed is not None:
        g.manual_seed(cfg.seed)
    else:
        g.seed()

    def block_logits(seq: torch.Tensor, blk: slice) -> torch.Tensor:
        return model(seq.to(device), key_padding=key_padding, positions=blk)[0].float().cpu()

    n_blocks = math.ceil(gen_len / cfg.block_len)
    steps_per_block = max(1, cfg.steps // n_blocks)
    eos_at = None
    for b in range(n_blocks):
        s, e = C + b * cfg.block_len, min(C + (b + 1) * cfg.block_len, total)
        for k in range(steps_per_block):
            rel = (x[0, s:e] == MASK_ID).nonzero().flatten()
            if rel.numel() == 0:
                break
            masked = rel + s
            n_commit = math.ceil(masked.numel() / (steps_per_block - k))

            logits = block_logits(x, slice(s, e))
            if cfg.cfg_scale > 0:
                xu = x.clone()
                xu[0, 1:C - 1] = MASK_ID  # unconditional: hide the prompt, keep <bos> ... <assistant>
                lu = block_logits(xu, slice(s, e))
                logits = logits + cfg.cfg_scale * (logits - lu)
            logits = logits[rel]  # (M, V) rows for still-masked positions

            resp = x[0, C:total].tolist()
            committed = [t for t in resp if t not in (MASK_ID, EOS_ID)]
            if cfg.repetition_penalty != 1.0 and committed:
                ids = torch.tensor(sorted(set(committed)))
                sel = logits[:, ids]
                logits[:, ids] = torch.where(sel > 0, sel / cfg.repetition_penalty, sel * cfg.repetition_penalty)
            if cfg.no_repeat_ngram >= 2:
                n = cfg.no_repeat_ngram
                grams = {}
                for i in range(len(resp) - n + 1):
                    w = resp[i:i + n]
                    if MASK_ID not in w and EOS_ID not in w:
                        grams.setdefault(tuple(w[:-1]), set()).add(w[-1])
                if grams:
                    for row, pos in enumerate(masked.tolist()):
                        prev = tuple(resp[pos - C - n + 1: pos - C]) if pos - C >= n - 1 else None
                        if prev in grams:
                            logits[row, list(grams[prev])] = float("-inf")
            early = (masked - C) < cfg.min_len
            logits[early, EOS_ID] = float("-inf")

            if cfg.temperature > 0:
                probs = _top_p_filter(logits / cfg.temperature, cfg.top_p).softmax(-1)
                pred = torch.multinomial(probs, 1, generator=g).flatten()
            else:
                probs = logits.softmax(-1)
                pred = probs.argmax(-1)
            conf = probs.gather(-1, pred[:, None]).flatten()

            take = conf.argsort(descending=True)[:n_commit]
            if cfg.conf_threshold > 0:
                take = torch.unique(torch.cat([take, (conf > cfg.conf_threshold).nonzero().flatten()]))
            x[0, masked[take]] = pred[take]
            if on_commit is not None:
                on_commit((masked[take] - C).tolist(), pred[take].tolist(), conf[take].tolist())

            # EOS lock: the first committed EOS ends the response; fill everything after it.
            eos_pos = (x[0, C:total] == EOS_ID).nonzero().flatten()
            if eos_pos.numel():
                eos_at = int(eos_pos[0]) + C
                x[0, eos_at:total] = EOS_ID
            frame = x[0, C:total].tolist() if (trace is not None or on_step) else None
            if trace is not None:
                trace.append(frame)
            if on_step is not None:
                on_step(frame, len(trace) if trace is not None else None)
        if eos_at is not None and not (x[0, C:eos_at] == MASK_ID).any():
            break

    out = x[0, C:total].tolist()
    if EOS_ID in out:
        out = out[:out.index(EOS_ID)]
    return [t for t in out if t != MASK_ID]
