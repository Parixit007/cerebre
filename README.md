<div align="center">

# Cerebre

**A diffusion language model, trained from scratch.**

Cerebre writes every word of a reply at once, starting from pure noise, and sharpens the whole thing step by step.
No word-by-word typing, no pretrained weights, and trained entirely on free hardware.

![parameters](https://img.shields.io/badge/parameters-704.7M-f2936b)
![model](https://img.shields.io/badge/model-masked%20diffusion-555)
![pretrained weights](https://img.shields.io/badge/pretrained%20weights-none-2ea44f)
![PyTorch/XLA](https://img.shields.io/badge/PyTorch%2FXLA-TPU%20v5e--8-ee4c2c?logo=pytorch&logoColor=white)
![status](https://img.shields.io/badge/status-pretraining-3a74c0)

</div>

---

## Contents

- [What makes Cerebre different](#what-makes-cerebre-different)
- [Where training stands](#where-training-stands)
- [How it works](#how-it-works)
- [The model](#the-model)
- [Training data](#training-data)
- [Training on free TPUs](#training-on-free-tpus)
- [Chat interface](#chat-interface)
- [Quick start](#quick-start)
- [Project layout](#project-layout)
- [Roadmap](#roadmap)
- [References](#references)

---

## What makes Cerebre different

Most language models (GPT, Llama, Claude) are **autoregressive**: they write one token, then the next, then the next,
never going back. Cerebre is a **masked diffusion** model, the approach behind LLaDA, MDLM and Google's Gemini Diffusion.

| | Autoregressive model | Cerebre (masked diffusion) |
|---|---|---|
| How a reply is written | left to right, one token per step | the whole reply at once, refined over a few dozen steps |
| What the network sees | only the words before the current one | every word in both directions |
| Can it revise? | no, a written token is final | each step re-reads the whole draft before committing more words |
| Speed knob | none: one step per token | fewer steps = faster, more steps = better |

Cerebre is a from-scratch build: tokenizer, model, diffusion objective, sampler, data pipeline, training loop and UI
are all written here, and every weight is learned from raw text. No LLM-generated synthetic data is used.

## Where training stands

| Stage | What it teaches | Status |
|---|---|---|
| **Pretraining** | English, facts and style from books, encyclopedia articles and educational web pages | **starting** on a Kaggle TPU v5e-8, in 8¾-hour sessions |
| **Chat fine-tuning** | the conversation format, greetings, ~100-word answers | after pretraining passes ~14 billion tokens |
| **Retrieval add-on** | look up a Wikipedia passage before answering, for reliable facts | planned |

Pretraining has no fixed end: the learning rate stays constant after warm-up, so the model can keep training for as
long as there is TPU time. Around 14 billion tokens (20 per parameter, the usual compute-optimal point) is the first
milestone; masked diffusion keeps improving with more passes over the data, so training continues past it. A
finished model for chatting is made at any point by a short separate run that lowers the learning rate to zero.

Training curves, validation numbers and samples will appear here as sessions complete.

## How it works

```mermaid
flowchart LR
    A["Raw text<br/>books, Wikipedia, web articles"] --> B["Clean, dedupe,<br/>tokenize (16k BPE)"]
    B --> C["Pretrain<br/>Kaggle TPU v5e-8"]
    C --> D["Chat fine-tune"]
    D --> E["Sampler<br/>confidence-based unmasking"]
    E --> F["Chat UI<br/>live denoising"]
```

**Corrupt.** Take a training sequence $x_0$ and pick a noise level $t \sim \mathcal{U}(10^{-3}, 1)$.
Replace each token with `[MASK]` independently with probability $t$. At $t \approx 1$ nearly everything is hidden;
at small $t$ only a few words are.

**Learn to un-mask.** A bidirectional Transformer predicts the original token at every masked position. The
training loss is the masked-diffusion bound (MDLM / LLaDA), a cross-entropy on masked tokens, weighted by $1/t$:

$$
\mathcal{L}(\theta) = \mathbb{E}_{t,\,x_t}\left[\frac{1}{t}\cdot\frac{1}{L}\sum_{i=1}^{L}\mathbf{1}\left[x_t^i=\texttt{[MASK]}\right]\cdot\left(-\log p_\theta\left(x_0^i \mid x_t\right)\right)\right]
$$

The noise levels in a batch are spread evenly (low-discrepancy sampling), which lowers the variance of the loss.
The model gets no timestep input: for this kind of diffusion the best denoiser does not need to know $t$
(Ou et al., 2024), so the network is a plain Transformer.

**Generate.** Start with the prompt followed by a reply-length canvas of `[MASK]` tokens, then repeat:

1. predict every masked slot in the current block of 32 tokens;
2. commit the predictions the model is most confident about and leave the rest masked;
3. move to the next block when this one is full (blocks go left to right; inside a block, any order).

Extras in the sampler: classifier-free guidance (trained with prompt dropout), repetition penalty, n-gram blocking,
and an end-of-sequence lock. The full design, with what is established and what is experimental, is in
[docs/DESIGN.md](docs/DESIGN.md).

## The model

| | |
|---|---|
| Parameters | **704.7 M** |
| Layers / width / heads | 24 / 1,536 / 12 (head size 128) |
| Feed-forward | SwiGLU, hidden size 4,096 |
| Attention | bidirectional (no causal mask), QK-norm |
| Positions | RoPE, context 1,024 tokens |
| Normalisation | pre-norm RMSNorm |
| Output | tied to the input embedding |
| Tokenizer | byte-level BPE, 16,384 tokens, trained on this corpus (1.47 tokens per word) |
| Training | AdamW (0.9, 0.95), weight decay 0.1, clip 1.0; lr 3e-4 after 1,000 warm-up steps, then constant; 524,288 tokens per step; bf16; EMA weights (0.999) |

Head size 128 and a feed-forward width of 4,096 (32 × 128) line up with the TPU's 128-wide matrix units.

## Training data

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/data_mix_dark.png">
  <img alt="Bar chart of Cerebre 700M training tokens: FineWeb-Edu articles 10.78 billion (50% of the mix), English Wikipedia full articles 4.58 billion (24%), PG-19 books 2.99 billion (20%), FineWeb-Edu top-scored pages 0.23 billion (5%), Simple English Wikipedia 0.05 billion (1%)." src="docs/images/data_mix_light.png" width="760">
</picture>

About 18.4 billion unique training tokens. The top-scored FineWeb-Edu pages are also part of the FineWeb-Edu set,
so the best pages are seen more often.

| Stage | Source | License |
|---|---|---|
| Pretraining | FineWeb-Edu (sample-10BT, all 14 shards) | ODC-By 1.0 |
| Pretraining | English Wikipedia 2023-11-01, whole articles up to the reference sections | CC BY-SA 4.0 |
| Pretraining | Every book in PG-19 (~28,700 Project Gutenberg books: novels, stories, history, science, essays) | public domain (dataset Apache-2.0) |
| Pretraining | Simple English Wikipedia 2023-11-01 | CC BY-SA 4.0 |
| Chat fine-tuning | OpenAssistant oasst2 (English, best-ranked replies) | Apache-2.0 |
| Chat fine-tuning | databricks-dolly-15k | CC BY-SA 3.0 |
| Chat fine-tuning | Template questions over Wikipedia leads ("Who was X?", "Explain X.") | CC BY-SA 4.0 |
| Chat fine-tuning | `data_static/identity.jsonl`, hand-written greetings and identity | — |

Text is normalised, filtered with quality heuristics and exact-duplicate removal before tokenizing; the
fine-tuning data also gets MinHash near-duplicate removal. Books are cut into ~1,600-token pieces at paragraph
breaks, and whole books (not pieces) are held out for validation.

## Training on free TPUs

Kaggle's free tier includes a TPU v5e-8: 8 chips with 16 GB of memory each, about 20 hours a week, and sessions
of at most 9 hours. `scripts/train_tpu.py` is a PyTorch/XLA trainer with one process per chip.

| Technique | Why |
|---|---|
| Gradient checkpointing through `torch_xla`'s own checkpoint | weights, gradients and Adam state already take ~11 GB of a chip's 16 GB; PyTorch's standard checkpoint saves nothing under XLA because the compiler merges the recomputation back |
| EMA weights in host RAM, updated every 10 steps | frees 2.8 GB on every chip |
| One compiled graph per micro-batch, run 16 times | small graph, fast compile, low memory, instead of one graph unrolled 16 times |
| Static tensor shapes; short sequences padded | XLA compiles one graph per shape |
| bf16 autocast, no loss scaling | TPUs compute in bf16 natively |
| Automatic micro-batch halving on out-of-memory | the global batch stays the same |
| Watchdog: no output for an hour = hung, restart from the last checkpoint | a chip that dies otherwise leaves the others waiting until Kaggle's 9-hour kill |

**Back-to-back sessions.** `kaggle/tpu_tracker.py` runs on a computer at home. It waits for the data, pushes the
first session, shows its progress, and when a session ends pushes the next one at once on a second notebook that
takes the previous output as its input. Each session trains for 8¾ hours, the longest that still leaves time for the
final save. Kaggle shows a running job's log only at the end, so the notebook can also post a progress line every
10 minutes to a private [ntfy](https://ntfy.sh) channel, which the tracker (and the ntfy phone app) displays.

<details>
<summary><b>Kaggle setup and commands</b></summary>

The Kaggle items keep their original `euno-*` names from before the project was renamed to Cerebre: Kaggle cannot
rename a notebook or dataset without starting a new one that has none of the old outputs.

| Kaggle item (all private) | What it is |
|---|---|
| dataset `euno-code` | code, configs, tokenizer and fine-tuning data (`kaggle/build_code_dataset.py`) |
| notebooks `euno-data-prep`, `-tpu`, `-fineweb-c`, `-fineweb-d` | FineWeb-Edu (and Simple Wikipedia) in four parts, in parallel |
| notebooks `euno-data-prep-wiki-a`, `-wiki-b` | full English Wikipedia articles (`kaggle/data_prep_wiki/`) |
| notebooks `euno-data-prep-pg19-a`, `-pg19-b` | every PG-19 book (`kaggle/data_prep_pg19/`) |
| notebook `euno-data-prep-books` | the top-scored FineWeb-Edu pages |
| notebooks `euno-pretrain-tpu`, `euno-pretrain-tpu-b` | pretraining sessions, alternating (`kaggle/pretrain_tpu/run.py`) |

```bash
caffeinate -i .venv/bin/python kaggle/tpu_tracker.py      # tracker + automatic sessions (Ctrl-C stops the tracker only)
.venv/bin/python kaggle/tpu_tracker.py --no-auto          # watch only
.venv/bin/kaggle kernels status parixitsinghbalot/euno-pretrain-tpu
```

The tracker uploads the code dataset when the code has changed, right before it pushes a session. Session logs
(not the 11 GB checkpoints) are saved under `runs/tpu_sessions/<n>/`.

</details>

## Chat interface

A local web app (`scripts/chat_web.py`) that streams every denoising step from the model.

- **Live denoising:** hidden words shimmer as random letters and lock in, glowing orange, as the model commits them.
  The block being written is highlighted; later blocks are dimmed.
- **Replay:** after a reply, scrub through every step with a slider.
- **Heatmap:** colour each word by the model's confidence, or by the order it was committed; hover for details.
- **Speed presets:** Fast (16 steps), Balanced (64) or Careful (160), plus full control of length, block size,
  temperature, top-p, repetition penalty and guidance.
- **Two modes:** Chat, or Continue text for pretraining checkpoints that haven't learned the chat format yet.
- **Chat history:** click the logo (top left) to open past conversations; reopen, continue, or delete them.
  Chats are saved in your browser (`localStorage`), with Replay and Heatmap still working on reopened replies.
- **Checkpoint picker:** any checkpoint under `runs/`, reloaded without restarting.

## Quick start

Requires Python 3.12+ and [uv](https://github.com/astral-sh/uv).

```bash
git clone https://github.com/Parixit007/cerebre.git
cd cerebre
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q
```

**Chat with a checkpoint.** Put a checkpoint under `runs/<run>/` (trained weights are not published yet), then:

```bash
.venv/bin/python scripts/chat_web.py                 # opens on http://127.0.0.1:7860
.venv/bin/python scripts/chat.py runs/pretrain_p7/last_ema_fp16.pt --show-steps   # terminal chat
```

**Train it yourself.** The data is prepared and the model pretrained on Kaggle (see
[Training on free TPUs](#training-on-free-tpus)); a Kaggle account with a verified identity is needed for TPUs.

```bash
.venv/bin/python kaggle/build_code_dataset.py         # package code + tokenizer for Kaggle
.venv/bin/python scripts/build_sft.py                 # chat fine-tuning data
caffeinate -i .venv/bin/python kaggle/tpu_tracker.py  # pretraining sessions on the TPU
.venv/bin/python scripts/evaluate.py runs/sft_p7/best_ema_fp16.pt
```

Checkpoints: `ckpt_last.pt` (weights, optimizer state and EMA weights, ~11 GB, written atomically), fp16 EMA
weights (~1.4 GB), and `best_ema_fp16.pt` chosen by validation loss.

## Project layout

```
cerebre/model/         bidirectional Transformer denoiser (RoPE, RMSNorm, SwiGLU, QK-norm, tied head)
cerebre/diffusion/     forward masking, diffusion loss, reverse-diffusion sampler
cerebre/data/          text normalisation and quality filters
cerebre/train/         data streams, checkpointing, system monitors
cerebre/web/           chat interface (single HTML file)
cerebre/tokenizer.py   byte-level BPE wrapper and chat format
cerebre/inference.py   model loading and chat session
scripts/            data prep, training (TPU: train_tpu.py; GPU / Apple silicon: train.py), evaluation, chat, figures
kaggle/             Kaggle notebooks (data prep, pretraining), code packaging, session tracker
configs/            model_p7.yaml (the 700M model), train_tpu_p7.yaml (pretraining), train_sft.yaml, smoke tests
data_static/        hand-written identity examples and evaluation prompts
docs/               design notes and README figures
tests/              model and diffusion tests
data/, runs/        generated data and checkpoints (git-ignored)
```

## Roadmap

- [x] Design: pure masked-diffusion language model, trained from scratch
- [x] Model, diffusion loss, sampler with blocks, guidance and confidence-based unmasking
- [x] Chat interface with live denoising, replay and heatmaps
- [x] PyTorch/XLA trainer for Kaggle's free TPU v5e-8 (8 chips)
- [x] Data: 18.4 billion unique tokens of books, full Wikipedia articles and educational web pages
- [x] Automatic back-to-back TPU sessions with a live tracker
- [ ] Pretraining: first milestone ~14 billion tokens, then keep going
- [ ] Chat fine-tuning
- [ ] Evaluation on the curated prompt set
- [ ] Retrieval add-on: look up a Wikipedia passage before answering

## References

- Sahoo et al., 2024. *Simple and Effective Masked Diffusion Language Models* (MDLM).
- Shi et al., 2024. *Simplified and Generalized Masked Diffusion for Discrete Data* (MD4).
- Nie et al., 2025. *Large Language Diffusion Models* (LLaDA).
- Ou et al., 2024. *Your Absorbing Discrete Diffusion Secretly Models the Conditional Distributions of Clean Data*.
- Chang et al., 2022. *MaskGIT: Masked Generative Image Transformer* (confidence-based decoding).
- Arriola et al., 2025. *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models*.
- Penedo et al., 2024. *The FineWeb Datasets* (FineWeb-Edu).
- Rae et al., 2020. *Compressive Transformers for Long-Range Sequence Modelling* (PG-19).
