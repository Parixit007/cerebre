<div align="center">

# Cerebre

**A diffusion language model, trained from scratch.**

Cerebre writes every word of a reply at once, starting from pure noise, and sharpens the whole thing step by step.
No word-by-word typing, no pretrained weights, and trained entirely on free hardware.

![parameters](https://img.shields.io/badge/parameters-99.7M-f2936b)
![model](https://img.shields.io/badge/model-masked%20diffusion-555)
![pretrained weights](https://img.shields.io/badge/pretrained%20weights-none-2ea44f)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch&logoColor=white)
![stage 1](https://img.shields.io/badge/stage%201-31.7k%20%2F%2040k%20steps-3a74c0)

<img src="docs/images/ui_home.jpg" width="720" alt="The Cerebre chat interface: a dark page with the headline 'Explain all at once.' (the first word changes) and a line about how Cerebre writes, above a message box">

</div>

---

## Contents

- [What makes Cerebre different](#what-makes-cerebre-different)
- [Watch it think](#watch-it-think)
- [Where training stands](#where-training-stands)
- [How it works](#how-it-works)
- [The model](#the-model)
- [Training data](#training-data)
- [Training on free GPUs](#training-on-free-gpus)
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

## Watch it think

A real reply from the step-10,000 checkpoint, captured at five moments. Grey bars are still-masked tokens,
**peach** marks the words committed since the previous snapshot. The model places "the most famous", "Society"
and the dates out of order, then connects them.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/denoising_dark.svg">
  <img alt="Five snapshots of one reply being denoised over 40 steps. At step 0 every token is a grey bar; by step 10 'one of the most famous and influential mathematic' and 'world' appear; by step 20 'He was a member of the ... Society'; by step 30 'Astronomical' and 'from 18.. to 19..'; at step 40 the full sentence reads: Isaac Newton was one of the most famous and influential mathematicians in the world. He was a member of the Astronomical Society from 1875 to 1902." src="docs/images/denoising_light.svg" width="640">
</picture>

<sub>One sample from a pretraining checkpoint (25% of the way through Stage 1), chosen from six seeds; the facts are
not reliable yet. Regenerate with `scripts/make_readme_figures.py --denoise <checkpoint>`.</sub>

## Where training stands

| Stage | What it teaches | Status |
|---|---|---|
| **Stage 1: pretraining** | English, facts and style from 5.2 billion tokens of web and encyclopedia text | **31,736 / 40,000 steps** saved; a fourth session is training towards ~36,700 |
| **Stage 1b: book anneal** | 3,000 more steps (40,000 → 43,000) on textbooks, public-domain books and top-rated web pages, with the learning rate decaying to 0 | next |
| **Stage 2: chat fine-tuning** | the conversation format, greetings, ~100-word answers | after that |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/training_curve_dark.png">
  <img alt="Line chart of loss against training step for the first 31,736 steps. Training loss falls from 8.7 to about 3.4; validation loss with EMA weights falls from 7.8 at step 500 to 3.55 at step 10,000, 3.40 at step 20,000 and 3.32 at step 31,500, still slowly going down." src="docs/images/training_curve_light.png" width="760">
</picture>

Validation loss tracks training loss closely, so the model is learning general patterns rather than memorising.
It sees each training token less than once, which keeps overfitting off the table.

| Step | Validation loss, EMA weights | Validation loss, raw weights |
|---|---|---|
| 10,000 | 3.553 | 3.678 |
| 20,000 | 3.397 | 3.528 |
| 31,500 | **3.320** | 3.479 |

The EMA (running-average) weights score clearly better than the raw weights, so the EMA snapshots are the ones to
chat with. The learning rate stays at 6e-4 until step 34,000 and then decays to 6e-5 by step 40,000
(warmup-stable-decay); loss usually drops noticeably during that decay.

**The same prompt, as training goes on** (`"Isaac Newton was"`, written during training):

| Step | Continuation (first sentence or two) |
|---|---|
| 2,500 | *appointed by the University of Sciences. History. The name of the book was made and is said to be found at the same time.* |
| 5,000 | *one of the functions of Newton. In 1972 he was appointed to the Department of Mathematics, Computerology, and professor of Department of Physics…* |
| 7,500 | *born in Nashville, Tennessee. Born in Nashville, Kentucky in 1928. Newton was the son of James Taylor…* |
| 10,000 | *one of the most famous and influential mathematicians in the world. He was a member of the Astronomical Society from 1875 to 1902.* |
| 20,000 | *the first of Sir Isaac Newton. He was born in 1795 and died in 1802. Sir Isaac Newton was born at King's Hall, Cambridge, London, the son of Thomas Hugh Newton…* |
| 30,000 | *the first president of the country. In 1958, Newton was elected Vice President the United States Senate. He served as vice of the House of Representatives…* |

Grammar arrives first, then topic and structure: by step 30,000 the text reads like a fluent encyclopedia
biography. The facts are still invented and mixed up; a 100M model only partly memorises facts, which is why the
book anneal, chat fine-tuning and a retrieval add-on are planned.

## How it works

```mermaid
flowchart LR
    A["Raw text<br/>FineWeb-Edu + Wikipedia"] --> B["Clean, dedupe,<br/>tokenize (16k BPE)"]
    B --> C["Stage 1<br/>pretrain on Kaggle 2× T4"]
    C --> C2["Stage 1b<br/>anneal on books"]
    C2 --> D["Stage 2<br/>chat fine-tune"]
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
| Parameters | **99.7 M** |
| Layers / width / heads | 18 / 640 / 10 (head size 64) |
| Feed-forward | SwiGLU, hidden size 1,728 |
| Attention | bidirectional (no causal mask), QK-norm |
| Positions | RoPE, context 512 tokens |
| Normalisation | pre-norm RMSNorm |
| Output | tied to the input embedding |
| Tokenizer | byte-level BPE, 16,384 tokens, trained on this corpus (1.47 tokens per word) |
| Training | AdamW, lr 6e-4 (1,000 warm-up steps, constant to step 34,000, then decay to 6e-5), 131,072 tokens per step, fp16 mixed precision, EMA weights |

## Training data

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/data_mix_dark.png">
  <img alt="Bar chart of Stage 1 training tokens: FineWeb-Edu 4.89 billion (80%), English Wikipedia 1.21 billion (20%), Simple English Wikipedia 0.05 billion (1%)." src="docs/images/data_mix_light.png" width="720">
</picture>

Training draws from the sources in a fixed mix (FineWeb-Edu 62%, English Wikipedia 32%, Simple Wikipedia 6%).

| Stage | Source | License |
|---|---|---|
| Pretraining | FineWeb-Edu (sample-10BT, 6 shards) | ODC-By 1.0 |
| Pretraining | English Wikipedia 2023-11-01 (24 shards, articles up to 400 words) | CC BY-SA 4.0 |
| Pretraining | Simple English Wikipedia 2023-11-01 | CC BY-SA 4.0 |
| Book anneal | OpenStax textbooks (English; only collections licensed CC BY, no NC/ND) | CC BY 4.0 |
| Book anneal | Project Gutenberg books via PG-19 | public domain (dataset Apache-2.0) |
| Book anneal | FineWeb-Edu pages not used in Stage 1, educational score ≥ 4 | ODC-By 1.0 |
| Chat fine-tuning | OpenAssistant oasst2 (English, best-ranked replies) | Apache-2.0 |
| Chat fine-tuning | databricks-dolly-15k | CC BY-SA 3.0 |
| Chat fine-tuning | Template questions over Wikipedia leads ("Who was X?", "Explain X.") | CC BY-SA 4.0 |
| Chat fine-tuning | `data_static/identity.jsonl`, hand-written greetings and identity | — |

Text is normalised, filtered with quality heuristics and exact-duplicate removal before tokenizing; the
fine-tuning data also gets MinHash near-duplicate removal.

The book anneal (`configs/train_kaggle_anneal.yaml`) mixes 45% unseen top-rated FineWeb-Edu, 20% books,
1.5% OpenStax (2 M tokens, about three passes) and 33.5% Stage 1 data so the model does not drift.

## Training on free GPUs

Cerebre started training on a fanless MacBook Air M4, then moved to Kaggle's free tier: two NVIDIA T4 GPUs, up to
30 GPU-hours a week, sessions of up to 12 hours. Each session trains for about 11 hours, saves, and the next session
resumes from that checkpoint. The first three sessions ended at steps 10,051, 20,944 and 31,736 (about 10,900 steps
per session); `kaggle/pretrain/run.py` can also stop after a set number of steps or hours to fit the GPU time left
in the week.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/throughput_dark.png">
  <img alt="Bar chart of training speed in tokens per second: MacBook Air M4 sustained 1,240; Kaggle 2× T4 first version 12,648; Kaggle 2× T4 optimised 34,194." src="docs/images/throughput_light.png" width="720">
</picture>

A benchmark notebook (`euno-bench`) found where the first Kaggle version lost time. Three changes gave a **2.7×**
speed-up, cutting the full 40,000-step run from ~115 to ~43 GPU-hours:

| Change | Why it helps |
|---|---|
| Copy the 12.3 GB of tokens to local disk at the start (1.2 min) | Kaggle's input folder is slow for small random reads: data loading took 1.9 s per batch |
| Output layer in fp16 | uses the T4's tensor cores for the largest matrix multiply (640 × 16,384) |
| `torch.compile` each Transformer block | fuses kernels; one compiled graph is shared by all 18 blocks |

<details>
<summary><b>Kaggle setup and commands</b></summary>

The Kaggle items keep their original `euno-*` names from before the project was renamed to Cerebre: Kaggle cannot
rename a notebook or dataset without starting a new one that has none of the old outputs.

| Kaggle item (all private) | What it is |
|---|---|
| dataset `euno-code` | code, configs, tokenizer and fine-tuning data (`kaggle/build_code_dataset.py`) |
| notebooks `euno-data-prep` + `euno-data-prep-tpu` | download, clean and tokenize the corpus in two halves, in parallel |
| notebook `euno-bench` | training-speed comparison on one T4 (`scripts/bench_cuda.py`) |
| notebook `euno-pretrain` | Stage 1 on 2× T4 with `torchrun` (DDP), ~11 h per session, resumable |
| notebook `euno-ckpt-relay` (CPU, ~20 s) | copies the newest checkpoint (highest saved step) into its own output for the next session |
| notebook `euno-data-prep-books` (CPU) | downloads and tokenizes the book-anneal data |
| notebook `euno-pretrain-tpu` | TPU version of `euno-pretrain` (parked, see below) |
| notebooks `euno-gpu-probe`, `euno-tpu-probe`, `euno-tpu-check` | quick checks of the machine, image and accelerator a session really gets |

```bash
.venv/bin/python kaggle/build_code_dataset.py && .venv/bin/kaggle datasets version -p kaggle/build/euno-code -m "update"
.venv/bin/kaggle kernels push -p kaggle/ckpt_relay                       # after each session: hand over the checkpoint
.venv/bin/kaggle kernels push -p kaggle/pretrain --accelerator NvidiaTeslaT4
.venv/bin/kaggle kernels status parixitsinghbalot/euno-pretrain
.venv/bin/python scripts/kaggle_watch.py train          # live progress view in the terminal
```

From the second session on, `euno-pretrain` takes `euno-ckpt-relay` as an input, finds the previous `ckpt_last.pt`
there and resumes. (Listing `euno-pretrain` as its own input also works in principle, but the relay keeps each
session's input fixed and was simpler to debug during a long GPU queue.) To download files from a finished session while a newer one is
running, name the version: `kaggle kernels output parixitsinghbalot/euno-pretrain/2 -p <dir>`.

For the book anneal, set `PHASE = "anneal"` in `kaggle/pretrain/run.py` and add `euno-data-prep-books` to the
`kernel_sources` in `kaggle/pretrain/kernel-metadata.json`.

</details>

<details>
<summary><b>TPU port (written, not used yet)</b></summary>

Kaggle also offers 20 TPU-hours a week. `scripts/train_tpu.py` is a PyTorch/XLA version of the trainer: one
process per TPU chip, static tensor shapes (short sequences are padded), bf16, and the same checkpoint format as
the GPU trainer, so a run can move between GPU and TPU. It passed a GPU → TPU trainer → GPU round trip on CPU (a
mode that stands in for XLA), with identical checkpoint keys and the GPU optimizer and loss-scale state preserved.
It has not run on a real TPU: Kaggle gives TPUs only to identity-verified accounts, so the port is parked
(`kaggle/pretrain_tpu/` is the matching notebook).

</details>

<details>
<summary><b>Measurements from the MacBook Air M4 phase</b></summary>

| Config | Precision | Micro-batch × 512 | Tokens/s (cold) | Peak memory |
|---|---|---|---|---|
| P2 100M | bf16 | 8 | 1,647 | 9.0 GB |
| P2 100M | fp32 | 8 | 1,633 | 11.6 GB |
| P2 100M | bf16 | 4 | 1,499–1,544 | 5.7–6.3 GB |
| P2 100M | bf16 + gradient checkpointing | 8 | 1,326 | 5.6 GB |

- bf16 was no faster than fp32 on the M4 GPU; it only saved memory.
- Sustained speed settled about 20% below cold (~1,240 tokens/s) on the fanless Air.
- Training was duty-cycled with thermal protection: pause at 90 °C, resume at 65 °C, 15 minutes on / 5 off.
- Variable tensor shapes made the MPS backend cache a new graph per shape, so all shapes are kept static.

</details>

## Chat interface

A local web app (`scripts/chat_web.py`) that streams every denoising step from the model.

<img src="docs/images/ui_denoising.jpg" width="720" alt="A reply to 'Isaac Newton was' at step 24: 'a member of the … House of Representatives ( … ) from 189… to 190…' with the missing words still shown as scrambled letters, and a progress bar at 24 of 160 words placed">

<img src="docs/images/ui_heatmap.jpg" width="720" alt="A finished reply to 'Isaac Newton was' with the confidence heatmap on: each word has an orange background whose strength shows how sure the model was, with a legend from unsure to sure">

- **Live denoising:** hidden words shimmer as random letters and lock in, glowing orange, as the model commits them.
  The block being written is highlighted; later blocks are dimmed.
- **Replay:** after a reply, scrub through every step with a slider.
- **Heatmap:** colour each word by the model's confidence, or by the order it was committed; hover for details.
- **Speed presets:** Fast (16 steps), Balanced (64) or Careful (160), plus full control of length, block size,
  temperature, top-p, repetition penalty and guidance.
- **Two modes:** Chat, or Continue text for pretraining checkpoints that haven't learned the chat format yet.
- **Chat history:** click the logo (top left) to open past conversations; reopen, continue, or delete them.
  Chats are saved in your browser (`localStorage`), with Replay and Heatmap still working on reopened replies.
- **Logo:** an open orange "C" that spins while the model is writing and stops when the reply is done.

## Quick start

Requires Python 3.12+ and [uv](https://github.com/astral-sh/uv).

```bash
git clone https://github.com/Parixit007/euno_dlm.git
cd euno_dlm
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q
```

**Chat with a checkpoint.** Put a checkpoint under `runs/<run>/` (trained weights are not published yet), then:

```bash
.venv/bin/python scripts/chat_web.py                 # opens on http://127.0.0.1:7860
.venv/bin/python scripts/chat.py runs/pretrain_kaggle/ema_step031736_fp16.pt --show-steps   # terminal chat
```

**Train it yourself.**

```bash
.venv/bin/python scripts/prepare_pretrain.py --sources simplewiki,fineweb_edu
.venv/bin/python scripts/prepare_pretrain.py --sources enwiki --max-files 12
.venv/bin/python scripts/build_sft.py
.venv/bin/python scripts/train_tokenizer.py
.venv/bin/python scripts/tokenize_pretrain.py
scripts/run_pretrain.sh          # Stage 1 (resumable; Ctrl-C saves a checkpoint)
scripts/run_sft.sh               # Stage 2
.venv/bin/python scripts/evaluate.py runs/sft_p2/best_ema_fp16.pt
```

Checkpoints: `ckpt_last.pt` (full training state, ~1.6 GB, saved every 30 minutes, written atomically),
fp16 EMA snapshots (~200 MB), and `best_ema_fp16.pt` chosen by validation loss.

## Project layout

```
cerebre/model/         bidirectional Transformer denoiser (RoPE, RMSNorm, SwiGLU, QK-norm, tied head)
cerebre/diffusion/     forward masking, diffusion loss, reverse-diffusion sampler
cerebre/data/          text normalisation and quality filters
cerebre/train/         data streams, checkpointing, system and thermal monitors
cerebre/web/           chat interface (single HTML file)
cerebre/tokenizer.py   byte-level BPE wrapper and chat format
cerebre/inference.py   model loading and chat session
scripts/            data prep, training (GPU and TPU), benchmarks, evaluation, chat, README figures
scripts/laptop/     GPU check for a spare training laptop (speed, memory, samples) and its SSH setup
kaggle/             Kaggle notebooks: data prep, benchmark, pretraining, checkpoint relay, book anneal, TPU
configs/            model and training configs (model_p2.yaml is the 100M model, train_kaggle_anneal.yaml the book anneal)
data_static/        hand-written identity examples and evaluation prompts
docs/               design notes and README figures
tests/              model and diffusion tests
data/, runs/        generated data and checkpoints (git-ignored)
```

## Roadmap

- [x] Design: 100M-parameter pure masked-diffusion model, trained from scratch
- [x] Model, diffusion loss, sampler with blocks, guidance and confidence-based unmasking
- [x] Data pipeline: 6.14 billion clean training tokens
- [x] Kaggle training at 34,194 tokens/s on 2× T4 (2.7× faster than the first version)
- [x] Chat interface with live denoising, replay and heatmaps
- [ ] Stage 1 pretraining: 40,000 steps (31,736 done)
- [ ] Book anneal: 3,000 steps on textbooks, public-domain books and top-rated web pages
- [ ] Stage 2 chat fine-tuning, possibly with a 1,024-token context
- [ ] Evaluation on the curated prompt set
- [ ] Grow the trained model to ~300–400M parameters and keep improving it weekly
- [x] PyTorch/XLA port of the trainer for Kaggle's free TPUs
- [ ] Train on TPUs (needs an identity-verified Kaggle account)
- [ ] Retrieval add-on: look up a Wikipedia passage before answering

## References

- Sahoo et al., 2024. *Simple and Effective Masked Diffusion Language Models* (MDLM).
- Shi et al., 2024. *Simplified and Generalized Masked Diffusion for Discrete Data* (MD4).
- Nie et al., 2025. *Large Language Diffusion Models* (LLaDA).
- Ou et al., 2024. *Your Absorbing Discrete Diffusion Secretly Models the Conditional Distributions of Clean Data*.
- Chang et al., 2022. *MaskGIT: Masked Generative Image Transformer* (confidence-based decoding).
- Arriola et al., 2025. *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models*.
- Penedo et al., 2024. *The FineWeb Datasets* (FineWeb-Edu).
