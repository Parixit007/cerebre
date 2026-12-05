# EUNO_DLM project journal

A dated log of what was done, what went wrong, what we achieved and what we decided.
Times are IST (UTC+5:30). Newest entries at the bottom. "~" marks a time reconstructed afterwards.

Each entry uses the same headings: **Done**, **Problems**, **Results**, **Decisions** (skip a heading when empty).

---

## Before this journal (summary, 2026-12-04 to 2026-12-05 morning)

**Done**
- Designed EUNO: a ~100M-parameter masked-diffusion language model (d=640, 18 layers, 10 heads, vocab 16,384,
  context 512), trained from scratch, no pretrained weights, no autoregressive baseline. Design in `docs/DESIGN.md`.
- Implemented the model, diffusion training loss, sampler, tokenizer, training loop, evaluation, CLI chat and a web chat UI.
- Started pretraining on the Mac with thermal protection (pause at 90 °C, resume at 65 °C, 15/5 work/rest cycles).
- Moved Stage 1 pretraining to Kaggle's free 2× T4 GPUs and abandoned the Mac run.
- Prepared data on Kaggle in two halves (parts A and B): FineWeb-Edu, English Wikipedia and Simple Wikipedia,
  6.14 billion training tokens in total (12.3 GB).
- Wrote the course document "EUNO_DLM: The Complete Course" (Claude Docs).

**Problems**
- First Kaggle run was slow (12,648 tokens/s, would have needed ~115 GPU-hours). A benchmark notebook (`euno-bench`)
  found three causes: slow random reads from `/kaggle/input`, an fp32 output layer, and no compilation.
- Kaggle's log API returns "500 Server Error" early in a session; the progress view now hides it.
- Kaggle's API reports a 6-hour GPU quota, but the account's Settings page shows the real one: 30 GPU-hours per week.

**Results**
- Fixes: copy token data to local disk (12.3 GB in 1.2 min), fp16 output layer, `torch.compile` per block.
  Speed went to 34,194 tokens/s (2.7×), so the full 40,000-step run needs ~43 GPU-hours (~4 sessions).

**Decisions**
- Keep 100M parameters and train on more data rather than go bigger (user, 2026-12-05).
- Restart Stage 1 from scratch with the fast setup (~05:00, 2026-12-05).
- Claude runs the Kaggle pipeline on its own overnight (user, 2026-12-05).

---

## 2026-12-05 (Saturday)

### ~05:00 · Session 1 started (from scratch, fast setup)
**Done** — Launched `euno-pretrain` on 2× T4 with the fast setup. The weekly GPU quota reset at 05:30.
**Results** — Step 50: loss 8.32, 34,194 tokens/s, GPU memory 8.1 of 15 GB.

### 14:05 · Morning check
**Results** — Step 8,325 of 40,000; validation loss (EMA) 3.619 at step 8,000, falling at every eval.
Sample at step 7,500 writes grammatical biography-style text with invented facts (expected at this stage).

### 15:22 · Step 9,500
**Results** — Validation loss (EMA) 3.566. Speed steady at ~33,300 tokens/s.

### 15:28 · Quota check
**Results** — Kaggle Settings shows 0 of 30 GPU-hours used this week while session 1 was still running.
Kaggle seems to add a background run's time only when it ends.

### 15:30–15:58 · New chat UI
**Done** — Rebuilt `euno/web/index.html` and made `scripts/chat_web.py` stream every denoising step token by token
(word, step and confidence). Features: words shimmer as noise and lock in, Replay slider, confidence/order heatmap,
speed presets, Stop button. Three rounds of design changes from the user:
- pixel-"E" logo that dissolves into noise while the model thinks, now a square 5×5 grid, not shown in the center;
- removed the coloured background orbs, suggestion chips, pretraining note, status chip and light mode;
- one theme: black, cream and peach;
- hero sentence: letters change every 40 ms, words lock in one by one over ~4 s, then the sentence holds for ~4 s.

### ~15:58 · Session 1 ended
**Results** — Stopped cleanly at Kaggle's limit: step 10,051, 1.31 billion tokens seen, 10.97 hours.
Validation loss at step 10,000: 3.553 (EMA), 3.678 (raw). Checkpoint `ckpt_last.pt` (1.6 GB) and EMA snapshots
saved in the notebook output.

### 16:03 · Session 2 pushed
**Done** — Re-added the notebook's own output as an input (so it resumes from `ckpt_last.pt`) and pushed kernel
version 3. Status: queued, waiting for a free GPU.

### 16:05 · First real test of the model
**Done** — Downloaded the step-10,000 EMA snapshot (200 MB) to `runs/pretrain_kaggle/` and loaded it in the chat UI.
**Problems** — `kaggle kernels output` downloads only the newest version's files, which were empty because session 2
had just been pushed. Fix: ask for a specific version, e.g. `parixitsinghbalot/euno-pretrain/2`.
**Results** — The model is learning:
- writes fluent, grammatical English that stays on topic ("Isaac Newton was one of the first people to have a career
  in mathematics…");
- facts are mostly wrong or invented, and it loops on simple prompts ("Water is made of water…").
Both are normal at 25% of pretraining; repetition and facts improve with more training and with Stage 2.

### 16:10 · Decisions on future growth
**Decisions**
- Cap model size at ~400M parameters (user). That is about the most the 2× T4 GPUs can train well within the
  weekly free quota.
- After Stage 2, grow the trained 100M model (deeper/wider, starting from its own weights) instead of training a
  bigger model from scratch, and keep improving it each week with fresh data.
- Overfitting concern (user): not a risk with the current plan. Overfitting comes from repeating the same text many
  times; the model sees each of its 6.14B tokens less than once (5.2B planned), and validation loss (3.553) tracks
  training loss (~3.6). The real limit for a small model is that gains slow down, which is why we grow it later.
- Keep this journal from now on (user).

### 16:49–16:55 · Session 2 waiting for a GPU
**Problems** — Session 2 (version 3, pushed 16:03) stayed "Queued / Starting…" for 46 minutes.
**Done** — Checked the causes: quota is fine (Settings: 0 of 30 GPU-hours used), only one session is active
(Kaggle's Active Events panel), and nothing failed in our code. Cancelled version 3 and pushed it again as version 4
(16:51) in case it was a stuck request; version 4 is also queued.
**Results** — The wait is Kaggle's queue for a free 2× T4 machine at busy times. Waiting in the queue costs no quota
(only running time counts), and the week still has 6½ days for ~30 GPU-hours.
**Decisions** — Keep it queued rather than switch hardware: a single P100 would be much slower, and the current
PyTorch build may not support it. If the queue lasts many hours, reconsider.

### 17:00–17:45 · README rebuilt with figures
**Done** — Rewrote `README.md` as a presentable project page: what makes EUNO different (autoregressive vs
diffusion), a real denoising trace, training status with a loss chart and how samples improved from step 2,500 to
10,000, how it works (with the loss formula and a pipeline diagram), model and data tables, the Kaggle speed-up
story, chat-UI screenshots, quick start, roadmap and references. New `scripts/make_readme_figures.py` draws every
figure in a light and a dark variant (GitHub picks one) into `docs/images/`; the chart colours passed the
colour-blindness and contrast checks.
**Problems** — Screenshots of the chat UI came out half-animated or slow when the browser tab was in the
background; retook them with the tab in front.
**Decisions** — The denoising figure uses one sample chosen from six seeds and says so in the caption.
