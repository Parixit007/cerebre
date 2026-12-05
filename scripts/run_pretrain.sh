#!/bin/zsh
# Stage 1 pretraining. Safe to stop (Ctrl-C) and re-run: it resumes from runs/pretrain_p2/ckpt_last.pt.
# caffeinate -i keeps the Mac awake (idle sleep) while training runs; keep the charger connected.
cd "$(dirname "$0")/.."
exec caffeinate -i .venv/bin/python scripts/train.py configs/model_p2.yaml configs/train_pretrain.yaml "$@"
