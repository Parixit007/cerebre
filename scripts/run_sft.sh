#!/bin/zsh
# Stage 2 conversational fine-tuning (starts from runs/pretrain_p2/last_ema_fp16.pt). Resumable.
cd "$(dirname "$0")/.."
exec caffeinate -i .venv/bin/python scripts/train.py configs/model_p2.yaml configs/train_sft.yaml "$@"
