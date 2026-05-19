#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

python -u "${ROOT_DIR}/selfrag/workflow/train_warmup.py" \
  --train_file "${ROOT_DIR}/selfrag/datasets/webqsp/processed/warmup_data.parquet" \
  --save_path "${ROOT_DIR}/selfrag/checkpoints/debug" \
  --hidden_dim 64 \
  --num_gnn_layers 1 \
  --lr 1e-4 \
  --epochs 1 \
  --add_reverse \
  --device cuda \
  --max_samples 3 \
  --eval_examples 2 \
  --log_every 1 \
  "$@"
