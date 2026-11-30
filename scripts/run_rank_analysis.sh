#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1

python3 scripts/analyze_global_attn_rank.py \
  --ckpt "${HOME}/models/VGGT-1B/model.pt" \
  --out-dir "${HOME}/code/ai206_vggt/outputs/rank_analysis" \
  --num-views 8 \
  --svd-rows 1024
