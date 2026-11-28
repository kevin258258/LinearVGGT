#!/usr/bin/env bash
set -euo pipefail

# Run full Part A VGGT reproduction, component profiling, and zero-shot benchmark evaluation on 1x H20.
# Paths resolve from $HOME so they work identically on both tfxpt dev and TI-ONE GPU worker (/home/guest/data).

CKPT="${HOME}/models/VGGT-1B/model.pt"
DATA_ROOT="${HOME}/runs/data/ai206_vggt/eval_compact"
OUT_SMOKE="${HOME}/code/ai206_vggt/outputs/smoke_test"
OUT_VGGT="${HOME}/code/ai206_vggt/outputs/baseline_vggt"

echo "=== [1/6] VGGT-1B Smoke Test & Component Profiling (N=8..256) ==="
python3 scripts/run_vggt_smoke.py \
  --ckpt "${CKPT}" \
  --out-dir "${OUT_SMOKE}" \
  --profile-views 8 16 32 64 128 200 256

echo "=== [2/6] TUM-RGBD freiburg1_desk (orig stride=15 -> compact stride=3, N=32) ==="
python3 scripts/eval_vggt.py \
  --dataset tum \
  --scene-dir "${DATA_ROOT}/tum/rgbd_dataset_freiburg1_desk" \
  --ckpt "${CKPT}" \
  --stride 3 --max-frames 32 \
  --out-dir "${OUT_VGGT}"

echo "=== [3/6] 7-Scenes heads/seq-01 (orig stride=25 -> compact stride=5, N=32) ==="
python3 scripts/eval_vggt.py \
  --dataset 7scenes \
  --scene-dir "${DATA_ROOT}/7scenes/heads/seq-01" \
  --ckpt "${CKPT}" \
  --stride 5 --max-frames 32 \
  --out-dir "${OUT_VGGT}"

echo "=== [4/6] TUM-RGBD fr3_long_office (sparse N=32, dense N=100, and long N=200) ==="
python3 scripts/eval_vggt.py \
  --dataset tum \
  --scene-dir "${DATA_ROOT}/tum/rgbd_dataset_freiburg3_long_office_household" \
  --ckpt "${CKPT}" \
  --stride 12 --max-frames 32 \
  --out-dir "${OUT_VGGT}"

python3 scripts/eval_vggt.py \
  --dataset tum \
  --scene-dir "${DATA_ROOT}/tum/rgbd_dataset_freiburg3_long_office_household" \
  --ckpt "${CKPT}" \
  --stride 4 --max-frames 100 \
  --out-dir "${OUT_VGGT}"

python3 scripts/eval_vggt.py \
  --dataset tum \
  --scene-dir "${DATA_ROOT}/tum/rgbd_dataset_freiburg3_long_office_household" \
  --ckpt "${CKPT}" \
  --stride 2 --max-frames 200 \
  --out-dir "${OUT_VGGT}"

echo "=== [5/6] Failure Case 1: Dynamic Scene (TUM fr3_walking_xyz, orig stride=15 -> compact stride=3, N=32) ==="
python3 scripts/eval_vggt.py \
  --dataset tum \
  --scene-dir "${DATA_ROOT}/tum/rgbd_dataset_freiburg3_walking_xyz" \
  --ckpt "${CKPT}" \
  --stride 3 --max-frames 32 \
  --out-dir "${OUT_VGGT}"

echo "=== [6/6] Failure Case 2: Weak-Texture Scene (TUM fr3_structure_notexture_near, orig stride=15 -> compact stride=3, N=32) ==="
python3 scripts/eval_vggt.py \
  --dataset tum \
  --scene-dir "${DATA_ROOT}/tum/rgbd_dataset_freiburg3_structure_notexture_near" \
  --ckpt "${CKPT}" \
  --stride 3 --max-frames 32 \
  --out-dir "${OUT_VGGT}"

echo "=== ALL PART A VGGT EVALUATIONS COMPLETE ==="
