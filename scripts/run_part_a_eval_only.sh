#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1

CKPT="${HOME}/models/VGGT-1B/model.pt"
DATA="${HOME}/runs/data/ai206_vggt/eval_compact"
OUT="${HOME}/code/ai206_vggt/outputs/baseline_vggt"

echo "=== [1/7] TUM-RGBD freiburg1_desk (s15 -> compact s3, N=32) ==="
python3 scripts/eval_vggt.py \
  --dataset tum \
  --scene-dir "${DATA}/tum/rgbd_dataset_freiburg1_desk" \
  --ckpt "${CKPT}" \
  --stride 3 --max-frames 32 \
  --out-dir "${OUT}"

echo "=== [2/7] 7-Scenes heads/seq-01 (s25 -> compact s5, N=32) ==="
python3 scripts/eval_vggt.py \
  --dataset 7scenes \
  --scene-dir "${DATA}/7scenes/heads/seq-01" \
  --ckpt "${CKPT}" \
  --stride 5 --max-frames 32 \
  --out-dir "${OUT}"

echo "=== [3/7] TUM-RGBD fr3_long_office sparse (s60 -> compact s12, N=32) ==="
python3 scripts/eval_vggt.py \
  --dataset tum \
  --scene-dir "${DATA}/tum/rgbd_dataset_freiburg3_long_office_household" \
  --ckpt "${CKPT}" \
  --stride 12 --max-frames 32 \
  --out-dir "${OUT}"

echo "=== [4/7] TUM-RGBD fr3_long_office dense (s20 -> compact s4, N=100) ==="
python3 scripts/eval_vggt.py \
  --dataset tum \
  --scene-dir "${DATA}/tum/rgbd_dataset_freiburg3_long_office_household" \
  --ckpt "${CKPT}" \
  --stride 4 --max-frames 100 \
  --out-dir "${OUT}"

echo "=== [5/7] TUM-RGBD fr3_long_office long (s10 -> compact s2, N=200) ==="
python3 scripts/eval_vggt.py \
  --dataset tum \
  --scene-dir "${DATA}/tum/rgbd_dataset_freiburg3_long_office_household" \
  --ckpt "${CKPT}" \
  --stride 2 --max-frames 200 \
  --out-dir "${OUT}"

echo "=== [6/7] Failure Case 1: Dynamic (TUM fr3_walking_xyz, s15 -> compact s3, N=32) ==="
python3 scripts/eval_vggt.py \
  --dataset tum \
  --scene-dir "${DATA}/tum/rgbd_dataset_freiburg3_walking_xyz" \
  --ckpt "${CKPT}" \
  --stride 3 --max-frames 32 \
  --out-dir "${OUT}"

echo "=== [7/7] Failure Case 2: Weak-Texture (TUM fr3_structure_notexture_near, s15 -> compact s3, N=32) ==="
python3 scripts/eval_vggt.py \
  --dataset tum \
  --scene-dir "${DATA}/tum/rgbd_dataset_freiburg3_structure_notexture_near" \
  --ckpt "${CKPT}" \
  --stride 3 --max-frames 32 \
  --out-dir "${OUT}"

echo "=== ALL 7 PART A VGGT EVALUATIONS COMPLETE ==="
