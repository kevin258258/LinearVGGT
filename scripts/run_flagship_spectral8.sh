#!/usr/bin/env bash
set -euo pipefail

# Flagship Near-Lossless Hybrid LinearVGGT on 2x H20:
#   - Operator: PolaFormer-Pure (Stage-1 & 3D winner, 0.08M linear core params)
#   - Softmax layers (8/24): L10-L16 (Epipolar core + shoulders) + L19 (Frame-0 anchor broadcast)
#   - Stage 1: 250 steps Attention Transfer
#   - Stage 2: 800 steps LoRA (rank=24, alpha=48) end-to-end self-distillation
#   - Full 7-scene Part-A zero-shot evaluation (5 core + 2 failure cases)

DATA_ROOT="${HOME}/runs/data/ai206_vggt/distill_compact"
EVAL_ROOT="${HOME}/runs/data/ai206_vggt/eval_compact"
VGGT_CKPT="${HOME}/models/VGGT-1B/model.pt"
NPROC="${NPROC:-2}"

SOFTMAX_LAYERS="10,11,12,13,14,15,16,19"
RUN_NAME="flagship_polaformer_spectral8_r24"
S1_DIR="outputs/stage1_ablations/${RUN_NAME}"
S2_DIR="outputs/stage2/${RUN_NAME}"
EVAL_DIR="outputs/eval_hybrid/${RUN_NAME}"

echo "=== [Flagship 1/3] Stage-1 Attention Transfer: PolaFormer + L10-L16,L19 ==="
torchrun --standalone --nproc_per_node="${NPROC}" scripts/train_stage1_transfer.py \
    --vggt-ckpt "${VGGT_CKPT}" \
    --data-root "${DATA_ROOT}" \
    --output-dir "${S1_DIR}" \
    --operator polaformer \
    --softmax-layers "${SOFTMAX_LAYERS}" \
    --num-views 12 \
    --steps 250 \
    --val-batches 16 \
    --lr 3e-3 \
    --log-every 50

echo ""
echo "=== [Flagship 2/3] Stage-2 End-to-End Self-Distillation (800 steps, LoRA r=24) ==="
torchrun --standalone --nproc_per_node="${NPROC}" scripts/train_stage2_distill.py \
    --vggt-ckpt "${VGGT_CKPT}" \
    --stage1-ckpt "${S1_DIR}/stage1_ckpt.pt" \
    --data-root "${DATA_ROOT}" \
    --output-dir "${S2_DIR}" \
    --operator polaformer \
    --softmax-layers "${SOFTMAX_LAYERS}" \
    --lora-rank 24 \
    --lora-alpha 48 \
    --num-views 12 \
    --steps 800 \
    --grad-accum 2 \
    --lr 3e-4 \
    --linear-lr-mult 2.0 \
    --val-every 160 \
    --val-batches 12 \
    --log-every 40

BEST_CKPT="${S2_DIR}/stage2_best.pt"
if [[ ! -f "${BEST_CKPT}" ]]; then
    BEST_CKPT="${S2_DIR}/stage2_last.pt"
fi

echo ""
echo "=== [Flagship 3/3] Full 7-Scene Zero-Shot Evaluation ==="
METHOD_LABEL="LinearVGGT-Flagship-Pola-S8"

# Core 5 benchmarks
python3 scripts/eval_vggt.py --dataset tum --scene-dir "${EVAL_ROOT}/tum/rgbd_dataset_freiburg1_desk" \
    --ckpt "${VGGT_CKPT}" --hybrid-ckpt "${BEST_CKPT}" --method-name "${METHOD_LABEL}" \
    --stride 2 --max-frames 32 --out-dir "${EVAL_DIR}"

python3 scripts/eval_vggt.py --dataset 7scenes --scene-dir "${EVAL_ROOT}/7scenes/heads/seq-01" \
    --ckpt "${VGGT_CKPT}" --hybrid-ckpt "${BEST_CKPT}" --method-name "${METHOD_LABEL}" \
    --stride 6 --max-frames 32 --out-dir "${EVAL_DIR}"

python3 scripts/eval_vggt.py --dataset tum --scene-dir "${EVAL_ROOT}/tum/rgbd_dataset_freiburg3_long_office_household" \
    --ckpt "${VGGT_CKPT}" --hybrid-ckpt "${BEST_CKPT}" --method-name "${METHOD_LABEL}" \
    --stride 16 --max-frames 32 --out-dir "${EVAL_DIR}"

python3 scripts/eval_vggt.py --dataset tum --scene-dir "${EVAL_ROOT}/tum/rgbd_dataset_freiburg3_long_office_household" \
    --ckpt "${VGGT_CKPT}" --hybrid-ckpt "${BEST_CKPT}" --method-name "${METHOD_LABEL}" \
    --stride 5 --max-frames 100 --out-dir "${EVAL_DIR}"

python3 scripts/eval_vggt.py --dataset tum --scene-dir "${EVAL_ROOT}/tum/rgbd_dataset_freiburg3_long_office_household" \
    --ckpt "${VGGT_CKPT}" --hybrid-ckpt "${BEST_CKPT}" --method-name "${METHOD_LABEL}" \
    --stride 2 --max-frames 200 --out-dir "${EVAL_DIR}"

# 2 Failure cases (for full parity with Part A)
python3 scripts/eval_vggt.py --dataset tum --scene-dir "${EVAL_ROOT}/tum/rgbd_dataset_freiburg3_structure_notexture_near" \
    --ckpt "${VGGT_CKPT}" --hybrid-ckpt "${BEST_CKPT}" --method-name "${METHOD_LABEL}" \
    --stride 4 --max-frames 32 --out-dir "${EVAL_DIR}"

python3 scripts/eval_vggt.py --dataset tum --scene-dir "${EVAL_ROOT}/tum/rgbd_dataset_freiburg3_walking_xyz" \
    --ckpt "${VGGT_CKPT}" --hybrid-ckpt "${BEST_CKPT}" --method-name "${METHOD_LABEL}" \
    --stride 5 --max-frames 32 --out-dir "${EVAL_DIR}"

echo "=== FLAGSHIP RUN COMPLETED ==="
