#!/usr/bin/env bash
set -euo pipefail

# Stage 2 End-to-End Self-Distillation + Full Part-A Benchmark Evaluation on 4x H20.
# Usage:
#   OPERATOR=hedgehog SOFTMAX_PRESET=spectral_5 STAGE1_CKPT=outputs/stage1_shootout/hedgehog/stage1_ckpt.pt \
#     bash scripts/run_stage2_and_eval.sh

DATA_ROOT="${HOME}/runs/data/ai206_vggt/distill_compact"
EVAL_ROOT="${HOME}/runs/data/ai206_vggt/eval_compact"
VGGT_CKPT="${HOME}/models/VGGT-1B/model.pt"

OPERATOR="${OPERATOR:-hedgehog}"
SOFTMAX_PRESET="${SOFTMAX_PRESET:-spectral_5}"
STAGE1_CKPT="${STAGE1_CKPT:-}"
LORA_RANK="${LORA_RANK:-16}"
STEPS="${STEPS:-500}"
NUM_VIEWS="${NUM_VIEWS:-12}"
NPROC="${NPROC:-4}"
RUN_NAME="${RUN_NAME:-${OPERATOR}_${SOFTMAX_PRESET}_r${LORA_RANK}}"

OUT_DIR="outputs/stage2/${RUN_NAME}"
EVAL_DIR="outputs/eval_hybrid/${RUN_NAME}"

echo "=== Stage 2 Self-Distillation: ${RUN_NAME} (NPROC=${NPROC}) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

EXTRA_ARGS=()
if [[ -n "${STAGE1_CKPT}" && -f "${STAGE1_CKPT}" ]]; then
    EXTRA_ARGS+=(--stage1-ckpt "${STAGE1_CKPT}")
fi

torchrun --standalone --nproc_per_node="${NPROC}" scripts/train_stage2_distill.py \
    --vggt-ckpt "${VGGT_CKPT}" \
    --data-root "${DATA_ROOT}" \
    --output-dir "${OUT_DIR}" \
    --operator "${OPERATOR}" \
    --softmax-layers "${SOFTMAX_PRESET}" \
    --lora-rank "${LORA_RANK}" \
    --lora-alpha "$((LORA_RANK * 2))" \
    --num-views "${NUM_VIEWS}" \
    --steps "${STEPS}" \
    --grad-accum 2 \
    --lr 3e-4 \
    --linear-lr-mult 2.0 \
    --val-every 125 \
    --val-batches 12 \
    --log-every 25 \
    "${EXTRA_ARGS[@]}"

BEST_CKPT="${OUT_DIR}/stage2_best.pt"
if [[ ! -f "${BEST_CKPT}" ]]; then
    BEST_CKPT="${OUT_DIR}/stage2_last.pt"
fi

echo ""
echo "=== Evaluating ${RUN_NAME} (${BEST_CKPT}) on Part-A Zero-Shot Benchmarks ==="
METHOD_LABEL="LinearVGGT-${RUN_NAME}"

# 1. TUM fr1_desk (N=32)
python3 scripts/eval_vggt.py --dataset tum --scene-dir "${EVAL_ROOT}/tum/rgbd_dataset_freiburg1_desk" \
    --ckpt "${VGGT_CKPT}" --hybrid-ckpt "${BEST_CKPT}" --method-name "${METHOD_LABEL}" \
    --stride 2 --max-frames 32 --out-dir "${EVAL_DIR}"

# 2. 7-Scenes heads/seq-01 (N=32)
python3 scripts/eval_vggt.py --dataset 7scenes --scene-dir "${EVAL_ROOT}/7scenes/heads/seq-01" \
    --ckpt "${VGGT_CKPT}" --hybrid-ckpt "${BEST_CKPT}" --method-name "${METHOD_LABEL}" \
    --stride 6 --max-frames 32 --out-dir "${EVAL_DIR}"

# 3. TUM fr3_long_office sparse (N=32), dense (N=100), long (N=200)
python3 scripts/eval_vggt.py --dataset tum --scene-dir "${EVAL_ROOT}/tum/rgbd_dataset_freiburg3_long_office_household" \
    --ckpt "${VGGT_CKPT}" --hybrid-ckpt "${BEST_CKPT}" --method-name "${METHOD_LABEL}" \
    --stride 16 --max-frames 32 --out-dir "${EVAL_DIR}"

python3 scripts/eval_vggt.py --dataset tum --scene-dir "${EVAL_ROOT}/tum/rgbd_dataset_freiburg3_long_office_household" \
    --ckpt "${VGGT_CKPT}" --hybrid-ckpt "${BEST_CKPT}" --method-name "${METHOD_LABEL}" \
    --stride 5 --max-frames 100 --out-dir "${EVAL_DIR}"

python3 scripts/eval_vggt.py --dataset tum --scene-dir "${EVAL_ROOT}/tum/rgbd_dataset_freiburg3_long_office_household" \
    --ckpt "${VGGT_CKPT}" --hybrid-ckpt "${BEST_CKPT}" --method-name "${METHOD_LABEL}" \
    --stride 2 --max-frames 200 --out-dir "${EVAL_DIR}"

echo "=== DONE: ${RUN_NAME} ==="
