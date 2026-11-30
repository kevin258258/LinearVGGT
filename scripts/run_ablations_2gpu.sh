#!/usr/bin/env bash
set -euo pipefail

# 2x H20 Controlled Ablation Suite (zero directory overlap with c8323e6b):
#   1) abl_elu_spectral5_r16      : ELU+1 operator baseline (same spectral_5 layers)
#   2) abl_hedgehog_uniform5_r16  : Uniform 5-layer Softmax [2,7,12,17,22] (same budget)
#   3) abl_hedgehog_reverse5_r16  : Lowest-rank 5-layer Softmax [0,1,21,22,23] (control)

DATA_ROOT="${HOME}/runs/data/ai206_vggt/distill_compact"
VGGT_CKPT="${HOME}/models/VGGT-1B/model.pt"
NPROC="${NPROC:-2}"

echo "=== [Ablation 1/3] ELU+1 + spectral_5 (using completed Stage-1 elu ckpt) ==="
OPERATOR=elu SOFTMAX_PRESET=spectral_5 \
    STAGE1_CKPT="outputs/stage1_shootout/elu/stage1_ckpt.pt" \
    LORA_RANK=16 STEPS=500 NUM_VIEWS=12 NPROC="${NPROC}" \
    RUN_NAME="abl_elu_spectral5_r16" \
    bash scripts/run_stage2_and_eval.sh

echo ""
echo "=== [Ablation 2/3] Hedgehog + uniform_5 [2,7,12,17,22] ==="
torchrun --standalone --nproc_per_node="${NPROC}" scripts/train_stage1_transfer.py \
    --vggt-ckpt "${VGGT_CKPT}" \
    --data-root "${DATA_ROOT}" \
    --output-dir "outputs/stage1_ablations/hedgehog_uniform5" \
    --operator hedgehog \
    --softmax-layers uniform_5 \
    --num-views 12 \
    --steps 200 \
    --val-batches 12 \
    --lr 3e-3 \
    --log-every 50

OPERATOR=hedgehog SOFTMAX_PRESET=uniform_5 \
    STAGE1_CKPT="outputs/stage1_ablations/hedgehog_uniform5/stage1_ckpt.pt" \
    LORA_RANK=16 STEPS=500 NUM_VIEWS=12 NPROC="${NPROC}" \
    RUN_NAME="abl_hedgehog_uniform5_r16" \
    bash scripts/run_stage2_and_eval.sh

echo ""
echo "=== [Ablation 3/3] Hedgehog + reverse_5 [0,1,21,22,23] (Lowest-Rank Control) ==="
torchrun --standalone --nproc_per_node="${NPROC}" scripts/train_stage1_transfer.py \
    --vggt-ckpt "${VGGT_CKPT}" \
    --data-root "${DATA_ROOT}" \
    --output-dir "outputs/stage1_ablations/hedgehog_reverse5" \
    --operator hedgehog \
    --softmax-layers reverse_5 \
    --num-views 12 \
    --steps 200 \
    --val-batches 12 \
    --lr 3e-3 \
    --log-every 50

OPERATOR=hedgehog SOFTMAX_PRESET=reverse_5 \
    STAGE1_CKPT="outputs/stage1_ablations/hedgehog_reverse5/stage1_ckpt.pt" \
    LORA_RANK=16 STEPS=500 NUM_VIEWS=12 NPROC="${NPROC}" \
    RUN_NAME="abl_hedgehog_reverse5_r16" \
    bash scripts/run_stage2_and_eval.sh

echo "=== ALL 2-GPU ABLATIONS COMPLETED ==="
