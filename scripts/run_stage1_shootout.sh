#!/usr/bin/env bash
set -euo pipefail

# Stage 1 Operator Shootout on 4x H20:
# Compares ELU+1 vs PolaFormer-Pure vs Hedgehog on the exact same Spectral-Guided
# 19 linearized layers (keeping L11-L15 Softmax), then runs zero-shot Stage-1
# sanity eval on TUM fr1_desk (N=32) + fr3_long_office (N=200 latency check).

DATA_ROOT="${HOME}/runs/data/ai206_vggt/distill_compact"
EVAL_ROOT="${HOME}/runs/data/ai206_vggt/eval_compact"
VGGT_CKPT="${HOME}/models/VGGT-1B/model.pt"
OUT_BASE="outputs/stage1_shootout"

NPROC="${NPROC:-4}"
echo "=== Stage 1 Operator Shootout (NPROC=${NPROC}) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo ""
echo "================================================================"
echo ">>> [Stage 1] Zero-param baseline: elu_raw (no affine calib)"
echo "================================================================"
torchrun --standalone --nproc_per_node="${NPROC}" scripts/train_stage1_transfer.py \
    --vggt-ckpt "${VGGT_CKPT}" \
    --data-root "${DATA_ROOT}" \
    --output-dir "${OUT_BASE}/elu_raw" \
    --operator elu \
    --no-affine-calib \
    --softmax-layers spectral_5 \
    --num-views 12 \
    --steps 0 \
    --val-batches 16

for OP in elu polaformer hedgehog; do
    echo ""
    echo "================================================================"
    echo ">>> [Stage 1] Training operator: ${OP} (spectral_5: keep L11-L15)"
    echo "================================================================"
    torchrun --standalone --nproc_per_node="${NPROC}" scripts/train_stage1_transfer.py \
        --vggt-ckpt "${VGGT_CKPT}" \
        --data-root "${DATA_ROOT}" \
        --output-dir "${OUT_BASE}/${OP}" \
        --operator "${OP}" \
        --softmax-layers spectral_5 \
        --num-views 12 \
        --steps 300 \
        --val-batches 16 \
        --lr 5e-3 \
        --log-every 25
done

echo ""
echo "=== Stage 1 Shootout Summary ==="
python3 - <<'PY'
import json
from pathlib import Path
base = Path("outputs/stage1_shootout")
print(f"{'Operator':<14} {'Params(M)':>10} {'Val RelMSE':>12} {'Val RelL2':>11} {'Val Cos':>10} {'Time(s)':>9}")
print("-" * 70)
for op in ("elu_raw", "elu", "polaformer", "hedgehog"):
    m = json.loads((base / op / "stage1_metrics.json").read_text())
    vs = m["val_summary"]
    print(f"{op:<14} {m['trainable_params']/1e6:>10.3f} {vs['val_mean_rel_mse']:>12.4f} "
          f"{vs['val_mean_rel_l2']:>11.4f} {vs['val_mean_cos']:>10.4f} {m['total_time_s']:>9.1f}")
PY
