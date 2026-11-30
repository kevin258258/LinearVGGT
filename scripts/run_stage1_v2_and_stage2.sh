#!/usr/bin/env bash
set -euo pipefail

# Combined 4x H20 pipeline:
#   1) Stage-1 v2 for refined PolaFormer (L1-normed power) & Hedgehog (learnable temp)
#   2) Stage-2 End-to-End LoRA Self-Distillation + full Part-A zero-shot eval
#      for both Hedgehog (spectral_5) and PolaFormer (spectral_5).

DATA_ROOT="${HOME}/runs/data/ai206_vggt/distill_compact"
VGGT_CKPT="${HOME}/models/VGGT-1B/model.pt"
NPROC="${NPROC:-4}"

echo "=== [Part 1] Stage-1 v2: PolaFormer & Hedgehog (spectral_5) ==="
for OP in polaformer hedgehog; do
    torchrun --standalone --nproc_per_node="${NPROC}" scripts/train_stage1_transfer.py \
        --vggt-ckpt "${VGGT_CKPT}" \
        --data-root "${DATA_ROOT}" \
        --output-dir "outputs/stage1_shootout/${OP}_v2" \
        --operator "${OP}" \
        --softmax-layers spectral_5 \
        --num-views 12 \
        --steps 300 \
        --val-batches 16 \
        --lr 3e-3 \
        --log-every 50
done

echo ""
echo "=== [Part 1 Summary] Stage-1 Shootout v2 ==="
python3 - <<'PY'
import json
from pathlib import Path
base = Path("outputs/stage1_shootout")
print(f"{'Operator':<16} {'Params(M)':>10} {'Val RelMSE':>12} {'Val RelL2':>11} {'Val Cos':>10} {'Time(s)':>9}")
print("-" * 72)
for op in ("elu_raw", "elu", "polaformer_v2", "hedgehog_v2"):
    p = base / op / "stage1_metrics.json"
    if not p.exists():
        continue
    m = json.loads(p.read_text())
    vs = m["val_summary"]
    print(f"{op:<16} {m['trainable_params']/1e6:>10.3f} {vs['val_mean_rel_mse']:>12.4f} "
          f"{vs['val_mean_rel_l2']:>11.4f} {vs['val_mean_cos']:>10.4f} {m['total_time_s']:>9.1f}")
PY

echo ""
echo "=== [Part 2A] Stage-2 + Eval: Hedgehog + spectral_5 ==="
OPERATOR=hedgehog SOFTMAX_PRESET=spectral_5 \
    STAGE1_CKPT="outputs/stage1_shootout/hedgehog_v2/stage1_ckpt.pt" \
    LORA_RANK=16 STEPS=500 NUM_VIEWS=12 NPROC="${NPROC}" \
    RUN_NAME="hedgehog_spectral5_r16" \
    bash scripts/run_stage2_and_eval.sh

echo ""
echo "=== [Part 2B] Stage-2 + Eval: PolaFormer + spectral_5 ==="
OPERATOR=polaformer SOFTMAX_PRESET=spectral_5 \
    STAGE1_CKPT="outputs/stage1_shootout/polaformer_v2/stage1_ckpt.pt" \
    LORA_RANK=16 STEPS=500 NUM_VIEWS=12 NPROC="${NPROC}" \
    RUN_NAME="polaformer_spectral5_r16" \
    bash scripts/run_stage2_and_eval.sh

echo "=== ALL PIPELINE STAGES COMPLETED ==="
