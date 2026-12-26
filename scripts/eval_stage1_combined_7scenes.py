"""Assemble & evaluate Zero-Stage-2 Stage-1 MesaNet-128 + G=16 Box-MSA2 on ALL 7 official scenes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "vggt"))

from scripts.eval_full_7scenes_unbiased import eval_all_7, load_spectral_hybrid_model


def main():
    s1_mesa = torch.load("outputs/eval_v3/stage1_mesanet_best.pt", map_location="cpu")["state_dict"]
    s1_idx = torch.load("outputs/eval_v3/stage1_msa2_kl_g16_box/msa2_indexer_best.pt", map_location="cpu")["state_dict"]
    sd = {}
    for k, v in s1_mesa.items():
        l, rest = k.split(".", 1)
        sd[f"aggregator.global_blocks.{l}.attn.{rest}"] = v
    for k, v in s1_idx.items():
        l, rest = k.split(".", 1)
        sd[f"aggregator.global_blocks.{l}.attn.indexer.{rest}"] = v

    cfg = {
        "stage": 1,
        "arch": "spectral_mesanet_msa2",
        "low_rank_layers": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 18, 20, 21, 22, 23],
        "epipolar_layers": [10, 11, 12, 13, 14, 15, 16, 19],
        "feat_dim": 128,
        "feature_map": "silu_sym",
        "rope_mode": "full",
        "use_ridge_solve": True,
        "use_output_gate": True,
        "use_rms_norm": False,
        "use_beta_gate": True,
        "msa2_groups": 16,
        "msa2_idx_heads": 2,
        "msa2_d_idx": 32,
        "use_box_envelope": True,
        "sparse_density": 0.15,
        "k_max": 480,
        "use_cmp_tail": True,
        "use_pv_skip": True,
        "lora_rank": 0,
        "lora_alpha": 0.0,
    }
    ckpt_path = "outputs/eval_v3/stage1_combined_zero_stage2.pt"
    torch.save({"config": cfg, "state_dict": sd}, ckpt_path)
    print("Saved combined Stage-1 checkpoint:", ckpt_path, flush=True)

    base = json.loads(Path("outputs/eval_v3/baseline_vggt_a800_7scenes.json").read_text())

    for mode_name, out_name, dens, kmax, tail in [
        ("Stage1-Only Mesa128 + 8L-Dense", "eval_s1_mesa128_dense8.json", 1.0, 99999, False),
        ("Stage1-Only Mesa128 + 8L-MSA2(d=0.15,tail=YES)", "eval_s1_mesa128_msa2_d15_tail.json", 0.15, 480, True),
        ("Stage1-Only Mesa128 + 8L-MSA2(d=0.12,tail=YES)", "eval_s1_mesa128_msa2_d12_tail.json", 0.12, 400, True),
    ]:
        model = load_spectral_hybrid_model(
            "checkpoints/VGGT-1B/model.pt", ckpt_path, "cuda", sparse_density=dens, k_max=kmax, use_cmp_tail=tail
        )
        res = eval_all_7(model, "cuda", mode_name)
        Path(f"outputs/eval_v3/{out_name}").write_text(json.dumps(res, indent=2))
        print(f"\n--- DELTA vs VGGT-1B: {mode_name} ---", flush=True)
        print(
            f"{'Scene':19s} | {'dATE':>6s} | {'dRot':>6s} | {'dAUC5':>6s} | {'dAUC15':>6s} | {'dAUC30':>6s} | {'dAcc':>6s} | {'dCD':>6s} | {'Spdup':>6s}"
        )
        for tag, row in res.items():
            b = base[tag]
            sp = b["sec"] / max(row["sec"], 1e-4)
            print(
                f"{tag:19s} | {row['ate_cm']-b['ate_cm']:+6.2f} | {row['rot_deg']-b['rot_deg']:+6.2f} | "
                f"{row['auc5']-b['auc5']:+6.2f} | {row['auc15']-b['auc15']:+6.2f} | {row['auc30']-b['auc30']:+6.2f} | "
                f"{row['acc_cm']-b['acc_cm']:+6.2f} | {row['cd_cm']-b['cd_cm']:+6.2f} | {sp:5.2f}x",
                flush=True,
            )
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
