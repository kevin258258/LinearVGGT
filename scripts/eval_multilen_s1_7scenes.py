"""Evaluate Multi-Length Stage-1 MesaNet (D_f=128 & D_f=256) + Constant-Budget G=16 Box-MSA2 on ALL 7 scenes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "vggt"))

from scripts.eval_full_7scenes_unbiased import eval_all_7, load_spectral_hybrid_model


def print_delta(res: dict, base: dict, title: str):
    print(f"\n--- DELTA vs VGGT-1B: {title} ---", flush=True)
    print(f"{'Scene':19s} | {'dATE':>6s} | {'dRot':>6s} | {'dAUC5':>6s} | {'dAUC15':>6s} | {'dAUC30':>6s} | {'dAcc':>6s} | {'dCD':>6s} | {'Spdup':>6s}")
    for tag, row in res.items():
        b = base[tag]
        sp = b["sec"] / max(row["sec"], 1e-4)
        print(
            f"{tag:19s} | {row['ate_cm']-b['ate_cm']:+6.2f} | {row['rot_deg']-b['rot_deg']:+6.2f} | "
            f"{row['auc5']-b['auc5']:+6.2f} | {row['auc15']-b['auc15']:+6.2f} | {row['auc30']-b['auc30']:+6.2f} | "
            f"{row['acc_cm']-b['acc_cm']:+6.2f} | {row['cd_cm']-b['cd_cm']:+6.2f} | {sp:5.2f}x",
            flush=True,
        )


def main():
    base = json.loads(Path("outputs/eval_v3/baseline_vggt_a800_7scenes.json").read_text())
    s1_idx = torch.load("outputs/eval_v3/stage1_msa2_kl_g16_box/msa2_indexer_best.pt", map_location="cpu")["state_dict"]

    configs = [
        (128, "outputs/eval_v3/stage1_mesa128_multilen.pt", 528, "MultiLen-S1 Mesa-128 + K528 MSA2", "eval_s1_ml_mesa128_k528.json"),
        (256, "outputs/eval_v3/stage1_mesa256_multilen.pt", 528, "MultiLen-S1 Mesa-256 + K528 MSA2", "eval_s1_ml_mesa256_k528.json"),
        (256, "outputs/eval_v3/stage1_mesa256_multilen.pt", 400, "MultiLen-S1 Mesa-256 + K400 MSA2", "eval_s1_ml_mesa256_k400.json"),
        (256, "outputs/eval_v3/stage1_mesa256_multilen.pt", 99999, "MultiLen-S1 Mesa-256 + 8L-Dense", "eval_s1_ml_mesa256_dense8.json"),
    ]

    for fdim, p, kmax, title, out_name in configs:
        s1_m = torch.load(p, map_location="cpu")["state_dict"]
        sd = {}
        for k, v in s1_m.items():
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
            "feat_dim": fdim,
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
            "sparse_density": 1.0,
            "k_max": kmax,
            "use_cmp_tail": True,
            "use_pv_skip": True,
            "lora_rank": 0,
            "lora_alpha": 0.0,
        }
        comb = f"outputs/eval_v3/stage1_ml_mesa{fdim}_k{kmax}.pt"
        torch.save({"config": cfg, "state_dict": sd}, comb)
        model = load_spectral_hybrid_model("checkpoints/VGGT-1B/model.pt", comb, "cuda", sparse_density=1.0, k_max=kmax, use_cmp_tail=True)
        res = eval_all_7(model, "cuda", title)
        Path(f"outputs/eval_v3/{out_name}").write_text(json.dumps(res, indent=2))
        print_delta(res, base, title)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
