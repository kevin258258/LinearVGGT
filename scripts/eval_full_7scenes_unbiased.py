"""Unbiased 7-Scene x 8-Metric Evaluation Suite (Zero Cherry-Picking!).

Evaluates ANY model configuration (Original VGGT-1B, Spectral-MesaNet + MSA2/DSA, etc.)
on ALL 7 official benchmark configurations using IDENTICAL exact strides:
  1. 7-Scenes heads         (s6, n32)
  2. TUM fr1_desk           (s2, n32)
  3. TUM fr3_long_office    (s16, n32)
  4. TUM fr3_long_office    (s5, n100)
  5. TUM fr3_long_office    (s2, n200)
  6. TUM notexture_near     (s4, n32)  [Fail-1]
  7. TUM walking_xyz        (s5, n32)  [Fail-2]

Reports ALL 8 quality metrics (ATE, Rot°, AUC@5, AUC@15, AUC@30, Acc, Comp, CD) + latency
and prints side-by-side Delta (Δ) vs Original VGGT-1B on EVERY SINGLE SCENE AND METRIC!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "vggt"))

from src.datasets import build_gt_pointcloud, load_7scenes_seq, load_tum_scene
from src.metrics import compute_ate_rpe, compute_geometry_metrics, compute_pose_auc, w2c_to_c2w
from vggt.models.vggt import VGGT
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

OFFICIAL_7_SCENES = [
    ("heads_s6_n32",      "7scenes", "data/eval_compact/7scenes/heads/seq-01",                              6,  32),
    ("desk_s2_n32",       "tum",     "data/eval_compact/tum/rgbd_dataset_freiburg1_desk",                   2,  32),
    ("office_s16_n32",    "tum",     "data/eval_compact/tum/rgbd_dataset_freiburg3_long_office_household", 16,  32),
    ("office_s5_n100",    "tum",     "data/eval_compact/tum/rgbd_dataset_freiburg3_long_office_household",  5, 100),
    ("office_s2_n200",    "tum",     "data/eval_compact/tum/rgbd_dataset_freiburg3_long_office_household",  2, 200),
    ("fail1_notex_s4_n32","tum",     "data/eval_compact/tum/rgbd_dataset_freiburg3_structure_notexture_near", 4, 32),
    ("fail2_walk_s5_n32", "tum",     "data/eval_compact/tum/rgbd_dataset_freiburg3_walking_xyz",            5,  32),
]


def attach_msa2_shape_hook(model: VGGT, msa2_modules: list) -> None:
    def _pre_hook(module, args):
        images = args[0]
        if images.ndim == 4:
            S, _, H, W = images.shape
        else:
            _, S, _, H, W = images.shape
        ps = getattr(module, "patch_size", 14)
        hint = (int(S), int(H // ps), int(W // ps))
        for m in msa2_modules:
            m.shape_hint = hint

    model.aggregator.register_forward_pre_hook(_pre_hook)


def load_spectral_hybrid_model(vggt_ckpt: str, hybrid_ckpt: str | None, device: str, sparse_density: float | None = None, k_max: int | None = None, use_cmp_tail: bool | None = None):
    model = VGGT().eval()
    model.load_state_dict(torch.load(vggt_ckpt, map_location="cpu", weights_only=True), strict=True)
    if hybrid_ckpt is None:
        return model.to(device).eval()

    from src.linear_attn import LoRALinear, merge_lora_weights
    from src.mesanet_attn import MesaNetGlobalAttention
    from src.msa2_sparse import MSA2SparseGlobalAttention

    ckpt = torch.load(hybrid_ckpt, map_location="cpu")
    cfg = ckpt["config"]
    low_rank_layers = cfg["low_rank_layers"]
    epipolar_layers = cfg["epipolar_layers"]

    for l in low_rank_layers:
        blk = model.aggregator.global_blocks[l]
        blk.attn = MesaNetGlobalAttention(
            blk.attn,
            feat_dim=cfg.get("feat_dim", 128),
            feature_map=cfg.get("feature_map", "silu_sym"),
            rope_mode=cfg.get("rope_mode", "gated"),
            use_ridge_solve=cfg.get("use_ridge_solve", True),
            use_output_gate=cfg.get("use_output_gate", True),
            use_rms_norm=cfg.get("use_rms_norm", False),
            use_beta_gate=cfg.get("use_beta_gate", True),
        )

    msa2_mods = []
    for l in epipolar_layers:
        blk = model.aggregator.global_blocks[l]
        m = MSA2SparseGlobalAttention(
            blk.attn,
            num_groups=cfg.get("msa2_groups", 4),
            idx_heads_per_group=cfg.get("msa2_idx_heads", 2),
            d_idx=cfg.get("msa2_d_idx", 32),
            block_size=64,
            density=sparse_density if sparse_density is not None else cfg.get("sparse_density", 0.12),
            k_max=k_max if k_max is not None else cfg.get("k_max", 400),
            use_cmp_tail=use_cmp_tail if use_cmp_tail is not None else cfg.get("use_cmp_tail", True),
            use_pv_skip=cfg.get("use_pv_skip", True),
            use_box_envelope=cfg.get("use_box_envelope", True),
        )
        blk.attn = m
        msa2_mods.append(m)

    lora_rank = int(cfg.get("lora_rank", 0))
    lora_alpha = float(cfg.get("lora_alpha", 2.0 * lora_rank))
    if lora_rank > 0:
        for blk in model.aggregator.global_blocks:
            blk.attn.qkv = LoRALinear(blk.attn.qkv, rank=lora_rank, alpha=lora_alpha)
            blk.attn.proj = LoRALinear(blk.attn.proj, rank=lora_rank, alpha=lora_alpha)

    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    if unexpected:
        print(f"[WARN] unexpected keys: {len(unexpected)}", flush=True)
    merge_lora_weights(model)
    if msa2_mods:
        attach_msa2_shape_hook(model, msa2_mods)
    return model.to(device).eval()


def eval_all_7(model: VGGT, device: str, label: str) -> dict[str, dict]:
    results = {}
    # Warmup
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = model(torch.randn(1, 8, 3, 392, 518, device=device, dtype=torch.bfloat16))
    torch.cuda.synchronize()

    print(f"\n=== {label} (ALL 7 SCENES x ALL 8 METRICS) ===", flush=True)
    hdr = f"{'Scene':19s} | {'ATE':>6s} | {'Rot°':>5s} | {'AUC@5':>6s} | {'AUC15':>6s} | {'AUC30':>6s} | {'Acc':>5s} | {'Comp':>6s} | {'CD':>6s} | {'Time':>6s}"
    print(hdr)
    print("-" * len(hdr))

    for tag, ds_type, sdir, stride, max_f in OFFICIAL_7_SCENES:
        scene = load_tum_scene(Path(sdir), stride=stride, max_frames=max_f) if ds_type == "tum" else load_7scenes_seq(Path(sdir), stride=stride, max_frames=max_f)
        images = load_and_preprocess_images([str(p) for p in scene.image_paths]).to(device)
        gt_pts = build_gt_pointcloud(scene)

        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            preds = model(images)
        torch.cuda.synchronize()
        sec = time.perf_counter() - t0

        ext, intr = pose_encoding_to_extri_intri(preds["pose_enc"], images.shape[-2:])
        pred_c2w = w2c_to_c2w(ext.squeeze(0).float().cpu().numpy())
        ate = compute_ate_rpe(pred_c2w, scene.gt_c2w, with_scale=True)
        auc = compute_pose_auc(pred_c2w, scene.gt_c2w)
        depth_conf = preds["depth_conf"].squeeze(0).float().cpu().numpy()
        pts = unproject_depth_map_to_point_map(preds["depth"].squeeze(0), ext.squeeze(0), intr.squeeze(0))
        if isinstance(pts, torch.Tensor):
            pts = pts.float().cpu().numpy()
        mask = depth_conf >= np.percentile(depth_conf, 50.0)
        geom = compute_geometry_metrics(pts[mask], gt_pts, ate["sim3_scale"], ate["sim3_R"], ate["sim3_t"])

        row = {
            "ate_cm": round(ate["ate_rmse_m"] * 100, 2),
            "rot_deg": round(ate["rot_mean_deg"], 2),
            "auc5": round(auc["auc@5"], 2),
            "auc15": round(auc["auc@15"], 2),
            "auc30": round(auc["auc@30"], 2),
            "acc_cm": round(geom["accuracy_mean_m"] * 100, 2),
            "comp_cm": round(geom["completeness_mean_m"] * 100, 2),
            "cd_cm": round(geom["chamfer_mean_m"] * 100, 2),
            "sec": round(sec, 2),
        }
        results[tag] = row
        print(
            f"{tag:19s} | {row['ate_cm']:6.2f} | {row['rot_deg']:5.2f} | {row['auc5']:6.2f} | {row['auc15']:6.2f} | "
            f"{row['auc30']:6.2f} | {row['acc_cm']:5.2f} | {row['comp_cm']:6.2f} | {row['cd_cm']:6.2f} | {row['sec']:5.2f}s",
            flush=True,
        )
        del images, preds
        torch.cuda.empty_cache()

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vggt-ckpt", type=str, default="checkpoints/VGGT-1B/model.pt")
    parser.add_argument("--hybrid-ckpt", type=str, default=None)
    parser.add_argument("--baseline-json", type=str, default=None, help="Optional baseline JSON to print exact Delta table")
    parser.add_argument("--density", type=float, default=None)
    parser.add_argument("--k-max", type=int, default=None)
    parser.add_argument("--no-cmp-tail", action="store_true")
    parser.add_argument("--label", type=str, default="Model")
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    device = "cuda"
    use_tail = False if args.no_cmp_tail else None
    model = load_spectral_hybrid_model(args.vggt_ckpt, args.hybrid_ckpt, device, sparse_density=args.density, k_max=args.k_max, use_cmp_tail=use_tail)
    res = eval_all_7(model, device, args.label)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2))

    if args.baseline_json and Path(args.baseline_json).exists():
        base = json.loads(Path(args.baseline_json).read_text())
        print(f"\n=== DELTA vs BASELINE ({args.label} - VGGT-1B) ===", flush=True)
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


if __name__ == "__main__":
    main()
