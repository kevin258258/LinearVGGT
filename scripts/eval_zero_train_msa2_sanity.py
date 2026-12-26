"""60-Second Zero-Stage-2 Sanity Check for Stage-1 KL-Distilled MSA2 Index Branch.

Replaces ONLY the 8 epipolar layers [10..16, 19] of VGGT-1B with KL-distilled MSA2SparseGlobalAttention
and evaluates on TUM fr3_long_office (s2_n200) for BOTH:
  - use_cmp_tail=False (pure 100% single-branch strictly-O(N) MSA2)
  - use_cmp_tail=True  (MSA2 + +log2(|b|) soft-pooled tail)
Verifies recall & pose/geometry quality before launching Stage-2 hybrid distillation!
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "vggt"))

from scripts.eval_full_7scenes_unbiased import attach_msa2_shape_hook
from src.datasets import build_gt_pointcloud, load_tum_scene
from src.metrics import compute_ate_rpe, compute_geometry_metrics, compute_pose_auc, w2c_to_c2w
from src.msa2_sparse import MSA2SparseGlobalAttention
from vggt.models.vggt import VGGT
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vggt-ckpt", type=str, default="checkpoints/VGGT-1B/model.pt")
    parser.add_argument("--msa2-indexer-ckpt", type=str, required=True)
    parser.add_argument("--densities", type=str, default="0.10,0.12,0.15")
    parser.add_argument("--k-max", type=int, default=480)
    args = parser.parse_args()

    device = "cuda"
    idx_ckpt = torch.load(args.msa2_indexer_ckpt, map_location="cpu")
    cfg = idx_ckpt["config"]
    epipolar = cfg["epipolar_layers"]

    scene = load_tum_scene(Path("data/eval_compact/tum/rgbd_dataset_freiburg3_long_office_household"), stride=2, max_frames=200)
    images = load_and_preprocess_images([str(p) for p in scene.image_paths]).to(device)
    gt_pts = build_gt_pointcloud(scene)

    base_sd = torch.load(args.vggt_ckpt, map_location="cpu", weights_only=True)
    model = VGGT().eval()
    model.load_state_dict(base_sd, strict=True)

    msa2_mods = []
    for l in epipolar:
        blk = model.aggregator.global_blocks[l]
        m = MSA2SparseGlobalAttention(
            blk.attn,
            num_groups=cfg["num_groups"],
            idx_heads_per_group=cfg["idx_heads_per_group"],
            d_idx=cfg["d_idx"],
            block_size=64,
            density=0.12,
            k_max=args.k_max,
            use_cmp_tail=False,
            use_pv_skip=True,
            use_box_envelope=cfg.get("use_box_envelope", True),
        )
        blk.attn = m
        msa2_mods.append(m)

    mapped = {}
    for k, v in idx_ckpt["state_dict"].items():
        parts = k.split(".", 1)
        if parts[0].isdigit():
            mapped[f"aggregator.global_blocks.{parts[0]}.attn.indexer.{parts[1]}"] = v
    model.load_state_dict(mapped, strict=False)
    attach_msa2_shape_hook(model, msa2_mods)
    model = model.to(device).eval()

    # Warmup
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = model(images[:, :8])
    torch.cuda.synchronize()

    print("=== Zero-Stage-2 Sanity Check: 16L Original Dense + 8L KL-MSA2 on office s2_n200 ===", flush=True)
    print(f"{'Mode':26s} | {'ATE':>6s} | {'Rot°':>5s} | {'AUC@5':>6s} | {'AUC15':>6s} | {'AUC30':>6s} | {'Acc':>5s} | {'CD':>6s} | {'Time':>6s}", flush=True)
    for dens in [float(x) for x in args.densities.split(",")]:
        for use_tail in (False, True):
            for m in msa2_mods:
                m.density = dens
                m.use_cmp_tail = use_tail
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
            dc = preds["depth_conf"].squeeze(0).float().cpu().numpy()
            pts = unproject_depth_map_to_point_map(preds["depth"].squeeze(0), ext.squeeze(0), intr.squeeze(0))
            if isinstance(pts, torch.Tensor):
                pts = pts.float().cpu().numpy()
            geom = compute_geometry_metrics(pts[dc >= np.percentile(dc, 50.0)], gt_pts, ate["sim3_scale"], ate["sim3_R"], ate["sim3_t"])
            tag = f"d={dens:.2f} tail={'YES' if use_tail else 'NO '}"
            print(
                f"{tag:26s} | {ate['ate_rmse_m']*100:6.2f} | {ate['rot_mean_deg']:5.2f} | {auc['auc@5']:6.2f} | "
                f"{auc['auc@15']:6.2f} | {auc['auc@30']:6.2f} | {geom['accuracy_mean_m']*100:5.2f} | {geom['chamfer_mean_m']*100:6.2f} | {sec:5.2f}s",
                flush=True,
            )
            del preds
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
