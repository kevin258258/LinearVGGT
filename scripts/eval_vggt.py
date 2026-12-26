#!/usr/bin/env python3
"""Unified Track 2 evaluation script for VGGT (and future distilled/KDA variants).

Evaluates on TUM-RGBD or 7-Scenes scenes with ground-truth camera poses & depth:
- Pose metrics: Sim(3)-aligned ATE RMSE / RPE + scale-invariant AUC@5/15/30
- Geometry metrics: Accuracy, Completeness, Chamfer distance (via GT depth unprojection)
- Cost metrics: inference latency (ms), peak GPU VRAM (GB), component breakdown
- Visualizations: GT vs Predicted 3D trajectory + point cloud + sample RGB/Depth
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "third_party" / "vggt"))

from src.datasets import build_gt_pointcloud, load_7scenes_seq, load_tum_scene
from src.linear_attn import load_hybrid_checkpoint
from src.sparse_attn import inject_covisibility_sparse_attention
from src.metrics import compute_ate_rpe, compute_geometry_metrics, compute_pose_auc, w2c_to_c2w
from vggt.models.vggt import VGGT
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def load_vggt(ckpt_path: Path, device: str, hybrid_ckpt: Path | None = None) -> tuple[VGGT, dict | None]:
    model = VGGT()
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=True)
    hybrid_cfg = None
    if hybrid_ckpt is not None:
        hybrid_cfg = load_hybrid_checkpoint(model, str(hybrid_ckpt), map_location="cpu")
    return model.to(device).eval(), hybrid_cfg


def save_eval_figure(
    scene_name: str,
    images: torch.Tensor,
    depth_np: np.ndarray,
    gt_pos: np.ndarray,
    aligned_pos: np.ndarray,
    pred_pts_aligned: np.ndarray,
    pred_colors: np.ndarray,
    metrics: dict,
    out_path: Path,
):
    S = images.shape[0]
    fig = plt.figure(figsize=(16, 7.5), dpi=150)

    # Top-down X-Z trajectory comparison
    ax1 = fig.add_subplot(2, 4, 1)
    ax1.plot(gt_pos[:, 0], gt_pos[:, 2], "g-", linewidth=2.0, label="GT")
    ax1.plot(aligned_pos[:, 0], aligned_pos[:, 2], "r--o", markersize=2.5, linewidth=1.3, label="VGGT")
    ax1.scatter(gt_pos[0, 0], gt_pos[0, 2], c="blue", s=35, zorder=5, label="Start")
    ax1.set_title("Trajectory Top-Down (X-Z)")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Z (m)")
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Side X-Y trajectory comparison
    ax2 = fig.add_subplot(2, 4, 2)
    ax2.plot(gt_pos[:, 0], gt_pos[:, 1], "g-", linewidth=2.0, label="GT")
    ax2.plot(aligned_pos[:, 0], aligned_pos[:, 1], "r--o", markersize=2.5, linewidth=1.3, label="VGGT")
    ax2.set_title("Trajectory Side (X-Y)")
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_aspect("equal", adjustable="datalim")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # Reconstructed point cloud (top-down X-Z)
    ax3 = fig.add_subplot(2, 4, 3)
    rng = np.random.default_rng(42)
    pts_sub = pred_pts_aligned
    col_sub = pred_colors
    if len(pts_sub) > 15000:
        sel = rng.choice(len(pts_sub), 15000, replace=False)
        pts_sub, col_sub = pts_sub[sel], col_sub[sel]
    ax3.scatter(pts_sub[:, 0], pts_sub[:, 2], c=np.clip(col_sub, 0, 1), s=0.6, alpha=0.55)
    ax3.plot(aligned_pos[:, 0], aligned_pos[:, 2], "r-", linewidth=1.2)
    ax3.set_title("Aligned Point Cloud (X-Z)")
    ax3.set_aspect("equal", adjustable="datalim")

    # Per-frame ATE error curve
    ax4 = fig.add_subplot(2, 4, 4)
    per_frame_err = np.linalg.norm(aligned_pos - gt_pos, axis=-1) * 100.0  # cm
    ax4.plot(np.arange(S), per_frame_err, "b-", linewidth=1.5)
    ax4.set_title("Per-Frame Translation Error")
    ax4.set_xlabel("Frame Index")
    ax4.set_ylabel("Error (cm)")
    ax4.grid(True, alpha=0.3)

    # 2 sample RGB + Depth frames
    sids = [0, S // 2]
    for k, sid in enumerate(sids):
        ax_rgb = fig.add_subplot(2, 4, 5 + 2 * k)
        ax_rgb.imshow(np.clip(images[sid].permute(1, 2, 0).float().cpu().numpy(), 0, 1))
        ax_rgb.set_title(f"RGB #{sid}")
        ax_rgb.axis("off")

        ax_d = fig.add_subplot(2, 4, 6 + 2 * k)
        d = depth_np[sid]
        vmin, vmax = np.percentile(d, [2, 98])
        ax_d.imshow(d, cmap="turbo", vmin=vmin, vmax=vmax)
        ax_d.set_title(f"Pred Depth #{sid}")
        ax_d.axis("off")

    title_str = (
        f"{scene_name} (N={S}) | ATE RMSE={metrics['pose']['ate_rmse_m']*100:.2f}cm | "
        f"AUC@30={metrics['pose']['auc@30']:.1f}% | "
        f"Chamfer={metrics['geometry']['chamfer_mean_m']*100:.2f}cm | "
        f"{metrics['cost']['inference_ms']:.0f}ms, {metrics['cost']['peak_vram_gb']:.2f}GB"
    )
    plt.suptitle(title_str, fontsize=11)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["tum", "7scenes"], required=True)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--hybrid-ckpt", type=Path, default=None, help="Optional incremental hybrid linear checkpoint")
    parser.add_argument("--sparse-topk", type=int, default=0, help="If >0, apply covisibility frame-sparse attention on remaining Softmax layers")
    parser.add_argument("--anchor-k", type=int, default=10, help="Attended frames for L19 anchor layer when sparse-topk > 0")
    parser.add_argument("--sparse-schedule", type=str, default="uniform", choices=["uniform", "spectral"], help="Uniform or spectral-weighted k across L10-L16")
    parser.add_argument("--no-flex", action="store_true", help="Disable FlexAttention and use batched SDPA fallback")
    parser.add_argument("--method-name", type=str, default=None, help="Override method name in metrics JSON")
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--max-frames", type=int, default=32)
    parser.add_argument("--conf-percentile", type=float, default=50.0)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "CUDA GPU required"
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    if args.dataset == "tum":
        scene = load_tum_scene(args.scene_dir, stride=args.stride, max_frames=args.max_frames)
    else:
        scene = load_7scenes_seq(args.scene_dir, stride=args.stride, max_frames=args.max_frames)

    print(f"[INFO] Loaded {scene.name} ({scene.dataset}): {len(scene.image_paths)} frames (stride={args.stride})")

    model, hybrid_cfg = load_vggt(args.ckpt, device, hybrid_ckpt=args.hybrid_ckpt)
    if args.hybrid_ckpt:
        from src.linear_attn import merge_lora_weights
        n_merged = merge_lora_weights(model)
        if n_merged > 0:
            print(f"[INFO] Merged {n_merged} LoRA layers into base nn.Linear for zero-overhead inference")
    if args.sparse_topk > 0:
        sparse_layers = hybrid_cfg["softmax_layers"] if hybrid_cfg is not None else list(range(24))
        anchor_layers = [19] if 19 in sparse_layers else []
        inject_covisibility_sparse_attention(
            model,
            sparse_layers=sparse_layers,
            anchor_layers=anchor_layers,
            top_k=args.sparse_topk,
            anchor_k=args.anchor_k,
            use_flex=not args.no_flex,
            sparse_schedule=args.sparse_schedule,
        )
        model = model.to(device).eval()
        print(f"[INFO] Injected Covisibility Sparse Attention on {len(sparse_layers)} layers "
              f"(top_k={args.sparse_topk}, anchor_k={args.anchor_k}, schedule={args.sparse_schedule})")
    images = load_and_preprocess_images([str(p) for p in scene.image_paths]).to(device)
    S, _, H, W = images.shape

    # Warmup once on small slice for clean timing
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
        _ = model(images[: min(4, S)])
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
        preds = model(images)
    torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t0) * 1000.0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)

    extrinsic, intrinsic = pose_encoding_to_extri_intri(preds["pose_enc"], images.shape[-2:])
    pred_w2c = extrinsic.squeeze(0).float().cpu().numpy()  # [S, 3, 4]
    pred_c2w = w2c_to_c2w(pred_w2c)  # [S, 4, 4]

    ate_res = compute_ate_rpe(pred_c2w, scene.gt_c2w, with_scale=True)
    auc_res = compute_pose_auc(pred_c2w, scene.gt_c2w)

    # Geometry evaluation: unprojected depth map (VGGT README recommended)
    depth_np = preds["depth"].squeeze(0).squeeze(-1).float().cpu().numpy()
    depth_conf = preds["depth_conf"].squeeze(0).float().cpu().numpy()
    pts_unproj = unproject_depth_map_to_point_map(
        preds["depth"].squeeze(0), extrinsic.squeeze(0), intrinsic.squeeze(0)
    )
    if isinstance(pts_unproj, torch.Tensor):
        pts_unproj = pts_unproj.float().cpu().numpy()

    conf_thr = np.percentile(depth_conf, args.conf_percentile)
    mask = depth_conf >= conf_thr
    pred_pts = pts_unproj[mask]
    pred_colors = images.permute(0, 2, 3, 1).float().cpu().numpy()[mask]

    gt_pts = build_gt_pointcloud(scene)
    if len(gt_pts) > 0:
        geom_res = compute_geometry_metrics(
            pred_pts, gt_pts, ate_res["sim3_scale"], ate_res["sim3_R"], ate_res["sim3_t"]
        )
    else:
        geom_res = {"accuracy_mean_m": None, "completeness_mean_m": None, "chamfer_mean_m": None}

    pose_summary = {
        k: round(v, 5) if isinstance(v, float) else v
        for k, v in ate_res.items()
        if k not in ("sim3_R", "sim3_t", "aligned_pos")
    }
    pose_summary.update(auc_res)

    method_label = args.method_name
    if method_label is None:
        if hybrid_cfg is not None:
            method_label = f"LinearVGGT-{hybrid_cfg['operator']}-S{len(hybrid_cfg['softmax_layers'])}"
        else:
            method_label = "VGGT-1B"

    results = {
        "method": method_label,
        "hybrid_config": hybrid_cfg,
        "scene": scene.name,
        "dataset": scene.dataset,
        "num_views": S,
        "stride": args.stride,
        "resolution": [H, W],
        "registered_views": S,
        "registration_rate": 1.0,
        "conf_percentile": args.conf_percentile,
        "pose": pose_summary,
        "geometry": geom_res,
        "cost": {
            "inference_ms": round(infer_ms, 2),
            "ms_per_frame": round(infer_ms / S, 2),
            "peak_vram_gb": round(peak_gb, 3),
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{scene.name}_s{args.stride}_n{S}"
    (args.out_dir / f"metrics_{tag}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    np.savez_compressed(
        args.out_dir / f"poses_{tag}.npz",
        pred_c2w=pred_c2w,
        gt_c2w=scene.gt_c2w,
        aligned_pos=ate_res["aligned_pos"],
        sim3_scale=ate_res["sim3_scale"],
        sim3_R=ate_res["sim3_R"],
        sim3_t=ate_res["sim3_t"],
    )

    pred_pts_aligned = ate_res["sim3_scale"] * (pred_pts @ ate_res["sim3_R"].T) + ate_res["sim3_t"]
    save_eval_figure(
        scene.name,
        images,
        depth_np,
        scene.gt_c2w[:, :3, 3],
        ate_res["aligned_pos"],
        pred_pts_aligned,
        pred_colors,
        results,
        args.out_dir / f"vis_{tag}.png",
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
