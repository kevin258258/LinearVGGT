#!/usr/bin/env python3
"""VGGT end-to-end reproduction, sanity check, visualization, and component profiling."""

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

# Add bundled VGGT repo to sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
VGGT_REPO = PROJECT_ROOT / "third_party" / "vggt"
sys.path.insert(0, str(VGGT_REPO))

from vggt.models.vggt import VGGT
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def get_device_info():
    if not torch.cuda.is_available():
        return {"cuda": False}
    props = torch.cuda.get_device_properties(0)
    return {
        "cuda": True,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": props.name,
        "total_vram_gb": round(props.total_memory / (1024**3), 2),
        "compute_capability": f"{props.major}.{props.minor}",
    }


def load_vggt_model(ckpt_path: Path, device: str) -> VGGT:
    t0 = time.perf_counter()
    model = VGGT()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(state_dict, dict) and "model" in state_dict:
        state_dict = state_dict["model"]
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    assert not missing and not unexpected, f"Missing: {missing}, Unexpected: {unexpected}"
    model = model.to(device).eval()
    print(f"[INFO] Loaded VGGT-1B from {ckpt_path} in {time.perf_counter() - t0:.2f}s")
    return model


def profile_vggt_components(model: VGGT, images: torch.Tensor, dtype: torch.dtype, warmup: int = 1, repeats: int = 3):
    """Break down latency into DINOv2 patch_embed, 24x Frame Attn, 24x Global Attn, and Heads."""
    agg = model.aggregator
    timers = {"patch_embed": [], "frame_attn": [], "global_attn": [], "heads": [], "total": []}

    orig_frame = agg._process_frame_attention
    orig_global = agg._process_global_attention
    orig_patch = agg.patch_embed.forward

    acc = {"patch_embed": 0.0, "frame_attn": 0.0, "global_attn": 0.0}

    def wrap_patch(*args, **kwargs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = orig_patch(*args, **kwargs)
        torch.cuda.synchronize()
        acc["patch_embed"] += time.perf_counter() - t0
        return out

    def wrap_frame(*args, **kwargs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = orig_frame(*args, **kwargs)
        torch.cuda.synchronize()
        acc["frame_attn"] += time.perf_counter() - t0
        return out

    def wrap_global(*args, **kwargs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = orig_global(*args, **kwargs)
        torch.cuda.synchronize()
        acc["global_attn"] += time.perf_counter() - t0
        return out

    agg.patch_embed.forward = wrap_patch
    agg._process_frame_attention = wrap_frame
    agg._process_global_attention = wrap_global

    try:
        peak_mem_gb = 0.0
        for step in range(warmup + repeats):
            acc["patch_embed"] = 0.0
            acc["frame_attn"] = 0.0
            acc["global_attn"] = 0.0
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t_start = time.perf_counter()
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=dtype):
                    agg_tokens, ps_idx = agg(images)
                with torch.amp.autocast("cuda", enabled=False):
                    t_head = time.perf_counter()
                    pose_enc = model.camera_head(agg_tokens)[-1]
                    depth, depth_conf = model.depth_head(agg_tokens, images=images, patch_start_idx=ps_idx)
                    pts3d, pts3d_conf = model.point_head(agg_tokens, images=images, patch_start_idx=ps_idx)
                    torch.cuda.synchronize()
                    head_dt = time.perf_counter() - t_head
            torch.cuda.synchronize()
            total_dt = time.perf_counter() - t_start
            if step >= warmup:
                timers["patch_embed"].append(acc["patch_embed"] * 1000)
                timers["frame_attn"].append(acc["frame_attn"] * 1000)
                timers["global_attn"].append(acc["global_attn"] * 1000)
                timers["heads"].append(head_dt * 1000)
                timers["total"].append(total_dt * 1000)
                peak_mem_gb = max(peak_mem_gb, torch.cuda.max_memory_allocated() / (1024**3))
    finally:
        agg.patch_embed.forward = orig_patch
        agg._process_frame_attention = orig_frame
        agg._process_global_attention = orig_global

    mean_ms = {k: round(float(np.mean(v)), 2) for k, v in timers.items()}
    mean_ms["global_attn_pct"] = round(100.0 * mean_ms["global_attn"] / max(mean_ms["total"], 1e-6), 2)
    mean_ms["peak_vram_gb"] = round(peak_mem_gb, 3)
    return mean_ms


def run_scene_sanity(model: VGGT, image_dir: Path, out_dir: Path, dtype: torch.dtype, device: str):
    image_paths = sorted(glob.glob(str(image_dir / "*")))
    image_paths = [p for p in image_paths if p.lower().endswith((".png", ".jpg", ".jpeg"))]
    assert len(image_paths) > 0, f"No images found in {image_dir}"

    images = load_and_preprocess_images(image_paths).to(device)  # [S, 3, H, W]
    S, _, H, W = images.shape
    print(f"[INFO] Running scene {image_dir.parent.name}: S={S}, resolution={H}x{W}")

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=dtype):
            preds = model(images)
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)

    pose_enc = preds["pose_enc"]  # [1, S, 9]
    extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
    extrinsic_np = extrinsic.squeeze(0).float().cpu().numpy()  # [S, 3, 4] w2c
    intrinsic_np = intrinsic.squeeze(0).float().cpu().numpy()  # [S, 3, 3]
    depth_np = preds["depth"].squeeze(0).squeeze(-1).float().cpu().numpy()  # [S, H, W]
    depth_conf_np = preds["depth_conf"].squeeze(0).float().cpu().numpy()  # [S, H, W]
    pts_unproj = unproject_depth_map_to_point_map(
        preds["depth"].squeeze(0), extrinsic.squeeze(0), intrinsic.squeeze(0)
    )
    if isinstance(pts_unproj, torch.Tensor):
        pts_unproj = pts_unproj.float().cpu().numpy()

    # Compute camera centers in world frame: C = -R^T t
    R = extrinsic_np[:, :, :3]
    t = extrinsic_np[:, :, 3]
    cam_centers = -np.einsum("sji,sj->si", R, t)  # [S, 3]

    # Save visualization: 4 sample RGB+Depth + 3D camera trajectory & point cloud top/side view
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(16, 8), dpi=140)
    sample_ids = np.linspace(0, S - 1, min(4, S), dtype=int)
    for idx, sid in enumerate(sample_ids):
        ax1 = fig.add_subplot(2, 5, idx + 1)
        img_vis = images[sid].permute(1, 2, 0).float().cpu().numpy()
        ax1.imshow(np.clip(img_vis, 0, 1))
        ax1.set_title(f"RGB #{sid}")
        ax1.axis("off")

        ax2 = fig.add_subplot(2, 5, 5 + idx + 1)
        d = depth_np[sid]
        vmin, vmax = np.percentile(d, [2, 98])
        ax2.imshow(d, cmap="turbo", vmin=vmin, vmax=vmax)
        ax2.set_title(f"Depth #{sid} [{vmin:.2f}, {vmax:.2f}]")
        ax2.axis("off")

    # Subsample high-confidence 3D points for quick visual inspection
    conf_thresh = np.percentile(depth_conf_np, 60)
    mask = depth_conf_np >= conf_thresh
    pts_valid = pts_unproj[mask]
    colors_valid = images.permute(0, 2, 3, 1).float().cpu().numpy()[mask]
    if len(pts_valid) > 15000:
        sel = np.random.default_rng(42).choice(len(pts_valid), 15000, replace=False)
        pts_valid = pts_valid[sel]
        colors_valid = colors_valid[sel]

    ax_xz = fig.add_subplot(2, 5, 5)
    ax_xz.scatter(pts_valid[:, 0], pts_valid[:, 2], c=np.clip(colors_valid, 0, 1), s=0.5, alpha=0.5)
    ax_xz.plot(cam_centers[:, 0], cam_centers[:, 2], "r-o", markersize=3, linewidth=1.2, label="Camera Traj")
    ax_xz.scatter(cam_centers[0, 0], cam_centers[0, 2], c="lime", s=40, zorder=5, label="Frame 0")
    ax_xz.set_title("Top-down (X-Z)")
    ax_xz.set_aspect("equal", adjustable="datalim")
    ax_xz.legend(fontsize=7)

    ax_xy = fig.add_subplot(2, 5, 10)
    ax_xy.scatter(pts_valid[:, 0], -pts_valid[:, 1], c=np.clip(colors_valid, 0, 1), s=0.5, alpha=0.5)
    ax_xy.plot(cam_centers[:, 0], -cam_centers[:, 1], "r-o", markersize=3, linewidth=1.2)
    ax_xy.scatter(cam_centers[0, 0], -cam_centers[0, 1], c="lime", s=40, zorder=5)
    ax_xy.set_title("Front (X-Y)")
    ax_xy.set_aspect("equal", adjustable="datalim")

    plt.suptitle(
        f"VGGT-1B Sanity Check: {image_dir.parent.name} (S={S}, {H}x{W}, {elapsed_ms:.0f} ms, Peak VRAM {peak_gb:.2f} GB)",
        fontsize=12,
    )
    plt.tight_layout()
    vis_path = out_dir / f"sanity_{image_dir.parent.name}.png"
    plt.savefig(vis_path)
    plt.close(fig)

    summary = {
        "scene": image_dir.parent.name,
        "num_views": S,
        "resolution": [H, W],
        "inference_ms": round(elapsed_ms, 2),
        "peak_vram_gb": round(peak_gb, 3),
        "depth_min": round(float(depth_np.min()), 4),
        "depth_median": round(float(np.median(depth_np)), 4),
        "depth_max": round(float(depth_np.max()), 4),
        "focal_px_mean": round(float(intrinsic_np[:, 0, 0].mean()), 2),
        "cam_traj_span_xyz": [round(float(x), 4) for x in (cam_centers.max(0) - cam_centers.min(0))],
        "has_nan": bool(
            np.isnan(extrinsic_np).any() or np.isnan(depth_np).any() or np.isnan(pts_unproj).any()
        ),
        "vis_path": str(vis_path),
    }
    return summary, images


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/smoke_test"))
    parser.add_argument("--profile-views", type=int, nargs="+", default=[8, 16, 32, 64, 128, 200])
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "Expected CUDA GPU!"
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    dev_info = get_device_info()
    print("[DEVICE]", json.dumps(dev_info, indent=2))

    model = load_vggt_model(args.ckpt, device)

    # 1. Sanity check on bundled official example scenes
    examples_root = VGGT_REPO / "examples"
    scene_summaries = []
    ref_images = None
    for scene_name in ["kitchen", "room"]:
        img_dir = examples_root / scene_name / "images"
        if img_dir.exists():
            summary, imgs = run_scene_sanity(model, img_dir, args.out_dir, dtype, device)
            scene_summaries.append(summary)
            if ref_images is None:
                ref_images = imgs
            print("[SANITY]", json.dumps(summary, indent=2))

    # 2. Component-level profiling across view counts N
    profiling = {}
    assert ref_images is not None
    base_S = ref_images.shape[0]
    for N in args.profile_views:
        reps = (N + base_S - 1) // base_S
        batch_imgs = ref_images.repeat(reps, 1, 1, 1)[:N].unsqueeze(0)  # [1, N, 3, H, W]
        try:
            torch.cuda.empty_cache()
            prof = profile_vggt_components(model, batch_imgs, dtype=dtype, warmup=1, repeats=2)
            prof["num_views"] = N
            prof["resolution"] = [int(batch_imgs.shape[-2]), int(batch_imgs.shape[-1])]
            profiling[str(N)] = prof
            print(f"[PROFILE N={N}]", json.dumps(prof))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            profiling[str(N)] = {"num_views": N, "error": "OOM"}
            print(f"[PROFILE N={N}] OOM")
            break

    report = {
        "device": dev_info,
        "dtype": str(dtype),
        "sanity_scenes": scene_summaries,
        "profiling": profiling,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "smoke_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved report to {report_path}")


if __name__ == "__main__":
    main()
