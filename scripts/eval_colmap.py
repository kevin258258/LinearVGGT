#!/usr/bin/env python3
"""COLMAP (pycolmap) baseline evaluation script for Track 2 (Part A).

Runs incremental SfM on the exact same frames as eval_vggt.py, honestly reports
registration rate (failed registrations are NOT dropped), and evaluates registered
poses & sparse 3D points with the exact same Sim(3) / AUC / Chamfer protocol.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import build_gt_pointcloud, load_7scenes_seq, load_tum_scene
from src.metrics import compute_ate_rpe, compute_geometry_metrics, compute_pose_auc, w2c_to_c2w


def run_pycolmap_sfm(image_paths: list[Path], work_dir: Path):
    import pycolmap

    img_dir = work_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    name_to_idx = {}
    for idx, src in enumerate(image_paths):
        dst_name = f"frame_{idx:05d}{src.suffix.lower()}"
        dst = img_dir / dst_name
        if not dst.exists():
            dst.symlink_to(src.resolve())
        name_to_idx[dst_name] = idx

    db_path = work_dir / "database.db"
    sfm_dir = work_dir / "sparse"
    sfm_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    pycolmap.extract_features(str(db_path), str(img_dir))
    pycolmap.match_exhaustive(str(db_path))
    maps = pycolmap.incremental_mapping(str(db_path), str(img_dir), str(sfm_dir))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if not maps:
        return [], np.zeros((0, 4, 4)), np.zeros((0, 3)), elapsed_ms

    # Pick largest registered reconstruction
    best_rec = max(maps.values(), key=lambda r: r.num_reg_images())
    reg_indices = []
    w2c_list = []
    for img in best_rec.images.values():
        if img.name not in name_to_idx:
            continue
        reg_indices.append(name_to_idx[img.name])
        pose = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :4] = pose.matrix()
        w2c_list.append(mat)

    order = np.argsort(reg_indices)
    reg_indices = [reg_indices[i] for i in order]
    pred_w2c = np.stack([w2c_list[i] for i in order], axis=0)
    pred_c2w = w2c_to_c2w(pred_w2c)

    pts3d = np.array([p.xyz for p in best_rec.points3D.values()], dtype=np.float64)
    if pts3d.size == 0:
        pts3d = np.zeros((0, 3), dtype=np.float64)
    return reg_indices, pred_c2w, pts3d, elapsed_ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["tum", "7scenes"], required=True)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--max-frames", type=int, default=32)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.dataset == "tum":
        scene = load_tum_scene(args.scene_dir, stride=args.stride, max_frames=args.max_frames)
    else:
        scene = load_7scenes_seq(args.scene_dir, stride=args.stride, max_frames=args.max_frames)

    S = len(scene.image_paths)
    with tempfile.TemporaryDirectory(prefix="colmap_eval_") as tmp:
        reg_idx, pred_c2w, sparse_pts, elapsed_ms = run_pycolmap_sfm(scene.image_paths, Path(tmp))

    n_reg = len(reg_idx)
    reg_rate = n_reg / max(S, 1)

    if n_reg >= 3:
        gt_sub = scene.gt_c2w[reg_idx]
        ate_res = compute_ate_rpe(pred_c2w, gt_sub, with_scale=True)
        auc_res = compute_pose_auc(pred_c2w, gt_sub)
        pose_summary = {
            k: round(v, 5) if isinstance(v, float) else v
            for k, v in ate_res.items()
            if k not in ("sim3_R", "sim3_t", "aligned_pos")
        }
        pose_summary.update(auc_res)
        gt_pts = build_gt_pointcloud(scene)
        if len(sparse_pts) > 0 and len(gt_pts) > 0:
            geom_res = compute_geometry_metrics(
                sparse_pts, gt_pts, ate_res["sim3_scale"], ate_res["sim3_R"], ate_res["sim3_t"]
            )
            geom_res["num_sparse_points"] = int(len(sparse_pts))
        else:
            geom_res = {"num_sparse_points": int(len(sparse_pts))}
    else:
        pose_summary = {"status": "FAILED_INSUFFICIENT_REGISTRATIONS"}
        geom_res = {"num_sparse_points": int(len(sparse_pts))}

    results = {
        "method": "COLMAP-SfM",
        "scene": scene.name,
        "dataset": scene.dataset,
        "num_views": S,
        "stride": args.stride,
        "registered_views": n_reg,
        "registration_rate": round(reg_rate, 4),
        "pose": pose_summary,
        "geometry": geom_res,
        "cost": {
            "inference_ms": round(elapsed_ms, 2),
            "ms_per_frame": round(elapsed_ms / max(S, 1), 2),
            "peak_vram_gb": 0.0,
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{scene.name}_s{args.stride}_n{S}"
    (args.out_dir / f"colmap_{tag}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    if n_reg >= 3:
        np.savez_compressed(
            args.out_dir / f"colmap_poses_{tag}.npz",
            reg_idx=np.array(reg_idx),
            pred_c2w=pred_c2w,
            gt_c2w=scene.gt_c2w[reg_idx],
            aligned_pos=ate_res["aligned_pos"],
            sparse_pts=sparse_pts,
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
