#!/usr/bin/env python3
"""Create a compact, lossless evaluation subset for fast upload to remote GPU clusters.

Keeps every `base_stride`-th matched frame (default 5) from the official TUM-RGBD
and 7-Scenes scenes, preserving exact original images, depth maps, and GT poses.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import load_7scenes_seq, load_tum_scene


def pack_tum(src_dir: Path, dst_dir: Path, base_stride: int = 5):
    scene = load_tum_scene(src_dir, stride=base_stride, max_frames=None)
    (dst_dir / "rgb").mkdir(parents=True, exist_ok=True)
    (dst_dir / "depth").mkdir(parents=True, exist_ok=True)

    rgb_lines = ["# packed matched frames\n"]
    depth_lines = ["# packed matched frames\n"]
    gt_lines = ["# packed matched frames\n"]

    for i, (img_p, dep_p, c2w) in enumerate(zip(scene.image_paths, scene.depth_paths, scene.gt_c2w)):
        ts = f"{i:06d}.000000"
        shutil.copy2(img_p, dst_dir / "rgb" / img_p.name)
        rgb_lines.append(f"{ts} rgb/{img_p.name}\n")
        if dep_p is not None and dep_p.exists():
            shutil.copy2(dep_p, dst_dir / "depth" / dep_p.name)
            depth_lines.append(f"{ts} depth/{dep_p.name}\n")
        quat = Rotation.from_matrix(c2w[:3, :3]).as_quat()  # qx, qy, qz, qw
        tx, ty, tz = c2w[:3, 3]
        gt_lines.append(
            f"{ts} {tx:.6f} {ty:.6f} {tz:.6f} {quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}\n"
        )

    (dst_dir / "rgb.txt").write_text("".join(rgb_lines), encoding="utf-8")
    (dst_dir / "depth.txt").write_text("".join(depth_lines), encoding="utf-8")
    (dst_dir / "groundtruth.txt").write_text("".join(gt_lines), encoding="utf-8")
    print(f"[PACK TUM] {src_dir.name} -> {dst_dir} ({len(scene.image_paths)} frames, base_stride={base_stride})")


def pack_7scenes(src_seq_dir: Path, dst_seq_dir: Path, base_stride: int = 5):
    scene = load_7scenes_seq(src_seq_dir, stride=base_stride, max_frames=None)
    dst_seq_dir.mkdir(parents=True, exist_ok=True)
    for img_p, dep_p in zip(scene.image_paths, scene.depth_paths):
        stem = img_p.name.replace(".color.png", "")
        shutil.copy2(img_p, dst_seq_dir / img_p.name)
        if dep_p is not None and dep_p.exists():
            shutil.copy2(dep_p, dst_seq_dir / dep_p.name)
        pose_p = src_seq_dir / f"{stem}.pose.txt"
        if pose_p.exists():
            shutil.copy2(pose_p, dst_seq_dir / pose_p.name)
    print(f"[PACK 7SCENES] {src_seq_dir} -> {dst_seq_dir} ({len(scene.image_paths)} frames, base_stride={base_stride})")


def main():
    eval_root = PROJECT_ROOT / "data" / "eval"
    compact_root = PROJECT_ROOT / "data" / "eval_compact"
    for tum_name in [
        "rgbd_dataset_freiburg1_desk",
        "rgbd_dataset_freiburg3_long_office_household",
        "rgbd_dataset_freiburg3_walking_xyz",
        "rgbd_dataset_freiburg3_structure_notexture_near",
    ]:
        src = eval_root / "tum" / tum_name
        if src.exists():
            pack_tum(src, compact_root / "tum" / tum_name, base_stride=5)
    pack_7scenes(
        eval_root / "7scenes" / "heads" / "seq-01",
        compact_root / "7scenes" / "heads" / "seq-01",
        base_stride=5,
    )


if __name__ == "__main__":
    main()
