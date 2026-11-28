"""Dataset loaders for Track 2 zero-shot evaluation (TUM-RGBD and 7-Scenes).

All loaders return a standardized SceneData dictionary:
- name: str
- image_paths: list[Path]
- depth_paths: list[Path | None]
- gt_c2w: np.ndarray [N, 4, 4] float64 (camera-to-world, OpenCV x-right y-down z-forward)
- intrinsics: np.ndarray [3, 3] float64 (for original 640x480 depth maps)
- depth_scale: float (divide uint16 PNG by this to get meters)
- depth_invalid: int (invalid sentinel value, e.g. 0 or 65535)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


TUM_INTRINSICS = {
    "freiburg1": np.array([[517.3, 0.0, 318.6], [0.0, 516.5, 255.3], [0.0, 0.0, 1.0]], dtype=np.float64),
    "freiburg2": np.array([[520.9, 0.0, 325.1], [0.0, 521.0, 249.7], [0.0, 0.0, 1.0]], dtype=np.float64),
    "freiburg3": np.array([[535.4, 0.0, 320.1], [0.0, 539.2, 247.6], [0.0, 0.0, 1.0]], dtype=np.float64),
}

SEVEN_SCENES_INTRINSICS = np.array(
    [[585.0, 0.0, 320.0], [0.0, 585.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64
)


@dataclass
class SceneData:
    name: str
    dataset: str
    image_paths: List[Path]
    depth_paths: List[Optional[Path]]
    gt_c2w: np.ndarray  # [N, 4, 4]
    intrinsics: np.ndarray  # [3, 3]
    depth_scale: float
    depth_invalid: int


def _read_tum_file_list(path: Path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            items.append((float(parts[0]), parts[1:]))
    return items


def _match_nearest(src_ts: np.ndarray, dst_ts: np.ndarray, max_diff: float = 0.05):
    idx = np.searchsorted(dst_ts, src_ts)
    idx_left = np.clip(idx - 1, 0, len(dst_ts) - 1)
    idx_right = np.clip(idx, 0, len(dst_ts) - 1)
    diff_left = np.abs(src_ts - dst_ts[idx_left])
    diff_right = np.abs(src_ts - dst_ts[idx_right])
    best_idx = np.where(diff_left <= diff_right, idx_left, idx_right)
    best_diff = np.minimum(diff_left, diff_right)
    valid = best_diff <= max_diff
    return best_idx, valid


def load_tum_scene(
    scene_dir: Path,
    stride: int = 1,
    max_frames: Optional[int] = None,
    max_diff: float = 0.05,
) -> SceneData:
    scene_dir = Path(scene_dir)
    rgb_list = _read_tum_file_list(scene_dir / "rgb.txt")
    gt_list = _read_tum_file_list(scene_dir / "groundtruth.txt")
    depth_file = scene_dir / "depth.txt"
    depth_list = _read_tum_file_list(depth_file) if depth_file.exists() else None

    rgb_ts = np.array([x[0] for x in rgb_list], dtype=np.float64)
    gt_ts = np.array([x[0] for x in gt_list], dtype=np.float64)
    gt_idx, valid_gt = _match_nearest(rgb_ts, gt_ts, max_diff=max_diff)

    if depth_list is not None:
        depth_ts = np.array([x[0] for x in depth_list], dtype=np.float64)
        depth_idx, valid_depth = _match_nearest(rgb_ts, depth_ts, max_diff=max_diff)
        valid = valid_gt & valid_depth
    else:
        depth_idx = None
        valid = valid_gt

    matched_indices = np.where(valid)[0]
    matched_indices = matched_indices[::stride]
    if max_frames is not None:
        matched_indices = matched_indices[:max_frames]

    image_paths: List[Path] = []
    depth_paths: List[Optional[Path]] = []
    poses = []
    for i in matched_indices:
        image_paths.append(scene_dir / rgb_list[i][1][0])
        if depth_list is not None and depth_idx is not None:
            depth_paths.append(scene_dir / depth_list[depth_idx[i]][1][0])
        else:
            depth_paths.append(None)

        vals = [float(v) for v in gt_list[gt_idx[i]][1]]
        tx, ty, tz, qx, qy, qz, qw = vals
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        T[:3, 3] = [tx, ty, tz]
        poses.append(T)

    # Detect freiburg camera calibration
    K = TUM_INTRINSICS["freiburg1"]
    for key, mat in TUM_INTRINSICS.items():
        if key in scene_dir.name:
            K = mat
            break

    return SceneData(
        name=scene_dir.name,
        dataset="tum_rgbd",
        image_paths=image_paths,
        depth_paths=depth_paths,
        gt_c2w=np.stack(poses, axis=0),
        intrinsics=K,
        depth_scale=5000.0,
        depth_invalid=0,
    )


def load_7scenes_seq(
    seq_dir: Path,
    stride: int = 1,
    max_frames: Optional[int] = None,
) -> SceneData:
    seq_dir = Path(seq_dir)
    color_files = sorted(seq_dir.glob("frame-*.color.png"))
    if not color_files:
        raise FileNotFoundError(f"No frame-*.color.png in {seq_dir}")

    selected = color_files[::stride]
    if max_frames is not None:
        selected = selected[:max_frames]

    image_paths: List[Path] = []
    depth_paths: List[Optional[Path]] = []
    poses = []
    for cf in selected:
        stem = cf.name.replace(".color.png", "")
        pf = seq_dir / f"{stem}.pose.txt"
        df = seq_dir / f"{stem}.depth.png"
        if not pf.exists():
            continue
        T = np.loadtxt(pf, dtype=np.float64)
        if not np.isfinite(T).all():
            continue
        image_paths.append(cf)
        depth_paths.append(df if df.exists() else None)
        poses.append(T)

    return SceneData(
        name=f"{seq_dir.parent.name}_{seq_dir.name}",
        dataset="7scenes",
        image_paths=image_paths,
        depth_paths=depth_paths,
        gt_c2w=np.stack(poses, axis=0),
        intrinsics=SEVEN_SCENES_INTRINSICS,
        depth_scale=1000.0,
        depth_invalid=65535,
    )


def build_gt_pointcloud(
    scene: SceneData,
    max_points_per_frame: int = 4000,
    min_depth: float = 0.1,
    max_depth: float = 10.0,
) -> np.ndarray:
    """Unproject GT depth maps into world frame using GT c2w poses and intrinsics."""
    fx, fy = scene.intrinsics[0, 0], scene.intrinsics[1, 1]
    cx, cy = scene.intrinsics[0, 2], scene.intrinsics[1, 2]
    rng = np.random.default_rng(42)
    all_pts = []

    for dp, c2w in zip(scene.depth_paths, scene.gt_c2w):
        if dp is None or not dp.exists():
            continue
        raw = np.array(Image.open(dp))
        valid = raw != scene.depth_invalid
        depth = raw.astype(np.float64) / scene.depth_scale
        valid &= (depth >= min_depth) & (depth <= max_depth)
        ys, xs = np.where(valid)
        if len(xs) == 0:
            continue
        if len(xs) > max_points_per_frame:
            sel = rng.choice(len(xs), max_points_per_frame, replace=False)
            xs, ys = xs[sel], ys[sel]
        z = depth[ys, xs]
        x = (xs - cx) * z / fx
        y = (ys - cy) * z / fy
        pts_cam = np.stack([x, y, z], axis=-1)
        pts_world = pts_cam @ c2w[:3, :3].T + c2w[:3, 3]
        all_pts.append(pts_world)

    if not all_pts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.concatenate(all_pts, axis=0)
