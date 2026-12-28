"""Unified Multi-Benchmark Zero-Shot Evaluation Suite (ALL 8 Official Course Benchmarks).

Evaluates Original Dense VGGT-1B vs LinearVGGT (K=528 & K=400, same single 43 MB delta ckpt)
across all 8 official benchmarks using identical Sim(3) ATE/Rot, VGGT AUC@5/15/30,
and 3D Point Cloud Accuracy/Completeness/Chamfer metrics:
  1. TUM RGB-D (evaluated separately in eval_runB_k528_tritonv4_q128.json / baseline_vggt_a800_7scenes.json)
  2. 7-Scenes (ALL 6 unseen scenes: chess, fire, heads, office, pumpkin, redkitchen; excl. stairs)
  3. Neural RGB-D / NRGBD (ALL 9 official synthetic scenes, OpenGL->OpenCV verified)
  4. KITTI Odometry (5 outdoor driving sequences: 00, 02, 05, 07, 09 at N=32 & N=100)
  5. Replica (ALL 8 NICE-SLAM indoor synthetic scenes: room0-2, office0-4, OpenCV verified)
  6. Oxford Spires (3 historic urban outdoor scenes: roq_01, blenheim_01_05, keble_04 at N=32 & N=64)
  7. MPI-Sintel (14 standard dynamic movie scenes, exact .cam/.dpt via official sintel_io.py)
  8. DTU MVS (ALL 22 official MVSNet/DUSt3R/VGGT test scans, 32 views lighting-3 + STL GT point clouds)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.linalg import rq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "vggt"))

from scripts.eval_full_7scenes_unbiased import load_spectral_hybrid_model
from src.datasets import SceneData, build_gt_pointcloud, load_7scenes_seq
from src.metrics import compute_ate_rpe, compute_geometry_metrics, compute_pose_auc, w2c_to_c2w
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def load_nrgbd_scene(scene_dir: Path, max_frames: int = 32, opengl_to_opencv: bool = True) -> SceneData:
    """Load an NRGBD (Neural RGB-D, CVPR 2022) scene from compact extracted directory."""
    scene_dir = Path(scene_dir)
    focal = float((scene_dir / "focal.txt").read_text().strip().split()[0])
    nums = [float(x) for x in (scene_dir / "poses.txt").read_text().split()]
    all_poses = np.array(nums, dtype=np.float64).reshape(-1, 4, 4)

    img_dir = scene_dir / "images"
    dep_dir = scene_dir / "depth"
    img_files = sorted(
        img_dir.glob("img*.png"),
        key=lambda p: int(p.stem.replace("img", "")),
    )[:max_frames]
    assert img_files, f"No img*.png found in {img_dir}"

    with Image.open(img_files[0]) as im:
        W, H = im.size
    K = np.array([[focal, 0.0, W * 0.5], [0.0, focal, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

    flip = np.diag([1.0, -1.0, -1.0, 1.0]) if opengl_to_opencv else np.eye(4)
    image_paths, depth_paths, poses = [], [], []
    for im_p in img_files:
        idx = int(im_p.stem.replace("img", ""))
        if idx >= len(all_poses):
            continue
        T = all_poses[idx] @ flip
        if not np.isfinite(T).all():
            continue
        dp = dep_dir / f"depth{idx}.png"
        image_paths.append(im_p)
        depth_paths.append(dp if dp.exists() else None)
        poses.append(T)

    return SceneData(
        name=f"nrgbd_{scene_dir.name}",
        dataset="nrgbd",
        image_paths=image_paths,
        depth_paths=depth_paths,
        gt_c2w=np.stack(poses, axis=0),
        intrinsics=K,
        depth_scale=1000.0,
        depth_invalid=0,
    )


def load_kitti_seq(kitti_root: Path, seq: str, stride_in_compact: int = 1, max_frames: int = 100) -> SceneData:
    """Load a KITTI Odometry sequence from compact extracted directory (pose-only outdoor eval)."""
    img_dir = kitti_root / "sequences" / seq / "image_2"
    pose_file = kitti_root / "poses" / f"{seq}.txt"
    lines = [l.strip() for l in pose_file.read_text().splitlines() if l.strip()]
    all_poses = []
    for l in lines:
        vals = [float(x) for x in l.split()]
        T = np.eye(4, dtype=np.float64)
        T[:3, :4] = np.array(vals, dtype=np.float64).reshape(3, 4)
        all_poses.append(T)
    all_poses = np.stack(all_poses, axis=0)

    imgs = sorted(img_dir.glob("*.png"))[::stride_in_compact][:max_frames]
    assert imgs, f"No PNGs in {img_dir}"
    image_paths, poses = [], []
    for p in imgs:
        idx = int(p.stem)
        image_paths.append(p)
        poses.append(all_poses[idx])

    return SceneData(
        name=f"kitti_{seq}_n{len(image_paths)}",
        dataset="kitti",
        image_paths=image_paths,
        depth_paths=[None] * len(image_paths),
        gt_c2w=np.stack(poses, axis=0),
        intrinsics=np.eye(3, dtype=np.float64),
        depth_scale=1.0,
        depth_invalid=0,
    )


def load_replica_scene(scene_dir: Path, cam_params: dict, max_frames: int = 32) -> SceneData:
    """Load a NICE-SLAM Replica scene (verified pure OpenCV c2w, scale=6553.5)."""
    cp = cam_params["camera"]
    K = np.array(
        [[cp["fx"], 0.0, cp["cx"]], [0.0, cp["fy"], cp["cy"]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    all_poses = np.loadtxt(scene_dir / "traj.txt", dtype=np.float64).reshape(-1, 4, 4)
    res_dir = scene_dir / "results"
    img_files = sorted(
        res_dir.glob("frame*.jpg"),
        key=lambda p: int(p.stem.replace("frame", "")),
    )[:max_frames]
    assert img_files, f"No frame*.jpg in {res_dir}"

    image_paths, depth_paths, poses = [], [], []
    for im_p in img_files:
        idx = int(im_p.stem.replace("frame", ""))
        if idx >= len(all_poses):
            continue
        dp = res_dir / f"depth{idx:06d}.png"
        image_paths.append(im_p)
        depth_paths.append(dp if dp.exists() else None)
        poses.append(all_poses[idx])

    return SceneData(
        name=f"replica_{scene_dir.name}",
        dataset="replica",
        image_paths=image_paths,
        depth_paths=depth_paths,
        gt_c2w=np.stack(poses, axis=0),
        intrinsics=K,
        depth_scale=float(cp["scale"]),
        depth_invalid=0,
    )


def load_oxford_scene(scene_dir: Path, stride: int = 1, max_frames: int = 64) -> SceneData:
    """Load an Oxford Spires NVS urban scene (Nerfstudio OpenGL c2w -> OpenCV c2w)."""
    tf = json.loads((scene_dir / "transforms.json").read_text())
    frames = tf["frames"]
    flip = np.diag([1.0, -1.0, -1.0, 1.0])

    valid = []
    for f in frames:
        p = scene_dir / f["file_path"]
        if p.exists():
            T = np.array(f["transform_matrix"], dtype=np.float64) @ flip
            if np.isfinite(T).all():
                valid.append((p, T))
    valid = valid[::stride][:max_frames]
    assert valid, f"No valid frames in {scene_dir}"

    image_paths = [x[0] for x in valid]
    poses = np.stack([x[1] for x in valid], axis=0)
    return SceneData(
        name=f"oxford_{scene_dir.name}_n{len(image_paths)}",
        dataset="oxford_spires",
        image_paths=image_paths,
        depth_paths=[None] * len(image_paths),
        gt_c2w=poses,
        intrinsics=np.eye(3, dtype=np.float64),
        depth_scale=1.0,
        depth_invalid=0,
    )


def _load_sintel_io(sintel_root: Path):
    spec = importlib.util.spec_from_file_location("sintel_io", str(sintel_root / "sintel_io.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_sintel_scene(scene_dir: Path, sintel_io_mod, max_frames: int = 32, max_depth: float = 50.0):
    """Load an MPI-Sintel dynamic sequence with exact per-frame K, OpenCV w2c->c2w, and float32 .dpt."""
    rgb_files = sorted((scene_dir / "rgb").glob("*.png"))[:max_frames]
    assert rgb_files, f"No RGB frames in {scene_dir}"

    image_paths, poses, gt_pts_list = [], [], []
    rng = np.random.default_rng(42)
    K_first = np.eye(3, dtype=np.float64)

    for idx_i, rf in enumerate(rgb_files):
        stem = rf.stem
        cf = scene_dir / "cam" / f"{stem}.cam"
        df = scene_dir / "depth" / f"{stem}.dpt"
        if not cf.exists():
            continue
        K, ext = sintel_io_mod.cam_read(str(cf))
        if idx_i == 0:
            K_first = np.array(K, dtype=np.float64)
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :4] = ext
        c2w = np.linalg.inv(w2c)
        if not np.isfinite(c2w).all():
            continue
        image_paths.append(rf)
        poses.append(c2w)

        if df.exists():
            depth = np.asarray(sintel_io_mod.depth_read(str(df)), dtype=np.float64)
            valid = np.isfinite(depth) & (depth >= 0.1) & (depth <= max_depth)
            ys, xs = np.where(valid)
            if len(xs) > 0:
                if len(xs) > 4000:
                    sel = rng.choice(len(xs), 4000, replace=False)
                    xs, ys = xs[sel], ys[sel]
                z = depth[ys, xs]
                x = (xs - K[0, 2]) * z / K[0, 0]
                y = (ys - K[1, 2]) * z / K[1, 1]
                pts_cam = np.stack([x, y, z], axis=-1)
                gt_pts_list.append(pts_cam @ c2w[:3, :3].T + c2w[:3, 3])

    gt_pts = np.concatenate(gt_pts_list, axis=0) if gt_pts_list else None
    scene = SceneData(
        name=f"sintel_{scene_dir.name}",
        dataset="sintel",
        image_paths=image_paths,
        depth_paths=[None] * len(image_paths),
        gt_c2w=np.stack(poses, axis=0),
        intrinsics=K_first,
        depth_scale=1.0,
        depth_invalid=0,
    )
    return scene, gt_pts


def _decompose_dtu_P(P: np.ndarray):
    """Decompose DTU 3x4 projection matrix P = K [R | t] (in mm) -> (K, c2w_m)."""
    M = P[:, :3]
    K, R = rq(M)
    # Enforce positive diagonal on K
    T = np.diag(np.sign(np.diag(K)))
    K = K @ T
    R = T @ R
    if np.linalg.det(R) < 0:
        R = -R
        K = -K
    K = K / K[2, 2]
    # Note: K[2,2] == 1, scale P[:,3] by same factor used for M -> K R
    # Check exact sign via M_rec = K @ R
    scale = np.linalg.norm(M) / np.linalg.norm(K @ R)
    if np.sum((K @ R) * M) < 0:
        scale = -scale
    t_mm = np.linalg.solve(K * scale, P[:, 3])
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = R
    w2c[:3, 3] = t_mm / 1000.0  # mm -> meters
    c2w = np.linalg.inv(w2c)
    return K, c2w


def load_dtu_scan(dtu_root: Path, scan_id: int, max_frames: int = 32):
    """Load a DTU MVS scan (32 rectified views + cal18 robot poses + STL GT cloud in meters)."""
    img_dir = dtu_root / f"scan{scan_id}" / "images"
    cal_dir = dtu_root / "cal18"
    img_files = sorted(img_dir.glob("rect_*_3.png"))[:max_frames]
    assert img_files, f"No images in {img_dir}"

    image_paths, poses = [], []
    K_first = np.eye(3, dtype=np.float64)
    for idx_i, im_p in enumerate(img_files):
        # rect_001_3.png -> view 1 -> pos_001.txt
        view_id = int(im_p.stem.split("_")[1])
        cal_p = cal_dir / f"pos_{view_id:03d}.txt"
        P = np.loadtxt(cal_p, dtype=np.float64).reshape(3, 4)
        K, c2w = _decompose_dtu_P(P)
        if idx_i == 0:
            K_first = K
        image_paths.append(im_p)
        poses.append(c2w)

    stl_p = dtu_root / "stl_npy" / f"stl{scan_id:03d}_total.npy"
    gt_pts = (np.load(stl_p).astype(np.float64) / 1000.0) if stl_p.exists() else None
    scene = SceneData(
        name=f"dtu_scan{scan_id}",
        dataset="dtu",
        image_paths=image_paths,
        depth_paths=[None] * len(image_paths),
        gt_c2w=np.stack(poses, axis=0),
        intrinsics=K_first,
        depth_scale=1.0,
        depth_invalid=0,
    )
    return scene, gt_pts


def _orient_aligned_sim3(pred_c2w: np.ndarray, gt_c2w: np.ndarray):
    """Collinear-safe Sim(3) alignment: solve R via Wahba/Kabsch over camera orientations,
    then closed-form (s, t) over camera centers. Eliminates 1D roll ambiguity on dolly tracks."""
    M = np.sum(np.matmul(gt_c2w[:, :3, :3], np.swapaxes(pred_c2w[:, :3, :3], -1, -2)), axis=0)
    U, _, Vt = np.linalg.svd(M)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R_align = U @ S @ Vt

    pred_pos = pred_c2w[:, :3, 3]
    gt_pos = gt_c2w[:, :3, 3]
    mu_p = pred_pos.mean(axis=0)
    mu_g = gt_pos.mean(axis=0)
    p_rot = (pred_pos - mu_p) @ R_align.T
    g_c = gt_pos - mu_g
    denom = float(np.sum(p_rot ** 2))
    s = float(np.sum(g_c * p_rot) / max(denom, 1e-12)) if denom > 1e-10 else 1.0
    if s <= 1e-6:
        s = float(np.linalg.norm(g_c) / max(np.linalg.norm(p_rot), 1e-12))
    t_align = mu_g - s * (R_align @ mu_p)

    # Rotation error after orientation-aligned R_align
    aligned_R = np.matmul(R_align[None, :, :], pred_c2w[:, :3, :3])
    R_rel = np.matmul(np.swapaxes(aligned_R, -1, -2), gt_c2w[:, :3, :3])
    tr = np.trace(R_rel, axis1=-2, axis2=-1)
    rot_err_deg = np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0)))
    return float(s), R_align, t_align, float(np.mean(rot_err_deg))


def eval_scene(
    model,
    scene: SceneData,
    device: str,
    with_geom: bool = True,
    gt_pts_override: np.ndarray | None = None,
    bbox_pad_m: float | None = None,
    use_orient_align: bool = False,
) -> dict:
    images = load_and_preprocess_images([str(p) for p in scene.image_paths]).to(device)
    if with_geom:
        gt_pts = gt_pts_override if gt_pts_override is not None else build_gt_pointcloud(scene)
    else:
        gt_pts = None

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

    if use_orient_align:
        sim3_s, sim3_R, sim3_t, rot_deg = _orient_aligned_sim3(pred_c2w, scene.gt_c2w)
    else:
        sim3_s, sim3_R, sim3_t = ate["sim3_scale"], ate["sim3_R"], ate["sim3_t"]
        rot_deg = ate["rot_mean_deg"]

    row = {
        "n_frames": len(scene.image_paths),
        "ate_cm": round(ate["ate_rmse_m"] * 100.0, 2),
        "rot_deg": round(rot_deg, 2),
        "rpe_trans_cm": round(ate["rpe_trans_rmse_m"] * 100.0, 2),
        "rpe_rot_deg": round(ate["rpe_rot_rmse_deg"], 2),
        "auc5": round(auc["auc@5"], 2),
        "auc15": round(auc["auc@15"], 2),
        "auc30": round(auc["auc@30"], 2),
        "sec": round(sec, 2),
    }
    if with_geom and gt_pts is not None and len(gt_pts) > 100:
        depth_conf = preds["depth_conf"].squeeze(0).float().cpu().numpy()
        pts = unproject_depth_map_to_point_map(preds["depth"].squeeze(0), ext.squeeze(0), intr.squeeze(0))
        if isinstance(pts, torch.Tensor):
            pts = pts.float().cpu().numpy()
        mask = depth_conf >= np.percentile(depth_conf, 50.0)
        pred_sel = pts[mask].astype(np.float64).reshape(-1, 3)

        if bbox_pad_m is not None:
            pred_al = sim3_s * (pred_sel @ sim3_R.T) + sim3_t
            lo = gt_pts.min(axis=0) - bbox_pad_m
            hi = gt_pts.max(axis=0) + bbox_pad_m
            in_box = np.all((pred_al >= lo) & (pred_al <= hi), axis=1)
            if in_box.sum() >= 200:
                geom = compute_geometry_metrics(pred_sel[in_box], gt_pts, sim3_s, sim3_R, sim3_t)
            else:
                geom = compute_geometry_metrics(pred_sel, gt_pts, sim3_s, sim3_R, sim3_t)
            geom_raw = compute_geometry_metrics(pred_sel, gt_pts, sim3_s, sim3_R, sim3_t)
            row["cd_raw_cm"] = round(geom_raw["chamfer_mean_m"] * 100.0, 2)
        else:
            geom = compute_geometry_metrics(pred_sel, gt_pts, sim3_s, sim3_R, sim3_t)

        row["acc_cm"] = round(geom["accuracy_mean_m"] * 100.0, 2)
        row["comp_cm"] = round(geom["completeness_mean_m"] * 100.0, 2)
        row["cd_cm"] = round(geom["chamfer_mean_m"] * 100.0, 2)

    del images, preds
    torch.cuda.empty_cache()
    return row


def summarize_group(rows: dict[str, dict]) -> dict:
    if not rows:
        return {}
    keys = ["ate_cm", "rot_deg", "rpe_trans_cm", "rpe_rot_deg", "auc5", "auc15", "auc30", "acc_cm", "comp_cm", "cd_cm", "cd_raw_cm", "sec"]
    out = {"count": len(rows)}
    for k in keys:
        vals = [r[k] for r in rows.values() if k in r]
        if vals:
            out[k] = round(float(np.mean(vals)), 2)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vggt-ckpt", type=str, default="checkpoints/VGGT-1B/model.pt")
    parser.add_argument("--hybrid-ckpt", type=str, required=True)
    parser.add_argument("--data-root", type=str, default="data/eval_compact")
    parser.add_argument("--out-json", type=str, default="outputs/eval_v3/multi_benchmark_results.json")
    parser.add_argument("--nrgbd-opengl", type=int, default=1)
    parser.add_argument("--suites", type=str, default="7scenes,nrgbd,kitti32,kitti100")
    args = parser.parse_args()

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    data_root = Path(args.data_root)
    device = "cuda"

    # Tuple format: (tag, scene, with_geom, gt_pts_override, bbox_pad_m)
    suite_scenes: dict[str, list[tuple[str, SceneData, bool, np.ndarray | None, float | None]]] = {}

    if "7scenes" in suites:
        sc_list = []
        for sc in ["chess", "fire", "heads", "office", "pumpkin", "redkitchen"]:
            p = data_root / "7scenes" / sc / "seq-01"
            if p.exists() and len(list(p.glob("*.color.png"))) >= 32:
                sc_list.append((sc, load_7scenes_seq(p, stride=6, max_frames=32), True, None, None))
        suite_scenes["7scenes_6"] = sc_list

    if "nrgbd" in suites:
        sc_list = []
        nroot = data_root / "nrgbd"
        if nroot.exists():
            for d in sorted(nroot.iterdir()):
                if d.is_dir() and (d / "poses.txt").exists() and (d / "images").exists():
                    sc_list.append((d.name, load_nrgbd_scene(d, max_frames=32, opengl_to_opencv=bool(args.nrgbd_opengl)), True, None, None))
        suite_scenes["nrgbd_9"] = sc_list

    if "kitti32" in suites:
        sc_list = []
        kroot = data_root / "kitti"
        for seq in ["00", "02", "05", "07", "09"]:
            if (kroot / "sequences" / seq / "image_2").exists():
                sc_list.append((f"seq_{seq}", load_kitti_seq(kroot, seq, stride_in_compact=3, max_frames=32), False, None, None))
        suite_scenes["kitti_n32"] = sc_list

    if "kitti100" in suites:
        sc_list = []
        kroot = data_root / "kitti"
        for seq in ["00", "02", "05", "07", "09"]:
            if (kroot / "sequences" / seq / "image_2").exists():
                sc_list.append((f"seq_{seq}", load_kitti_seq(kroot, seq, stride_in_compact=1, max_frames=100), False, None, None))
        suite_scenes["kitti_n100"] = sc_list

    if "replica" in suites:
        sc_list = []
        rroot = data_root / "replica"
        if (rroot / "cam_params.json").exists():
            cp = json.loads((rroot / "cam_params.json").read_text())
            for sc in ["room0", "room1", "room2", "office0", "office1", "office2", "office3", "office4"]:
                d = rroot / sc
                if d.exists() and (d / "traj.txt").exists():
                    sc_list.append((sc, load_replica_scene(d, cp, max_frames=32), True, None, None))
        suite_scenes["replica_8"] = sc_list

    if "oxford32" in suites:
        sc_list = []
        oroot = data_root / "oxford_spires"
        if oroot.exists():
            for d in sorted(oroot.iterdir()):
                if d.is_dir() and (d / "transforms.json").exists():
                    sc_list.append((d.name, load_oxford_scene(d, stride=2, max_frames=32), False, None, None))
        suite_scenes["oxford_n32"] = sc_list

    if "oxford64" in suites:
        sc_list = []
        oroot = data_root / "oxford_spires"
        if oroot.exists():
            for d in sorted(oroot.iterdir()):
                if d.is_dir() and (d / "transforms.json").exists():
                    sc_list.append((d.name, load_oxford_scene(d, stride=1, max_frames=64), False, None, None))
        suite_scenes["oxford_n64"] = sc_list

    if "sintel" in suites:
        sc_list = []
        sroot = data_root / "sintel"
        if sroot.exists() and (sroot / "sintel_io.py").exists():
            sio = _load_sintel_io(sroot)
            for d in sorted(sroot.iterdir()):
                if d.is_dir() and (d / "rgb").exists() and (d / "cam").exists():
                    sc_data, gt_pts = load_sintel_scene(d, sio, max_frames=32, max_depth=50.0)
                    sc_list.append((d.name, sc_data, gt_pts is not None, gt_pts, 1.0))
        suite_scenes["sintel_14"] = sc_list

    if "dtu" in suites:
        sc_list = []
        droot = data_root / "dtu"
        if droot.exists() and (droot / "cal18").exists():
            scan_dirs = sorted(
                [d for d in droot.iterdir() if d.is_dir() and d.name.startswith("scan")],
                key=lambda p: int(p.name.replace("scan", "")),
            )
            for d in scan_dirs:
                sid = int(d.name.replace("scan", ""))
                sc_data, gt_pts = load_dtu_scan(droot, sid, max_frames=32)
                # Object-level DTU GT bounding box pad = 5 cm (0.05 m)
                sc_list.append((f"scan{sid}", sc_data, gt_pts is not None, gt_pts, 0.05))
        suite_scenes["dtu_22"] = sc_list

    for k, v in suite_scenes.items():
        print(f"[SUITE] {k}: {len(v)} scenes -> {[x[0] for x in v]}", flush=True)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_results: dict[str, dict] = {}

    model_specs = [
        ("vggt_1b", None, None, None),
        ("ours_k528", args.hybrid_ckpt, 1.0, 528),
        ("ours_k400", args.hybrid_ckpt, 1.0, 400),
    ]

    for mname, hckpt, dens, kmax in model_specs:
        print(f"\n==================== {mname} ====================", flush=True)
        model = load_spectral_hybrid_model(args.vggt_ckpt, hckpt, device, sparse_density=dens, k_max=kmax, use_cmp_tail=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(torch.randn(1, 8, 3, 392, 518, device=device, dtype=torch.bfloat16))
        torch.cuda.synchronize()

        all_results[mname] = {}
        for sname, sc_list in suite_scenes.items():
            per_scene = {}
            use_orient = (sname == "sintel_14")
            print(f"\n--- {mname} :: {sname} (orient_align={use_orient}) ---", flush=True)
            for tag, scene, with_geom, gt_pts, bbox_pad in sc_list:
                r = eval_scene(
                    model,
                    scene,
                    device,
                    with_geom=with_geom,
                    gt_pts_override=gt_pts,
                    bbox_pad_m=bbox_pad,
                    use_orient_align=use_orient,
                )
                per_scene[tag] = r
                cd_str = f"CD={r['cd_cm']:6.2f}" if "cd_cm" in r else "CD=   ---"
                print(
                    f"  {tag:20s} | ATE={r['ate_cm']:7.2f}cm | Rot={r['rot_deg']:5.2f}° | "
                    f"AUC5={r['auc5']:5.2f} AUC15={r['auc15']:5.2f} AUC30={r['auc30']:5.2f} | {cd_str} | {r['sec']:5.2f}s",
                    flush=True,
                )
            summary = summarize_group(per_scene)
            all_results[mname][sname] = {"scenes": per_scene, "mean": summary}
            print(f"  >>> MEAN [{sname}]: {summary}", flush=True)
            out_path.write_text(json.dumps(all_results, indent=2))

        del model
        torch.cuda.empty_cache()

    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
