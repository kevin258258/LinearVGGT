"""Unified Multi-Benchmark Zero-Shot Evaluation Suite (7-Scenes, NRGBD, KITTI Odometry).

Evaluates Original Dense VGGT-1B vs LinearVGGT (K=528 & K=400, same single 43 MB delta ckpt)
on 3 additional official course benchmarks using identical Sim(3) ATE/Rot, VGGT AUC@5/15/30,
and 3D Point Cloud Accuracy/Completeness/Chamfer metrics:
  1. 7-Scenes (ALL 6 unseen scenes: chess, fire, heads, office, pumpkin, redkitchen;
     strictly excluding `stairs` which was used in unlabeled distillation!)
  2. Neural RGB-D / NRGBD (ALL 9 official synthetic scenes, exact noise-free depth & poses)
  3. KITTI Odometry (5 classic outdoor autonomous driving sequences: 00, 02, 05, 07, 09,
     evaluated at both N=32 and N=100 frames for cross-domain outdoor pose generalization!)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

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
    # Parse 4x4 pose matrices from poses.txt (4 lines per frame)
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


def eval_scene(model, scene: SceneData, device: str, with_geom: bool = True) -> dict:
    images = load_and_preprocess_images([str(p) for p in scene.image_paths]).to(device)
    gt_pts = build_gt_pointcloud(scene) if with_geom else None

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

    row = {
        "n_frames": len(scene.image_paths),
        "ate_cm": round(ate["ate_rmse_m"] * 100.0, 2),
        "rot_deg": round(ate["rot_mean_deg"], 2),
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
        geom = compute_geometry_metrics(pts[mask], gt_pts, ate["sim3_scale"], ate["sim3_R"], ate["sim3_t"])
        row["acc_cm"] = round(geom["accuracy_mean_m"] * 100.0, 2)
        row["comp_cm"] = round(geom["completeness_mean_m"] * 100.0, 2)
        row["cd_cm"] = round(geom["chamfer_mean_m"] * 100.0, 2)

    del images, preds
    torch.cuda.empty_cache()
    return row


def summarize_group(rows: dict[str, dict]) -> dict:
    if not rows:
        return {}
    keys = ["ate_cm", "rot_deg", "auc5", "auc15", "auc30", "acc_cm", "comp_cm", "cd_cm", "sec"]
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

    # Build all scenes once so every model sees identical inputs
    suite_scenes: dict[str, list[tuple[str, SceneData, bool]]] = {}

    if "7scenes" in suites:
        sc_list = []
        for sc in ["chess", "fire", "heads", "office", "pumpkin", "redkitchen"]:
            p = data_root / "7scenes" / sc / "seq-01"
            if p.exists() and len(list(p.glob("*.color.png"))) >= 32:
                sc_list.append((sc, load_7scenes_seq(p, stride=6, max_frames=32), True))
        suite_scenes["7scenes_6"] = sc_list

    if "nrgbd" in suites:
        sc_list = []
        nroot = data_root / "nrgbd"
        if nroot.exists():
            for d in sorted(nroot.iterdir()):
                if d.is_dir() and (d / "poses.txt").exists() and (d / "images").exists():
                    sc_list.append((d.name, load_nrgbd_scene(d, max_frames=32, opengl_to_opencv=bool(args.nrgbd_opengl)), True))
        suite_scenes["nrgbd_9"] = sc_list

    if "kitti32" in suites:
        sc_list = []
        kroot = data_root / "kitti"
        for seq in ["00", "02", "05", "07", "09"]:
            if (kroot / "sequences" / seq / "image_2").exists():
                sc_list.append((f"seq_{seq}", load_kitti_seq(kroot, seq, stride_in_compact=3, max_frames=32), False))
        suite_scenes["kitti_n32"] = sc_list

    if "kitti100" in suites:
        sc_list = []
        kroot = data_root / "kitti"
        for seq in ["00", "02", "05", "07", "09"]:
            if (kroot / "sequences" / seq / "image_2").exists():
                sc_list.append((f"seq_{seq}", load_kitti_seq(kroot, seq, stride_in_compact=1, max_frames=100), False))
        suite_scenes["kitti_n100"] = sc_list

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
        # Warmup
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(torch.randn(1, 8, 3, 392, 518, device=device, dtype=torch.bfloat16))
        torch.cuda.synchronize()

        all_results[mname] = {}
        for sname, sc_list in suite_scenes.items():
            per_scene = {}
            print(f"\n--- {mname} :: {sname} ---", flush=True)
            for tag, scene, with_geom in sc_list:
                r = eval_scene(model, scene, device, with_geom=with_geom)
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
