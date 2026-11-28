"""Standard Track 2 (Multi-view Pose & Structure) evaluation metrics.

Implements:
- Umeyama Sim(3) trajectory alignment
- ATE RMSE (Absolute Trajectory Error) and RPE (Relative Pose Error)
- Scale-invariant pairwise relative rotation/translation error and AUC@5/15/30 (VGGT standard)
- 3D Point Cloud Accuracy, Completeness, and Chamfer Distance (via SciPy cKDTree)
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def umeyama_sim3(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Align 3D point set `src` [N, 3] to `dst` [N, 3] via Sim(3) (or SE(3)).

    Returns (s, R, t) such that aligned = s * (src @ R.T) + t.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    assert src.shape == dst.shape and src.ndim == 2 and src.shape[1] == 3
    n = src.shape[0]
    if n < 3:
        raise ValueError(f"Need at least 3 points for Umeyama alignment, got {n}")

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    cov = (dst_c.T @ src_c) / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0

    R = U @ S @ Vt
    if with_scale:
        var_src = np.sum(src_c**2) / n
        s = float(np.trace(np.diag(D) @ S) / max(var_src, 1e-12))
    else:
        s = 1.0
    t = mu_dst - s * (R @ mu_src)
    return s, R, t


def w2c_to_c2w(extri_w2c: np.ndarray) -> np.ndarray:
    """Convert [N, 3, 4] or [N, 4, 4] world-to-camera matrices to [N, 4, 4] camera-to-world."""
    extri = np.asarray(extri_w2c, dtype=np.float64)
    N = extri.shape[0]
    c2w = np.tile(np.eye(4, dtype=np.float64), (N, 1, 1))
    R = extri[:, :3, :3]
    t = extri[:, :3, 3:4]
    R_inv = np.transpose(R, (0, 2, 1))
    c2w[:, :3, :3] = R_inv
    c2w[:, :3, 3:4] = -R_inv @ t
    return c2w


def c2w_to_w2c(c2w: np.ndarray) -> np.ndarray:
    """Convert [N, 4, 4] camera-to-world matrices to [N, 4, 4] world-to-camera."""
    c2w = np.asarray(c2w, dtype=np.float64)
    N = c2w.shape[0]
    w2c = np.tile(np.eye(4, dtype=np.float64), (N, 1, 1))
    R = c2w[:, :3, :3]
    t = c2w[:, :3, 3:4]
    R_inv = np.transpose(R, (0, 2, 1))
    w2c[:, :3, :3] = R_inv
    w2c[:, :3, 3:4] = -R_inv @ t
    return w2c


def rotation_angle_deg(R1: np.ndarray, R2: np.ndarray) -> np.ndarray:
    """Geodesic angle in degrees between batches of rotation matrices [..., 3, 3]."""
    R_rel = np.matmul(np.swapaxes(R1, -1, -2), R2)
    trace = np.trace(R_rel, axis1=-2, axis2=-1)
    cos_theta = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))


def compute_ate_rpe(pred_c2w: np.ndarray, gt_c2w: np.ndarray, with_scale: bool = True) -> dict:
    """Compute Sim(3)-aligned ATE RMSE / Mean / Median and consecutive RPE."""
    pred_c2w = np.asarray(pred_c2w, dtype=np.float64)
    gt_c2w = np.asarray(gt_c2w, dtype=np.float64)
    assert pred_c2w.shape[0] == gt_c2w.shape[0]

    pred_pos = pred_c2w[:, :3, 3]
    gt_pos = gt_c2w[:, :3, 3]

    s, R_align, t_align = umeyama_sim3(pred_pos, gt_pos, with_scale=with_scale)
    aligned_pos = s * (pred_pos @ R_align.T) + t_align
    aligned_R = np.matmul(R_align[None, :, :], pred_c2w[:, :3, :3])

    trans_err = np.linalg.norm(aligned_pos - gt_pos, axis=-1)
    rot_err_deg = rotation_angle_deg(aligned_R, gt_c2w[:, :3, :3])

    # Consecutive-frame Relative Pose Error (RPE)
    if len(pred_c2w) >= 2:
        aligned_c2w = np.tile(np.eye(4), (len(pred_c2w), 1, 1))
        aligned_c2w[:, :3, :3] = aligned_R
        aligned_c2w[:, :3, 3] = aligned_pos

        pred_rel = np.matmul(c2w_to_w2c(aligned_c2w[:-1]), aligned_c2w[1:])
        gt_rel = np.matmul(c2w_to_w2c(gt_c2w[:-1]), gt_c2w[1:])
        err_rel = np.matmul(c2w_to_w2c(gt_rel), pred_rel)
        rpe_trans = np.linalg.norm(err_rel[:, :3, 3], axis=-1)
        rpe_rot = rotation_angle_deg(err_rel[:, :3, :3], np.tile(np.eye(3), (len(err_rel), 1, 1)))
        rpe_trans_rmse = float(np.sqrt(np.mean(rpe_trans**2)))
        rpe_rot_rmse = float(np.sqrt(np.mean(rpe_rot**2)))
    else:
        rpe_trans_rmse = 0.0
        rpe_rot_rmse = 0.0

    return {
        "sim3_scale": float(s),
        "sim3_R": R_align,
        "sim3_t": t_align,
        "aligned_pos": aligned_pos,
        "ate_rmse_m": float(np.sqrt(np.mean(trans_err**2))),
        "ate_mean_m": float(np.mean(trans_err)),
        "ate_median_m": float(np.median(trans_err)),
        "ate_max_m": float(np.max(trans_err)),
        "rot_mean_deg": float(np.mean(rot_err_deg)),
        "rpe_trans_rmse_m": rpe_trans_rmse,
        "rpe_rot_rmse_deg": rpe_rot_rmse,
    }


def compute_pose_auc(
    pred_c2w: np.ndarray,
    gt_c2w: np.ndarray,
    thresholds: tuple[int, ...] = (5, 15, 30),
    max_pairs: int = 5000,
) -> dict:
    """Compute scale-invariant pairwise relative rotation & translation direction AUC (VGGT standard)."""
    pred_w2c = c2w_to_w2c(pred_c2w)
    gt_w2c = c2w_to_w2c(gt_c2w)
    N = len(pred_w2c)
    if N < 2:
        return {f"auc@{t}": 0.0 for t in thresholds}

    # Build all (i, j) pairs with i < j (subsample deterministically if huge)
    idx_i, idx_j = np.triu_indices(N, k=1)
    if len(idx_i) > max_pairs:
        sel = np.random.default_rng(0).choice(len(idx_i), max_pairs, replace=False)
        idx_i, idx_j = idx_i[sel], idx_j[sel]

    # Relative transform T_{i->j} = T_j @ inv(T_i) in w2c space
    pred_rel = np.matmul(pred_w2c[idx_j], pred_c2w[idx_i])
    gt_rel = np.matmul(gt_w2c[idx_j], gt_c2w[idx_i])

    # Rotation error in degrees
    r_err = rotation_angle_deg(pred_rel[:, :3, :3], gt_rel[:, :3, :3])

    # Translation direction angular error in degrees (scale-invariant)
    t_pred = pred_rel[:, :3, 3]
    t_gt = gt_rel[:, :3, 3]
    norm_pred = np.linalg.norm(t_pred, axis=-1, keepdims=True)
    norm_gt = np.linalg.norm(t_gt, axis=-1, keepdims=True)
    valid = (norm_gt[:, 0] > 1e-6) & (norm_pred[:, 0] > 1e-6)
    t_err = np.full(len(idx_i), 180.0, dtype=np.float64)
    if np.any(valid):
        cos_t = np.sum((t_pred[valid] / norm_pred[valid]) * (t_gt[valid] / norm_gt[valid]), axis=-1)
        cos_t = np.clip(cos_t, -1.0, 1.0)
        # Note: standard PoseDiffusion / VGGT evaluates signed translation direction
        t_err[valid] = np.degrees(np.arccos(cos_t))

    max_err = np.maximum(r_err, t_err)
    out = {
        "pair_rot_median_deg": float(np.median(r_err)),
        "pair_trans_median_deg": float(np.median(t_err)),
        "rra@15": float(np.mean(r_err < 15.0) * 100.0),
        "rta@15": float(np.mean(t_err < 15.0) * 100.0),
    }

    # Exact area under recall curve from 0 to threshold (1-degree bins + exact integration)
    sorted_err = np.sort(max_err)
    recall = np.arange(1, len(sorted_err) + 1) / len(sorted_err)
    for thr in thresholds:
        x = np.concatenate([[0.0], sorted_err[sorted_err < thr], [float(thr)]])
        y = np.concatenate([[0.0], recall[sorted_err < thr], [recall[sorted_err < thr][-1] if np.any(sorted_err < thr) else 0.0]])
        # Step-function integral (left Riemann sum on sorted errors)
        auc = float(np.sum(np.diff(x) * y[:-1]) / thr * 100.0)
        out[f"auc@{thr}"] = round(auc, 2)
    return out


def compute_geometry_metrics(
    pred_pts: np.ndarray,
    gt_pts: np.ndarray,
    sim3_s: float,
    sim3_R: np.ndarray,
    sim3_t: np.ndarray,
    max_points: int = 100000,
) -> dict:
    """Compute Accuracy (pred->gt), Completeness (gt->pred), and Chamfer distance in meters."""
    pred_pts = np.asarray(pred_pts, dtype=np.float64).reshape(-1, 3)
    gt_pts = np.asarray(gt_pts, dtype=np.float64).reshape(-1, 3)

    pred_pts = pred_pts[np.isfinite(pred_pts).all(axis=1)]
    gt_pts = gt_pts[np.isfinite(gt_pts).all(axis=1)]

    rng = np.random.default_rng(42)
    if len(pred_pts) > max_points:
        pred_pts = pred_pts[rng.choice(len(pred_pts), max_points, replace=False)]
    if len(gt_pts) > max_points:
        gt_pts = gt_pts[rng.choice(len(gt_pts), max_points, replace=False)]

    # Transform predicted point cloud into GT world frame using camera Sim(3)
    pred_aligned = sim3_s * (pred_pts @ sim3_R.T) + sim3_t

    tree_gt = cKDTree(gt_pts)
    tree_pred = cKDTree(pred_aligned)

    d_acc, _ = tree_gt.query(pred_aligned, k=1, workers=-1)
    d_comp, _ = tree_pred.query(gt_pts, k=1, workers=-1)

    acc_mean = float(np.mean(d_acc))
    comp_mean = float(np.mean(d_comp))
    return {
        "accuracy_mean_m": round(acc_mean, 5),
        "accuracy_median_m": round(float(np.median(d_acc)), 5),
        "completeness_mean_m": round(comp_mean, 5),
        "completeness_median_m": round(float(np.median(d_comp)), 5),
        "chamfer_mean_m": round(0.5 * (acc_mean + comp_mean), 5),
    }
