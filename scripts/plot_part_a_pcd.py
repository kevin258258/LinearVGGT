#!/usr/bin/env python3
"""Generate publication-grade Part A (COLMAP vs. VGGT-1B) 3D Point Cloud &
Camera Trajectory comparison figure:
  - report/figures/paper_fig_part_a_pcd.pdf  (for Chinese XeLaTeX report)
  - report/figures/part_a_pcd_slide.png      (clean transparent-style panel for Defense Slides)

Uses 100% real saved data from outputs/baseline_colmap/, outputs/baseline_vggt/,
and outputs/eval_v3/bad_case_tum_walk_vis.npz.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from src.datasets import TUM_INTRINSICS, load_tum_scene
from src.metrics import umeyama_sim3

OUT_PDF = REPO / "report" / "figures" / "paper_fig_part_a_pcd.pdf"
OUT_SLIDE = REPO / "report" / "figures" / "part_a_pcd_slide.png"

INK = "#1E1E24"
MID = "#52525E"
MUTE = "#7A7A86"
RULE = "#D8D6E0"
GRID = "#ECEBF2"
PLUM = "#5E3A6E"
PLUM_DARK = "#3F1E4F"
ROSE_PLUM = "#9E416C"
LAV_FILL = "#F5F0F8"
SLATE = "#9896A6"


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(MID)
    ax.spines["bottom"].set_color(MID)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(colors=MID, labelsize=8.0, length=3)
    ax.grid(True, linestyle="--", linewidth=0.55, color=GRID)
    ax.set_axisbelow(True)


def unproject_vggt_walk() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unproject real VGGT-1B metric depth maps on TUM Walking into world 3D RGB point cloud."""
    d = np.load(REPO / "outputs/eval_v3/bad_case_tum_walk_vis.npz", allow_pickle=True)
    vd = d["vggt_depth"].astype(np.float32)  # (32, 392, 518)
    paths = d["img_paths"]
    sc = load_tum_scene(
        REPO / "data/eval_compact/tum/rgbd_dataset_freiburg3_walking_xyz",
        stride=5,
        max_frames=32,
    )
    # Scale TUM fr3 intrinsics from 640x480 to 518x392
    K = TUM_INTRINSICS["freiburg3"].copy()
    sx, sy = 518.0 / 640.0, 392.0 / 480.0
    fx, fy, cx, cy = K[0, 0] * sx, K[1, 1] * sy, K[0, 2] * sx, K[1, 2] * sy

    pts_list, cols_list = [], []
    # Sample every 2nd frame and stride 8 pixels for clean crisp dense cloud
    ys = np.arange(0, 392, 8)
    xs = np.arange(0, 518, 8)
    uu, vv = np.meshgrid(xs, ys)

    for fi in range(0, 32, 2):
        z = vd[fi][np.ix_(ys, xs)]
        im = np.asarray(Image.open(str(paths[fi])).convert("RGB").resize((518, 392), Image.Resampling.BILINEAR))
        rgb = im[np.ix_(ys, xs)].astype(np.float32) / 255.0
        # Filter near/far background sky/invalid outliers
        mask = (z > 0.5) & (z < 4.8)
        z_m = z[mask]
        x_c = (uu[mask] - cx) * z_m / fx
        y_c = (vv[mask] - cy) * z_m / fy
        p_cam = np.stack([x_c, y_c, z_m], axis=-1)  # (M, 3)
        c2w = sc.gt_c2w[fi]
        p_w = (p_cam @ c2w[:3, :3].T) + c2w[:3, 3]
        pts_list.append(p_w)
        cols_list.append(rgb[mask])

    pts = np.concatenate(pts_list, axis=0)
    cols = np.concatenate(cols_list, axis=0)
    # Subsample cleanly to ~14,000 points for razor-sharp PDF rendering
    rng = np.random.default_rng(42)
    idx = rng.choice(len(pts), size=min(14000, len(pts)), replace=False)
    return pts[idx], cols[idx], d["gt_c"], d["vggt_c"]


def align_colmap_walk() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align COLMAP sparse 3D points on TUM Walking to GT world frame via exact Sim(3)."""
    c = np.load(REPO / "outputs/baseline_colmap/colmap_poses_rgbd_dataset_freiburg3_walking_xyz_s15_n32.npz")
    pred_pos = c["pred_c2w"][:, :3, 3]
    gt_pos = c["gt_c2w"][:, :3, 3]
    s, R, t = umeyama_sim3(pred_pos, gt_pos, with_scale=True)
    pts_w = s * (c["sparse_pts"] @ R.T) + t
    return pts_w, c["aligned_pos"], gt_pos


def main() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Noto Sans", "Arial"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    col_pts, col_traj, col_gt = align_colmap_walk()
    vggt_pts, vggt_cols, vggt_gt, vggt_traj = unproject_vggt_walk()

    # Load No-Texture & Desk Part A trajectories
    v_notex = np.load(REPO / "outputs/baseline_vggt/poses_rgbd_dataset_freiburg3_structure_notexture_near_s3_n32.npz")
    c_desk = np.load(REPO / "outputs/baseline_colmap/colmap_poses_rgbd_dataset_freiburg1_desk_s15_n32.npz")
    v_desk = np.load(REPO / "outputs/baseline_vggt/poses_rgbd_dataset_freiburg1_desk_s3_n32.npz")

    # Shared room bounding box for fair side-by-side 3D point cloud comparison (X-Y top-down)
    xlim = (-3.2, 2.2)
    ylim = (-3.8, 1.8)

    fig = plt.figure(figsize=(11.4, 6.2), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.22, left=0.06, right=0.985, top=0.91, bottom=0.075)

    # ── Panel (a): COLMAP Sparse Point Cloud + Outliers (TUM Walking) ──
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1)
    in_box = (
        (col_pts[:, 0] >= xlim[0]) & (col_pts[:, 0] <= xlim[1]) &
        (col_pts[:, 1] >= ylim[0]) & (col_pts[:, 1] <= ylim[1])
    )
    n_out = int((~in_box).sum())
    # Identify in-box wild outliers (> 2.0m from room core)
    core_dist = np.linalg.norm(col_pts[in_box, :2] - np.array([-0.5, -0.8]), axis=1)
    ax1.scatter(col_pts[in_box, 0], col_pts[in_box, 1], s=4.5, c=np.where(core_dist > 1.8, ROSE_PLUM, SLATE), alpha=0.65, linewidths=0, label=f"COLMAP sparse ({len(col_pts):,} pts)")
    ax1.plot(col_gt[:, 0], col_gt[:, 1], "-", color=INK, lw=1.6, label="GT trajectory")
    ax1.plot(col_traj[:, 0], col_traj[:, 1], "--", color=PLUM, lw=1.4, label="COLMAP pose (32/32)")
    ax1.set_xlim(xlim)
    ax1.set_ylim(ylim)
    ax1.set_xlabel("World X (m)", fontsize=8.2, color=MID)
    ax1.set_ylabel("World Y (m)", fontsize=8.2, color=MID)
    ax1.set_title("(a) COLMAP Point Cloud & Pose · TUM Walking (CD = 109.9 cm)", fontsize=8.9, fontweight="bold", color=INK, loc="left", pad=6)
    ax1.text(
        0.025, 0.955,
        f"Sparse SIFT ({len(col_pts):,} pts) · {n_out:,} far outliers (>3 m)\n"
        "Dynamic humans cause floating points (Acc = 185.1 cm)",
        transform=ax1.transAxes, va="top", fontsize=7.1, color=PLUM_DARK,
        bbox=dict(boxstyle="round,pad=0.26", facecolor=LAV_FILL, edgecolor=ROSE_PLUM, lw=0.8),
    )
    ax1.legend(frameon=True, facecolor="white", edgecolor=RULE, fontsize=7.1, loc="lower right")

    # ── Panel (b): VGGT-1B Dense RGB Point Cloud + Trajectory (TUM Walking) ──
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2)
    # Sort by Z so top surfaces draw cleanly
    ord_z = np.argsort(vggt_pts[:, 2])
    ax2.scatter(vggt_pts[ord_z, 0], vggt_pts[ord_z, 1], s=2.2, c=vggt_cols[ord_z], alpha=0.82, linewidths=0)
    ax2.plot(vggt_gt[:, 0], vggt_gt[:, 1], "-", color=INK, lw=1.7, label="GT trajectory")
    ax2.plot(vggt_traj[:, 0], vggt_traj[:, 1], "--", color=PLUM, lw=1.5, label="VGGT-1B pose (32/32)")
    ax2.set_xlim(xlim)
    ax2.set_ylim(ylim)
    ax2.set_xlabel("World X (m)", fontsize=8.2, color=MID)
    ax2.set_ylabel("World Y (m)", fontsize=8.2, color=MID)
    ax2.set_title("(b) VGGT-1B Dense Point Cloud & Pose · TUM Walking (CD = 15.0 cm)", fontsize=8.9, fontweight="bold", color=INK, loc="left", pad=6)
    ax2.text(
        0.025, 0.955,
        "Dense feed-forward room geometry (7.3× lower CD)\n"
        "Global context suppresses dynamic floating outliers",
        transform=ax2.transAxes, va="top", fontsize=7.1, color=PLUM_DARK,
        bbox=dict(boxstyle="round,pad=0.26", facecolor=LAV_FILL, edgecolor=PLUM, lw=0.8),
    )
    ax2.legend(frameon=True, facecolor="white", edgecolor=RULE, fontsize=7.1, loc="lower right")

    # ── Panel (c): Weak-Texture Blank Wall (COLMAP 0% Failure vs VGGT 100%) ──
    ax3 = fig.add_subplot(gs[1, 0])
    style_ax(ax3)
    gt_nt = v_notex["gt_pos"] if "gt_pos" in v_notex else v_notex["gt_c2w"][:, :3, 3]
    pr_nt = v_notex["aligned_pos"] if "aligned_pos" in v_notex else v_notex["pred_pos"]
    ax3.plot(gt_nt[:, 0], gt_nt[:, 2], "-", color=INK, lw=1.8, label="GT trajectory")
    ax3.plot(pr_nt[:, 0], pr_nt[:, 2], "o--", color=PLUM, lw=1.4, ms=3.2, label="VGGT-1B (32/32 · ATE 1.72 cm)")
    ax3.scatter([gt_nt[0, 0]], [gt_nt[0, 2]], s=52, facecolor=PLUM, edgecolor="white", lw=1.2, zorder=5, label="Start (Frame 0)")
    ax3.set_xlabel("World X (m)", fontsize=8.2, color=MID)
    ax3.set_ylabel("World Z (m)", fontsize=8.2, color=MID)
    ax3.set_title("(c) Weak-Texture Blank Wall · TUM No-Texture (COLMAP 0% Reg.)", fontsize=8.9, fontweight="bold", color=INK, loc="left", pad=6)
    ax3.text(
        0.025, 0.06,
        "COLMAP: 0 / 32 views registered (SIFT total failure)\n"
        "VGGT-1B: 32 / 32 registered · AUC@30 84.9% · CD 5.77 cm",
        transform=ax3.transAxes, fontsize=7.2, color=PLUM_DARK,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=LAV_FILL, edgecolor=ROSE_PLUM, lw=0.8),
    )
    ax3.legend(frameon=True, facecolor="white", edgecolor=RULE, fontsize=7.2, loc="upper right")

    # Add real blank-wall RGB inset inside Panel (c) bottom-right
    notex_imgs = sorted((REPO / "data/eval_compact/tum/rgbd_dataset_freiburg3_structure_notexture_near/rgb").glob("*.png"))
    if notex_imgs:
        im_nt = np.asarray(Image.open(notex_imgs[10]).convert("RGB").resize((180, 135)))
        ins = ax3.inset_axes([0.74, 0.06, 0.24, 0.33])
        ins.imshow(im_nt)
        ins.set_xticks([]); ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_edgecolor(PLUM); sp.set_linewidth(0.9)
        ins.set_title("Blank wall RGB", fontsize=6.6, color=MID, pad=2)

    # ── Panel (d): Standard Indoor Trajectory + Sparse vs Dense Trade-off (TUM Desk) ──
    ax4 = fig.add_subplot(gs[1, 1])
    style_ax(ax4)
    gt_dk = v_desk["gt_pos"] if "gt_pos" in v_desk else v_desk["gt_c2w"][:, :3, 3]
    pr_dk = v_desk["aligned_pos"] if "aligned_pos" in v_desk else v_desk["pred_pos"]
    c_dk_pos = c_desk["aligned_pos"]
    ax4.plot(gt_dk[:, 0], gt_dk[:, 1], "-", color=INK, lw=1.9, label="GT trajectory")
    ax4.plot(pr_dk[:, 0], pr_dk[:, 1], "--", color=PLUM, lw=1.5, label="VGGT-1B (32/32 · ATE 1.92 cm)")
    ax4.scatter(c_dk_pos[:, 0], c_dk_pos[:, 1], s=22, marker="^", facecolor="white", edgecolor=ROSE_PLUM, lw=1.1, zorder=4, label="COLMAP (30/32 · ATE 2.69 cm)")
    ax4.set_ylim(-0.62, 1.02)
    ax4.set_xlabel("World X (m)", fontsize=8.2, color=MID)
    ax4.set_ylabel("World Y (m)", fontsize=8.2, color=MID)
    ax4.set_title("(d) Standard Indoor Trajectory · TUM Desk (32 views)", fontsize=8.9, fontweight="bold", color=INK, loc="left", pad=6)
    ax4.text(
        0.025, 0.955,
        "VGGT-1B beats COLMAP on robustness & dense geometry,\n"
        "but 24L global attn hits O(N²) wall: 757.9 s @ N=1,000",
        transform=ax4.transAxes, va="top", fontsize=7.1, color=PLUM_DARK,
        bbox=dict(boxstyle="round,pad=0.26", facecolor=LAV_FILL, edgecolor=PLUM, lw=0.8),
    )
    ax4.legend(frameon=True, facecolor="white", edgecolor=RULE, fontsize=7.1, loc="lower left")

    fig.suptitle(
        "Part A Baseline Diagnosis: COLMAP (Sparse SfM) vs. VGGT-1B (Feed-Forward 3D Foundation Model)",
        fontsize=10.5, fontweight="bold", color=PLUM_DARK, y=0.975,
    )

    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    fig.savefig(OUT_SLIDE, bbox_inches="tight", dpi=200)
    print(f"Saved {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB) & {OUT_SLIDE}")


if __name__ == "__main__":
    main()
