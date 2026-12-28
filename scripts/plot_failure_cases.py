#!/usr/bin/env python3
"""Generate publication-grade LinearVGGT failure-case visual analysis figure:
  report/figures/paper_fig_failure_cases.pdf

Row (a): Case 1 — Dynamic Foreground Edges (TUM Dynamic Walking, N=32)
  - Real RGB frame (Frame 16, walking pedestrian occluding static desk)
  - Real |D_LinearVGGT - D_VGGT| depth discrepancy heatmap (Purples, cm)
  - Quantitative Acc / Comp / CD / ATE breakdown (static parity vs dynamic edge Acc)

Row (b): Case 2 — Long-Horizon Strict Pose Capacity (TUM Long Office, N=200)
  - Real 200-view closed-loop keyframes (2x2 mosaic across the 360-deg loop)
  - Controlled AUC@5 attribution (VGGT Dense vs Bi-Delta+8L Dense vs Bi-Delta+8L Sparse)
  - Multi-threshold pose profile (AUC@5 / @15 / @30) + 3D CD parity callout
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
OUT_PDF = REPO / "report" / "figures" / "paper_fig_failure_cases.pdf"
WALK_NPZ = REPO / "outputs" / "eval_v3" / "bad_case_tum_walk_vis.npz"
BASE_JSON = REPO / "outputs" / "eval_v3" / "baseline_vggt_a800_7scenes.json"
OURS_JSON = REPO / "outputs" / "eval_v3" / "eval_runB_k528_tritonv4_q128.json"
DENSE8_JSON = REPO / "outputs" / "eval_v3" / "eval_runB_dense8.json"
OFFICE_RGB = REPO / "data" / "eval_compact" / "tum" / "rgbd_dataset_freiburg3_long_office_household" / "rgb"

# Paper Swiss-Editorial Monochrome Rose-Plum / Deep-Plum / Slate Palette
INK = "#1E1E24"
MID = "#52525E"
MUTE = "#7A7A86"
RULE = "#D8D6E0"
GRID = "#ECEBF2"
PLUM = "#5E3A6E"
PLUM_DARK = "#3F1E4F"
ROSE_PLUM = "#9E416C"
LAV_FILL = "#EDE6F2"
SLATE_BAR = "#C4C0CF"


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(MID)
    ax.spines["bottom"].set_color(MID)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(colors=MID, labelsize=8.5, length=3)
    ax.set_axisbelow(True)


def main() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Noto Sans", "Arial"],
        "axes.edgecolor": MID,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # Load verified experimental data
    walk = np.load(WALK_NPZ, allow_pickle=True)
    vd = walk["vggt_depth"].astype(np.float32)
    od = walk["ours_depth"].astype(np.float32)
    w_paths = walk["img_paths"]

    base = json.loads(BASE_JSON.read_text())
    ours = json.loads(OURS_JSON.read_text())
    dense8 = json.loads(DENSE8_JSON.read_text())

    w_base = base["fail2_walk_s5_n32"]
    w_ours = ours["fail2_walk_s5_n32"]
    o_base = base["office_s2_n200"]
    o_ours = ours["office_s2_n200"]
    o_d8 = dense8["office_s2_n200"]

    fig = plt.figure(figsize=(11.6, 6.45), dpi=300, facecolor="white")
    outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.0, 1.0], hspace=0.54,
        left=0.03, right=0.985, top=0.905, bottom=0.07,
    )

    # ══════════════════════════════════════════════════════════════════════════
    # ROW (a): Dynamic Foreground Edges — TUM Dynamic Walking (N=32)
    # ══════════════════════════════════════════════════════════════════════════
    gs_a = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=outer[0], width_ratios=[1.00, 1.12, 1.38], wspace=0.28
    )

    # (a1) Real RGB Frame 16
    fi = 16
    rgb_im = np.asarray(Image.open(str(w_paths[fi])).convert("RGB").resize((518, 392), Image.Resampling.BICUBIC))
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a1.imshow(rgb_im)
    ax_a1.set_xticks([])
    ax_a1.set_yticks([])
    for sp in ax_a1.spines.values():
        sp.set_edgecolor(RULE)
        sp.set_linewidth(1.0)
    ax_a1.set_title("(a1) Input RGB (Frame 16 · Moving Human)", fontsize=9.0, fontweight="bold", color=INK, pad=6, loc="left")
    ax_a1.text(
        14, 372, "Moving human (left) | Static desk (center)",
        fontsize=7.1, color="white", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#1E1E24", alpha=0.74, edgecolor="none"),
    )

    # (a2) Real |D_Ours - D_VGGT| Depth Discrepancy Heatmap (cm)
    diff_cm = np.abs(od[fi] - vd[fi]) * 100.0
    ax_a2 = fig.add_subplot(gs_a[1])
    im_diff = ax_a2.imshow(diff_cm, cmap="Purples", vmin=0.0, vmax=35.0)
    ax_a2.set_xticks([])
    ax_a2.set_yticks([])
    for sp in ax_a2.spines.values():
        sp.set_edgecolor(PLUM)
        sp.set_linewidth(1.0)
    ax_a2.set_title("(a2) Depth Discrepancy |LinearVGGT − VGGT|", fontsize=9.0, fontweight="bold", color=INK, pad=6, loc="left")

    # Clean annotations highlighting moving silhouette vs static desk
    ax_a2.annotate(
        "Moving edge\n& disocclusion",
        xy=(118, 92), xytext=(222, 138),
        fontsize=7.5, fontweight="bold", color=PLUM_DARK,
        arrowprops=dict(arrowstyle="->", color=PLUM_DARK, lw=1.1, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=PLUM, lw=0.8, alpha=0.92),
    )
    ax_a2.text(
        265, 295, "Static desk\n(< 2 cm diff)",
        ha="center", va="center", fontsize=7.5, fontweight="bold", color=MID,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=RULE, lw=0.8, alpha=0.9),
    )
    cbar = fig.colorbar(im_diff, ax=ax_a2, fraction=0.044, pad=0.025)
    cbar.ax.tick_params(labelsize=7.5, colors=MID)
    cbar.ax.set_xlabel("cm", fontsize=7.6, color=MID, labelpad=3)
    cbar.outline.set_edgecolor(RULE)

    # (a3) Quantitative Metric Breakdown on TUM Dynamic Walking
    ax_a3 = fig.add_subplot(gs_a[2])
    style_ax(ax_a3)
    metrics_a = ["Camera\nATE (cm)", "3D Comp\n(cm)", "3D Acc\n(cm)", "Overall\nCD (cm)"]
    vals_vggt_a = [w_base["ate_cm"], w_base["comp_cm"], w_base["acc_cm"], w_base["cd_cm"]]
    vals_ours_a = [w_ours["ate_cm"], w_ours["comp_cm"], w_ours["acc_cm"], w_ours["cd_cm"]]
    x = np.arange(len(metrics_a))
    w = 0.34
    ax_a3.bar(x - w / 2, vals_vggt_a, w, facecolor="white", edgecolor=INK, linewidth=1.15, label="VGGT-1B (Dense)")
    ax_a3.bar(x + w / 2, vals_ours_a, w, facecolor=PLUM, edgecolor=PLUM_DARK, linewidth=0.9, label="LinearVGGT (K=528)")
    ax_a3.yaxis.grid(True, linestyle="--", linewidth=0.6, color=GRID)
    ax_a3.set_xticks(x)
    ax_a3.set_xticklabels(metrics_a, fontsize=8.3, color=INK)
    ax_a3.set_ylim(0, 32.5)
    ax_a3.set_ylabel("Error (cm ↓)", fontsize=8.5, color=MID)
    ax_a3.set_title("(a3) Pose & 3D Breakdown (AUC@30: 90.40% vs 90.37%)", fontsize=8.8, fontweight="bold", color=INK, pad=6, loc="left")

    deltas_a = ["parity", "+0.20", "+5.42", "+2.82"]
    for i in range(len(x)):
        ax_a3.text(x[i] - w / 2, vals_vggt_a[i] + 0.55, f"{vals_vggt_a[i]:.2f}", ha="center", va="bottom", fontsize=7.4, color=MID)
        ax_a3.text(x[i] + w / 2, vals_ours_a[i] + 0.55, f"{vals_ours_a[i]:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PLUM_DARK)
        top_y = max(vals_vggt_a[i], vals_ours_a[i]) + 3.2
        is_bad = i >= 2
        ax_a3.text(
            x[i], top_y, deltas_a[i], ha="center", va="bottom", fontsize=7.3,
            fontweight="bold" if is_bad else "normal",
            color=ROSE_PLUM if is_bad else MID,
            bbox=dict(boxstyle="round,pad=0.18", facecolor=LAV_FILL if is_bad else "#F7F7FA", edgecolor=ROSE_PLUM if is_bad else RULE, lw=0.7),
        )
    ax_a3.legend(frameon=False, fontsize=7.6, loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.01))

    # Row (a) section banner
    fig.text(
        0.03, 0.962,
        "Case 1 · Dynamic Foreground Edges (TUM Walking, N = 32): static pose & completeness hold parity; error localizes on unseen moving boundaries",
        fontsize=9.5, fontweight="bold", color=PLUM_DARK,
    )

    # ══════════════════════════════════════════════════════════════════════════
    # ROW (b): Long-Horizon Strict Pose Capacity — TUM Long Office (N=200)
    # ══════════════════════════════════════════════════════════════════════════
    gs_b = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=outer[1], width_ratios=[1.00, 1.12, 1.38], wspace=0.28
    )

    # (b1) 2x2 mosaic of 4 real frames spanning the 200-view office loop
    office_files = sorted(OFFICE_RGB.glob("*.png"))[::2][:200]
    pick_idx = [0, 66, 132, 198]
    tiles = [np.asarray(Image.open(office_files[k]).convert("RGB").resize((256, 192), Image.Resampling.BICUBIC)) for k in pick_idx]
    pad_px = 4
    H_t, W_t, _ = tiles[0].shape
    mosaic = np.full((2 * H_t + pad_px, 2 * W_t + pad_px, 3), 255, dtype=np.uint8)
    mosaic[:H_t, :W_t] = tiles[0]
    mosaic[:H_t, W_t + pad_px:] = tiles[1]
    mosaic[H_t + pad_px:, :W_t] = tiles[2]
    mosaic[H_t + pad_px:, W_t + pad_px:] = tiles[3]

    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b1.imshow(mosaic)
    ax_b1.set_xticks([])
    ax_b1.set_yticks([])
    for sp in ax_b1.spines.values():
        sp.set_edgecolor(RULE)
        sp.set_linewidth(1.0)
    ax_b1.set_title("(b1) 200-View Closed Loop (208K Tokens)", fontsize=9.2, fontweight="bold", color=INK, pad=6, loc="left")
    for (tx, ty, lbl) in [(10, 26, "v=0"), (W_t + pad_px + 10, 26, "v=66"), (10, H_t + pad_px + 26, "v=132"), (W_t + pad_px + 10, H_t + pad_px + 26, "v=198")]:
        ax_b1.text(
            tx, ty, lbl, fontsize=7.2, color="white", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#1E1E24", alpha=0.72, edgecolor="none"),
        )

    # (b2) Controlled AUC@5 Attribution (isolating 16L state width vs 8L sparse routing)
    ax_b2 = fig.add_subplot(gs_b[1])
    style_ax(ax_b2)
    labels_b2 = ["VGGT-1B\n(24L Dense)", "Bi-Delta +\n8L Dense", "Bi-Delta +\n8L Sparse"]
    vals_b2 = [o_base["auc5"], o_d8["auc5"], o_ours["auc5"]]
    xb2 = np.arange(3)
    colors_b2 = ["white", SLATE_BAR, PLUM]
    edges_b2 = [INK, MID, PLUM_DARK]
    ax_b2.bar(xb2, vals_b2, width=0.52, color=colors_b2, edgecolor=edges_b2, linewidth=1.15)
    ax_b2.yaxis.grid(True, linestyle="--", linewidth=0.6, color=GRID)
    ax_b2.set_xticks(xb2)
    ax_b2.set_xticklabels(labels_b2, fontsize=8.2, color=INK)
    ax_b2.set_ylim(58, 75.5)
    ax_b2.set_ylabel("Strict Pose AUC@5 (% ↑)", fontsize=8.5, color=MID)
    ax_b2.set_title("(b2) Controlled Ablation: Gap Sits in 16L State", fontsize=9.0, fontweight="bold", color=INK, pad=6, loc="left")

    for i, v in enumerate(vals_b2):
        ax_b2.text(xb2[i], v + 0.35, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=PLUM_DARK if i == 2 else INK)

    # Attribution bracket arrows
    ax_b2.annotate(
        "−2.68 pp\n(16L Df=256)",
        xy=(1.0, 68.7), xytext=(0.45, 72.3),
        ha="center", fontsize=7.3, fontweight="bold", color=ROSE_PLUM,
        arrowprops=dict(arrowstyle="->", color=ROSE_PLUM, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.18", facecolor=LAV_FILL, edgecolor=ROSE_PLUM, lw=0.7),
    )
    ax_b2.annotate(
        "+0.12 pp\n(8L Sparse)",
        xy=(2.0, 68.8), xytext=(1.82, 72.4),
        ha="center", fontsize=7.3, fontweight="bold", color=PLUM_DARK,
        arrowprops=dict(arrowstyle="->", color=PLUM_DARK, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=PLUM, lw=0.7),
    )

    # (b3) Multi-Threshold Pose Accuracy & 3D CD Comparison on Long Office 200f
    ax_b3 = fig.add_subplot(gs_b[2])
    style_ax(ax_b3)
    thresh_lbl = ["AUC@5\n(< 5° strict)", "AUC@15\n(< 15°)", "AUC@30\n(< 30° loop)"]
    v_thr = [o_base["auc5"], o_base["auc15"], o_base["auc30"]]
    o_thr = [o_ours["auc5"], o_ours["auc15"], o_ours["auc30"]]
    x3 = np.arange(3)
    ax_b3.bar(x3 - w / 2, v_thr, w, facecolor="white", edgecolor=INK, linewidth=1.15, label="VGGT-1B (Dense)")
    ax_b3.bar(x3 + w / 2, o_thr, w, facecolor=PLUM, edgecolor=PLUM_DARK, linewidth=0.9, label="LinearVGGT (K=528)")
    ax_b3.yaxis.grid(True, linestyle="--", linewidth=0.6, color=GRID)
    ax_b3.set_xticks(x3)
    ax_b3.set_xticklabels(thresh_lbl, fontsize=8.3, color=INK)
    ax_b3.set_ylim(55, 114)
    ax_b3.set_ylabel("Pose Accuracy (% ↑)", fontsize=8.5, color=MID)
    ax_b3.set_title("(b3) Multi-Threshold Decay & 3D Geometry Check", fontsize=8.8, fontweight="bold", color=INK, pad=6, loc="left")

    for i in range(3):
        delta = o_thr[i] - v_thr[i]
        ax_b3.text(x3[i] - w / 2, v_thr[i] + 0.7, f"{v_thr[i]:.2f}", ha="center", va="bottom", fontsize=7.4, color=MID)
        ax_b3.text(x3[i] + w / 2, o_thr[i] + 0.7, f"{o_thr[i]:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PLUM_DARK)
        ax_b3.text(
            x3[i], max(v_thr[i], o_thr[i]) + 4.8, f"{delta:+.2f} pp",
            ha="center", va="bottom", fontsize=7.3,
            fontweight="bold" if i == 0 else "normal",
            color=ROSE_PLUM if i == 0 else MID,
            bbox=dict(boxstyle="round,pad=0.18", facecolor=LAV_FILL if i == 0 else "#F7F7FA", edgecolor=ROSE_PLUM if i == 0 else RULE, lw=0.7),
        )
    # Clean geometry check badge placed cleanly in empty top-left white space above AUC@5
    ax_b3.text(
        0.02, 0.87,
        f"3D CD: {o_ours['cd_cm']:.2f} vs {o_base['cd_cm']:.2f} cm\n"
        f"ATE: {o_ours['ate_cm']:.2f} vs {o_base['ate_cm']:.2f} cm (3.65×)",
        transform=ax_b3.transAxes, ha="left", va="top", fontsize=6.9, color=PLUM_DARK,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=LAV_FILL, edgecolor=PLUM, lw=0.75),
    )
    ax_b3.legend(frameon=False, fontsize=7.6, loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.01))

    # Row (b) section banner
    fig.text(
        0.03, 0.458,
        "Case 2 · Long-Horizon Strict Pose Ceiling (TUM Long Office, N = 200): 8L sparse is lossless (+0.12 pp); −2.56 pp sits in 16L state width Df = 256",
        fontsize=9.5, fontweight="bold", color=PLUM_DARK,
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    print(f"Saved {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
