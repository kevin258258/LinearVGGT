#!/usr/bin/env python3
"""Generate unified OPSD / Edward Tufte-style vector PDF data figures for the paper.

Visual design 1:1 unified with editorial_fig_*.pdf (arXiv:2609.20612 OPSD palette):
  - Pure open white canvas (#FFFFFF), hairline 0.65pt axes, zero boxed legends
  - Monochromatic luxury rose-plum ramp (#DFACC1 -> #9E416C -> #521E5A)
    + warm charcoal ink (#221E20) + subtle slate-indigo (#2F4B68)
  - Tufte filled-vs-hollow encodings distinguishing baselines from our methods

Reads verified JSON metrics from outputs/rank_analysis/ and outputs/eval_v3/ and
emits pure vector PDFs in report/figures/:
  1) paper_fig_7scenes.pdf   — All 7 zero-shot benchmarks (AUC@30 & Chamfer)
  2) paper_fig_scaling.pdf   — N=32..1,000 scaling, Amdahl breakdown & N=400 progression
  3) paper_fig_ablation.pdf  — Stage-1 attention transfer lollipop ablation & Pareto frontier
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

REPO = Path(__file__).resolve().parent.parent
EVAL_V3 = REPO / "outputs" / "eval_v3"
FIG_DIR = REPO / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Exact OPSD (arXiv:2609.20612) Unified Editorial Palette
INK = "#221E20"
INK_SUB = "#5C5458"
INK_MUTE = "#8A8286"
STONE = "#E6E1E4"
STONE_DARK = "#B5AEB1"
GRID = "#EFEBED"

PLUM_2 = "#DFACC1"
PLUM_3 = "#C67B9C"
PLUM_4 = "#9E416C"   # Primary signature rose-plum
PLUM_5 = "#792C59"
PLUM_6 = "#521E5A"   # Deep aubergine
BLUSH = "#FAF2F5"    # Whisper translucent fill

SLATE_DARK = "#2F4B68"
SLATE_MID = "#5E7C99"
SLATE_LIGHT = "#9CB0C4"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Noto Serif", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "cm",
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelsize": 8.8,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK_SUB,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK_SUB,
        "ytick.color": INK_SUB,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.frameon": False,
        "legend.fontsize": 7.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
    })


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_7scenes() -> Path:
    base_tum = load_json(EVAL_V3 / "baseline_vggt_a800_7scenes.json")
    k528_tum = load_json(EVAL_V3 / "eval_runB_k528_tritonv4_q128.json")
    k400_tum = load_json(EVAL_V3 / "eval_runB_k400.json")
    nrgbd = load_json(EVAL_V3 / "eval_nrgbd_9scenes.json")
    s7k = load_json(EVAL_V3 / "eval_7scenes6_kitti5.json")
    rep_ox = load_json(EVAL_V3 / "eval_replica_oxford.json")
    sintel = load_json(EVAL_V3 / "eval_sintel_14scenes.json")
    dtu = load_json(EVAL_V3 / "eval_dtu_22scans.json")

    tum_keys = [k for k in base_tum if k != "heads_s6_n32"]
    def _mean(d, keys, m):
        return round(float(np.mean([d[k][m] for k in keys])), 2)

    # Panel (a): Pose AUC@30 across ALL 8 official benchmarks (81 zero-shot setups total)
    auc_groups = [
        ("TUM\n(6)",        _mean(base_tum, tum_keys, "auc30"), _mean(k528_tum, tum_keys, "auc30"), _mean(k400_tum, tum_keys, "auc30")),
        ("7-Sc.\n(6)",      s7k["vggt_1b"]["7scenes_6"]["mean"]["auc30"], s7k["ours_k528"]["7scenes_6"]["mean"]["auc30"], s7k["ours_k400"]["7scenes_6"]["mean"]["auc30"]),
        ("NRGBD\n(9)",      nrgbd["vggt_1b"]["nrgbd_9"]["mean"]["auc30"], nrgbd["ours_k528"]["nrgbd_9"]["mean"]["auc30"], nrgbd["ours_k400"]["nrgbd_9"]["mean"]["auc30"]),
        ("Replica\n(8)",    rep_ox["vggt_1b"]["replica_8"]["mean"]["auc30"], rep_ox["ours_k528"]["replica_8"]["mean"]["auc30"], rep_ox["ours_k400"]["replica_8"]["mean"]["auc30"]),
        ("DTU\n(22)",       dtu["vggt_1b"]["dtu_22"]["mean"]["auc30"], dtu["ours_k528"]["dtu_22"]["mean"]["auc30"], dtu["ours_k400"]["dtu_22"]["mean"]["auc30"]),
        ("Sintel\n(14)",    sintel["vggt_1b"]["sintel_14"]["mean"]["auc30"], sintel["ours_k528"]["sintel_14"]["mean"]["auc30"], sintel["ours_k400"]["sintel_14"]["mean"]["auc30"]),
        ("KITTI\n(100f)",   s7k["vggt_1b"]["kitti_n100"]["mean"]["auc30"], s7k["ours_k528"]["kitti_n100"]["mean"]["auc30"], s7k["ours_k400"]["kitti_n100"]["mean"]["auc30"]),
        ("Oxford\n(64f)",   rep_ox["vggt_1b"]["oxford_n64"]["mean"]["auc30"], rep_ox["ours_k528"]["oxford_n64"]["mean"]["auc30"], rep_ox["ours_k400"]["oxford_n64"]["mean"]["auc30"]),
    ]

    # Panel (b): Dense 3D Geometry Chamfer Distance across ALL 6 geometry benchmarks
    # Split cleanly by native physical unit: Indoor rooms (cm), Object MVS DTU (mm), Dynamic Sintel (m)
    cd_indoor = [
        ("TUM\n(6)",      _mean(base_tum, tum_keys, "cd_cm"), _mean(k528_tum, tum_keys, "cd_cm"), _mean(k400_tum, tum_keys, "cd_cm")),
        ("7-Sc.\n(6)",    s7k["vggt_1b"]["7scenes_6"]["mean"]["cd_cm"], s7k["ours_k528"]["7scenes_6"]["mean"]["cd_cm"], s7k["ours_k400"]["7scenes_6"]["mean"]["cd_cm"]),
        ("NRGBD\n(9)",    nrgbd["vggt_1b"]["nrgbd_9"]["mean"]["cd_cm"], nrgbd["ours_k528"]["nrgbd_9"]["mean"]["cd_cm"], nrgbd["ours_k400"]["nrgbd_9"]["mean"]["cd_cm"]),
        ("Replica\n(8)",  rep_ox["vggt_1b"]["replica_8"]["mean"]["cd_cm"], rep_ox["ours_k528"]["replica_8"]["mean"]["cd_cm"], rep_ox["ours_k400"]["replica_8"]["mean"]["cd_cm"]),
    ]
    cd_dtu_mm = (
        dtu["vggt_1b"]["dtu_22"]["mean"]["cd_cm"] * 10.0,
        dtu["ours_k528"]["dtu_22"]["mean"]["cd_cm"] * 10.0,
        dtu["ours_k400"]["dtu_22"]["mean"]["cd_cm"] * 10.0,
    )
    cd_sintel_m = (
        sintel["vggt_1b"]["sintel_14"]["mean"]["cd_cm"] / 100.0,
        sintel["ours_k528"]["sintel_14"]["mean"]["cd_cm"] / 100.0,
        sintel["ours_k400"]["sintel_14"]["mean"]["cd_cm"] / 100.0,
    )

    fig = plt.figure(figsize=(11.4, 3.45))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.16, 1.08], wspace=0.20)

    # ── Panel (a): All 8 Official Benchmarks Pose AUC@30 ──
    ax1 = fig.add_subplot(outer[0, 0])
    w = 0.25
    x1 = np.arange(len(auc_groups))
    auc_b = [g[1] for g in auc_groups]
    auc_5 = [g[2] for g in auc_groups]
    auc_4 = [g[3] for g in auc_groups]

    ax1.bar(x1 - w, auc_b, width=w, facecolor="#FFFFFF", edgecolor=INK, linewidth=0.9, label="VGGT-1B (Dense)", zorder=3)
    ax1.bar(x1,     auc_5, width=w, facecolor=PLUM_4, edgecolor=PLUM_4, linewidth=0.55, label=r"LinearVGGT ($K=528$)", zorder=3)
    ax1.bar(x1 + w, auc_4, width=w, facecolor=PLUM_6, edgecolor=PLUM_6, linewidth=0.55, label=r"LinearVGGT ($K=400$)", zorder=3)

    ax1.axvline(1.5, color=STONE_DARK, linestyle="--", linewidth=0.75, zorder=2)
    ax1.axvline(4.5, color=STONE_DARK, linestyle="--", linewidth=0.75, zorder=2)
    ax1.text(0.5, 104.5, "Indoor Real", ha="center", va="bottom", fontsize=7.2, color=INK_SUB, style="italic")
    ax1.text(3.0, 104.5, "Synthetic & MVS", ha="center", va="bottom", fontsize=7.2, color=INK_SUB, style="italic")
    ax1.text(6.0, 104.5, "Dynamic & Outdoor", ha="center", va="bottom", fontsize=7.2, color=SLATE_DARK, style="italic")

    for i in range(len(auc_groups)):
        diff = round(auc_5[i] - auc_b[i], 2)
        col = PLUM_4 if diff >= 0 else INK_MUTE
        fw = "bold" if diff >= 0 else "normal"
        sign = "+" if diff >= 0 else ""
        top_y = max(auc_b[i], auc_5[i], auc_4[i])
        ax1.text(x1[i], top_y + 1.1, f"{sign}{diff:.2f}", ha="center", va="bottom",
                 fontsize=6.9, color=col, fontweight=fw)

    ax1.set_xticks(x1)
    ax1.set_xticklabels([g[0] for g in auc_groups], fontsize=7.5)
    ax1.set_ylim(38, 110.5)
    ax1.set_ylabel(r"Pose AUC@30 (%) $\uparrow$")
    ax1.set_title(r"(a) All 8 Official Benchmarks: Pose Accuracy ($\Delta$ for $K=528$)", loc="left", pad=8)
    ax1.grid(axis="y", color=GRID, lw=0.65, zorder=0)

    # ── Panel (b): All 6 Dense 3D Geometry Benchmarks in Native Physical Units ──
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0, 1], width_ratios=[3.45, 1.05, 1.05], wspace=0.66)

    # (b1) 4 Indoor Room Benchmarks (cm)
    ax2a = fig.add_subplot(gs_b[0, 0])
    x2 = np.arange(len(cd_indoor))
    cd_b = [g[1] for g in cd_indoor]
    cd_5 = [g[2] for g in cd_indoor]
    cd_4 = [g[3] for g in cd_indoor]

    ax2a.bar(x2 - w, cd_b, width=w, facecolor="#FFFFFF", edgecolor=INK, linewidth=0.9, zorder=3)
    ax2a.bar(x2,     cd_5, width=w, facecolor=PLUM_4, edgecolor=PLUM_4, linewidth=0.55, zorder=3)
    ax2a.bar(x2 + w, cd_4, width=w, facecolor=PLUM_6, edgecolor=PLUM_6, linewidth=0.55, zorder=3)
    for i in range(len(cd_indoor)):
        diff = round(cd_5[i] - cd_b[i], 2)
        col = PLUM_4 if diff <= 0 else INK_MUTE
        fw = "bold" if diff <= 0 else "normal"
        sign = "+" if diff > 0 else ""
        top_y = max(cd_b[i], cd_5[i], cd_4[i])
        ax2a.text(x2[i], top_y + 0.30, f"{sign}{diff:.2f}", ha="center", va="bottom",
                  fontsize=6.9, color=col, fontweight=fw)

    ax2a.set_xticks(x2)
    ax2a.set_xticklabels([g[0] for g in cd_indoor], fontsize=7.5)
    ax2a.set_ylim(0, 14.3)
    ax2a.set_ylabel(r"3D Chamfer (cm) $\downarrow$")
    ax2a.set_title(r"(b) All 6 Geometry Benchmarks: 3D CD ($\Delta$ in cm / mm / m)", loc="left", pad=8)
    ax2a.text(1.5, 13.55, "Indoor (cm)", ha="center", va="top", fontsize=7.1, color=INK_SUB, style="italic")
    ax2a.grid(axis="y", color=GRID, lw=0.65, zorder=0)

    # (b2) DTU Object MVS (mm)
    ax2b = fig.add_subplot(gs_b[0, 1])
    xb = np.array([0.0])
    wb = 0.25
    ax2b.bar(xb - wb, [cd_dtu_mm[0]], width=wb, facecolor="#FFFFFF", edgecolor=INK, linewidth=0.9, zorder=3)
    ax2b.bar(xb,      [cd_dtu_mm[1]], width=wb, facecolor=PLUM_4, edgecolor=PLUM_4, linewidth=0.55, zorder=3)
    ax2b.bar(xb + wb, [cd_dtu_mm[2]], width=wb, facecolor=PLUM_6, edgecolor=PLUM_6, linewidth=0.55, zorder=3)
    d_dtu = round(cd_dtu_mm[1] - cd_dtu_mm[0], 1)
    ax2b.text(0.0, max(cd_dtu_mm) + 0.16, f"+{d_dtu:.1f}", ha="center", va="bottom", fontsize=6.9, color=INK_MUTE)
    ax2b.set_xticks([0.0])
    ax2b.set_xticklabels(["DTU\n(22)"], fontsize=7.5)
    ax2b.set_xlim(-0.58, 0.58)
    ax2b.set_ylim(0, 7.1)
    ax2b.set_ylabel(r"mm $\downarrow$", labelpad=2.0)
    ax2b.text(0.0, 6.82, "MVS (mm)", ha="center", va="top", fontsize=6.9, color=INK_SUB, style="italic")
    ax2b.grid(axis="y", color=GRID, lw=0.65, zorder=0)

    # (b3) MPI-Sintel Dynamic (m)
    ax2c = fig.add_subplot(gs_b[0, 2])
    ax2c.bar(xb - wb, [cd_sintel_m[0]], width=wb, facecolor="#FFFFFF", edgecolor=INK, linewidth=0.9, zorder=3)
    ax2c.bar(xb,      [cd_sintel_m[1]], width=wb, facecolor=PLUM_4, edgecolor=PLUM_4, linewidth=0.55, zorder=3)
    ax2c.bar(xb + wb, [cd_sintel_m[2]], width=wb, facecolor=PLUM_6, edgecolor=PLUM_6, linewidth=0.55, zorder=3)
    d_sin = round(cd_sintel_m[1] - cd_sintel_m[0], 2)
    ax2c.text(0.0, max(cd_sintel_m) + 0.05, f"+{d_sin:.2f}", ha="center", va="bottom", fontsize=6.9, color=INK_MUTE)
    ax2c.set_xticks([0.0])
    ax2c.set_xticklabels(["Sintel\n(14)"], fontsize=7.5)
    ax2c.set_xlim(-0.58, 0.58)
    ax2c.set_ylim(0, 2.05)
    ax2c.set_ylabel(r"m $\downarrow$", labelpad=2.0)
    ax2c.text(0.0, 1.96, "Dyn. (m)", ha="center", va="top", fontsize=6.9, color=SLATE_DARK, style="italic")
    ax2c.grid(axis="y", color=GRID, lw=0.65, zorder=0)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3,
               frameon=False, fontsize=8.3, columnspacing=2.0)

    out = FIG_DIR / "paper_fig_7scenes.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out


def plot_scaling() -> Path:
    sc1000 = load_json(EVAL_V3 / "scaling_a800_n32_to_1000.json")
    sc400 = load_json(EVAL_V3 / "scaling_a800_n32_to_400.json")

    ns = np.array([32, 100, 200, 300, 400, 600, 800, 1000])
    t_vggt = np.array([sc1000["vggt_1b_dense"][str(n)]["sec"] for n in ns])
    t_k528 = np.array([sc1000["mesa256_msa2_k528_tritonv4_chunkq"][str(n)]["sec"] for n in ns])
    t_k400 = np.array([sc1000["mesa256_msa2_k400_tritonv4_chunkq"][str(n)]["sec"] for n in ns])
    g_vggt = np.array([sc1000["vggt_1b_dense"][str(n)]["global_attn_sec"] for n in ns])
    g_k528 = np.array([sc1000["mesa256_msa2_k528_tritonv4_chunkq"][str(n)]["global_attn_sec"] for n in ns])
    g_k400 = np.array([sc1000["mesa256_msa2_k400_tritonv4_chunkq"][str(n)]["global_attn_sec"] for n in ns])

    fig = plt.figure(figsize=(10.8, 4.10))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.05], wspace=0.48)

    # (a) End-to-End Scaling Curve (Tufte hollow baseline vs filled plum curves)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.fill_between(ns, t_k400, t_vggt, color=BLUSH, alpha=0.85, zorder=1)
    ax1.plot(ns, t_vggt, "o-", color=INK, mfc="#FFFFFF", mec=INK, mew=1.35, lw=1.85, ms=5.0,
             label=r"VGGT-1B (Dense, $O(N^2)$)", zorder=4)
    ax1.plot(ns, t_k528, "^-", color=PLUM_4, mfc=PLUM_4, mec=PLUM_4, lw=1.95, ms=5.2,
             label=r"LinearVGGT ($K=528$, $O(N)$)", zorder=5)
    ax1.plot(ns, t_k400, "D-", color=PLUM_6, mfc=PLUM_6, mec=PLUM_6, lw=1.7, ms=4.4,
             label=r"LinearVGGT ($K=400$, $O(N)$)", zorder=5)

    ax1.annotate("757.9 s\n(96.2% global)", xy=(1000, t_vggt[-1]), xytext=(755, 725),
                 fontsize=7.8, color=INK, ha="center", va="center",
                 arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    ax1.annotate(r"6.4$\times$ / 6.6$\times$", xy=(400, t_k528[4] + 6), xytext=(325, 205),
                 fontsize=7.8, color=PLUM_4, ha="center",
                 arrowprops=dict(arrowstyle="->", color=PLUM_4, lw=0.8))
    ax1.annotate(r"11.8$\times$ / 12.3$\times$", xy=(800, t_k528[6] + 6), xytext=(690, 215),
                 fontsize=7.8, color=PLUM_4, ha="center",
                 arrowprops=dict(arrowstyle="->", color=PLUM_4, lw=0.8))
    ax1.annotate(r"55.4 s (13.7$\times$)" + "\n" + r"52.1 s (14.5$\times$)",
                 xy=(1000, t_k400[-1] + 6), xytext=(885, 315),
                 fontsize=8.0, color=PLUM_6, fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="->", color=PLUM_6, lw=0.95))

    ax1.set_xticks([32, 200, 400, 600, 800, 1000])
    ax1.set_xticklabels(["32", "200", "400", "600", "800", "1,000"])
    ax1.set_xlim(0, 1060)
    ax1.set_ylim(-14, 825)
    ax1.set_xlabel("Number of Input Views $N$ (A800-80GB, BF16)")
    ax1.set_ylabel(r"End-to-End Latency (s) $\downarrow$")
    ax1.set_title("(a) End-to-End Inference Scaling up to 1.04M Tokens", loc="left", pad=8)
    ax1.grid(axis="y", color=GRID, lw=0.65, zorder=0)
    ax1.legend(loc="upper left")

    # (b) Split Right Panel: N=1,000 Breakdown + N=400 Step-by-Step Acceleration
    gs_r = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[0.9, 1.15], hspace=0.58)

    ax2a = fig.add_subplot(gs_r[0, 0])
    lbl_a = ["VGGT-1B", r"Ours ($K=528$)", r"Ours ($K=400$)"]
    g24_1k = np.array([g_vggt[-1], g_k528[-1], g_k400[-1]])
    fix_1k = np.array([t_vggt[-1] - g_vggt[-1], t_k528[-1] - g_k528[-1], t_k400[-1] - g_k400[-1]])
    y_a = np.arange(3)[::-1]

    ax2a.barh(y_a, fix_1k, height=0.52, color=STONE, edgecolor=STONE_DARK, linewidth=0.5,
              label="Fixed Backbone (~29 s)", zorder=3)
    ax2a.barh(y_a, g24_1k, left=fix_1k, height=0.52, color=[INK, PLUM_4, PLUM_6],
              label="24L Global Attention", zorder=3)
    tags = [
        "757.9 s (Global: 728.8 s)",
        "55.4 s (Global: 26.5 s, 27.5×)",
        "52.1 s (Global: 23.0 s, 31.7×)",
    ]
    for i, (tot, tag, col) in enumerate(zip(fix_1k + g24_1k, tags, [INK, PLUM_4, PLUM_6])):
        if i == 0:
            ax2a.text(tot - 16, y_a[i], tag, va="center", ha="right", fontsize=7.4, color="white", zorder=5)
        else:
            ax2a.text(tot + 14, y_a[i], tag, va="center", ha="left", fontsize=7.5, color=col, fontweight="bold", zorder=5)

    ax2a.set_yticks(y_a)
    ax2a.set_yticklabels(lbl_a)
    ax2a.set_xlim(0, 815)
    ax2a.set_ylim(-0.6, 2.65)
    ax2a.set_xlabel(r"Latency at $N=1{,}000$ (s) $\downarrow$")
    ax2a.set_title("(b) Wall-Clock Breakdown & Kernel Optimization", loc="left", pad=18)
    ax2a.grid(axis="x", color=GRID, lw=0.65, zorder=0)
    ax2a.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2, fontsize=7.3)

    ax2b = fig.add_subplot(gs_r[1, 0])
    stages = [
        "VGGT-1B (Dense)",
        "+ Bi-Delta (16L)",
        "+ Block-Sparse (PyTorch)",
        "+ Fused Triton (K=528)",
        "+ Fast Budget (K=400)",
    ]
    vals_400 = np.array([
        sc1000["vggt_1b_dense"]["400"]["sec"],
        sc400["mesa256_dense8"]["400"]["sec"],
        sc400["mesa256_msa2_k528"]["400"]["sec"],
        sc1000["mesa256_msa2_k528_tritonv4_chunkq"]["400"]["sec"],
        sc1000["mesa256_msa2_k400_tritonv4_chunkq"]["400"]["sec"],
    ])
    vrams_400 = [32.5, 38.9, 48.9, 34.1, 34.1]
    cols_b = [INK, STONE_DARK, SLATE_MID, PLUM_4, PLUM_6]
    y_b = np.arange(len(stages))[::-1]
    bars = ax2b.barh(y_b, vals_400, height=0.56, color=cols_b, zorder=3)
    for bar, val, vr, col in zip(bars, vals_400, vrams_400, cols_b):
        spd = vals_400[0] / val
        is_hi = col in (PLUM_4, PLUM_6)
        ax2b.text(val + 2.2, bar.get_y() + bar.get_height() / 2,
                  f"{val:.1f} s ({spd:.2f}×) · {vr:.1f} GB",
                  va="center", ha="left", fontsize=7.4,
                  fontweight="bold" if is_hi else "normal",
                  color=col if is_hi else INK_SUB)

    ax2b.set_yticks(y_b)
    ax2b.set_yticklabels(stages, fontsize=7.8)
    ax2b.set_xlim(0, 182)
    ax2b.set_xlabel(r"Latency at $N=400$ (s) $\downarrow$ & Peak VRAM")
    ax2b.grid(axis="x", color=GRID, lw=0.65, zorder=0)

    out = FIG_DIR / "paper_fig_scaling.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out


def plot_ablation() -> Path:
    s1 = load_json(EVAL_V3 / "stage1_mesanet_shootout.json")
    base = load_json(EVAL_V3 / "baseline_vggt_a800_7scenes.json")
    k528 = load_json(EVAL_V3 / "eval_runB_k528_tritonv4_q128.json")
    k400 = load_json(EVAL_V3 / "eval_runB_k400.json")
    d8 = load_json(EVAL_V3 / "eval_runB_dense8.json")
    sc1000 = load_json(EVAL_V3 / "scaling_a800_n32_to_1000.json")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.8, 3.85), gridspec_kw={"width_ratios": [1.02, 1.12], "wspace": 0.30}
    )

    # (a) Tufte Lollipop Ablation (hollow circles for baselines, filled plum for final Bi-Delta!)
    items = [
        ("Bi-Delta + RMSNorm", s1["mesa_256_gated_rms"]["val_rel_mse"], s1["mesa_256_gated_rms"]["val_cos"], "#B87A90", False),
        ("Additive Linear (PolaFormer)", s1["polaformer"]["val_rel_mse"], s1["polaformer"]["val_cos"], INK_MUTE, False),
        (r"Bi-Delta ($D_f$=128, NoPE)", s1["mesa_128_nope"]["val_rel_mse"], s1["mesa_128_nope"]["val_cos"], SLATE_LIGHT, False),
        (r"Bi-Delta ($D_f$=128, GatedRoPE)", s1["mesa_128_gatedrope"]["val_rel_mse"], s1["mesa_128_gatedrope"]["val_cos"], SLATE_MID, False),
        (r"Bi-Delta ($D_f$=256, Softmax Map)", s1["mesa_256_softmax"]["val_rel_mse"], s1["mesa_256_softmax"]["val_cos"], SLATE_DARK, False),
        (r"Bi-Delta ($D_f$=128, FullRoPE)", s1["mesa_128_fullrope"]["val_rel_mse"], s1["mesa_128_fullrope"]["val_cos"], SLATE_DARK, False),
        (r"Multi-Len Bi-Delta ($D_f$=128)", 0.0338, 0.9830, PLUM_4, True),
        (r"Multi-Len Bi-Delta ($D_f$=256)", 0.0309, 0.9846, PLUM_6, True),
    ]
    y1 = np.arange(len(items))[::-1]

    for yi, (name, mse, cos, col, hi) in zip(y1, items):
        ax1.hlines(yi, 0, mse, color=col, linewidth=3.4 if hi else 2.0, zorder=3)
        ax1.scatter(mse, yi, s=46 if hi else 30,
                    facecolor=col if hi else "#FFFFFF",
                    edgecolor=col, linewidths=1.35, zorder=4)
        ax1.text(mse + 0.013, yi, f"{mse:.4f} (Cos {cos:.3f})", va="center", ha="left",
                 fontsize=7.4, fontweight="bold" if hi else "normal",
                 color=col if hi else INK_SUB)

    ax1.plot([0.345, 0.345], [1.45, 3.65], color=PLUM_4, lw=2.0, zorder=4)
    ax1.text(0.362, 2.55,
             "No whitening: Rel-MSE = 290.3\nFinal Bi-Delta: −7.72× error",
             fontsize=7.6, color=INK_SUB, style="italic", va="center", ha="left")

    ax1.set_yticks(y1)
    ax1.set_yticklabels([x[0] for x in items], fontsize=7.9)
    ax1.set_xlim(0, 0.64)
    ax1.set_ylim(-0.6, len(items) - 0.35)
    ax1.set_xlabel(r"Stage-1 Attention Transfer Rel-MSE $\downarrow$")
    ax1.set_title("(a) Low-Rank Operator Ablation (16 Layers)", loc="left", pad=8)
    ax1.grid(axis="x", color=GRID, lw=0.65, zorder=0)

    # (b) Accuracy-Latency Frontier on TUM Long Office (200 views)
    pts = [
        ("VGGT-1B", sc1000["vggt_1b_dense"]["200"]["sec"], base["office_s2_n200"]["ate_cm"],
         base["office_s2_n200"]["cd_cm"], INK, "o", 56, False, (34.6, 5.85), "right"),
        ("Additive Linear + Dense-8", 15.12, 4.96, 17.07, INK_MUTE, "s", 46, False, (17.5, 6.25), "left"),
        ("Frame-Sparse (k=48)", 10.37, 6.85, 16.43, SLATE_MID, "^", 52, False, (13.3, 7.55), "left"),
        ("Frame-Sparse (k=32)", 9.27, 9.97, 16.75, INK_MUTE, "v", 48, False, (11.5, 9.35), "left"),
        ("Bi-Delta + Dense-8", 16.41, d8["office_s2_n200"]["ate_cm"], d8["office_s2_n200"]["cd_cm"],
         SLATE_DARK, "D", 48, True, (20.6, 4.78), "left"),
        ("LinearVGGT (K=528)", sc1000["mesa256_msa2_k528_tritonv4_chunkq"]["200"]["sec"],
         k528["office_s2_n200"]["ate_cm"], k528["office_s2_n200"]["cd_cm"],
         PLUM_4, "*", 175, True, (16.4, 3.05), "left"),
        ("LinearVGGT (K=400)", sc1000["mesa256_msa2_k400_tritonv4_chunkq"]["200"]["sec"],
         k400["office_s2_n200"]["ate_cm"], k400["office_s2_n200"]["cd_cm"],
         PLUM_6, "P", 82, True, (5.5, 2.95), "left"),
    ]

    ax2.plot([9.27, 10.37, 15.12, 33.33], [9.97, 6.85, 4.96, 3.68],
             ":", color=STONE_DARK, lw=1.35, label="Additive Linear / Frame-Sparse", zorder=2)
    ax2.plot([8.86, 9.14, 16.41, 33.33], [4.16, 4.19, 3.93, 3.68],
             "--", color=PLUM_4, lw=1.55, label="Bi-Delta + Block-Sparse (Ours)", zorder=3)

    for name, lx, ay, cd, col, mk, sz, filled, (tx, ty), ha in pts:
        ax2.scatter(lx, ay, s=sz,
                    facecolor=col if filled else "#FFFFFF",
                    edgecolor=col if not filled else "white",
                    marker=mk, linewidths=1.3 if not filled else 0.7, zorder=6)
        lbl = f"{name}\n({ay:.2f} cm, CD {cd:.1f})"
        is_star = col in (PLUM_4, PLUM_6)
        ax2.annotate(lbl, xy=(lx, ay), xytext=(tx, ty), fontsize=7.2,
                     fontweight="bold" if is_star else "normal",
                     color=col, ha=ha, va="center",
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.8), zorder=7)

    ax2.set_xlim(4.8, 35.6)
    ax2.set_ylim(2.2, 11.4)
    ax2.set_xlabel(r"A800 Latency at $N=200$ (s) $\downarrow$")
    ax2.set_ylabel(r"Sim(3) Trajectory ATE (cm) $\downarrow$")
    ax2.set_title("(b) Accuracy–Latency Trade-off on Long Office (200 Views)", loc="left", pad=8)
    ax2.grid(True, color=GRID, lw=0.65, zorder=0)
    ax2.legend(loc="upper right")

    out = FIG_DIR / "paper_fig_ablation.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out


def plot_teaser() -> Path:
    """Figure 1 (Intro Teaser): Million-token 14.54x speedup + NSA-style multi-metric retention vs VGGT-1B."""
    sc1000 = load_json(EVAL_V3 / "scaling_a800_n32_to_1000.json")
    base_tum = load_json(EVAL_V3 / "baseline_vggt_a800_7scenes.json")
    k528_tum = load_json(EVAL_V3 / "eval_runB_k528_tritonv4_q128.json")
    k400_tum = load_json(EVAL_V3 / "eval_runB_k400.json")
    nrgbd = load_json(EVAL_V3 / "eval_nrgbd_9scenes.json")
    s7k = load_json(EVAL_V3 / "eval_7scenes6_kitti5.json")
    rep_ox = load_json(EVAL_V3 / "eval_replica_oxford.json")
    sintel = load_json(EVAL_V3 / "eval_sintel_14scenes.json")
    dtu = load_json(EVAL_V3 / "eval_dtu_22scans.json")

    tum_keys = [k for k in base_tum if k != "heads_s6_n32"]
    def _tmean(d):
        return {m: round(float(np.mean([d[k][m] for k in tum_keys])), 2)
                for m in ["ate_cm", "rot_deg", "auc30", "comp_cm", "cd_cm"]}

    all10 = [
        (_tmean(base_tum), _tmean(k528_tum), _tmean(k400_tum)),
        (s7k["vggt_1b"]["7scenes_6"]["mean"],  s7k["ours_k528"]["7scenes_6"]["mean"],  s7k["ours_k400"]["7scenes_6"]["mean"]),
        (nrgbd["vggt_1b"]["nrgbd_9"]["mean"],  nrgbd["ours_k528"]["nrgbd_9"]["mean"],  nrgbd["ours_k400"]["nrgbd_9"]["mean"]),
        (rep_ox["vggt_1b"]["replica_8"]["mean"], rep_ox["ours_k528"]["replica_8"]["mean"], rep_ox["ours_k400"]["replica_8"]["mean"]),
        (dtu["vggt_1b"]["dtu_22"]["mean"],     dtu["ours_k528"]["dtu_22"]["mean"],     dtu["ours_k400"]["dtu_22"]["mean"]),
        (sintel["vggt_1b"]["sintel_14"]["mean"], sintel["ours_k528"]["sintel_14"]["mean"], sintel["ours_k400"]["sintel_14"]["mean"]),
        (s7k["vggt_1b"]["kitti_n32"]["mean"],  s7k["ours_k528"]["kitti_n32"]["mean"],  s7k["ours_k400"]["kitti_n32"]["mean"]),
        (s7k["vggt_1b"]["kitti_n100"]["mean"], s7k["ours_k528"]["kitti_n100"]["mean"], s7k["ours_k400"]["kitti_n100"]["mean"]),
        (rep_ox["vggt_1b"]["oxford_n32"]["mean"], rep_ox["ours_k528"]["oxford_n32"]["mean"], rep_ox["ours_k400"]["oxford_n32"]["mean"]),
        (rep_ox["vggt_1b"]["oxford_n64"]["mean"], rep_ox["ours_k528"]["oxford_n64"]["mean"], rep_ox["ours_k400"]["oxford_n64"]["mean"]),
    ]
    geom6 = all10[:6]
    outdoor4 = all10[6:]

    def gmean_ret_lo(items, m, idx):
        return float(np.exp(np.mean(np.log([x[0][m] / x[idx][m] for x in items]))) * 100.0)

    def amean_ret_hi(items, m, idx):
        return float(np.mean([x[idx][m] for x in items]) / np.mean([x[0][m] for x in items]) * 100.0)

    ns = np.array([32, 100, 200, 300, 400, 600, 800, 1000])
    t_vggt = np.array([sc1000["vggt_1b_dense"][str(n)]["sec"] for n in ns])
    t_k528 = np.array([sc1000["mesa256_msa2_k528_tritonv4_chunkq"][str(n)]["sec"] for n in ns])
    t_k400 = np.array([sc1000["mesa256_msa2_k400_tritonv4_chunkq"][str(n)]["sec"] for n in ns])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 3.60), gridspec_kw={"width_ratios": [1.0, 1.16], "wspace": 0.28}
    )

    # (a) Headline End-to-End Scaling Curve (N = 32 -> 1,000)
    ax1.fill_between(ns, t_k400, t_vggt, color=BLUSH, alpha=0.85, zorder=1)
    ax1.plot(ns, t_vggt, "o-", color=INK, mfc="#FFFFFF", mec=INK, mew=1.35, lw=1.85, ms=4.8,
             label=r"VGGT-1B (Dense, $O(N^2)$)", zorder=4)
    ax1.plot(ns, t_k528, "^-", color=PLUM_4, mfc=PLUM_4, mec=PLUM_4, lw=1.95, ms=5.0,
             label=r"LinearVGGT ($K=528$, $O(N)$)", zorder=5)
    ax1.plot(ns, t_k400, "D-", color=PLUM_6, mfc=PLUM_6, mec=PLUM_6, lw=1.65, ms=4.2,
             label=r"LinearVGGT ($K=400$, $O(N)$)", zorder=5)

    ax1.annotate("757.9 s\n(12.6 min)", xy=(1000, t_vggt[-1]), xytext=(755, 720),
                 fontsize=7.7, color=INK, ha="center", va="center",
                 arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    ax1.annotate(r"6.6$\times$", xy=(400, t_k400[4] + 8), xytext=(360, 195),
                 fontsize=7.7, color=PLUM_4, ha="center",
                 arrowprops=dict(arrowstyle="->", color=PLUM_4, lw=0.8))
    ax1.annotate(r"55.4 s (13.7$\times$)" + "\n" + r"52.1 s (14.5$\times$)",
                 xy=(1000, t_k400[-1] + 8), xytext=(830, 310),
                 fontsize=8.0, color=PLUM_6, fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="->", color=PLUM_6, lw=0.95))

    ax1.set_xticks([32, 200, 400, 600, 800, 1000])
    ax1.set_xticklabels(["32", "200", "400", "600", "800", "1,000"])
    ax1.set_xlim(0, 1065)
    ax1.set_ylim(-14, 825)
    ax1.set_xlabel("Input Views $N$ (NVIDIA A800-80GB, BF16)")
    ax1.set_ylabel(r"End-to-End Latency (s) $\downarrow$")
    ax1.set_title(r"(a) Up to 14.54$\times$ Speedup at 1,000 Views (1.04M Tokens)", loc="left", pad=8)
    ax1.grid(axis="y", color=GRID, lw=0.65, zorder=0)
    ax1.legend(loc="upper left", fontsize=7.4)

    # (b) NSA-Style Multi-Metric Quality Retention Across All 8 Benchmarks (VGGT-1B = 100%)
    dims = [
        ("Pose\nAUC@30\n(All 8)",  amean_ret_hi(all10, "auc30", 1),    amean_ret_hi(all10, "auc30", 2)),
        ("Pose\nRot\n(All 8)",     gmean_ret_lo(all10, "rot_deg", 1),  gmean_ret_lo(all10, "rot_deg", 2)),
        ("Traj.\nATE\n(All 8)",    gmean_ret_lo(all10, "ate_cm", 1),   gmean_ret_lo(all10, "ate_cm", 2)),
        ("3D\nComp\n(6 Geom)",     gmean_ret_lo(geom6, "comp_cm", 1),  gmean_ret_lo(geom6, "comp_cm", 2)),
        ("3D\nCD\n(6 Geom)",       gmean_ret_lo(geom6, "cd_cm", 1),    gmean_ret_lo(geom6, "cd_cm", 2)),
        ("Outdoor\nAUC@30\n(Zero-Shot)", amean_ret_hi(outdoor4, "auc30", 1), amean_ret_hi(outdoor4, "auc30", 2)),
    ]

    x2 = np.arange(len(dims))
    w = 0.24
    v528 = [d[1] for d in dims]
    v400 = [d[2] for d in dims]

    ax2.axhspan(100.0, 125.0, color=BLUSH, alpha=0.55, zorder=0)
    ax2.axhline(100.0, color=STONE_DARK, linestyle="--", linewidth=0.95, zorder=2)

    ax2.bar(x2 - w, [100.0] * len(dims), width=w, facecolor="#FFFFFF", edgecolor=INK, linewidth=0.95,
            label="VGGT-1B (Dense, 100%)", zorder=3)
    ax2.bar(x2,     v528, width=w, facecolor=PLUM_4, edgecolor=PLUM_4, linewidth=0.55,
            label=r"LinearVGGT ($K=528$)", zorder=3)
    ax2.bar(x2 + w, v400, width=w, facecolor=PLUM_6, edgecolor=PLUM_6, linewidth=0.55,
            label=r"LinearVGGT ($K=400$)", zorder=3)

    ax2.axvline(2.5, color=STONE_DARK, linestyle=":", linewidth=0.85, zorder=2)
    ax2.axvline(4.5, color=STONE_DARK, linestyle=":", linewidth=0.85, zorder=2)
    ax2.text(1.0, 121.5, "Camera Pose (81 Seqs)", ha="center", va="top", fontsize=7.0, color=INK_SUB, style="italic")
    ax2.text(3.5, 121.5, "3D Geometry (65)", ha="center", va="top", fontsize=7.0, color=INK_SUB, style="italic")
    ax2.text(5.0, 121.5, "Cross-Dom.", ha="center", va="top", fontsize=7.0, color=SLATE_DARK, style="italic")

    for i, (val5, val4) in enumerate(zip(v528, v400)):
        col5 = PLUM_4 if val5 >= 100.0 else INK_SUB
        col4 = PLUM_6 if val4 >= 100.0 else INK_MUTE
        ax2.text(x2[i] + 0.09, max(val5, 100.0) + 2.2, f"{val5:.1f}", ha="right", va="bottom",
                 fontsize=6.3, color=col5, fontweight="bold" if val5 >= 100.0 else "normal", zorder=5)
        ax2.text(x2[i] + 0.14, max(val4, 100.0) + 2.2, f"{val4:.1f}", ha="left", va="bottom",
                 fontsize=6.1, color=col4, fontweight="bold" if val4 >= 100.0 else "normal", zorder=5)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([d[0] for d in dims], fontsize=7.2)
    ax2.set_ylim(0.0, 125.0)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax2.set_ylabel(r"Quality vs. VGGT-1B (% $\uparrow$, 100% = Parity)")
    ax2.set_title("(b) Multi-Metric Quality Retention Across All 8 Benchmarks", loc="left", pad=8)
    ax2.grid(axis="y", color=GRID, lw=0.65, zorder=0)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=6.4,
               columnspacing=0.8, handlelength=1.3, frameon=True, facecolor="white", framealpha=0.94, edgecolor=STONE)

    out = FIG_DIR / "paper_fig_teaser.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out


def plot_linear_ablation() -> Path:
    """Embedded Section 3.2 Figure: Bi-Delta Stage-1 operator shootout + controlled downstream 3D CD."""
    s1 = load_json(EVAL_V3 / "stage1_mesanet_shootout.json")
    base = load_json(EVAL_V3 / "baseline_vggt_a800_7scenes.json")
    d8 = load_json(EVAL_V3 / "eval_runB_dense8.json")
    pdir = REPO / "outputs" / "eval_hybrid" / "flagship_polaformer_spectral8_r24"

    def pola_cd(fname: str) -> float:
        return round(load_json(pdir / fname)["geometry"]["chamfer_mean_m"] * 100.0, 2)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.0, 3.65), gridspec_kw={"width_ratios": [1.08, 1.04], "wspace": 0.28}
    )

    # (a) Stage-1 16-Layer Attention Transfer Shootout (Tufte Lollipop)
    items = [
        ("Bi-Delta + Headwise RMSNorm", s1["mesa_256_gated_rms"]["val_rel_mse"], s1["mesa_256_gated_rms"]["val_cos"], "#B87A90", False),
        ("Additive Linear (PolaFormer)", s1["polaformer"]["val_rel_mse"], s1["polaformer"]["val_cos"], INK_MUTE, False),
        (r"Bi-Delta ($D_f$=128, NoPE)", s1["mesa_128_nope"]["val_rel_mse"], s1["mesa_128_nope"]["val_cos"], SLATE_LIGHT, False),
        (r"Bi-Delta ($D_f$=128, GatedRoPE)", s1["mesa_128_gatedrope"]["val_rel_mse"], s1["mesa_128_gatedrope"]["val_cos"], SLATE_MID, False),
        (r"Bi-Delta ($D_f$=256, Softmax Map)", s1["mesa_256_softmax"]["val_rel_mse"], s1["mesa_256_softmax"]["val_cos"], SLATE_DARK, False),
        (r"Bi-Delta ($D_f$=128, FullRoPE)", s1["mesa_128_fullrope"]["val_rel_mse"], s1["mesa_128_fullrope"]["val_cos"], SLATE_DARK, False),
        (r"Multi-Len Bi-Delta ($D_f$=128)", 0.0338, 0.9830, PLUM_4, True),
        (r"Multi-Len Bi-Delta ($D_f$=256)", 0.0309, 0.9846, PLUM_6, True),
    ]
    y1 = np.arange(len(items))[::-1]
    for yi, (name, mse, cos, col, hi) in zip(y1, items):
        ax1.hlines(yi, 0, mse, color=col, linewidth=3.4 if hi else 2.0, zorder=3)
        ax1.scatter(mse, yi, s=46 if hi else 30,
                    facecolor=col if hi else "#FFFFFF",
                    edgecolor=col, linewidths=1.35, zorder=4)
        ax1.text(mse + 0.013, yi, f"{mse:.4f} (Cos {cos:.3f})", va="center", ha="left",
                 fontsize=7.3, fontweight="bold" if hi else "normal",
                 color=col if hi else INK_SUB)

    ax1.plot([0.34, 0.34], [1.45, 3.65], color=PLUM_4, lw=2.0, zorder=4)
    ax1.text(0.358, 2.55,
             "No whitening: Rel-MSE = 290.3\nvs. PolaFormer: −7.72× error",
             fontsize=7.5, color=INK_SUB, style="italic", va="center", ha="left")

    ax1.set_yticks(y1)
    ax1.set_yticklabels([x[0] for x in items], fontsize=7.6)
    ax1.set_xlim(0, 0.655)
    ax1.set_ylim(-0.6, len(items) - 0.35)
    ax1.set_xlabel(r"Stage-1 16-Layer Transfer Rel-MSE $\downarrow$")
    ax1.set_title("(a) Controlled Linear-Operator Ablation (16 Low-Rank Layers)", loc="left", pad=8)
    ax1.grid(axis="x", color=GRID, lw=0.65, zorder=0)

    # (b) Controlled Downstream 3D CD (IDENTICAL 8 Dense Softmax Layers: PolaFormer vs Bi-Delta vs VGGT-1B)
    p_files = [
        ("Office\n(32f)",  "metrics_rgbd_dataset_freiburg3_long_office_household_s16_n32.json", "office_s16_n32"),
        ("Office\n(100f)", "metrics_rgbd_dataset_freiburg3_long_office_household_s5_n100.json", "office_s5_n100"),
        ("Office\n(200f)", "metrics_rgbd_dataset_freiburg3_long_office_household_s2_n200.json", "office_s2_n200"),
        ("Walk\n(32f)",    "metrics_rgbd_dataset_freiburg3_walking_xyz_s5_n32.json",            "fail2_walk_s5_n32"),
    ]
    all_7_map = [
        ("metrics_heads_seq-01_s6_n32.json", "heads_s6_n32"),
        ("metrics_rgbd_dataset_freiburg1_desk_s2_n32.json", "desk_s2_n32"),
        ("metrics_rgbd_dataset_freiburg3_long_office_household_s16_n32.json", "office_s16_n32"),
        ("metrics_rgbd_dataset_freiburg3_long_office_household_s5_n100.json", "office_s5_n100"),
        ("metrics_rgbd_dataset_freiburg3_long_office_household_s2_n200.json", "office_s2_n200"),
        ("metrics_rgbd_dataset_freiburg3_structure_notexture_near_s4_n32.json", "fail1_notex_s4_n32"),
        ("metrics_rgbd_dataset_freiburg3_walking_xyz_s5_n32.json", "fail2_walk_s5_n32"),
    ]
    cd_b = [base[k]["cd_cm"] for _, _, k in p_files] + [round(float(np.mean([base[k]["cd_cm"] for _, k in all_7_map])), 2)]
    cd_p = [pola_cd(f) for _, f, _ in p_files] + [round(float(np.mean([pola_cd(f) for f, _ in all_7_map])), 2)]
    cd_d = [d8[k]["cd_cm"] for _, _, k in p_files] + [round(float(np.mean([d8[k]["cd_cm"] for _, k in all_7_map])), 2)]
    lbls = [x[0] for x in p_files] + ["7-Scene\nMean"]

    x2 = np.arange(len(lbls))
    w = 0.25
    ax2.bar(x2 - w, cd_b, width=w, facecolor="#FFFFFF", edgecolor=INK, linewidth=0.95, label="VGGT-1B (Dense)", zorder=3)
    ax2.bar(x2,     cd_p, width=w, facecolor=SLATE_LIGHT, edgecolor=SLATE_DARK, linewidth=0.7, label="Additive PolaFormer + D8 (r=24)", zorder=3)
    ax2.bar(x2 + w, cd_d, width=w, facecolor=PLUM_4, edgecolor=PLUM_4, linewidth=0.6, label="Closed-Form Bi-Delta + D8 (r=8)", zorder=3)

    ax2.axvline(3.5, color=STONE_DARK, linestyle="--", linewidth=0.8, zorder=2)
    for i in range(len(lbls)):
        pct = (cd_d[i] - cd_p[i]) / cd_p[i] * 100.0
        top_y = max(cd_b[i], cd_p[i], cd_d[i])
        ax2.text(x2[i], top_y + 0.45, f"{pct:.0f}%", ha="center", va="bottom",
                 fontsize=7.3, color=PLUM_4, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(lbls, fontsize=7.6)
    ax2.set_ylim(0, 23.8)
    ax2.set_ylabel(r"3D Chamfer Distance (cm) $\downarrow$")
    ax2.set_title(r"(b) End-to-End 3D CD (Same 8 Dense Layers; $\Delta$ vs. PolaFormer)", loc="left", pad=8)
    ax2.grid(axis="y", color=GRID, lw=0.65, zorder=0)
    ax2.legend(loc="upper left", fontsize=7.0, frameon=False)

    out = FIG_DIR / "paper_fig_linear_ablation.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out


def plot_scaling_detail() -> Path:
    """Section 4.3 Figure: Pure 24L global speedup & VRAM + Amdahl breakdown & N=400 progression."""
    sc1000 = load_json(EVAL_V3 / "scaling_a800_n32_to_1000.json")
    sc400 = load_json(EVAL_V3 / "scaling_a800_n32_to_400.json")

    ns = np.array([32, 100, 200, 300, 400, 600, 800, 1000])
    t_vggt = np.array([sc1000["vggt_1b_dense"][str(n)]["sec"] for n in ns])
    t_k528 = np.array([sc1000["mesa256_msa2_k528_tritonv4_chunkq"][str(n)]["sec"] for n in ns])
    t_k400 = np.array([sc1000["mesa256_msa2_k400_tritonv4_chunkq"][str(n)]["sec"] for n in ns])
    g_vggt = np.array([sc1000["vggt_1b_dense"][str(n)]["global_attn_sec"] for n in ns])
    g_k528 = np.array([sc1000["mesa256_msa2_k528_tritonv4_chunkq"][str(n)]["global_attn_sec"] for n in ns])
    g_k400 = np.array([sc1000["mesa256_msa2_k400_tritonv4_chunkq"][str(n)]["global_attn_sec"] for n in ns])
    m_vggt = np.array([sc1000["vggt_1b_dense"][str(n)]["peak_gb"] for n in ns])
    m_k528 = np.array([sc1000["mesa256_msa2_k528_tritonv4_chunkq"][str(n)]["peak_gb"] for n in ns])

    fig = plt.figure(figsize=(11.0, 4.10))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.02, 1.08], wspace=0.44)

    # Left: Stacked (Top: 24L Global Speedup, Bottom: Peak VRAM)
    gs_l = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], height_ratios=[1.05, 1.0], hspace=0.50)

    ax1a = fig.add_subplot(gs_l[0, 0])
    sp_528 = g_vggt / g_k528
    sp_400 = g_vggt / g_k400
    ax1a.plot(ns, sp_528, "^-", color=PLUM_4, mfc=PLUM_4, mec=PLUM_4, lw=1.9, ms=4.8, label=r"Ours ($K=528$)", zorder=4)
    ax1a.plot(ns, sp_400, "D-", color=PLUM_6, mfc=PLUM_6, mec=PLUM_6, lw=1.7, ms=4.3, label=r"Ours ($K=400$)", zorder=5)
    ax1a.annotate("31.7×", xy=(1000, sp_400[-1]), xytext=(825, 32.8), fontsize=7.8, fontweight="bold", color=PLUM_6,
                  arrowprops=dict(arrowstyle="->", color=PLUM_6, lw=0.8))
    ax1a.annotate("27.5×", xy=(1000, sp_528[-1]), xytext=(825, 19.5), fontsize=7.6, fontweight="bold", color=PLUM_4,
                  arrowprops=dict(arrowstyle="->", color=PLUM_4, lw=0.8))
    ax1a.set_xticks([32, 200, 400, 600, 800, 1000])
    ax1a.set_xticklabels(["32", "200", "400", "600", "800", "1K"])
    ax1a.set_xlim(0, 1060)
    ax1a.set_ylim(0, 37.0)
    ax1a.set_ylabel(r"24L Global Speedup ($\times$)")
    ax1a.set_title("(a) 24-Layer Global Speedup & Peak VRAM Scaling", loc="left", pad=8)
    ax1a.grid(axis="y", color=GRID, lw=0.65, zorder=0)
    ax1a.legend(loc="upper left", fontsize=7.4)

    ax1b = fig.add_subplot(gs_l[1, 0])
    ax1b.plot(ns, m_vggt, "o-", color=INK, mfc="#FFFFFF", mec=INK, mew=1.3, lw=1.7, ms=4.6, label="VGGT-1B (71.6 GB @ 1K)", zorder=4)
    ax1b.plot(ns, m_k528, "^-", color=SLATE_DARK, mfc=SLATE_DARK, mec=SLATE_DARK, lw=1.7, ms=4.6, label="LinearVGGT (75.6 GB @ 1K)", zorder=5)
    ax1b.axhline(80.0, color=PLUM_4, linestyle="--", linewidth=0.95, zorder=2)
    ax1b.text(1045, 81.8, "A800 80 GB Limit", ha="right", va="bottom", fontsize=7.1, color=PLUM_4, style="italic")
    ax1b.set_xticks([32, 200, 400, 600, 800, 1000])
    ax1b.set_xticklabels(["32", "200", "400", "600", "800", "1,000"])
    ax1b.set_xlim(0, 1060)
    ax1b.set_ylim(0, 92)
    ax1b.set_xlabel("Input Views $N$ (A800-80GB, BF16)")
    ax1b.set_ylabel("Peak VRAM (GB)")
    ax1b.grid(axis="y", color=GRID, lw=0.65, zorder=0)
    ax1b.legend(loc="upper left", fontsize=7.2)

    # Right: N=1,000 Amdahl Breakdown + N=400 Step-by-Step Optimization
    gs_r = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[0.9, 1.15], hspace=0.56)

    ax2a = fig.add_subplot(gs_r[0, 0])
    lbl_a = ["VGGT-1B", r"Ours ($K=528$)", r"Ours ($K=400$)"]
    g24_1k = np.array([g_vggt[-1], g_k528[-1], g_k400[-1]])
    fix_1k = np.array([t_vggt[-1] - g_vggt[-1], t_k528[-1] - g_k528[-1], t_k400[-1] - g_k400[-1]])
    y_a = np.arange(3)[::-1]

    ax2a.barh(y_a, fix_1k, height=0.52, color=STONE, edgecolor=STONE_DARK, linewidth=0.5, label="Fixed Backbone (~29 s)", zorder=3)
    ax2a.barh(y_a, g24_1k, left=fix_1k, height=0.52, color=[INK, PLUM_4, PLUM_6], label="24L Global Attention", zorder=3)
    tags = [
        "757.9 s (Global: 728.8 s)",
        "55.4 s (Global: 26.5 s, 27.5×)",
        "52.1 s (Global: 23.0 s, 31.7×)",
    ]
    for i, (tot, tag, col) in enumerate(zip(fix_1k + g24_1k, tags, [INK, PLUM_4, PLUM_6])):
        if i == 0:
            ax2a.text(tot - 16, y_a[i], tag, va="center", ha="right", fontsize=7.4, color="white", zorder=5)
        else:
            ax2a.text(tot + 14, y_a[i], tag, va="center", ha="left", fontsize=7.5, color=col, fontweight="bold", zorder=5)

    ax2a.set_yticks(y_a)
    ax2a.set_yticklabels(lbl_a)
    ax2a.set_xlim(0, 815)
    ax2a.set_ylim(-0.6, 2.65)
    ax2a.set_xlabel(r"Latency at $N=1{,}000$ (s) $\downarrow$")
    ax2a.set_title("(b) Amdahl Breakdown & Kernel Optimization", loc="left", pad=18)
    ax2a.grid(axis="x", color=GRID, lw=0.65, zorder=0)
    ax2a.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2, fontsize=7.3)

    ax2b = fig.add_subplot(gs_r[1, 0])
    stages = [
        "VGGT-1B (Dense)",
        "+ Bi-Delta (16L)",
        "+ Block-Sparse (PyTorch)",
        "+ Fused Triton (K=528)",
        "+ Fast Budget (K=400)",
    ]
    vals_400 = np.array([
        sc1000["vggt_1b_dense"]["400"]["sec"],
        sc400["mesa256_dense8"]["400"]["sec"],
        sc400["mesa256_msa2_k528"]["400"]["sec"],
        sc1000["mesa256_msa2_k528_tritonv4_chunkq"]["400"]["sec"],
        sc1000["mesa256_msa2_k400_tritonv4_chunkq"]["400"]["sec"],
    ])
    vrams_400 = [32.5, 38.9, 48.9, 34.1, 34.1]
    cols_b = [INK, STONE_DARK, SLATE_MID, PLUM_4, PLUM_6]
    y_b = np.arange(len(stages))[::-1]
    bars = ax2b.barh(y_b, vals_400, height=0.56, color=cols_b, zorder=3)
    for bar, val, vr, col in zip(bars, vals_400, vrams_400, cols_b):
        spd = vals_400[0] / val
        is_hi = col in (PLUM_4, PLUM_6)
        ax2b.text(val + 2.2, bar.get_y() + bar.get_height() / 2,
                  f"{val:.1f} s ({spd:.2f}×) · {vr:.1f} GB",
                  va="center", ha="left", fontsize=7.4,
                  fontweight="bold" if is_hi else "normal",
                  color=col if is_hi else INK_SUB)

    ax2b.set_yticks(y_b)
    ax2b.set_yticklabels(stages, fontsize=7.8)
    ax2b.set_xlim(0, 185)
    ax2b.set_xlabel(r"Latency at $N=400$ (s) $\downarrow$ & Peak VRAM")
    ax2b.grid(axis="x", color=GRID, lw=0.65, zorder=0)

    out = FIG_DIR / "paper_fig_scaling_detail.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out


def plot_pareto() -> Path:
    """Section 4.4 Figure: Spectral Layer Selection Ablation + 200-view Accuracy-Latency Pareto Frontier."""
    base = load_json(EVAL_V3 / "baseline_vggt_a800_7scenes.json")
    k528 = load_json(EVAL_V3 / "eval_runB_k528_tritonv4_q128.json")
    k400 = load_json(EVAL_V3 / "eval_runB_k400.json")
    d8 = load_json(EVAL_V3 / "eval_runB_dense8.json")
    sc1000 = load_json(EVAL_V3 / "scaling_a800_n32_to_1000.json")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.9, 3.65), gridspec_kw={"width_ratios": [0.96, 1.15], "wspace": 0.30}
    )

    # (a) Spectral Layer-Selection Ablation (Long Office 200 views, AUC@30)
    layer_items = [
        ("Inverse Ends\n(5L: L00–01, 21–23)", 5.31,  INK_MUTE, False),
        ("Uniform Stride\n(5L: every 5th)",   10.75, SLATE_LIGHT, False),
        ("Spectral Mid-5\n(5L: L11–15)",      86.68, SLATE_DARK, True),
        ("Spectral 8L + Bi-Delta\n(Ours: L10–16, L19)", k528["office_s2_n200"]["auc30"], PLUM_4, True),
        ("VGGT-1B Dense\n(24L Full Softmax)", base["office_s2_n200"]["auc30"], INK, False),
    ]
    y1 = np.arange(len(layer_items))[::-1]
    for yi, (lbl, val, col, hi) in zip(y1, layer_items):
        ax1.barh(yi, val, height=0.52,
                 facecolor=col if hi else "#FFFFFF",
                 edgecolor=col, linewidth=1.2 if not hi else 0.7, zorder=3)
        ax1.text(val + 1.8, yi, f"{val:.2f}%", va="center", ha="left",
                 fontsize=7.6, fontweight="bold" if hi else "normal",
                 color=col if hi else INK_SUB)

    ax1.annotate("+75.93 pp", xy=(86.68, 2.0), xytext=(45.0, 2.58),
                 fontsize=7.7, color=PLUM_4, fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="->", color=PLUM_4, lw=0.85))
    ax1.set_yticks(y1)
    ax1.set_yticklabels([x[0] for x in layer_items], fontsize=7.5)
    ax1.set_xlim(0, 112)
    ax1.set_ylim(-0.6, len(layer_items) - 0.35)
    ax1.set_xlabel(r"Long Office (200 Views) Pose AUC@30 (%) $\uparrow$")
    ax1.set_title("(a) Spectral Layer-Selection Causal Ablation", loc="left", pad=8)
    ax1.grid(axis="x", color=GRID, lw=0.65, zorder=0)

    # (b) Accuracy-Latency Frontier on TUM Long Office (200 views)
    pts = [
        ("VGGT-1B", sc1000["vggt_1b_dense"]["200"]["sec"], base["office_s2_n200"]["ate_cm"],
         base["office_s2_n200"]["cd_cm"], INK, "o", 56, False, (34.6, 5.85), "right"),
        ("Additive Linear + Dense-8", 15.12, 4.96, 17.07, INK_MUTE, "s", 46, False, (17.5, 6.25), "left"),
        ("Frame-Sparse (k=48)", 10.37, 6.85, 16.43, SLATE_MID, "^", 52, False, (13.3, 7.55), "left"),
        ("Frame-Sparse (k=32)", 9.27, 9.97, 16.75, INK_MUTE, "v", 48, False, (11.5, 9.35), "left"),
        ("Bi-Delta + Dense-8", 16.41, d8["office_s2_n200"]["ate_cm"], d8["office_s2_n200"]["cd_cm"],
         SLATE_DARK, "D", 48, True, (20.6, 4.78), "left"),
        ("LinearVGGT (K=528)", sc1000["mesa256_msa2_k528_tritonv4_chunkq"]["200"]["sec"],
         k528["office_s2_n200"]["ate_cm"], k528["office_s2_n200"]["cd_cm"],
         PLUM_4, "*", 175, True, (16.4, 3.05), "left"),
        ("LinearVGGT (K=400)", sc1000["mesa256_msa2_k400_tritonv4_chunkq"]["200"]["sec"],
         k400["office_s2_n200"]["ate_cm"], k400["office_s2_n200"]["cd_cm"],
         PLUM_6, "P", 82, True, (5.5, 2.95), "left"),
    ]

    ax2.plot([9.27, 10.37, 15.12, 33.33], [9.97, 6.85, 4.96, 3.68],
             ":", color=STONE_DARK, lw=1.35, label="Additive Linear / Frame-Sparse", zorder=2)
    ax2.plot([8.86, 9.14, 16.41, 33.33], [4.16, 4.19, 3.93, 3.68],
             "--", color=PLUM_4, lw=1.55, label="Bi-Delta + Block-Sparse (Ours)", zorder=3)

    for name, lx, ay, cd, col, mk, sz, filled, (tx, ty), ha in pts:
        ax2.scatter(lx, ay, s=sz,
                    facecolor=col if filled else "#FFFFFF",
                    edgecolor=col if not filled else "white",
                    marker=mk, linewidths=1.3 if not filled else 0.7, zorder=6)
        lbl = f"{name}\n({ay:.2f} cm, CD {cd:.1f})"
        is_star = col in (PLUM_4, PLUM_6)
        ax2.annotate(lbl, xy=(lx, ay), xytext=(tx, ty), fontsize=7.2,
                     fontweight="bold" if is_star else "normal",
                     color=col, ha=ha, va="center",
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.8), zorder=7)

    ax2.set_xlim(4.8, 35.6)
    ax2.set_ylim(2.2, 11.4)
    ax2.set_xlabel(r"A800 Latency at $N=200$ (s) $\downarrow$")
    ax2.set_ylabel(r"Sim(3) Trajectory ATE (cm) $\downarrow$")
    ax2.set_title("(b) Accuracy–Latency Pareto Frontier (200 Views)", loc="left", pad=8)
    ax2.grid(True, color=GRID, lw=0.65, zorder=0)
    ax2.legend(loc="upper right")

    out = FIG_DIR / "paper_fig_pareto.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out


def main() -> None:
    setup_style()
    for fn in (plot_teaser, plot_linear_ablation, plot_7scenes, plot_scaling, plot_scaling_detail, plot_ablation, plot_pareto):
        p = fn()
        print(f"Generated {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
