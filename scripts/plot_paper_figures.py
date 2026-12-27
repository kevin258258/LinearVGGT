#!/usr/bin/env python3
"""Generate clean, restrained CVPR/ICLR-style vector PDF figures for the paper.

Reads verified JSON metrics from outputs/rank_analysis/ and outputs/eval_v3/ and
emits pure vector PDFs in report/figures/:
  1) paper_fig_spectral.pdf  — 24-layer VGGT global attention spectral profile
  2) paper_fig_7scenes.pdf   — All 7 zero-shot benchmarks (AUC@30 & Chamfer)
  3) paper_fig_scaling.pdf   — N=32..1,000 scaling, Amdahl breakdown & N=400 progression
  4) paper_fig_ablation.pdf  — Stage-1 attention transfer ablation & Pareto frontier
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
RANK_JSON = REPO / "outputs" / "rank_analysis" / "rank_analysis.json"
FIG_DIR = REPO / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Restrained ICLR / CVPR academic palette (muted, print-friendly, zero neon)
INK = "#1A1A1A"
STEEL = "#2B5B84"
TEAL = "#2E7D6F"
TERRA = "#B84A39"
OCHRE = "#B8860B"
GRAY_DARK = "#555555"
GRAY_MID = "#8C8C8C"
GRAY_LIGHT = "#D5D8DC"
GRID = "#EAECEE"
SHADE_MID = "#EBF2F7"
SHADE_L19 = "#FDF3E3"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Noto Serif", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "cm",
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelsize": 9.0,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "legend.framealpha": 0.94,
        "legend.fontsize": 7.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
    })


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_spectral() -> Path:
    data = load_json(RANK_JSON)
    scenes = data["scenes"]
    layers = np.arange(24)

    def mean_field(key: str) -> np.ndarray:
        vals = np.array([[sc["layers"][l][key] for l in range(24)] for sc in scenes])
        return vals.mean(axis=0)

    erank_mean = mean_field("erank_mean")
    erank_max = mean_field("erank_max")
    ent_mean = mean_field("entropy_mean")
    ent_min = mean_field("entropy_min")
    top16_mean = mean_field("top16_mean") * 100.0
    f0_mass = mean_field("frame0_mass") * 100.0

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.35), gridspec_kw={"wspace": 0.28})

    for ax in axes:
        ax.axvspan(9.5, 16.5, color=SHADE_MID, zorder=0)
        ax.axvspan(18.5, 19.5, color=SHADE_L19, zorder=0)
        ax.set_xticks([0, 4, 8, 10, 14, 16, 19, 23])
        ax.set_xlim(-0.6, 23.6)
        ax.set_xlabel("Global Attention Layer Index")
        ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)

    # (a) Effective Rank
    ax = axes[0]
    ax.plot(layers, erank_mean, "o-", color=STEEL, lw=1.8, ms=3.8, label="Mean across heads", zorder=4)
    ax.plot(layers, erank_max, "--", color=GRAY_MID, lw=1.1, label="Max head", zorder=3)
    ax.annotate("L14 peak\n(379.4)", xy=(14, erank_mean[14]), xytext=(16.2, 540),
                fontsize=7.6, color=STEEL, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=STEEL, lw=0.9))
    ax.set_ylim(0, 960)
    ax.set_ylabel("SVD Effective Rank (eRank)")
    ax.set_title("(a) Attention Spectral Rank", loc="left", pad=7)
    ax.legend(loc="upper left")

    # (b) Normalized Shannon Entropy
    ax = axes[1]
    ax.plot(layers, ent_mean, "s-", color=INK, lw=1.8, ms=3.5, label="Mean across heads", zorder=4)
    ax.plot(layers, ent_min, "--", color=GRAY_MID, lw=1.1, label="Spikiest head", zorder=3)
    ax.annotate("L14 min\n(0.545)", xy=(14, ent_mean[14]), xytext=(18.4, 0.36),
                fontsize=7.6, color=INK, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=INK, lw=0.9))
    ax.set_ylim(0.20, 1.05)
    ax.set_ylabel("Normalized Entropy")
    ax.set_title("(b) Attention Entropy", loc="left", pad=7)
    ax.legend(loc="lower left")

    # (c) Top-16 Concentration & Frame-0 Anchor Mass
    ax = axes[2]
    ax.plot(layers, top16_mean, "^-", color=TEAL, lw=1.8, ms=4.0, label="Top-16 token mass (%)", zorder=4)
    ax.plot(layers, f0_mass, "D-", color=TERRA, lw=1.6, ms=3.5, label="Frame-0 anchor mass (%)", zorder=4)
    ax.annotate("L19 anchor\n(47.9%)", xy=(19, f0_mass[19]), xytext=(17.6, 56.5),
                fontsize=7.5, color=TERRA, fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", color=TERRA, lw=0.9))
    ax.set_ylim(0, 66)
    ax.set_ylabel("Attention Probability Mass (%)")
    ax.set_title("(c) Sparsity & Frame-0 Anchor", loc="left", pad=7)
    ax.legend(loc="upper left")

    out = FIG_DIR / "paper_fig_spectral.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out


def plot_7scenes() -> Path:
    base = load_json(EVAL_V3 / "baseline_vggt_a800_7scenes.json")
    k528 = load_json(EVAL_V3 / "eval_runB_k528_tritonv4_q128.json")
    k400 = load_json(EVAL_V3 / "eval_runB_k400.json")

    scenes = [
        ("heads_s6_n32", "Heads\n(32)"),
        ("desk_s2_n32", "Desk\n(32)"),
        ("office_s16_n32", "Office\n(32)"),
        ("office_s5_n100", "Office\n(100)"),
        ("office_s2_n200", "Office\n(200)"),
        ("fail1_notex_s4_n32", "No-Tex\n(32)"),
        ("fail2_walk_s5_n32", "Dynamic\n(32)"),
    ]
    x = np.arange(len(scenes))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 3.7), gridspec_kw={"wspace": 0.24})

    auc_b = [base[k]["auc30"] for k, _ in scenes]
    auc_5 = [k528[k]["auc30"] for k, _ in scenes]
    auc_4 = [k400[k]["auc30"] for k, _ in scenes]

    ax1.bar(x - w, auc_b, width=w, color=INK, alpha=0.88, label="VGGT-1B", zorder=3)
    ax1.bar(x,     auc_5, width=w, color=STEEL, alpha=0.92, label="Ours ($K=528$)", zorder=3)
    ax1.bar(x + w, auc_4, width=w, color=TEAL, alpha=0.90, label="Ours ($K=400$)", zorder=3)

    for i in range(len(scenes)):
        diff = auc_5[i] - auc_b[i]
        col = TEAL if diff >= 0 else GRAY_DARK
        sign = "+" if diff >= 0 else ""
        top_y = max(auc_b[i], auc_5[i], auc_4[i])
        ax1.text(x[i], top_y + 0.8, f"{sign}{diff:.2f}", ha="center", va="bottom",
                 fontsize=7.2, color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in scenes])
    ax1.set_ylim(62, 102)
    ax1.set_ylabel(r"Pose AUC@30 (%) $\uparrow$")
    ax1.set_title(r"(a) Relative Pose Accuracy ($\Delta$ for $K=528$)", loc="left", pad=7)
    ax1.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax1.legend(loc="lower left")

    cd_b = [base[k]["cd_cm"] for k, _ in scenes]
    cd_5 = [k528[k]["cd_cm"] for k, _ in scenes]
    cd_4 = [k400[k]["cd_cm"] for k, _ in scenes]

    ax2.bar(x - w, cd_b, width=w, color=INK, alpha=0.88, label="VGGT-1B", zorder=3)
    ax2.bar(x,     cd_5, width=w, color=STEEL, alpha=0.92, label="Ours ($K=528$)", zorder=3)
    ax2.bar(x + w, cd_4, width=w, color=TEAL, alpha=0.90, label="Ours ($K=400$)", zorder=3)

    for i in range(len(scenes)):
        diff = cd_5[i] - cd_b[i]
        col = TEAL if diff <= 0 else TERRA
        sign = "+" if diff > 0 else ""
        top_y = max(cd_b[i], cd_5[i], cd_4[i])
        ax2.text(x[i], top_y + 0.35, f"{sign}{diff:.2f}", ha="center", va="bottom",
                 fontsize=7.2, color=col)

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in scenes])
    ax2.set_ylim(0, 20.5)
    ax2.set_ylabel(r"3D Chamfer Distance (cm) $\downarrow$")
    ax2.set_title(r"(b) Dense 3D Geometry Error ($\Delta$ in cm)", loc="left", pad=7)
    ax2.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax2.legend(loc="upper left")

    out = FIG_DIR / "paper_fig_7scenes.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.06)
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

    fig = plt.figure(figsize=(13.2, 4.4))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.38)

    # (a) End-to-End Scaling Curve
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.fill_between(ns, t_k400, t_vggt, color=SHADE_MID, alpha=0.65, zorder=1)
    ax1.plot(ns, t_vggt, "o-", color=INK, lw=2.0, ms=4.8, label=r"VGGT-1B (Dense, $O(N^2)$)", zorder=4)
    ax1.plot(ns, t_k528, "^-", color=STEEL, lw=2.0, ms=5.2, label=r"Ours ($K=528$, $O(N)$)", zorder=5)
    ax1.plot(ns, t_k400, "D-", color=TEAL, lw=1.8, ms=4.5, label=r"Ours ($K=400$, $O(N)$)", zorder=5)

    ax1.annotate("757.9 s\n(96.2% global)", xy=(1000, t_vggt[-1]), xytext=(760, 725),
                 fontsize=7.8, color=INK, ha="center", va="center",
                 arrowprops=dict(arrowstyle="->", color=INK, lw=0.9))
    ax1.annotate(r"6.4$\times$ / 6.6$\times$", xy=(400, t_k528[4] + 4), xytext=(320, 215),
                 fontsize=7.8, color=STEEL, ha="center",
                 arrowprops=dict(arrowstyle="->", color=STEEL, lw=0.85))
    ax1.annotate(r"11.8$\times$ / 12.3$\times$", xy=(800, t_k528[6] + 4), xytext=(695, 225),
                 fontsize=7.8, color=STEEL, ha="center",
                 arrowprops=dict(arrowstyle="->", color=STEEL, lw=0.85))
    ax1.annotate(r"55.4 s (13.7$\times$)" + "\n" + r"52.1 s (14.5$\times$)",
                 xy=(1000, t_k400[-1] + 5), xytext=(885, 310),
                 fontsize=8.0, color=TEAL, fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0))

    ax1.set_xticks([32, 200, 400, 600, 800, 1000])
    ax1.set_xticklabels(["32", "200", "400", "600", "800", "1,000"])
    ax1.set_xlim(0, 1060)
    ax1.set_ylim(-10, 825)
    ax1.set_xlabel("Number of Input Views $N$ (A800-80GB, BF16)")
    ax1.set_ylabel(r"End-to-End Latency (s) $\downarrow$")
    ax1.set_title("(a) End-to-End Inference Scaling up to 1.04M Tokens", loc="left", pad=7)
    ax1.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax1.legend(loc="upper left")

    # (b) Split Right Panel: N=1,000 Breakdown + N=400 Step-by-Step Acceleration
    gs_r = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[0.9, 1.15], hspace=0.58)

    ax2a = fig.add_subplot(gs_r[0, 0])
    lbl_a = ["VGGT-1B", "Ours ($K=528$)", "Ours ($K=400$)"]
    g24_1k = np.array([g_vggt[-1], g_k528[-1], g_k400[-1]])
    fix_1k = np.array([t_vggt[-1] - g_vggt[-1], t_k528[-1] - g_k528[-1], t_k400[-1] - g_k400[-1]])
    y_a = np.arange(3)[::-1]

    ax2a.barh(y_a, fix_1k, height=0.54, color="#A6ACAF", label="Fixed Backbone (~29 s)", zorder=3)
    ax2a.barh(y_a, g24_1k, left=fix_1k, height=0.54, color=[INK, STEEL, TEAL], alpha=0.90,
              label="24L Global Attention", zorder=3)
    tags = [
        "757.9 s (Global: 728.8 s)",
        "55.4 s (Global: 26.5 s, 27.5×)",
        "52.1 s (Global: 23.0 s, 31.7×)",
    ]
    for i, (tot, tag, col) in enumerate(zip(fix_1k + g24_1k, tags, [INK, STEEL, TEAL])):
        if i == 0:
            ax2a.text(tot - 16, y_a[i], tag, va="center", ha="right", fontsize=7.4, color="white", zorder=5)
        else:
            ax2a.text(tot + 14, y_a[i], tag, va="center", ha="left", fontsize=7.5, color=col, zorder=5)

    ax2a.set_yticks(y_a)
    ax2a.set_yticklabels(lbl_a)
    ax2a.set_xlim(0, 810)
    ax2a.set_ylim(-0.6, 2.7)
    ax2a.set_xlabel(r"Latency at $N=1{,}000$ (s) $\downarrow$")
    ax2a.set_title("(b) Wall-Clock Breakdown & Kernel Optimization", loc="left", pad=18)
    ax2a.grid(axis="x", color=GRID, lw=0.7, zorder=0)
    ax2a.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2, fontsize=7.2)

    ax2b = fig.add_subplot(gs_r[1, 0])
    stages = [
        "VGGT-1B (Dense)",
        "+ Bi-Delta (16L)",
        "+ Block-Sparse (8L, PyTorch)",
        "+ Fused Triton Kernels (K=528)",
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
    cols_b = [INK, GRAY_MID, "#7393B3", STEEL, TEAL]
    y_b = np.arange(len(stages))[::-1]
    bars = ax2b.barh(y_b, vals_400, height=0.58, color=cols_b, alpha=0.92, zorder=3)
    for bar, val, vr, col in zip(bars, vals_400, vrams_400, cols_b):
        spd = vals_400[0] / val
        ax2b.text(val + 2.0, bar.get_y() + bar.get_height() / 2,
                  f"{val:.1f} s ({spd:.2f}×) · {vr:.1f} GB",
                  va="center", ha="left", fontsize=7.4,
                  color=col if col in (STEEL, TEAL) else GRAY_DARK)

    ax2b.set_yticks(y_b)
    ax2b.set_yticklabels(stages, fontsize=7.8)
    ax2b.set_xlim(0, 178)
    ax2b.set_xlabel(r"Latency at $N=400$ (s) $\downarrow$ & Peak VRAM")
    ax2b.grid(axis="x", color=GRID, lw=0.7, zorder=0)

    out = FIG_DIR / "paper_fig_scaling.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.06)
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
        1, 2, figsize=(13.2, 4.15), gridspec_kw={"width_ratios": [1.02, 1.12], "wspace": 0.28}
    )

    items = [
        ("Bi-Delta + RMSNorm", s1["mesa_256_gated_rms"]["val_rel_mse"], s1["mesa_256_gated_rms"]["val_cos"], TERRA),
        ("Additive Linear (PolaFormer)", s1["polaformer"]["val_rel_mse"], s1["polaformer"]["val_cos"], GRAY_MID),
        ("Bi-Delta (D=128, NoPE)", s1["mesa_128_nope"]["val_rel_mse"], s1["mesa_128_nope"]["val_cos"], "#8E9AAF"),
        ("Bi-Delta (D=128, GatedRoPE)", s1["mesa_128_gatedrope"]["val_rel_mse"], s1["mesa_128_gatedrope"]["val_cos"], "#6C8EAD"),
        ("Bi-Delta (D=256, Softmax Map)", s1["mesa_256_softmax"]["val_rel_mse"], s1["mesa_256_softmax"]["val_cos"], "#4F7CAC"),
        ("Bi-Delta (D=128, FullRoPE)", s1["mesa_128_fullrope"]["val_rel_mse"], s1["mesa_128_fullrope"]["val_cos"], STEEL),
        ("Multi-Len Bi-Delta (D=128)", 0.0338, 0.9830, "#2A6F7F"),
        ("Multi-Len Bi-Delta (D=256)", 0.0309, 0.9846, TEAL),
    ]
    y1 = np.arange(len(items))[::-1]
    mses = [x[1] for x in items]
    coss = [x[2] for x in items]
    cols = [x[3] for x in items]

    bars = ax1.barh(y1, mses, height=0.58, color=cols, alpha=0.92, zorder=3)
    for bar, mse, cos, col in zip(bars, mses, coss, cols):
        ax1.text(mse + 0.008, bar.get_y() + bar.get_height() / 2,
                 f"{mse:.4f} (Cos {cos:.3f})", va="center", ha="left", fontsize=7.4,
                 color=col if col in (TERRA, TEAL, STEEL) else GRAY_DARK)

    ax1.text(0.55, 0.36,
             "Note: Omitting inverse-Gram\nwhitening diverges to\nRel-MSE = 290.3 (Cos 0.686).\n\nFinal Bi-Delta reduces error\nby 7.72× vs. PolaFormer.",
             transform=ax1.transAxes, fontsize=7.4, color=INK, va="center", ha="left",
             bbox=dict(boxstyle="square,pad=0.35", fc="#F8F9FA", ec="#CCCCCC", lw=0.75))

    ax1.set_yticks(y1)
    ax1.set_yticklabels([x[0] for x in items], fontsize=7.9)
    ax1.set_xlim(0, 0.63)
    ax1.set_xlabel(r"Stage-1 Attention Transfer Rel-MSE $\downarrow$")
    ax1.set_title("(a) Low-Rank Operator Ablation (16 Layers)", loc="left", pad=7)
    ax1.grid(axis="x", color=GRID, lw=0.7, zorder=0)

    # (b) Accuracy-Latency Frontier on TUM Long Office (200 views)
    pts = [
        ("VGGT-1B", sc1000["vggt_1b_dense"]["200"]["sec"], base["office_s2_n200"]["ate_cm"],
         base["office_s2_n200"]["cd_cm"], INK, "o", 70, (34.8, 5.95), "right"),
        ("Additive Linear + Dense-8", 15.12, 4.96, 17.07, GRAY_MID, "s", 60, (17.5, 6.25), "left"),
        ("Frame-Sparse (k=48)", 10.37, 6.85, 16.43, OCHRE, "^", 65, (13.3, 7.55), "left"),
        ("Frame-Sparse (k=32)", 9.27, 9.97, 16.75, "#999999", "v", 60, (12.2, 9.95), "left"),
        ("Bi-Delta + Dense-8", 16.41, d8["office_s2_n200"]["ate_cm"], d8["office_s2_n200"]["cd_cm"],
         "#5B84B1", "D", 62, (20.8, 4.78), "left"),
        ("Ours (K=528)", sc1000["mesa256_msa2_k528_tritonv4_chunkq"]["200"]["sec"],
         k528["office_s2_n200"]["ate_cm"], k528["office_s2_n200"]["cd_cm"],
         STEEL, "*", 190, (16.5, 3.05), "left"),
        ("Ours (K=400)", sc1000["mesa256_msa2_k400_tritonv4_chunkq"]["200"]["sec"],
         k400["office_s2_n200"]["ate_cm"], k400["office_s2_n200"]["cd_cm"],
         TEAL, "P", 95, (5.6, 2.95), "left"),
    ]

    ax2.plot([9.27, 10.37, 15.12, 33.33], [9.97, 6.85, 4.96, 3.68],
             ":", color=GRAY_MID, lw=1.3, label="Additive Linear / Frame-Sparse", zorder=2)
    ax2.plot([8.86, 9.14, 16.41, 33.33], [4.16, 4.19, 3.93, 3.68],
             "--", color=STEEL, lw=1.5, label="Bi-Delta + Block-Sparse (Ours)", zorder=3)

    for name, lx, ay, cd, col, mk, sz, (tx, ty), ha in pts:
        ax2.scatter(lx, ay, s=sz, color=col, marker=mk, edgecolors="white", linewidths=0.7, zorder=6)
        lbl = f"{name}\n({ay:.2f} cm, CD {cd:.1f})"
        ax2.annotate(lbl, xy=(lx, ay), xytext=(tx, ty), fontsize=7.2, color=col, ha=ha, va="center",
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.8), zorder=7)

    ax2.set_xlim(4.8, 35.6)
    ax2.set_ylim(2.2, 10.8)
    ax2.set_xlabel(r"A800 Latency at $N=200$ (s) $\downarrow$")
    ax2.set_ylabel(r"Sim(3) Trajectory ATE (cm) $\downarrow$")
    ax2.set_title("(b) Accuracy–Latency Trade-off on Long Office (200 Views)", loc="left", pad=7)
    ax2.grid(True, color=GRID, lw=0.7, zorder=0)
    ax2.legend(loc="upper right")

    out = FIG_DIR / "paper_fig_ablation.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out


def main() -> None:
    setup_style()
    for fn in (plot_spectral, plot_7scenes, plot_scaling, plot_ablation):
        p = fn()
        print(f"Generated {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
