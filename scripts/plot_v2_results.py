#!/usr/bin/env python3
"""Generate Swiss Editorial 300-DPI figures for LinearVGGT v2 / v2.1.

Reads verified exact-stride (s2_n200) JSON metrics from outputs/eval_v2/,
outputs/eval_v2_1/, outputs/baseline_vggt/, and outputs/eval_hybrid/, plus
dedicated NVIDIA A800 scaling benchmarks, and saves:
  1) report/figures/fig_v2_triton_scaling.png
  2) report/figures/fig_v2_pareto_spectral.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import numpy as np

REPO = Path(__file__).resolve().parent.parent
EVAL_V2 = REPO / "outputs" / "eval_v2"
EVAL_V2_1 = REPO / "outputs" / "eval_v2_1"
ORIG_DIR = REPO / "outputs" / "baseline_vggt"
HYB_DIR = REPO / "outputs" / "eval_hybrid"
FIG_DIR = REPO / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Swiss Editorial Palette (matching report/tex_zh/main.tex)
CHARCOAL = "#0F172A"
COBALT = "#2563EB"
TEAL = "#0D9488"
CRIMSON = "#E11D48"
AMBER = "#D97706"
SLATE = "#64748B"
LIGHT_SLATE = "#CBD5E1"
GRID_COLOR = "#E2E8F0"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Noto Sans"],
        "font.size": 10.0,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": CHARCOAL,
        "axes.labelsize": 10.0,
        "axes.labelcolor": CHARCOAL,
        "axes.edgecolor": LIGHT_SLATE,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": LIGHT_SLATE,
        "legend.framealpha": 0.96,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_triton_scaling() -> Path:
    scaling = load_json(EVAL_V2 / "a800_triton_scaling_n100_400.json")
    ns = np.array([100, 200, 300, 400])

    t_vggt = np.array([scaling["VGGT-1B (24 Dense)"][str(n)]["sec"] for n in ns])
    t_dense8 = np.array([scaling["V2 Dense-8 (Triton Pola)"][str(n)]["sec"] for n in ns])
    t_sp48 = np.array([scaling["V2 Sparse-48 (Full Triton)"][str(n)]["sec"] for n in ns])
    t_sp32 = np.array([scaling["V2 Sparse-32 (Full Triton)"][str(n)]["sec"] for n in ns])

    fig = plt.figure(figsize=(15.0, 5.5), dpi=300)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.16, 1.0], wspace=0.28)

    # ==================== Panel (a): N=100..400 Scaling Curves ====================
    ax1 = fig.add_subplot(gs[0, 0])

    ax1.fill_between(ns, t_sp32, t_vggt, color="#EFF6FF", alpha=0.65, zorder=1)

    ax1.plot(ns, t_vggt, "o-", color=CHARCOAL, lw=2.5, ms=7, zorder=4,
             label=r"VGGT-1B (24 Dense Softmax, $O(N^2)$)")
    ax1.plot(ns, t_dense8, "s--", color=SLATE, lw=2.1, ms=6.5, zorder=4,
             label=r"v2 Dense-8 (16 Triton Pola + 8 Dense)")
    ax1.plot(ns, t_sp48, "^-", color=COBALT, lw=2.6, ms=7.5, zorder=5,
             label=r"v2 Sparse-48 (Full Triton, $O(N)$)")
    ax1.plot(ns, t_sp32, "D-", color=TEAL, lw=2.5, ms=6.8, zorder=5,
             label=r"v2 Sparse-32 (Full Triton, $O(N)$)")

    # Vertical reference line at N=200
    ax1.axvline(200, color=LIGHT_SLATE, linestyle=":", lw=1.1, zorder=2)

    # N=200 callout cleanly in open upper-left space (zero line crossings)
    ax1.annotate(
        "N=200 Crossover:\n2.92× (Sp-48) / 3.26× (Sp-32)",
        xy=(200, t_sp48[1] + 0.8), xytext=(105, 58.0),
        fontsize=8.3, fontweight="bold", color=COBALT, ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.30", fc="#F8FAFC", ec=COBALT, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=COBALT, lw=1.1, connectionstyle="arc3,rad=0.12"),
        zorder=6,
    )

    # Endpoint callouts at N=400 — cleanly spaced in right margin / open vertical slots
    ax1.annotate(
        "109.5 s\n(1.00×)",
        xy=(400, t_vggt[-1]), xytext=(362, 108.5),
        fontsize=8.6, fontweight="bold", color=CHARCOAL, ha="right", va="center",
    )
    ax1.annotate(
        "46.6 s (2.35×)",
        xy=(400, t_dense8[-1]), xytext=(385, 58.5),
        fontsize=8.6, fontweight="bold", color=SLATE, ha="right", va="center",
        arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.0, alpha=0.8),
    )
    ax1.annotate(
        "20.8 s — 5.27× faster",
        xy=(400, t_sp48[-1]), xytext=(284, 41.5),
        fontsize=8.6, fontweight="bold", color=COBALT, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=COBALT, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=COBALT, lw=1.3, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )
    ax1.annotate(
        "18.6 s — 5.88× faster",
        xy=(400, t_sp32[-1]), xytext=(325, 6.2),
        fontsize=8.6, fontweight="bold", color=TEAL, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=TEAL, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.3, connectionstyle="arc3,rad=0.14"),
        zorder=6,
    )

    ax1.set_xticks(ns)
    ax1.set_xticklabels([f"N={n}" for n in ns], fontweight="bold")
    ax1.set_xlim(85, 422)
    ax1.set_ylim(0, 122)
    ax1.set_xlabel("Number of Input Views (392×518, BF16 on NVIDIA A800-80GB)")
    ax1.set_ylabel("End-to-End Inference Latency (s) ↓")
    ax1.set_title("(a) End-to-End Scaling: Quadratic $O(N^2)$ vs. Linear $O(N)$", pad=10, loc="left")
    ax1.grid(axis="y", color=GRID_COLOR, lw=0.8, zorder=0)
    ax1.legend(loc="upper left", fontsize=8.3)

    # ==================== Panel (b): Split N=200 Breakdown & Triton Micro-Kernels ====================
    gs_right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[1.05, 1.0], hspace=0.50)

    # --- Top subpanel: A800 N=200 End-to-End Latency Comparison ---
    ax2a = fig.add_subplot(gs_right[0, 0])
    e2e_labels = [
        "VGGT-1B\n(24 Dense)",
        "v2 Dense-8\n(Triton Pola)",
        "v2 Sparse-48\n(Full Triton)",
        "v2 Sparse-32\n(Full Triton)",
    ]
    e2e_vals = [t_vggt[1], t_dense8[1], t_sp48[1], t_sp32[1]]
    e2e_spds = [t_vggt[1] / v for v in e2e_vals]
    e2e_cols = [CHARCOAL, SLATE, COBALT, TEAL]

    y_pos = np.arange(len(e2e_labels))[::-1]
    bars = ax2a.barh(y_pos, e2e_vals, height=0.58, color=e2e_cols, alpha=0.93, zorder=3)
    for bar, val, spd, col in zip(bars, e2e_vals, e2e_spds, e2e_cols):
        tag = f"{val:.2f} s  ({spd:.2f}×)"
        ax2a.text(val + 0.7, bar.get_y() + bar.get_height() / 2, tag,
                  va="center", ha="left", fontsize=8.5, fontweight="bold", color=col)

    ax2a.set_yticks(y_pos)
    ax2a.set_yticklabels(e2e_labels, fontsize=8.4, fontweight="bold")
    ax2a.set_xlim(0, 42.5)
    ax2a.set_xlabel("A800 End-to-End Latency at N=200 (s) ↓", fontsize=9.0)
    ax2a.set_title("(b) A800 N=200 Latency & Custom Triton Kernel Speedups", pad=8, loc="left")
    ax2a.grid(axis="x", color=GRID_COLOR, lw=0.8, zorder=0)

    # --- Bottom subpanel: Per-Layer Triton Micro-Kernel Benchmarks (S=200, P=1041, H=16, D=64, BF16) ---
    ax2b = fig.add_subplot(gs_right[1, 0])
    kernels = [
        "PolaFormerLinearCore\n(16 linear layers)",
        "CovisibilitySparseAttn\n(k=48, 8 sparse layers)",
    ]
    pt_ms = np.array([90.95, 407.62])
    tr_ms = np.array([10.69, 278.27])
    k_tags = [
        "10.69 ms  (8.50×, Δ≤6e-5)",
        "278.27 ms  (1.46×, Δ≤4.9e-4)",
    ]

    yk = np.arange(len(kernels))[::-1]
    h = 0.33
    ax2b.barh(yk + h / 2, pt_ms, height=h, color="#94A3B8", label="PyTorch Baseline", zorder=3)
    ax2b.barh(yk - h / 2, tr_ms, height=h, color=CRIMSON, label="Triton Fused Kernel", zorder=3)

    for i in range(len(kernels)):
        ax2b.text(pt_ms[i] + 8, yk[i] + h / 2, f"{pt_ms[i]:.2f} ms",
                  va="center", ha="left", fontsize=8.3, color="#475569", fontweight="bold")
        ax2b.text(tr_ms[i] + 8, yk[i] - h / 2, k_tags[i],
                  va="center", ha="left", fontsize=8.3, color=CRIMSON, fontweight="bold")

    ax2b.set_yticks(yk)
    ax2b.set_yticklabels(kernels, fontsize=8.4, fontweight="bold")
    ax2b.set_xlim(0, 610)
    ax2b.set_xlabel("Single-Layer Kernel Latency at S=200, P=1041 (ms) ↓", fontsize=9.0)
    ax2b.grid(axis="x", color=GRID_COLOR, lw=0.8, zorder=0)
    ax2b.legend(loc="upper right", fontsize=8.0, ncol=2)

    out_path = FIG_DIR / "fig_v2_triton_scaling.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out_path


def plot_pareto_spectral() -> Path:
    m_vggt = load_json(ORIG_DIR / "metrics_rgbd_dataset_freiburg3_long_office_household_s2_n200.json")
    m_v1 = load_json(HYB_DIR / "flagship_polaformer_spectral8_r24" / "metrics_rgbd_dataset_freiburg3_long_office_household_s2_n200.json")
    m_dense8 = load_json(EVAL_V2 / "dense" / "metrics_rgbd_dataset_freiburg3_long_office_household_s2_n200.json")
    m_v2_sp48 = load_json(EVAL_V2 / "sparse48" / "metrics_rgbd_dataset_freiburg3_long_office_household_s2_n200.json")
    m_v21_sp48 = load_json(EVAL_V2_1 / "uniform48" / "metrics_rgbd_dataset_freiburg3_long_office_household_s2_n200.json")
    m_v2_sp32 = load_json(EVAL_V2 / "sparse32" / "metrics_rgbd_dataset_freiburg3_long_office_household_s2_n200.json")
    m_v21_spec32 = load_json(EVAL_V2_1 / "spectral32" / "metrics_rgbd_dataset_freiburg3_long_office_household_s2_n200.json")
    scaling = load_json(EVAL_V2 / "a800_triton_scaling_n100_400.json")

    t_vggt = scaling["VGGT-1B (24 Dense)"]["200"]["sec"]
    t_dense8 = scaling["V2 Dense-8 (Triton Pola)"]["200"]["sec"]
    t_sp48 = scaling["V2 Sparse-48 (Full Triton)"]["200"]["sec"]
    t_sp32 = scaling["V2 Sparse-32 (Full Triton)"]["200"]["sec"]

    data = {
        "VGGT-1B": {
            "ate": m_vggt["pose"]["ate_rmse_m"] * 100.0,
            "auc": m_vggt["pose"]["auc@30"],
            "cd": m_vggt["geometry"]["chamfer_mean_m"] * 100.0,
            "lat_a800": t_vggt,
        },
        "v1 Flagship": {
            "ate": m_v1["pose"]["ate_rmse_m"] * 100.0,
            "auc": m_v1["pose"]["auc@30"],
            "cd": m_v1["geometry"]["chamfer_mean_m"] * 100.0,
            "lat_a800": 15.12,
        },
        "v2 Dense-8": {
            "ate": m_dense8["pose"]["ate_rmse_m"] * 100.0,
            "auc": m_dense8["pose"]["auc@30"],
            "cd": m_dense8["geometry"]["chamfer_mean_m"] * 100.0,
            "lat_a800": t_dense8,
        },
        "v2 Train-Free Sp-48": {
            "ate": 8.30,
            "auc": 87.92,
            "cd": 16.51,
            "lat_a800": 10.58,
        },
        "v2 Sparse-48": {
            "ate": m_v2_sp48["pose"]["ate_rmse_m"] * 100.0,
            "auc": m_v2_sp48["pose"]["auc@30"],
            "cd": m_v2_sp48["geometry"]["chamfer_mean_m"] * 100.0,
            "lat_a800": t_sp48,
        },
        "v2.1 Sparse-48": {
            "ate": m_v21_sp48["pose"]["ate_rmse_m"] * 100.0,
            "auc": m_v21_sp48["pose"]["auc@30"],
            "cd": m_v21_sp48["geometry"]["chamfer_mean_m"] * 100.0,
            "lat_a800": t_sp48,
        },
        "v2 Uniform-32": {
            "ate": m_v2_sp32["pose"]["ate_rmse_m"] * 100.0,
            "auc": m_v2_sp32["pose"]["auc@30"],
            "cd": m_v2_sp32["geometry"]["chamfer_mean_m"] * 100.0,
            "lat_a800": t_sp32,
        },
        "v2.1 Spectral-32": {
            "ate": m_v21_spec32["pose"]["ate_rmse_m"] * 100.0,
            "auc": m_v21_spec32["pose"]["auc@30"],
            "cd": m_v21_spec32["geometry"]["chamfer_mean_m"] * 100.0,
            "lat_a800": t_sp32,
        },
    }

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.0, 5.7), dpi=300,
        gridspec_kw={"width_ratios": [1.02, 1.24], "wspace": 0.26}
    )

    # ==================== Panel (a): ATE RMSE vs A800 Latency Pareto (s2_n200) ====================
    ax1.axvspan(4.8, 12.8, ymin=0.0, ymax=0.45, color="#ECFDF5", alpha=0.55, zorder=0)
    ax1.text(5.2, 2.95, "Strict O(N) Triton Regime\n(2.92×–3.26× @ N=200,\n5.27×–5.88× @ N=400)",
             fontsize=7.6, color="#047857", fontweight="bold", style="italic", va="bottom")

    # Exact A800 Pareto frontier: v2.1 Spectral-32 -> v2 Sparse-48 -> v1 Flagship -> VGGT-1B
    pf_names = ["v2.1 Spectral-32", "v2 Sparse-48", "v1 Flagship", "VGGT-1B"]
    pf_x = [data[k]["lat_a800"] for k in pf_names]
    pf_y = [data[k]["ate"] for k in pf_names]
    ax1.plot(pf_x, pf_y, "--", color=TEAL, lw=1.6, alpha=0.85, zorder=2, label="A800 Pareto Frontier (s2_n200)")

    # Vertical improvement arrow: v2 Train-Free Sp-48 -> v2 Sparse-48 (-17.5% ATE)
    ax1.annotate(
        "",
        xy=(data["v2 Sparse-48"]["lat_a800"] + 0.05, data["v2 Sparse-48"]["ate"] + 0.30),
        xytext=(data["v2 Train-Free Sp-48"]["lat_a800"], data["v2 Train-Free Sp-48"]["ate"] - 0.25),
        arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=1.7, mutation_scale=12),
        zorder=4,
    )
    ax1.text(9.6, 7.65, "−17.5% ATE\n(Sparse FT)",
             fontsize=7.6, fontweight="bold", color=CRIMSON, va="center", ha="right")

    # Subtle improvement indicator at k=32: v2 Uniform-32 -> v2.1 Spectral-32
    ax1.annotate(
        "",
        xy=(data["v2.1 Spectral-32"]["lat_a800"], data["v2.1 Spectral-32"]["ate"] + 0.14),
        xytext=(data["v2 Uniform-32"]["lat_a800"], data["v2 Uniform-32"]["ate"] - 0.12),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.5, mutation_scale=10),
        zorder=4,
    )

    pts = [
        ("VGGT-1B",             CHARCOAL, "o", 105, ( -6,  38), "right"),
        ("v1 Flagship",         "#475569", "s",  90, (  8, -32), "left"),
        ("v2 Dense-8",          SLATE,    "D",  85, ( 26,  10), "left"),
        ("v2 Train-Free Sp-48", AMBER,    "X",  95, ( 22,  14), "left"),
        ("v2 Sparse-48",        CRIMSON,  "*", 260, ( 32, -16), "left"),
        ("v2.1 Sparse-48",      COBALT,   "^", 110, ( 36,  14), "left"),
        ("v2 Uniform-32",       "#94A3B8","v",  90, ( 16,  12), "left"),
        ("v2.1 Spectral-32",    TEAL,     "P", 130, ( 20, -16), "left"),
    ]
    for name, col, mk, sz, (dx, dy), ha in pts:
        d = data[name]
        x_val, y_val = d["lat_a800"], d["ate"]
        spd = t_vggt / x_val
        ax1.scatter(x_val, y_val, s=sz, color=col, marker=mk,
                    edgecolors="white", linewidths=0.85, zorder=6)

        if name == "v2 Sparse-48":
            lbl = f"v2 Sparse-48 (Full Triton)\n{y_val:.2f} cm @ {x_val:.2f} s ({spd:.2f}×)"
            bbox = dict(boxstyle="round,pad=0.25", fc="#FFF1F2", ec=CRIMSON, lw=0.95)
            arrow = dict(arrowstyle="-", color=CRIMSON, lw=0.9, alpha=0.85)
        elif name == "v2.1 Sparse-48":
            lbl = f"v2.1 Sparse-48 (Dual-Mode)\n{y_val:.2f} cm | Best CD {d['cd']:.2f} cm"
            bbox = dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec=COBALT, lw=0.85)
            arrow = dict(arrowstyle="-", color=COBALT, lw=0.85, alpha=0.85)
        elif name == "v2.1 Spectral-32":
            lbl = f"v2.1 Spectral-32 ({spd:.2f}×)\n{y_val:.2f} cm | +2.79 pp AUC@30"
            bbox = dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec=TEAL, lw=0.85)
            arrow = dict(arrowstyle="-", color=TEAL, lw=0.85, alpha=0.85)
        elif name == "VGGT-1B":
            lbl = f"VGGT-1B (Teacher)\n{y_val:.2f} cm @ {x_val:.2f} s (1.00×)"
            bbox = None
            arrow = dict(arrowstyle="-", color=CHARCOAL, lw=0.8, alpha=0.7)
        elif name == "v1 Flagship":
            lbl = f"v1 Flagship (Dense-8)\n{y_val:.2f} cm @ {x_val:.2f} s ({spd:.2f}×)"
            bbox = None
            arrow = dict(arrowstyle="-", color="#475569", lw=0.8, alpha=0.7)
        elif name == "v2 Dense-8":
            lbl = f"v2 Dense-8 (Triton Pola)\n{y_val:.2f} cm @ {x_val:.2f} s ({spd:.2f}×)"
            bbox = None
            arrow = dict(arrowstyle="-", color=SLATE, lw=0.8, alpha=0.7)
        elif name == "v2 Train-Free Sp-48":
            lbl = f"v2 Train-Free Sp-48\n{y_val:.2f} cm @ {x_val:.2f} s ({spd:.2f}×)"
            bbox = None
            arrow = dict(arrowstyle="-", color=AMBER, lw=0.8, alpha=0.75)
        else:
            lbl = f"v2 Uniform-32 ({spd:.2f}×)\n{y_val:.2f} cm | {d['auc']:.2f}% AUC"
            bbox = None
            arrow = dict(arrowstyle="-", color="#64748B", lw=0.8, alpha=0.7)

        ax1.annotate(
            lbl, xy=(x_val, y_val), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.6, fontweight="bold", color=col, ha=ha, va="center",
            bbox=bbox, arrowprops=arrow, zorder=7,
        )

    ax1.set_xlim(4.8, 32.6)
    ax1.set_ylim(2.6, 11.4)
    ax1.set_xlabel("A800 Inference Latency at N=200 (s) ↓")
    ax1.set_ylabel("Sim(3) Trajectory Error ATE RMSE (cm) ↓")
    ax1.set_title("(a) Exact-Stride ATE vs. Latency Pareto (TUM office, s2_n200)", pad=10, loc="left")
    ax1.grid(True, color=GRID_COLOR, lw=0.8, zorder=0)
    ax1.legend(loc="upper right", fontsize=8.0)

    # ==================== Panel (b): Chamfer Distance & Pose AUC@30 Comparison ====================
    methods = [
        "VGGT-1B",
        "v1 Flagship",
        "v2 Dense-8",
        "v2 Train-Free Sp-48",
        "v2 Sparse-48",
        "v2.1 Sparse-48",
        "v2 Uniform-32",
        "v2.1 Spectral-32",
    ]
    short_labels = [
        "VGGT-1B\n(24 Dense)",
        "v1 Flagship\n(Dense-8)",
        "v2 Dense-8\n(Triton)",
        "v2 TF\nSp-48",
        "v2\nSp-48",
        "v2.1\nSp-48",
        "v2 Unif.\nSp-32",
        "v2.1 Spec.\nSp-32",
    ]
    cds = [data[m]["cd"] for m in methods]
    aucs = [data[m]["auc"] for m in methods]

    x = np.arange(len(methods))
    w = 0.36
    gap = 0.02

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color(LIGHT_SLATE)
    ax2_r.spines["right"].set_linewidth(0.9)

    def _cd_col(m: str) -> str:
        if m == "VGGT-1B":
            return CHARCOAL
        if m in ("v2 Sparse-48", "v2.1 Sparse-48"):
            return CRIMSON
        if m == "v2.1 Spectral-32":
            return TEAL
        return COBALT

    def _auc_col(m: str) -> str:
        if m == "VGGT-1B":
            return "#64748B"
        if m in ("v2 Sparse-48", "v2.1 Sparse-48"):
            return "#FDA4AF"
        if m == "v2.1 Spectral-32":
            return "#5EEAD4"
        return "#93C5FD"

    cd_colors = [_cd_col(m) for m in methods]
    auc_colors = [_auc_col(m) for m in methods]

    # Subtle highlight bands for best sparse Chamfer (Sp-48) and extreme-budget Spectral-32 gain
    ax2.axvspan(4 - 0.46, 5 + 0.46, color="#FFF1F2", alpha=0.72, zorder=0)
    ax2.axvspan(7 - 0.46, 7 + 0.46, color="#F0FDFA", alpha=0.80, zorder=0)

    b1 = ax2.bar(x - w / 2 - gap, cds, width=w, color=cd_colors, alpha=0.94, zorder=3)
    b2 = ax2_r.bar(x + w / 2 + gap, aucs, width=w, color=auc_colors, alpha=0.94,
                   edgecolor="white", lw=0.6, zorder=3)

    for bar, val, m in zip(b1, cds, methods):
        col = _cd_col(m) if m in ("v2 Sparse-48", "v2.1 Sparse-48", "v2.1 Spectral-32") else CHARCOAL
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.30, f"{val:.2f}",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)

    for bar, val, m in zip(b2, aucs, methods):
        col = CRIMSON if m in ("v2 Sparse-48", "v2.1 Sparse-48") else (TEAL if m == "v2.1 Spectral-32" else "#334155")
        ax2_r.text(bar.get_x() + bar.get_width() / 2, val + 0.65, f"{val:.1f}%",
                   ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=col)

    # Callout for +2.79 pp AUC@30 jump on Spectral-32 vs Uniform-32 (in clean open white space)
    ax2_r.annotate(
        "+2.79 pp AUC\n(Spectral-32)",
        xy=(7 + w / 2 + gap, aucs[7] + 2.2),
        xytext=(6.65, 99.6),
        fontsize=7.3, fontweight="bold", color=TEAL, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=TEAL, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1, connectionstyle="arc3,rad=-0.18"),
        zorder=6,
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=7.6, fontweight="bold")
    ax2.set_ylabel("3D Chamfer Distance (cm) ↓", color=COBALT, fontweight="bold")
    ax2_r.set_ylabel("Pose AUC@30 (%) ↑", color="#475569", fontweight="bold")
    ax2.set_ylim(0, 24.5)
    ax2_r.set_ylim(68, 106)
    ax2.grid(axis="y", color=GRID_COLOR, lw=0.8, zorder=0)
    ax2.set_title("(b) Exact-Stride 3D Chamfer & Pose AUC@30 (s2_n200)", pad=10, loc="left")

    legend_handles = [
        Patch(facecolor=COBALT, label="Chamfer Distance (cm) ↓ [Left]"),
        Patch(facecolor="#93C5FD", label="Pose AUC@30 (%) ↑ [Right]"),
        Patch(facecolor=CRIMSON, label="v2 / v2.1 Sparse-48 (Best Sparse CD)"),
        Patch(facecolor=TEAL, label="v2.1 Spectral-32 (+2.79 pp AUC @ k=32)"),
    ]
    ax2.legend(handles=legend_handles, loc="upper left", fontsize=7.3, ncol=2, framealpha=0.96)

    out_path = FIG_DIR / "fig_v2_pareto_spectral.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LinearVGGT v2 / v2.1 figures.")
    parser.add_argument("--only", choices=["all", "scaling", "pareto"], default="all")
    args = parser.parse_args()
    setup_style()
    generated = []
    if args.only in ("all", "scaling"):
        generated.append(plot_triton_scaling())
    if args.only in ("all", "pareto"):
        generated.append(plot_pareto_spectral())
    print("Generated:\n" + "\n".join(f"  {p}" for p in generated))


if __name__ == "__main__":
    main()
