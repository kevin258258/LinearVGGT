#!/usr/bin/env python3
"""Generate publication-quality Part E ablation & Pareto scaling plots from exact eval JSONs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
ORIG_DIR = REPO / "outputs" / "baseline_vggt"
HYB_DIR = REPO / "outputs" / "eval_hybrid"
OUT_DIR = REPO / "outputs" / "part_e_summary"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_metric(rdir: Path, scene: str, n: int) -> dict:
    for p in rdir.glob("metrics_*.json"):
        d = json.loads(p.read_text())
        if d["scene"] == scene and d["num_views"] == n:
            return d
    raise FileNotFoundError(f"Missing {scene} N={n} in {rdir}")


def main() -> None:
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    scenes = [
        ("7-Scenes\nheads (32)", "heads_seq-01", 32),
        ("TUM\nfr1_desk (32)", "rgbd_dataset_freiburg1_desk", 32),
        ("TUM office\nsparse (32)", "rgbd_dataset_freiburg3_long_office_household", 32),
        ("TUM office\ndense (100)", "rgbd_dataset_freiburg3_long_office_household", 100),
        ("TUM office\nlong (200)", "rgbd_dataset_freiburg3_long_office_household", 200),
    ]

    # ---------- Figure 1: Layer Selection Ablation & Operator Shootout ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.4), dpi=200)

    x = np.arange(len(scenes))
    w = 0.20

    layer_methods = [
        ("VGGT-1B (24 Softmax)", ORIG_DIR, "#2B3A67"),
        ("Spectral-5 (L11-L15) [Ours]", HYB_DIR / "hedgehog_spectral5_r16", "#00897B"),
        ("Uniform-5 (L2,7,12,17,22)", HYB_DIR / "abl_hedgehog_uniform5_r16", "#F57C00"),
        ("Reverse-5 (L0,1,21,22,23)", HYB_DIR / "abl_hedgehog_reverse5_r16", "#C62828"),
    ]
    for i, (label, rdir, color) in enumerate(layer_methods):
        vals = [load_metric(rdir, sc, n)["pose"]["auc@30"] for _, sc, n in scenes]
        bars = ax1.bar(x + (i - 1.5) * w, vals, width=w, label=label, color=color, alpha=0.92)
        if i in (1, 2):
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color=color, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in scenes], fontsize=9.5)
    ax1.set_ylabel("Pose AUC@30 (%) ↑")
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) Layer-Selection Ablation (Same 5 Softmax Budget, ~3.0× @ N=200)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower left", fontsize=8.5, framealpha=0.92)

    op_methods = [
        ("VGGT-1B (24 Softmax)", ORIG_DIR, "#2B3A67"),
        ("PolaFormer + Spectral-5 (0.10M)", HYB_DIR / "polaformer_spectral5_r16", "#1E88E5"),
        ("Hedgehog + Spectral-5 (2.57M)", HYB_DIR / "hedgehog_spectral5_r16", "#00897B"),
        ("ELU+1 + Spectral-5 (0.04M)", HYB_DIR / "abl_elu_spectral5_r16", "#8E24AA"),
    ]
    for i, (label, rdir, color) in enumerate(op_methods):
        vals = [load_metric(rdir, sc, n)["pose"]["auc@30"] for _, sc, n in scenes]
        bars = ax2.bar(x + (i - 1.5) * w, vals, width=w, label=label, color=color, alpha=0.92)
        if i == 1:
            for b, v in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=color, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels([s[0] for s in scenes], fontsize=9.5)
    ax2.set_ylabel("Pose AUC@30 (%) ↑")
    ax2.set_ylim(72, 100)
    ax2.set_title("(b) Linear Operator Comparison on Spectral-5 (Zoomed 72%–100%)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8.5, framealpha=0.92)

    plt.tight_layout()
    fig1_path = OUT_DIR / "part_e_ablation_comparison.png"
    plt.savefig(fig1_path)
    plt.close(fig)

    # ---------- Figure 2: Latency Scaling & N=200 Accuracy-Speed Pareto ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=200)

    ns = [32, 100, 200]
    sc_off = "rgbd_dataset_freiburg3_long_office_household"
    t_orig = [load_metric(ORIG_DIR, sc_off, n)["cost"]["inference_ms"] / 1000.0 for n in ns]
    t_s8 = [load_metric(HYB_DIR / "flagship_polaformer_spectral8_r24", sc_off, n)["cost"]["inference_ms"] / 1000.0 for n in ns]
    t_pola = [load_metric(HYB_DIR / "polaformer_spectral5_r16", sc_off, n)["cost"]["inference_ms"] / 1000.0 for n in ns]
    t_hh = [load_metric(HYB_DIR / "hedgehog_spectral5_r16", sc_off, n)["cost"]["inference_ms"] / 1000.0 for n in ns]

    ax1.plot(ns, t_orig, "o-", color="#2B3A67", linewidth=2.4, markersize=7, label="VGGT-1B (24 Softmax)")
    ax1.plot(ns, t_s8, "*-", color="#D81B60", linewidth=2.4, markersize=10, label="Flagship PolaFormer + Spectral-8 (93.2% AUC)")
    ax1.plot(ns, t_pola, "s-", color="#1E88E5", linewidth=2.0, markersize=6, label="PolaFormer + Spectral-5 (86.2% AUC)")
    ax1.plot(ns, t_hh, "^--", color="#00897B", linewidth=1.8, markersize=6, label="Hedgehog + Spectral-5 (86.7% AUC)")

    # Annotate speedups at N=200 for both Spectral-8 and Spectral-5
    ax1.annotate(
        f"2.25× faster (near-lossless)\n({t_orig[-1]:.1f}s → {t_s8[-1]:.1f}s)",
        xy=(200, t_s8[-1]),
        xytext=(108, 39.5),
        fontsize=8.5,
        fontweight="bold",
        color="#AD1457",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D81B60", alpha=0.9),
        arrowprops=dict(arrowstyle="->", color="#D81B60", lw=1.3),
    )
    ax1.annotate(
        f"2.96× faster\n({t_orig[-1]:.1f}s → {t_hh[-1]:.1f}s)",
        xy=(200, t_hh[-1]),
        xytext=(124, 28.5),
        fontsize=8.5,
        fontweight="bold",
        color="#00695C",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#00897B", alpha=0.9),
        arrowprops=dict(arrowstyle="->", color="#00897B", lw=1.2),
    )

    ax1.set_xlabel("Number of Input Views N (392×518 on NVIDIA H20)")
    ax1.set_ylabel("End-to-End Inference Latency (s) ↓")
    ax1.set_title("(a) End-to-End Latency Scaling on TUM fr3_long_office")
    ax1.set_xticks(ns)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.3, framealpha=0.94)

    pareto_pts = [
        ("VGGT-1B (24S)\n94.4% @ 56.1s", ORIG_DIR, "#2B3A67", "o", 110, (-55, -34)),
        ("Flagship PolaFormer + Spectral-8\n93.2% @ 24.9s (2.25×)", HYB_DIR / "flagship_polaformer_spectral8_r24", "#D81B60", "*", 230, (10, -4)),
        ("Hedgehog + Spectral-5 (86.7%, 2.96×)", HYB_DIR / "hedgehog_spectral5_r16", "#00897B", "^", 100, (10, -3)),
        ("PolaFormer + Spectral-5 (86.2%, 2.92×)", HYB_DIR / "polaformer_spectral5_r16", "#1E88E5", "s", 95, (10, -16)),
        ("ELU+1 + Spectral-5 (84.5%, 3.00×)", HYB_DIR / "abl_elu_spectral5_r16", "#8E24AA", "D", 90, (10, -28)),
        ("Hedgehog + Uniform-5 (10.8%)", HYB_DIR / "abl_hedgehog_uniform5_r16", "#F57C00", "X", 100, (10, 3)),
        ("Hedgehog + Reverse-5 (5.3%)", HYB_DIR / "abl_hedgehog_reverse5_r16", "#C62828", "v", 100, (10, -10)),
    ]
    # Draw Pareto frontier dashed line connecting (Hedgehog-S5 -> Flagship-S8 -> VGGT-1B)
    pf_dirs = [HYB_DIR / "hedgehog_spectral5_r16", HYB_DIR / "flagship_polaformer_spectral8_r24", ORIG_DIR]
    pf_x = [load_metric(d, sc_off, 200)["cost"]["inference_ms"] / 1000.0 for d in pf_dirs]
    pf_y = [load_metric(d, sc_off, 200)["pose"]["auc@30"] for d in pf_dirs]
    ax2.plot(pf_x, pf_y, "--", color="#546E7A", linewidth=1.4, alpha=0.75, zorder=2, label="Pareto Frontier")

    for label, rdir, color, marker, sz, offset in pareto_pts:
        m = load_metric(rdir, sc_off, 200)
        lat = m["cost"]["inference_ms"] / 1000.0
        auc = m["pose"]["auc@30"]
        ax2.scatter(lat, auc, s=sz, color=color, marker=marker, zorder=5, edgecolors="white", linewidths=0.8)
        ax2.annotate(label, xy=(lat, auc), xytext=offset, textcoords="offset points",
                     fontsize=8.2, fontweight="bold", color=color)

    ax2.set_xlabel("End-to-End Inference Latency at N=200 (s) ↓")
    ax2.set_ylabel("Pose AUC@30 at N=200 (%) ↑")
    ax2.set_title("(b) Accuracy–Latency Pareto Frontier (TUM fr3_long_office, N=200)")
    ax2.set_xlim(12, 62)
    ax2.set_ylim(0, 103)
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    fig2_path = OUT_DIR / "part_e_pareto_scaling.png"
    plt.savefig(fig2_path)
    plt.close(fig)

    print(f"Saved:\n  {fig1_path}\n  {fig2_path}")


if __name__ == "__main__":
    main()
