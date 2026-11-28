#!/usr/bin/env python3
"""Plot real NVIDIA H20 VGGT-1B component-level latency & VRAM scaling curves."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parent.parent
    report_path = root / "outputs" / "smoke_test" / "smoke_report.json"
    data = json.loads(report_path.read_text(encoding="utf-8"))
    prof = data["profiling"]

    ns = sorted(int(k) for k in prof.keys())
    patch = [prof[str(n)]["patch_embed"] / 1000.0 for n in ns]
    frame = [prof[str(n)]["frame_attn"] / 1000.0 for n in ns]
    glob = [prof[str(n)]["global_attn"] / 1000.0 for n in ns]
    heads = [prof[str(n)]["heads"] / 1000.0 for n in ns]
    total = [prof[str(n)]["total"] / 1000.0 for n in ns]
    pct = [prof[str(n)]["global_attn_pct"] for n in ns]
    vram = [prof[str(n)]["peak_vram_gb"] for n in ns]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)

    # Panel 1: Stacked latency breakdown
    ax = axes[0]
    x = np.arange(len(ns))
    w = 0.6
    b1 = np.array(patch)
    b2 = np.array(frame)
    b3 = np.array(heads)
    b4 = np.array(glob)
    ax.bar(x, b1, w, label="DINOv2 PatchEmbed", color="#4c72b0")
    ax.bar(x, b2, w, bottom=b1, label="24x Frame Attn", color="#55a868")
    ax.bar(x, b3, w, bottom=b1 + b2, label="Camera+DPT Heads", color="#c44e52")
    ax.bar(x, b4, w, bottom=b1 + b2 + b3, label="24x Global Attn (O(N^2))", color="#dd8452")
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("Number of Views (N)")
    ax.set_ylabel("Latency (s)")
    ax.set_title("H20 Inference Breakdown (BF16, 350x518)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 2: Global Attention share (%) vs N
    ax = axes[1]
    ax.plot(ns, pct, "o-", color="#dd8452", linewidth=2.2, markersize=6)
    for n, p in zip(ns, pct):
        ax.annotate(f"{p:.1f}%", (n, p), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.axhline(50.0, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_ylim(30, 100)
    ax.set_xlabel("Number of Views (N)")
    ax.set_ylabel("Global Attention Share of Total Latency (%)")
    ax.set_title("Quadratic Bottleneck Dominance")
    ax.grid(True, alpha=0.3)

    # Panel 3: Peak VRAM vs N
    ax = axes[2]
    ax.plot(ns, vram, "s-", color="#4c72b0", linewidth=2.2, markersize=6, label="VGGT-1B Peak VRAM")
    ax.axhline(24.0, color="red", linestyle="--", linewidth=1.2, label="24 GB Consumer GPU Limit")
    for n, v in zip(ns, vram):
        ax.annotate(f"{v:.1f}G", (n, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.set_xlabel("Number of Views (N)")
    ax.set_ylabel("Peak GPU Memory (GB)")
    ax.set_title("Peak VRAM Scaling on NVIDIA H20 (95 GB)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.suptitle("VGGT-1B Real Hardware Profiling on NVIDIA H20 (BF16, Flash/SDPA)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_path = root / "outputs" / "smoke_test" / "vggt_h20_profiling.png"
    plt.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
