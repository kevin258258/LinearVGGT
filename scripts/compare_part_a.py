#!/usr/bin/env python3
"""Generate Part A side-by-side comparison figures and summary tables (COLMAP vs VGGT)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_scene_comparison(
    scene_label: str,
    colmap_json: Path,
    colmap_npz: Path | None,
    vggt_json: Path,
    vggt_npz: Path,
    out_path: Path,
):
    c_res = json.loads(colmap_json.read_text(encoding="utf-8"))
    v_res = json.loads(vggt_json.read_text(encoding="utf-8"))
    v_data = np.load(vggt_npz)

    gt_pos = v_data["gt_c2w"][:, :3, 3]
    v_pos = v_data["aligned_pos"]

    has_c = colmap_npz is not None and colmap_npz.exists()
    if has_c:
        c_data = np.load(colmap_npz)
        c_pos = c_data["aligned_pos"]
        c_reg_idx = c_data["reg_idx"]
        c_gt_sub = c_data["gt_c2w"][:, :3, 3]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=150)

    # Panel 1: Top-down X-Z trajectory
    ax = axes[0]
    ax.plot(gt_pos[:, 0], gt_pos[:, 2], "k-", linewidth=2.2, label="Ground Truth", zorder=2)
    ax.plot(v_pos[:, 0], v_pos[:, 2], "b--o", markersize=2.5, linewidth=1.4, label=f"VGGT ({v_res['registered_views']}/{v_res['num_views']})", zorder=3)
    if has_c:
        ax.scatter(c_pos[:, 0], c_pos[:, 2], c="red", s=22, marker="^", label=f"COLMAP ({c_res['registered_views']}/{c_res['num_views']})", zorder=4)
    ax.scatter(gt_pos[0, 0], gt_pos[0, 2], c="lime", edgecolors="black", s=55, zorder=5, label="Start (Frame 0)")
    ax.set_title("Camera Trajectory Top-Down (X-Z)")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Z (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 2: Side X-Y trajectory
    ax = axes[1]
    ax.plot(gt_pos[:, 0], gt_pos[:, 1], "k-", linewidth=2.2, label="Ground Truth")
    ax.plot(v_pos[:, 0], v_pos[:, 1], "b--o", markersize=2.5, linewidth=1.4, label="VGGT")
    if has_c:
        ax.scatter(c_pos[:, 0], c_pos[:, 1], c="red", s=22, marker="^", label="COLMAP")
    ax.set_title("Camera Trajectory Side (X-Y)")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 3: Per-frame translation error (cm)
    ax = axes[2]
    v_err = np.linalg.norm(v_pos - gt_pos, axis=-1) * 100.0
    ax.plot(np.arange(len(v_err)), v_err, "b-o", markersize=2.5, linewidth=1.4, label=f"VGGT (RMSE={v_res['pose']['ate_rmse_m']*100:.2f} cm)")
    if has_c and "ate_rmse_m" in c_res["pose"]:
        c_err = np.linalg.norm(c_pos - c_gt_sub, axis=-1) * 100.0
        ax.scatter(c_reg_idx, c_err, c="red", s=24, marker="^", label=f"COLMAP reg. (RMSE={c_res['pose']['ate_rmse_m']*100:.2f} cm)")
    ax.set_title("Per-Frame Translation Error (cm)")
    ax.set_xlabel("View Index")
    ax.set_ylabel("Translation Error (cm)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.suptitle(f"Part A Baseline Comparison: {scene_label}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--colmap-dir", type=Path, required=True)
    parser.add_argument("--vggt-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for v_json in sorted(args.vggt_dir.glob("metrics_*.json")):
        v_res = json.loads(v_json.read_text(encoding="utf-8"))
        tag = v_json.stem.replace("metrics_", "")
        v_npz = args.vggt_dir / f"poses_{tag}.npz"

        # Match COLMAP by scene + num_views (handles compact base_stride=5 vs raw stride)
        c_matches = [
            p for p in args.colmap_dir.glob(f"colmap_{v_res['scene']}_*_n{v_res['num_views']}.json")
        ]
        c_json = c_matches[0] if c_matches else None

        rows.append(v_res)
        if c_json is not None:
            c_res = json.loads(c_json.read_text(encoding="utf-8"))
            rows.append(c_res)
            c_tag = c_json.stem.replace("colmap_", "")
            c_npz = args.colmap_dir / f"colmap_poses_{c_tag}.npz"
            if v_npz.exists():
                plot_scene_comparison(
                    f"{v_res['scene']} (N={v_res['num_views']})",
                    c_json,
                    c_npz if c_npz.exists() else None,
                    v_json,
                    v_npz,
                    args.out_dir / f"compare_{v_res['scene']}_n{v_res['num_views']}.png",
                )

    # Write clean Markdown summary table
    md_lines = [
        "| Scene | Method | Reg. Views | ATE RMSE (cm) ↓ | AUC@30 (%) ↑ | Acc (cm) ↓ | Comp (cm) ↓ | Chamfer (cm) ↓ | Time (ms) ↓ | VRAM (GB) ↓ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        ate = f"{r['pose']['ate_rmse_m']*100:.2f}" if isinstance(r["pose"].get("ate_rmse_m"), (int, float)) else "FAIL"
        auc = f"{r['pose']['auc@30']:.2f}" if isinstance(r["pose"].get("auc@30"), (int, float)) else "FAIL"
        g = r.get("geometry", {})
        acc = f"{g['accuracy_mean_m']*100:.2f}" if isinstance(g.get("accuracy_mean_m"), (int, float)) else "-"
        comp = f"{g['completeness_mean_m']*100:.2f}" if isinstance(g.get("completeness_mean_m"), (int, float)) else "-"
        cham = f"{g['chamfer_mean_m']*100:.2f}" if isinstance(g.get("chamfer_mean_m"), (int, float)) else "-"
        md_lines.append(
            f"| `{r['scene']}` (N={r['num_views']}) | {r['method']} | "
            f"{r['registered_views']}/{r['num_views']} ({r['registration_rate']*100:.1f}%) | "
            f"{ate} | {auc} | {acc} | {comp} | {cham} | "
            f"{r['cost']['inference_ms']:.1f} | {r['cost']['peak_vram_gb']:.2f} |"
        )

    table_path = args.out_dir / "part_a_summary.md"
    table_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(table_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
