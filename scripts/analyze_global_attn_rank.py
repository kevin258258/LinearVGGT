#!/usr/bin/env python3
"""24-Layer Global Attention Spectral Rank (SVD), Entropy & Sparsity Diagnostic for VGGT-1B.

Runs on official bundled scenes (examples/kitchen, examples/room — strictly disjoint from
TUM-RGBD and 7-Scenes evaluation benchmarks) to measure per-layer & per-head:
  1. Normalized Shannon Entropy of Softmax attention rows (low = spiky epipolar matching)
  2. Top-16 and Top-1% attention mass concentration (sparsity)
  3. Roy-Vetterli SVD Effective Rank & 90%-energy rank of A_sub [1024 x L]
  4. Attention routing breakdown: Frame-0 Anchor Sink, Special Tokens (Cam+Reg), Same-Frame, Cross-Frame
  5. Per-layer head-wise heterogeneity (min/mean/max across 16 heads)

Outputs JSON + publication-ready 24-layer profile figure.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
VGGT_REPO = PROJECT_ROOT / "third_party" / "vggt"
sys.path.insert(0, str(VGGT_REPO))

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images


def load_vggt(ckpt_path: Path, device: str) -> VGGT:
    model = VGGT()
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


@torch.no_grad()
def analyze_scene(
    model: VGGT,
    image_paths: list[str],
    scene_name: str,
    device: str,
    dtype: torch.dtype,
    svd_rows: int = 1024,
) -> dict:
    images = load_and_preprocess_images(image_paths).to(device)  # [S, 3, H, W]
    S, _, H, W = images.shape
    images_b = images.unsqueeze(0)  # [1, S, 3, H, W]

    agg = model.aggregator
    num_layers = len(agg.global_blocks)
    layer_stats = {}

    # Hook each global_blocks[l].attn to intercept normalized input x and pos
    hooks = []

    def make_hook(layer_idx: int):
        def hook_fn(module, args, kwargs):
            x = args[0]  # [1, L, C]
            pos = kwargs.get("pos", args[1] if len(args) > 1 else None)
            B, L, C = x.shape
            P = L // S
            H_heads = module.num_heads
            d = module.head_dim

            qkv = module.qkv(x).reshape(B, L, 3, H_heads, d).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            q, k = module.q_norm(q), module.k_norm(k)
            if module.rope is not None and pos is not None:
                q = module.rope(q, pos)
                k = module.rope(k, pos)

            with torch.amp.autocast("cuda", enabled=False):
                # Work in float32 per head for exact entropy & SVD without OOM
                q = q[0].float()  # [H, L, d]
                k = k[0].float()  # [H, L, d]
                scale = d ** -0.5

                # Stratified query subset across all S frames for SVD + exact metrics
                q_idx = torch.linspace(0, L - 1, min(svd_rows, L), device=device).long()
                frame_ids_q = q_idx // P  # [M]
                frame_ids_k = torch.arange(L, device=device) // P  # [L]
                is_special_k = (torch.arange(L, device=device) % P) < agg.patch_start_idx  # [L]
                is_frame0_k = frame_ids_k == 0  # [L]
                same_frame_mask = frame_ids_q[:, None] == frame_ids_k[None, :]  # [M, L]

                entropies = []
                top16_masses = []
                top1pct_masses = []
                eranks = []
                r90s = []
                f0_masses = []
                spec_masses = []
                same_masses = []
                cross_masses = []

                top1pct_k = max(1, int(round(0.01 * L)))
                log_L = float(np.log(L))

                for h in range(H_heads):
                    logits = (q[h, q_idx] @ k[h].T) * scale  # [M, L]
                    attn = torch.softmax(logits, dim=-1)  # [M, L]

                    # 1. Normalized Shannon Entropy in [0, 1]
                    ent = -(attn * torch.log(attn.clamp_min(1e-12))).sum(dim=-1).mean().item() / log_L
                    entropies.append(ent)

                    # 2. Top-k concentration
                    top16 = torch.topk(attn, k=min(16, L), dim=-1).values.sum(dim=-1).mean().item()
                    top1p = torch.topk(attn, k=top1pct_k, dim=-1).values.sum(dim=-1).mean().item()
                    top16_masses.append(top16)
                    top1pct_masses.append(top1p)

                    # 3. Routing breakdown
                    f0_masses.append(attn[:, is_frame0_k].sum(dim=-1).mean().item())
                    spec_masses.append(attn[:, is_special_k].sum(dim=-1).mean().item())
                    same_m = (attn * same_frame_mask).sum(dim=-1).mean().item()
                    same_masses.append(same_m)
                    cross_masses.append(1.0 - same_m)

                    # 4. Exact SVD singular values via M x M Gram matrix G = A @ A^T
                    G = (attn @ attn.T).float()  # [M, M]
                    eigvals = torch.linalg.eigvalsh(G).clamp_min(0.0)
                    svals = torch.sqrt(eigvals)
                    svals = torch.flip(svals, dims=[0])  # descending

                    # Roy-Vetterli effective rank: exp(H(s / sum(s)))
                    p = svals / svals.sum().clamp_min(1e-12)
                    erank = float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item())
                    eranks.append(erank)

                    # 90% spectral energy rank
                    energy = svals ** 2
                    cum = torch.cumsum(energy, dim=0) / energy.sum().clamp_min(1e-12)
                    r90 = int((cum < 0.90).sum().item()) + 1
                    r90s.append(r90)

            layer_stats[layer_idx] = {
                "layer": layer_idx,
                "entropy_mean": round(float(np.mean(entropies)), 4),
                "entropy_min": round(float(np.min(entropies)), 4),
                "entropy_max": round(float(np.max(entropies)), 4),
                "entropy_per_head": [round(float(v), 4) for v in entropies],
                "top16_mean": round(float(np.mean(top16_masses)), 4),
                "top1pct_mean": round(float(np.mean(top1pct_masses)), 4),
                "erank_mean": round(float(np.mean(eranks)), 2),
                "erank_min": round(float(np.min(eranks)), 2),
                "erank_max": round(float(np.max(eranks)), 2),
                "erank_per_head": [round(float(v), 2) for v in eranks],
                "r90_mean": round(float(np.mean(r90s)), 2),
                "r90_max": int(np.max(r90s)),
                "frame0_mass": round(float(np.mean(f0_masses)), 4),
                "special_token_mass": round(float(np.mean(spec_masses)), 4),
                "same_frame_mass": round(float(np.mean(same_masses)), 4),
                "cross_frame_mass": round(float(np.mean(cross_masses)), 4),
            }

        return hook_fn

    for idx, blk in enumerate(agg.global_blocks):
        hooks.append(blk.attn.register_forward_pre_hook(make_hook(idx), with_kwargs=True))

    t0 = time.perf_counter()
    try:
        with torch.amp.autocast("cuda", dtype=dtype):
            _ = agg(images_b)
    finally:
        for h in hooks:
            h.remove()
    torch.cuda.synchronize()
    print(f"[INFO] Analyzed {scene_name} (S={S}, {H}x{W}) across {num_layers} layers in {time.perf_counter() - t0:.2f}s")

    return {
        "scene": scene_name,
        "num_views": S,
        "resolution": [H, W],
        "svd_rows": svd_rows,
        "layers": [layer_stats[i] for i in range(num_layers)],
    }


def plot_profiles(results: list[dict], out_path: Path):
    layers = np.arange(len(results[0]["layers"]))
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=160)
    colors = ["#1f77b4", "#d62728", "#2ca02c"]

    # Panel 1: SVD Effective Rank (Roy-Vetterli)
    ax = axes[0, 0]
    for res, col in zip(results, colors):
        er = [x["erank_mean"] for x in res["layers"]]
        er_max = [x["erank_max"] for x in res["layers"]]
        ax.plot(layers, er, "o-", color=col, linewidth=2.0, label=f"{res['scene']} (mean)")
        ax.plot(layers, er_max, "--", color=col, alpha=0.45, linewidth=1.2, label=f"{res['scene']} (max head)")
    ax.set_title("1. SVD Effective Rank (High = Sharp Matching / Hard to Linearize)")
    ax.set_xlabel("Global Attention Layer Index (0–23)")
    ax.set_ylabel("Effective Rank (out of 1024)")
    ax.set_xticks(layers)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 2: Normalized Attention Entropy
    ax = axes[0, 1]
    for res, col in zip(results, colors):
        ent = [x["entropy_mean"] for x in res["layers"]]
        ent_min = [x["entropy_min"] for x in res["layers"]]
        ax.plot(layers, ent, "s-", color=col, linewidth=2.0, label=f"{res['scene']} (mean)")
        ax.plot(layers, ent_min, "--", color=col, alpha=0.45, linewidth=1.2, label=f"{res['scene']} (spikiest head)")
    ax.set_title("2. Normalized Attention Entropy (Low = Spiky Epipolar Matching)")
    ax.set_xlabel("Global Attention Layer Index (0–23)")
    ax.set_ylabel("Entropy / ln(L)")
    ax.set_xticks(layers)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 3: Top-16 & Top-1% Concentration
    ax = axes[1, 0]
    for res, col in zip(results, colors):
        t16 = [x["top16_mean"] * 100 for x in res["layers"]]
        t1p = [x["top1pct_mean"] * 100 for x in res["layers"]]
        ax.plot(layers, t16, "o-", color=col, linewidth=2.0, label=f"{res['scene']} Top-16 tokens (%)")
        ax.plot(layers, t1p, "^--", color=col, alpha=0.6, linewidth=1.3, label=f"{res['scene']} Top-1% tokens (%)")
    ax.set_title("3. Attention Sparsity / Mass Concentration")
    ax.set_xlabel("Global Attention Layer Index (0–23)")
    ax.set_ylabel("Attention Mass (%)")
    ax.set_xticks(layers)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 4: Routing Breakdown (averaged across scenes)
    ax = axes[1, 1]
    f0 = np.mean([[x["frame0_mass"] * 100 for x in r["layers"]] for r in results], axis=0)
    spec = np.mean([[x["special_token_mass"] * 100 for x in r["layers"]] for r in results], axis=0)
    same = np.mean([[x["same_frame_mass"] * 100 for x in r["layers"]] for r in results], axis=0)
    cross = np.mean([[x["cross_frame_mass"] * 100 for x in r["layers"]] for r in results], axis=0)
    ax.plot(layers, cross, "o-", color="#2ca02c", linewidth=2.0, label="Cross-Frame Mass (%)")
    ax.plot(layers, same, "s-", color="#1f77b4", linewidth=1.8, label="Same-Frame Mass (%)")
    ax.plot(layers, f0, "^-", color="#d62728", linewidth=2.0, label="Frame-0 Anchor Mass (%)")
    ax.plot(layers, spec, "d--", color="#9467bd", linewidth=1.8, label="Camera+Register Sink Mass (%)")
    ax.set_title("4. Attention Routing Breakdown (Mean Across Scenes)")
    ax.set_xlabel("Global Attention Layer Index (0–23)")
    ax.set_ylabel("Attention Mass (%)")
    ax.set_xticks(layers)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.suptitle("VGGT-1B 24-Layer Global Attention Spectral Rank, Entropy & Sparsity Profile", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/rank_analysis"))
    parser.add_argument("--num-views", type=int, default=8)
    parser.add_argument("--svd-rows", type=int, default=1024)
    args = parser.parse_args()

    device = "cuda"
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    model = load_vggt(args.ckpt, device)

    examples_root = VGGT_REPO / "examples"
    results = []
    for scene_name in ["kitchen", "room"]:
        imgs = sorted(glob.glob(str(examples_root / scene_name / "images" / "*")))
        imgs = [p for p in imgs if p.lower().endswith((".png", ".jpg", ".jpeg"))][: args.num_views]
        if imgs:
            results.append(analyze_scene(model, imgs, scene_name, device, dtype, svd_rows=args.svd_rows))

    # Print clean summary table averaged across scenes
    num_layers = len(results[0]["layers"])
    print("\nLayer | ERank(mean/max) | R90(mean) | Entropy(mean/min) | Top16(%) | Top1%(%) | F0(%) | Sink(%) | Cross(%)")
    print("-" * 102)
    ranked = []
    for l in range(num_layers):
        er_m = np.mean([r["layers"][l]["erank_mean"] for r in results])
        er_x = np.mean([r["layers"][l]["erank_max"] for r in results])
        r90_m = np.mean([r["layers"][l]["r90_mean"] for r in results])
        ent_m = np.mean([r["layers"][l]["entropy_mean"] for r in results])
        ent_n = np.mean([r["layers"][l]["entropy_min"] for r in results])
        t16 = np.mean([r["layers"][l]["top16_mean"] for r in results]) * 100
        t1p = np.mean([r["layers"][l]["top1pct_mean"] for r in results]) * 100
        f0 = np.mean([r["layers"][l]["frame0_mass"] for r in results]) * 100
        sk = np.mean([r["layers"][l]["special_token_mass"] for r in results]) * 100
        cr = np.mean([r["layers"][l]["cross_frame_mass"] for r in results]) * 100
        print(
            f"  L{l:02d} | {er_m:7.1f} / {er_x:5.1f} | {r90_m:9.1f} | {ent_m:7.4f} / {ent_n:6.4f} | "
            f"{t16:8.1f} | {t1p:8.1f} | {f0:5.1f} | {sk:7.1f} | {cr:8.1f}"
        )
        ranked.append((l, float(er_m), float(ent_m), float(t16)))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "rank_analysis.json"
    out_json.write_text(json.dumps({"scenes": results}, indent=2), encoding="utf-8")
    plot_profiles(results, args.out_dir / "global_attn_24layer_profile.png")
    print(f"\n[DONE] Saved {out_json} and global_attn_24layer_profile.png")


if __name__ == "__main__":
    main()
