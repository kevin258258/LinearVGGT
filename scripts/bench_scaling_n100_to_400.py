"""Dedicated Same-GPU A800 End-to-End Inference Scaling Benchmark (N=32, 100, 200, 300, 400).

Compares full VGGT.forward() wall-clock latency & peak VRAM (including DINOv2, 24L Frame Attn,
24L Global Attn, Camera/Depth/Point Heads) between:
  1. Original VGGT-1B (24L Dense FA2)
  2. Spectral-Mesa256 + 8L-Dense
  3. Spectral-Mesa256 + 8L-MSA2-G16 (Constant K=528, tail=YES)
  4. Spectral-Mesa256 + 8L-MSA2-G16 (Constant K=400, tail=YES)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "vggt"))

from scripts.eval_full_7scenes_unbiased import load_spectral_hybrid_model


def bench_model(model, ns: list[int], label: str) -> dict[str, dict]:
    res = {}
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = model(torch.randn(1, 8, 3, 392, 518, device="cuda", dtype=torch.bfloat16))
    torch.cuda.synchronize()

    for N in ns:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        x = torch.randn(1, N, 3, 392, 518, device="cuda", dtype=torch.bfloat16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(x)
        torch.cuda.synchronize()
        sec = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        res[str(N)] = {"sec": round(sec, 2), "peak_gb": round(peak_gb, 2)}
        print(f"  [{label:28s}] N={N:3d} (L={N*1041:6d}) | {sec:6.2f}s | peak={peak_gb:5.2f} GB", flush=True)
        del x
        torch.cuda.empty_cache()
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vggt-ckpt", type=str, default="checkpoints/VGGT-1B/model.pt")
    parser.add_argument("--hybrid-ckpt", type=str, required=True)
    parser.add_argument("--out-json", type=str, default="outputs/eval_v3/scaling_a800_n32_to_400.json")
    args = parser.parse_args()

    ns = [32, 100, 200, 300, 400]
    all_res = {}

    for key, ckpt, dens, kmax, tail in [
        ("vggt_1b_dense", None, None, None, None),
        ("mesa256_dense8", args.hybrid_ckpt, 1.0, 99999, False),
        ("mesa256_msa2_k528", args.hybrid_ckpt, 1.0, 528, True),
        ("mesa256_msa2_k400", args.hybrid_ckpt, 1.0, 400, True),
    ]:
        print(f"\n=== Scaling Benchmark: {key} ===", flush=True)
        m = load_spectral_hybrid_model(args.vggt_ckpt, ckpt, "cuda", sparse_density=dens, k_max=kmax, use_cmp_tail=tail)
        all_res[key] = bench_model(m, ns, key)
        del m
        torch.cuda.empty_cache()

    print("\n=== END-TO-END A800 SPEEDUP SUMMARY vs VGGT-1B ===", flush=True)
    print(f"{'N':>4s} | {'VGGT-1B':>8s} | {'Mesa+D8':>14s} | {'Mesa+MSA2 K528':>16s} | {'Mesa+MSA2 K400':>16s}")
    for N in ns:
        sN = str(N)
        b = all_res["vggt_1b_dense"][sN]["sec"]
        d8 = all_res["mesa256_dense8"][sN]["sec"]
        k5 = all_res["mesa256_msa2_k528"][sN]["sec"]
        k4 = all_res["mesa256_msa2_k400"][sN]["sec"]
        print(
            f"{N:4d} | {b:7.2f}s | {d8:6.2f}s ({b/d8:4.2f}x) | {k5:7.2f}s ({b/k5:5.2f}x) | {k4:7.2f}s ({b/k4:5.2f}x)",
            flush=True,
        )

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(all_res, indent=2))
    print("Saved scaling benchmark to", args.out_json, flush=True)


if __name__ == "__main__":
    main()
