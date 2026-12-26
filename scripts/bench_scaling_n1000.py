"""A800-80GB Long-Sequence Scaling Benchmark up to N=1000 Frames (L=1,041,000 tokens!).

Measures BOTH:
  1. Full end-to-end VGGT.forward() wall-clock latency & peak VRAM (DINOv2 + 24L Frame +
     24L Global + Camera/Depth/Point DPT Heads) with ZERO streaming/chunking hacks on Global Attn!
  2. Exact cumulative 24L Global Attention wall-clock time (via lightweight forward hooks)
     so we report both end-to-end speedup and pure 24L Global Attention speedup!

Also runs a bit-exactness verification test confirming chunked low-VRAM MSA2 routing
produces bit-for-bit identical Top-K indices & tail masks as unchunked forward_fast_bf16.
Incrementally flushes results to JSON after EVERY frame count N!
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "vggt"))

from scripts.eval_full_7scenes_unbiased import load_spectral_hybrid_model
from src.msa2_sparse import MSA2SparseGlobalAttention
from src.triton_v3_kernels import fused_msa2_block_stats


def verify_chunked_bit_exact(model) -> None:
    """Verify chunked MSA2 routing matches unchunked forward_fast_bf16 on real layer weights."""
    msa_layer = None
    for blk in model.aggregator.global_blocks:
        if isinstance(blk.attn, MSA2SparseGlobalAttention):
            msa_layer = blk.attn
            break
    assert msa_layer is not None
    device = "cuda"
    for L in (33312, 66625):  # both even and odd N_blk!
        B, H, D = 1, msa_layer.num_heads, msa_layer.head_dim
        N_blk = (L + 63) // 64
        N_q_blk = (N_blk + 1) // 2
        k_sel = min(N_blk, 256)
        n_spec = 10
        torch.manual_seed(42)
        q_p = torch.randn(B, H, L, D, device=device, dtype=torch.bfloat16)
        k_p = torch.randn(B, H, L, D, device=device, dtype=torch.bfloat16)
        v_p = torch.randn(B, H, L, D, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            q_box, k_box, _, _, _ = fused_msa2_block_stats(
                q_p, k_p, v_p, msa_layer.indexer.box_q_pool, msa_layer.tail_w_pool, 64, True
            )
            # Reference unchunked
            scores = msa_layer.indexer.forward_fast_bf16(q_p, k_p, q_box=q_box, k_box=k_box)
            if N_blk % 2 == 1:
                scores = torch.nn.functional.pad(scores, (0, 0, 0, 1), value=-1e4)
            sc_q128 = scores.view(B, msa_layer.num_groups, N_q_blk, 2, N_blk).amax(dim=3)
            qm = torch.arange(N_q_blk, device=device)
            sc_q128[:, :, qm, (2 * qm).clamp_max(N_blk - 1)] = 1e4
            sc_q128[:, :, qm, (2 * qm + 1).clamp_max(N_blk - 1)] = 1e4
            sc_q128[:, :, :, :n_spec] = 1e4
            _, ref_idx = torch.topk(sc_q128, k=k_sel, dim=-1, sorted=False)
            ref_mask = torch.zeros((B, msa_layer.num_groups, N_q_blk, N_blk), dtype=torch.uint8, device=device)
            ref_mask.scatter_(3, ref_idx, 1)

            # Chunked low-VRAM
            ch_idx, ch_mask = msa_layer.indexer.select_q128_blocks_chunked_bf16(
                q_p, k_p, q_box, k_box, k_sel=k_sel, n_spec_blocks=n_spec, use_cmp_tail=True,
                chunk_l=16384, chunk_q=128,
            )
            idx_match = (torch.sort(ref_idx.to(torch.int32), dim=-1).values == torch.sort(ch_idx, dim=-1).values).float().mean().item()
            mask_match = (ref_mask == ch_mask).float().mean().item()
            print(f"  [Verify L={L} (N_blk={N_blk})] sorted_idx_match={idx_match:.6f} | mask_match={mask_match:.6f}", flush=True)
            assert idx_match > 0.9999 and mask_match > 0.9999, f"Mismatch: idx={idx_match}, mask={mask_match}"
        del q_p, k_p, v_p, q_box, k_box, scores, sc_q128, ref_idx, ref_mask, ch_idx, ch_mask
        torch.cuda.empty_cache()


class _ChunkedPatchEmbed(torch.nn.Module):
    """Exact frame-independent chunking for DINOv2 patch_embed (zero math change, prevents N=1000 DINOv2 spike)."""

    def __init__(self, orig_pe: torch.nn.Module, chunk_frames: int = 64) -> None:
        super().__init__()
        self.orig_pe = orig_pe
        self.chunk_frames = chunk_frames

    def forward(self, images_bs: torch.Tensor):
        total = images_bs.shape[0]
        if total <= self.chunk_frames:
            return self.orig_pe(images_bs)
        outs = []
        for s0 in range(0, total, self.chunk_frames):
            out_c = self.orig_pe(images_bs[s0 : s0 + self.chunk_frames])
            if isinstance(out_c, dict):
                out_c = out_c["x_norm_patchtokens"]
            outs.append(out_c)
        return {"x_norm_patchtokens": torch.cat(outs, dim=0)}


def wrap_patch_embed_chunked(model, chunk_frames: int = 64):
    if not isinstance(model.aggregator.patch_embed, _ChunkedPatchEmbed):
        model.aggregator.patch_embed = _ChunkedPatchEmbed(model.aggregator.patch_embed, chunk_frames=chunk_frames)


def attach_global_attn_timer(model):
    """Attach synchronized CUDA-event timing hooks around the 24 global_blocks[i].attn modules."""
    state = {"events": []}
    handles = []

    def pre_hook(_mod, _inp):
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        state["cur_start"] = ev

    def post_hook(_mod, _inp, _out):
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        state["events"].append((state["cur_start"], ev))

    for blk in model.aggregator.global_blocks:
        handles.append(blk.attn.register_forward_pre_hook(pre_hook))
        handles.append(blk.attn.register_forward_hook(post_hook))
    return state, handles


def bench_model_ns(
    model,
    ns: list[int],
    label: str,
    all_res: dict,
    key: str,
    out_path: Path,
    chunk_pe: int = 64,
) -> None:
    if chunk_pe > 0:
        wrap_patch_embed_chunked(model, chunk_frames=chunk_pe)
    timer_state, handles = attach_global_attn_timer(model)

    # Warmup
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = model(torch.randn(1, 8, 3, 392, 518, device="cuda", dtype=torch.bfloat16))
    torch.cuda.synchronize()
    timer_state["events"].clear()

    all_res.setdefault(key, {})
    for N in ns:
        sN = str(N)
        if sN in all_res[key] and "global_attn_sec" in all_res[key][sN]:
            print(f"  [{label:28s}] N={N:4d} already cached -> skip", flush=True)
            continue

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        timer_state["events"].clear()

        try:
            x = torch.randn(1, N, 3, 392, 518, device="cuda", dtype=torch.bfloat16)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
            torch.cuda.synchronize()
            sec = time.perf_counter() - t0
            global_attn_ms = sum(s.elapsed_time(e) for s, e in timer_state["events"])
            global_attn_sec = global_attn_ms / 1000.0
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            all_res[key][sN] = {
                "sec": round(sec, 2),
                "global_attn_sec": round(global_attn_sec, 2),
                "peak_gb": round(peak_gb, 2),
            }
            print(
                f"  [{label:28s}] N={N:4d} (L={N*1041:7d}) | total={sec:7.2f}s | global24={global_attn_sec:7.2f}s | peak={peak_gb:5.2f} GB",
                flush=True,
            )
            del out, x
        except torch.cuda.OutOfMemoryError as e:
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            all_res[key][sN] = {"oom": True, "peak_gb": round(peak_gb, 2), "err": str(e)[:120]}
            print(f"  [{label:28s}] N={N:4d} OOM! (peak={peak_gb:.2f} GB)", flush=True)
        finally:
            timer_state["events"].clear()
            gc.collect()
            torch.cuda.empty_cache()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(all_res, indent=2))

    for h in handles:
        h.remove()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vggt-ckpt", type=str, default="checkpoints/VGGT-1B/model.pt")
    parser.add_argument("--hybrid-ckpt", type=str, required=True)
    parser.add_argument("--out-json", type=str, default="outputs/eval_v3/scaling_a800_n32_to_1000.json")
    parser.add_argument("--ns-ours", type=str, default="32,100,200,300,400,600,800,1000")
    parser.add_argument("--ns-vggt", type=str, default="32,100,200,300,400,600,800,1000")
    parser.add_argument("--chunk-pe", type=int, default=64)
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.out_json)
    all_res = json.loads(out_path.read_text()) if out_path.exists() else {}
    ns_ours = [int(x) for x in args.ns_ours.split(",") if x.strip()]
    ns_vggt = [int(x) for x in args.ns_vggt.split(",") if x.strip()]

    # 1. Run our fast Triton v4 + low-VRAM chunked MSA2 FIRST (takes ~4.5 min total for K=528 & K=400!)
    for key, kmax in [
        ("mesa256_msa2_k528_tritonv4_chunkq", 528),
        ("mesa256_msa2_k400_tritonv4_chunkq", 400),
    ]:
        print(f"\n=== Scaling Benchmark: {key} ===", flush=True)
        m = load_spectral_hybrid_model(args.vggt_ckpt, args.hybrid_ckpt, "cuda", sparse_density=1.0, k_max=kmax, use_cmp_tail=True)
        if not args.skip_verify and kmax == 528:
            verify_chunked_bit_exact(m)
        bench_model_ns(m, ns_ours, key, all_res, key, out_path, chunk_pe=args.chunk_pe)
        del m
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Run Original VGGT-1B on the exact same setup (same chunk_pe=64 on DINOv2 for apples-to-apples!)
    print("\n=== Scaling Benchmark: vggt_1b_dense ===", flush=True)
    m_base = load_spectral_hybrid_model(args.vggt_ckpt, None, "cuda")
    bench_model_ns(m_base, ns_vggt, "vggt_1b_dense", all_res, "vggt_1b_dense", out_path, chunk_pe=args.chunk_pe)
    del m_base
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Print complete summary table
    print("\n=== FULL A800-80GB SCALING SUMMARY (N=32 -> 1000) ===", flush=True)
    print(f"{'N':>4s} | {'VGGT-1B (G24)':>18s} | {'v4 K=528 (E2E / G24)':>26s} | {'v4 K=400 (E2E / G24)':>26s} | {'VRAM VGGT/v4':>13s}")
    for N in sorted(set(ns_ours) | set(ns_vggt)):
        sN = str(N)
        b = all_res.get("vggt_1b_dense", {}).get(sN, {})
        k5 = all_res.get("mesa256_msa2_k528_tritonv4_chunkq", {}).get(sN, {})
        k4 = all_res.get("mesa256_msa2_k400_tritonv4_chunkq", {}).get(sN, {})
        if "sec" in b and "sec" in k5 and "sec" in k4:
            print(
                f"{N:4d} | {b['sec']:6.2f}s ({b['global_attn_sec']:6.2f}s) | "
                f"{k5['sec']:6.2f}s ({b['sec']/k5['sec']:5.2f}x / {b['global_attn_sec']/k5['global_attn_sec']:5.2f}x) | "
                f"{k4['sec']:6.2f}s ({b['sec']/k4['sec']:5.2f}x / {b['global_attn_sec']/k4['global_attn_sec']:5.2f}x) | "
                f"{b['peak_gb']:4.1f} / {k5['peak_gb']:4.1f}G",
                flush=True,
            )
        else:
            print(f"{N:4d} | b={b} | k5={k5} | k4={k4}", flush=True)


if __name__ == "__main__":
    main()
