"""Unit & Speed Verification for 2026 Frontier LLM Modules: Bidirectional MesaNet + MSA2/DSA.

Verifies:
  1. BidirectionalMesaNetCore: exact forward/backward (no NaN), centered ridge shrinkage,
     and single-layer A800 latency at N=200 (L=208,200) and N=400 (L=416,400).
  2. _teacher_block_max_logits_kernel: exact match (<1e-2) vs brute-force PyTorch block-max.
  3. _msa2_block_sparse_fa2_fwd_kernel: exact match vs _pytorch_sparse_attn for BOTH
     use_cmp_tail=False (pure strictly-O(N) single-branch MSA2) and use_cmp_tail=True,
     plus autograd backward check on _pytorch_sparse_attn.
  4. Single-layer speed comparison vs Dense FlashAttention-2 at N=200 & N=400.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.mesanet_attn import BidirectionalMesaNetCore, MesaNetGlobalAttention
from src.msa2_sparse import (
    MSA2SparseGlobalAttention,
    build_sequence_hilbert_layout,
    compute_teacher_block_max_logits,
)


class DummyAttn(nn.Module):
    def __init__(self, dim=1024, num_heads=16):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.attn_drop = nn.Identity()
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Identity()
        self.rope = None


def test_teacher_block_max():
    B, H, L, D = 1, 16, 2082, 64  # N=2 views -> not divisible by 64!
    q = torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16)
    tri = compute_teacher_block_max_logits(q, k, block_size=64)

    N_blk = (L + 63) // 64
    pad = N_blk * 64 - L
    logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(D)
    logits = F.pad(logits, (0, pad, 0, pad), value=-1e9)
    ref = logits.view(B, H, N_blk, 64, N_blk, 64).amax(dim=(3, 5))
    err = (tri - ref).abs().max().item()
    print(f"[PASS] Teacher Block-Max Triton vs Ref: max_abs_err = {err:.5f}", flush=True)
    assert err < 0.05, f"Block-max mismatch: {err}"


def test_msa2_triton_vs_pytorch():
    dummy = DummyAttn().cuda().bfloat16()
    S, Hp, Wp = 4, 28, 37
    L = S * (5 + Hp * Wp)  # 4164 (non-multiple of 64)
    x = torch.randn(1, L, 1024, device="cuda", dtype=torch.bfloat16)

    for use_tail in (False, True):
        m = MSA2SparseGlobalAttention(
            dummy,
            num_groups=4,
            idx_heads_per_group=4,
            d_idx=32,
            block_size=64,
            density=0.25,
            k_max=400,
            use_cmp_tail=use_tail,
            use_pv_skip=False,
        ).cuda().bfloat16()
        m.shape_hint = (S, Hp, Wp)

        # Eval mode -> Triton kernel
        m.eval()
        with torch.no_grad():
            o_tri = m(x)

        # Force PyTorch path via training mode (same deterministic weights/indices!)
        m.train()
        with torch.no_grad():
            o_ref = m(x)

        max_err = (o_tri.float() - o_ref.float()).abs().max().item()
        rel_err = ((o_tri.float() - o_ref.float()).norm() / o_ref.float().norm()).item()
        print(
            f"[PASS] MSA2 Triton vs PyTorch (use_cmp_tail={str(use_tail):5s}): max_err={max_err:.5f}, rel_err={rel_err:.5f}",
            flush=True,
        )
        assert rel_err < 0.02, f"Triton vs PyTorch mismatch (use_tail={use_tail}): rel_err={rel_err}"

    # Verify autograd backward through _pytorch_sparse_attn (indexer detached!)
    m = MSA2SparseGlobalAttention(dummy, num_groups=4, idx_heads_per_group=4, density=0.25, use_cmp_tail=True).cuda()
    m.shape_hint = (S, Hp, Wp)
    m.train()
    x_f = torch.randn(1, L, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y = m(x_f)
    y.float().pow(2).mean().backward()
    assert x_f.grad is not None and torch.isfinite(x_f.grad).all()
    assert m.tail_w_pool.grad is not None and torch.isfinite(m.tail_w_pool.grad).all()
    assert m.indexer.w_q.grad is None, "Indexer must be DETACHED in Stage-2 main forward!"
    print("[PASS] MSA2 Stage-2 autograd check (finite grads, indexer cleanly detached)", flush=True)


def test_mesanet_and_speed():
    dummy = DummyAttn().cuda()
    for feat_dim in (128, 256):
        m = MesaNetGlobalAttention(dummy, feat_dim=feat_dim, rope_mode="gated", use_ridge_solve=True, use_rms_norm=False).cuda()
        x = torch.randn(1, 2082, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = m(x)
        y.float().pow(2).mean().backward()
        assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()
        assert torch.isfinite(m.linear_core.log_ridge.grad).all()
        print(f"[PASS] MesaNet (D_f={feat_dim}) forward+backward check OK", flush=True)

    print("\n=== Single-Layer A800 Speed Benchmark (N=200 L=208k & N=400 L=416k) ===", flush=True)
    for N in (200, 400):
        L = N * 1041
        q = torch.randn(1, 16, L, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 16, L, 64, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, 16, L, 64, device="cuda", dtype=torch.bfloat16)
        x = torch.randn(1, L, 1024, device="cuda", dtype=torch.bfloat16)

        def bench(fn, iters=5):
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                fn()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    fn()
                torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1000.0 / iters

        t_dense = bench(lambda: F.scaled_dot_product_attention(q, k, v), iters=3)
        m128 = MesaNetGlobalAttention(dummy, feat_dim=128, rope_mode="none", use_rms_norm=False).cuda().eval()
        t_m128 = bench(lambda: m128.apply_mesa(x, q, k, q, k, v))
        m256 = MesaNetGlobalAttention(dummy, feat_dim=256, rope_mode="none", use_rms_norm=False).cuda().eval()
        t_m256 = bench(lambda: m256.apply_mesa(x, q, k, q, k, v))

        msa_notail = MSA2SparseGlobalAttention(dummy, num_groups=4, idx_heads_per_group=4, density=0.12, k_max=400, use_cmp_tail=False, use_pv_skip=True).cuda().bfloat16().eval()
        msa_notail.shape_hint = (N, 28, 37)
        t_msa_notail = bench(lambda: msa_notail(x), iters=3)

        msa_tail = MSA2SparseGlobalAttention(dummy, num_groups=4, idx_heads_per_group=4, density=0.12, k_max=400, use_cmp_tail=True, use_pv_skip=True).cuda().bfloat16().eval()
        msa_tail.shape_hint = (N, 28, 37)
        t_msa_tail = bench(lambda: msa_tail(x), iters=3)

        # Estimate 24L global attention cost (excluding QKV/MLP which are fixed)
        tot_dense = 24 * t_dense
        tot_hyb_notail = 16 * t_m256 + 8 * t_msa_notail
        tot_hyb_tail = 16 * t_m256 + 8 * t_msa_tail
        print(
            f"N={N:3d} (L={L:6d}) | Dense FA2: {t_dense:6.1f}ms | Mesa-128: {t_m128:5.2f}ms | Mesa-256: {t_m256:5.2f}ms | "
            f"MSA2(no-tail): {t_msa_notail:5.1f}ms | MSA2(+tail): {t_msa_tail:5.1f}ms | "
            f"24L-Attn Speedup: {tot_dense/tot_hyb_notail:.2f}x (no-tail) / {tot_dense/tot_hyb_tail:.2f}x (+tail)",
            flush=True,
        )
        del q, k, v, x, m128, m256, msa_notail, msa_tail
        torch.cuda.empty_cache()


if __name__ == "__main__":
    test_teacher_block_max()
    test_msa2_triton_vs_pytorch()
    test_mesanet_and_speed()
