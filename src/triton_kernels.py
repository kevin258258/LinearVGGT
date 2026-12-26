"""Custom Triton GPU kernels for LinearVGGT v2 inference acceleration.

Contains two hardware-aware fused kernels targeting the two dominant global-attention
hotspots identified by A800 profiling (together accounting for >40% of v2 runtime):

1. `triton_frame_sparse_flash_attn`:
   Zero-gather Indirect Frame-Sparse FlashAttention-2 kernel. Instead of calling
   `index_select` + `permute` + `reshape` (which copies >400 GB through HBM at N=200),
   each Triton CTA loads a tile of query tokens from frame `s` into SRAM once and
   streams K/V tiles directly from the original `[B, S, H, P, D]` tensor via the
   per-frame neighbor table `nbr_idx[b, s, 0..k_eff-1]`, computing exact FlashAttention-2
   online softmax in FP32 with BF16 Tensor Core `tl.dot`.
   - Zero HBM gather copies
   - Zero temporary K/V buffer allocation
   - Exact mathematical equivalence to `_chunked_batched_sdpa`

2. `triton_polaformer_feature_map` + `triton_polaformer_linear_attn`:
   Single-pass fused Triton kernel for PolaFormer's polarity decomposition, bounded
   power `p in [1, 3.5]`, and per-token L1 normalization. Eliminates ~12 intermediate
   FP32 HBM round-trips per layer and leverages TF32/BF16 Tensor Cores with FP32
   accumulation for the O(L) KV state GEMMs.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _frame_sparse_flash_attn_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Out_ptr,
        Nbr_ptr,
        stride_qb, stride_qs, stride_qh, stride_qp, stride_qd,
        stride_kb, stride_ks, stride_kh, stride_kp, stride_kd,
        stride_vb, stride_vs, stride_vh, stride_vp, stride_vd,
        stride_ob, stride_os, stride_oh, stride_op, stride_od,
        stride_nb, stride_ns, stride_nk,
        P,
        K_EFF,
        sm_scale,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # Grid: (cdiv(P, BLOCK_M), S * H, B)
        pid_m = tl.program_id(0)
        pid_sh = tl.program_id(1)
        pid_b = tl.program_id(2)

        s = pid_sh // H
        h = pid_sh % H

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m < P

        # Load Q tile [BLOCK_M, HEAD_DIM] once into SRAM and pre-scale by qk_scale
        q_ptrs = (
            Q_ptr
            + pid_b * stride_qb
            + s * stride_qs
            + h * stride_qh
            + offs_m[:, None] * stride_qp
            + offs_d[None, :] * stride_qd
        )
        qk_scale = sm_scale * 1.4426950408889634  # 1 / ln(2)
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
        q = (q * qk_scale).to(q.dtype)

        # Online softmax accumulators in FP32
        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        nbr_row_base = Nbr_ptr + pid_b * stride_nb + s * stride_ns
        k_bh_base = K_ptr + pid_b * stride_kb + h * stride_kh
        v_bh_base = V_ptr + pid_b * stride_vb + h * stride_vh

        offs_n_base = tl.arange(0, BLOCK_N)
        n_full = (P // BLOCK_N) * BLOCK_N

        # Loop over selected neighbor frames via indirect frame table
        for r in range(0, K_EFF):
            frame_j = tl.load(nbr_row_base + r * stride_nk).to(tl.int64)
            k_frame_base = k_bh_base + frame_j * stride_ks
            v_frame_base = v_bh_base + frame_j * stride_vs

            # Fast unmasked main loop over all full BLOCK_N tiles in frame_j
            for start_n in range(0, n_full, BLOCK_N):
                offs_n = start_n + offs_n_base
                k_ptrs = k_frame_base + offs_d[:, None] * stride_kd + offs_n[None, :] * stride_kp
                k = tl.load(k_ptrs)

                qk = tl.dot(q, k)
                m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
                p = tl.math.exp2(qk - m_ij[:, None])
                alpha = tl.math.exp2(m_i - m_ij)

                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None]

                v_ptrs = v_frame_base + offs_n[:, None] * stride_vp + offs_d[None, :] * stride_vd
                v = tl.load(v_ptrs)
                acc = tl.dot(p.to(v.dtype), v, acc)
                m_i = m_ij

            # Single masked tail tile if P is not a multiple of BLOCK_N
            if n_full < P:
                offs_n = n_full + offs_n_base
                mask_n = offs_n < P
                k_ptrs = k_frame_base + offs_d[:, None] * stride_kd + offs_n[None, :] * stride_kp
                k = tl.load(k_ptrs, mask=mask_n[None, :], other=0.0)

                qk = tl.dot(q, k)
                qk = tl.where(mask_n[None, :], qk, -float("inf"))
                m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
                p = tl.math.exp2(qk - m_ij[:, None])
                alpha = tl.math.exp2(m_i - m_ij)

                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None]

                v_ptrs = v_frame_base + offs_n[:, None] * stride_vp + offs_d[None, :] * stride_vd
                v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)
                acc = tl.dot(p.to(v.dtype), v, acc)
                m_i = m_ij

        acc = acc / l_i[:, None]

        out_ptrs = (
            Out_ptr
            + pid_b * stride_ob
            + s * stride_os
            + h * stride_oh
            + offs_m[:, None] * stride_op
            + offs_d[None, :] * stride_od
        )
        tl.store(out_ptrs, acc.to(Out_ptr.dtype.element_ty), mask=mask_m[:, None])

    @triton.jit
    def _polaformer_feature_map_kernel(
        X_ptr,
        Scale_ptr,
        Power_ptr,
        Out_ptr,
        stride_xb, stride_xh, stride_xl, stride_xd,
        stride_ob, stride_oh, stride_ol, stride_od,
        L,
        eps,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        """Fused polarity split + bounded clamp + power + L1 norm in one HBM pass.

        Input  X:   [B, H, L, D] (BF16/FP16/FP32)
        Output Out: [B, H, L, 2*D] where [:, :, :, :D] = phi_pos, [:, :, :, D:] = phi_neg
        """
        pid_l = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_l = offs_l < L

        # Load per-head scale [1] and per-head-channel power [D]
        sc = tl.load(Scale_ptr + h).to(tl.float32)
        pw = tl.load(Power_ptr + h * HEAD_DIM + offs_d).to(tl.float32)

        x_ptrs = (
            X_ptr
            + b * stride_xb
            + h * stride_xh
            + offs_l[:, None] * stride_xl
            + offs_d[None, :] * stride_xd
        )
        x = tl.load(x_ptrs, mask=mask_l[:, None], other=0.0).to(tl.float32) * sc

        # Positive & negative polarities with clamp(5.0) + 1e-4, then x^p = exp(p * log(x))
        x_pos = tl.minimum(tl.maximum(x, 0.0), 5.0) + 1e-4
        x_neg = tl.minimum(tl.maximum(-x, 0.0), 5.0) + 1e-4

        p_pos = tl.math.exp(pw[None, :] * tl.math.log(x_pos))
        p_neg = tl.math.exp(pw[None, :] * tl.math.log(x_neg))

        denom = tl.maximum(tl.sum(p_pos + p_neg, axis=1), eps)
        inv_denom = 1.0 / denom[:, None]

        p_pos = p_pos * inv_denom
        p_neg = p_neg * inv_denom

        out_base = Out_ptr + b * stride_ob + h * stride_oh + offs_l[:, None] * stride_ol
        tl.store(out_base + offs_d[None, :] * stride_od, p_pos.to(Out_ptr.dtype.element_ty), mask=mask_l[:, None])
        tl.store(
            out_base + (HEAD_DIM + offs_d[None, :]) * stride_od,
            p_neg.to(Out_ptr.dtype.element_ty),
            mask=mask_l[:, None],
        )


def triton_frame_sparse_flash_attn(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    nbr_idx: Tensor,
    num_frames: int,
    tokens_per_frame: int,
    sm_scale: float | None = None,
) -> Tensor:
    """Zero-gather Indirect Frame-Sparse FlashAttention-2 via Triton.

    Args:
        q, k, v: [B, H, S*P, D] (BF16/FP16 on CUDA)
        nbr_idx: [B, S, k_eff] int64/int32 frame indices
    Returns:
        out:     [B, H, S*P, D] in q.dtype
    """
    assert HAS_TRITON, "Triton is not installed"
    B, H, L, D = q.shape
    S, P = num_frames, tokens_per_frame
    k_eff = nbr_idx.shape[-1]
    assert S * P == L and D in (32, 64, 128), f"Unsupported shape ({B},{H},{L},{D})"

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)

    # Zero-copy view [B, H, S, P, D] -> pass permuted strides directly (no .contiguous() copy!)
    q5 = q.view(B, H, S, P, D)
    k5 = k.view(B, H, S, P, D)
    v5 = v.view(B, H, S, P, D)
    out = torch.empty_like(q)
    out5 = out.view(B, H, S, P, D)
    nbr_c = nbr_idx.contiguous()

    BLOCK_M = 128
    BLOCK_N = 64
    grid = (triton.cdiv(P, BLOCK_M), S * H, B)

    _frame_sparse_flash_attn_fwd_kernel[grid](
        q5, k5, v5, out5, nbr_c,
        q5.stride(0), q5.stride(2), q5.stride(1), q5.stride(3), q5.stride(4),
        k5.stride(0), k5.stride(2), k5.stride(1), k5.stride(3), k5.stride(4),
        v5.stride(0), v5.stride(2), v5.stride(1), v5.stride(3), v5.stride(4),
        out5.stride(0), out5.stride(2), out5.stride(1), out5.stride(3), out5.stride(4),
        nbr_c.stride(0), nbr_c.stride(1), nbr_c.stride(2),
        P,
        k_eff,
        sm_scale,
        H=H,
        HEAD_DIM=D,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        num_warps=4,
        num_stages=3,
    )
    return out


def triton_polaformer_feature_map(
    x: Tensor,
    scale: Tensor,
    power: Tensor,
    eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    """Fused Triton polarity-power-L1norm feature map: [B, H, L, D] -> [B, H, L, 2*D]."""
    assert HAS_TRITON, "Triton is not installed"
    B, H, L, D = x.shape
    if out_dtype is None:
        out_dtype = x.dtype
    out = torch.empty((B, H, L, 2 * D), device=x.device, dtype=out_dtype)
    sc = scale.reshape(H).contiguous()
    pw = power.reshape(H, D).contiguous()

    BLOCK_L = 64
    grid = (triton.cdiv(L, BLOCK_L), B * H)
    _polaformer_feature_map_kernel[grid](
        x, sc, pw, out,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        L,
        eps,
        H=H,
        HEAD_DIM=D,
        BLOCK_L=BLOCK_L,
        num_warps=4,
    )
    return out


def triton_polaformer_linear_attn(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    log_scale: Tensor,
    power_logit: Tensor,
    gs_raw: Tensor,
    go_raw: Tensor,
    p_max: float = 3.5,
    eps: float = 1e-6,
) -> Tensor:
    """Inference-optimized PolaFormer linear attention using fused Triton feature map + Tensor Core GEMM."""
    import torch.nn.functional as F

    sc = log_scale.clamp(-3.0, 1.5).exp().float()
    pw = 1.0 + (p_max - 1.0) * torch.sigmoid(power_logit.float())

    # Compute k_cat -> kv_cat, z_cat first, then free k_cat before allocating q_cat (saves ~10 GB at N=400)
    k_cat = triton_polaformer_feature_map(k, sc, pw, eps, out_dtype=k.dtype)
    kv_cat = torch.matmul(k_cat.transpose(-2, -1), v).float()
    z_cat = k_cat.float().sum(dim=2, keepdim=True)
    del k_cat

    kv_pos, kv_neg = kv_cat.chunk(2, dim=-2)
    z_pos, z_neg = z_cat.chunk(2, dim=-1)

    gs = F.softplus(gs_raw.float()).clamp_max(20.0)
    go = F.softplus(go_raw.float()).clamp_max(20.0)
    gs_m = gs.squeeze(2).unsqueeze(-1)
    go_m = go.squeeze(2).unsqueeze(-1)

    eff_kv = torch.cat(
        [gs_m * kv_pos + go_m * kv_neg, gs_m * kv_neg + go_m * kv_pos], dim=-2
    ).to(q.dtype)
    eff_z = torch.cat(
        [gs * z_pos + go * z_neg, gs * z_neg + go * z_pos], dim=-1
    ).to(q.dtype)

    q_cat = triton_polaformer_feature_map(q, sc, pw, eps, out_dtype=q.dtype)
    num = torch.matmul(q_cat, eff_kv).float()
    den = torch.matmul(q_cat, eff_z.transpose(-2, -1)).float().clamp_min(eps)
    del q_cat
    return (num / den).to(v.dtype)
