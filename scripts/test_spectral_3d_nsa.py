"""Spectral-Guided 3D-NSA-Exact Ablation:
16 Low-Rank Diffuse Layers -> 0% / 1% Exact Tiles (Pure +log2(|b|) Compressed 2D-Tile + Exact Special Tokens = 2.4% KV, ~40x less FLOPs!)
8  High-Rank Epipolar Layers -> 5% / 10% Per-Head Quest 2D-Tile Exact + +log2(|b|) Compressed Tail!
Also compares same-GPU wall-clock latency vs original Dense VGGT-1B!
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

sys.path.insert(0, "/ssd/feixiang/vggt-project")
sys.path.insert(0, "/ssd/feixiang/vggt-project/third_party/vggt")
from scripts.test_3d_nsa_exact import (
    Hierarchical2DNSAAttn,
    build_2d_tile_layout,
)
from src.datasets import build_gt_pointcloud, load_tum_scene
from src.metrics import compute_ate_rpe, compute_geometry_metrics, compute_pose_auc, w2c_to_c2w
from vggt.models.vggt import VGGT
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


@triton.jit
def _compressed_only_logw_fa2_kernel(
    Q_ptr, K_ptr, V_ptr, LogW_ptr, Out_ptr,
    stride_qbh, stride_ql, stride_qd,
    stride_kbh, stride_kk, stride_kd,
    stride_obh, stride_ol, stride_od,
    L_Q, L_K,
    sm_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Ultra-fast Triton FlashAttention-2 with per-key +log2(multiplicity) bias.
    Used for the 16 low-rank diffuse layers: L_K = 5*S (weight 1 -> log2=0) + 20*S (weight 49/56 -> log2~5.7).
    ZERO gather/scatter on Q! Runs directly on original [BH, L, D] Q tensor!
    """
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < L_Q

    q_ptrs = Q_ptr + pid_bh * stride_qbh + offs_m[:, None] * stride_ql + offs_d[None, :] * stride_qd
    qk_scale = sm_scale * 1.4426950408889634
    q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
    q = (q * qk_scale).to(q.dtype)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    k_base = K_ptr + pid_bh * stride_kbh
    v_base = V_ptr + pid_bh * stride_kbh
    offs_n_base = tl.arange(0, BLOCK_N)

    for start_n in range(0, L_K, BLOCK_N):
        offs_n = start_n + offs_n_base
        mask_n = offs_n < L_K
        logw = tl.load(LogW_ptr + offs_n, mask=mask_n, other=0.0)
        k = tl.load(k_base + offs_d[:, None] * stride_kd + offs_n[None, :] * stride_kk, mask=mask_n[None, :], other=0.0)
        qk = tl.dot(q, k) + logw[None, :]
        qk = tl.where(mask_n[None, :], qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = tl.load(v_base + offs_n[:, None] * stride_kk + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_ij

    acc = acc / l_i[:, None]
    out_ptrs = Out_ptr + pid_bh * stride_obh + offs_m[:, None] * stride_ol + offs_d[None, :] * stride_od
    tl.store(out_ptrs, acc.to(Out_ptr.dtype.element_ty), mask=mask_m[:, None])


class Compressed2DTileAttn(nn.Module):
    """Zero-selection O(L * (25*S)) exact log-weighted compressed 2D-tile attention for low-rank diffuse layers!
    K_all = [5*S exact special tokens (logw=0), 20*S compressed 2D tiles (logw=log2(tile_size))]
    At N=200: L_K = 5,000 (2.4% of 208,200) -> ~40x fewer FLOPs than Dense Softmax, ZERO training!
    """

    def __init__(self, orig_attn, Hp=28, Wp=37, n_special=5, keep_f0_full=True):
        super().__init__()
        self.num_heads = orig_attn.num_heads
        self.head_dim = orig_attn.head_dim
        self.qkv = orig_attn.qkv
        self.q_norm = orig_attn.q_norm
        self.k_norm = orig_attn.k_norm
        self.proj = orig_attn.proj
        self.proj_drop = orig_attn.proj_drop
        self.rope = orig_attn.rope
        self.Hp, self.Wp, self.n_special = Hp, Wp, n_special
        self.P = n_special + Hp * Wp
        self.keep_f0_full = keep_f0_full
        self._cache = {}

    def _get_layout(self, S, device):
        key = (S, device)
        if key not in self._cache:
            self._cache[key] = build_2d_tile_layout(S, self.Hp, self.Wp, self.n_special, device=device)
        return self._cache[key]

    def forward(self, x, pos=None):
        B, L, C = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None:
            q = self.rope(q, pos)
            k = self.rope(k, pos)

        S = L // self.P
        if S <= 16 or S * self.P != L:
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            BH = B * self.num_heads
            D = self.head_dim
            q3 = q.contiguous().view(BH, L, D)
            k3 = k.reshape(BH, L, D)
            v3 = v.reshape(BH, L, D)

            spec_idx, tile_gidx, tile_valid, tile_sizes, n_tpf = self._get_layout(S, x.device)
            k_spec = k3[:, spec_idx, :]
            v_spec = v3[:, spec_idx, :]

            if self.keep_f0_full:
                # Frame-0 patches exact [P - 5], frames 1..S-1 compressed tiles [(S-1)*20]
                f0_p_idx = torch.arange(self.n_special, self.P, device=x.device)
                k_f0 = k3[:, f0_p_idx, :]
                v_f0 = v3[:, f0_p_idx, :]
                rest_gidx = tile_gidx[n_tpf:].clamp_min(0)
                rest_valid = tile_valid[n_tpf:]
                rest_sz = tile_sizes[n_tpf:]
                inv_sz = (1.0 / rest_sz)[None, :, None].to(q.dtype)
                k_cmp = (k3[:, rest_gidx, :] * rest_valid[None, :, :, None]).sum(dim=2) * inv_sz
                v_cmp = (v3[:, rest_gidx, :] * rest_valid[None, :, :, None]).sum(dim=2) * inv_sz
                k_all = torch.cat([k_spec, k_f0, k_cmp], dim=1).contiguous()
                v_all = torch.cat([v_spec, v_f0, v_cmp], dim=1).contiguous()
                logw = torch.cat([
                    torch.zeros(spec_idx.numel() + f0_p_idx.numel(), device=x.device, dtype=torch.float32),
                    torch.log2(rest_sz),
                ]).contiguous()
            else:
                safe_idx = tile_gidx.clamp_min(0)
                inv_sz = (1.0 / tile_sizes)[None, :, None].to(q.dtype)
                k_cmp = (k3[:, safe_idx, :] * tile_valid[None, :, :, None]).sum(dim=2) * inv_sz
                v_cmp = (v3[:, safe_idx, :] * tile_valid[None, :, :, None]).sum(dim=2) * inv_sz
                k_all = torch.cat([k_spec, k_cmp], dim=1).contiguous()
                v_all = torch.cat([v_spec, v_cmp], dim=1).contiguous()
                logw = torch.cat([
                    torch.zeros(spec_idx.numel(), device=x.device, dtype=torch.float32),
                    torch.log2(tile_sizes),
                ]).contiguous()

            out3 = torch.empty_like(q3)
            L_K = k_all.shape[1]
            BLOCK_M = 128
            BLOCK_N = 64
            grid = (triton.cdiv(L, BLOCK_M), BH)
            _compressed_only_logw_fa2_kernel[grid](
                q3, k_all, v_all, logw, out3,
                q3.stride(0), q3.stride(1), q3.stride(2),
                k_all.stride(0), k_all.stride(1), k_all.stride(2),
                out3.stride(0), out3.stride(1), out3.stride(2),
                L, L_K, 1.0 / math.sqrt(D),
                HEAD_DIM=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                num_warps=4, num_stages=3,
            )
            out = out3.view(B, self.num_heads, L, D)

        out = out.transpose(1, 2).reshape(B, L, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


def main():
    device = "cuda"
    scene = load_tum_scene(Path("data/eval_compact/tum/rgbd_dataset_freiburg3_long_office_household"), stride=2, max_frames=200)
    images = load_and_preprocess_images([str(p) for p in scene.image_paths]).to(device)
    gt_pts = build_gt_pointcloud(scene)
    base_sd = torch.load("checkpoints/VGGT-1B/model.pt", map_location="cpu", weights_only=True)

    def eval_cfg(name, builder):
        torch.cuda.empty_cache()
        m = builder().to(device).eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = m(images[:4])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            preds = m(images)
        torch.cuda.synchronize()
        sec = time.perf_counter() - t0
        ext, intr = pose_encoding_to_extri_intri(preds["pose_enc"], images.shape[-2:])
        pred_c2w = w2c_to_c2w(ext.squeeze(0).float().cpu().numpy())
        ate = compute_ate_rpe(pred_c2w, scene.gt_c2w, with_scale=True)
        auc = compute_pose_auc(pred_c2w, scene.gt_c2w)
        depth_conf = preds["depth_conf"].squeeze(0).float().cpu().numpy()
        pts = unproject_depth_map_to_point_map(preds["depth"].squeeze(0), ext.squeeze(0), intr.squeeze(0))
        if isinstance(pts, torch.Tensor):
            pts = pts.float().cpu().numpy()
        mask = depth_conf >= np.percentile(depth_conf, 50.0)
        geom = compute_geometry_metrics(pts[mask], gt_pts, ate["sim3_scale"], ate["sim3_R"], ate["sim3_t"])
        a = ate["ate_rmse_m"] * 100
        r = ate["rot_mean_deg"]
        u5, u15, u30 = auc["auc@5"], auc["auc@15"], auc["auc@30"]
        ac, cd = geom["accuracy_mean_m"] * 100, geom["chamfer_mean_m"] * 100
        print(f"{name:46s} | ATE={a:5.2f}cm | Rot={r:4.2f}deg | AUC@5={u5:5.2f} | AUC@15={u15:5.2f} | AUC@30={u30:5.2f} | Acc={ac:4.2f} | CD={cd:5.2f} | {sec:5.2f}s", flush=True)
        del m, preds
        torch.cuda.empty_cache()

    spectral_8 = {10, 11, 12, 13, 14, 15, 16, 19}

    def build_dense():
        m = VGGT().eval()
        m.load_state_dict(base_sd, strict=True)
        return m

    def build_all_cmp():
        m = VGGT().eval()
        m.load_state_dict(base_sd, strict=True)
        for i in range(24):
            m.aggregator.global_blocks[i].attn = Compressed2DTileAttn(m.aggregator.global_blocks[i].attn, keep_f0_full=True)
        return m

    def build_spectral_nsa(core_density=0.05, core_layers=spectral_8):
        m = VGGT().eval()
        m.load_state_dict(base_sd, strict=True)
        for i in range(24):
            if i in core_layers:
                m.aggregator.global_blocks[i].attn = Hierarchical2DNSAAttn(
                    m.aggregator.global_blocks[i].attn, density=core_density, use_cmp_tail=True, scorer="quest"
                )
            else:
                m.aggregator.global_blocks[i].attn = Compressed2DTileAttn(
                    m.aggregator.global_blocks[i].attn, keep_f0_full=True
                )
        return m

    eval_cfg("VGGT-1B Original (24L Dense FA2)", build_dense)
    eval_cfg("All-24L Compressed-Only (+log2|b|, 2.8% KV)", build_all_cmp)
    eval_cfg("Spectral-3D-NSA (16L Cmp + 8L Exact-5%)", lambda: build_spectral_nsa(0.05, spectral_8))
    eval_cfg("Spectral-3D-NSA (16L Cmp + 8L Exact-10%)", lambda: build_spectral_nsa(0.10, spectral_8))
    eval_cfg("Spectral-3D-NSA (12L Cmp + 12L Exact-5%)", lambda: build_spectral_nsa(0.05, {8,9,10,11,12,13,14,15,16,17,18,19}))


if __name__ == "__main__":
    main()
