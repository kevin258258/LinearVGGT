"""Prototype & Ablation: Unified Hierarchical 2D-Tile Sparse-Compressed Attention (3D-NSA-Exact).

Combines frontier LLM sparse-attention principles into a single exact Triton FlashAttention-2 kernel:
  1. Special-Token Isolation: All 5*S Camera + Register tokens are separated from image pixels
     and ALWAYS attended at 100% exact resolution (only ~0.5% compute).
  2. 2D Spatial Tile Permutation (PBS-Attn / Hilbert / Sliding-Tile idea): Image patches (28x37)
     are partitioned into compact 2D 7x8 / 7x7 spatial tiles (20 tiles/frame, <=56 tokens/tile)
     instead of full-width 1D raster stripes, minimizing intra-block 2D RoPE phase cancellation.
  3. Exact Hierarchical Log-Weighted Softmax (Unifying DeepSeek NSA Compression + Selection
     with ZERO double-counting and ZERO training required):
       - Loop 1: Exact all 5*S Camera+Register tokens
       - Loop 2: Unselected 90% 2D tiles represented by tile-mean (K_bar, V_bar) with exact
                 multiplicity bias +log2(|b|) (masked out for selected tiles -> 0 double-count!)
       - Loop 3: Per-Head Top-10% selected 2D tiles expanded at 100% exact token resolution!
     All 3 loops accumulate into the SAME online-softmax (m_i, l_i, acc) registers in SRAM.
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
from src.datasets import build_gt_pointcloud, load_tum_scene
from src.linear_attn import load_hybrid_checkpoint, merge_lora_weights
from src.metrics import compute_ate_rpe, compute_geometry_metrics, compute_pose_auc, w2c_to_c2w
from vggt.models.vggt import VGGT
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def build_2d_tile_layout(S: int, Hp: int, Wp: int, n_special: int = 5, device="cuda"):
    """Partition [S, P] into exact special tokens [S*5] + compact 2D tiles [S*20, 64]."""
    P = n_special + Hp * Wp
    row_ranges = [(0, 7), (7, 14), (14, 21), (21, 28)]
    col_ranges = [(0, 8), (8, 16), (16, 23), (23, 30), (30, 37)]  # 4x5 = 20 tiles/frame, sizes 56 or 49 <= 64
    tile_local_idx = []
    tile_sizes = []
    for r0, r1 in row_ranges:
        for c0, c1 in col_ranges:
            pts = [n_special + r * Wp + c for r in range(r0, r1) for c in range(c0, c1)]
            tile_sizes.append(len(pts))
            tile_local_idx.append(pts + [-1] * (64 - len(pts)))
    n_tpf = len(tile_local_idx)
    tile_local_t = torch.tensor(tile_local_idx, dtype=torch.long, device=device)
    tile_sizes_t = torch.tensor(tile_sizes, dtype=torch.float32, device=device)

    frames = torch.arange(S, device=device)
    spec_idx = (frames[:, None] * P + torch.arange(n_special, device=device)[None, :]).reshape(-1)

    base_off = frames[:, None, None] * P
    tile_gidx = torch.where(
        tile_local_t[None, :, :] >= 0,
        base_off + tile_local_t[None, :, :].clamp_min(0),
        torch.full((S, n_tpf, 64), -1, dtype=torch.long, device=device),
    ).reshape(S * n_tpf, 64)
    tile_valid = tile_gidx >= 0
    tile_sizes_all = tile_sizes_t.repeat(S)
    return spec_idx, tile_gidx, tile_valid, tile_sizes_all, n_tpf


@triton.jit
def _hierarchical_2d_nsa_fwd_kernel(
    Q_ptr,
    K_spec_ptr,
    V_spec_ptr,
    K_cmp_ptr,
    V_cmp_ptr,
    LogW_ptr,
    K_tile_ptr,
    V_tile_ptr,
    TileLen_ptr,
    TopIdx_ptr,
    SelMask_ptr,
    Out_ptr,
    stride_qbh, stride_qm, stride_qp, stride_qd,
    stride_sbh, stride_sl, stride_sd,
    stride_cbh, stride_ct, stride_cd,
    stride_tbh, stride_tt, stride_tp, stride_td,
    stride_ibh, stride_im, stride_ik,
    stride_mbh, stride_mm, stride_mt,
    L_SPEC,
    T_TILES,
    K_SEL,
    sm_scale,
    USE_CMP_TAIL: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n_base = tl.arange(0, BLOCK_N)

    q_ptrs = Q_ptr + pid_bh * stride_qbh + pid_m * stride_qm + offs_m[:, None] * stride_qp + offs_d[None, :] * stride_qd
    qk_scale = sm_scale * 1.4426950408889634
    q = tl.load(q_ptrs)
    q = (q * qk_scale).to(q.dtype)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # Loop 1: Exact Camera + Register tokens across all frames
    ks_base = K_spec_ptr + pid_bh * stride_sbh
    vs_base = V_spec_ptr + pid_bh * stride_sbh
    for start_s in range(0, L_SPEC, BLOCK_N):
        offs_s = start_s + offs_n_base
        mask_s = offs_s < L_SPEC
        k = tl.load(ks_base + offs_d[:, None] * stride_sd + offs_s[None, :] * stride_sl, mask=mask_s[None, :], other=0.0)
        qk = tl.dot(q, k)
        qk = tl.where(mask_s[None, :], qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = tl.load(vs_base + offs_s[:, None] * stride_sl + offs_d[None, :] * stride_sd, mask=mask_s[:, None], other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_ij

    # Loop 2: Unselected compressed 2D tiles with exact +log2(tile_size) multiplicity bias
    if USE_CMP_TAIL:
        kc_base = K_cmp_ptr + pid_bh * stride_cbh
        vc_base = V_cmp_ptr + pid_bh * stride_cbh
        mask_row = SelMask_ptr + pid_bh * stride_mbh + pid_m * stride_mm
        for start_t in range(0, T_TILES, BLOCK_N):
            offs_t = start_t + offs_n_base
            in_bounds = offs_t < T_TILES
            is_sel = tl.load(mask_row + offs_t * stride_mt, mask=in_bounds, other=1)
            keep_cmp = in_bounds & (is_sel == 0)
            logw = tl.load(LogW_ptr + offs_t, mask=in_bounds, other=0.0)
            k = tl.load(kc_base + offs_d[:, None] * stride_cd + offs_t[None, :] * stride_ct, mask=in_bounds[None, :], other=0.0)
            qk = tl.dot(q, k) + logw[None, :]
            qk = tl.where(keep_cmp[None, :], qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            v = tl.load(vc_base + offs_t[:, None] * stride_ct + offs_d[None, :] * stride_cd, mask=in_bounds[:, None], other=0.0)
            acc = tl.dot(p.to(v.dtype), v, acc)
            m_i = m_ij

    # Loop 3: Selected Top-K exact 2D spatial tiles
    idx_row = TopIdx_ptr + pid_bh * stride_ibh + pid_m * stride_im
    kt_base = K_tile_ptr + pid_bh * stride_tbh
    vt_base = V_tile_ptr + pid_bh * stride_tbh
    for r in range(0, K_SEL):
        tj = tl.load(idx_row + r * stride_ik).to(tl.int64)
        tlen = tl.load(TileLen_ptr + tj)
        mask_n = offs_n_base < tlen
        k = tl.load(kt_base + tj * stride_tt + offs_d[:, None] * stride_td + offs_n_base[None, :] * stride_tp, mask=mask_n[None, :], other=0.0)
        qk = tl.dot(q, k)
        qk = tl.where(mask_n[None, :], qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = tl.load(vt_base + tj * stride_tt + offs_n_base[:, None] * stride_tp + offs_d[None, :] * stride_td, mask=mask_n[:, None], other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_ij

    acc = acc / l_i[:, None]
    out_ptrs = Out_ptr + pid_bh * stride_qbh + pid_m * stride_qm + offs_m[:, None] * stride_qp + offs_d[None, :] * stride_qd
    tl.store(out_ptrs, acc.to(Out_ptr.dtype.element_ty))


class Hierarchical2DNSAAttn(nn.Module):
    def __init__(self, orig_attn, density=0.10, use_cmp_tail=True, scorer="quest", Hp=28, Wp=37, n_special=5):
        super().__init__()
        self.num_heads = orig_attn.num_heads
        self.head_dim = orig_attn.head_dim
        self.qkv = orig_attn.qkv
        self.q_norm = orig_attn.q_norm
        self.k_norm = orig_attn.k_norm
        self.proj = orig_attn.proj
        self.proj_drop = orig_attn.proj_drop
        self.rope = orig_attn.rope
        self.density = density
        self.use_cmp_tail = use_cmp_tail
        self.scorer = scorer
        self.Hp, self.Wp, self.n_special = Hp, Wp, n_special
        self.P = n_special + Hp * Wp
        self._layout_cache = {}

    def _get_layout(self, S, device):
        key = (S, device)
        if key not in self._layout_cache:
            self._layout_cache[key] = build_2d_tile_layout(S, self.Hp, self.Wp, self.n_special, device=device)
        return self._layout_cache[key]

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
            q3 = q.reshape(BH, L, D)
            k3 = k.reshape(BH, L, D)
            v3 = v.reshape(BH, L, D)

            spec_idx, tile_gidx, tile_valid, tile_sizes, n_tpf = self._get_layout(S, x.device)
            T = tile_gidx.shape[0]
            L_spec = spec_idx.numel()

            q_spec = q3[:, spec_idx, :]
            k_spec = k3[:, spec_idx, :].contiguous()
            v_spec = v3[:, spec_idx, :].contiguous()

            safe_idx = tile_gidx.clamp_min(0)
            q_tiles = (q3[:, safe_idx, :] * tile_valid[None, :, :, None]).contiguous()
            k_tiles = (k3[:, safe_idx, :] * tile_valid[None, :, :, None]).contiguous()
            v_tiles = (v3[:, safe_idx, :] * tile_valid[None, :, :, None]).contiguous()

            inv_sz = (1.0 / tile_sizes)[None, :, None].to(q.dtype)
            q_cmp = q_tiles.sum(dim=2) * inv_sz
            k_cmp = (k_tiles.sum(dim=2) * inv_sz).contiguous()
            v_cmp = (v_tiles.sum(dim=2) * inv_sz).contiguous()

            n_spec_qblk = (L_spec + 63) // 64
            pad_sq = n_spec_qblk * 64 - L_spec
            q_spec_blk = F.pad(q_spec, (0, 0, 0, pad_sq)).view(BH, n_spec_qblk, 64, D)
            q_all_blk = torch.cat([q_spec_blk, q_tiles], dim=1).contiguous()
            N_q = q_all_blk.shape[1]

            q_spec_mean = q_spec_blk.mean(dim=2)
            q_route_mean = torch.cat([q_spec_mean, q_cmp], dim=1)

            if self.scorer == "quest":
                k_for_max = torch.where(tile_valid[None, :, :, None], k_tiles, torch.tensor(-1e4, device=x.device, dtype=k.dtype))
                k_for_min = torch.where(tile_valid[None, :, :, None], k_tiles, torch.tensor(1e4, device=x.device, dtype=k.dtype))
                k_max = k_for_max.amax(dim=2)
                k_min = k_for_min.amin(dim=2)
                scores = torch.bmm(F.relu(q_route_mean), k_max.transpose(1, 2)) - torch.bmm(F.relu(-q_route_mean), k_min.transpose(1, 2))
            elif self.scorer == "xattn":
                # Antidiagonal 4-point probe inside valid range [0..48]
                probe_pos = torch.tensor([0, 16, 32, 48], device=x.device)
                qp = q_all_blk[:, :, probe_pos, :]
                kp = k_tiles[:, :, probe_pos, :]
                scores = torch.zeros((BH, N_q, T), device=x.device, dtype=q.dtype)
                for pi in range(4):
                    scores = scores + torch.bmm(qp[:, :, pi, :], kp[:, :, 3 - pi, :].transpose(1, 2))
            else:
                scores = torch.bmm(q_route_mean, k_cmp.transpose(1, 2))

            # Force Frame-0 tiles + self-tile
            scores[:, :, :n_tpf] = 1e4
            t_arange = torch.arange(T, device=x.device)
            scores[:, n_spec_qblk + t_arange, t_arange] = 1e4

            k_sel = min(T, max(32, int(round(T * self.density))))
            _, top_idx = torch.topk(scores, k=k_sel, dim=-1, sorted=False)
            top_idx_i32 = top_idx.to(torch.int32).contiguous()

            sel_mask = torch.zeros((BH, N_q, T), dtype=torch.uint8, device=x.device)
            sel_mask.scatter_(2, top_idx, 1)

            log2_w = torch.log2(tile_sizes).contiguous()
            tile_lens_i32 = tile_sizes.to(torch.int32).contiguous()
            out_blk = torch.empty_like(q_all_blk)

            grid = (N_q, BH)
            _hierarchical_2d_nsa_fwd_kernel[grid](
                q_all_blk, k_spec, v_spec, k_cmp, v_cmp, log2_w,
                k_tiles, v_tiles, tile_lens_i32, top_idx_i32, sel_mask, out_blk,
                q_all_blk.stride(0), q_all_blk.stride(1), q_all_blk.stride(2), q_all_blk.stride(3),
                k_spec.stride(0), k_spec.stride(1), k_spec.stride(2),
                k_cmp.stride(0), k_cmp.stride(1), k_cmp.stride(2),
                k_tiles.stride(0), k_tiles.stride(1), k_tiles.stride(2), k_tiles.stride(3),
                top_idx_i32.stride(0), top_idx_i32.stride(1), top_idx_i32.stride(2),
                sel_mask.stride(0), sel_mask.stride(1), sel_mask.stride(2),
                L_spec, T, k_sel, 1.0 / math.sqrt(D),
                USE_CMP_TAIL=self.use_cmp_tail,
                HEAD_DIM=D, BLOCK_M=64, BLOCK_N=64,
                num_warps=4, num_stages=3,
            )

            out3 = torch.empty_like(q3)
            out_spec = out_blk[:, :n_spec_qblk, :, :].reshape(BH, n_spec_qblk * 64, D)[:, :L_spec, :]
            out3[:, spec_idx, :] = out_spec
            out_tiles = out_blk[:, n_spec_qblk:, :, :]
            valid_flat = tile_valid.reshape(-1)
            dst_idx = tile_gidx.reshape(-1)[valid_flat]
            src_vals = out_tiles.reshape(BH, T * 64, D)[:, valid_flat, :]
            out3[:, dst_idx, :] = src_vals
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
        print(f"{name:44s} | ATE={a:5.2f}cm | Rot={r:4.2f}deg | AUC@5={u5:5.2f} | AUC@15={u15:5.2f} | AUC@30={u30:5.2f} | Acc={ac:4.2f} | CD={cd:5.2f} | {sec:5.2f}s", flush=True)
        del m, preds
        torch.cuda.empty_cache()

    def build_vggt_nsa(density, use_cmp, scorer):
        m = VGGT().eval()
        m.load_state_dict(base_sd, strict=True)
        for idx in range(24):
            m.aggregator.global_blocks[idx].attn = Hierarchical2DNSAAttn(
                m.aggregator.global_blocks[idx].attn, density=density, use_cmp_tail=use_cmp, scorer=scorer
            )
        return m

    def build_v1_nsa(density, use_cmp, scorer):
        m = VGGT().eval()
        m.load_state_dict(base_sd, strict=True)
        load_hybrid_checkpoint(m, "weights/flagship_polaformer_spectral8_r24.pt", map_location="cpu")
        merge_lora_weights(m)
        for idx in [10, 11, 12, 13, 14, 15, 16, 19]:
            m.aggregator.global_blocks[idx].attn = Hierarchical2DNSAAttn(
                m.aggregator.global_blocks[idx].attn, density=density, use_cmp_tail=use_cmp, scorer=scorer
            )
        return m

    eval_cfg("VGGT-1B (24L) 2D-Tile 10% NO-Tail (quest)", lambda: build_vggt_nsa(0.10, False, "quest"))
    eval_cfg("VGGT-1B (24L) 3D-NSA-Exact 10% (quest)",    lambda: build_vggt_nsa(0.10, True,  "quest"))
    eval_cfg("VGGT-1B (24L) 3D-NSA-Exact 10% (mean)",     lambda: build_vggt_nsa(0.10, True,  "mean"))
    eval_cfg("VGGT-1B (24L) 3D-NSA-Exact 10% (xattn)",    lambda: build_vggt_nsa(0.10, True,  "xattn"))
    eval_cfg("v1 (16Lin) + 8x 2D-Tile 10% NO-Tail",       lambda: build_v1_nsa(0.10, False, "quest"))
    eval_cfg("v1 (16Lin) + 8x 3D-NSA-Exact 10% (quest)",  lambda: build_v1_nsa(0.10, True,  "quest"))
    eval_cfg("v1 (16Lin) + 8x 3D-NSA-Exact 10% (mean)",   lambda: build_v1_nsa(0.10, True,  "mean"))


if __name__ == "__main__":
    main()
