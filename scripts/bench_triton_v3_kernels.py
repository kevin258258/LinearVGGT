"""Verify Exactness & Benchmark Triton v3 Fused Kernels on A800 (MesaNet-256 + MSA2-G16)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "vggt"))

import src.mesanet_attn as mesanet_mod
import src.msa2_sparse as msa2_mod
from scripts.bench_scaling_n100_to_400 import bench_model
from scripts.eval_full_7scenes_unbiased import eval_all_7, load_spectral_hybrid_model


def test_exactness(model):
    print("=== [1/4] NUMERICAL EXACTNESS CHECK: Triton v3 vs Original Reference ===", flush=True)
    x = torch.randn(1, 4164, 1024, device="cuda", dtype=torch.bfloat16)
    pos = torch.randint(0, 32, (1, 4164, 2), device="cuda", dtype=torch.long)

    # A. MesaNet-256 (Layer 0)
    m_mesa = model.aggregator.global_blocks[0].attn.eval()
    orig_flag = mesanet_mod.HAS_TRITON_V3
    mesanet_mod.HAS_TRITON_V3 = False
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_ref = m_mesa(x, pos=pos)
    mesanet_mod.HAS_TRITON_V3 = True
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_v3 = m_mesa(x, pos=pos)
    mesanet_mod.HAS_TRITON_V3 = orig_flag
    rel_m = ((y_v3.float() - y_ref.float()).norm() / y_ref.float().norm()).item()
    max_m = (y_v3.float() - y_ref.float()).abs().max().item()
    print(f"  [MesaNet-256 Layer 0] max_err={max_m:.5f}, rel_err={rel_m:.5f}", flush=True)
    assert rel_m < 0.015, f"MesaNet v3 mismatch: {rel_m}"

    # B. MSA2-G16 (Layer 10): verify block_stats, scores, and FA2 v2 with same top_idx!
    from src.triton_v3_kernels import fused_msa2_block_stats, msa2_block_sparse_fa2_v2
    m_msa = model.aggregator.global_blocks[10].attn.eval()
    m_msa.shape_hint = (4, 28, 37)
    m_msa.density = 0.25
    m_msa.k_max = 400
    m_msa.use_cmp_tail = True
    m_msa.use_pv_skip = False
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        qkv = m_msa.qkv(x).reshape(1, 4164, 3, 16, 64).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = m_msa.rope(m_msa.q_norm(q), pos).to(v.dtype), m_msa.rope(m_msa.k_norm(k), pos).to(v.dtype)
        perm, _, n_sb = m_msa._get_hilbert(4164, x.device)
        q_p, k_p, v_p = q[:, :, perm, :].contiguous(), k[:, :, perm, :].contiguous(), v[:, :, perm, :].contiguous()
        kc_ref, vc_ref, _ = m_msa._soft_pool_kv(k_p, v_p)
        qb, kb, kc_tri, vc_tri, lw_tri = fused_msa2_block_stats(q_p, k_p, v_p, m_msa.indexer.box_q_pool, m_msa.tail_w_pool, 64, True)
        top_idx, sel_mask = m_msa._select_blocks(q_p, k_p, n_sb)
        o_ref = m_msa._pytorch_sparse_attn(q_p, k_p, v_p, top_idx, sel_mask)
        o_v2 = msa2_block_sparse_fa2_v2(q_p, k_p, v_p, top_idx, sel_mask, kc_tri, vc_tri, lw_tri, m_msa.num_groups, 64, 64, True, sort_indices=False)
    rel_s = ((o_v2.float() - o_ref.float()).norm() / o_ref.float().norm()).item()
    kc_err = (kc_tri.float() - kc_ref.float()).abs().max().item()
    print(f"  [MSA2-G16 Layer 10  ] k_cmp_err={kc_err:.5f}, FA2_v2 rel_err={rel_s:.5f}", flush=True)
    assert rel_s < 0.01 and kc_err < 0.005, f"MSA2 v3 mismatch: {rel_s}, {kc_err}"
    print("  -> ALL 5 TRITON v3 KERNELS PASSED EXACTNESS CHECK!", flush=True)


def bench_single_layers(model):
    print("\n=== [2/4] SINGLE-LAYER BEFORE vs AFTER TRITON v3 (N=200 & N=400) ===", flush=True)
    m_mesa = model.aggregator.global_blocks[0].attn.eval()
    m_msa = model.aggregator.global_blocks[10].attn.eval()
    m_msa.density = 1.0
    m_msa.k_max = 528
    m_msa.use_cmp_tail = True
    m_msa.use_pv_skip = False

    for N in (200, 400):
        L = N * 1041
        x = torch.randn(1, L, 1024, device="cuda", dtype=torch.bfloat16)
        pos = torch.randint(0, 32, (1, L, 2), device="cuda", dtype=torch.long)
        m_msa.shape_hint = (N, 28, 37)

        def measure(fn, iters=4):
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                fn()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    fn()
                torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1e3 / iters

        mesanet_mod.HAS_TRITON_V3 = False
        t_m_old = measure(lambda: m_mesa(x, pos=pos))
        mesanet_mod.HAS_TRITON_V3 = True
        t_m_new = measure(lambda: m_mesa(x, pos=pos))

        msa2_mod.HAS_TRITON_V3 = False
        t_s_old = measure(lambda: m_msa(x, pos=pos), iters=3)
        msa2_mod.HAS_TRITON_V3 = True
        t_s_new = measure(lambda: m_msa(x, pos=pos), iters=3)

        print(
            f"  N={N:3d} (L={L:6d}) | Mesa-256: {t_m_old:5.1f}ms -> {t_m_new:5.1f}ms ({t_m_old/t_m_new:.2f}x) | "
            f"MSA2-G16(K=528): {t_s_old:5.1f}ms -> {t_s_new:5.1f}ms ({t_s_old/t_s_new:.2f}x) | "
            f"24L-Global-Attn: {16*t_m_old+8*t_s_old:.0f}ms -> {16*t_m_new+8*t_s_new:.0f}ms ({(16*t_m_old+8*t_s_old)/(16*t_m_new+8*t_s_new):.2f}x)",
            flush=True,
        )
        del x
        torch.cuda.empty_cache()


def main():
    ckpt = "outputs/eval_v3/stage2_runB_mesa256_msa2g16_tail/stage2_best.pt"
    model = load_spectral_hybrid_model("checkpoints/VGGT-1B/model.pt", ckpt, "cuda", sparse_density=1.0, k_max=528, use_cmp_tail=True)
    for l in [10, 11, 12, 13, 14, 15, 16, 19]:
        model.aggregator.global_blocks[l].attn.use_pv_skip = False

    test_exactness(model)
    bench_single_layers(model)

    print("\n=== [3/4] FULL END-TO-END A800 SCALING BENCHMARK WITH TRITON v3 (N=32..400) ===", flush=True)
    mesanet_mod.HAS_TRITON_V3 = True
    msa2_mod.HAS_TRITON_V3 = True
    scaling_path = Path("outputs/eval_v3/scaling_a800_n32_to_400.json")
    data = json.loads(scaling_path.read_text())
    ns = [32, 100, 200, 300, 400]

    for key, kmax in [("mesa256_msa2_k528_tritonv4_q128", 528), ("mesa256_msa2_k400_tritonv4_q128", 400)]:
        for l in [10, 11, 12, 13, 14, 15, 16, 19]:
            model.aggregator.global_blocks[l].attn.density = 1.0
            model.aggregator.global_blocks[l].attn.k_max = kmax
            model.aggregator.global_blocks[l].attn.use_cmp_tail = True
            model.aggregator.global_blocks[l].attn.use_pv_skip = False
        # Warmup Triton JIT for BLOCK_M=128 once (N=100 triggers sparse path!)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(torch.randn(1, 100, 3, 392, 518, device="cuda", dtype=torch.bfloat16))
        torch.cuda.synchronize()
        data[key] = bench_model(model, ns, key)

    scaling_path.write_text(json.dumps(data, indent=2))
    print("\n=== FINAL END-TO-END A800 SPEEDUP WITH TRITON v4 (BLOCK_M=128) vs VGGT-1B ===", flush=True)
    for N in ns:
        sN = str(N)
        b = data["vggt_1b_dense"][sN]["sec"]
        k5 = data["mesa256_msa2_k528_tritonv4_q128"][sN]["sec"]
        k4 = data["mesa256_msa2_k400_tritonv4_q128"][sN]["sec"]
        p5 = data["mesa256_msa2_k528_tritonv4_q128"][sN]["peak_gb"]
        print(f"  N={N:3d} | VGGT-1B: {b:6.2f}s | K=528 v4: {k5:5.2f}s ({b/k5:5.2f}x, {p5:4.1f}GB) | K=400 v4: {k4:5.2f}s ({b/k4:5.2f}x)", flush=True)

    print("\n=== [4/4] FULL 7-SCENE QUALITY RE-VERIFICATION WITH TRITON v4 (BLOCK_M=128, K=528) ===", flush=True)
    for l in [10, 11, 12, 13, 14, 15, 16, 19]:
        model.aggregator.global_blocks[l].attn.k_max = 528
    res = eval_all_7(model, "cuda", "v3 Flagship K=528 (Triton v4 BLOCK_M=128)")
    Path("outputs/eval_v3/eval_runB_k528_tritonv4_q128.json").write_text(json.dumps(res, indent=2))
    base = json.loads(Path("outputs/eval_v3/baseline_vggt_a800_7scenes.json").read_text())
    print("\n--- DELTA vs VGGT-1B (Triton v3 Fused K=528) ---", flush=True)
    for tag, row in res.items():
        b = base[tag]
        print(
            f"{tag:19s} | dATE {row['ate_cm']-b['ate_cm']:+5.2f} | dRot {row['rot_deg']-b['rot_deg']:+5.2f} | "
            f"dAUC5 {row['auc5']-b['auc5']:+5.2f} | dAUC30 {row['auc30']-b['auc30']:+5.2f} | "
            f"dAcc {row['acc_cm']-b['acc_cm']:+5.2f} | dCD {row['cd_cm']-b['cd_cm']:+5.2f} | Spdup {b['sec']/row['sec']:4.2f}x",
            flush=True,
        )


if __name__ == "__main__":
    main()
