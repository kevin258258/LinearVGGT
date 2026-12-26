"""5-Minute Stage-1 Attention-Transfer Shootout on the 16 Low-Rank Layers of VGGT-1B.

Directly compares our old additive PolaFormer against 2026 Frontier LLM Closed-Form
Bidirectional MesaNet (Ridge-Regression Delta Attention) ablations on IDENTICAL teacher
(x, q, k, v) activations across the 16 SVD-diagnosed low-rank layers [0..9, 17, 18, 20..23]:
  1. polaformer_baseline   : Old additive polarity kernel (no Gram whitening, no gate)
  2. mesanet_128_noridge   : Additive control with L2-norm + RMSNorm + Output Gate
  3. mesanet_128_fullrope  : Closed-form Ridge Solve (D_f=128) + Full 2D RoPE
  4. mesanet_128_nope      : Closed-form Ridge Solve (D_f=128) + NoPE (HALO/Kimi Linear)
  5. mesanet_128_gatedrope : Closed-form Ridge Solve (D_f=128) + Learnable RoPE Gate
  6. mesanet_256_gatedrope : Closed-form Ridge Solve (D_f=256) + Learnable RoPE Gate

Also benchmarks single-layer A800 latency at N=200 (L=208,200) and N=400 (L=416,400)
to verify strict O(N) scaling and <3 ms/layer speed!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "vggt"))

from src.distill_dataset import MultiViewDistillDataset
from src.linear_attn import LinearGlobalAttention
from src.mesanet_attn import MesaNetGlobalAttention
from vggt.models.vggt import VGGT

LOW_RANK_16 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 18, 20, 21, 22, 23]


def build_students(model: VGGT, variant: str) -> nn.ModuleDict:
    mods = nn.ModuleDict()
    for l in LOW_RANK_16:
        orig_attn = model.aggregator.global_blocks[l].attn
        if variant == "polaformer":
            mods[str(l)] = LinearGlobalAttention(orig_attn, operator="polaformer", use_affine_calib=True)
        elif variant == "mesa_128_noridge":
            mods[str(l)] = MesaNetGlobalAttention(orig_attn, feat_dim=128, rope_mode="full", use_ridge_solve=False, use_rms_norm=False)
        elif variant == "mesa_128_fullrope":
            mods[str(l)] = MesaNetGlobalAttention(orig_attn, feat_dim=128, rope_mode="full", use_ridge_solve=True, use_rms_norm=False)
        elif variant == "mesa_128_nope":
            mods[str(l)] = MesaNetGlobalAttention(orig_attn, feat_dim=128, rope_mode="none", use_ridge_solve=True, use_rms_norm=False)
        elif variant == "mesa_128_gatedrope":
            mods[str(l)] = MesaNetGlobalAttention(orig_attn, feat_dim=128, rope_mode="gated", use_ridge_solve=True, use_rms_norm=False)
        elif variant == "mesa_256_gated_nonorm":
            mods[str(l)] = MesaNetGlobalAttention(orig_attn, feat_dim=256, rope_mode="gated", use_ridge_solve=True, use_rms_norm=False)
        elif variant == "mesa_256_gated_rms":
            mods[str(l)] = MesaNetGlobalAttention(orig_attn, feat_dim=256, rope_mode="gated", use_ridge_solve=True, use_rms_norm=True)
        elif variant == "mesa_256_softmax":
            mods[str(l)] = MesaNetGlobalAttention(orig_attn, feat_dim=256, feature_map="softmax_sym", rope_mode="gated", use_ridge_solve=True, use_rms_norm=False)
        else:
            raise ValueError(variant)
    return mods


@torch.no_grad()
def capture_teacher_layer_io(teacher: VGGT, images: torch.Tensor):
    """Run frozen teacher once and capture (x_norm, pos, teacher_attn_out) for all 16 low-rank layers."""
    captured: dict[int, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] = {}
    hooks = []

    def make_hook(layer_idx: int):
        def _hook(module, args, kwargs, output):
            x_in = args[0]
            pos = kwargs.get("pos", args[1] if len(args) > 1 else None)
            # Compute exact pre-proj SDPA output as clean attention-core target
            B, L, C = x_in.shape
            qkv = module.qkv(x_in).reshape(B, L, 3, module.num_heads, module.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            q, k = module.q_norm(q), module.k_norm(k)
            if module.rope is not None:
                q_r = module.rope(q, pos)
                k_r = module.rope(k, pos)
            else:
                q_r, k_r = q, k
            t_out = F.scaled_dot_product_attention(q_r, k_r, v)
            captured[layer_idx] = (x_in.detach(), q.detach(), k.detach(), q_r.detach(), k_r.detach(), v.detach(), t_out.detach())
        return _hook

    for l in LOW_RANK_16:
        hooks.append(teacher.aggregator.global_blocks[l].attn.register_forward_hook(make_hook(l), with_kwargs=True))

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = teacher.aggregator(images)

    for h in hooks:
        h.remove()
    return captured


def eval_variant(teacher: VGGT, mods: nn.ModuleDict, val_loader: DataLoader, device: str, max_batches: int = 8):
    mods.eval()
    rel_mses, coss = [], []
    with torch.no_grad():
        for bi, images in enumerate(val_loader):
            if bi >= max_batches:
                break
            images = images.to(device, non_blocking=True)
            cap = capture_teacher_layer_io(teacher, images)
            for l in LOW_RANK_16:
                x_in, q_n, k_n, q_r, k_r, v, t_out = cap[l]
                m = mods[str(l)]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if isinstance(m, MesaNetGlobalAttention):
                        s_out = m.apply_mesa(x_in, q_n, k_n, q_r, k_r, v)
                    else:
                        s_out = m.apply_linear_core(q_r, k_r, v)
                sf, tf = s_out.float(), t_out.float()
                rel_mse = ((sf - tf).pow(2).mean() / tf.pow(2).mean().clamp_min(1e-6)).item()
                cos = F.cosine_similarity(sf.reshape(-1, sf.shape[-1]), tf.reshape(-1, tf.shape[-1]), dim=-1).mean().item()
                rel_mses.append(rel_mse)
                coss.append(cos)
    return sum(rel_mses) / len(rel_mses), sum(coss) / len(coss)


def bench_speed(mods: nn.ModuleDict, device: str):
    m = mods[str(LOW_RANK_16[0])].eval()
    res = {}
    for N in (200, 400):
        L = N * 1041
        q = torch.randn(1, 16, L, 64, device=device, dtype=torch.bfloat16)
        k = torch.randn(1, 16, L, 64, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, 16, L, 64, device=device, dtype=torch.bfloat16)
        x = torch.randn(1, L, 1024, device=device, dtype=torch.bfloat16)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(2):
                if isinstance(m, MesaNetGlobalAttention):
                    _ = m.apply_mesa(x, q, k, q, k, v)
                else:
                    _ = m.apply_linear_core(q, k, v)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                if isinstance(m, MesaNetGlobalAttention):
                    _ = m.apply_mesa(x, q, k, q, k, v)
                else:
                    _ = m.apply_linear_core(q, k, v)
            torch.cuda.synchronize()
            res[N] = (time.perf_counter() - t0) * 1000.0 / 5.0
        del q, k, v, x
        torch.cuda.empty_cache()
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vggt-ckpt", type=str, default="checkpoints/VGGT-1B/model.pt")
    parser.add_argument("--data-root", type=str, default="data/distill_compact")
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--num-views", type=int, default=12)
    parser.add_argument("--out-json", type=str, default="outputs/stage1_mesanet_shootout.json")
    parser.add_argument("--save-best-ckpt", type=str, default="outputs/stage1_mesanet_best.pt")
    args = parser.parse_args()

    device = "cuda"
    teacher = VGGT().eval()
    teacher.load_state_dict(torch.load(args.vggt_ckpt, map_location="cpu", weights_only=True), strict=True)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher = teacher.to(device)

    train_ds = MultiViewDistillDataset(args.data_root, split="train", num_views=args.num_views, samples_per_epoch=400)
    val_ds = MultiViewDistillDataset(args.data_root, split="val", num_views=args.num_views, samples_per_epoch=16)
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    variants = [
        "polaformer",
        "mesa_128_noridge",
        "mesa_128_fullrope",
        "mesa_128_nope",
        "mesa_128_gatedrope",
        "mesa_256_gated_nonorm",
        "mesa_256_gated_rms",
        "mesa_256_softmax",
    ]

    results = {}
    best_rel = float("inf")
    best_var = None
    for var in variants:
        torch.manual_seed(42)
        mods = build_students(teacher, var).to(device)
        params = []
        for l in LOW_RANK_16:
            m = mods[str(l)]
            if isinstance(m, MesaNetGlobalAttention):
                params.extend(list(m.mesa_params()))
            else:
                params.extend(list(m.linear_params()))
        n_params = sum(p.numel() for p in params)
        opt = torch.optim.AdamW(params, lr=5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=2e-4)

        t0 = time.time()
        it = iter(train_loader)
        for step in range(1, args.steps + 1):
            try:
                images = next(it)
            except StopIteration:
                it = iter(train_loader)
                images = next(it)
            images = images.to(device, non_blocking=True)
            cap = capture_teacher_layer_io(teacher, images)

            opt.zero_grad(set_to_none=True)
            total_loss = 0.0
            for l in LOW_RANK_16:
                x_in, q_n, k_n, q_r, k_r, v, t_out = cap[l]
                m = mods[str(l)]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if isinstance(m, MesaNetGlobalAttention):
                        s_out = m.apply_mesa(x_in, q_n, k_n, q_r, k_r, v)
                    else:
                        s_out = m.apply_linear_core(q_r, k_r, v)
                sf, tf = s_out.float(), t_out.float()
                loss = (sf - tf).pow(2).mean() / tf.pow(2).mean().clamp_min(1e-6)
                loss.backward()
                total_loss += loss.item() / len(LOW_RANK_16)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()

        val_rel, val_cos = eval_variant(teacher, mods, val_loader, device, max_batches=8)
        lat = bench_speed(mods, device)
        elapsed = time.time() - t0
        results[var] = {
            "params_m": round(n_params / 1e6, 3),
            "val_rel_mse": round(val_rel, 4),
            "val_cos": round(val_cos, 4),
            "ms_n200_per_layer": round(lat[200], 2),
            "ms_n400_per_layer": round(lat[400], 2),
            "train_s": round(elapsed, 1),
        }
        print(
            f"[{var:22s}] params={n_params/1e6:5.3f}M | Val RelMSE={val_rel:.4f} | Cos={val_cos:.4f} | "
            f"L=208k: {lat[200]:5.2f}ms | L=416k: {lat[400]:5.2f}ms | {elapsed:.1f}s",
            flush=True,
        )
        if var.startswith("mesa_") and val_rel < best_rel:
            best_rel = val_rel
            best_var = var
            keep_tokens = (".linear_core.", ".calib_scale", ".calib_bias", ".gate_down.", ".gate_up.", ".beta_proj.", ".rope_gate")
            sd_save = {k: v.detach().cpu() for k, v in mods.state_dict().items() if any(t in k for t in keep_tokens)}
            Path(args.save_best_ckpt).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"variant": var, "val_rel_mse": val_rel, "val_cos": val_cos, "state_dict": sd_save}, args.save_best_ckpt)
            print(f"  -> Saved new best MesaNet Stage-1 ckpt ({var}, RelMSE={val_rel:.4f}) to {args.save_best_ckpt}", flush=True)
        del mods, opt, sched
        torch.cuda.empty_cache()

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(results, indent=2))
    print(f"Saved shootout results to {args.out_json} (best MesaNet={best_var}, RelMSE={best_rel:.4f})", flush=True)


if __name__ == "__main__":
    main()
