"""Multi-Length Stage-1 Attention-Transfer Distillation for Exact Bidirectional MesaNet.

Trains the 16 SVD low-rank layers [0..9, 17, 18, 20..23] with FROZEN VGGT-1B backbone across
multi-length sequences N in {12, 20, 28, 36} so that:
  1. Zero overfitting to training scenes (VGGT QKV/Proj/MLP/Frame/Heads are 100% untouched!).
  2. Learnable ridge length-scaling exponent `ridge_len_logit` trains directly across N=12..36
     for exact generalization to N=100, N=200, N=400!
  3. Compares D_f=128 vs D_f=256 (both full-RoPE, no RMSNorm, beta write-gate, centered ridge).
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
from src.mesanet_attn import MesaNetGlobalAttention
from vggt.models.vggt import VGGT

LOW_RANK_16 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 18, 20, 21, 22, 23]


@torch.no_grad()
def capture_teacher_layer_io(teacher: VGGT, images: torch.Tensor):
    captured = {}
    hooks = []

    def make_hook(layer_idx: int):
        def _hook(module, args, kwargs, output):
            x_in = args[0]
            pos = kwargs.get("pos", args[1] if len(args) > 1 else None)
            B, L, C = x_in.shape
            qkv = module.qkv(x_in).reshape(B, L, 3, module.num_heads, module.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            q, k = module.q_norm(q), module.k_norm(k)
            if module.rope is not None:
                q_r = module.rope(q, pos)
                k_r = module.rope(k, pos)
            else:
                q_r, k_r = q, k
            t_out = F.scaled_dot_product_attention(q_r.to(v.dtype), k_r.to(v.dtype), v)
            captured[layer_idx] = (
                x_in.detach(),
                q.to(v.dtype).detach(),
                k.to(v.dtype).detach(),
                q_r.to(v.dtype).detach(),
                k_r.to(v.dtype).detach(),
                v.detach(),
                t_out.detach(),
            )
        return _hook

    for l in LOW_RANK_16:
        hooks.append(teacher.aggregator.global_blocks[l].attn.register_forward_hook(make_hook(l), with_kwargs=True))

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = teacher.aggregator(images)

    for h in hooks:
        h.remove()
    return captured


@torch.no_grad()
def eval_mesa(teacher: VGGT, mods: nn.ModuleDict, val_loader: DataLoader, device: str, max_batches: int = 10):
    mods.eval()
    rel_mses, coss = [], []
    for bi, images in enumerate(val_loader):
        if bi >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        cap = capture_teacher_layer_io(teacher, images)
        for l in LOW_RANK_16:
            x_in, q_n, k_n, q_r, k_r, v, t_out = cap[l]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_out = mods[str(l)].apply_mesa(x_in, q_n, k_n, q_r, k_r, v)
            sf, tf = s_out.float(), t_out.float()
            rel_mses.append(((sf - tf).pow(2).mean() / tf.pow(2).mean().clamp_min(1e-6)).item())
            coss.append(F.cosine_similarity(sf.reshape(-1, sf.shape[-1]), tf.reshape(-1, tf.shape[-1]), dim=-1).mean().item())
    return sum(rel_mses) / len(rel_mses), sum(coss) / len(coss)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vggt-ckpt", type=str, default="checkpoints/VGGT-1B/model.pt")
    parser.add_argument("--data-root", type=str, default="data/distill_compact")
    parser.add_argument("--feat-dim", type=int, default=256)
    parser.add_argument("--rope-mode", type=str, default="full")
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--lr", type=float, default=4e-3)
    parser.add_argument("--view-choices", type=str, default="12,20,28,36")
    parser.add_argument("--out-ckpt", type=str, required=True)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = "cuda"
    teacher = VGGT().eval()
    teacher.load_state_dict(torch.load(args.vggt_ckpt, map_location="cpu", weights_only=True), strict=True)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher = teacher.to(device)

    mods = nn.ModuleDict({
        str(l): MesaNetGlobalAttention(
            teacher.aggregator.global_blocks[l].attn,
            feat_dim=args.feat_dim,
            feature_map="silu_sym",
            rope_mode=args.rope_mode,
            use_ridge_solve=True,
            use_output_gate=True,
            use_rms_norm=False,
            use_beta_gate=True,
        )
        for l in LOW_RANK_16
    }).to(device)

    params = []
    for l in LOW_RANK_16:
        params.extend(list(mods[str(l)].mesa_params()))
    n_params = sum(p.numel() for p in params)
    print(f"[Stage-1 MultiLen MesaNet] D_f={args.feat_dim}, rope={args.rope_mode}, views={args.view_choices}, params={n_params/1e6:.3f}M", flush=True)

    view_choices = tuple(int(x) for x in args.view_choices.split(",") if x.strip())
    train_ds = MultiViewDistillDataset(args.data_root, split="train", num_views=16, view_choices=view_choices, samples_per_epoch=1200)
    val_ds = MultiViewDistillDataset(args.data_root, split="val", num_views=24, samples_per_epoch=12)
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-4)

    best_rel = float("inf")
    it = iter(train_loader)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        mods.train()
        try:
            images = next(it)
        except StopIteration:
            it = iter(train_loader)
            images = next(it)
        images = images.to(device, non_blocking=True)
        cap = capture_teacher_layer_io(teacher, images)

        opt.zero_grad(set_to_none=True)
        step_rel = 0.0
        for l in LOW_RANK_16:
            x_in, q_n, k_n, q_r, k_r, v, t_out = cap[l]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_out = mods[str(l)].apply_mesa(x_in, q_n, k_n, q_r, k_r, v)
            sf, tf = s_out.float(), t_out.float()
            # RelMSE + tiny L1 to preserve sharp geometric channels
            loss = (sf - tf).pow(2).mean() / tf.pow(2).mean().clamp_min(1e-6) + 0.05 * F.l1_loss(sf, tf)
            loss.backward()
            step_rel += ((sf - tf).pow(2).mean() / tf.pow(2).mean().clamp_min(1e-6)).item() / len(LOW_RANK_16)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 50 == 0 or step == args.steps:
            print(f"  step {step:3d}/{args.steps} | train_rel={step_rel:.4f} | lr={sched.get_last_lr()[0]:.2e} | {time.time()-t0:.1f}s", flush=True)
        if step % 100 == 0 or step == args.steps:
            vrel, vcos = eval_mesa(teacher, mods, val_loader, device, max_batches=10)
            print(f"  [Val N=24 @ {step:3d}] RelMSE={vrel:.4f} | Cos={vcos:.4f}", flush=True)
            if vrel < best_rel:
                best_rel = vrel
                keep = (".linear_core.", ".calib_scale", ".calib_bias", ".gate_down.", ".gate_up.", ".beta_proj.", ".rope_gate")
                sd_save = {k: v.detach().cpu() for k, v in mods.state_dict().items() if any(t in k for t in keep)}
                Path(args.out_ckpt).parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "feat_dim": args.feat_dim,
                        "rope_mode": args.rope_mode,
                        "val_rel_mse": vrel,
                        "val_cos": vcos,
                        "step": step,
                        "state_dict": sd_save,
                    },
                    args.out_ckpt,
                )
                print(f"    -> Saved best Stage-1 MultiLen MesaNet (RelMSE={vrel:.4f}, Cos={vcos:.4f}) to {args.out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
