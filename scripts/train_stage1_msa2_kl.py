"""Stage-1 DeepSeek-V3.2 DSA / MiniMax MSA2 KL-Divergence Indexer Distillation.

Freezes the entire VGGT-1B backbone and trains ONLY the lightweight MSA2 Decoupled Index
Branch (`W_q, W_k, w_pool_q, w_pool_k, log_scale`) on the 8 SVD-diagnosed high-rank
epipolar layers [10, 11, 12, 13, 14, 15, 16, 19]:

  Target distribution:
    P_tea[b_m, b_n] = Softmax_{b_n}( max_{h in group} max_{i in b_m, j in b_n} (q_i . k_j / sqrt(d)) / T )
    computed in SRAM via `_teacher_block_max_logits_kernel` (zero L x L memory!).
  Loss:
    L_KL = D_KL( P_tea || Softmax(S_idx) )
  Metric:
    Exact Top-10% & Top-12% Teacher Probability Mass Recall before vs. after KL distillation!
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
from src.msa2_sparse import (
    MSA2IndexBranch,
    build_sequence_hilbert_layout,
    compute_teacher_block_max_logits,
)
from vggt.models.vggt import VGGT

EPIPOLAR_8 = [10, 11, 12, 13, 14, 15, 16, 19]


@torch.no_grad()
def capture_epipolar_qk(teacher: VGGT, images: torch.Tensor):
    """Capture Hilbert-permuted post-RoPE (q, k) on the 8 high-rank epipolar layers."""
    _, S, _, H_img, W_img = images.shape
    Hp, Wp = H_img // 14, W_img // 14
    perm, _, n_spec_blocks = build_sequence_hilbert_layout(S, Hp, Wp, 5, 64, device=images.device)

    captured: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    hooks = []

    def make_hook(layer_idx: int):
        def _hook(module, args, kwargs, output):
            x_in = args[0]
            pos = kwargs.get("pos", args[1] if len(args) > 1 else None)
            B, L, C = x_in.shape
            qkv = module.qkv(x_in).reshape(B, L, 3, module.num_heads, module.head_dim).permute(2, 0, 3, 1, 4)
            q, k, _ = qkv.unbind(0)
            q, k = module.q_norm(q), module.k_norm(k)
            if module.rope is not None:
                q = module.rope(q, pos)
                k = module.rope(k, pos)
            q = q.to(torch.bfloat16)
            k = k.to(torch.bfloat16)
            captured[layer_idx] = (q[:, :, perm, :].contiguous().detach(), k[:, :, perm, :].contiguous().detach())
        return _hook

    for l in EPIPOLAR_8:
        hooks.append(teacher.aggregator.global_blocks[l].attn.register_forward_hook(make_hook(l), with_kwargs=True))

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = teacher.aggregator(images)

    for h in hooks:
        h.remove()
    return captured, n_spec_blocks


def compute_kl_and_recall(
    indexer: MSA2IndexBranch,
    q_p: torch.Tensor,
    k_p: torch.Tensor,
    num_groups: int,
    block_size: int = 64,
    temp: float = 1.0,
) -> tuple[torch.Tensor, float, float]:
    """Compute exact KL loss + Top-10% & Top-15% teacher probability mass recall."""
    with torch.no_grad():
        # [B, H, N_blk, N_blk] exact block-max logits from teacher
        tea_logits_h = compute_teacher_block_max_logits(q_p, k_p, block_size=block_size)
        B, H, N_blk, _ = tea_logits_h.shape
        # Group-max teacher logits matching MSA2 GQA group sharing
        tea_logits_g = tea_logits_h.view(B, num_groups, H // num_groups, N_blk, N_blk).amax(dim=2)
        p_tea = F.softmax(tea_logits_g / temp, dim=-1)  # [B, G, N_blk, N_blk]

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        s_idx = indexer(q_p, k_p)  # [B, G, N_blk, N_blk] FP32
    log_p_idx = F.log_softmax(s_idx, dim=-1)
    # Exact mean KL divergence per query block across [B, G, N_blk]
    kl = (p_tea * (p_tea.clamp_min(1e-9).log() - log_p_idx)).sum(dim=-1).mean()

    with torch.no_grad():
        k10 = max(1, int(round(N_blk * 0.10)))
        k15 = max(1, int(round(N_blk * 0.15)))
        _, idx10 = torch.topk(s_idx, k=k10, dim=-1, sorted=False)
        _, idx15 = torch.topk(s_idx, k=k15, dim=-1, sorted=False)
        rec10 = p_tea.gather(-1, idx10).sum(dim=-1).mean().item()
        rec15 = p_tea.gather(-1, idx15).sum(dim=-1).mean().item()
    return kl, rec10, rec15


@torch.no_grad()
def evaluate_indexers(teacher: VGGT, indexers: nn.ModuleDict, val_loader: DataLoader, num_groups: int, device: str, max_batches: int = 6):
    indexers.eval()
    kls, r10s, r15s = [], [], []
    for bi, images in enumerate(val_loader):
        if bi >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        cap, _ = capture_epipolar_qk(teacher, images)
        for l in EPIPOLAR_8:
            q_p, k_p = cap[l]
            kl, r10, r15 = compute_kl_and_recall(indexers[str(l)], q_p, k_p, num_groups)
            kls.append(kl.item())
            r10s.append(r10)
            r15s.append(r15)
    return sum(kls) / len(kls), sum(r10s) / len(r10s), sum(r15s) / len(r15s)


def main():
    parser = argparse.ArgumentParser(description="Stage-1 DSA/MSA2 KL-Divergence Indexer Distillation")
    parser.add_argument("--vggt-ckpt", type=str, default="checkpoints/VGGT-1B/model.pt")
    parser.add_argument("--data-root", type=str, default="data/distill_compact")
    parser.add_argument("--output-dir", type=str, default="outputs/stage1_msa2_kl")
    parser.add_argument("--num-groups", type=int, default=16)
    parser.add_argument("--idx-heads-per-group", type=int, default=2)
    parser.add_argument("--d-idx", type=int, default=32)
    parser.add_argument("--use-box-envelope", type=int, default=1)
    parser.add_argument("--view-choices", type=str, default="12,20,28")
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    teacher = VGGT().eval()
    teacher.load_state_dict(torch.load(args.vggt_ckpt, map_location="cpu", weights_only=True), strict=True)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher = teacher.to(device)

    indexers = nn.ModuleDict({
        str(l): MSA2IndexBranch(
            num_heads=16,
            head_dim=64,
            num_groups=args.num_groups,
            idx_heads_per_group=args.idx_heads_per_group,
            d_idx=args.d_idx,
            block_size=64,
            use_box_envelope=bool(args.use_box_envelope),
        )
        for l in EPIPOLAR_8
    }).to(device)

    n_params = sum(p.numel() for p in indexers.parameters())
    print(f"[MSA2 KL Stage-1] 8 epipolar layers, G={args.num_groups}, idx_h/g={args.idx_heads_per_group}, d_idx={args.d_idx}, params={n_params/1e6:.3f}M", flush=True)

    view_choices = tuple(int(x) for x in args.view_choices.split(",") if x.strip())
    train_ds = MultiViewDistillDataset(args.data_root, split="train", num_views=16, view_choices=view_choices, samples_per_epoch=600)
    val_ds = MultiViewDistillDataset(args.data_root, split="val", num_views=20, samples_per_epoch=12)
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    kl0, r10_0, r15_0 = evaluate_indexers(teacher, indexers, val_loader, args.num_groups, device)
    print(f"  [Init Val] KL={kl0:.4f} | Top-10% Mass Recall={r10_0*100:.2f}% | Top-15% Mass Recall={r15_0*100:.2f}%", flush=True)

    opt = torch.optim.AdamW(indexers.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-4)
    best_kl = kl0

    t0 = time.time()
    it = iter(train_loader)
    for step in range(1, args.steps + 1):
        indexers.train()
        try:
            images = next(it)
        except StopIteration:
            it = iter(train_loader)
            images = next(it)
        images = images.to(device, non_blocking=True)
        cap, _ = capture_epipolar_qk(teacher, images)

        opt.zero_grad(set_to_none=True)
        step_kl, step_r10, step_r15 = 0.0, 0.0, 0.0
        for l in EPIPOLAR_8:
            q_p, k_p = cap[l]
            kl, r10, r15 = compute_kl_and_recall(indexers[str(l)], q_p, k_p, args.num_groups)
            kl.backward()
            step_kl += kl.item() / len(EPIPOLAR_8)
            step_r10 += r10 / len(EPIPOLAR_8)
            step_r15 += r15 / len(EPIPOLAR_8)
        torch.nn.utils.clip_grad_norm_(indexers.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 25 == 0 or step == args.steps:
            print(
                f"  step {step:3d}/{args.steps} | KL={step_kl:.4f} | R@10%={step_r10*100:.2f}% | R@15%={step_r15*100:.2f}% | "
                f"lr={sched.get_last_lr()[0]:.2e} | {time.time()-t0:.1f}s",
                flush=True,
            )

        if step % 50 == 0 or step == args.steps:
            vkl, vr10, vr15 = evaluate_indexers(teacher, indexers, val_loader, args.num_groups, device)
            print(f"  [Val @ {step:3d}] KL={vkl:.4f} | Top-10% Recall={vr10*100:.2f}% | Top-15% Recall={vr15*100:.2f}%", flush=True)
            if vkl < best_kl:
                best_kl = vkl
                torch.save(
                    {
                        "config": {
                            "epipolar_layers": EPIPOLAR_8,
                            "num_groups": args.num_groups,
                            "idx_heads_per_group": args.idx_heads_per_group,
                            "d_idx": args.d_idx,
                            "use_box_envelope": bool(args.use_box_envelope),
                        },
                        "metrics": {"val_kl": vkl, "val_r10": vr10, "val_r15": vr15, "step": step},
                        "state_dict": indexers.state_dict(),
                    },
                    out_dir / "msa2_indexer_best.pt",
                )

    print(f"[MSA2 KL Stage-1] Done in {time.time()-t0:.1f}s | best_val_kl={best_kl:.4f}", flush=True)


if __name__ == "__main__":
    main()
