"""Stage-2 Decoupled End-to-End Hybrid Distillation: Spectral-Guided Bidirectional MesaNet (16L) + MSA2/DSA (8L).

Combines the two pure 2026 frontier LLM mechanisms guided by our 24-layer SVD spectral profile:
  - 16 Low-Rank Diffuse Layers [0..9, 17, 18, 20..23]:
      Closed-Form Bidirectional MesaNet (Exact Ridge-Regression Delta Attention, strictly O(N))
  - 8 High-Rank Epipolar Layers [10..16, 19]:
      MiniMax MSA2 (arXiv:2612.07395) + DeepSeek-V3.2 DSA Block-Sparse Attention (strictly O(N))

Follows DeepSeek-V3.2 DSA decoupled training discipline:
  - Initializes 16L MesaNet from Stage-1 attention-transfer weights (or fresh orthogonal init).
  - Initializes 8L MSA2 Index Branch from Stage-1 KL-distilled weights, and DETACHES Top-K
    indices from the main backbone gradient flow during Stage-2 (eliminating gradient conflict!).
  - Unfreezes: 16L MesaNet cores/gates + 8L MSA2 tail soft-poolers + 24L global LoRA (r=24,
    merged into base nn.Linear at inference for ZERO overhead!).
  - Multi-length curriculum (N in {12, 20, 28, 36}) on strictly R2-disjoint scenes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "vggt"))

from scripts.eval_full_7scenes_unbiased import attach_msa2_shape_hook
from src.distill_dataset import MultiViewDistillDataset
from src.linear_attn import LoRALinear
from src.mesanet_attn import MesaNetGlobalAttention
from src.msa2_sparse import MSA2SparseGlobalAttention
from vggt.models.vggt import VGGT

LOW_RANK_16 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 18, 20, 21, 22, 23]
EPIPOLAR_8 = [10, 11, 12, 13, 14, 15, 16, 19]


class VGGTWithFeatures(nn.Module):
    def __init__(self, vggt: VGGT) -> None:
        super().__init__()
        self.vggt = vggt

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        agg_tokens_list, patch_start_idx = self.vggt.aggregator(images)
        with torch.amp.autocast("cuda", enabled=False):
            pose_enc = self.vggt.camera_head(agg_tokens_list)[-1]
            depth, depth_conf = self.vggt.depth_head(
                agg_tokens_list, images=images, patch_start_idx=patch_start_idx
            )
            world_points, _ = self.vggt.point_head(
                agg_tokens_list, images=images, patch_start_idx=patch_start_idx
            )
        return {
            "pose_enc": pose_enc,
            "depth": depth,
            "depth_conf": depth_conf,
            "world_points": world_points,
            "agg_last": agg_tokens_list[-1],
        }


def compute_distill_loss(
    stu: dict[str, torch.Tensor],
    tea: dict[str, torch.Tensor],
    w_pose: float = 10.0,
    w_depth: float = 2.0,
    w_pts: float = 2.0,
    w_conf: float = 0.5,
    w_feat: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    # Sharp beta=0.005 preserves full L1 gradient down to sub-degree (<0.5 deg) pose precision (AUC@5)!
    l_pose = F.smooth_l1_loss(stu["pose_enc"].float(), tea["pose_enc"].float(), beta=0.005)
    d_s = stu["depth"].float().clamp_min(1e-3)
    d_t = tea["depth"].float().clamp_min(1e-3)
    l_depth = F.l1_loss(torch.log(d_s), torch.log(d_t))
    c_s = stu["depth_conf"].float().clamp_min(1e-3)
    c_t = tea["depth_conf"].float().clamp_min(1e-3)
    l_conf = F.smooth_l1_loss(torch.log(c_s), torch.log(c_t), beta=0.1)
    l_pts = F.smooth_l1_loss(stu["world_points"].float(), tea["world_points"].float(), beta=0.1)
    l_feat = F.smooth_l1_loss(stu["agg_last"].float(), tea["agg_last"].float(), beta=0.1)
    total = w_pose * l_pose + w_depth * l_depth + w_pts * l_pts + w_conf * l_conf + w_feat * l_feat
    return total, {
        "total": total.item(),
        "pose": l_pose.item(),
        "depth": l_depth.item(),
        "pts": l_pts.item(),
        "feat": l_feat.item(),
    }


def extract_incremental_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    keep_keys = (
        ".linear_core.",
        ".calib_scale",
        ".calib_bias",
        ".gate_down.",
        ".gate_up.",
        ".beta_proj.",
        ".rope_gate",
        ".indexer.",
        ".tail_w_pool",
        ".lora_a",
        ".lora_b",
    )
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if any(t in k for t in keep_keys)}


@torch.no_grad()
def evaluate_val(student_w: VGGTWithFeatures, teacher_w: VGGTWithFeatures, val_loader: DataLoader, device: str, max_batches: int = 10):
    student_w.eval()
    sums = {"total": 0.0, "pose": 0.0, "depth": 0.0, "pts": 0.0, "feat": 0.0}
    cnt = 0
    for bi, images in enumerate(val_loader):
        if bi >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tea = teacher_w(images)
            stu = student_w(images)
        _, parts = compute_distill_loss(stu, tea)
        for k in sums:
            sums[k] += parts[k]
        cnt += 1
    return {f"val_{k}": sums[k] / max(1, cnt) for k in sums}


def main():
    parser = argparse.ArgumentParser(description="Stage-2 Spectral-MesaNet + MSA2/DSA Hybrid Distillation")
    parser.add_argument("--vggt-ckpt", type=str, default="checkpoints/VGGT-1B/model.pt")
    parser.add_argument("--mesa-stage1-ckpt", type=str, default=None, help="Optional Stage-1 MesaNet checkpoint")
    parser.add_argument("--msa2-indexer-ckpt", type=str, default=None, help="Stage-1 KL-distilled MSA2 Indexer checkpoint")
    parser.add_argument("--data-root", type=str, default="data/distill_compact")
    parser.add_argument("--output-dir", type=str, default="outputs/stage2_spectral_mesa_msa2")
    # MesaNet config
    parser.add_argument("--feat-dim", type=int, default=256)
    parser.add_argument("--feature-map", type=str, default="silu_sym")
    parser.add_argument("--rope-mode", type=str, default="gated")
    parser.add_argument("--use-ridge-solve", type=int, default=1)
    parser.add_argument("--use-rms-norm", type=int, default=0)
    parser.add_argument("--use-beta-gate", type=int, default=1)
    # MSA2 config
    parser.add_argument("--msa2-groups", type=int, default=16)
    parser.add_argument("--msa2-idx-heads", type=int, default=2)
    parser.add_argument("--msa2-d-idx", type=int, default=32)
    parser.add_argument("--use-box-envelope", type=int, default=1)
    parser.add_argument("--sparse-density", type=float, default=0.12)
    parser.add_argument("--k-max", type=int, default=400)
    parser.add_argument("--no-cmp-tail", action="store_true")
    parser.add_argument("--enable-sparse-in-train", action="store_true", help="Enable MSA2 sparse routing during Stage-2 forward")
    # Training config
    parser.add_argument("--lora-rank", type=int, default=24)
    parser.add_argument("--lora-alpha", type=float, default=48.0)
    parser.add_argument("--view-choices", type=str, default="12,20,28,36")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--mesa-lr-mult", type=float, default=2.0)
    parser.add_argument("--val-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_sd = torch.load(args.vggt_ckpt, map_location="cpu", weights_only=True)
    teacher = VGGT().eval()
    teacher.load_state_dict(base_sd, strict=True)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher_w = VGGTWithFeatures(teacher.to(device))

    student = VGGT()
    student.load_state_dict(base_sd, strict=True)
    for p in student.parameters():
        p.requires_grad_(False)

    # 1. Inject 16L Closed-Form Bidirectional MesaNet
    for l in LOW_RANK_16:
        blk = student.aggregator.global_blocks[l]
        blk.attn = MesaNetGlobalAttention(
            blk.attn,
            feat_dim=args.feat_dim,
            feature_map=args.feature_map,
            rope_mode=args.rope_mode,
            use_ridge_solve=bool(args.use_ridge_solve),
            use_output_gate=True,
            use_rms_norm=bool(args.use_rms_norm),
            use_beta_gate=bool(args.use_beta_gate),
        )

    if args.mesa_stage1_ckpt:
        s1_mesa = torch.load(args.mesa_stage1_ckpt, map_location="cpu")
        sd_m = s1_mesa["state_dict"] if "state_dict" in s1_mesa else s1_mesa
        # Map keys either directly or from ModuleDict {str(l): ...}
        mapped = {}
        for k, v in sd_m.items():
            if k.startswith("aggregator."):
                mapped[k] = v
            else:
                parts = k.split(".", 1)
                if parts[0].isdigit():
                    mapped[f"aggregator.global_blocks.{parts[0]}.attn.{parts[1]}"] = v
        missing, unexpected = student.load_state_dict(mapped, strict=False)
        print(f"[Stage 2] Loaded MesaNet Stage-1 from {args.mesa_stage1_ckpt} (loaded={len(mapped)}, unexpected={len(unexpected)})", flush=True)

    # 2. Inject 8L MSA2/DSA Sparse Attention
    msa2_mods = []
    for l in EPIPOLAR_8:
        blk = student.aggregator.global_blocks[l]
        m = MSA2SparseGlobalAttention(
            blk.attn,
            num_groups=args.msa2_groups,
            idx_heads_per_group=args.msa2_idx_heads,
            d_idx=args.msa2_d_idx,
            block_size=64,
            density=args.sparse_density if args.enable_sparse_in_train else 1.0,
            k_max=args.k_max,
            use_cmp_tail=not args.no_cmp_tail,
            use_pv_skip=True,
            use_box_envelope=bool(args.use_box_envelope),
        )
        blk.attn = m
        msa2_mods.append(m)
    attach_msa2_shape_hook(student, msa2_mods)

    if args.msa2_indexer_ckpt:
        idx_ckpt = torch.load(args.msa2_indexer_ckpt, map_location="cpu")
        idx_sd = idx_ckpt["state_dict"]
        mapped_idx = {}
        for k, v in idx_sd.items():
            parts = k.split(".", 1)
            if parts[0].isdigit():
                mapped_idx[f"aggregator.global_blocks.{parts[0]}.attn.indexer.{parts[1]}"] = v
        student.load_state_dict(mapped_idx, strict=False)
        print(f"[Stage 2] Loaded KL-distilled MSA2 Index Branch from {args.msa2_indexer_ckpt} ({len(mapped_idx)} tensors)", flush=True)

    # 3. Inject LoRA into all 24 global_blocks (qkv + proj)
    if args.lora_rank > 0:
        for blk in student.aggregator.global_blocks:
            blk.attn.qkv = LoRALinear(blk.attn.qkv, rank=args.lora_rank, alpha=args.lora_alpha)
            blk.attn.proj = LoRALinear(blk.attn.proj, rank=args.lora_rank, alpha=args.lora_alpha)

    # 4. Optional gradient checkpointing
    if args.grad_checkpoint:
        def _wrap(blk: nn.Module):
            orig = blk.forward
            def ckpt_fwd(x, pos=None):
                return grad_ckpt(orig, x, pos, use_reentrant=False)
            blk.forward = ckpt_fwd
        for blk in student.aggregator.frame_blocks:
            _wrap(blk)
        for blk in student.aggregator.global_blocks:
            _wrap(blk)

    # 5. Freeze Indexer (DeepSeek-V3.2 DSA detach!) & collect trainable params
    mesa_params, lora_params = [], []
    for name, p in student.named_parameters():
        if ".indexer." in name:
            p.requires_grad_(False)
        elif any(t in name for t in (".linear_core.", ".calib_scale", ".calib_bias", ".gate_down.", ".gate_up.", ".beta_proj.", ".rope_gate", ".tail_w_pool")):
            p.requires_grad_(True)
            mesa_params.append(p)
        elif any(t in name for t in (".lora_a", ".lora_b")):
            p.requires_grad_(True)
            lora_params.append(p)
        else:
            p.requires_grad_(False)

    student = student.to(device)
    student_w = VGGTWithFeatures(student)

    n_m = sum(p.numel() for p in mesa_params)
    n_l = sum(p.numel() for p in lora_params)
    print(
        f"[Stage 2] 16L MesaNet (D_f={args.feat_dim}, {args.feature_map}, rope={args.rope_mode}, ridge={bool(args.use_ridge_solve)}) + "
        f"8L MSA2/DSA (G={args.msa2_groups}, density={args.sparse_density}, train_sparse={args.enable_sparse_in_train}) | "
        f"trainable: mesa={n_m/1e6:.3f}M + lora={n_l/1e6:.3f}M = {(n_m+n_l)/1e6:.3f}M",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [
            {"params": mesa_params, "lr": args.lr * args.mesa_lr_mult},
            {"params": lora_params, "lr": args.lr},
        ],
        weight_decay=1e-4,
    )
    warmup = min(40, max(10, args.steps // 15))

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, args.steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    view_choices = tuple(int(x) for x in args.view_choices.split(",") if x.strip())
    train_ds = MultiViewDistillDataset(args.data_root, split="train", num_views=16, view_choices=view_choices, samples_per_epoch=2000)
    val_ds = MultiViewDistillDataset(args.data_root, split="val", num_views=16, samples_per_epoch=16)
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    cfg_save = {
        "stage": 2,
        "arch": "spectral_mesanet_msa2",
        "low_rank_layers": LOW_RANK_16,
        "epipolar_layers": EPIPOLAR_8,
        "feat_dim": args.feat_dim,
        "feature_map": args.feature_map,
        "rope_mode": args.rope_mode,
        "use_ridge_solve": bool(args.use_ridge_solve),
        "use_output_gate": True,
        "use_rms_norm": bool(args.use_rms_norm),
        "use_beta_gate": bool(args.use_beta_gate),
        "msa2_groups": args.msa2_groups,
        "msa2_idx_heads": args.msa2_idx_heads,
        "msa2_d_idx": args.msa2_d_idx,
        "use_box_envelope": bool(args.use_box_envelope),
        "sparse_density": args.sparse_density,
        "k_max": args.k_max,
        "use_cmp_tail": not args.no_cmp_tail,
        "use_pv_skip": True,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
    }

    def save_ckpt(tag: str, metrics: dict):
        torch.save({"config": cfg_save, "metrics": metrics, "state_dict": extract_incremental_state_dict(student)}, out_dir / f"stage2_{tag}.pt")

    init_val = evaluate_val(student_w, teacher_w, val_loader, device)
    best_val = init_val["val_total"]
    print(f"  [Init Val] total={init_val['val_total']:.4f} | pose={init_val['val_pose']:.4f} | depth={init_val['val_depth']:.4f} | pts={init_val['val_pts']:.4f}", flush=True)
    save_ckpt("init", init_val)

    all_trainable = mesa_params + lora_params
    history = [{"step": 0, **init_val}]
    it = iter(train_loader)
    t0 = time.time()

    for step in range(1, args.steps + 1):
        student_w.train()
        opt.zero_grad(set_to_none=True)
        acc = {"total": 0.0, "pose": 0.0, "depth": 0.0, "pts": 0.0, "feat": 0.0}

        for _ in range(args.grad_accum):
            try:
                images = next(it)
            except StopIteration:
                it = iter(train_loader)
                images = next(it)
            images = images.to(device, non_blocking=True)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                tea = teacher_w(images)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                stu = student_w(images)
            loss, parts = compute_distill_loss(stu, tea)
            (loss / args.grad_accum).backward()
            for k in acc:
                acc[k] += parts[k] / args.grad_accum

        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            lr_now = opt.param_groups[-1]["lr"]
            print(
                f"  step {step:4d}/{args.steps} | total={acc['total']:.4f} | pose={acc['pose']:.4f} | "
                f"depth={acc['depth']:.4f} | pts={acc['pts']:.4f} | feat={acc['feat']:.4f} | lr={lr_now:.2e} | {time.time()-t0:.1f}s",
                flush=True,
            )
            history.append({"step": step, **acc})

        if step % args.val_every == 0 or step == args.steps:
            vm = evaluate_val(student_w, teacher_w, val_loader, device)
            print(f"  [Val @ {step:4d}] total={vm['val_total']:.4f} | pose={vm['val_pose']:.4f} | depth={vm['val_depth']:.4f} | pts={vm['val_pts']:.4f}", flush=True)
            history.append({"step": step, **vm})
            if vm["val_total"] < best_val:
                best_val = vm["val_total"]
                save_ckpt("best", vm)
                print(f"    -> New best checkpoint saved (val_total={best_val:.4f})", flush=True)

    save_ckpt("last", vm)
    (out_dir / "stage2_history.json").write_text(json.dumps(history, indent=2))
    print(f"[Stage 2] Finished in {time.time()-t0:.1f}s | best_val={best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
