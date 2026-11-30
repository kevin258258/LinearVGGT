#!/usr/bin/env python3
"""Stage 2: End-to-End Unlabeled Self-Distillation (LoRA + Linear Cores) for Hybrid LinearVGGT.

Initializes the student from a Stage-1 checkpoint (or fresh hybrid injection), wraps
global_blocks qkv/proj with LoRA (rank r), freezes all base VGGT weights, and distills
the student end-to-end against the frozen VGGT-1B teacher on unlabeled multi-view clips.

Distillation loss (fully unlabeled, R2-compliant):
  L = w_pose * SmoothL1(pose_enc_s, pose_enc_t)
    + w_depth * L1(log(depth_s + eps), log(depth_t + eps))
    + w_pts * SmoothL1(world_points_s, world_points_t)
    + w_feat * SmoothL1(agg_last_s, agg_last_t)

Supports 4x H20 DDP via torchrun, gradient accumulation, and compact delta checkpoints.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "third_party" / "vggt"))

from vggt.models.vggt import VGGT
from src.distill_dataset import MultiViewDistillDataset
from src.linear_attn import (
    extract_hybrid_state_dict,
    inject_hybrid_linear_attention,
    inject_stage2_lora,
    load_hybrid_checkpoint,
    resolve_softmax_layers,
)


def init_distributed() -> tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world_size, local_rank
    torch.cuda.set_device(0)
    return 0, 1, 0


class VGGTWithFeatures(nn.Module):
    """DDP-safe wrapper running aggregator + camera/depth/point heads."""

    def __init__(self, vggt: VGGT) -> None:
        super().__init__()
        self.vggt = vggt

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        agg_tokens_list, patch_start_idx = self.vggt.aggregator(images)
        with torch.amp.autocast("cuda", enabled=False):
            pose_enc_list = self.vggt.camera_head(agg_tokens_list)
            pose_enc = pose_enc_list[-1]
            depth, depth_conf = self.vggt.depth_head(
                agg_tokens_list, images=images, patch_start_idx=patch_start_idx
            )
            world_points, world_points_conf = self.vggt.point_head(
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
    w_pose: float = 5.0,
    w_depth: float = 1.0,
    w_pts: float = 1.0,
    w_feat: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    l_pose = F.smooth_l1_loss(stu["pose_enc"].float(), tea["pose_enc"].float(), beta=0.05)

    d_s = stu["depth"].float().clamp_min(1e-3)
    d_t = tea["depth"].float().clamp_min(1e-3)
    l_depth = F.l1_loss(torch.log(d_s), torch.log(d_t))

    l_pts = F.smooth_l1_loss(stu["world_points"].float(), tea["world_points"].float(), beta=0.1)
    l_feat = F.smooth_l1_loss(stu["agg_last"].float(), tea["agg_last"].float(), beta=0.1)

    total = w_pose * l_pose + w_depth * l_depth + w_pts * l_pts + w_feat * l_feat
    return total, {
        "total": total.item(),
        "pose": l_pose.item(),
        "depth": l_depth.item(),
        "pts": l_pts.item(),
        "feat": l_feat.item(),
    }


@torch.no_grad()
def evaluate_val(
    student_wrapper: VGGTWithFeatures,
    teacher_wrapper: VGGTWithFeatures,
    val_loader: DataLoader,
    device: torch.device,
    world_size: int,
    max_batches: int,
) -> dict[str, float]:
    student_wrapper.eval()
    sums = {"total": 0.0, "pose": 0.0, "depth": 0.0, "pts": 0.0, "feat": 0.0}
    cnt = 0
    for b_idx, images in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tea = teacher_wrapper(images)
            stu = student_wrapper(images)
        _, parts = compute_distill_loss(stu, tea)
        for k in sums:
            sums[k] += parts[k]
        cnt += 1

    vec = torch.tensor(
        [sums["total"], sums["pose"], sums["depth"], sums["pts"], sums["feat"], float(cnt)],
        device=device,
    )
    if world_size > 1:
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    denom = max(1.0, vec[5].item())
    return {
        "val_total": vec[0].item() / denom,
        "val_pose": vec[1].item() / denom,
        "val_depth": vec[2].item() / denom,
        "val_pts": vec[3].item() / denom,
        "val_feat": vec[4].item() / denom,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 End-to-End Self-Distillation for Hybrid LinearVGGT")
    parser.add_argument("--vggt-ckpt", type=str, required=True)
    parser.add_argument("--stage1-ckpt", type=str, default=None, help="Optional Stage-1 checkpoint to initialize from")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--operator", type=str, default="hedgehog", choices=["elu", "polaformer", "hedgehog"])
    parser.add_argument("--softmax-layers", type=str, default="spectral_5")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--lora-frame-blocks", action="store_true")
    parser.add_argument("--num-views", type=int, default=12)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--linear-lr-mult", type=float, default=2.0)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-every", type=int, default=150)
    parser.add_argument("--val-batches", type=int, default=12)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rank, world_size, local_rank = init_distributed()
    device = torch.device(f"cuda:{local_rank}")
    torch.manual_seed(args.seed + rank)

    out_dir = Path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen teacher
    base_state = torch.load(args.vggt_ckpt, map_location="cpu", weights_only=True)
    teacher = VGGT()
    teacher.load_state_dict(base_state, strict=True)
    teacher.eval().to(device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher_wrapper = VGGTWithFeatures(teacher)

    # Build student
    student = VGGT()
    student.load_state_dict(base_state, strict=True)
    for p in student.parameters():
        p.requires_grad_(False)

    if args.stage1_ckpt is not None:
        s1_cfg = load_hybrid_checkpoint(student, args.stage1_ckpt, map_location="cpu")
        operator = s1_cfg["operator"]
        softmax_layers = s1_cfg["softmax_layers"]
        use_affine_calib = s1_cfg.get("use_affine_calib", True)
        if rank == 0:
            print(f"[Stage 2] Loaded Stage-1 init from {args.stage1_ckpt}: {s1_cfg}", flush=True)
    else:
        operator = args.operator
        softmax_layers = resolve_softmax_layers(args.softmax_layers)
        use_affine_calib = True
        inject_hybrid_linear_attention(
            student,
            operator=operator,
            softmax_layers=softmax_layers,
            use_affine_calib=use_affine_calib,
        )

    n_lora_mods = 0
    if args.lora_rank > 0:
        n_lora_mods = inject_stage2_lora(
            student,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            include_frame_blocks=args.lora_frame_blocks,
        )

    linear_params: list[nn.Parameter] = []
    lora_params: list[nn.Parameter] = []
    for name, p in student.named_parameters():
        if any(k in name for k in (".linear_core.", ".calib_scale", ".calib_bias")):
            p.requires_grad_(True)
            linear_params.append(p)
        elif any(k in name for k in (".lora_a", ".lora_b")):
            p.requires_grad_(True)
            lora_params.append(p)
        else:
            p.requires_grad_(False)

    student = student.to(device)
    student_wrapper = VGGTWithFeatures(student)
    student_ddp = (
        DDP(student_wrapper, device_ids=[local_rank], find_unused_parameters=False)
        if world_size > 1
        else student_wrapper
    )

    n_lin = sum(p.numel() for p in linear_params)
    n_lora = sum(p.numel() for p in lora_params)
    if rank == 0:
        print(
            f"[Stage 2] operator={operator}, softmax_layers={softmax_layers}, "
            f"lora_rank={args.lora_rank} ({n_lora_mods} mods), "
            f"trainable: linear={n_lin/1e6:.3f}M + lora={n_lora/1e6:.3f}M = {(n_lin+n_lora)/1e6:.3f}M, "
            f"world_size={world_size}, steps={args.steps}, grad_accum={args.grad_accum}",
            flush=True,
        )

    param_groups = []
    if linear_params:
        param_groups.append({"params": linear_params, "lr": args.lr * args.linear_lr_mult})
    if lora_params:
        param_groups.append({"params": lora_params, "lr": args.lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    warmup_steps = min(40, max(5, args.steps // 15))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, args.steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    train_ds = MultiViewDistillDataset(
        args.data_root,
        split="train",
        num_views=args.num_views,
        samples_per_epoch=max(args.steps * args.grad_accum * world_size * 2, 2000),
        seed=args.seed,
    )
    val_ds = MultiViewDistillDataset(
        args.data_root,
        split="val",
        num_views=args.num_views,
        samples_per_epoch=args.val_batches * world_size,
        seed=args.seed + 999,
    )
    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
        if world_size > 1
        else None
    )
    val_sampler = (
        DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False)
        if world_size > 1
        else None
    )
    train_loader = DataLoader(
        train_ds, batch_size=1, sampler=train_sampler, shuffle=(train_sampler is None), num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, sampler=val_sampler, shuffle=False, num_workers=2, pin_memory=True
    )

    init_val = evaluate_val(student_wrapper, teacher_wrapper, val_loader, device, world_size, args.val_batches)
    best_val = init_val["val_total"]
    if rank == 0:
        print(
            f"  [Init Val] total={init_val['val_total']:.4f} | pose={init_val['val_pose']:.4f} | "
            f"depth={init_val['val_depth']:.4f} | pts={init_val['val_pts']:.4f} | feat={init_val['val_feat']:.4f}",
            flush=True,
        )

    def save_ckpt(tag: str, val_metrics: dict[str, float]) -> None:
        if rank != 0:
            return
        ckpt_obj = {
            "config": {
                "stage": 2,
                "operator": operator,
                "softmax_layers": softmax_layers,
                "linear_layers": [i for i in range(24) if i not in set(softmax_layers)],
                "use_affine_calib": use_affine_calib,
                "lora_rank": args.lora_rank,
                "lora_alpha": args.lora_alpha,
                "lora_frame_blocks": args.lora_frame_blocks,
                "stage1_ckpt": args.stage1_ckpt,
            },
            "metrics": val_metrics,
            "state_dict": extract_hybrid_state_dict(student),
        }
        p = out_dir / f"stage2_{tag}.pt"
        torch.save(ckpt_obj, p)

    save_ckpt("init", init_val)

    t0 = time.time()
    history: list[dict] = [{"step": 0, **init_val}]
    train_iter = iter(train_loader)
    all_trainable = linear_params + lora_params

    for step in range(1, args.steps + 1):
        student_ddp.train()
        optimizer.zero_grad(set_to_none=True)
        acc_parts = {"total": 0.0, "pose": 0.0, "depth": 0.0, "pts": 0.0, "feat": 0.0}

        for micro in range(args.grad_accum):
            try:
                images = next(train_iter)
            except StopIteration:
                if train_sampler is not None:
                    train_sampler.set_epoch(step * 10 + micro)
                train_iter = iter(train_loader)
                images = next(train_iter)

            images = images.to(device, non_blocking=True)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                tea = teacher_wrapper(images)

            sync_ctx = (
                student_ddp.no_sync()
                if (world_size > 1 and micro < args.grad_accum - 1)
                else nullcontext()
            )
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    stu = student_ddp(images)
                loss, parts = compute_distill_loss(stu, tea)
                (loss / args.grad_accum).backward()

            for k in acc_parts:
                acc_parts[k] += parts[k] / args.grad_accum

        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            vec = torch.tensor(
                [acc_parts["total"], acc_parts["pose"], acc_parts["depth"], acc_parts["pts"], acc_parts["feat"]],
                device=device,
            )
            if world_size > 1:
                dist.all_reduce(vec, op=dist.ReduceOp.AVG)
            if rank == 0:
                elapsed = time.time() - t0
                lr_now = optimizer.param_groups[-1]["lr"]
                print(
                    f"  step {step:4d}/{args.steps} | total={vec[0]:.4f} | pose={vec[1]:.4f} | "
                    f"depth={vec[2]:.4f} | pts={vec[3]:.4f} | feat={vec[4]:.4f} | "
                    f"lr={lr_now:.2e} | {elapsed:.1f}s",
                    flush=True,
                )
                history.append({
                    "step": step,
                    "train_total": vec[0].item(),
                    "train_pose": vec[1].item(),
                    "train_depth": vec[2].item(),
                    "train_pts": vec[3].item(),
                    "train_feat": vec[4].item(),
                    "elapsed_s": elapsed,
                })

        if step % args.val_every == 0 or step == args.steps:
            val_m = evaluate_val(student_wrapper, teacher_wrapper, val_loader, device, world_size, args.val_batches)
            if rank == 0:
                print(
                    f"  [Val @ {step}] total={val_m['val_total']:.4f} | pose={val_m['val_pose']:.4f} | "
                    f"depth={val_m['val_depth']:.4f} | pts={val_m['val_pts']:.4f} | feat={val_m['val_feat']:.4f}",
                    flush=True,
                )
                history.append({"step": step, **val_m})
                if val_m["val_total"] < best_val:
                    best_val = val_m["val_total"]
                    save_ckpt("best", val_m)
            save_ckpt("last", val_m)

    if rank == 0:
        report = {
            "args": vars(args),
            "operator": operator,
            "softmax_layers": softmax_layers,
            "trainable_linear_params": n_lin,
            "trainable_lora_params": n_lora,
            "best_val_total": best_val,
            "total_time_s": time.time() - t0,
            "history": history,
        }
        (out_dir / "stage2_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        best_path = out_dir / "stage2_best.pt"
        print(f"\n[Stage 2 DONE] best_val={best_val:.4f}, time={time.time()-t0:.1f}s, "
              f"best_ckpt={best_path} ({best_path.stat().st_size / 1e6:.2f} MB)" if best_path.exists() else "", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
