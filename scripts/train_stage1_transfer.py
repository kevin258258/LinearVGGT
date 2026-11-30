#!/usr/bin/env python3
"""Stage 1: Layer-wise Attention Transfer (Softmax Mimicry) for Hybrid LinearVGGT.

Freezes the pretrained VGGT-1B teacher completely and trains ONLY the lightweight
linear attention cores (+ per-channel affine calibration) on the selected global
layers so each linear layer directly matches the exact pre-proj output of the
teacher's Softmax SDPA on identical (q, k, v) inputs.

Key efficiency design:
  - Single no-grad teacher forward pass per batch; inside each target layer hook,
    the linear core computes y_student, evaluates normalized MSE against
    y_teacher = SDPA(q, k, v), and calls .backward() immediately per layer.
  - Because gradients do NOT flow across layers in Stage 1, peak VRAM stays low
    (<16 GB on H20) and all 19 linearized layers train in parallel in one pass.
  - Supports multi-GPU DDP via torchrun.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "third_party" / "vggt"))

from vggt.models.vggt import VGGT
from src.distill_dataset import MultiViewDistillDataset
from src.linear_attn import (
    LinearGlobalAttention,
    build_linear_core,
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


class Stage1LinearBank(nn.Module):
    """Holds one trainable linear core + affine calib per linearized global layer."""

    def __init__(
        self,
        layer_indices: list[int],
        operator: str,
        num_heads: int,
        head_dim: int,
        use_affine_calib: bool = True,
    ) -> None:
        super().__init__()
        self.layer_indices = list(layer_indices)
        self.operator = operator
        self.use_affine_calib = use_affine_calib
        self.cores = nn.ModuleDict()
        self.calib_scales = nn.ParameterDict()
        self.calib_biases = nn.ParameterDict()

        for idx in self.layer_indices:
            key = str(idx)
            self.cores[key] = build_linear_core(operator, num_heads, head_dim)
            if use_affine_calib:
                self.calib_scales[key] = nn.Parameter(torch.ones(1, num_heads, 1, head_dim))
                self.calib_biases[key] = nn.Parameter(torch.zeros(1, num_heads, 1, head_dim))

    def forward_layer(self, layer_idx: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        key = str(layer_idx)
        out = self.cores[key](q, k, v)
        if self.use_affine_calib:
            out = out * self.calib_scales[key].to(out.dtype) + self.calib_biases[key].to(out.dtype)
        return out

    def export_as_vggt_state_dict(self) -> dict[str, torch.Tensor]:
        """Export keys matching inject_hybrid_linear_attention(vggt) parameter names."""
        out: dict[str, torch.Tensor] = {}
        for idx in self.layer_indices:
            key = str(idx)
            prefix = f"aggregator.global_blocks.{idx}.attn"
            for pname, p in self.cores[key].named_parameters():
                out[f"{prefix}.linear_core.{pname}"] = p.detach().cpu()
            if self.use_affine_calib:
                out[f"{prefix}.calib_scale"] = self.calib_scales[key].detach().cpu()
                out[f"{prefix}.calib_bias"] = self.calib_biases[key].detach().cpu()
        return out


def compute_layer_loss_and_metrics(
    y_student: torch.Tensor,
    y_teacher: torch.Tensor,
) -> tuple[torch.Tensor, float, float, float]:
    """Scale-invariant normalized MSE + raw MSE + cosine similarity."""
    ys = y_student.float()
    yt = y_teacher.float()
    mse = F.mse_loss(ys, yt)
    var = yt.pow(2).mean().clamp_min(1e-6)
    rel_mse = mse / var  # Normalized MSE (1 - R^2)
    with torch.no_grad():
        cos = F.cosine_similarity(ys.flatten(2), yt.flatten(2), dim=-1).mean().item()
        rel_l2 = torch.sqrt(rel_mse).item()
    return rel_mse, mse.item(), rel_l2, cos


def run_pass(
    teacher: VGGT,
    bank: Stage1LinearBank,
    images: torch.Tensor,
    train_mode: bool,
    layer_stats: dict[int, dict[str, float]],
) -> float:
    """Run one teacher forward pass, training or evaluating all target layers in-hook."""
    linear_set = set(bank.layer_indices)
    total_rel_mse = 0.0
    n_layers = len(bank.layer_indices)
    orig_forwards: list[tuple[nn.Module, object]] = []

    for idx in bank.layer_indices:
        attn = teacher.aggregator.global_blocks[idx].attn
        orig_fwd = attn.forward
        orig_forwards.append((attn, orig_fwd))

        def make_hooked_forward(layer_i: int, mod: nn.Module):
            def hooked_forward(x: torch.Tensor, pos=None) -> torch.Tensor:
                B, N, C = x.shape
                with torch.no_grad():
                    qkv = mod.qkv(x).reshape(B, N, 3, mod.num_heads, mod.head_dim).permute(2, 0, 3, 1, 4)
                    q, k, v = qkv.unbind(0)
                    q, k = mod.q_norm(q), mod.k_norm(k)
                    if mod.rope is not None:
                        q = mod.rope(q, pos)
                        k = mod.rope(k, pos)
                    y_teacher = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)

                if train_mode:
                    with torch.enable_grad():
                        y_student = bank.forward_layer(layer_i, q.detach(), k.detach(), v.detach())
                        loss_i, raw_mse, rel_l2, cos = compute_layer_loss_and_metrics(y_student, y_teacher.detach())
                        (loss_i / n_layers).backward()
                else:
                    with torch.no_grad():
                        y_student = bank.forward_layer(layer_i, q, k, v)
                        loss_i, raw_mse, rel_l2, cos = compute_layer_loss_and_metrics(y_student, y_teacher)

                st = layer_stats[layer_i]
                st["rel_mse"] += loss_i.item()
                st["mse"] += raw_mse
                st["rel_l2"] += rel_l2
                st["cos"] += cos
                st["count"] += 1

                # Continue teacher forward with exact teacher output!
                with torch.no_grad():
                    out = y_teacher.transpose(1, 2).reshape(B, N, C)
                    out = mod.proj(out)
                    out = mod.proj_drop(out)
                return out

            return hooked_forward

        attn.forward = make_hooked_forward(idx, attn)

    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # Only need aggregator forward (skip heads for 2x faster Stage 1!)
            _ = teacher.aggregator(images)
    finally:
        for attn, orig_fwd in orig_forwards:
            attn.forward = orig_fwd

    for idx in linear_set:
        if layer_stats[idx]["count"] > 0:
            total_rel_mse += layer_stats[idx]["rel_mse"] / layer_stats[idx]["count"]
    return total_rel_mse / max(1, n_layers)


def allreduce_grads(module: nn.Module, world_size: int) -> None:
    if world_size <= 1:
        return
    for p in module.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Attention Transfer for Hybrid LinearVGGT")
    parser.add_argument("--vggt-ckpt", type=str, required=True)
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--operator", type=str, default="hedgehog", choices=["elu", "polaformer", "hedgehog"])
    parser.add_argument("--softmax-layers", type=str, default="spectral_5")
    parser.add_argument("--no-affine-calib", action="store_true")
    parser.add_argument("--num-views", type=int, default=12)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--val-batches", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rank, world_size, local_rank = init_distributed()
    device = torch.device(f"cuda:{local_rank}")
    torch.manual_seed(args.seed + rank)

    out_dir = Path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    softmax_layers = resolve_softmax_layers(args.softmax_layers)
    linear_layers = [i for i in range(24) if i not in set(softmax_layers)]

    if rank == 0:
        print(f"[Stage 1] operator={args.operator}, softmax_layers={softmax_layers} ({len(softmax_layers)}), "
              f"linear_layers={len(linear_layers)}, affine_calib={not args.no_affine_calib}, "
              f"world_size={world_size}, steps={args.steps}, num_views={args.num_views}")

    # Load frozen teacher
    teacher = VGGT()
    ckpt = torch.load(args.vggt_ckpt, map_location="cpu")
    teacher.load_state_dict(ckpt)
    teacher.eval().to(device)
    for p in teacher.parameters():
        p.requires_grad_(False)

    sample_attn = teacher.aggregator.global_blocks[0].attn
    bank = Stage1LinearBank(
        layer_indices=linear_layers,
        operator=args.operator,
        num_heads=sample_attn.num_heads,
        head_dim=sample_attn.head_dim,
        use_affine_calib=not args.no_affine_calib,
    ).to(device)

    # Broadcast initial bank weights across ranks
    if world_size > 1:
        for p in bank.parameters():
            dist.broadcast(p.data, src=0)

    n_trainable = sum(p.numel() for p in bank.parameters() if p.requires_grad)
    if rank == 0:
        print(f"[Stage 1] Trainable parameters: {n_trainable:,} ({n_trainable / 1e6:.3f}M)")

    train_ds = MultiViewDistillDataset(
        args.data_root,
        split="train",
        num_views=args.num_views,
        samples_per_epoch=max(args.steps * world_size * 2, 1000),
        seed=args.seed,
    )
    val_ds = MultiViewDistillDataset(
        args.data_root,
        split="val",
        num_views=args.num_views,
        samples_per_epoch=args.val_batches * world_size,
        seed=args.seed + 999,
    )

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None

    train_loader = DataLoader(train_ds, batch_size=1, sampler=train_sampler, shuffle=(train_sampler is None), num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, sampler=val_sampler, shuffle=False, num_workers=2, pin_memory=True)

    optimizer = torch.optim.AdamW(bank.parameters(), lr=args.lr, weight_decay=args.weight_decay) if n_trainable > 0 else None
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.steps), eta_min=args.lr * 0.05)
        if optimizer is not None
        else None
    )

    t0 = time.time()
    history: list[dict] = []

    if n_trainable > 0 and args.steps > 0:
        train_iter = iter(train_loader)
        for step in range(1, args.steps + 1):
            try:
                images = next(train_iter)
            except StopIteration:
                if train_sampler is not None:
                    train_sampler.set_epoch(step)
                train_iter = iter(train_loader)
                images = next(train_iter)

            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            step_stats = {i: {"rel_mse": 0.0, "mse": 0.0, "rel_l2": 0.0, "cos": 0.0, "count": 0} for i in linear_layers}

            bank.train()
            run_pass(teacher, bank, images, train_mode=True, layer_stats=step_stats)
            allreduce_grads(bank, world_size)
            torch.nn.utils.clip_grad_norm_(bank.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            if step == 1 or step % args.log_every == 0 or step == args.steps:
                mean_rel_mse = sum(step_stats[i]["rel_mse"] for i in linear_layers) / len(linear_layers)
                mean_rel_l2 = sum(step_stats[i]["rel_l2"] for i in linear_layers) / len(linear_layers)
                mean_cos = sum(step_stats[i]["cos"] for i in linear_layers) / len(linear_layers)
                if world_size > 1:
                    t = torch.tensor([mean_rel_mse, mean_rel_l2, mean_cos], device=device)
                    dist.all_reduce(t, op=dist.ReduceOp.AVG)
                    mean_rel_mse, mean_rel_l2, mean_cos = t.tolist()
                if rank == 0:
                    elapsed = time.time() - t0
                    lr_now = optimizer.param_groups[0]["lr"]
                    print(
                        f"  step {step:4d}/{args.steps} | rel_mse={mean_rel_mse:.4f} | "
                        f"rel_l2={mean_rel_l2:.4f} | cos={mean_cos:.4f} | lr={lr_now:.2e} | {elapsed:.1f}s",
                        flush=True,
                    )
                    history.append({
                        "step": step,
                        "train_rel_mse": mean_rel_mse,
                        "train_rel_l2": mean_rel_l2,
                        "train_cos": mean_cos,
                        "elapsed_s": elapsed,
                    })

    # Final validation across all val batches (per-layer breakdown!)
    bank.eval()
    val_stats = {i: {"rel_mse": 0.0, "mse": 0.0, "rel_l2": 0.0, "cos": 0.0, "count": 0} for i in linear_layers}
    for b_idx, images in enumerate(val_loader):
        if b_idx >= args.val_batches:
            break
        images = images.to(device, non_blocking=True)
        run_pass(teacher, bank, images, train_mode=False, layer_stats=val_stats)

    # Reduce validation stats across ranks
    per_layer_val: dict[str, dict[str, float]] = {}
    for i in linear_layers:
        st = val_stats[i]
        vec = torch.tensor([st["rel_mse"], st["mse"], st["rel_l2"], st["cos"], float(st["count"])], device=device)
        if world_size > 1:
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        cnt = max(1.0, vec[4].item())
        per_layer_val[f"L{i:02d}"] = {
            "rel_mse": vec[0].item() / cnt,
            "mse": vec[1].item() / cnt,
            "rel_l2": vec[2].item() / cnt,
            "cos": vec[3].item() / cnt,
        }

    if rank == 0:
        mean_val_rel_mse = sum(v["rel_mse"] for v in per_layer_val.values()) / len(per_layer_val)
        mean_val_rel_l2 = sum(v["rel_l2"] for v in per_layer_val.values()) / len(per_layer_val)
        mean_val_cos = sum(v["cos"] for v in per_layer_val.values()) / len(per_layer_val)

        print(f"\n[Stage 1 VAL SUMMARY] operator={args.operator} | "
              f"mean_rel_mse={mean_val_rel_mse:.4f} | mean_rel_l2={mean_val_rel_l2:.4f} | "
              f"mean_cos={mean_val_cos:.4f} | total_time={time.time() - t0:.1f}s")
        for k, v in per_layer_val.items():
            print(f"    {k}: rel_l2={v['rel_l2']:.4f}, cos={v['cos']:.4f}, rel_mse={v['rel_mse']:.4f}")

        ckpt_out = {
            "config": {
                "stage": 1,
                "operator": args.operator,
                "softmax_layers": softmax_layers,
                "linear_layers": linear_layers,
                "use_affine_calib": not args.no_affine_calib,
                "lora_rank": 0,
            },
            "metrics": {
                "val_mean_rel_mse": mean_val_rel_mse,
                "val_mean_rel_l2": mean_val_rel_l2,
                "val_mean_cos": mean_val_cos,
            },
            "state_dict": bank.export_as_vggt_state_dict(),
        }
        ckpt_path = out_dir / "stage1_ckpt.pt"
        torch.save(ckpt_out, ckpt_path)

        report = {
            "args": vars(args),
            "softmax_layers": softmax_layers,
            "linear_layers": linear_layers,
            "trainable_params": n_trainable,
            "total_time_s": time.time() - t0,
            "val_summary": ckpt_out["metrics"],
            "per_layer_val": per_layer_val,
            "history": history,
        }
        (out_dir / "stage1_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[Stage 1] Saved checkpoint -> {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.2f} MB)")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
