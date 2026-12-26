"""Bidirectional Linear Attention operators & Spectral-Guided Hybrid injector for VGGT.

Implements three drop-in O(L) attention cores replacing F.scaled_dot_product_attention
inside VGGT's global_blocks[l].attn (while preserving pretrained qkv, q_norm, k_norm,
2D RoPE, and proj):
  1. 'elu'        : Katharopoulos et al. (ICML 2020), phi(x) = ELU(x) + 1 (parameter-free baseline)
  2. 'polaformer' : Polarity-aware Linear Attention (ICLR 2025, Pure 3D variant without 2D DWC)
                    with positive/negative polarity split, learnable bounded power p in [1, 5],
                    and same/opposite-sign weighting (g_s, g_o) fused into a single KV GEMM.
  3. 'hedgehog'   : Hedgehog / LoLCATs (ICLR 2024/2025), learnable per-head symmetric
                    softmax feature map phi(x) = [softmax(xW + b), softmax(-xW - b)].

All KV accumulations and denominator normalizations run in FP32 to prevent BF16
underflow/drift at long multi-view sequence lengths (L = 200k-500k tokens).
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# Canonical layer-selection presets for controlled ablations (24 global layers: 0..23)
SOFTMAX_LAYER_PRESETS: dict[str, list[int]] = {
    "spectral_5": [11, 12, 13, 14, 15],   # Core Epipolar Matching band from 24-layer SVD/entropy profile
    "spectral_3": [12, 13, 14],           # Aggressive 3-layer core
    "spectral_7": [10, 11, 12, 13, 14, 15, 16],  # Including soft shoulders L10 & L16
    "uniform_5": [2, 7, 12, 17, 22],      # Uniform stride baseline (same 5-layer budget)
    "reverse_5": [0, 1, 21, 22, 23],      # Lowest-rank control (same 5-layer budget)
    "all_linear": [],                     # Full linearization baseline
}


def resolve_softmax_layers(spec: str | Sequence[int]) -> list[int]:
    if isinstance(spec, str):
        if spec in SOFTMAX_LAYER_PRESETS:
            return list(SOFTMAX_LAYER_PRESETS[spec])
        if spec.strip() == "":
            return []
        return sorted({int(x.strip()) for x in spec.split(",") if x.strip()})
    return sorted({int(x) for x in spec})


def _fp32_linear_attention(phi_q: Tensor, phi_k: Tensor, v: Tensor, eps: float = 1e-6) -> Tensor:
    """Exact O(L * d_feat * d) bidirectional linear attention with FP32 accumulation.

    Args:
        phi_q: [B, H, L, d_feat], non-negative
        phi_k: [B, H, L, d_feat], non-negative
        v:     [B, H, L, d]
    Returns:
        out:   [B, H, L, d] in v.dtype
    """
    orig_dtype = v.dtype
    pq = phi_q.float()
    pk = phi_k.float()
    vf = v.float()

    # [B, H, d_feat, L] @ [B, H, L, d] -> [B, H, d_feat, d]
    kv = torch.matmul(pk.transpose(-2, -1), vf)
    # [B, H, L, d_feat] @ [B, H, d_feat, d] -> [B, H, L, d]
    num = torch.matmul(pq, kv)
    # [B, H, 1, d_feat]
    z = pk.sum(dim=2, keepdim=True)
    # [B, H, L, 1]
    den = (pq * z).sum(dim=-1, keepdim=True).clamp_min(eps)
    return (num / den).to(orig_dtype)


class ELULinearCore(nn.Module):
    """Parameter-free ELU+1 linear attention core (Katharopoulos et al., 2020)."""

    def __init__(self, num_heads: int, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.eps = eps
        self.scale = head_dim ** -0.5

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        phi_q = F.elu(q * self.scale) + 1.0
        phi_k = F.elu(k * self.scale) + 1.0
        return _fp32_linear_attention(phi_q, phi_k, v, eps=self.eps)


class PolaFormerLinearCore(nn.Module):
    """Polarity-aware Linear Attention (ICLR 2025, Pure 3D variant without 2D DWC).

    Decomposes q, k into positive/negative polarities, applies a per-head per-channel
    learnable power p in [1, p_max] with per-token L1 normalization (for rock-solid
    gradient stability), and combines same-signed (q+k+ + q-k-) and opposite-signed
    (q+k- + q-k+) interactions via learnable positive weights (g_s, g_o) in one GEMM.
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        p_max: float = 3.5,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.p_max = p_max
        self.eps = eps

        # Initialize p around ~2.0
        self.power_logit = nn.Parameter(torch.full((1, num_heads, 1, head_dim), -0.4))
        # Per-head pre-scale
        self.log_scale = nn.Parameter(torch.full((1, num_heads, 1, 1), math.log(head_dim ** -0.25)))
        # Same-sign weight g_s (~1.0) and opposite-sign weight g_o (~0.15)
        self.gs_raw = nn.Parameter(torch.full((1, num_heads, 1, head_dim), 0.54))
        self.go_raw = nn.Parameter(torch.full((1, num_heads, 1, head_dim), -1.8))

    def _power_polarity(self, x: Tensor, p: Tensor) -> tuple[Tensor, Tensor]:
        x_pos = F.relu(x).clamp_max(5.0).add(1e-4).pow(p)
        x_neg = F.relu(-x).clamp_max(5.0).add(1e-4).pow(p)
        # Normalize per-token total mass to 1.0 to prevent overflow/NaN at high p and large L
        norm = (x_pos.sum(dim=-1, keepdim=True) + x_neg.sum(dim=-1, keepdim=True)).clamp_min(self.eps)
        return x_pos / norm, x_neg / norm

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        if (
            not self.training
            and q.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16)
        ):
            try:
                from src.triton_kernels import HAS_TRITON, triton_polaformer_linear_attn

                if HAS_TRITON:
                    return triton_polaformer_linear_attn(
                        q, k, v,
                        self.log_scale, self.power_logit,
                        self.gs_raw, self.go_raw,
                        p_max=self.p_max, eps=self.eps,
                    )
            except Exception:
                pass

        orig_dtype = v.dtype
        scale = self.log_scale.clamp(-3.0, 1.5).exp()
        qf = q.float() * scale.float()
        kf = k.float() * scale.float()

        p = 1.0 + (self.p_max - 1.0) * torch.sigmoid(self.power_logit.float())
        q_pos, q_neg = self._power_polarity(qf, p)
        k_pos, k_neg = self._power_polarity(kf, p)

        gs = F.softplus(self.gs_raw.float()).clamp_max(20.0)
        go = F.softplus(self.go_raw.float()).clamp_max(20.0)

        vf = v.float()
        k_cat = torch.cat([k_pos, k_neg], dim=-1)
        kv_cat = torch.matmul(k_cat.transpose(-2, -1), vf)
        kv_pos, kv_neg = kv_cat.chunk(2, dim=-2)

        gs_mat = gs.squeeze(2).unsqueeze(-1)
        go_mat = go.squeeze(2).unsqueeze(-1)
        eff_kv_pos = gs_mat * kv_pos + go_mat * kv_neg
        eff_kv_neg = gs_mat * kv_neg + go_mat * kv_pos

        num = torch.matmul(q_pos, eff_kv_pos) + torch.matmul(q_neg, eff_kv_neg)

        z_pos = k_pos.sum(dim=2, keepdim=True)
        z_neg = k_neg.sum(dim=2, keepdim=True)
        eff_z_pos = gs * z_pos + go * z_neg
        eff_z_neg = gs * z_neg + go * z_pos

        den = (q_pos * eff_z_pos + q_neg * eff_z_neg).sum(dim=-1, keepdim=True).clamp_min(self.eps)
        return (num / den).to(orig_dtype)


class HedgehogLinearCore(nn.Module):
    """Hedgehog / LoLCATs learnable symmetric softmax feature map (ICLR 2024/2025).

    phi(x) = [softmax(tau * (x W + b)), softmax(-tau * (x W + b))] in R^{2 * feat_dim}.
    Guaranteed bounded (sum = 2.0 per token) and overflow-free in BF16/FP32.
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        feat_dim: int | None = None,
        share_qk_proj: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.feat_dim = feat_dim if feat_dim is not None else head_dim
        self.share_qk_proj = share_qk_proj
        self.eps = eps

        w_init = torch.empty(num_heads, head_dim, self.feat_dim)
        for h in range(num_heads):
            if self.feat_dim == head_dim:
                w_init[h] = torch.eye(head_dim) + 0.02 * torch.randn(head_dim, head_dim)
            else:
                nn.init.orthogonal_(w_init[h])
        # Higher initial scale + learnable per-head temperature for true softmax spikiness
        self.w_q = nn.Parameter(w_init.clone())
        self.b_q = nn.Parameter(torch.zeros(1, num_heads, 1, self.feat_dim))
        self.log_temp = nn.Parameter(torch.full((1, num_heads, 1, 1), math.log(2.5)))
        if share_qk_proj:
            self.w_k = self.w_q
            self.b_k = self.b_q
        else:
            self.w_k = nn.Parameter(w_init.clone())
            self.b_k = nn.Parameter(torch.zeros(1, num_heads, 1, self.feat_dim))

    def _feature_map(self, x: Tensor, w: Tensor, b: Tensor) -> Tensor:
        temp = self.log_temp.clamp(-2.0, 2.5).exp().float()
        z = temp * torch.matmul(x.float(), w.float().unsqueeze(0)) + b.float()
        return torch.cat([F.softmax(z, dim=-1), F.softmax(-z, dim=-1)], dim=-1)

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        phi_q = self._feature_map(q, self.w_q, self.b_q)
        phi_k = self._feature_map(k, self.w_k, self.b_k)
        return _fp32_linear_attention(phi_q, phi_k, v, eps=self.eps)


def build_linear_core(operator: str, num_heads: int, head_dim: int, **kwargs) -> nn.Module:
    op = operator.lower()
    if op == "elu":
        return ELULinearCore(num_heads, head_dim, **kwargs)
    if op in ("polaformer", "pola"):
        return PolaFormerLinearCore(num_heads, head_dim, **kwargs)
    if op in ("hedgehog", "lolcats"):
        return HedgehogLinearCore(num_heads, head_dim, **kwargs)
    raise ValueError(f"Unknown linear attention operator: {operator!r}")


class LinearGlobalAttention(nn.Module):
    """Drop-in replacement for vggt.layers.attention.Attention in global_blocks.

    Wraps the pretrained Attention's qkv, q_norm, k_norm, rope, proj, and dropout
    modules, replacing only the O(L^2) SDPA kernel with an O(L) linear core
    (plus an optional lightweight per-channel affine calibration initialized to identity).
    """

    def __init__(
        self,
        orig_attn: nn.Module,
        operator: str = "hedgehog",
        use_affine_calib: bool = True,
        **core_kwargs,
    ) -> None:
        super().__init__()
        self.num_heads: int = orig_attn.num_heads
        self.head_dim: int = orig_attn.head_dim
        self.scale: float = orig_attn.scale
        self.operator = operator

        # Reuse exact pretrained submodules (preserves weights and allows LoRA wrapping)
        self.qkv = orig_attn.qkv
        self.q_norm = orig_attn.q_norm
        self.k_norm = orig_attn.k_norm
        self.attn_drop = orig_attn.attn_drop
        self.proj = orig_attn.proj
        self.proj_drop = orig_attn.proj_drop
        self.rope = orig_attn.rope

        self.linear_core = build_linear_core(operator, self.num_heads, self.head_dim, **core_kwargs)

        self.use_affine_calib = use_affine_calib
        if use_affine_calib:
            self.calib_scale = nn.Parameter(torch.ones(1, self.num_heads, 1, self.head_dim))
            self.calib_bias = nn.Parameter(torch.zeros(1, self.num_heads, 1, self.head_dim))
        else:
            self.register_parameter("calib_scale", None)
            self.register_parameter("calib_bias", None)

    def linear_params(self) -> Iterable[nn.Parameter]:
        yield from self.linear_core.parameters()
        if self.use_affine_calib:
            yield self.calib_scale
            yield self.calib_bias

    def compute_qkv(self, x: Tensor, pos=None) -> tuple[Tensor, Tensor, Tensor]:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None:
            q = self.rope(q, pos)
            k = self.rope(k, pos)
        return q, k, v

    def apply_linear_core(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        out = self.linear_core(q, k, v)
        if self.use_affine_calib:
            out = out * self.calib_scale.to(out.dtype) + self.calib_bias.to(out.dtype)
        return out

    def forward(self, x: Tensor, pos=None) -> Tensor:
        B, N, C = x.shape
        q, k, v = self.compute_qkv(x, pos=pos)
        out = self.apply_linear_core(q, k, v)
        out = out.transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class LoRALinear(nn.Module):
    """Lightweight LoRA wrapper for Stage-2 end-to-end distillation recovery."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.scaling = alpha / rank
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_a.to(x.dtype)), self.lora_b.to(x.dtype))
        return base_out + delta * self.scaling

    @torch.no_grad()
    def merge_into_base(self) -> nn.Linear:
        """Fold W + scaling * (B @ A) into the base nn.Linear for zero-overhead inference."""
        delta = (self.lora_b.float() @ self.lora_a.float()) * self.scaling
        self.base.weight.data.add_(delta.to(self.base.weight.dtype))
        return self.base


def merge_lora_weights(model: nn.Module) -> int:
    """Replace all LoRALinear modules in-place with merged base nn.Linear modules."""
    merged = 0
    for module in model.modules():
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, name, child.merge_into_base())
                merged += 1
    return merged


def inject_hybrid_linear_attention(
    model: nn.Module,
    operator: str = "hedgehog",
    softmax_layers: str | Sequence[int] = "spectral_5",
    use_affine_calib: bool = True,
    **core_kwargs,
) -> list[int]:
    """Replace selected global_blocks[i].attn in VGGT with LinearGlobalAttention.

    Returns the sorted list of linearized layer indices.
    """
    keep_softmax = set(resolve_softmax_layers(softmax_layers))
    global_blocks = model.aggregator.global_blocks
    linearized: list[int] = []
    for idx, blk in enumerate(global_blocks):
        if idx in keep_softmax:
            continue
        blk.attn = LinearGlobalAttention(
            blk.attn,
            operator=operator,
            use_affine_calib=use_affine_calib,
            **core_kwargs,
        )
        linearized.append(idx)
    return linearized


def inject_stage2_lora(
    model: nn.Module,
    rank: int = 16,
    alpha: float = 32.0,
    include_frame_blocks: bool = False,
) -> int:
    """Wrap qkv and proj in global_blocks (and optionally frame_blocks) with LoRA."""
    count = 0
    for blk in model.aggregator.global_blocks:
        blk.attn.qkv = LoRALinear(blk.attn.qkv, rank=rank, alpha=alpha)
        blk.attn.proj = LoRALinear(blk.attn.proj, rank=rank, alpha=alpha)
        count += 2
    if include_frame_blocks:
        for blk in model.aggregator.frame_blocks:
            blk.attn.qkv = LoRALinear(blk.attn.qkv, rank=rank, alpha=alpha)
            blk.attn.proj = LoRALinear(blk.attn.proj, rank=rank, alpha=alpha)
            count += 2
    return count


def extract_hybrid_state_dict(model: nn.Module) -> dict[str, Tensor]:
    """Extract only the lightweight trainable delta (linear cores + calib + LoRA)."""
    state: dict[str, Tensor] = {}
    for name, param in model.named_parameters():
        if any(
            key in name
            for key in (".linear_core.", ".calib_scale", ".calib_bias", ".lora_a", ".lora_b")
        ):
            state[name] = param.detach().cpu()
    return state


def load_hybrid_checkpoint(model: nn.Module, ckpt_path: str, map_location: str = "cpu") -> dict:
    """Inject architecture from checkpoint metadata and load lightweight delta weights."""
    ckpt = torch.load(ckpt_path, map_location=map_location)
    cfg = ckpt["config"]
    inject_hybrid_linear_attention(
        model,
        operator=cfg["operator"],
        softmax_layers=cfg["softmax_layers"],
        use_affine_calib=cfg.get("use_affine_calib", True),
    )
    if cfg.get("lora_rank", 0) > 0:
        inject_stage2_lora(
            model,
            rank=cfg["lora_rank"],
            alpha=cfg.get("lora_alpha", 2.0 * cfg["lora_rank"]),
            include_frame_blocks=cfg.get("lora_frame_blocks", False),
        )
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys when loading hybrid checkpoint: {unexpected[:10]}")
    return cfg
