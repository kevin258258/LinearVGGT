# LinearVGGT

AI206 (Fall 2026) Final Project — Track 2: Multi-view Pose and Structure Estimation.

Investigating linear / hybrid attention distillation (inspired by Kimi Delta Attention / KDA & LoLCATs) to overcome the $O(N^2 P^2)$ global-attention bottleneck of [VGGT](https://github.com/facebookresearch/vggt) on long multi-view sequences while preserving 3D pose and reconstruction quality.

## Repository Layout

- `src/datasets.py` — Zero-shot evaluation loaders for TUM-RGBD and 7-Scenes (GT poses + GT depth).
- `src/metrics.py` — Unified Track 2 evaluation metrics (Umeyama Sim(3) ATE/RPE, scale-invariant AUC@5/15/30, 3D Accuracy / Completeness / Chamfer distance).
- `scripts/run_vggt_smoke.py` — VGGT-1B deployment sanity check, visualization, and component-level latency/VRAM profiling.
- `scripts/eval_vggt.py` — Unified evaluation pipeline for VGGT and distilled linear/hybrid variants.
- `scripts/eval_colmap.py` — `pycolmap` incremental SfM baseline on identical evaluation splits (reports registration rate honestly).
- `scripts/pack_eval_subset.py` — Lossless compact evaluation packer for remote cluster sync.

## Upstream Attribution

- **VGGT**: `https://github.com/facebookresearch/vggt` (pinned commit `a288dd0f14786c93483e45524328726ab7b1b4ce`; official pretrained checkpoint: `facebook/VGGT-1B/model.pt`).
- **COLMAP**: `pycolmap==4.2.1` (`colmap/colmap`).
- All files under `src/` and `scripts/` in this repository are authored by the project team.
