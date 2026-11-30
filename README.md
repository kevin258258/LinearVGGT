# LinearVGGT: Spectral-Guided Hybrid Linearization of VGGT for Scalable Multi-View 3D Reconstruction

**SUSTech AI206 (Fall 2026) — Track 2: Multi-View Pose and Structure Estimation (Solo Project)**

[![Report EN](https://img.shields.io/badge/Report-English%20PDF-1B365D)](report/LinearVGGT_Report_EN.pdf)
[![Report ZH](https://img.shields.io/badge/Report-中文%20PDF-00897B)](report/LinearVGGT_Report_ZH.pdf)

---

## 1. Overview & Key Results

This repository contains the complete, reproducible implementation, diagnostic analysis, distillation pipeline, compact delta checkpoints, and academic reports for **LinearVGGT**:

- **Part A (Systematic Empirical Diagnosis)**: End-to-end zero-shot evaluation of [`facebook/VGGT-1B`](https://huggingface.co/facebook/VGGT-1B) vs. classical incremental SfM (`pycolmap`) across 7 benchmark configurations on **TUM RGB-D** and **7-Scenes**, NVIDIA H20 latency/VRAM profiling ($T(N) \approx 40.70N + 1.212N^2\text{ ms}$ at $392\times 518$; Global Attention reaches **90.54%** of runtime at $N=256$), and 3 documented failure modes (weak texture, dynamic scenes, long-horizon drift).
- **Part E (Spectral-Guided Hybrid Linearization)**: A 24-layer SVD effective-rank and Shannon-entropy diagnosis reveals a sharp three-phase geometry hierarchy in VGGT-1B: early (`L00–L09`) and late (`L17–L23`) global layers are ultra-low-rank ($r_{90} \approx 1\text{–}3$), whereas `L11–L15` (shoulders `L10, L16`) form a high-rank epipolar-matching core and `L19` acts as a Frame-0 coordinate-anchor broadcaster (47.9% mass on Frame 0). Replacing 16–19 low-rank layers with polarity-aware bidirectional linear attention (**PolaFormer-Pure**, $O(N)$ with FP32 KV accumulation) and adapting via two-stage **unlabeled self-distillation** (Attention Transfer + LoRA) yields:

| Method | Softmax Layers | `7-Scenes heads` ($N=32$)<br>ATE / AUC@30 | `TUM fr1_desk` ($N=32$)<br>ATE / AUC@30 | `TUM office` ($N=100$)<br>ATE / AUC@30 | `TUM office` ($N=200$)<br>ATE / AUC@30 | Latency ($N=200$) | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **VGGT-1B (Teacher)** | All 24 | 1.62 cm / 89.23% | 1.92 cm / 91.47% | 3.33 cm / 94.79% | 3.68 cm / 94.43% | 56.10 s | 1.00× |
| **Flagship `PolaFormer + Spectral-8`** | `L10–L16, L19` (8) | **1.46 cm / 89.41%** | 2.53 cm / 86.92% | **3.85 cm / 94.55%** | **4.96 cm / 93.20%** | **24.94 s** | **2.25×** |
| **`PolaFormer + Spectral-5`** | `L11–L15` (5) | 1.93 cm / 88.34% | 3.19 cm / 85.33% | 9.66 cm / 89.56% | 13.03 cm / 86.16% | 19.22 s | **2.92×** |
| `Hedgehog + Spectral-5` | `L11–L15` (5) | 2.32 cm / 87.04% | 3.71 cm / 83.42% | 10.01 cm / 89.61% | 12.81 cm / 86.68% | 18.92 s | **2.96×** |
| `ELU+1 + Spectral-5` | `L11–L15` (5) | 2.46 cm / 86.86% | 3.52 cm / 85.40% | 9.65 cm / 88.54% | 14.47 cm / 84.48% | **18.68 s** | **3.00×** |
| `Hedgehog + Uniform-5` (ablation) | `2,7,12,17,22` (5) | 13.22 cm / 39.69% | 55.14 cm / 16.99% | 107.06 cm / 18.17% | 128.18 cm / 10.75% | 18.83 s | 2.98× |
| `Hedgehog + Reverse-5` (control) | `0,1,21,22,23` (5) | 21.00 cm / 24.86% | 60.99 cm / 14.01% | 160.60 cm / 7.95% | 162.66 cm / 5.31% | 18.83 s | 2.98× |

> All numbers are directly verified in [`report/data_facts.json`](report/data_facts.json). On `7-Scenes heads` and dynamic `TUM walking_xyz` (1.31 vs. 1.50 cm ATE; 90.29% vs. 88.77% AUC@30), Flagship `Spectral-8` surpasses the 24-layer VGGT-1B teacher.

---

## 2. Included Compact Delta Checkpoints (`weights/`)

Base `VGGT-1B` weights (5.0 GB) are **not** stored in git; instead, we ship only our lightweight incremental LinearVGGT delta checkpoints (linear attention cores + affine calibration + LoRA weights) so evaluators can reproduce all Part E benchmarks **without retraining**:

| File | Size | Architecture | Role |
| :--- | :---: | :--- | :--- |
| [`weights/flagship_polaformer_spectral8_r24.pt`](weights/flagship_polaformer_spectral8_r24.pt) | **14 MB** | `PolaFormer-Pure`, Softmax `L10–L16, L19`, LoRA $r=24$ | **Near-lossless Flagship** (2.25× @ $N=200$, 93.20% AUC@30) |
| [`weights/polaformer_spectral5_r16.pt`](weights/polaformer_spectral5_r16.pt) | **9.5 MB** | `PolaFormer-Pure`, Softmax `L11–L15`, LoRA $r=16$ | **Fast Mode** (2.92× @ $N=200$, 86.16% AUC@30) |

---

## 3. Environment & Setup

### 3.1 Clone & Upstream VGGT Dependency
```bash
git clone https://github.com/kevin258258/LinearVGGT.git
cd LinearVGGT

# Pin official facebookresearch/vggt at exact commit used in all experiments
mkdir -p third_party
git clone https://github.com/facebookresearch/vggt.git third_party/vggt
git -C third_party/vggt checkout a288dd0f14786c93483e45524328726ab7b1b4ce
```

### 3.2 Python Environment
Tested on **Python 3.10/3.11**, **PyTorch 2.3.0+cu124** (NVIDIA H20 95 GB), and **pycolmap 4.2.1** (CPU baseline):
```bash
pip install torch torchvision einops scipy matplotlib pillow opencv-python huggingface_hub safetensors
# For COLMAP baseline (Part A):
pip install pycolmap==4.2.1
```

### 3.3 Download Official VGGT-1B Checkpoint
```bash
mkdir -p checkpoints/VGGT-1B
python3 -c "
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id='facebook/VGGT-1B', filename='model.pt', local_dir='checkpoints/VGGT-1B')
"
```

---

## 4. Datasets & Strict Non-Leakage Protocol (Rubric R2)

- **Zero-Shot Evaluation Scenes** (`data/eval/`):
  - **TUM RGB-D** ([official download](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)): `rgbd_dataset_freiburg1_desk`, `rgbd_dataset_freiburg3_long_office_household`, `rgbd_dataset_freiburg3_structure_notexture_near`, `rgbd_dataset_freiburg3_walking_xyz`.
  - **7-Scenes** ([official download](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/)): `heads/seq-01`.
- **Unlabeled Distillation Scenes** (`data/distill_raw/` $\to$ `data/distill_compact/`):
  - **100% scene-level disjoint** from all 5 evaluation scenes above (enforced programmatically by `FORBIDDEN_EVAL_TOKENS` in `scripts/prepare_distill_data.py`).
  - **Train (14 scenes, 4,080 frames)**: TUM `fr1_360`, `fr1_plant`, `fr1_room`, `fr1_teddy`, `fr2_desk`, `fr3_teddy`; 7-Scenes `stairs/seq-01..05`; VGGT examples `kitchen`, `llff_fern`, `llff_flower`.
  - **Validation (3 scenes, 641 frames — used for Stage-1 operator selection & checkpointing)**: TUM `fr3_cabinet`, 7-Scenes `stairs/seq-06`, VGGT example `room`.

```bash
# Pack pre-resized 518x392 unlabeled distillation clips (after placing raw archives in data/distill_raw/)
python3 scripts/prepare_distill_data.py
```

---

## 5. Step-by-Step Reproduction Commands (Rubric R1)

### 5.1 Part A: Classical COLMAP & VGGT-1B Baselines
```bash
# Classical COLMAP baseline (example: TUM fr1_desk, N=32)
python3 scripts/eval_colmap.py \
  --dataset tum --scene-dir data/eval/tum/rgbd_dataset_freiburg1_desk \
  --stride 15 --max-frames 32 --out-dir outputs/baseline_colmap

# Official VGGT-1B zero-shot evaluation (example: TUM fr3_long_office, N=200)
python3 scripts/eval_vggt.py \
  --dataset tum --scene-dir data/eval/tum/rgbd_dataset_freiburg3_long_office_household \
  --ckpt checkpoints/VGGT-1B/model.pt \
  --stride 10 --max-frames 200 --out-dir outputs/baseline_vggt

# NVIDIA H20 component latency & VRAM profiling (N = 8..256)
python3 scripts/smoke_test_vggt.py --ckpt checkpoints/VGGT-1B/model.pt
python3 scripts/plot_profiling.py
```

### 5.2 Part E (Zero-Training Evaluation Using Shipped `weights/*.pt`)
Reproduce our **Flagship `PolaFormer + Spectral-8`** results directly on any evaluation scene:
```bash
# 7-Scenes heads (N=32) -> 1.46 cm ATE, 89.41% AUC@30
python3 scripts/eval_vggt.py \
  --dataset 7scenes --scene-dir data/eval/7scenes/heads/seq-01 \
  --ckpt checkpoints/VGGT-1B/model.pt \
  --hybrid-ckpt weights/flagship_polaformer_spectral8_r24.pt \
  --stride 30 --max-frames 32 --out-dir outputs/repro_flagship

# TUM fr3_long_office (N=200) -> 4.96 cm ATE, 93.20% AUC@30, 24.94s (2.25x faster)
python3 scripts/eval_vggt.py \
  --dataset tum --scene-dir data/eval/tum/rgbd_dataset_freiburg3_long_office_household \
  --ckpt checkpoints/VGGT-1B/model.pt \
  --hybrid-ckpt weights/flagship_polaformer_spectral8_r24.pt \
  --stride 10 --max-frames 200 --out-dir outputs/repro_flagship
```
*(Swap `--hybrid-ckpt` to `weights/polaformer_spectral5_r16.pt` for the 2.92× Fast Mode.)*

### 5.3 Part E (Full Training Reproduction from Scratch)
```bash
# 1) 24-layer Global Attention SVD / Entropy / Frame-0 Mass diagnostic
python3 scripts/analyze_global_attn_rank.py \
  --ckpt checkpoints/VGGT-1B/model.pt --out-dir outputs/rank_analysis

# 2) Stage-1 4-operator shootout (ELU-raw, ELU+Affine, PolaFormer-Pure, Hedgehog)
bash scripts/run_stage1_shootout.sh

# 3) Flagship Stage 1 + Stage 2 (800 steps, LoRA r=24, 2x H20 DDP) + 7-scene eval
bash scripts/run_flagship_spectral8.sh

# 4) Controlled layer-selection & operator ablations (ELU, Uniform-5, Reverse-5)
bash scripts/run_ablations_2gpu.sh

# 5) Regenerate Part E ablation & Pareto plots
python3 scripts/plot_part_e_results.py
```

### 5.4 Recompile Formal Academic Reports (Typst 0.14+)
```bash
typst compile --root . report/en/main.typ report/LinearVGGT_Report_EN.pdf
typst compile --root . report/zh/main.typ report/LinearVGGT_Report_ZH.pdf
```

---

## 6. Repository Structure & Attribution (Rubric B2 / R3)

### Author-Written Code & Artifacts
- [`src/linear_attn.py`](src/linear_attn.py): Bidirectional linear attention cores (`ELULinearCore`, `PolaFormerLinearCore`, `HedgehogLinearCore`) with FP32 KV accumulation, `LinearGlobalAttention`, `LoRALinear`, Spectral-Guided hybrid injector, and compact delta checkpoint I/O.
- [`src/distill_dataset.py`](src/distill_dataset.py): Unlabeled multi-view random-stride / random-permutation clip sampler.
- [`src/datasets.py`](src/datasets.py) & [`src/metrics.py`](src/metrics.py): TUM RGB-D & 7-Scenes loaders, Umeyama Sim(3) ATE/RPE, scale-invariant Pose AUC@5/15/30, and cKDTree Accuracy/Completeness/Chamfer metrics.
- [`scripts/analyze_global_attn_rank.py`](scripts/analyze_global_attn_rank.py): 24-layer SVD effective rank ($r_{90}$, eRank), Shannon entropy, Top-$k$ sparsity, and Frame-0 mass diagnostic.
- [`scripts/train_stage1_transfer.py`](scripts/train_stage1_transfer.py) & [`scripts/train_stage2_distill.py`](scripts/train_stage2_distill.py): Distributed DDP Stage-1 Attention Transfer and Stage-2 end-to-end LoRA self-distillation pipelines.
- [`scripts/eval_vggt.py`](scripts/eval_vggt.py), [`scripts/eval_colmap.py`](scripts/eval_colmap.py), [`scripts/prepare_distill_data.py`](scripts/prepare_distill_data.py), [`scripts/plot_part_e_results.py`](scripts/plot_part_e_results.py): Unified evaluation, R2-verified data preparation, and visualization scripts.
- [`report/`](report/): Modular Typst sources (`en/`, `zh/`), verified metrics (`data_facts.json`), and compiled English & Chinese PDFs.

### Reused Upstream Code & Pretrained Weights
- **`facebookresearch/vggt`** (pinned commit `a288dd0f14786c93483e45524328726ab7b1b4ce`) & **`facebook/VGGT-1B`** pretrained weights (Wang et al., CVPR 2025 Best Paper) — frozen teacher and base architecture.
- **`pycolmap` (v4.2.1)** — classical incremental Structure-from-Motion baseline.
- **TUM RGB-D** (Sturm et al., IROS 2012) & **Microsoft 7-Scenes** (Shotton et al., CVPR 2013) — evaluation and disjoint unlabeled distillation imagery.
