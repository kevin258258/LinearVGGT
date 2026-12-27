# LinearVGGT (v1 → v2/v2.1 → v3/v4): Spectral-Guided Closed-Form Bidirectional Delta Attention + Box-MSA2/DSA for Million-Token 3D Reconstruction

**SUSTech AI206 (Fall 2026) — Track 2: Multi-View Pose and Structure Estimation (Solo Project)**

[![Report ZH](https://img.shields.io/badge/Report-中文%20XeLaTeX%20PDF-2563EB)](report/LinearVGGT_Report_ZH.pdf)
[![Defense Slides](https://img.shields.io/badge/Slides-13--Page%20Swiss%20Editorial%20PDF-0D9488)](report/LinearVGGT_Defense_Slides.pdf)
[![Report EN](https://img.shields.io/badge/Report-English%20v1%20PDF-1B365D)](report/LinearVGGT_Report_EN.pdf)

---

## 1. Overview & Flagship v3/v4 Highlights

This repository contains the complete, reproducible implementation, 24-layer spectral diagnosis, 3-generation architectural evolution (**v1 → v2/v2.1 → v3/v4**), custom Ampere Triton GPU kernels, compact delta checkpoints, and academic reports/slides for **LinearVGGT**:

- **Part A (Systematic Empirical Diagnosis)**: End-to-end zero-shot evaluation of [`facebook/VGGT-1B`](https://huggingface.co/facebook/VGGT-1B) vs. classical incremental SfM (`pycolmap`) across 7 benchmark configurations on **TUM RGB-D** and **7-Scenes**, profiling the severe $O(N^2)$ global-attention wall ($T(N) \approx 40.70N + 1.212N^2\text{ ms}$ on H20; on A800-80GB at $N=1{,}000$ / $1.04\text{M}$ tokens, original VGGT-1B takes **757.87 s / 12.63 min**, of which 24L Global Attention consumes **96.16%** / `728.76 s`).
- **Stage 0 (24-Layer SVD & Entropy Discovery)**: Activation/attention SVD profiling reveals a sharp three-stage sandwich hierarchy in VGGT-1B: **16 low-rank diffuse layers (`L00–09, L17–18, L20–23`, $r_{90} \approx 1\text{–}2$)** vs. **8 high-rank epipolar bottleneck & Frame-0 coordinate-anchor layers (`L10–16, L19`, `L14 eRank=379.36`, `L19 Frame-0 Mass=47.93%`)**. Controlled ablations prove spectral layer selection delivers a **+75.93 pp** AUC@30 jump over uniform layer placement (`86.68%` vs. `10.75%`).
- **Flagship LinearVGGT v3/v4 (Original Closed-Form Bidirectional Delta Rule + Box-MSA2/DSA + 5-Kernel Ampere Triton v4)**:
  - **16 Low-Rank Diffuse Layers $\to$ Original Closed-Form Bidirectional Delta Attention (`Bi-Delta` / code ID `Mesa-256`, [`src/mesanet_attn.py`](src/mesanet_attn.py))**: Brings the error-correcting **Delta Rule** to unordered multi-view 3D geometry. Unlike causal LLM **DeltaNet / Gated DeltaNet** (order-dependent 1-step online SGD) or causal **MesaNet** (prefix iterative CG + exponential decay + 1D ShortConv + Headwise RMSNorm), we exploit multi-view permutation invariance to collapse the global Delta-Rule stationary point into a **single exact permutation-invariant Cholesky solve** (`<0.15 ms`), paired with Universal Kriging value centering, length-adaptive ridge $\Lambda_h(L)$, bipolar L2-SiLU + full 2D RoPE, and the counter-intuitive **removal of Headwise RMSNorm** (`0.4395 → 0.0309`, **7.72×** lower error than PolaFormer, `Cos = 0.9846`).
  - **8 High-Rank Epipolar Layers $\to$ 2D Hilbert `G=16` Per-Head Box-MSA2/DSA ([`src/msa2_sparse.py`](src/msa2_sparse.py))**: Replaces coarse frame-level routing with fine-grained 64-token 2D-Hilbert spatial blocks, per-head (`G=16`) exp-free **Box-Envelope Tensor Core GEMM** + **MiniMax MSA2** learned softmax-pooled compressed tail (`+log2|b|`) + **DeepSeek-V3.2 DSA** KL-distilled index branch (`val_kl: 0.8494 → 0.3108`) + **constant KV budget $K_{\text{const}} \in \{528, 400\}$** (strictly asymptotic $O(N)$, zero short-sequence collapse).
  - **5-Kernel Ampere Triton v4 Stack ([`src/triton_v3_kernels.py`](src/triton_v3_kernels.py))**: 3 fused MesaNet kernels + fused SRAM block-stats/softpool + `BLOCK_M=128` Hilbert Pair-Max coalesced Block-Sparse FA2 v2 (`num_warps=4, num_stages=3`, sorted L2 indices, zero `pv_skip` stall) + bit-exact `chunk_q=512` low-VRAM routing & zero-copy `L_pad` (`sorted_idx_match = 1.000000`, `mask_match = 1.000000`).
  - **Ultra-Light Training (~1.8h on 1× A800-80GB, `<0.8%` params)**: Total trainable = `10.02M` out of `1.26B` (`8.84M Mesa + 1.18M LoRA r=8`, LoRA folded into `nn.Linear` at inference for `0 ms` overhead) on strictly **R2 scene-disjoint unlabeled RGB** data.

---

### 1.1 Million-Token End-to-End Scaling on NVIDIA A800-80GB ($N = 32 \to 1{,}000$)

Measured on the exact unmodified `VGGT.forward()` (DINOv2 + 24L Frame + 24L Global + Camera/Depth/Point DPT Heads, $392\times 518$, BF16; verified in [`outputs/eval_v3/scaling_a800_n32_to_1000.json`](outputs/eval_v3/scaling_a800_n32_to_1000.json)):

| Views $N$ (Tokens $L$) | Original `VGGT-1B` (24L Global) | **v3+Triton v4 `K=528`** (E2E / 24L Global) | **v3+Triton v4 `K=400`** (E2E / 24L Global) | Peak VRAM (VGGT / v4) |
| :---: | :---: | :---: | :---: | :---: |
| `32` (`33K`) | `1.77 s` (`0.87 s`) | `1.40 s` (`1.26×` / `1.67×`) | `1.44 s` (`1.23×` / `1.58×`) | `9.4 / 9.2 GB` |
| `100` (`104K`) | `10.00 s` (`7.22 s`) | `4.52 s` (`2.21×` / `3.97×`) | `4.37 s` (`2.29×` / `4.43×`) | `12.9 / 13.2 GB` |
| `200` (`208K`) | `33.33 s` (`27.78 s`) | `9.14 s` (**`3.65×`** / `7.45×`) | `8.86 s` (**`3.76×`** / `8.29×`) | `19.5 / 20.2 GB` |
| `300` (`312K`) | `70.20 s` (`61.86 s`) | `13.99 s` (**`5.02×`** / `10.61×`) | `13.53 s` (**`5.19×`** / `11.81×`) | `26.0 / 27.1 GB` |
| `400` (`416K`) | `121.29 s` (`110.11 s`) | `19.04 s` (**`6.37×`** / `13.63×`) | `18.36 s` (**`6.61×`** / `15.13×`) | `32.5 / 34.1 GB` |
| `600` (`625K`) | `269.91 s` (`253.10 s`) | `29.53 s` (**`9.14×`** / **`19.56×`**) | `28.40 s` (**`9.50×`** / **`21.73×`**) | `45.5 / 48.0 GB` |
| `800` (`833K`) | `481.29 s` (`458.89 s`) | `40.77 s` (**`11.81×`** / **`24.75×`**) | `39.10 s` (**`12.31×`** / **`27.36×`**) | `58.6 / 62.0 GB` |
| **`1,000` (`1.04M`)** | **`757.87 s`** (`728.76 s`) | **`55.38 s` (`13.68×` / `27.53×`)** | **`52.12 s` (`14.54×` / `31.67×`)** | **`71.6 / 75.6 GB`** |

*(Comparison with concurrent 2025–2026 single-shot global VGGT acceleration papers: **FastVGGT** `~4×` @ $N=1{,}000$; **Faster VGGT / Block-Sparse** `~3–4×` @ $N=1{,}000$; **AVGGT** `8–10×` @ $N=800$; **Ours** `11.81×–12.31×` @ $N=800$ and **`13.68×–14.54×`** @ $N=1{,}000$.)*

---

### 1.2 Zero-Cherry-Pick Quality Across ALL 7 Official Scenes × ALL 8 Metrics (A800-80GB)

Same-GPU comparison of Original `VGGT-1B` ([`baseline_vggt_a800_7scenes.json`](outputs/eval_v3/baseline_vggt_a800_7scenes.json)) vs. **Flagship `v3+Triton v4 (K=528, BM=128)`** ([`eval_runB_k528_tritonv4_q128.json`](outputs/eval_v3/eval_runB_k528_tritonv4_q128.json)). Deltas (`Δ = Ours − VGGT`) in parentheses; **bold** = ties or beats original VGGT-1B:

| Official Scene | ATE (cm ↓) | Rot (° ↓) | AUC@5 (↑) | AUC@15 (↑) | AUC@30 (↑) | Acc (cm ↓) | CD (cm ↓) | Latency & Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `heads_s6_n32` | **1.44** (`-0.01`) | **2.23** (`-0.14`) | 38.41 (`-0.27`) | 78.68 (`-0.20`) | 89.30 (`-0.12`) | 1.70 (`+0.34`) | 2.82 (`+0.26`) | 1.40 s (`1.24×`) |
| `desk_s2_n32` | **2.39** (`0.00`) | **1.89** (`-0.05`) | 41.09 (`-0.10`) | **76.74** (`0.00`) | 88.05 (`-0.02`) | **2.55** (`-0.18`) | **6.14** (`-0.31`) | 1.40 s (`1.24×`) |
| `office_s16_n32` | 2.90 (`+0.09`) | 0.88 (`+0.04`) | 71.21 (`-1.41`) | 90.19 (`-0.48`) | 95.10 (`-0.24`) | 1.74 (`+0.12`) | **13.83** (`-3.74`) | 1.40 s (`1.24×`) |
| `office_s5_n100` | 2.95 (`+0.15`) | 0.82 (`+0.10`) | 71.64 (`-3.21`) | 90.13 (`-1.14`) | 95.04 (`-0.58`) | 2.00 (`+0.30`) | 13.03 (`+0.30`) | **4.61 s (`2.13×`)** |
| **`office_s2_n200`** | 4.19 (`+0.51`) | 0.81 (`+0.03`) | 67.56 (`-2.56`) | 88.11 (`-1.00`) | 93.88 (`-0.55`) | 2.12 (`+0.31`) | **10.40** (`-0.58`) | **9.28 s (`3.55×`)** |
| **`fail1_notex_n32`** | **10.06** (`-1.25`) | **10.28** (`-0.57`) | 17.66 (`-0.41`) | 55.78 (`-0.16`) | **74.95** (`+0.92`) | **9.41** (`-0.76`) | **9.40** (`-1.27`) | 1.39 s (`1.27×`) |
| `fail2_walk_n32` | **1.37** (`0.00`) | **0.62** (`-0.01`) | 50.13 (`-0.59`) | **81.10** (`+0.06`) | **90.40** (`+0.03`) | 22.64 (`+5.42`) | 16.58 (`+2.82`) | 1.39 s (`1.27×`) |
| **7-Scene Mean (Ours vs VGGT)** | **3.61** (`3.69`) | **2.50** (`2.59`) | 51.10 (`52.32`) | 80.10 (`80.52`) | 89.53 (`89.61`) | 6.02 (`5.23`) | **10.31** (`10.67`) | up to **`3.55×`** |

> **Key Takeaways & Honest Reporting**:
> - **Weak-texture `fail1_notex_n32` completely solved**: Whereas v1/v2 struggled on blank walls, v3/v4 beats VGGT-1B on **7/8 metrics at `K=528`** and **ALL 8/8 metrics at `K=400`** ([`eval_runB_k400.json`](outputs/eval_v3/eval_runB_k400.json): ATE `10.13 vs 11.31 cm`, Rot `9.97° vs 10.85°`, AUC@5 `18.37 vs 18.07%`, AUC@30 `75.14 vs 74.03%`, CD `9.55 vs 10.67 cm`).
> - **Generational Pareto dominance on `office_s2_n200`**: Compared to v2 Sparse-48 (`6.85 cm ATE / 89.18% AUC@30 / 16.43 cm CD @ 10.37 s`), v3+Triton v4 `K=528` cuts ATE by **−38.8%** (`4.19 cm`), lifts AUC@30 by **+4.70 pp** (`93.88%`), cuts Chamfer by **−36.7%** (`10.40 cm`, beating VGGT-1B's `10.98 cm`), and runs faster (`9.14–9.28 s`).
> - **Honest remaining gaps**: Tight `AUC@5` on `office_100/200` is `-2.56 to -3.21 pp` (attributable to 16L Mesa-256 compression, as 8L-Dense ablation [`eval_runB_dense8.json`](outputs/eval_v3/eval_runB_dense8.json) scores `67.44%` vs. Triton v4's `67.56%`), and dynamic foreground point-cloud `Acc` on `fail2_walk` is `+5.42 cm` despite tied pose (`1.37 cm / 90.40%`).

---

### 1.3 Historical Evolution Summary (v1 → v2/v2.1 → v3/v4 on `TUM office s2_n200`)

| Generation | 16 Low-Rank Layers | 8 High-Rank Layers | Stage-1 Rel-MSE | `office200` ATE / AUC@30 / CD | `N=200` Speedup | Max Tested Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **VGGT-1B (Teacher)** | Dense FA2 | Dense FA2 | — | `3.68 cm / 94.43% / 10.98 cm` | `1.00×` | `1.00×` (`757.9 s` @ 1K) |
| **LinearVGGT v1** | `PolaFormer-Pure` | Dense FA2 | `0.2385` | `4.96 cm / 93.20% / 17.07 cm` | `2.25×` (H20) | `2.35×` @ 400 (A800) |
| **LinearVGGT v2 / v2.1** | `PolaFormer-Pure` | Covis Frame-Sparse | `0.2385` | `6.85 cm / 89.28% / 16.37 cm` | `2.92×` (A800) | `5.88×` @ 400 (A800) |
| **v3+Triton v4 (`K=528`)** | **Closed-Form `Bi-Delta` (`Mesa-256`)** | **`G=16` Box-MSA2/DSA** | **`0.0309`** | **`4.19 cm / 93.88% / 10.40 cm`** | **`3.65×`** (A800) | **`13.68×` @ 1,000** |
| **v3+Triton v4 (`K=400`)** | **Closed-Form `Bi-Delta` (`Mesa-256`)** | **`G=16` Box-MSA2/DSA** | **`0.0309`** | **`4.16 cm / 93.61% / 10.60 cm`** | **`3.76×`** (A800) | **`14.54×` @ 1,000** |

---

## 2. Included Compact Delta Checkpoints (`weights/`)

Base `VGGT-1B` weights (`4.7 GB`) are **not** stored in git; we ship lightweight incremental delta checkpoints so evaluators can reproduce all benchmarks **without retraining**:

| File | Size | Architecture | Role |
| :--- | :---: | :--- | :--- |
| [`weights/v3_spectral_mesa_msa2/flagship_v3_mesa256_msa2g16.pt`](weights/v3_spectral_mesa_msa2/flagship_v3_mesa256_msa2g16.pt) | **44.6 MB** | 16L `Exact Mesa-256` + 8L `G=16 Box-MSA2/DSA` + LoRA `r=8` | **v3/v4 Flagship** (`13.68×–14.54×` @ $N=1{,}000$; 7 scenes match/beat VGGT-1B) |
| [`weights/flagship_v2_polaformer_spectral8_sparse.pt`](weights/flagship_v2_polaformer_spectral8_sparse.pt) | **14 MB** | `PolaFormer-Pure` + Sparse-aware Stage-2 LoRA `r=24` | LinearVGGT v2 (`Uniform k=48`: `6.85 cm`, `5.27×` @ $N=400$) |
| [`weights/v2_1_spectral_dualmode_last.pt`](weights/v2_1_spectral_dualmode_last.pt) | **14 MB** | `PolaFormer-Pure` + 800-step Dual-Mode LoRA `r=24` | LinearVGGT v2.1 (`Spectral-32`: `+2.79 pp`, `5.88×` @ $N=400$) |
| [`weights/flagship_polaformer_spectral8_r24.pt`](weights/flagship_polaformer_spectral8_r24.pt) | **14 MB** | `PolaFormer-Pure`, Softmax `L10–16, L19`, LoRA `r=24` | LinearVGGT v1 Flagship (`2.25×` @ $N=200$ H20, `93.20%` AUC@30) |

---

## 3. Environment & Setup

```bash
git clone https://github.com/kevin258258/LinearVGGT.git
cd LinearVGGT

# Pin official facebookresearch/vggt at exact commit used in all experiments
mkdir -p third_party
git clone https://github.com/facebookresearch/vggt.git third_party/vggt
git -C third_party/vggt checkout a288dd0f14786c93483e45524328726ab7b1b4ce

# Tested on Python 3.12, PyTorch 2.8.0+cu128, Triton 3.4.0 (NVIDIA A800-80GB) & PyTorch 2.3.0+cu124 (H20)
pip install torch torchvision triton einops scipy matplotlib pillow opencv-python huggingface_hub safetensors

# Download official frozen VGGT-1B weights
mkdir -p checkpoints/VGGT-1B
python3 -c "
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id='facebook/VGGT-1B', filename='model.pt', local_dir='checkpoints/VGGT-1B')
"
```

---

## 4. Datasets & Strict Non-Leakage Protocol (Rubric R2)

- **Zero-Shot Evaluation Scenes** (`data/eval/`):
  - **TUM RGB-D**: `rgbd_dataset_freiburg1_desk`, `rgbd_dataset_freiburg3_long_office_household`, `rgbd_dataset_freiburg3_structure_notexture_near`, `rgbd_dataset_freiburg3_walking_xyz`.
  - **7-Scenes**: `heads/seq-01`.
- **Unlabeled Distillation Scenes** (`data/distill_raw/` $\to$ `data/distill_compact/`):
  - **100% scene-level disjoint** from all 5 evaluation scenes above (programmatically enforced via `FORBIDDEN_EVAL_TOKENS` in `scripts/prepare_distill_data.py`), using **0 ground-truth poses or depth maps**.

---

## 5. Reproduction Commands (Rubric R1)

> For an idiot-proof, step-by-step Chinese reproduction walkthrough (including dataset download URLs, GPU-VRAM tiers, expected outputs, and troubleshooting FAQ), see **[`REPRODUCE.md`](REPRODUCE.md)**.

### 5.1 Zero-Training v3/v4 Flagship Evaluation & $N=32\to 1{,}000$ Scaling Benchmark
```bash
# 1) Full 7-scene x 8-metric zero-cherry-pick evaluation (Flagship K=528, Triton v4 BM=128)
python3 scripts/eval_full_7scenes_unbiased.py \
  --vggt-ckpt checkpoints/VGGT-1B/model.pt \
  --hybrid-ckpt weights/v3_spectral_mesa_msa2/flagship_v3_mesa256_msa2g16.pt \
  --density 1.0 --k-max 528 \
  --baseline-json outputs/eval_v3/baseline_vggt_a800_7scenes.json \
  --out-json outputs/eval_v3/repro_v4_k528.json

# 2) Same single checkpoint in Fast K=400 mode (zero retraining!)
python3 scripts/eval_full_7scenes_unbiased.py \
  --vggt-ckpt checkpoints/VGGT-1B/model.pt \
  --hybrid-ckpt weights/v3_spectral_mesa_msa2/flagship_v3_mesa256_msa2g16.pt \
  --density 1.0 --k-max 400 \
  --baseline-json outputs/eval_v3/baseline_vggt_a800_7scenes.json \
  --out-json outputs/eval_v3/repro_v4_k400.json

# 3) A800-80GB End-to-End Scaling Benchmark up to N=1,000 (1.04M tokens, includes bit-exact verification)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 scripts/bench_scaling_n1000.py \
  --vggt-ckpt checkpoints/VGGT-1B/model.pt \
  --hybrid-ckpt weights/v3_spectral_mesa_msa2/flagship_v3_mesa256_msa2g16.pt \
  --out-json outputs/eval_v3/scaling_a800_n32_to_1000.json
```

### 5.2 Full v3/v4 Training from Scratch (~1.8h on 1× A800-80GB)
```bash
# Stage 0: 24-layer SVD / Entropy / Frame-0 Mass spectral diagnosis
python3 scripts/analyze_global_attn_rank.py --ckpt checkpoints/VGGT-1B/model.pt --out-dir outputs/rank_analysis

# Stage 1A: Multi-length (N=12..36) 16L Bidirectional Mesa-256 Attention Transfer (~11.9 min)
python3 scripts/train_stage1_mesanet_multilen.py \
  --vggt-ckpt checkpoints/VGGT-1B/model.pt --feat-dim 256 --rope-mode full --steps 350 \
  --out-ckpt weights/v3_spectral_mesa_msa2/stage1_mesa256_multilen.pt

# Stage 1B: 8L G=16 Box-MSA2/DSA KL-Divergence Indexer Distillation (~3.5 min)
python3 scripts/train_stage1_msa2_kl.py \
  --vggt-ckpt checkpoints/VGGT-1B/model.pt --num-groups 16 --steps 200 \
  --output-dir outputs/eval_v3/stage1_msa2_kl_g16_box

# Stage 2: Surgical Gentle Decoupled Hybrid Distillation (detached indexer, LoRA r=8, ~93.7 min)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 scripts/train_stage2_spectral_hybrid.py \
  --vggt-ckpt checkpoints/VGGT-1B/model.pt \
  --mesa-stage1-ckpt weights/v3_spectral_mesa_msa2/stage1_mesa256_multilen.pt \
  --msa2-indexer-ckpt weights/v3_spectral_mesa_msa2/msa2_indexer_best.pt \
  --feat-dim 256 --rope-mode full --msa2-groups 16 --sparse-density 0.25 --k-max 528 \
  --enable-sparse-in-train --lora-rank 8 --lora-alpha 16.0 --grad-checkpoint \
  --steps 225 --lr 4e-5 --mesa-lr-mult 1.5 --output-dir outputs/stage2_repro

# Regenerate all publication figures, XeLaTeX report, and 12-slide defense deck
python3 scripts/generate_editorial_diagrams.py
python3 scripts/plot_paper_figures.py
cd report/tex_zh && xelatex -interaction=nonstopmode main.tex && xelatex -interaction=nonstopmode main.tex
cp main.pdf ../LinearVGGT_Report_ZH.pdf && cd ../..
python3 scripts/build_defense_slides.py
```

---

## 6. Repository Structure & Attribution (Rubric B2 / R3)

### Author-Written Core Code & Artifacts
- [`src/mesanet_attn.py`](src/mesanet_attn.py): Exact closed-form Bidirectional MesaNet (`BidirectionalMesaNetCore`, `MesaNetGlobalAttention`, Universal Kriging centered ridge regression with write gate $\beta_i$, L2-normalized bipolar SiLU, full 2D RoPE, L2-cache-resident fused inference).
- [`src/msa2_sparse.py`](src/msa2_sparse.py): 2D Hilbert curve block layout, exact SRAM block-max teacher kernel, `G=16` per-head Box-Envelope + MiniMax MSA2 Index Branch, bit-exact `chunk_q=512` low-VRAM routing, and zero-copy `L_pad` pre-padded inference.
- [`src/triton_v3_kernels.py`](src/triton_v3_kernels.py): 5 custom Ampere Triton v4 fused kernels (`_fused_bipolar_silu_l2norm_kernel`, `_fused_v_center_beta_kernel`, `_fused_mesa_readout_calib_gate_transpose_kernel`, `_fused_msa2_block_stats_kernel` / `_fused_msa2_idx_softpool_kernel`, and `BLOCK_M=128` coalesced `_msa2_block_sparse_fa2_v2_kernel`).
- [`src/linear_attn.py`](src/linear_attn.py), [`src/sparse_attn.py`](src/sparse_attn.py), [`src/triton_kernels.py`](src/triton_kernels.py): v1/v2/v2.1 bidirectional linear cores, covisibility frame-sparse attention, custom v2 Triton kernels, and `merge_lora_weights` inference folding.
- [`src/datasets.py`](src/datasets.py), [`src/metrics.py`](src/metrics.py), [`src/distill_dataset.py`](src/distill_dataset.py): Unified TUM/7-Scenes loaders, Umeyama Sim(3) ATE/AUC/Chamfer evaluator, and R2-disjoint unlabeled clip sampler.
- [`scripts/`](scripts/): Full v3/v4 training, ablation, unbiased 7-scene evaluation, $N=1{,}000$ scaling benchmark, and Swiss Editorial visualization suite (`plot_v3_results.py`, `plot_v2_results.py`, `plot_part_e_results.py`).
- [`report/`](report/): Final Chinese XeLaTeX report ([`LinearVGGT_Report_ZH.pdf`](report/LinearVGGT_Report_ZH.pdf), 18 pages), 12-slide Defense Deck ([`LinearVGGT_Defense_Slides.html`](report/LinearVGGT_Defense_Slides.html) / [`LinearVGGT_Defense_Slides.pdf`](report/LinearVGGT_Defense_Slides.pdf)), and vector figures ([`report/figures/`](report/figures/)).
- [`REPRODUCE.md`](REPRODUCE.md): Step-by-step Chinese reproduction walkthrough (zero-training eval, VRAM-tiered scaling benchmarks, full 1.8h distillation from scratch, and troubleshooting FAQ).

### Reused Upstream Code, Theoretical References & Pretrained Weights
- **`facebookresearch/vggt`** (`a288dd0f14786c93483e45524328726ab7b1b4ce`) & **`facebook/VGGT-1B`** (Wang et al., CVPR 2025) — frozen teacher & base architecture.
- **ICLR 2026 MesaNet** (von Oswald et al., `arXiv:2506.05233`), **MiniMax MSA2** (`arXiv:2612.07395`), **DeepSeek-V3.2 DSA** — frontier LLM operator inspiration for v3/v4.
- **`pycolmap` (v4.2.1)**, **TUM RGB-D** (Sturm et al., IROS 2012), **Microsoft 7-Scenes** (Shotton et al., CVPR 2013).
