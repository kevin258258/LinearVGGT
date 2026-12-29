# LinearVGGT (v1 → v2/v2.1 → v3/v4): Spectral-Guided Closed-Form Bidirectional Delta Attention + Box-MSA2/DSA for Million-Token 3D Reconstruction

**SUSTech AI206 (Fall 2026) — Track 2: Multi-View Pose and Structure Estimation (Group 4: 陶飞翔 12512619, 陈展鹏 12511732)**

[![Report ZH](https://img.shields.io/badge/Report-中文%20XeLaTeX%20PDF%20(19p)-2563EB)](report/LinearVGGT_Report_ZH.pdf)
[![Defense Slides](https://img.shields.io/badge/Slides-23--Page%20Trillium%20PDF-5E3A6E)](report/LinearVGGT_Defense_Slides.pdf)
[![Report EN](https://img.shields.io/badge/Report-English%20v1%20PDF-1B365D)](report/LinearVGGT_Report_EN.pdf)

---

## 1. Overview & Flagship v3/v4 Highlights

This repository contains the complete, reproducible implementation, 24-layer spectral diagnosis, 3-generation architectural evolution (**v1 → v2/v2.1 → v3/v4**), custom Ampere Triton GPU kernels, compact delta checkpoints, and academic reports/slides for **LinearVGGT**:

- **Part A (Systematic Empirical Diagnosis)**: End-to-end zero-shot evaluation of [`facebook/VGGT-1B`](https://huggingface.co/facebook/VGGT-1B) vs. classical incremental SfM (`pycolmap`) across 7 benchmark configurations on **TUM RGB-D** and **7-Scenes**, profiling the severe $O(N^2)$ global-attention wall ($T(N) \approx 40.70N + 1.212N^2\text{ ms}$ on H20; on A800-80GB at $N=1{,}000$ / $1.04\text{M}$ tokens, original VGGT-1B takes **757.87 s / 12.63 min**, of which 24L Global Attention consumes **96.16%** / `728.76 s`).
- **Stage 0 (24-Layer SVD & Entropy Discovery)**: Activation/attention SVD profiling reveals a sharp three-stage sandwich hierarchy in VGGT-1B: **16 low-rank diffuse layers (`L00–09, L17–18, L20–23`, $r_{90} \approx 1\text{–}2$)** vs. **8 high-rank epipolar bottleneck & Frame-0 coordinate-anchor layers (`L10–16, L19`, `L14 eRank=379.36`, `L19 Frame-0 Mass=47.93%`)**. Controlled ablations prove spectral layer selection delivers a **+75.93 pp** AUC@30 jump over uniform layer placement (`86.68%` vs. `10.75%`).
- **Flagship LinearVGGT v3/v4 (Original Closed-Form Bidirectional Delta Rule + Box-MSA2/DSA + 5-Kernel Ampere Triton v4)**:
  - **16 Low-Rank Diffuse Layers $\to$ Original Closed-Form Bidirectional Delta Attention (`Bi-Delta` / code ID `Mesa-256`, [`src/mesanet_attn.py`](src/mesanet_attn.py))**: Brings the error-correcting **Delta Rule** to unordered multi-view 3D geometry. Unlike causal LLM **DeltaNet / Gated DeltaNet** (order-dependent 1-step online SGD) or causal **MesaNet** (prefix iterative CG + exponential decay + 1D ShortConv + Headwise RMSNorm), we exploit multi-view permutation invariance to collapse the global Delta-Rule stationary point into a **single exact permutation-invariant Cholesky solve** (`<0.15 ms`), paired with Universal Kriging value centering, length-adaptive ridge $\Lambda_h(L)$, bipolar L2-SiLU + full 2D RoPE, and **removal of output Headwise RMSNorm** (`0.4395 → 0.0309`, **7.72×** lower error than PolaFormer, `Cos = 0.9846`).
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

### 1.2 Zero-Cherry-Pick Quality Across ALL 8 Official Course Benchmarks (81 Zero-Shot Sequences, A800-80GB)

Evaluated on the exact same A800-80GB using the single 44.6 MB (`42.5 MiB`) delta checkpoint (static indoor-only unlabeled distillation — **zero outdoor, object-MVS, or dynamic training images**). Verified JSONs: [`baseline_vggt_a800_7scenes.json`](outputs/eval_v3/baseline_vggt_a800_7scenes.json), [`eval_runB_k528_tritonv4_q128.json`](outputs/eval_v3/eval_runB_k528_tritonv4_q128.json), [`eval_7scenes6_kitti5.json`](outputs/eval_v3/eval_7scenes6_kitti5.json), [`eval_nrgbd_9scenes.json`](outputs/eval_v3/eval_nrgbd_9scenes.json), [`eval_replica_oxford.json`](outputs/eval_v3/eval_replica_oxford.json), [`eval_sintel_14scenes.json`](outputs/eval_v3/eval_sintel_14scenes.json), and [`eval_dtu_22scans.json`](outputs/eval_v3/eval_dtu_22scans.json):

| Official Benchmark (Zero-Shot) | Model | ATE ↓ | Rot (°↓) | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ | 3D CD ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TUM RGB-D** (`6 configs`, $N=32\text{--}200$) | VGGT-1B / **Ours (`K=528`)** / `K=400` | 4.06 / **3.98** / **4.00** cm | 2.63 / **2.55** / **2.52** | 54.59 / 53.22 / 52.72 | 80.80 / 80.34 / 80.20 | 89.64 / 89.57 / 89.49 | 12.03 / **11.56** / **11.84** cm |
| **7-Scenes** (`6/6 unseen`, $N=32$) | VGGT-1B / **Ours (`K=528`)** / `K=400` | 6.63 / 6.64 / **6.63** cm | 3.30 / **3.28** / **3.27** | 25.31 / 25.17 / 25.20 | 64.57 / 64.54 / **64.58** | 80.24 / 80.22 / **80.26** | 6.86 / 6.90 / 6.89 cm |
| **NRGBD Synthetic** (`9/9 scenes`, $N=32$) | VGGT-1B / **Ours (`K=528`)** / `K=400` | 2.76 / 3.27 / 3.28 cm | 0.70 / 0.73 / 0.74 | 77.18 / 76.36 / 76.24 | 91.84 / 91.45 / 91.39 | 95.89 / 95.64 / 95.61 | 8.59 / **8.00** / **7.84** cm |
| **Replica Synthetic** (`8/8 scenes`, $N=32$) | VGGT-1B / **Ours (`K=528/400`)** | 4.12 / 4.69 cm | 1.14 / 1.57 | 60.53 / 55.41 | 83.84 / 81.34 | 91.57 / 90.11 | 7.12 / 7.99 cm |
| **DTU MVS Object** (`22/22 scans`, $N=32$) | VGGT-1B / **Ours (`K=528`)** / `K=400` | 2.7 / 2.8 / 2.8 mm | 0.41 / **0.41** / 0.42 | 87.98 / 87.41 / 87.35 | 96.00 / 95.80 / 95.78 | 98.00 / 97.90 / 97.89 | 4.5 / 5.2 / 5.2 mm |
| **MPI-Sintel Dynamic** (`14/14 scenes`, $N\le 32$) | VGGT-1B / **Ours (`K=528/400`)** | 15.37 / **15.34** cm | 1.31 / 1.48 | 23.12 / 22.91 | 48.44 / 47.57 | 61.76 / 60.56 | 140.41 / 148.51 cm |
| **KITTI Outdoor** (`5 seqs`, $N=32$) | VGGT-1B / **Ours (`K=528/400`)** | 9.45 / 10.29 m | 9.91 / 10.33 | 14.70 / 13.86 | 41.71 / **42.66** | 61.99 / **62.37** | — |
| **KITTI Outdoor** (`5 seqs`, $N=100$) | VGGT-1B / **Ours (`K=528`)** / `K=400` | 9.79 / 11.10 / 11.72 m | 9.22 / 10.10 / 10.33 | 13.15 / 12.49 / 12.61 | 38.88 / **39.31** / **39.81** | 59.97 / 59.83 / 59.95 | — |
| **Oxford Spires Urban** (`3 scenes`, $N=32$) | VGGT-1B / **Ours (`K=528/400`)** | 1.49 / **1.09** m | 15.23 / **7.98** | 3.75 / **4.43** | 27.12 / **28.43** | 45.65 / **50.73** | — |
| **Oxford Spires Urban** (`3 scenes`, $N=64$) | VGGT-1B / **Ours (`K=528`)** / `K=400` | 0.84 / **0.83** / 1.01 m | 9.55 / **8.98** / 11.15 | 3.51 / **4.07** / **3.97** | 26.45 / **28.43** / 26.39 | 49.62 / **51.18** / 47.00 | — |

*(All 81 per-scene results are tabulated in full without omission in Appendix C of [`report/LinearVGGT_Report_ZH.pdf`](report/LinearVGGT_Report_ZH.pdf). Across all 10 benchmark rows above, unweighted macro-average `AUC@30` is **73.81%** for LinearVGGT `K=528` vs. **73.43%** for original dense VGGT-1B (**+0.38 pp**).)*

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

## 4. Datasets, Input Resolution & Strict Non-Leakage Protocol (Rubric A1 / R2)

- **Input Preprocessing & Resolution**: Uses unmodified official `vggt.utils.load_fn.load_and_preprocess_images` (aspect-preserving rescale to width `518 px`, padded/aligned to `14 px` DINOv2 patches — e.g., `518×392` / `P = 1,041` tokens for 4:3 TUM, 7-Scenes, NRGBD, DTU, and Oxford images; `518×294` for Replica; `518×224` for MPI-Sintel; `518×154` for KITTI), BF16 single-pass forward.
- **Zero-Shot Evaluation Suites (8 Official Benchmarks, 81 Sequences)**:
  - **Indoor Real**: TUM RGB-D (`fr1_desk`, `fr3_long_office_household` @ 32/100/200, `fr3_structure_notexture_near`, `fr3_walking_xyz`) + 7-Scenes (all 6 unseen scenes: `chess`, `fire`, `heads`, `office`, `pumpkin`, `redkitchen`, excluding `stairs`).
  - **Indoor Synthetic**: Neural RGB-D / NRGBD (all 9 scenes) + Replica (all 8 NICE-SLAM scenes).
  - **Object MVS, Dynamic & Outdoor**: DTU MVS (all 22 standard test scans, `l3` + STL GT), MPI-Sintel (all 14 dynamic sequences), KITTI Odometry (`00, 02, 05, 07, 09` @ `N=32/100`), Oxford Spires (`roq_01, blenheim_01_05, keble_04` @ `N=32/64`).
- **Unlabeled Distillation Scenes** (`data/distill_raw/` $\to$ `data/distill_compact/`):
  - **100% scene-level disjoint** from all evaluation scenes (4,080 train + 641 val static indoor RGB frames; programmatically enforced via `FORBIDDEN_EVAL_TOKENS` in `scripts/prepare_distill_data.py`), using **0 ground-truth poses or depth maps**.
- **Quick Data Preparation** (full wget links for all datasets are provided in [`REPRODUCE.md`](REPRODUCE.md#41-下载并整理-5-个公开评测场景一次性约-35-gb)):
```bash
# Extract downloaded TUM/7-Scenes evaluation sequences into data/eval/{tum,7scenes}/
# and build the strictly zero-leakage unlabeled distillation dataset (data/distill_compact/):
python3 scripts/prepare_distill_data.py
```

---

## 5. Reproduction Commands & Complete Table/Figure Mapping (Rubric R1 / B1)

> For a step-by-step Chinese walkthrough (dataset download URLs, VRAM tiers, expected outputs, FAQ), see **[`REPRODUCE.md`](REPRODUCE.md)**.

### 5.0 Every Report Table & Figure → Exact Reproduction Command

| Report Asset (`LinearVGGT_Report_ZH.pdf`) | Exact Command | Verified Output / Artifact |
| :--- | :--- | :--- |
| **Table 1 & Fig. 2** (Part A COLMAP vs. VGGT-1B 7-scene, GPU VRAM, 3D point clouds & trajectories) | `python3 scripts/eval_colmap.py --dataset tum --scene-dir data/eval/tum/rgbd_dataset_freiburg3_walking_xyz --stride 15 --max-frames 32 --out-dir outputs/baseline_colmap` + `bash scripts/run_part_a_eval_only.sh` + `python3 scripts/plot_part_a_pcd.py` | `report/figures/paper_fig_part_a_pcd.pdf`, `outputs/baseline_colmap/*.npz` |
| **Table 2** (Spectral layer ablation, `Hedgehog` / `PolaFormer`) | `bash scripts/run_ablations_2gpu.sh` & `bash scripts/run_flagship_spectral8.sh` | `weights/{polaformer_spectral5_r16,flagship_polaformer_spectral8_r24}.pt` |
| **Table 3 & Fig. 7** (Additive baseline selection `ELU+1/Hedgehog/PolaFormer` & 16L Bi-Delta ablation) | `bash scripts/run_ablations_2gpu.sh` + `python3 scripts/bench_stage1_mesanet.py` + `python3 scripts/plot_paper_figures.py` | `outputs/eval_hybrid/`, `outputs/eval_v3/{stage1_mesanet_shootout,eval_runB_dense8}.json` |
| **Table 4** (8L single-variable sparse ablation: 4-Group vs 16-Head No-Box vs 16-Head+Box, No Tail vs +Tail, K=528/400) | `python3 scripts/train_stage1_msa2_kl.py --use-box-envelope {0,1}` + `python3 scripts/eval_zero_train_msa2_sanity.py` + `python3 scripts/eval_full_7scenes_unbiased.py` | `outputs/eval_v3/{phase1b,msa2_g16_nobox,msa2_g16}.log`, `outputs/eval_v3/eval_runB_*.json` |
| **Tables 5–6, Fig. 11 & App. Tables 8–12** (All 8 benchmarks, 81 seqs) | `scripts/eval_full_7scenes_unbiased.py` (TUM) + `scripts/eval_multi_benchmarks.py` (7 other benchmarks) + `scripts/summarize_all_8_benchmarks.py` | `outputs/eval_v3/{baseline_vggt_a800_7scenes,eval_runB_k528_tritonv4_q128,eval_runB_k400,eval_7scenes6_kitti5,eval_nrgbd_9scenes,eval_replica_oxford,eval_sintel_14scenes,eval_dtu_22scans}.json` |
| **Table 7, Fig. 1 & Fig. 13** ($N=32\to 1{,}000$ scaling & Amdahl) | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 scripts/bench_scaling_n1000.py --vggt-ckpt checkpoints/VGGT-1B/model.pt --hybrid-ckpt weights/v3_spectral_mesa_msa2/flagship_v3_mesa256_msa2g16.pt --out-json outputs/eval_v3/scaling_a800_n32_to_1000.json` | `outputs/eval_v3/scaling_a800_n32_to_1000.json` |
| **Fig. 14** (200-view Pareto frontier) | `python3 scripts/plot_paper_figures.py` | `report/figures/paper_fig_pareto.pdf` |
| **Fig. 3–6, 8–10** (Spectral matrix, architecture, Bi-Delta, sparse & distill diagrams) | `python3 scripts/analyze_global_attn_rank.py` + `python3 scripts/generate_editorial_diagrams.py` | `outputs/rank_analysis/rank_analysis.json`, `report/figures/fig_01..07*.pdf` |
| **Fig. 1, 7, 11, 13, 14** (All quantitative paper plots) | `python3 scripts/plot_paper_figures.py` | `report/figures/paper_fig_*.pdf` |
| **Fig. 12** (LinearVGGT failure-case visual analysis: dynamic depth diff & 200-view ablation) | `python3 scripts/plot_failure_cases.py` | `report/figures/paper_fig_failure_cases.pdf`, `outputs/eval_v3/bad_case_tum_walk_vis.npz` |
| **Fig. 15** (Part A H20 profiling curve) | `python3 scripts/run_vggt_smoke.py --ckpt checkpoints/VGGT-1B/model.pt --profile-views 8 16 32 64 128 200 256` + `python3 scripts/plot_profiling.py` | `outputs/smoke_test/vggt_h20_profiling.png` |
| **Defense Slides (23 pages)** | `python3 scripts/build_defense_slides.py` | `report/LinearVGGT_Defense_Slides.{html,pdf}` |

### 5.1 Zero-Training Flagship Evaluation (All 8 Benchmarks) & $N=32\to 1{,}000$ Scaling
```bash
# 1) TUM RGB-D + 7-Scenes Heads core 7-config evaluation (Flagship K=528 & Fast K=400, zero retraining)
python3 scripts/eval_full_7scenes_unbiased.py \
  --vggt-ckpt checkpoints/VGGT-1B/model.pt \
  --hybrid-ckpt weights/v3_spectral_mesa_msa2/flagship_v3_mesa256_msa2g16.pt \
  --density 1.0 --k-max 528 \
  --baseline-json outputs/eval_v3/baseline_vggt_a800_7scenes.json \
  --out-json outputs/eval_v3/repro_v4_k528.json

python3 scripts/eval_full_7scenes_unbiased.py \
  --vggt-ckpt checkpoints/VGGT-1B/model.pt \
  --hybrid-ckpt weights/v3_spectral_mesa_msa2/flagship_v3_mesa256_msa2g16.pt \
  --density 1.0 --k-max 400 \
  --baseline-json outputs/eval_v3/baseline_vggt_a800_7scenes.json \
  --out-json outputs/eval_v3/repro_v4_k400.json

# 2) Remaining 7 official course benchmarks (7-Scenes 6/6, NRGBD 9/9, Replica 8/8, DTU 22/22, Sintel 14/14, KITTI, Oxford)
python3 scripts/eval_multi_benchmarks.py \
  --vggt-ckpt checkpoints/VGGT-1B/model.pt \
  --hybrid-ckpt weights/v3_spectral_mesa_msa2/flagship_v3_mesa256_msa2g16.pt \
  --data-root data/eval_compact \
  --suites 7scenes,nrgbd,replica,dtu,sintel,kitti32,kitti100,oxford32,oxford64 \
  --out-json outputs/eval_v3/repro_multi_benchmarks.json

# Aggregate all 8 benchmarks (81 sequences) into macro summary
python3 scripts/summarize_all_8_benchmarks.py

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

# Regenerate all publication figures, XeLaTeX report, and 23-slide defense deck
python3 scripts/generate_editorial_diagrams.py
python3 scripts/plot_paper_figures.py
cd report/tex_zh && xelatex -interaction=nonstopmode main.tex && xelatex -interaction=nonstopmode main.tex
cp main.pdf ../LinearVGGT_Report_ZH.pdf && cd ../..
python3 scripts/build_defense_slides.py
```

---

## 6. Team Contribution, Repository Structure & Attribution (Rubric B2 / C1 / R3)

### Team Contribution Statement (Group 4)
- **陶飞翔 (12512619)**: Core algorithmic innovations (384-head spectral diagnosis, closed-form Bidirectional Delta `Bi-Delta`, 2D-Hilbert `G=16` `Box-MSA2/DSA`, and 5-kernel Ampere Triton v4 stack), two-stage unlabeled distillation training, all 8-benchmark (81-sequence) zero-shot evaluations, controlled ablations, failure-case root-cause analysis, full repository implementation, and technical report/slide authoring.
- **陈展鹏 (12511732)**: Initial multi-view 3D reconstruction literature survey (classical SfM/MVS, pairwise pointmaps, global feed-forward models, and streaming SLAM), early baseline reproduction investigation, and opening presentation on background & baseline setup.

### Author-Written Core Code & Artifacts
- [`src/mesanet_attn.py`](src/mesanet_attn.py): Exact closed-form Bidirectional MesaNet (`BidirectionalMesaNetCore`, `MesaNetGlobalAttention`, Universal Kriging centered ridge regression with write gate $\beta_i$, L2-normalized bipolar SiLU, full 2D RoPE, L2-cache-resident fused inference).
- [`src/msa2_sparse.py`](src/msa2_sparse.py): 2D Hilbert curve block layout, exact SRAM block-max teacher kernel, `G=16` per-head Box-Envelope + MiniMax MSA2 Index Branch, bit-exact `chunk_q=512` low-VRAM routing, and zero-copy `L_pad` pre-padded inference.
- [`src/triton_v3_kernels.py`](src/triton_v3_kernels.py): 5 custom Ampere Triton v4 fused kernels (`_fused_bipolar_silu_l2norm_kernel`, `_fused_v_center_beta_kernel`, `_fused_mesa_readout_calib_gate_transpose_kernel`, `_fused_msa2_block_stats_kernel` / `_fused_msa2_idx_softpool_kernel`, and `BLOCK_M=128` coalesced `_msa2_block_sparse_fa2_v2_kernel`).
- [`src/linear_attn.py`](src/linear_attn.py), [`src/sparse_attn.py`](src/sparse_attn.py), [`src/triton_kernels.py`](src/triton_kernels.py): v1/v2/v2.1 bidirectional linear cores, covisibility frame-sparse attention, custom v2 Triton kernels, and `merge_lora_weights` inference folding.
- [`src/datasets.py`](src/datasets.py), [`src/metrics.py`](src/metrics.py), [`src/distill_dataset.py`](src/distill_dataset.py): Unified TUM/7-Scenes loaders, Umeyama Sim(3) ATE/AUC/Chamfer evaluator, and R2-disjoint unlabeled clip sampler.
- [`scripts/`](scripts/): Full v3/v4 training, ablation, unbiased 7-scene evaluation, $N=1{,}000$ scaling benchmark, and Swiss Editorial visualization suite (`plot_v3_results.py`, `plot_v2_results.py`, `plot_part_e_results.py`).
- [`report/`](report/): Final Chinese XeLaTeX report ([`LinearVGGT_Report_ZH.pdf`](report/LinearVGGT_Report_ZH.pdf), 19 pages), 23-slide Defense Deck ([`LinearVGGT_Defense_Slides.html`](report/LinearVGGT_Defense_Slides.html) / [`LinearVGGT_Defense_Slides.pdf`](report/LinearVGGT_Defense_Slides.pdf)), and vector figures ([`report/figures/`](report/figures/)).
- [`REPRODUCE.md`](REPRODUCE.md): Step-by-step Chinese reproduction walkthrough (zero-training eval, VRAM-tiered scaling benchmarks, full 1.8h distillation from scratch, and troubleshooting FAQ).

### Reused Upstream Code, Theoretical References & Pretrained Weights
- **`facebookresearch/vggt`** (`a288dd0f14786c93483e45524328726ab7b1b4ce`) & **`facebook/VGGT-1B`** (Wang et al., CVPR 2025) — frozen teacher & base architecture.
- **ICLR 2026 MesaNet** (von Oswald et al., `arXiv:2506.05233`), **MiniMax Sparse Attention 2 / MSA2** (`arXiv:2612.07395`), **DeepSeek-V3.2 DSA** (`arXiv:2512.02556`), **Quest** (Tang et al., ICML 2024) — frontier LLM operator inspiration for v3/v4.
- **`pycolmap` (v4.2.1)** and the 8 public evaluation datasets (TUM RGB-D, 7-Scenes, NRGBD, Replica, DTU MVS, MPI-Sintel, KITTI Odometry, Oxford Spires).
