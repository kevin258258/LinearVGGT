// Section 2: Methodology (Part A Harness & Part E LinearVGGT)

= Methodology

== Part A: Unified Multi-View Benchmarking and Evaluation Metrics
To ensure a fair, reproducible comparison between classical incremental SfM (`pycolmap` 3.x with SIFT + exhaustive/sequential matching + global BA) and feed-forward neural reconstruction (`VGGT-1B`, BF16), we implement a standardized evaluation pipeline (`src/datasets.py`, `src/metrics.py`) that consumes identical RGB frame subsets and ground-truth poses/depths across TUM RGB-D and 7-Scenes.

Because monocular SfM and uncalibrated feed-forward models recover trajectories up to an unknown global similarity transform, we align predicted camera centers ${hat(c)_i}_(i=1)^M$ to ground-truth camera centers ${c_i}_(i=1)^M$ via closed-form *Umeyama Sim(3) alignment* @umeyama1991least:
$ (s^*, R^*, t^*) = arg min_(s > 0, R in "SO"(3), t in RR^3) sum_(i=1)^M norm(c_i - (s R hat(c)_i + t))_2^2. $
We report five complementary pose and geometry metrics:
1. *Registration Rate (% ↑):* Fraction of input views successfully localized (`M / N`). VGGT always registers 100%, whereas COLMAP may drop views or fail completely.
2. *ATE RMSE (cm ↓):* Root-mean-square Absolute Trajectory Error after Sim(3) alignment, along with mean rotation error (`Rot Mean`, deg ↓) and Relative Pose Error (RPE).
3. *Relative Pose AUC\@5 / 15 / 30 (% ↑):* Over all $binom(M, 2)$ view pairs, we compute relative rotation error $e_R$ and relative translation direction error $e_t$ (in degrees), and integrate the cumulative recall curve of $max(e_R, e_t)$ up to thresholds $5 degree$, $15 degree$, and $30 degree$.
4. *3D Geometry Accuracy, Completeness, and Chamfer Distance (cm ↓):* Predicted 3D points (VGGT dense points filtered at the 50th confidence percentile; COLMAP sparse triangulated points) are transformed by $(s^*, R^*, t^*)$ and compared against the ground-truth RGB-D point cloud via bidirectional nearest-neighbor distances (Accuracy = pred $->$ GT; Completeness = GT $->$ pred; Chamfer = mean of both).
5. *Runtime (s ↓) & Peak VRAM (GB ↓):* Wall-clock inference time (CUDA-synchronized) and `torch.cuda.max_memory_allocated()`.

== Part E: 24-Layer Spectral and Entropy Diagnostics
Before modifying VGGT's 24 global attention blocks (`global_blocks[0..23]`), we ask a foundational question: *do all 24 global layers require quadratic Softmax attention?* On two multi-view scenes (`kitchen` and `room`, $N=8$, $L approx 8,000$ tokens), we hook every global attention layer `l in {0..23}` and extract exact attention matrices $A^((l,h)) in RR^(L times L)$ across all $H=16$ heads (subsampling 512 query rows for tractable exact SVD). For each layer, we measure four structural signatures:
- *Effective Rank (`erank`) & 90%-Energy Rank (`r90`):* From singular values ${sigma_k}$ of $A^((l,h))$, let $p_k = sigma_k / sum_j sigma_j$; then $"erank" = exp(-sum_k p_k log p_k)$ and `r90` is the minimum rank capturing 90% of squared Frobenius energy. Low `r90` implies the attention map lies in a low-dimensional subspace well-approximated by linear kernels.
- *Normalized Shannon Entropy (`ent`) & Top-16 Concentration (`top16`):* Mean row entropy normalized by $log L$, and the fraction of attention weight concentrated in the top-16 key tokens. Sharp epipolar matching yields low entropy and high `top16`.
- *Frame-0 Anchor Mass (`f0`):* Fraction of attention mass directed to tokens in Frame 0, which defines VGGT's canonical world coordinate origin.

As detailed in Section 4.1, these diagnostics reveal a striking three-phase structure that directly dictates our *Spectral-Guided Hybrid* layer placement: keeping Softmax exclusively on high-rank epipolar layers (`L10–L16`) and the Frame-0 broadcast anchor (`L19`), while linearizing the remaining 16/24 layers.

== Bidirectional Linear Attention Cores with FP32 Accumulation
In every linearized global block `l in cal(L)_("lin")`, we preserve VGGT's pretrained `qkv`, `q_norm`, `k_norm`, 2D RoPE, and output projection `proj`, replacing only the inner `F.scaled_dot_product_attention` call with an $O(L d_"feat" d)$ bidirectional linear core (`src/linear_attn.py`). Because multi-view sequences reach $L = 200 times 1,041 approx 2.08 times 10^5$ tokens, standard BF16 summation over $L$ causes severe numerical underflow and denominator drift. We therefore execute the KV state accumulation $S = phi(K)^top V in RR^(d_"feat" times d)$ and normalizer $z = sum_(j=1)^L phi(K_j)$ strictly in *FP32*:
$ "Attn"_"lin"(Q, K, V) = frac(phi(Q) (phi(K)^top V), max(phi(Q) z, epsilon)), #h(1.2em) epsilon = 10^(-6). $
We implement and benchmark three distinct bidirectional feature maps $phi(dot)$, each paired with a lightweight per-head affine output calibration (`scale * y + bias`):
1. *ELU+1 (Baseline)* @katharopoulos2020linear: Parameter-free map $phi(x) = "ELU"(x / sqrt(d)) + 1$ (38.9K calibration params across 19 layers).
2. *Hedgehog / LoLCATs* @zhang2024hedgehog: Per-head learnable linear projection $W_h in RR^(d times d)$, $b_h in RR^d$ with symmetric softmax map $phi(x) = ["softmax"(x W_h + b_h), "softmax"(-x W_h - b_h)] in RR^(2d)$ (2.57M params across 19 layers).
3. *PolaFormer-Pure (3D Variant)* @meng2025polaformer: We adapt PolaFormer for unstructured 3D multi-view tokens by removing its 2D depthwise convolution (which assumes a single 2D image grid) and retaining its polarity-aware power kernel. Scaled queries/keys are split into positive and negative polarities, sharpened by a learnable bounded per-channel power $p in [1, 3.5]$ with per-token $L_1$ normalization for rock-solid gradient stability:
$ x^+ = frac(("ReLU"(x) + delta)^p, norm(x)_p), #h(1em) x^- = frac(("ReLU"(-x) + delta)^p, norm(x)_p). $
Same-sign ($q^+ k^+ + q^- k^-$) and opposite-sign ($q^+ k^- + q^- k^+$) interactions are weighted by learnable positive parameters $(g_s, g_o)$ and fused into a *single* $2d$-feature FP32 KV GEMM, requiring only *97.6K parameters* across 19 layers (26× fewer than Hedgehog) while capturing signed geometric correlations.

== Two-Stage Unlabeled Self-Distillation and Strict R2 Disjoint Protocol
Training a 1.2B-parameter 3D foundation model from scratch is prohibitive, and using ground-truth labels from benchmark scenes would violate zero-shot integrity. We therefore design a *strictly R2-disjoint, fully unlabeled* two-stage adaptation pipeline:

- *Disjoint Unlabeled Dataset:* Using `scripts/prepare_distill_data.py`, we assemble *14 training scenes (4,080 RGB frames)* and *3 validation scenes (641 RGB frames)* from TUM RGB-D (`fr1_360`, `fr1_plant`, `fr1_room`, `fr1_teddy`, `fr2_desk`, `fr3_teddy`; val: `fr3_cabinet`), 7-Scenes (`stairs/seq-01..05`; val: `seq-06`), and VGGT example scenes (`kitchen`, `llff_fern`, `llff_flower`; val: `room`), resized to $518 times 392$. An automated token-exclusion guard verifies *zero overlap* with all 5 evaluation scenes (`fr1_desk`, `fr3_long_office_household`, `fr3_walking_xyz`, `fr3_structure_notexture_near`, `heads/seq-01`). No ground-truth poses or depths are ever used during training.
- *Stage 1 — Layerwise Attention Transfer:* Freezing all VGGT weights, we train only the linear attention cores and affine calibrators (250 steps, $N=12$ views, AdamW `lr=3e-3`) to directly match the frozen Softmax teacher's attention output at each linearized layer via combined relative MSE and cosine similarity loss.
- *Stage 2 — End-to-End LoRA Self-Distillation:* Initializing from Stage 1, we inject low-rank adapters (*LoRA*, rank $r=16$ for 5-layer ablations, $r=24, alpha=48$ for our Flagship Spectral-8 model) into the `qkv` and `proj` matrices of the global blocks and distill the student's final predictions against the frozen VGGT-1B teacher on unlabeled 12-view clips (800 steps for Flagship, effective batch size 4 on 2× H20, `lr=3e-4` with $2 times$ multiplier on linear cores):
$ cal(L)_("distill") = 5.0 cal(L)_("pose") + 1.0 cal(L)_("log-depth") + 1.0 cal(L)_("pts") + 0.5 cal(L)_("feat"), $
where $cal(L)_("pose")$, $cal(L)_("pts")$, and $cal(L)_("feat")$ are Smooth-$L_1$ losses on camera pose encodings, world 3D pointmaps, and final aggregator features, and $cal(L)_("log-depth")$ is an $L_1$ loss on log-depth maps.
