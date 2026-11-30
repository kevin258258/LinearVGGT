// Section 5: Limitations, Conclusion, References, & Attribution Statement

= Limitations and Failure Boundaries

To maintain strict scientific honesty, we evaluate Flagship LinearVGGT on the two Part A stress-test failure cases and highlight three concrete boundaries of our current prototype:

1. *Textureless-Surface Degradation (`notexture_near`):* While Flagship LinearVGGT outperforms VGGT-1B on `heads` and `walking_xyz`, its performance degrades on the extreme textureless drywall scene `fr3_structure_notexture_near` ($N=32$): ATE RMSE rises from *1.72 cm* (VGGT-1B) to *9.23 cm*, mean rotation error increases from *5.22° to 8.19°*, and AUC\@30 drops from *84.86% to 75.24%* (CD 9.26 cm vs. 5.77 cm). When visual texture nearly vanishes, early/late global layers appear to rely on subtle long-range boundary cues that low-rank linear kernels attenuate more strongly than Softmax.
2. *Peak VRAM Overhead of FP32 Polarity Features:* Executing PolaFormer's $2d$ positive/negative feature maps and KV accumulation in FP32 guarantees numerical stability at $L > 2 times 10^5$ tokens, but increases $N=200$ peak VRAM from *19.69 GB* (VGGT-1B BF16 FlashAttention) to *27.82 GB* (`ELU+1` uses 21.86 GB). Fusing the polarity map and FP32 KV accumulation into a custom Triton/FlashLinearAttention kernel would eliminate intermediate `[B, H, L, 2d]` tensor materialization and reduce VRAM strictly below VGGT-1B.
3. *Dense Geometry Completeness Gap on Large Loops:* On `long_office` ($N=200$), Flagship LinearVGGT achieves near-identical 3D accuracy to VGGT-1B (*2.69 cm* vs. 1.81 cm), but its completeness rises from *20.00 cm to 31.46 cm* (CD 17.07 cm vs. 10.90 cm), reflecting slightly more conservative confidence filtering after 800 steps of unlabeled LoRA distillation on 12-view clips. Training Stage 2 with longer view horizons ($N=24$–$32$) and a confidence-head distillation term is a direct next step.

= Conclusion

In this project, we conducted a complete empirical and architectural investigation of feed-forward multi-view 3D reconstruction with VGGT-1B. In Part A, our unified 7-scene benchmark and NVIDIA H20 hardware profiling established both VGGT's decisive robustness advantages over classical COLMAP-SfM (100% view registration on textureless and wide-baseline scenes) and its acute $O(N^2)$ scaling wall, where 24 global self-attention layers consume 88.26%–90.54% of runtime at $N=200$–$256$. In Part E, our 24-layer SVD and entropy audit revealed VGGT's three-phase geometric hierarchy—diffuse early context (`L00–L09`), a sharp high-rank epipolar correspondence band (`L10–L16`), and ultra-low-rank late layers (`L17–L23`) anchored by a Frame-0 broadcaster at `L19`. Leveraging this insight, *LinearVGGT* (`PolaFormer-Pure` + Spectral-8 `[L10–L16, L19]`, adapted via strictly R2-disjoint unlabeled self-distillation) delivers *2.25× end-to-end speedup* at $N=200$ (24.94 s vs. 56.10 s) with *93.20% AUC\@30*, beats VGGT-1B zero-shot on `heads` and dynamic `walking_xyz`, and proves via controlled ablations that spectral layer placement accounts for over *+75.9% AUC\@30* gain over uniform linearization.

#heading(numbering: none)[References]
#set text(size: 8.8pt)
#bibliography("refs.bib", style: "ieee", title: none)

#set text(size: 9.2pt)

#heading(numbering: none)[Individual Contribution & Attribution Statement]
This project was completed independently as a *solo project* for SUSTech AI206 (Fall 2026, Track 2). All experimental design, code implementation, training, evaluation, analysis, and report writing were performed by the author.

- *Third-Party Code, Weights, and Benchmarks Credited:* Official VGGT model architecture and pretrained `VGGT-1B` weights from `facebookresearch/vggt` (`third_party/vggt/`, Apache-2.0/MIT); classical SfM baseline via `pycolmap` (COLMAP); public evaluation and unlabeled distillation RGB sequences from TUM RGB-D and Microsoft 7-Scenes.
- *Author-Written Core Modules & Scripts:*
  - `src/datasets.py`, `src/metrics.py`, `src/distill_dataset.py` — Unified TUM/7-Scenes loaders, Umeyama Sim(3) / AUC / Chamfer evaluation suite, and R2-disjoint unlabeled clip sampler.
  - `src/linear_attn.py` — Bidirectional `ELU+1`, `PolaFormer-Pure`, and `Hedgehog` linear attention cores with FP32 KV accumulation, affine calibration, and spectral-guided hybrid injection + LoRA utilities.
  - `scripts/run_vggt_smoke.py`, `scripts/eval_colmap.py`, `scripts/eval_vggt.py`, `scripts/compare_part_a.py`, `scripts/plot_profiling.py` — Part A benchmarking, H20 hardware profiling, and failure-case visualization.
  - `scripts/analyze_global_attn_rank.py`, `scripts/prepare_distill_data.py`, `scripts/train_stage1_transfer.py`, `scripts/train_stage2_distill.py`, `scripts/plot_part_e_results.py`, and shell orchestrators (`run_stage1_shootout.sh`, `run_ablations_2gpu.sh`, `run_flagship_spectral8.sh`) — Part E 24-layer SVD/entropy diagnostics, two-stage unlabeled self-distillation, and ablation plotting.
