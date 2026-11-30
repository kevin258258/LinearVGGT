// Section 4: Part E — Spectral Discovery, Operator Shootout, & Full Zero-Shot Ablations

= Part E: LinearVGGT — Spectral Discovery & Experimental Results

== 24-Layer Spectral and Entropy Discovery
Executing our SVD and entropy diagnostic (`scripts/analyze_global_attn_rank.py`) across all 24 global attention layers of VGGT-1B reveals a striking, previously under-characterized *three-phase geometric hierarchy* (Figure 4):

1. *Phase I — Early Diffuse Context (`L00–L09`):* Attention maps remain broad and high-entropy (`ent` = 0.879–0.992, `top16` = 0.005–0.067) with low 90%-energy rank (`r90` = 1.6–12.7). These layers aggregate global lighting, semantic context, and coarse scene layout, making them prime candidates for $O(N)$ linear approximation.
2. *Phase II — Mid-Layer High-Rank Epipolar Core (`L11–L15`, Shoulders `L10, L16`):* Between layers 11 and 15, effective rank surges to *274.9–379.4* (peaking at *379.4* in `L14`), `r90` jumps by over an order of magnitude to *98.0–189.7*, normalized entropy plunges to *0.545* (`L14`), and `top16` concentration spikes to *46.5%*—meaning nearly half of every token's attention mass locks onto a tiny handful of exact epipolar-matched patches across views. Transition shoulders `L10` (`r90` = 35.2) and `L16` (`r90` = 24.0, `ent` = 0.777) bracket this geometric matching band.
3. *Phase III — Late Ultra-Low-Rank Collapse & Frame-0 Anchor (`L17–L23`):* After `L16`, global attention collapses to *rank 1.0–3.3* (`r90` = 1.0 in `L18, L20, L22`; `erank` = 4.5–18.3; `ent` = 0.897–0.996). Crucially, however, *`L19`* exhibits an unmistakable functional spike: *47.9% of all attention mass* (`f0` = 0.479, the highest of all 24 layers) attends directly to Frame-0 tokens, acting as a global coordinate-anchor broadcaster before the camera and DPT heads decode world-frame geometry.

#figure(
  image("/outputs/rank_analysis/global_attn_24layer_profile.png", width: 100%),
  caption: [24-layer spectral and attention-entropy profile of VGGT-1B's global attention blocks (`kitchen` + `room`, $N=8$). A sharp high-rank, low-entropy epipolar correspondence core emerges in `L11–L15` (shoulders `L10, L16`), followed by ultra-low-rank collapse (`r90` = 1–3) in `L17–L23` except for the Frame-0 coordinate-anchor spike at `L19` (`f0` = 0.479).],
)

This diagnostic directly yields our *Spectral-8* hybrid blueprint: preserve exact Softmax on `[L10–L16, L19]` (8/24 layers) and linearize the remaining 16/24 low-rank layers (`L00–L09, L17–L18, L20–L23`).

== Stage 1 Operator Shootout: Attention Transfer Fidelity
Before end-to-end 3D distillation, we benchmark all three bidirectional linear operators (plus an uncalibrated `ELU+1` baseline) under identical Stage-1 Attention Transfer conditions on the 19 non-core layers (`Spectral-5` budget) over 250 steps on disjoint unlabeled scenes (Table 2).

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    table.header(
      [*Linear Attention Operator*], [*Params*], [*Val Rel-MSE (↓)*], [*Val Rel-$L_2$ (↓)*], [*Val Cosine (↑)*], [*Train Time (s)*]
    ),
    [`ELU+1` (raw, zero-shot)], [0], [0.9223], [0.8368], [0.7213], [14.8],
    [`ELU+1` + Affine Calib.], [38,912], [0.3926], [0.5881], [0.8089], [199.5],
    [`Hedgehog` (Symmetric Softmax)], [2,568,496], [0.4634], [0.6506], [0.7688], [228.3],
    [*`PolaFormer-Pure` (3D Polarity)*], [*97,584*], [*0.3733*], [*0.5606*], [*0.8394*], [258.3],
  ),
  caption: [Stage-1 layerwise Attention Transfer shootout across 19 linearized global layers (3 disjoint validation scenes). `PolaFormer-Pure` achieves the lowest approximation error and highest cosine fidelity (0.8394) with 26× fewer parameters than Hedgehog.],
)

Raw `ELU+1` loses substantial directional fidelity (0.7213 cosine). Adding lightweight affine calibration cuts relative MSE by 57.4% (0.9223 $->$ 0.3926). Surprisingly, *Hedgehog*—despite having *2.57M* parameters—underperforms even calibrated `ELU+1` (0.4634 MSE, 0.7688 cosine) because its dense $d times d$ projection matrices overfit/under-converge in short 250-step adaptation. By contrast, *PolaFormer-Pure* wins decisively on every metric (*0.3733* Rel-MSE, *0.5606* Rel-$L_2$, *0.8394* Cosine) with only *97.6K parameters*, validating that preserving signed positive/negative query-key polarity with bounded power sharpening is uniquely suited to 3D geometric features.

== End-to-End Zero-Shot 3D Evaluation & Controlled Ablations
Table 3 presents our complete 7-way zero-shot evaluation comparing VGGT-1B against six LinearVGGT variants spanning operator choice (`ELU+1`, `Hedgehog`, `PolaFormer-Pure`) and layer placement (`Spectral-5`, `Uniform-5`, `Reverse-5`, and our Flagship `Spectral-8` `[L10–L16, L19]`). All models are trained *exclusively* on unlabeled disjoint scenes and evaluated zero-shot.

#figure(
  {
    set text(size: 7.8pt)
    set par(justify: false)
    table(
      columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto),
      align: (left, center, right, right, right, right, right, right, right),
      inset: (x: 3.5pt, y: 3.8pt),
      table.header(
        [*Model (Softmax Layers)*], [*Op.*], [*`heads`* \ *ATE/AUC30*], [*`fr1_desk`* \ *ATE/AUC30*], [*`office` 32* \ *ATE/AUC30*], [*`office` 100* \ *ATE/AUC30*], [*`office` 200* \ *ATE/AUC30*], [*`office` 200* \ *Time (s ↓)*], [*Speedup* \ *($N=200$)*]
      ),
      [VGGT-1B (All 24)], [SM], [1.62 / 89.23], [1.92 / 91.47], [3.04 / 95.17], [3.34 / 94.79], [3.68 / 94.43], [56.10], [1.00×],
      table.hline(stroke: 0.3pt + luma(200)),
      [Reverse-5 \ (`0,1,21–23`)], [HH], [21.00 / 24.86], [60.99 / 14.01], [142.7 / 9.68], [160.6 / 7.95], [162.7 / 5.31], [18.83], [2.98×],
      [Uniform-5 \ (`2,7,12,17,22`)], [HH], [13.22 / 39.69], [55.14 / 16.99], [100.6 / 20.99], [107.1 / 18.17], [128.2 / 10.75], [18.83], [2.98×],
      table.hline(stroke: 0.3pt + luma(200)),
      [Spectral-5 (`11–15`), $r=16$], [ELU], [2.46 / 86.86], [3.52 / 85.40], [9.28 / 89.42], [9.65 / 88.54], [14.47 / 84.48], [*18.68*], [*3.00×*],
      [Spectral-5 (`11–15`), $r=16$], [HH], [2.32 / 87.04], [3.71 / 83.42], [10.03 / 90.79], [10.01 / 89.61], [12.81 / 86.68], [18.92], [2.97×],
      [Spectral-5 (`11–15`), $r=16$], [Pola], [1.93 / 88.34], [3.19 / 85.33], [8.36 / 91.68], [9.66 / 89.56], [13.03 / 86.16], [19.22], [2.92×],
      table.hline(stroke: 0.65pt + rgb("#00796B")),
      table.cell(fill: rgb("#E6F4F1"))[*Flagship Spectral-8* \ (`10–16, 19`), $r=24$],
      table.cell(fill: rgb("#E6F4F1"))[*Pola*],
      table.cell(fill: rgb("#E6F4F1"))[*1.46 / 89.41*],
      table.cell(fill: rgb("#E6F4F1"))[*2.53 / 86.92*],
      table.cell(fill: rgb("#E6F4F1"))[*3.92 / 94.35*],
      table.cell(fill: rgb("#E6F4F1"))[*3.85 / 94.55*],
      table.cell(fill: rgb("#E6F4F1"))[*4.96 / 93.20*],
      table.cell(fill: rgb("#E6F4F1"))[*24.94*],
      table.cell(fill: rgb("#E6F4F1"))[*2.25×*],
    )
  },
  caption: [Complete 7-way zero-shot 3D benchmark (ATE RMSE in cm ↓ / Pose AUC\@30 in % ↑; runtime in s ↓). Operators: SM = Softmax, HH = Hedgehog, ELU = ELU+1, Pola = PolaFormer-Pure. Bold in Flagship denotes best hybrid result; on `heads`, Flagship beats the VGGT-1B teacher on both ATE and AUC\@30.],
)

#grid(
  columns: (1fr, 1fr),
  gutter: 10pt,
  figure(
    image("/outputs/part_e_summary/part_e_ablation_comparison.png", width: 100%),
    caption: [Controlled 5-layer placement & operator ablation: Spectral-5 outperforms Uniform-5 and Reverse-5 by +75.9% to +81.4% AUC\@30 at $N=200$, while Flagship Spectral-8 closes the gap to VGGT-1B.],
  ),
  figure(
    image("/outputs/part_e_summary/part_e_pareto_scaling.png", width: 100%),
    caption: [Pareto accuracy–latency frontier and multi-view scaling ($N=32 -> 200$). Flagship Spectral-8 achieves 2.25× speedup (24.94 s vs. 56.10 s) with near-lossless 93.20% AUC\@30.],
  ),
)

Three decisive conclusions emerge from Table 3 and Figures 5–6:
1. *Spectral Placement Is Decisive (+75.9% to +81.4% AUC\@30):* Holding the exact same 5-layer Softmax budget and Hedgehog operator constant, `Reverse-5` (`[0,1,21–23]`) and `Uniform-5` (`[2,7,12,17,22]`) suffer catastrophic 3D collapse at $N=200$ (*5.31%* and *10.75%* AUC\@30; 162.7 cm and 128.2 cm ATE). Moving those exact 5 Softmax layers onto our SVD-identified epipolar core (`Spectral-5`: `[11–15]`) rockets AUC\@30 to *86.68%* (*+75.93%* over Uniform-5, *+81.37%* over Reverse-5) at *2.97× speedup* (18.92 s vs. 56.10 s).
2. *Flagship Spectral-8 Achieves Near-Lossless 2.25× Acceleration:* Adding the two epipolar shoulders (`L10, L16`) and the Frame-0 anchor layer (`L19`) with `PolaFormer-Pure` and LoRA $r=24$ reduces `long_office` $N=200$ ATE by *62%* relative to Spectral-5 (*4.96 cm* vs. 13.03 cm), restoring *93.20% AUC\@30* (within 1.23 pp of VGGT-1B's 94.43%) and *94.55% AUC\@30* at $N=100$ (within 0.24 pp of VGGT-1B's 94.79%) while cutting $N=200$ inference time from *56.10 s to 24.94 s (2.25× speedup)*—and $N=100$ from *16.11 s to 8.51 s (1.89×)*. Figure 7 illustrates the clean 200-view camera trajectory and dense 3D reconstruction produced by Flagship Spectral-8.
3. *Zero-Shot Regularization Gains Over VGGT-1B:* Remarkably, on two out-of-distribution benchmarks, Flagship LinearVGGT *surpasses its frozen VGGT-1B teacher*: on 7-Scenes `heads/seq-01` (*1.46 cm* vs. 1.62 cm ATE; *89.41%* vs. 89.23% AUC\@30; *39.04%* vs. 38.66% AUC\@5), and on dynamic TUM `walking_xyz` (*1.31 cm* vs. 1.50 cm ATE; *90.29%* vs. 88.77% AUC\@30; *50.30%* vs. 49.18% AUC\@5). We attribute this to the low-rank inductive bias of linear attention in early/late layers suppressing spurious dynamic-object distractors while `L10–L16, L19` retain exact static epipolar constraints.

#figure(
  image("/outputs/eval_hybrid/flagship_polaformer_spectral8_r24/vis_rgbd_dataset_freiburg3_long_office_household_s2_n200.png", width: 96%),
  caption: [Qualitative zero-shot 200-view reconstruction on TUM `fr3_long_office_household` by Flagship LinearVGGT (`PolaFormer-Pure` + Spectral-8 `[L10–L16, L19]`, 24.94 s, 2.25× speedup): 4.96 cm ATE RMSE, 1.00° mean rotation error, and 93.20% AUC\@30 across the full room loop.],
)
