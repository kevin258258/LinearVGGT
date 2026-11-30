// LinearVGGT: Spectral-Guided Hybrid Linear Attention for Scalable Multi-View 3D Reconstruction
// SUSTech AI206 (Fall 2026) — Track 2: Multi-view Pose and Structure Estimation (Solo Project)

#set document(
  title: "Spectral-Guided Hybrid Linear Attention for Scalable Multi-View 3D Reconstruction with VGGT",
  author: "SUSTech AI206 Track 2 Solo Project",
)

#set page(
  paper: "a4",
  margin: (x: 2.1cm, y: 2.2cm),
  numbering: "1",
  number-align: center,
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.5pt, fill: luma(110))
      #grid(
        columns: (1fr, auto),
        [SUSTech AI206 (Fall 2026) — Track 2: Multi-view Pose & Structure Estimation],
        [LinearVGGT Technical Report],
      )
      #v(-6pt)
      #line(length: 100%, stroke: 0.4pt + luma(190))
    ]
  },
)

#set text(
  font: ("New Computer Modern", "Libertinus Serif", "DejaVu Serif"),
  size: 10pt,
  lang: "en",
)
#set par(justify: true, leading: 0.62em, spacing: 0.9em)
#set heading(numbering: "1.1")

#show heading.where(level: 1): it => {
  v(1.1em, weak: true)
  block(below: 0.6em)[
    #set text(size: 12.5pt, weight: "bold", fill: rgb("#1a2b49"))
    #it
  ]
}
#show heading.where(level: 2): it => {
  v(0.85em, weak: true)
  block(below: 0.45em)[
    #set text(size: 10.8pt, weight: "bold", fill: rgb("#243b61"))
    #it
  ]
}
#show heading.where(level: 3): it => {
  v(0.6em, weak: true)
  block(below: 0.35em)[
    #set text(size: 10pt, weight: "bold", fill: luma(40))
    #it
  ]
}

#show figure.caption: it => {
  set text(size: 8.8pt, fill: luma(55))
  set par(leading: 0.55em, justify: true)
  it
}

#show table: set text(size: 8.6pt)
#set table(
  stroke: (_, y) => (
    top: if y == 0 { 1.1pt + rgb("#1a2b49") } else if y == 1 { 0.6pt + rgb("#1a2b49") } else { 0pt },
    bottom: 0.8pt + rgb("#1a2b49"),
  ),
  inset: (x: 5pt, y: 4pt),
)

// ==================== Title Block ====================
#align(center)[
  #text(size: 8.4pt, weight: "bold", fill: rgb("#2b5c8f"), tracking: 0.04em)[
    SUSTECH AI206 (FALL 2026) #h(0.5em) · #h(0.5em) TRACK 2: MULTI-VIEW POSE & STRUCTURE ESTIMATION
  ]
  #v(0.5em)
  #text(size: 17pt, weight: "bold", fill: rgb("#10203a"))[
    LinearVGGT: Spectral-Guided Hybrid Linear Attention for Scalable Multi-View 3D Reconstruction
  ]
  #v(0.6em)
  #text(size: 10.5pt, weight: "medium")[
    Solo Project Report — Part A Systematic Empirical Diagnosis & Part E Architectural Acceleration
  ]
  #v(0.3em)
  #text(size: 9.2pt, fill: luma(90))[
    Department of Computer Science and Engineering, Southern University of Science and Technology (SUSTech)
  ]
]

#v(0.7em)

// ==================== Abstract ====================
#block(
  fill: rgb("#f4f7fb"),
  stroke: (left: 2.5pt + rgb("#1a2b49")),
  inset: (x: 12pt, y: 10pt),
  radius: 2pt,
)[
  #text(weight: "bold", size: 9.8pt, fill: rgb("#1a2b49"))[Abstract.] #h(0.3em)
  Feed-forward 3D foundation models such as Visual Geometry Grounded Transformer (VGGT-1B) have reshaped multi-view pose and structure estimation by jointly predicting camera extrinsics, intrinsics, depth, and dense 3D point maps in a single forward pass. Yet deploying VGGT at long sequence horizons exposes a severe quadratic bottleneck: its 24 global self-attention layers scale as $O(N^2)$ in view count $N$. In Part A of this project, we systematically benchmark VGGT-1B against classical incremental Structure-from-Motion (COLMAP) across 7 evaluation configurations spanning TUM RGB-D and 7-Scenes, and profile VGGT-1B on an NVIDIA H20 GPU. While VGGT achieves 100% view registration where COLMAP collapses (0% on textureless surfaces; 31.3% under wide-baseline stride-60), global self-attention swells from 38.84% of runtime at $N=8$ to 88.26% at $N=200$ and 90.54% at $N=256$ (72.72 s, 29.98 GB VRAM), following the empirical latency law $T(N) approx 40.70 N + 1.212 N^2$ ms at $392 times 518$.

  To break this quadratic wall without retraining a 1.2B-parameter model from scratch, Part E conducts a 24-layer spectral and attention-entropy diagnosis of VGGT's global attention maps. We uncover a pronounced _three-phase geometric hierarchy_: early layers (`L00–L09`) and late layers (`L17–L23`) exhibit ultra-low effective rank (collapsing to `r90` = 1.0–3.3 in `L17–L23`), whereas a sharp mid-layer band (`L11–L15`, shoulders `L10, L16`) performs high-rank epipolar correspondence (`erank` up to 379.4, `r90` = 189.7, normalized entropy dropping to 0.545), and `L19` acts as a dedicated Frame-0 coordinate-anchor broadcaster (47.9% attention mass on Frame 0). Guided by this discovery, we introduce *LinearVGGT*, a spectral-guided hybrid architecture that replaces 16/24 global attention layers with a polarity-aware bidirectional linear attention core (*PolaFormer-Pure*, $O(N)$ complexity with FP32 KV accumulation) while preserving exact Softmax only on the 8 spectrally critical layers (`L10–L16, L19`). Adapted via a two-stage, fully unlabeled self-distillation pipeline (Attention Transfer + LoRA $r=24$) on strictly disjoint scenes, LinearVGGT achieves *2.25× end-to-end speedup* at $N=200$ (24.94 s vs. 56.10 s) while retaining *93.20% AUC\@30* (vs. 94.43% for VGGT-1B), and even *surpasses the VGGT-1B teacher* on `heads` (1.46 vs. 1.62 cm ATE, 89.41% vs. 89.23% AUC\@30) and dynamic `walking_xyz` (1.31 vs. 1.50 cm ATE, 90.29% vs. 88.77% AUC\@30). Controlled 5-layer placement ablations confirm that spectral layer selection is the decisive factor, outperforming Uniform-5 and Reverse-5 baselines by *+75.9% to +81.4% AUC\@30* at $N=200$.
]

#v(0.5em)

// ==================== Modular Sections ====================
#include "sec1_intro_related.typ"
#include "sec2_method.typ"
#include "sec3_exp_part_a.typ"
#include "sec4_exp_part_e.typ"
#include "sec5_conclusion_refs.typ"
