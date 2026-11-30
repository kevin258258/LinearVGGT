// LinearVGGT: Authentic NeurIPS-style Academic Paper Template (English)
// SUSTech AI206 (Fall 2026) — Track 2: Multi-view Pose and Structure Estimation

#set document(
  title: "Spectral-Guided Hybrid Linear Attention for Scalable Multi-View 3D Reconstruction with VGGT",
  author: "SUSTech AI206 Track 2 Solo Project",
)

// Classic NeurIPS page geometry: generous margins (~5.7 in text width on A4)
#set page(
  paper: "a4",
  margin: (top: 2.5cm, bottom: 2.5cm, left: 2.65cm, right: 2.65cm),
  numbering: "1",
  number-align: center,
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.5pt, fill: luma(110), style: "italic")
      #grid(
        columns: (1fr, auto),
        [SUSTech AI206 (Fall 2026) — Track 2 Project Report],
        [LinearVGGT: Spectral-Guided Hybrid Linearization of VGGT],
      )
      #v(-5pt)
      #line(length: 100%, stroke: 0.4pt + luma(180))
    ]
  },
)

// Clean, airy serif typography (NeurIPS / ICLR standard)
#set text(
  font: ("New Computer Modern", "Libertinus Serif", "DejaVu Serif"),
  size: 10pt,
  lang: "en",
  fill: luma(15),
)
#set par(justify: true, leading: 0.72em, spacing: 1.05em)
#set list(spacing: 0.75em, indent: 0.8em)
#set enum(spacing: 0.75em, indent: 0.8em)
#set heading(numbering: "1.1")

#show heading.where(level: 1): it => {
  v(1.4em, weak: true)
  block(below: 0.75em, breakable: false)[
    #set text(size: 12pt, weight: "bold", fill: black)
    #it
  ]
}
#show heading.where(level: 2): it => {
  v(1.05em, weak: true)
  block(below: 0.55em, breakable: false)[
    #set text(size: 10.5pt, weight: "bold", fill: black)
    #it
  ]
}
#show heading.where(level: 3): it => {
  v(0.8em, weak: true)
  block(below: 0.4em, breakable: false)[
    #set text(size: 10pt, weight: "bold", fill: luma(30))
    #it
  ]
}

// Clean frameless full-width figures with classic NeurIPS captions
#show figure.where(kind: image): it => {
  v(0.8em, weak: true)
  block(breakable: false, width: 100%)[
    #align(center)[
      #it.body
      #v(0.35em)
      #block(width: 98%)[
        #set text(size: 8.8pt, fill: luma(40))
        #set par(leading: 0.62em, justify: true)
        #text(weight: "bold", fill: black)[#it.supplement #context it.counter.display(it.numbering):] #h(0.2em) #it.caption.body
      ]
    ]
  ]
  v(0.9em, weak: true)
}

// Prevent tables from splitting mid-page; classic booktabs caption placement
#show figure.where(kind: table): it => {
  v(0.8em, weak: true)
  block(breakable: false, width: 100%)[
    #align(center)[
      #it.body
      #v(0.35em)
      #block(width: 98%)[
        #set text(size: 8.8pt, fill: luma(40))
        #set par(leading: 0.62em, justify: true)
        #text(weight: "bold", fill: black)[#it.supplement #context it.counter.display(it.numbering):] #h(0.2em) #it.caption.body
      ]
    ]
  ]
  v(0.9em, weak: true)
}

// Classic LaTeX booktabs table styling
#show table: set par(justify: false)
#show table: set text(size: 8.2pt)
#set table(
  stroke: (_, y) => (
    top: if y == 0 { 1.0pt + black } else if y == 1 { 0.55pt + black } else { 0pt },
    bottom: 1.0pt + black,
  ),
  inset: (x: 4.5pt, y: 4.2pt),
)

// ==================== Classic NeurIPS Title Block ====================
#line(length: 100%, stroke: 2.2pt + black)
#v(0.55em)
#align(center)[
  #text(size: 15.5pt, weight: "bold", fill: black)[
    LinearVGGT: Spectral-Guided Hybrid Linear Attention\
    for Scalable Multi-View 3D Reconstruction
  ]
]
#v(0.45em)
#line(length: 100%, stroke: 0.75pt + black)
#v(0.75em)

#align(center)[
  #text(size: 10pt, weight: "bold")[SUSTech AI206 (Fall 2026) — Track 2 Solo Project]\
  #v(0.15em)
  #text(size: 9.2pt, fill: luma(55))[
    Department of Computer Science and Engineering, Southern University of Science and Technology\
    Part A: Systematic Empirical Diagnosis & Part E: Architectural Acceleration
  ]
]

#v(1.1em)

// ==================== Classic Indented NeurIPS Abstract ====================
#align(center)[
  #text(size: 11pt, weight: "bold")[Abstract]
]
#v(0.25em)
#pad(x: 1.6em)[
  #set text(size: 9.4pt)
  #set par(leading: 0.66em, spacing: 0.8em, justify: true)
  Feed-forward 3D foundation models such as Visual Geometry Grounded Transformer (VGGT-1B) have reshaped multi-view pose and structure estimation by jointly predicting camera extrinsics, intrinsics, depth, and dense 3D point maps in a single forward pass. Yet deploying VGGT at long sequence horizons exposes a severe quadratic bottleneck: its 24 global self-attention layers scale as $O(N^2)$ in view count $N$. In Part A of this project, we systematically benchmark VGGT-1B against classical incremental Structure-from-Motion (COLMAP) across 7 evaluation configurations spanning TUM RGB-D and 7-Scenes, and profile VGGT-1B on an NVIDIA H20 GPU. While VGGT achieves 100% view registration where COLMAP collapses (0% on textureless surfaces; 31.3% under wide-baseline stride-60), global self-attention swells from 38.84% of runtime at $N=8$ to 88.26% at $N=200$ and 90.54% at $N=256$ (72.72 s, 29.98 GB VRAM), following the empirical latency law $T(N) approx 40.70 N + 1.212 N^2$ ms at $392 times 518$.

  To break this quadratic wall without retraining a 1.2B-parameter model from scratch, Part E conducts a 24-layer spectral and attention-entropy diagnosis of VGGT's global attention maps. We uncover a pronounced _three-phase geometric hierarchy_: early layers (`L00–L09`) and late layers (`L17–L23`) exhibit ultra-low effective rank (collapsing to `r90` = 1.0–3.3 in `L17–L23`), whereas a sharp mid-layer band (`L11–L15`, shoulders `L10, L16`) performs high-rank epipolar correspondence (`erank` up to 379.4, `r90` = 189.7, normalized entropy dropping to 0.545), and `L19` acts as a dedicated Frame-0 coordinate-anchor broadcaster (47.9% attention mass on Frame 0). Guided by this discovery, we introduce *LinearVGGT*, a spectral-guided hybrid architecture that replaces 16/24 global attention layers with a polarity-aware bidirectional linear attention core (*PolaFormer-Pure*, $O(N)$ complexity with FP32 KV accumulation) while preserving exact Softmax only on the 8 spectrally critical layers (`L10–L16, L19`). Adapted via a two-stage, fully unlabeled self-distillation pipeline (Attention Transfer + LoRA $r=24$) on strictly disjoint scenes, LinearVGGT achieves *2.25× end-to-end speedup* at $N=200$ (24.94 s vs. 56.10 s) while retaining *93.20% AUC\@30* (vs. 94.43% for VGGT-1B), and even *surpasses the VGGT-1B teacher* on `heads` (1.46 vs. 1.62 cm ATE, 89.41% vs. 89.23% AUC\@30) and dynamic `walking_xyz` (1.31 vs. 1.50 cm ATE, 90.29% vs. 88.77% AUC\@30). Controlled 5-layer placement ablations confirm that spectral layer selection is the decisive factor, outperforming Uniform-5 and Reverse-5 baselines by *+75.9% to +81.4% AUC\@30* at $N=200$.
]

#v(0.8em)

// ==================== Modular Sections ====================
#include "sec1_intro_related.typ"
#include "sec2_method.typ"
#include "sec3_exp_part_a.typ"
#include "sec4_exp_part_e.typ"
#include "sec5_conclusion_refs.typ"
