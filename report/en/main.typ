// LinearVGGT: Spectral-Guided Hybrid Linear Attention for Scalable Multi-View 3D Reconstruction
// SUSTech AI206 (Fall 2026) — Track 2: Multi-view Pose and Structure Estimation (Solo Project)

#let navy = rgb("#0F2A4A")
#let teal = rgb("#00796B")
#let slate = rgb("#334E68")
#let tint-bg = rgb("#F4F7FB")
#let tbl-head = rgb("#EAF0F6")
#let tbl-stripe = rgb("#FAFBFD")
#let tbl-hl = rgb("#E6F4F1")

#set document(
  title: "Spectral-Guided Hybrid Linear Attention for Scalable Multi-View 3D Reconstruction with VGGT",
  author: "SUSTech AI206 Track 2 Solo Project",
)

#set page(
  paper: "a4",
  margin: (top: 2.1cm, bottom: 2.1cm, left: 2.0cm, right: 2.0cm),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.2pt, fill: luma(110))
      #grid(
        columns: (1fr, auto),
        [SUSTech AI206 (Fall 2026) · Track 2: Multi-View Pose & Structure Estimation],
        [#text(fill: navy, weight: "semibold")[LinearVGGT Technical Report]],
      )
      #v(-5pt)
      #line(length: 100%, stroke: 0.45pt + rgb("#D0DCE8"))
    ]
  },
  footer: context [
    #line(length: 100%, stroke: 0.35pt + luma(220))
    #v(-5pt)
    #align(center)[
      #text(size: 8.5pt, fill: luma(110))[— #counter(page).display("1") —]
    ]
  ],
)

#set text(
  font: ("New Computer Modern", "Libertinus Serif", "DejaVu Serif"),
  size: 9.8pt,
  lang: "en",
  fill: luma(28),
)
#set par(justify: true, leading: 0.65em, spacing: 0.92em)
#set heading(numbering: "1.1")

#show heading.where(level: 1): it => {
  v(1.2em, weak: true)
  block(below: 0.65em, breakable: false)[
    #grid(
      columns: (auto, 1fr),
      align: (left + horizon, left + horizon),
      gutter: 5pt,
      box(width: 3pt, height: 11pt, fill: teal, radius: 1pt),
      text(size: 12.2pt, weight: "bold", fill: navy)[#it],
    )
    #v(-0.4em)
    #line(length: 100%, stroke: 0.65pt + rgb("#C5D5E6"))
  ]
}
#show heading.where(level: 2): it => {
  v(0.85em, weak: true)
  block(below: 0.45em, breakable: false)[
    #set text(size: 10.6pt, weight: "bold", fill: slate)
    #it
  ]
}
#show heading.where(level: 3): it => {
  v(0.55em, weak: true)
  block(below: 0.3em, breakable: false)[
    #set text(size: 9.8pt, weight: "bold", fill: luma(45))
    #it
  ]
}

// Editorial figure framing & caption styling
#show figure.where(kind: image): it => {
  v(0.35em)
  align(center)[
    #block(
      stroke: 0.5pt + luma(220),
      radius: 4pt,
      inset: 5pt,
      fill: white,
      it.body,
    )
    #v(0.25em)
    #block(width: 96%)[
      #set text(size: 8.5pt, fill: luma(65))
      #set par(leading: 0.55em, justify: true)
      #text(weight: "bold", fill: navy)[#it.supplement #context it.counter.display(it.numbering):] #h(0.2em) #it.caption.body
    ]
  ]
  v(0.45em)
}

#show figure.where(kind: table): it => {
  v(0.35em)
  align(center)[
    #it.body
    #v(0.25em)
    #block(width: 96%)[
      #set text(size: 8.5pt, fill: luma(65))
      #set par(leading: 0.55em, justify: true)
      #text(weight: "bold", fill: navy)[#it.supplement #context it.counter.display(it.numbering):] #h(0.2em) #it.caption.body
    ]
  ]
  v(0.45em)
}

#show raw.where(block: false): box.with(
  fill: rgb("#EEF2F6"),
  inset: (x: 3pt, y: 0pt),
  outset: (y: 1.8pt),
  radius: 2pt,
)

// Publication-grade booktabs table with header tint and subtle zebra striping
#show table: set par(justify: false)
#show table: set text(size: 8.4pt)
#set table(
  fill: (_, y) => if y == 0 { tbl-head } else if calc.odd(y) { white } else { tbl-stripe },
  stroke: (_, y) => (
    top: if y == 0 { 1.2pt + navy } else if y == 1 { 0.7pt + navy } else { 0pt },
    bottom: 0.45pt + rgb("#D5DFEA"),
  ),
  inset: (x: 5pt, y: 4.5pt),
)

// ==================== Top Accent Bar & Title Block ====================
#grid(
  columns: (72%, 28%),
  rect(width: 100%, height: 3pt, fill: navy),
  rect(width: 100%, height: 3pt, fill: teal),
)
#v(0.9em)

#align(center)[
  #text(size: 8.3pt, weight: "bold", fill: teal, tracking: 0.08em)[
    SUSTECH AI206 (FALL 2026) #h(0.5em) · #h(0.5em) TRACK 2: MULTI-VIEW POSE & STRUCTURE ESTIMATION
  ]
  #v(0.45em)
  #text(size: 16.8pt, weight: "bold", fill: navy)[
    LinearVGGT: Spectral-Guided Hybrid Linear Attention\
    for Scalable Multi-View 3D Reconstruction
  ]
  #v(0.5em)
  #text(size: 10pt, weight: "medium", fill: slate)[
    Solo Project Report — Part A Systematic Empirical Diagnosis & Part E Architectural Acceleration
  ]
  #v(0.25em)
  #text(size: 8.8pt, fill: luma(95))[
    Department of Computer Science and Engineering, Southern University of Science and Technology (SUSTech)
  ]
]

#v(0.7em)

// ==================== Abstract ====================
#block(
  width: 100%,
  fill: tint-bg,
  stroke: (left: 3pt + navy, rest: 0.4pt + rgb("#DCE5F0")),
  inset: (x: 12pt, y: 9.5pt),
  radius: (right: 4pt),
)[
  #text(weight: "bold", size: 9.6pt, fill: navy)[Abstract.] #h(0.3em)
  Feed-forward 3D foundation models such as Visual Geometry Grounded Transformer (VGGT-1B) have reshaped multi-view pose and structure estimation by jointly predicting camera extrinsics, intrinsics, depth, and dense 3D point maps in a single forward pass. Yet deploying VGGT at long sequence horizons exposes a severe quadratic bottleneck: its 24 global self-attention layers scale as $O(N^2)$ in view count $N$. In Part A of this project, we systematically benchmark VGGT-1B against classical incremental Structure-from-Motion (COLMAP) across 7 evaluation configurations spanning TUM RGB-D and 7-Scenes, and profile VGGT-1B on an NVIDIA H20 GPU. While VGGT achieves 100% view registration where COLMAP collapses (0% on textureless surfaces; 31.3% under wide-baseline stride-60), global self-attention swells from 38.84% of runtime at $N=8$ to 88.26% at $N=200$ and 90.54% at $N=256$ (72.72 s, 29.98 GB VRAM), following the empirical latency law $T(N) approx 40.70 N + 1.212 N^2$ ms at $392 times 518$.

  To break this quadratic wall without retraining a 1.2B-parameter model from scratch, Part E conducts a 24-layer spectral and attention-entropy diagnosis of VGGT's global attention maps. We uncover a pronounced _three-phase geometric hierarchy_: early layers (`L00–L09`) and late layers (`L17–L23`) exhibit ultra-low effective rank (collapsing to `r90` = 1.0–3.3 in `L17–L23`), whereas a sharp mid-layer band (`L11–L15`, shoulders `L10, L16`) performs high-rank epipolar correspondence (`erank` up to 379.4, `r90` = 189.7, normalized entropy dropping to 0.545), and `L19` acts as a dedicated Frame-0 coordinate-anchor broadcaster (47.9% attention mass on Frame 0). Guided by this discovery, we introduce *LinearVGGT*, a spectral-guided hybrid architecture that replaces 16/24 global attention layers with a polarity-aware bidirectional linear attention core (*PolaFormer-Pure*, $O(N)$ complexity with FP32 KV accumulation) while preserving exact Softmax only on the 8 spectrally critical layers (`L10–L16, L19`). Adapted via a two-stage, fully unlabeled self-distillation pipeline (Attention Transfer + LoRA $r=24$) on strictly disjoint scenes, LinearVGGT achieves *2.25× end-to-end speedup* at $N=200$ (24.94 s vs. 56.10 s) while retaining *93.20% AUC\@30* (vs. 94.43% for VGGT-1B), and even *surpasses the VGGT-1B teacher* on `heads` (1.46 vs. 1.62 cm ATE, 89.41% vs. 89.23% AUC\@30) and dynamic `walking_xyz` (1.31 vs. 1.50 cm ATE, 90.29% vs. 88.77% AUC\@30). Controlled 5-layer placement ablations confirm that spectral layer selection is the decisive factor, outperforming Uniform-5 and Reverse-5 baselines by *+75.9% to +81.4% AUC\@30* at $N=200$.
]

#v(0.45em)

// ==================== Key Highlights KPI Strip ====================
#let kpi(val, title, sub, accent) = block(
  width: 100%,
  fill: white,
  stroke: (top: 2pt + accent, rest: 0.45pt + rgb("#DCE5F0")),
  radius: 3pt,
  inset: (x: 6pt, y: 6pt),
)[
  #set par(justify: false, leading: 0.45em)
  #align(center)[
    #text(size: 13pt, weight: "bold", fill: accent)[#val]\
    #text(size: 8.1pt, weight: "bold", fill: navy)[#title]\
    #text(size: 7.3pt, fill: luma(100))[#sub]
  ]
]

#grid(
  columns: (1fr, 1fr, 1fr, 1fr),
  gutter: 7pt,
  kpi("2.25×", "End-to-End Speedup", "56.10s → 24.94s (N=200)", rgb("#C2185B")),
  kpi("93.20%", "Zero-Shot AUC@30", "vs. 94.43% VGGT-1B (-1.2 pp)", teal),
  kpi("+75.9%", "Spectral vs. Uniform", "Same 5-layer budget (N=200)", navy),
  kpi("97.6K", "Linear Core Params", "PolaFormer-Pure (0.01%)", slate),
)

#v(0.5em)

// ==================== Modular Sections ====================
#include "sec1_intro_related.typ"
#include "sec2_method.typ"
#include "sec3_exp_part_a.typ"
#include "sec4_exp_part_e.typ"
#include "sec5_conclusion_refs.typ"
