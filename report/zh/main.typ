// LinearVGGT 中文项目报告主文件 — 纯正 NeurIPS/ICLR 顶会学术排版风格
#set document(
  title: "频谱引导的混合线性化 VGGT：多视角三维重建的评测剖析与次二次加速",
  author: "SUSTech AI206 Track 2 个人独立项目",
)

// 经典 NeurIPS 宽页边距（左右 2.65cm，舒适行宽与充分留白）
#set page(
  paper: "a4",
  margin: (top: 2.5cm, bottom: 2.5cm, left: 2.65cm, right: 2.65cm),
  numbering: "1",
  number-align: center,
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.3pt, fill: luma(110))
      #grid(
        columns: (1fr, auto),
        [SUSTech AI206（2026 秋季）· Track 2 课程项目报告],
        [LinearVGGT：频谱引导混合线性化加速],
      )
      #v(-4pt)
      #line(length: 100%, stroke: 0.4pt + luma(180))
    ]
  },
)

#set text(
  font: ("Noto Sans CJK SC", "DejaVu Sans"),
  size: 9.8pt,
  lang: "zh",
  region: "cn",
  fill: luma(18),
)

// 舒适的中文顶会行距与段间距（消除发密感）
#set par(
  justify: true,
  leading: 0.85em,
  spacing: 1.05em,
  first-line-indent: 0em,
)
#set list(spacing: 0.75em, indent: 0.8em)
#set enum(spacing: 0.75em, indent: 0.8em)

#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  v(1.45em, weak: true)
  block(below: 0.75em, breakable: false)[
    #set text(size: 12.2pt, weight: "bold", fill: black)
    #it
  ]
}
#show heading.where(level: 2): it => {
  v(1.05em, weak: true)
  block(below: 0.55em, breakable: false)[
    #set text(size: 10.6pt, weight: "bold", fill: black)
    #it
  ]
}
#show heading.where(level: 3): it => {
  v(0.8em, weak: true)
  block(below: 0.4em, breakable: false)[
    #set text(size: 9.8pt, weight: "bold", fill: luma(30))
    #it
  ]
}

// 经典 LaTeX booktabs 三线表，禁止跨页劈裂
#show table: set par(justify: false)
#show table: set text(size: 8.1pt)
#set table(
  align: (x, y) => if x == 0 { left + horizon } else { right + horizon },
  inset: (x: 4.5pt, y: 4.4pt),
  stroke: (_, y) => (
    top: if y == 0 { 1.0pt + black } else if y == 1 { 0.55pt + black } else { 0pt },
    bottom: 1.0pt + black,
    left: 0pt,
    right: 0pt,
  ),
)

// 顶会标准无外框全宽图表 + 经典加粗图注
#show figure.where(kind: image): it => {
  v(0.85em, weak: true)
  block(breakable: false, width: 100%)[
    #align(center)[
      #it.body
      #v(0.35em)
      #block(width: 98%)[
        #set text(size: 8.6pt, fill: luma(45))
        #set par(justify: true, leading: 0.68em)
        #text(weight: "bold", fill: black)[#it.supplement #context it.counter.display(it.numbering)：] #it.caption.body
      ]
    ]
  ]
  v(0.95em, weak: true)
}

#show figure.where(kind: table): it => {
  v(0.85em, weak: true)
  block(breakable: false, width: 100%)[
    #align(center)[
      #it.body
      #v(0.35em)
      #block(width: 98%)[
        #set text(size: 8.6pt, fill: luma(45))
        #set par(justify: true, leading: 0.68em)
        #text(weight: "bold", fill: black)[#it.supplement #context it.counter.display(it.numbering)：] #it.caption.body
      ]
    ]
  ]
  v(0.95em, weak: true)
}

// ==================== 经典 NeurIPS 双横线标题区 ====================
#line(length: 100%, stroke: 2.2pt + black)
#v(0.55em)
#align(center)[
  #text(size: 15.5pt, weight: "bold", fill: black)[
    频谱引导的混合线性化 VGGT：\
    多视角三维重建的系统评测与次二次加速
  ]
  #v(0.3em)
  #text(size: 9.6pt, fill: luma(65))[
    Spectral-Guided Hybrid Linearization of VGGT for Scalable Multi-View 3D Reconstruction
  ]
]
#v(0.45em)
#line(length: 100%, stroke: 0.75pt + black)
#v(0.75em)

#align(center)[
  #text(size: 9.8pt, weight: "bold")[南方科技大学 · AI206 计算机视觉课程项目报告（2026 秋季）]\
  #v(0.18em)
  #text(size: 9pt, fill: luma(60))[
    研究方向：Track 2（多视角位姿与三维结构估计） · 个人独立项目 · 硬件平台：NVIDIA H20 (95 GB)
  ]
]

#v(1.1em)

// ==================== 经典居中缩进纯白摘要 ====================
#align(center)[
  #text(size: 11pt, weight: "bold")[摘要]
]
#v(0.25em)
#pad(x: 1.5em)[
  #set text(size: 9.2pt)
  #set par(leading: 0.78em, spacing: 0.85em, justify: true)
  以视觉几何基础变换器（VGGT-1B）为代表的前馈三维基础模型，将多视角相机位姿估计与稠密三维几何重建统一至单次端到端前向推理中，显著克服了传统增量式运动恢复结构（SfM）在弱纹理、稀疏视角和动态遮挡下的配准崩溃问题。然而，VGGT-1B 内部 24 层全局跨视角自注意力（Global Attention）具有随视图数量 $N$ 呈二次增长的计算复杂度 $O(N^2)$，在长序列输入下迅速演变为系统性能瓶颈。

  本文围绕“系统评测剖析（Part A）”与“频谱引导混合线性化加速（Part E）”两条主线展开系统研究。在 Part A 中，我们在 TUM RGB-D 与 7-Scenes 共 7 组代表性基准配置上对经典 COLMAP 与 VGGT-1B 进行了严格的 Sim(3) 对齐评测，并在 NVIDIA H20 上实测拟合出推理延迟二次律 $T(N) = 40.70 N + 1.212 N^2$ ms，定量揭示全局注意力占比在 $N=256$ 时高达 90.54%（总耗时 72.72 s）。在 Part E 中，我们首次对 VGGT-1B 全部 24 层全局注意力矩阵实施奇异值分解（SVD）与香农熵频谱诊断，发现其并非均匀高秩，而是集中呈现“中层高秩几何瓶颈”（L10–L16，尤以 L14 有效秩 eRank = 379.36、熵 = 0.5449 为峰）与“深层首帧锚定枢纽”（L19，Frame-0 质量达 0.4793），而其余浅层与末层均为极低秩（$r_(90) approx 1$–$2$）。基于此发现，我们提出 *LinearVGGT* 混合线性化框架：仅在频谱关键层保留 Softmax 注意力，将其余 16–19 层替换为带 FP32 状态累加的双向线性注意力（系统对比 ELU+1、PolaFormer-Pure 与 Hedgehog），并在严格满足场景隔离（R2）的无标注 RGB 语料上完成“逐层注意力迁移（Stage 1）+ 端到端 LoRA 自蒸馏（Stage 2）”。零样本三维评测表明：旗舰模型 `PolaFormer + Spectral-8` 在 `heads`（ATE 1.46 cm vs. 1.62 cm）和 `walking_xyz`（ATE 1.31 cm vs. 1.50 cm）上反超全量教师；在 $N=200$ 长序列上取得 93.20% AUC\@30（仅较教师低 1.23 pp），并将端到端推理耗时由 56.10 s 压缩至 24.94 s（2.25× 加速）。控制变量消融进一步证明，相同预算下频谱选层（`Spectral-5`）较均匀选层（`Uniform-5`）与逆向选层（`Reverse-5`）在 $N=200$ 上带来 +75.93 pp 与 +81.37 pp 的 AUC\@30 跃升，证实了频谱几何诊断的决定性作用。

  #v(0.25em)
  *关键词：*多视角三维重建；VGGT；线性注意力；奇异值频谱分析；无标注自蒸馏；位姿估计
]

#v(0.8em)

#include "sec1_intro_related.typ"
#include "sec2_method.typ"
#include "sec3_exp_part_a.typ"
#include "sec4_exp_part_e.typ"
#include "sec5_conclusion_refs.typ"
