#!/usr/bin/env python3
"""Build the 19-slide LinearVGGT Defense Deck in Nathan Lambert / Trillium Labs Editorial Style
with Lecture-Hall Scale Typography, Pedagogical First-Principles Math, and Genuine LaTeX Vector SVG.

Deck Structure (19 Slides):
  1/19  Cover
  2/19  Intro: 14.54x Speedup & 8-Benchmark Quality Parity
  3/19  Part 1 Divider: Spectral Discovery & Pipeline
  4/19  [NEW] Spectral Metrics: Concrete Diffuse vs. Sparse Attention Matrices + Big eRank & H Formulas
  5/19  384-Head Spectral Profile (Cleaner, Bigger Heatmap + Concise Legend)
  6/19  Controlled Spectral Layer-Selection Ablation (Hedgehog + PolaFormer)
  7/19  Three-Stage Unlabeled Distillation Overview (0.79% params)
  8/19  Part 2 Divider: Closed-Form Bidirectional Delta
  9/19  What is Linear Attention? (Explicit Softmax Taylor Kernel + Every Matrix Shape Labeled)
 10/19  Delta Rule: KDA (Kimi Linear) & Gated DeltaNet via TTT (Full-Width Huge Equations, No Empty Boxes)
 11/19  [SPLIT A] Unordered 3D Views: Global Least-Squares Objective (No Weight Decay Yet)
 12/19  [SPLIT B] Our Closed-Form Solve vs. LLM Delta Rule: Highlighting the Inverse Gram Difference
 13/19  [PURE CALC] 100x White-Wall 2x101 Explicit Matrix Calculation (v=1 vs v=2) + K^T K = I Insight
 14/19  [PLAIN] Complete Bi-Delta Objective: Why 1/L, Why beta_i + Lambda, Why Mean Centering
 15/19  Controlled Linear Operator Ablation (Stage-1 Rel-MSE -7.72x + Downstream 3D CD -36.8%)
 16/19  Part 3 Divider: Block-Sparse Routing & Results
 17/19  2D-Hilbert Block-Sparse Routing with Dual Scoring
 18/19  Amdahl Breakdown @ N=1,000 & All 8 Zero-Shot Benchmarks
 19/19  Honest Residual Boundaries & Closing
"""
from __future__ import annotations

import base64
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FONT_DIR = REPO / "report" / "fonts"
RANK_JSON = REPO / "outputs" / "rank_analysis" / "rank_analysis.json"
SCALE_JSON = REPO / "outputs" / "eval_v3" / "scaling_a800_n32_to_1000.json"
OUT_HTML = REPO / "report" / "LinearVGGT_Defense_Slides.html"
OUT_PDF = REPO / "report" / "LinearVGGT_Defense_Slides.pdf"

BOX_3D_IMG = REPO / "report" / "figures" / "box_envelope_3d.png"
PART_A_PCD_IMG = REPO / "report" / "figures" / "part_a_pcd_slide.png"
TOTAL_SLIDES = 24

# ─── Trillium Plum Research Palette + Semantic Lecture Accents ───
INK = "#202024"
BODY = "#2D2D34"
MID = "#52525C"
MUTE = "#73737E"
ARROW = "#9494A0"
RULE = "#DFDDE5"
GRID = "#ECEBF0"
PLUM = "#5E3A6E"
PLUM_DARK = "#452554"
PLUM_MED = "#7A528C"
LAVENDER = "#EAE2F0"
LAV_SOFT = "#F5F0F8"
LAV_BORDER = "#D5C6E0"
MUTED_INK = "#5C5A68"      # Calm slate contrast (no red!)
MIST = "#F6F5F9"           # Whisper cool-mist surface
SLATE_BORDER = "#C8C5D4"   # Clean slate border
PLUM_HI = "#4A255E"        # Deep Trillium plum highlight (no green!)
LAV_TINT = "#F7F3FA"       # Soft lavender tint
SLATE = "#9294A0"


# ══════════════════════════════════════════════════════════════════════════════
# GENUINE LaTeX -> PURE VECTOR SVG MATH COMPILER (SINGLE BATCH PASS)
# ══════════════════════════════════════════════════════════════════════════════
class TexMathBank:
    def __init__(self, formulas: dict[str, str]) -> None:
        self.items: dict[str, tuple[float, float, str, str]] = {}
        keys = list(formulas.keys())
        with tempfile.TemporaryDirectory(prefix="trillium_tex_") as td:
            tdir = Path(td)
            pages = "\n".join(
                f"\\begin{{myeq}}\\hbox{{$\\displaystyle {formulas[k]}$}}\\end{{myeq}}"
                for k in keys
            )
            tex = r"""\documentclass[preview,multi=myeq,border=0.6pt]{standalone}
\usepackage{amsmath,amssymb,mathtools,bm,xcolor}
\definecolor{ink}{HTML}{202024}
\definecolor{mid}{HTML}{52525C}
\definecolor{mute}{HTML}{73737E}
\definecolor{plum}{HTML}{5E3A6E}
\definecolor{plumdark}{HTML}{452554}
\definecolor{crimson}{HTML}{6E6B7A}
\definecolor{teal}{HTML}{4A255E}
\definecolor{whitec}{HTML}{FFFFFF}
\begin{document}
""" + pages + "\n\\end{document}\n"
            (tdir / "eqs.tex").write_text(tex, encoding="utf-8")
            subprocess.run(
                ["latex", "-interaction=nonstopmode", "-halt-on-error", "eqs.tex"],
                cwd=tdir, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                ["dvisvgm", "--no-fonts", "--exact-bbox", "--page=1-", "eqs.dvi", "-o", "eq-%p.svg"],
                cwd=tdir, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            svg_files = sorted(tdir.glob("eq-*.svg"), key=lambda p: int(p.stem.split("-")[1]))
            assert len(svg_files) == len(keys), f"Expected {len(keys)} SVGs, got {len(svg_files)}"
            for idx, (k, sf) in enumerate(zip(keys, svg_files), 1):
                raw = sf.read_text(encoding="utf-8")
                m_vb = re.search(r"viewBox='([^']+)'", raw)
                assert m_vb, f"No viewBox for {k}"
                vb = m_vb.group(1)
                parts = [float(v) for v in vb.split()]
                w, h = parts[2], parts[3]
                inner = raw[raw.index(">", raw.index("<svg")) + 1 : raw.rindex("</svg>")]
                pref = f"tm{idx}_"
                inner = re.sub(r"id='([^']+)'", rf"id='{pref}\1'", inner)
                inner = re.sub(r"(?:xlink:)?href='#([^']+)'", rf"href='#{pref}\1'", inner)
                self.items[k] = (w, h, vb, inner)

    def size(self, key: str, scale: float) -> tuple[float, float]:
        w, h, _, _ = self.items[key]
        return w * scale, h * scale

    def place(
        self, key: str, x: float, y: float, scale: float = 2.4,
        align: str = "left", valign: str = "mid", max_w: float | None = None,
    ) -> str:
        w, h, vb, inner = self.items[key]
        eff_scale = scale
        if max_w is not None and w * eff_scale > max_w:
            eff_scale = max_w / w
        sw, sh = w * eff_scale, h * eff_scale
        ox = x if align == "left" else (x - sw / 2.0 if align == "center" else x - sw)
        oy = y if valign == "top" else (y - sh / 2.0 if valign == "mid" else y - sh)
        return (
            f'<svg x="{ox:.2f}" y="{oy:.2f}" width="{sw:.2f}" height="{sh:.2f}" '
            f'viewBox="{vb}" overflow="visible">{inner}</svg>'
        )


TEX_FORMULAS: dict[str, str] = {
    # Slide 4: Spectral Metrics (HUGE!)
    "s04_erank_big": r"\color{ink}\mathrm{eRank}(A) \;=\; \exp\!\Bigl(-\sum_{k} p_k \ln p_k\Bigr),\qquad p_k = \frac{\sigma_k}{\sum_j \sigma_j}",
    "s04_ent_big": r"\color{ink}H(A) \;=\; -\frac{1}{\ln L}\sum_{j=1}^{L} A_{ij}\ln A_{ij},\qquad \textcolor{plum}{\mathrm{Sparsity} = 1 - H}",

    # Slide 9: What is Linear Attention? (Explicit Softmax Taylor Kernel + Associativity + Additive RNN)
    "s09_taylor": r"\color{ink}\exp\!\bigl(\bm{q}^\top \bm{k}\bigr) \;=\; \sum_{m=0}^{\infty}\frac{(\bm{q}^\top \bm{k})^m}{m!} \;=\; \bigl\langle \psi(\bm{q}),\,\psi(\bm{k})\bigr\rangle_{\infty} \;\approx\; \textcolor{plum}{\phi(\bm{q})^\top \phi(\bm{k})}",
    "s09_psi": r"\color{mid}\psi(\bm{x}) \;=\; \Bigl[\,1,\;\bm{x},\;\tfrac{1}{\sqrt{2!}}\,\bm{x}^{\otimes 2},\;\tfrac{1}{\sqrt{3!}}\,\bm{x}^{\otimes 3},\;\dots\,\Bigr] \;\;\xrightarrow{\;\text{truncate / learn}\;}\;\; \textcolor{plum}{\phi(\bm{x}) \in \mathbb{R}^{D}}",
    "s09_assoc": r"\color{ink}\bigl(\Phi(Q)\,\Phi(K)^\top\bigr)V \;\longrightarrow\; \textcolor{plum}{\Phi(Q)\bigl(\Phi(K)^\top V\bigr)}",
    "s09_Q": r"\color{ink}Q",
    "s09_KT": r"\color{ink}K^\top",
    "s09_V": r"\color{ink}V",
    "s09_pQ": r"\color{ink}\Phi(Q)",
    "s09_pKT": r"\color{ink}\Phi(K)^\top",
    "s09_Swhite": r"\color{whitec}S",
    "s09_rnn": r"\color{ink}S_t \;=\; S_{t-1} \;+\; \textcolor{plum}{\phi(\bm{k}_t)\,\bm{v}_t^\top} \qquad\Longleftrightarrow\qquad S \;=\; \sum_{i=1}^{N}\phi(\bm{k}_i)\,\bm{v}_i^\top",

    # Slide 10: Delta Rule (KDA / Gated DeltaNet via TTT — HUGE Full-Width Derivation)
    "s10_ttt_obj": r"\color{ink}\min_{S}\;\mathcal{L}_t(S) \;=\; \frac{1}{2}\bigl\| S^\top \phi(\bm{k}_t) - \bm{v}_t \bigr\|_2^2",
    "s10_ttt_sgd": r"\color{ink}S_t \;=\; S_{t-1} - \eta\,\nabla_S \mathcal{L}_t(S_{t-1}) \;=\; S_{t-1} \;-\; \eta\,\Bigl(\,\underbrace{\textcolor{crimson}{S_{t-1}^\top \phi_t}}_{\text{Read old}} \;-\; \underbrace{\textcolor{teal}{\bm{v}_t}}_{\text{Target}}\,\Bigr)\,\phi_t^\top",
    "s10_ttt_hh": r"\color{plum}S_t \;=\; S_{t-1}\bigl(I - \eta\,\phi_t\phi_t^\top\bigr) \;+\; \eta\,\phi_t\bm{v}_t^\top",
    "s10_add_short": r"\color{mid}S_t = S_{t-1} + \phi_t \bm{v}_t^\top",
    "s10_delta_short": r"\color{plum}S_t = S_{t-1} - \eta\bigl(S_{t-1}^\top\phi_t - \bm{v}_t\bigr)\phi_t^\top",

    # Slide 11: Split A — Global Unordered Least-Squares Objective (NO Weight Decay Yet!)
    "s11_global_obj": r"\color{ink}\min_{S \in \mathbb{R}^{D \times d}}\;\mathcal{L}_{\mathrm{global}}(S) \;=\; \frac{1}{2}\sum_{i=1}^{L}\bigl\| S^\top \phi(\bm{k}_i) - \bm{v}_i \bigr\|_2^2 \;=\; \frac{1}{2}\bigl\| \Phi(K)\,S - V \bigr\|_F^2",
    "s11_normal": r"\color{ink}\nabla_S \mathcal{L}_{\mathrm{global}}(S) = \Phi(K)^\top\!\bigl(\Phi(K)S - V\bigr) = 0 \;\;\Longrightarrow\;\; \textcolor{plum}{\Phi(K)^\top \Phi(K)}\,S^* \;=\; \Phi(K)^\top V",

    # Slide 12: Split B — Closed-Form Global Solve vs. LLM Delta Rule (NO Weight Decay Yet!)
    "s12_ours_lhs": r"\color{ink}S^*_{\mathrm{ours}} \;=",
    "s12_ours_gram": r"\color{plum}\bigl(\Phi^\top \Phi\bigr)^{-1}",
    "s12_ours_rhs": r"\color{ink}\Phi^\top V",
    "s12_llm_add": r"\color{mid}S_{\mathrm{add}} \;=",
    "s12_llm_eye": r"\color{crimson}I",
    "s12_llm_rhs": r"\color{mid}\Phi^\top V",
    "s12_llm_rec": r"\color{mid}S_t \;=\; S_{t-1}\bigl(I - \eta\,\phi_t\phi_t^\top\bigr) + \eta\,\phi_t\bm{v}_t^\top",
    "s12_orth": r"\color{plum}\Phi^\top \Phi = I",

    # Slide 13: 100x White-Wall Pure Calculation (Query White Wall -> 102 vs 1!)
    "s13_kt": r"\color{ink}K^\top = \begin{bmatrix} \overbracket[1.1pt][4.5pt]{1 \;\; 1 \;\; \cdots \;\; 1}^{\text{100 white-wall tokens}} & \textcolor{plum}{1} \\ 0 \;\; 0 \;\; \cdots \;\; 0 & \textcolor{plum}{1} \end{bmatrix}_{2 \times 101}",
    "s13_v": r"\color{ink}V = \begin{bmatrix} 1 \\ \vdots \\ \textcolor{plum}{2} \end{bmatrix}_{101 \times 1}",
    "s13_q": r"\color{ink}\bm{q}_w = \begin{bmatrix} 1 \\ 0 \end{bmatrix}\;(\text{target }\textcolor{teal}{1}),\quad \bm{q}_f = \begin{bmatrix} 1 \\ 1 \end{bmatrix}\;(\text{target }\textcolor{teal}{2})",
    "s13_ktv": r"\color{ink}K^\top V = 100\begin{bmatrix} 1 \\ 0 \end{bmatrix}(1) + \begin{bmatrix} 1 \\ 1 \end{bmatrix}(2) = \begin{bmatrix} 102 \\ 2 \end{bmatrix}",
    "s13_gram": r"\color{ink}K^\top K = \begin{bmatrix} 101 & 1 \\ 1 & 1 \end{bmatrix} \;\Longrightarrow\; \textcolor{plum}{\bigl(K^\top K\bigr)^{-1} = \frac{1}{100}\begin{bmatrix} 1 & -1 \\ -1 & 101 \end{bmatrix}}",
    "s13_no_gram": r"\color{ink}\bm{q}_w^\top S_{\mathrm{add}} = [1,\,0]\begin{bmatrix} 102 \\ 2 \end{bmatrix} = \textcolor{crimson}{\mathbf{102}} \neq 1 \quad\bigl(\text{fg: } \bm{q}_f^\top S_{\mathrm{add}} = \textcolor{crimson}{\mathbf{104}} \neq 2\bigr)",
    "s13_with_gram": r"\color{ink}S^* = \frac{1}{100}\begin{bmatrix} 1 & -1 \\ -1 & 101 \end{bmatrix}\begin{bmatrix} 102 \\ 2 \end{bmatrix} = \begin{bmatrix} 1 \\ 1 \end{bmatrix} \;\Longrightarrow\; \bm{q}_w^\top S^* = \textcolor{teal}{\mathbf{1}},\;\; \bm{q}_f^\top S^* = \textcolor{teal}{\mathbf{2}}",
    "s13_orth_eq": r"\color{plum}K^\top K = I",

    # Slide 14: Complete Bi-Delta Objective (Exact 1/L expansion, Weight Decay, Bias/Residual Centering)
    "s14_p_min": r"\color{ink}\min_{S}",
    "s14_p_invL": r"\color{ink}\frac{1}{L}",
    "s14_p_sum": r"\color{ink}\sum_{i=1}^{L}",
    "s14_p_beta": r"\color{plum}\beta_i",
    "s14_p_phi": r"\color{ink}\bigl\|\,\Phi(K_i)^\top S \,-",
    "s14_p_vc": r"\color{teal}\bigl(V_i - \bar{\bm{v}}_\beta\bigr)",
    "s14_p_plus": r"\color{ink}\bigr\|_2^2 \;+\; \bigl\|",
    "s14_p_lam": r"\color{plum}\Lambda_h(L)^{1/2}",
    "s14_p_end": r"\color{ink}S\,\bigr\|_F^2",
    "s14_f1_bad": r"\color{mid}\text{No }\tfrac{1}{L}:\;\bigl(\Phi^\top\Phi + \Lambda\bigr)^{-1}\!\Phi^\top V = \Bigl(\tfrac{1}{L}\Phi^\top\Phi + \textcolor{crimson}{\tfrac{1}{L}\Lambda}\Bigr)^{-1}\!\Bigl(\tfrac{1}{L}\Phi^\top V\Bigr)",
    "s14_f1_good": r"\color{ink}\text{With }\tfrac{1}{L}:\;\Bigl(\tfrac{1}{L}\Phi^\top\Phi + \textcolor{teal}{\Lambda}\Bigr)^{-1}\!\Bigl(\tfrac{1}{L}\Phi^\top V\Bigr)",
    "s14_f2_a": r"\color{plum}\beta_i = \mathrm{softplus}(\bm{x}_i W_\beta)\,/\,\bar{\beta}",
    "s14_f2_b": r"\color{plum}+\;\bigl\|\Lambda_h(L)^{1/2} S\bigr\|_F^2\;\;\text{(TTT weight decay)}",
    "s14_f3": r"\color{teal}\hat{V} = \underbrace{\bar{\bm{v}}_\beta}_{\text{free bias}} + \underbrace{\Phi(Q)\,S^*}_{\text{residual } V - \bar{\bm{v}}_\beta}",
    "s14_sol_S": r"\color{ink}S^* = \Bigl(\tfrac{1}{L}\Phi^\top B\Phi + \Lambda_h(L)\Bigr)^{-1}\Bigl(\tfrac{1}{L}\Phi^\top B(V - \bar{\bm{v}}_\beta)\Bigr)",
    "s14_sol_O": r"\color{plum}O = \bar{\bm{v}}_\beta + \Phi(Q)S^*",

    # Slide 17: Block Sparse Dual Scoring
    "s17_scA": r"\color{ink}\max_{r}\;\bigl(\tilde{\bm{q}}_{b_m}^{(r)\top}\tilde{\bm{k}}_{b_n}^{(r)}\bigr)",
    "s17_scA_sub": r"\color{mid}d_{\mathrm{idx}} = 32 \;\cdot\; 16\text{ independent heads}",
    "s17_scB": r"\color{plum}\bigl[\mathrm{ReLU}(\bm{q}),\,\mathrm{ReLU}(-\bm{q})\bigr]\bigl[\bm{k}_{\max},\,-\bm{k}_{\min}\bigr]^\top",
    "s17_tail": r"\color{plum}(\bar{\bm{k}}_b^{\mathrm{cmp}},\,\bar{\bm{v}}_b^{\mathrm{cmp}})\;\cdot\;\tfrac{1}{64}",

    # Slide 18: Box-Envelope Upper Bound of Block-Max (Pure Monochrome Charcoal + Plum!)
    "s18_chain": r"\color{mid}\bm{q}^\top \bar{\bm{k}}_b \;\;\ll\;\; \textcolor{ink}{\max_{j \in b}\,\bm{q}^\top \bm{k}_j} \;\;\le\;\; \textcolor{plum}{\mathrm{Box}(\bm{q}, b)}",
    "s18_step1": r"\color{ink}\max_{j \in b}\;\bm{q}^\top \bm{k}_j \;\le\; \sum_{c=1}^{d}\max\bigl(q_c k_{\max,c},\; q_c k_{\min,c}\bigr)",
    "s18_step2": r"\color{plum}=\; \bigl[\mathrm{ReLU}(\bm{q}),\;\mathrm{ReLU}(-\bm{q})\bigr]\bigl[\bm{k}_{\max},\;-\bm{k}_{\min}\bigr]^\top",
    "s18_q": r"\color{plum}\bm{q}",
    "s18_kstar": r"\color{plum}\bm{k}^*",
    "s18_kmean": r"\color{mid}\bar{\bm{k}}_b",
    "s18_kbox": r"\color{plumdark}\bm{k}_{\mathrm{box}}",
}

TX = TexMathBank(TEX_FORMULAS)


def load_embedded_fonts_css() -> str:
    s4_reg = base64.b64encode((FONT_DIR / "source-serif-4-normal.woff2").read_bytes()).decode("ascii")
    s4_itl = base64.b64encode((FONT_DIR / "source-serif-4-italic.woff2").read_bytes()).decode("ascii")
    inter = base64.b64encode((FONT_DIR / "inter-var-latin.woff2").read_bytes()).decode("ascii")
    return f"""
@font-face {{
  font-family: 'Source Serif 4';
  font-style: normal;
  font-weight: 300 700;
  font-display: block;
  src: url('data:font/woff2;base64,{s4_reg}') format('woff2');
}}
@font-face {{
  font-family: 'Source Serif 4';
  font-style: italic;
  font-weight: 300 600;
  font-display: block;
  src: url('data:font/woff2;base64,{s4_itl}') format('woff2');
}}
@font-face {{
  font-family: 'Inter';
  font-style: normal;
  font-weight: 100 900;
  font-display: block;
  src: url('data:font/woff2;base64,{inter}') format('woff2');
}}
"""


# ─── Load Real Measured Data ───
sc_data = json.loads(SCALE_JSON.read_text(encoding="utf-8"))
NS = [32, 100, 200, 300, 400, 600, 800, 1000]
VGGT_S = [sc_data["vggt_1b_dense"][str(n)]["sec"] for n in NS]
OURS_K400 = [sc_data["mesa256_msa2_k400_tritonv4_chunkq"][str(n)]["sec"] for n in NS]

rd_data = json.loads(RANK_JSON.read_text(encoding="utf-8"))
scenes_rd = rd_data["scenes"]
ERANK = [
    [sum(s["layers"][l]["erank_per_head"][h] for s in scenes_rd) / len(scenes_rd) for h in range(16)]
    for l in range(24)
]
ENT = [
    [sum(s["layers"][l]["entropy_per_head"][h] for s in scenes_rd) / len(scenes_rd) for h in range(16)]
    for l in range(24)
]


def _lerp_hex(c0: str, c1: str, t: float) -> str:
    r0, g0, b0 = int(c0[1:3], 16), int(c0[3:5], 16), int(c0[5:7], 16)
    r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
    return f"#{int(r0+(r1-r0)*t):02x}{int(g0+(g1-g0)*t):02x}{int(b0+(b1-b0)*t):02x}"


def cmap_plum(t: float) -> str:
    stops = [
        (0.00, "#FAF8FB"),
        (0.18, "#EDE2F2"),
        (0.42, "#CEADD9"),
        (0.70, "#8A4F9E"),
        (1.00, "#3D1852"),
    ]
    t = max(0.0, min(1.0, t))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            return _lerp_hex(c0, c1, (t - t0) / max(1e-9, t1 - t0))
    return stops[-1][1]


# ══════════════════════════════════════════════════════════════════════════════
# TRILLIUM LABS / LAMBERT CHROME HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def brand_mark_svg(size: int = 34) -> str:
    return f"""
    <svg width="{size}" height="{size}" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">
      <path d="M20 4 C25.5 10.5 25.5 17.5 20 22 C14.5 17.5 14.5 10.5 20 4 Z" fill="#6F4C82"/>
      <path d="M20 22 C27.5 22.5 33 27 34.5 33.5 C28 35 22.5 30 20 22 Z" fill="#6F4C82"/>
      <path d="M20 22 C17.5 30 12 35 5.5 33.5 C7 27 12.5 22.5 20 22 Z" fill="#6F4C82"/>
      <line x1="20" y1="22" x2="20" y2="8.5" stroke="#FFFFFF" stroke-width="1.2" stroke-linecap="round"/>
      <line x1="20" y1="22" x2="30.5" y2="30.5" stroke="#FFFFFF" stroke-width="1.2" stroke-linecap="round"/>
      <line x1="20" y1="22" x2="9.5" y2="30.5" stroke="#FFFFFF" stroke-width="1.2" stroke-linecap="round"/>
      <circle cx="20" cy="22" r="2.0" fill="#FFFFFF"/>
    </svg>"""


def footer_html(idx: int, cite: str = "", show_mark: bool = True) -> str:
    mark = f'<div class="corner-mark">{brand_mark_svg(32)}</div>' if show_mark else ""
    cite_html = f'<span class="cite-inline">{cite}</span><span class="cite-sep">·</span>' if cite else ""
    return f"""
    {mark}
    <div class="corner-num">
      {cite_html}<span>LinearVGGT {idx}/{TOTAL_SLIDES}</span>
    </div>"""


def divider_slide(idx: int, title: str, subtitle: str = "") -> str:
    sub_html = f'<p class="div-sub">{subtitle}</p>' if subtitle else ""
    return f"""
<section class="slide divider" data-slide="{idx}">
  <div class="div-center">
    <h1 class="div-title">{title}</h1>
    {sub_html}
  </div>
  {footer_html(idx)}
</section>"""


def content_slide(
    idx: int,
    title: str,
    body_html: str,
    eyebrow: str = "",
    lead_html: str = "",
    cite: str = "",
) -> str:
    eb = f'<div class="eyebrow">{eyebrow}</div>' if eyebrow else ""
    ld = f'<div class="lead">{lead_html}</div>' if lead_html else ""
    return f"""
<section class="slide" data-slide="{idx}">
  <div class="pad">
    {eb}
    <h2 class="s-title">{title}</h2>
    {ld}
    <div class="stage">
      {body_html}
    </div>
  </div>
  {footer_html(idx, cite=cite)}
</section>"""


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 02: INTRO LATENCY + 8-BENCHMARK PARITY
# ══════════════════════════════════════════════════════════════════════════════
def svg_02_motivation() -> str:
    """Slide 2: 3-panel Motivation Intro — (1) VGGT quality vs COLMAP, (2) O(N^2) Global Attn arch, (3) VGGT-only scaling wall."""
    W, H = 1504, 608
    p = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']

    # ── PANEL 1 (0 .. 468): Why VGGT? Quality & Robustness vs. COLMAP ──
    p.append(f'<text x="0" y="24" font-family="Inter,sans-serif" font-size="20" font-weight="800" fill="{INK}">1. Why VGGT? Robust 3D quality</text>')
    p.append(f'<text x="0" y="48" font-family="Inter,sans-serif" font-size="14.5" fill="{MID}">Outperforms classical COLMAP on hard 3D cases</text>')

    # Clean monochrome legend for Panel 1
    p.append(f'<rect x="0" y="68" width="14" height="14" rx="2" fill="#D5D2DC"/>')
    p.append(f'<text x="20" y="80" font-family="Inter,sans-serif" font-size="14" font-weight="600" fill="{MID}">COLMAP (SfM)</text>')
    p.append(f'<rect x="148" y="68" width="14" height="14" rx="2" fill="{PLUM}"/>')
    p.append(f'<text x="168" y="80" font-family="Inter,sans-serif" font-size="14" font-weight="700" fill="{PLUM}">VGGT-1B (Feed-Forward)</text>')

    # Sub-block A: Registration Rate (%) on hard cases (y=102..292)
    p.append(f'<text x="0" y="114" font-family="Inter,sans-serif" font-size="14.5" font-weight="800" fill="{PLUM_DARK}">View Registration Rate (% ↑)</text>')
    bx0, bw_max = 0, 356
    reg_items = [
        ("TUM No-Texture (Blank Wall)", 0.0, 100.0, "0% fail", "100%"),
        ("TUM Long Office (Wide Baseline)", 31.3, 100.0, "31.3%", "100%"),
    ]
    for i, (lbl, vc, vv, tc, tv) in enumerate(reg_items):
        yy = 132 + i * 82
        p.append(f'<text x="0" y="{yy+14}" font-family="Inter,sans-serif" font-size="14" font-weight="600" fill="{INK}">{lbl}</text>')
        wc = max(6.0, (vc / 100.0) * bw_max)
        wv = (vv / 100.0) * bw_max
        p.append(f'<rect x="{bx0}" y="{yy+24}" width="{wc:.1f}" height="20" rx="3" fill="#D5D2DC"/>')
        p.append(f'<text x="{bx0+wc+10:.1f}" y="{yy+39}" font-family="Inter,sans-serif" font-size="13.5" font-weight="700" fill="{MID}">{tc}</text>')
        p.append(f'<rect x="{bx0}" y="{yy+48}" width="{wv:.1f}" height="20" rx="3" fill="{PLUM}"/>')
        p.append(f'<text x="{bx0+wv+10:.1f}" y="{yy+63}" font-family="Inter,sans-serif" font-size="14" font-weight="800" fill="{PLUM}">{tv}</text>')

    # Sub-block B: Reconstruction & Pose Error comparison (y=314..512)
    p.append(f'<line x1="0" y1="306" x2="462" y2="306" stroke="{RULE}" stroke-width="1.2"/>')
    p.append(f'<text x="0" y="334" font-family="Inter,sans-serif" font-size="14.5" font-weight="800" fill="{PLUM_DARK}">3D Geometry &amp; Pose Error (↓ lower is better)</text>')
    err_items = [
        ("Dynamic Walking · 3D CD", 109.9, 15.0, 115.0, "109.9 cm", "15.0 cm (−7.3×)"),
        ("TUM Desk · Pose ATE", 2.69, 1.92, 3.2, "2.69 cm", "1.92 cm"),
    ]
    for i, (lbl, vc, vv, vmax, tc, tv) in enumerate(err_items):
        yy = 352 + i * 82
        p.append(f'<text x="0" y="{yy+14}" font-family="Inter,sans-serif" font-size="14" font-weight="600" fill="{INK}">{lbl}</text>')
        wc = (vc / vmax) * 320.0
        wv = (vv / vmax) * 320.0
        p.append(f'<rect x="{bx0}" y="{yy+24}" width="{wc:.1f}" height="20" rx="3" fill="#D5D2DC"/>')
        p.append(f'<text x="{bx0+wc+10:.1f}" y="{yy+39}" font-family="Inter,sans-serif" font-size="13.5" font-weight="700" fill="{MID}">{tc}</text>')
        p.append(f'<rect x="{bx0}" y="{yy+48}" width="{wv:.1f}" height="20" rx="3" fill="{PLUM}"/>')
        p.append(f'<text x="{bx0+wv+10:.1f}" y="{yy+63}" font-family="Inter,sans-serif" font-size="14" font-weight="800" fill="{PLUM}">{tv}</text>')

    # Panel 1 bottom summary pill
    p.append(f'<rect x="0" y="534" width="462" height="58" rx="6" fill="{MIST}" stroke="{SLATE_BORDER}" stroke-width="1.3"/>')
    p.append(f'<text letter-spacing="0.2" x="231" y="569" text-anchor="middle" class="svg-serif" font-size="16.5" font-weight="600" fill="{INK}">单次前向直出位姿 + 稠密点云，公认 3D 强基座</text>')

    # Divider 1
    p.append(f'<line x1="488" y1="12" x2="488" y2="594" stroke="{RULE}" stroke-width="1.5"/>')

    # ── PANEL 2 (512 .. 948, w=436): But... Where is the O(N^2) Bottleneck? ──
    mx = 512
    mw = 436
    mcx = mx + mw / 2.0
    p.append(f'<text x="{mx}" y="24" font-family="Inter,sans-serif" font-size="20" font-weight="800" fill="{INK}">2. But: the O(N²) bottleneck</text>')
    p.append(f'<text x="{mx}" y="48" font-family="Inter,sans-serif" font-size="14.5" fill="{MID}">24L alternating Frame + Global Attention</text>')

    # Input pill
    p.append(f'<rect x="{mx+46}" y="72" width="{mw-92}" height="40" rx="20" fill="{MIST}" stroke="{SLATE_BORDER}" stroke-width="1.4"/>')
    p.append(f'<text x="{mcx:.1f}" y="97" text-anchor="middle" font-family="Inter,sans-serif" font-size="14.5" font-weight="700" fill="{INK}">N RGB Views → L = N × 1,041 Tokens</text>')

    def down_arrow(cx: float, y_a: float, y_b: float, col: str = ARROW) -> None:
        p.append(f'<line x1="{cx:.1f}" y1="{y_a:.1f}" x2="{cx:.1f}" y2="{y_b-2:.1f}" stroke="{col}" stroke-width="2.2"/>')
        p.append(f'<polyline points="{cx-6:.1f},{y_b-9:.1f} {cx:.1f},{y_b-2:.1f} {cx+6:.1f},{y_b-9:.1f}" fill="none" stroke="{col}" stroke-width="2.2" stroke-linecap="round"/>')

    down_arrow(mcx, 112, 136)

    # Node 1: DINOv2 Patchify
    p.append(f'<rect x="{mx+26}" y="136" width="{mw-52}" height="52" rx="6" fill="#FFFFFF" stroke="{SLATE_BORDER}" stroke-width="1.5"/>')
    p.append(f'<text x="{mx+44}" y="168" font-family="Inter,sans-serif" font-size="16" font-weight="700" fill="{INK}">DINOv2 Patchify</text>')
    p.append(f'<text x="{mx+mw-44}" y="168" text-anchor="end" font-family="Inter,sans-serif" font-size="14.5" font-weight="600" fill="{MUTE}">O(N) · linear</text>')

    down_arrow(mcx, 188, 212)

    # Node 2: 24x Frame Attention
    p.append(f'<rect x="{mx+26}" y="212" width="{mw-52}" height="52" rx="6" fill="#FFFFFF" stroke="{SLATE_BORDER}" stroke-width="1.5"/>')
    p.append(f'<text x="{mx+44}" y="244" font-family="Inter,sans-serif" font-size="16" font-weight="700" fill="{INK}">24× Frame Attention</text>')
    p.append(f'<text x="{mx+mw-44}" y="244" text-anchor="end" font-family="Inter,sans-serif" font-size="14.5" font-weight="600" fill="{MUTE}">O(N) · per-view</text>')

    down_arrow(mcx, 264, 290, PLUM)

    # HERO BOTTLENECK NODE: 24x Global Attention (BIG DEEP PLUM CALLOUT!)
    p.append(f'<rect x="{mx+8}" y="290" width="{mw-16}" height="148" rx="10" fill="{LAV_SOFT}" stroke="{PLUM}" stroke-width="2.6"/>')
    p.append(f'<rect x="{mx+8}" y="290" width="{mw-16}" height="32" rx="6" fill="{PLUM}"/>')
    p.append(f'<text x="{mcx:.1f}" y="311" text-anchor="middle" font-family="Inter,sans-serif" font-size="13.5" font-weight="800" letter-spacing="0.8" fill="#FFFFFF">PRIMARY BOTTLENECK · QUADRATIC WALL</text>')
    p.append(f'<text x="{mcx:.1f}" y="354" text-anchor="middle" class="svg-serif" font-size="27" font-weight="700" fill="{PLUM_DARK}">24× Global Attention</text>')
    p.append(f'<text x="{mcx:.1f}" y="384" text-anchor="middle" font-family="Inter,sans-serif" font-size="16" font-weight="700" fill="{PLUM}">Full all-to-all L × L Softmax · O(N²)</text>')
    p.append(f'<text x="{mcx:.1f}" y="418" text-anchor="middle" font-family="Inter,sans-serif" font-size="18.5" font-weight="800" fill="{PLUM_DARK}">728.8 s  (96.2% of runtime @ N = 1,000)</text>')

    down_arrow(mcx, 438, 464, PLUM)

    # Node 4: Camera & Dense DPT Heads
    p.append(f'<rect x="{mx+26}" y="464" width="{mw-52}" height="52" rx="6" fill="#FFFFFF" stroke="{SLATE_BORDER}" stroke-width="1.5"/>')
    p.append(f'<text x="{mx+44}" y="496" font-family="Inter,sans-serif" font-size="16" font-weight="700" fill="{INK}">Camera + Dense DPT Heads</text>')
    p.append(f'<text x="{mx+mw-44}" y="496" text-anchor="end" font-family="Inter,sans-serif" font-size="14.5" font-weight="600" fill="{MUTE}">O(N) · linear</text>')

    # Panel 2 bottom summary pill
    p.append(f'<rect x="{mx+8}" y="534" width="{mw-16}" height="58" rx="6" fill="{LAV_SOFT}" stroke="{LAV_BORDER}" stroke-width="1.4"/>')
    p.append(f'<text letter-spacing="0.2" x="{mcx:.1f}" y="569" text-anchor="middle" class="svg-serif" font-size="16.5" font-weight="600" fill="{PLUM_DARK}">其余全部线性模块总耗时仅 29.1 s（仅占 3.8%）</text>')

    # Divider 2
    p.append(f'<line x1="972" y1="12" x2="972" y2="594" stroke="{RULE}" stroke-width="1.5"/>')

    # ── PANEL 3 (996 .. 1504): VGGT-1B-Only End-to-End Latency Scaling Curve (NO LinearVGGT line yet!) ──
    rx0, rx1 = 1060, 1470
    y0, y1 = 106, 484
    rpw, rph = rx1 - rx0, y1 - y0
    px = lambda n: rx0 + ((n - 32.0) / (1000.0 - 32.0)) * rpw
    py = lambda s: y1 - (s / 800.0) * rph

    p.append(f'<text x="996" y="24" font-family="Inter,sans-serif" font-size="20" font-weight="800" fill="{INK}">3. Inference latency explodes</text>')
    p.append(f'<text x="996" y="48" font-family="Inter,sans-serif" font-size="14.5" fill="{MID}">Original VGGT-1B on NVIDIA A800-80GB (BF16)</text>')

    for v in [0, 200, 400, 600, 800]:
        yy = py(v)
        p.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx1}" y2="{yy:.1f}" stroke="{INK if v==0 else GRID}" stroke-width="{1.6 if v==0 else 1.2}"/>')
        p.append(f'<text x="{rx0-12}" y="{yy+6:.1f}" text-anchor="end" font-family="Inter,sans-serif" font-size="15.5" fill="{MID}">{v} s</text>')
    p.append(f'<line x1="{rx0}" y1="{y0}" x2="{rx0}" y2="{y1}" stroke="{INK}" stroke-width="1.6"/>')

    for n in [32, 200, 400, 600, 800, 1000]:
        xx = px(n)
        p.append(f'<line x1="{xx:.1f}" y1="{y1}" x2="{xx:.1f}" y2="{y1+7}" stroke="{INK}" stroke-width="1.5"/>')
        p.append(f'<text x="{xx:.1f}" y="{y1+28}" text-anchor="middle" font-family="Inter,sans-serif" font-size="15.5" font-weight="{800 if n==1000 else 500}" fill="{INK if n==1000 else MID}">{n:,}</text>')
    p.append(f'<text x="{(rx0+rx1)/2:.1f}" y="{y1+56}" text-anchor="middle" font-family="Inter,sans-serif" font-size="15.5" font-weight="600" fill="{BODY}">Input views N (1.04M tokens at N = 1,000)</text>')

    ns = [32, 100, 200, 300, 400, 600, 800, 1000]
    tv = [sc_data["vggt_1b_dense"][str(n)]["sec"] for n in ns]
    tg = [sc_data["vggt_1b_dense"][str(n)]["global_attn_sec"] for n in ns]
    tf = [t - g for t, g in zip(tv, tg)]  # non-global linear floor

    # Shaded plum area between linear floor and total VGGT curve = 24L Global Attention overhead!
    poly_top = " ".join(f"{px(n):.1f},{py(t):.1f}" for n, t in zip(ns, tv))
    poly_bot = " ".join(f"{px(n):.1f},{py(f):.1f}" for n, f in zip(reversed(ns), reversed(tf)))
    p.append(f'<polygon points="{poly_top} {poly_bot}" fill="{LAVENDER}" fill-opacity="0.72"/>')

    # Subtle linear floor line (all non-global modules = 29.1 s at N=1,000)
    floor_pts = " ".join(f"{px(n):.1f},{py(f):.1f}" for n, f in zip(ns, tf))
    p.append(f'<polyline points="{floor_pts}" fill="none" stroke="{MUTE}" stroke-width="2.0" stroke-dasharray="5 4"/>')

    # VGGT-1B quadratic total curve (prominent deep plum!)
    v_pts = " ".join(f"{px(n):.1f},{py(t):.1f}" for n, t in zip(ns, tv))
    p.append(f'<polyline points="{v_pts}" fill="none" stroke="{PLUM}" stroke-width="3.4"/>')
    for n, t in zip(ns, tv):
        p.append(f'<circle cx="{px(n):.1f}" cy="{py(t):.1f}" r="5.8" fill="#FFFFFF" stroke="{PLUM}" stroke-width="2.6"/>')

    # Clear callout annotations inside Panel 3
    p.append(f'<rect x="{rx0+12}" y="{y0+10}" width="242" height="66" rx="6" fill="#FFFFFF" stroke="{PLUM}" stroke-width="1.8"/>')
    p.append(f'<text x="{rx0+133}" y="{y0+37}" text-anchor="middle" font-family="Inter,sans-serif" font-size="18" font-weight="800" fill="{PLUM_DARK}">757.9 s (12.6 min)</text>')
    p.append(f'<text x="{rx0+133}" y="{y0+61}" text-anchor="middle" font-family="Inter,sans-serif" font-size="14" font-weight="600" fill="{PLUM}">at N = 1,000 · 71.6 GB VRAM</text>')
    p.append(f'<line x1="{rx0+254}" y1="{y0+32}" x2="{px(1000)-9:.1f}" y2="{py(757.9)+2:.1f}" stroke="{PLUM}" stroke-width="1.8"/>')

    # Area label for 96.2% Global Attention
    p.append(f'<text x="{px(780):.1f}" y="{py(230):.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="15.5" font-weight="800" fill="{PLUM_DARK}">24L Global Attn</text>')
    p.append(f'<text x="{px(780):.1f}" y="{py(175):.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="14.5" font-weight="700" fill="{PLUM}">O(N²) · 96.2%</text>')

    # Non-global floor label
    p.append(f'<text x="{px(750):.1f}" y="{py(44):.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="13.5" font-weight="600" fill="{MID}">Non-global floor (29.1 s)</text>')

    # Panel 3 bottom question teaser (leads straight into Slide 3 reveal!)
    p.append(f'<rect x="996" y="556" width="508" height="40" rx="6" fill="{PLUM}"/>')
    p.append(f'<text letter-spacing="0.3" x="1250" y="582" text-anchor="middle" class="svg-serif" font-size="16.5" font-weight="600" fill="#FFFFFF">能否打破 O(N²) 算力墙，同时 100% 守住 VGGT-1B 精度？ →</text>')

    p.append("</svg>")
    return "\n".join(p)


def svg_02_intro() -> str:
    W, H = 1504, 608
    p = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']

    x0, y0, x1, y1 = 84, 58, 706, 514
    pw, ph = x1 - x0, y1 - y0
    px = lambda n: x0 + (n / 1000.0) * pw
    py = lambda s: y1 - (s / 820.0) * ph

    p.append(f'<text x="{(x0+x1)/2:.1f}" y="24" text-anchor="middle" font-family="Inter,sans-serif" font-size="20" font-weight="700" fill="{INK}">End-to-end latency on A800-80GB (N = 32 → 1,000)</text>')
    for v in [0, 200, 400, 600, 800]:
        yy = py(v)
        p.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{INK if v==0 else GRID}" stroke-width="{1.6 if v==0 else 1.2}"/>')
        p.append(f'<text x="{x0-14}" y="{yy+6:.1f}" text-anchor="end" font-family="Inter,sans-serif" font-size="17" fill="{MID}">{v} s</text>')
    p.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="{INK}" stroke-width="1.6"/>')
    for n in [32, 200, 400, 600, 800, 1000]:
        xx = px(n)
        p.append(f'<line x1="{xx:.1f}" y1="{y1}" x2="{xx:.1f}" y2="{y1+7}" stroke="{INK}" stroke-width="1.6"/>')
        p.append(f'<text x="{xx:.1f}" y="{y1+30}" text-anchor="middle" font-family="Inter,sans-serif" font-size="17" font-weight="{700 if n==1000 else 500}" fill="{INK if n==1000 else MID}">{"1,000" if n==1000 else n}</text>')
    p.append(f'<text x="{(x0+x1)/2:.1f}" y="{y1+64}" text-anchor="middle" font-family="Inter,sans-serif" font-size="18" font-weight="600" fill="{MID}">Input views N (1.04M tokens at N = 1,000)</text>')

    x1k, yv, yo = px(1000), py(VGGT_S[-1]), py(OURS_K400[-1])
    p.append(f'<line x1="{x1k:.1f}" y1="{yv+10:.1f}" x2="{x1k:.1f}" y2="{yo-10:.1f}" stroke="{PLUM}" stroke-width="2" stroke-dasharray="6 5"/>')

    pts_v = " ".join(f"{px(n):.1f},{py(s):.1f}" for n, s in zip(NS, VGGT_S))
    p.append(f'<polyline points="{pts_v}" fill="none" stroke="{SLATE}" stroke-width="3.2" stroke-dasharray="8 6"/>')
    for n, s in zip(NS, VGGT_S):
        p.append(f'<circle cx="{px(n):.1f}" cy="{py(s):.1f}" r="5.2" fill="#FFFFFF" stroke="{SLATE}" stroke-width="2.4"/>')

    pts_o = " ".join(f"{px(n):.1f},{py(s):.1f}" for n, s in zip(NS, OURS_K400))
    p.append(f'<polyline points="{pts_o}" fill="none" stroke="{PLUM}" stroke-width="4.4"/>')
    for n, s in zip(NS, OURS_K400):
        p.append(f'<circle cx="{px(n):.1f}" cy="{py(s):.1f}" r="5.6" fill="{PLUM}"/>')

    p.append(f'<text x="{x1k-22:.1f}" y="{yv-8:.1f}" text-anchor="end" font-family="Inter,sans-serif" font-size="21" font-weight="700" fill="{MID}">VGGT-1B dense · 757.9 s</text>')
    p.append(f'<line x1="{x1k-8:.1f}" y1="{yo-12:.1f}" x2="{x1k-62:.1f}" y2="{yo-70:.1f}" stroke="{PLUM}" stroke-width="2.2"/>')
    p.append(f'<rect x="{x1k-264:.1f}" y="{yo-152:.1f}" width="244" height="82" rx="9" fill="{LAV_SOFT}" stroke="{PLUM}" stroke-width="2.2"/>')
    p.append(f'<text x="{x1k-142:.1f}" y="{yo-116:.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="21.5" font-weight="800" fill="{PLUM}">LinearVGGT · 52.1 s</text>')
    p.append(f'<text x="{x1k-142:.1f}" y="{yo-86:.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="20" font-weight="800" fill="{PLUM}">14.54× end-to-end</text>')

    rx0, rx1 = 824, 1492
    rpw = rx1 - rx0
    py_q = lambda v: y1 - (v / 120.0) * ph

    p.append(f'<text x="{(rx0+rx1)/2:.1f}" y="24" text-anchor="middle" font-family="Inter,sans-serif" font-size="20" font-weight="700" fill="{INK}">Quality retention across 8 benchmarks (VGGT-1B = 100%)</text>')
    for v in [0, 25, 50, 75, 100]:
        yy = py_q(v)
        if v == 100:
            p.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx1}" y2="{yy:.1f}" stroke="{PLUM}" stroke-width="1.8" stroke-dasharray="6 5"/>')
        else:
            p.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx1}" y2="{yy:.1f}" stroke="{INK if v==0 else GRID}" stroke-width="{1.6 if v==0 else 1.2}"/>')
        p.append(f'<text x="{rx0-14}" y="{yy+6:.1f}" text-anchor="end" font-family="Inter,sans-serif" font-size="17" font-weight="{700 if v==100 else 500}" fill="{PLUM if v==100 else MID}">{v}%</text>')
    p.append(f'<line x1="{rx0}" y1="{y0}" x2="{rx0}" y2="{y1}" stroke="{INK}" stroke-width="1.6"/>')

    items = [
        ("AUC@30", "8 bench", 100.5, False),
        ("AUC@15", "8 bench", 100.0, False),
        ("Pose Rot", "8 bench", 101.3, False),
        ("Traj. ATE", "8 bench", 98.0, False),
        ("3D Comp", "6 geom", 100.7, False),
        ("3D CD", "6 geom", 96.5, False),
    ]
    step, bw = rpw / len(items), 34
    for i, (lbl, sub, val, hi) in enumerate(items):
        cx = rx0 + (i + 0.5) * step
        p.append(f'<rect x="{cx-bw-3:.1f}" y="{py_q(100):.1f}" width="{bw}" height="{y1-py_q(100):.1f}" rx="3" fill="#FFFFFF" stroke="#A6A6B2" stroke-width="1.6"/>')
        bc = PLUM_DARK if hi else PLUM
        p.append(f'<rect x="{cx+3:.1f}" y="{py_q(val):.1f}" width="{bw}" height="{y1-py_q(val):.1f}" rx="3" fill="{bc}"/>')
        p.append(f'<text x="{cx+3+bw/2:.1f}" y="{py_q(val)-11:.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="18.5" font-weight="800" fill="{bc}" stroke="#FFFFFF" stroke-width="6" paint-order="stroke">{val:.1f}%</text>')
        p.append(f'<text x="{cx:.1f}" y="{y1+30}" text-anchor="middle" font-family="Inter,sans-serif" font-size="17" font-weight="700" fill="{INK}">{lbl}</text>')
        p.append(f'<text x="{cx:.1f}" y="{y1+52}" text-anchor="middle" font-family="Inter,sans-serif" font-size="15" fill="{MUTE}">{sub}</text>')

    p.append(f'<rect x="954" y="582" width="18" height="16" rx="2" fill="#FFFFFF" stroke="#A6A6B2" stroke-width="1.6"/>')
    p.append(f'<text x="980" y="596" font-family="Inter,sans-serif" font-size="17" fill="{MID}">VGGT-1B Dense (100%)</text>')
    p.append(f'<rect x="1216" y="582" width="18" height="16" rx="2" fill="{PLUM}"/>')
    p.append(f'<text x="1242" y="596" font-family="Inter,sans-serif" font-size="17" font-weight="700" fill="{PLUM}">LinearVGGT (K = 528)</text>')
    p.append("</svg>")
    return "\n".join(p)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 04 [NEW]: TWO ATTENTION ACTIVATION MATRICES + BIG METRIC FORMULAS
# ══════════════════════════════════════════════════════════════════════════════
def svg_04_spectral_metrics() -> str:
    W, H = 1504, 684
    p = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']

    # ─── TOP HALF (y=0..388): Two Concrete Attention Activation Matrices A (L x L) ───
    def draw_attn_card(x0: float, is_sparse: bool) -> None:
        cw = 730
        fc = LAV_SOFT if is_sparse else "#FFFFFF"
        sc = PLUM if is_sparse else "#B8B6C4"
        p.append(f'<rect x="{x0}" y="4" width="{cw}" height="378" rx="8" fill="{fc}" stroke="{sc}" stroke-width="{2.2 if is_sparse else 1.8}"/>')
        if not is_sparse:
            p.append(f'<text x="{x0+28}" y="44" font-family="Inter,sans-serif" font-size="21" font-weight="800" fill="{INK}">Type A · Diffuse Low-Rank Head (e.g., L0 / L21)</text>')
        else:
            p.append(f'<text x="{x0+28}" y="44" font-family="Inter,sans-serif" font-size="21" font-weight="800" fill="{PLUM}">Type B · High-Rank Sparse Head (e.g., L14 H10)</text>')

        # 16x16 Attention Activation Matrix A (256 x 256 px)
        mx, my, cell = x0 + 56, 86, 16.0
        n = 16
        # Frame grid dividers (4 frames x 4 tokens each)
        for r in range(n):
            for c in range(n):
                if not is_sparse:
                    # Smooth rank-2/3 broad global bands (diffuse, high entropy, low eRank!)
                    v = 0.24 + 0.14 * math.sin(c * 0.45 + 0.6) + 0.10 * math.cos(r * 0.35) + (0.16 if c < 2 else 0.0)
                    v = max(0.08, min(0.55, v))
                else:
                    # High-rank sparse epipolar correspondence streaks (low entropy, high eRank!)
                    rf, cf = r % 4, c % 4
                    is_diag = (r == c)
                    is_epip = (rf == cf) or ((rf + 1) % 4 == cf and (r // 4 != c // 4) and ((r + c) % 3 == 0))
                    is_peak = is_diag or (is_epip and ((r * 3 + c * 5) % 4 == 0))
                    if is_diag:
                        v = 0.94
                    elif is_peak:
                        v = 0.86
                    elif is_epip:
                        v = 0.22
                    else:
                        v = 0.03
                p.append(f'<rect x="{mx + c*cell:.1f}" y="{my + r*cell:.1f}" width="{cell-1.2:.1f}" height="{cell-1.2:.1f}" fill="{cmap_plum(v)}"/>')
        # Outer frame + subtle 4-view grid ticks
        p.append(f'<rect x="{mx}" y="{my}" width="{n*cell:.1f}" height="{n*cell:.1f}" fill="none" stroke="{INK}" stroke-width="1.4"/>')
        for k in [4, 8, 12]:
            p.append(f'<line x1="{mx+k*cell:.1f}" y1="{my}" x2="{mx+k*cell:.1f}" y2="{my+n*cell:.1f}" stroke="#FFFFFF" stroke-width="1.2" stroke-opacity="0.7"/>')
            p.append(f'<line x1="{mx}" y1="{my+k*cell:.1f}" x2="{mx+n*cell:.1f}" y2="{my+k*cell:.1f}" stroke="#FFFFFF" stroke-width="1.2" stroke-opacity="0.7"/>')
        p.append(f'<text x="{mx+n*cell/2:.1f}" y="{my-10}" text-anchor="middle" font-family="Inter,sans-serif" font-size="15.5" font-weight="700" fill="{MID}">Key tokens j (across views)</text>')
        p.append(f'<text x="{mx-16}" y="{my+n*cell/2:.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="15.5" font-weight="700" fill="{MID}" transform="rotate(-90 {mx-16} {my+n*cell/2:.1f})">Query i</text>')
        p.append(f'<text x="{mx+n*cell/2:.1f}" y="{my+n*cell+24:.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="14.5" fill="{MUTE}">Attention matrix A = Softmax(QKᵀ / √d)</text>')

        # Right side of card: measured stats + crisp diagnostic takeaway
        tx = x0 + 344
        if not is_sparse:
            p.append(f'<text x="{tx}" y="114" font-family="Inter,sans-serif" font-size="16" font-weight="800" fill="{MUTE}">MEASURED PROFILE (L0 MEAN)</text>')
            p.append(f'<text x="{tx}" y="156" font-family="Inter,sans-serif" font-size="30" font-weight="800" fill="{INK}">eRank = 16.9</text>')
            p.append(f'<text letter-spacing="0.3" x="{tx}" y="184" class="svg-serif" font-size="17.5" fill="{MID}">奇异值迅速衰减 · 低秩平滑混合</text>')
            p.append(f'<text x="{tx}" y="236" font-family="Inter,sans-serif" font-size="30" font-weight="800" fill="{MID}">H = 0.98</text>')
            p.append(f'<text x="{tx+148}" y="234" font-family="Inter,sans-serif" font-size="18" font-weight="700" fill="{MUTE}">(1−H = 0.02)</text>')
            p.append(f'<text letter-spacing="0.3" x="{tx}" y="264" class="svg-serif" font-size="17.5" fill="{MID}">高熵弥散 · 几乎没有孤立尖峰</text>')
            p.append(f'<line x1="{tx}" y1="292" x2="{x0+cw-28}" y2="292" stroke="{RULE}" stroke-width="1.4"/>')
            p.append(f'<text letter-spacing="0.3" x="{tx}" y="326" class="svg-serif" font-size="19.5" font-weight="500" fill="{PLUM}">→ 理想压缩为 O(N) 线性注意力</text>')
            p.append(f'<text x="{tx}" y="354" font-family="Inter,sans-serif" font-size="16" fill="{MID}">16 layers (0–9, 17–18, 20–23)</text>')
        else:
            p.append(f'<text x="{tx}" y="114" font-family="Inter,sans-serif" font-size="16" font-weight="800" fill="{PLUM}">MEASURED PROFILE (L14 H10)</text>')
            p.append(f'<text x="{tx}" y="156" font-family="Inter,sans-serif" font-size="30" font-weight="800" fill="{PLUM}">eRank = 798.4</text>')
            p.append(f'<text letter-spacing="0.3" x="{tx}" y="184" class="svg-serif" font-size="17.5" fill="{BODY}">奇异值谱宽平 · 无法低秩近似</text>')
            p.append(f'<text x="{tx}" y="236" font-family="Inter,sans-serif" font-size="30" font-weight="800" fill="{PLUM}">H = 0.30</text>')
            p.append(f'<text x="{tx+148}" y="234" font-family="Inter,sans-serif" font-size="18" font-weight="800" fill="{PLUM}">(1−H = 0.70)</text>')
            p.append(f'<text letter-spacing="0.3" x="{tx}" y="264" class="svg-serif" font-size="17.5" fill="{BODY}">低熵尖锐 · 聚焦少数三维极线点</text>')
            p.append(f'<line x1="{tx}" y1="292" x2="{x0+cw-28}" y2="292" stroke="{LAV_BORDER}" stroke-width="1.4"/>')
            p.append(f'<text letter-spacing="0.3" x="{tx}" y="326" class="svg-serif" font-size="19.5" font-weight="500" fill="{PLUM}">→ 必须保留精确 2D 块稀疏路由</text>')
            p.append(f'<text x="{tx}" y="354" font-family="Inter,sans-serif" font-size="16" fill="{MID}">8 layers (L10–L16 + L19 anchor)</text>')

    draw_attn_card(0, is_sparse=False)
    draw_attn_card(774, is_sparse=True)

    # ─── BOTTOM HALF (y=414..678): TWO HUGE METRIC FORMULA CARDS ───
    # Card 1: SVD Effective Rank
    p.append(f'<rect x="0" y="414" width="730" height="262" rx="8" fill="#FAF9FC" stroke="{INK}" stroke-width="1.8"/>')
    p.append(f'<text letter-spacing="0.3" x="28" y="454" class="svg-serif" font-size="20" font-weight="500" fill="{PLUM}">Metric 1 · SVD Effective Rank（下页底色深浅）</text>')
    p.append(TX.place("s04_erank_big", 365, 542, scale=2.55, align="center", valign="mid", max_w=674))
    p.append(f'<text letter-spacing="0.3" x="28" y="644" class="svg-serif" font-size="19" font-weight="500" fill="{BODY}">奇异值归一化分布的指数熵：值越小 → 矩阵越低秩 → 线性拟合误差越小</text>')

    # Card 2: Normalized Shannon Entropy & Sparsity
    p.append(f'<rect x="774" y="414" width="730" height="262" rx="8" fill="#FAF9FC" stroke="{PLUM}" stroke-width="2.0"/>')
    p.append(f'<text letter-spacing="0.3" x="802" y="454" class="svg-serif" font-size="20" font-weight="500" fill="{PLUM}">Metric 2 · Shannon Entropy &amp; Sparsity（下页白点大小）</text>')
    p.append(TX.place("s04_ent_big", 1139, 542, scale=2.55, align="center", valign="mid", max_w=674))
    p.append(f'<text letter-spacing="0.3" x="802" y="644" class="svg-serif" font-size="19" font-weight="500" fill="{BODY}">熵 H 越低 → 注意力越集中于少数点 → 稀疏度 1−H 越高（白点越大）</text>')

    p.append("</svg>")
    return "\n".join(p)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 05: 384-HEAD SPECTRAL MATRIX (BIGGER & CLEANER NOW THAT FORMULAS ARE ON S4)
# ══════════════════════════════════════════════════════════════════════════════
def svg_05_spectral_matrix() -> str:
    W, H = 1504, 688
    mx0, my0, cw, ch = 92, 26, 38.2, 31.8  # 916.8 x 508.8 HUGE matrix!
    p = [
        f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">',
        '<defs><linearGradient id="plumRamp05" x1="0" y1="0" x2="1" y2="0">'
        '<stop offset="0%" stop-color="#FAF8FB"/><stop offset="18%" stop-color="#EDE2F2"/>'
        '<stop offset="42%" stop-color="#CEADD9"/><stop offset="70%" stop-color="#8A4F9E"/>'
        '<stop offset="100%" stop-color="#3D1852"/></linearGradient></defs>',
    ]

    ymid = my0 + 8 * ch
    p.append(f'<text letter-spacing="0.3" x="24" y="{ymid:.1f}" text-anchor="middle" class="svg-serif" font-size="20" font-weight="500" fill="{INK}" transform="rotate(-90 24 {ymid:.1f})">Head Index (0–15) · 注意力头</text>')

    for l in range(24):
        for h in range(16):
            x, y = mx0 + l * cw, my0 + h * ch
            t = min(1.0, max(0.0, ERANK[l][h] / 600.0))
            p.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cw-2.4:.1f}" height="{ch-2.4:.1f}" rx="2" fill="{cmap_plum(t)}"/>')
            sp = max(0.0, 1.0 - ENT[l][h])
            if sp > 0.22:
                r = 2.6 + 6.8 * min(1.0, (sp - 0.22) / 0.55)
                dc = "#FFFFFF" if t > 0.48 else PLUM_DARK
                p.append(f'<circle cx="{x+(cw-2.4)/2:.1f}" cy="{y+(ch-2.4)/2:.1f}" r="{r:.2f}" fill="{dc}"/>')

    bx10, bw7 = mx0 + 10 * cw - 2.6, 7 * cw + 2.6
    bx19 = mx0 + 19 * cw - 2.2
    p.append(f'<rect x="{bx10:.1f}" y="{my0-3.5:.1f}" width="{bw7:.1f}" height="{16*ch+4.4:.1f}" rx="4" fill="none" stroke="{PLUM}" stroke-width="2.6" stroke-dasharray="7 4"/>')
    p.append(f'<rect x="{bx19:.1f}" y="{my0-3.5:.1f}" width="{cw+2.0:.1f}" height="{16*ch+4.4:.1f}" rx="3" fill="none" stroke="{INK}" stroke-width="2.4"/>')

    for l in [0, 4, 8, 10, 14, 16, 19, 23]:
        xx = mx0 + (l + 0.5) * cw - 1.2
        p.append(f'<text x="{xx:.1f}" y="{my0+16*ch+26:.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="17" font-weight="{800 if (10<=l<=16 or l==19) else 600}" fill="{PLUM if 10<=l<=16 else INK}">L{l}</text>')
    for h in [0, 5, 10, 15]:
        p.append(f'<text x="{mx0-12}" y="{my0+(h+0.68)*ch:.1f}" text-anchor="end" font-family="Inter,sans-serif" font-size="16.5" font-weight="600" fill="{MID}">H{h}</text>')
    p.append(f'<text letter-spacing="0.3" x="{mx0+12*cw:.1f}" y="{my0+16*ch+56:.1f}" text-anchor="middle" class="svg-serif" font-size="20" font-weight="500" fill="{INK}">Global Attention Layer Index (L0–L23) · 全局注意力层索引</text>')

    # Right Side: 3 Bold Callouts
    rx = 1072
    y1 = 116
    xt = bx10 + bw7 * 0.72
    p.append(f'<polyline points="{xt:.1f},{my0-3.5:.1f} {xt:.1f},7 {rx-24:.1f},7 {rx-24:.1f},{y1}" fill="none" stroke="{PLUM}" stroke-width="2.2"/>')
    p.append(f'<circle cx="{rx-24:.1f}" cy="{y1}" r="5.5" fill="{PLUM}"/>')
    p.append(f'<text x="{rx}" y="{y1-28}" font-family="Inter,sans-serif" font-size="16" font-weight="800" letter-spacing="1.0" fill="{PLUM}">L10 – L16 · 7 LAYERS</text>')
    p.append(f'<text x="{rx}" y="{y1+12}" class="svg-serif" font-size="35" fill="{INK}">Epipolar high-rank</text>')
    p.append(f'<text letter-spacing="0.3" x="{rx}" y="{y1+46}" class="svg-serif" font-size="19.5" fill="{BODY}">高秩 + 高稀疏（L14 均值 379）</text>')
    p.append(f'<text letter-spacing="0.3" x="{rx}" y="{y1+74}" class="svg-serif" font-size="19" font-weight="500" fill="{PLUM}">→ 2D-Hilbert 块稀疏注意力</text>')

    y2 = 294
    p.append(f'<line x1="{bx19+cw+2.4:.1f}" y1="{y2}" x2="{rx-32:.1f}" y2="{y2}" stroke="#FFFFFF" stroke-width="6"/>')
    p.append(f'<line x1="{bx19+cw+2.0:.1f}" y1="{y2}" x2="{rx-24:.1f}" y2="{y2}" stroke="{INK}" stroke-width="2.2"/>')
    p.append(f'<circle cx="{rx-24:.1f}" cy="{y2}" r="5.5" fill="{INK}"/>')
    p.append(f'<text x="{rx}" y="{y2-28}" font-family="Inter,sans-serif" font-size="16" font-weight="800" letter-spacing="1.0" fill="{MID}">L19 · 1 LAYER</text>')
    p.append(f'<text x="{rx}" y="{y2+12}" class="svg-serif" font-size="35" fill="{INK}">Frame-0 anchor</text>')
    p.append(f'<text letter-spacing="0.3" x="{rx}" y="{y2+46}" class="svg-serif" font-size="19.5" fill="{BODY}">首帧参考系枢纽（47.9% Mass）</text>')
    p.append(f'<text letter-spacing="0.3" x="{rx}" y="{y2+74}" class="svg-serif" font-size="19" font-weight="500" fill="{INK}">→ 保留精确块稀疏路由</text>')

    y3 = 472
    p.append(f'<line x1="{mx0+24*cw:.1f}" y1="{y3}" x2="{rx-24:.1f}" y2="{y3}" stroke="{ARROW}" stroke-width="2" stroke-dasharray="5 4"/>')
    p.append(f'<circle cx="{rx-24:.1f}" cy="{y3}" r="5.5" fill="#FFFFFF" stroke="{MID}" stroke-width="2.2"/>')
    p.append(f'<text x="{rx}" y="{y3-28}" font-family="Inter,sans-serif" font-size="16" font-weight="800" letter-spacing="1.0" fill="{MUTE}">REMAINING 16 LAYERS</text>')
    p.append(f'<text x="{rx}" y="{y3+12}" class="svg-serif" font-size="35" fill="{INK}">Diffuse low-rank</text>')
    p.append(f'<text letter-spacing="0.3" x="{rx}" y="{y3+46}" class="svg-serif" font-size="19.5" fill="{BODY}">低秩 + 高熵弥散分布</text>')
    p.append(f'<text letter-spacing="0.3" x="{rx}" y="{y3+74}" class="svg-serif" font-size="19" font-weight="500" fill="{PLUM}">→ 闭式 Bi-Delta O(N) 线性化</text>')

    # Ultra-clean single-row legend bar at bottom
    by = 620
    p.append(f'<line x1="0" y1="{by}" x2="{W}" y2="{by}" stroke="{RULE}" stroke-width="1.5"/>')
    p.append(f'<text letter-spacing="0.3" x="0" y="{by+42}" class="svg-serif" font-size="19" font-weight="500" fill="{INK}">底色 = SVD eRank：</text>')
    p.append(f'<text x="186" y="{by+42}" font-family="Inter,sans-serif" font-size="17" font-weight="600" fill="{MID}">0</text>')
    p.append(f'<rect x="206" y="{by+27}" width="210" height="18" rx="3" fill="url(#plumRamp05)" stroke="{RULE}" stroke-width="1"/>')
    p.append(f'<text x="426" y="{by+42}" font-family="Inter,sans-serif" font-size="17.5" font-weight="800" fill="{PLUM_DARK}">600+</text>')

    p.append(f'<rect x="530" y="{by+22}" width="28" height="28" rx="3" fill="#3D1852"/>')
    p.append(f'<circle cx="544" cy="{by+36}" r="7.5" fill="#FFFFFF"/>')
    p.append(f'<text letter-spacing="0.3" x="568" y="{by+42}" class="svg-serif" font-size="19" font-weight="500" fill="{INK}">白点 = 稀疏度 1 − H（越大越集中）</text>')

    p.append(f'<rect x="1030" y="{by+22}" width="18" height="28" rx="2.5" fill="none" stroke="{INK}" stroke-width="2.2"/>')
    p.append(f'<text letter-spacing="0.3" x="1058" y="{by+42}" class="svg-serif" font-size="19" font-weight="500" fill="{INK}">黑框 = L19 首帧锚点（47.9% Mass）</text>')
    p.append("</svg>")
    return "\n".join(p)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 06: CONTROLLED LAYER-SELECTION ABLATION
# ══════════════════════════════════════════════════════════════════════════════
def mini_layer_bar(x: float, y: float, w: float, active: set[int], hi: set[int] | None = None) -> str:
    hi = hi or set()
    cw = w / 24.0
    out = []
    for l in range(24):
        c = PLUM if l in hi else (INK if l in active else "#E5E0EA")
        out.append(f'<rect x="{x + l*cw:.1f}" y="{y:.1f}" width="{cw-1.6:.1f}" height="14" rx="1.5" fill="{c}"/>')
    return "".join(out)


def svg_06_layer_ablation() -> str:
    W, H = 1504, 608
    p = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']
    x0, y0, x1, y1 = 74, 80, 816, 466
    ph = y1 - y0
    py = lambda v: y1 - (v / 100.0) * ph
    p.append(f'<text x="{x0}" y="26" font-family="Inter,sans-serif" font-size="21" font-weight="700" fill="{INK}">Controlled 5-layer budget · Hedgehog (19L, r = 16)</text>')
    p.append(f'<text x="{x0}" y="54" font-family="Inter,sans-serif" font-size="17" fill="{MID}">5-scene mean Pose AUC@30 (↑) and ATE (↓)</text>')

    for v in [0, 25, 50, 75, 100]:
        yy = py(v)
        p.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{INK if v==0 else GRID}" stroke-width="{1.6 if v==0 else 1.2}"/>')
        p.append(f'<text x="{x0-14}" y="{yy+6:.1f}" text-anchor="end" font-family="Inter,sans-serif" font-size="16.5" fill="{MID}">{v}%</text>')
    p.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="{INK}" stroke-width="1.6"/>')

    bars_l = [
        ("Reverse-5", "ATE 109.6 cm", 12.36, {0, 1, 21, 22, 23}, False),
        ("Uniform-5", "ATE 80.8 cm", 21.32, {2, 7, 12, 17, 22}, False),
        ("Spectral-5", "ATE 7.77 cm", 87.51, {11, 12, 13, 14, 15}, True),
    ]
    step, bw = (x1 - x0) / 3.0, 108
    for i, (name, sub, val, lset, best) in enumerate(bars_l):
        cx = x0 + (i + 0.5) * step
        c = PLUM if best else "#C6C4CE"
        p.append(f'<rect x="{cx-bw/2:.1f}" y="{py(val):.1f}" width="{bw}" height="{y1-py(val):.1f}" rx="4" fill="{c}"/>')
        p.append(f'<text x="{cx:.1f}" y="{py(val)-14:.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="29" font-weight="800" fill="{PLUM if best else MID}">{val:.1f}%</text>')
        p.append(f'<text x="{cx:.1f}" y="{y1+32}" text-anchor="middle" font-family="Inter,sans-serif" font-size="20" font-weight="700" fill="{INK}">{name}</text>')
        p.append(f'<text x="{cx:.1f}" y="{y1+58}" text-anchor="middle" font-family="Inter,sans-serif" font-size="17.5" font-weight="{700 if best else 500}" fill="{PLUM if best else MID}">{sub}</text>')
        p.append(mini_layer_bar(cx - 88, y1 + 74, 176, lset, lset if best else set()))
        p.append(f'<text x="{cx:.1f}" y="{y1+110}" text-anchor="middle" font-family="Inter,sans-serif" font-size="14.5" fill="{MUTE}">L0 ────────── L23</text>')

    cx_u, cx_s = x0 + 1.5 * step, x0 + 2.5 * step
    yu, ys = py(21.32) - 56, py(87.51) + 6
    p.append(f'<polyline points="{cx_u:.1f},{yu:.1f} {cx_u:.1f},{ys:.1f} {cx_s-bw/2-12:.1f},{ys:.1f}" fill="none" stroke="{PLUM}" stroke-width="2.2" stroke-dasharray="6 4"/>')
    p.append(f'<polygon points="{cx_s-bw/2-12:.1f},{ys-6:.1f} {cx_s-bw/2-2:.1f},{ys:.1f} {cx_s-bw/2-12:.1f},{ys+6:.1f}" fill="{PLUM}"/>')
    p.append(f'<rect x="{cx_u+14:.1f}" y="{ys-22:.1f}" width="146" height="42" rx="6" fill="{LAV_SOFT}" stroke="{PLUM}" stroke-width="1.6"/>')
    p.append(f'<text x="{cx_u+87:.1f}" y="{ys+6:.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="21" font-weight="800" fill="{PLUM}">+66.2 pp</text>')

    p.append(f'<line x1="872" y1="14" x2="872" y2="578" stroke="{RULE}" stroke-width="1.6"/>')

    rx0, rx1 = 964, 1488
    p.append(f'<text x="{rx0}" y="26" font-family="Inter,sans-serif" font-size="21" font-weight="700" fill="{INK}">Boundary + L19 anchor · PolaFormer</text>')
    p.append(f'<text x="{rx0}" y="54" font-family="Inter,sans-serif" font-size="17" fill="{MID}">Trajectory ATE (cm, ↓) · 5-scene mean</text>')
    py_ate = lambda v: y1 - (v / 9.0) * ph
    for v in [0, 3, 6, 9]:
        yy = py_ate(v)
        p.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx1}" y2="{yy:.1f}" stroke="{INK if v==0 else GRID}" stroke-width="{1.6 if v==0 else 1.2}"/>')
        p.append(f'<text x="{rx0-14}" y="{yy+6:.1f}" text-anchor="end" font-family="Inter,sans-serif" font-size="16.5" fill="{MID}">{v} cm</text>')
    p.append(f'<line x1="{rx0}" y1="{y0}" x2="{rx0}" y2="{y1}" stroke="{INK}" stroke-width="1.6"/>')

    rstep = (rx1 - rx0) / 2.0
    for i, (name, sub, val, base_s, add_s, best) in enumerate([
        ("Spectral-5", "AUC@30 88.2%", 7.23, {11, 12, 13, 14, 15}, set(), False),
        ("Spectral-8", "AUC@30 91.7%", 3.35, {11, 12, 13, 14, 15}, {10, 16, 19}, True),
    ]):
        cx = rx0 + (i + 0.5) * rstep
        c = PLUM_DARK if best else "#C6C4CE"
        p.append(f'<rect x="{cx-56:.1f}" y="{py_ate(val):.1f}" width="112" height="{y1-py_ate(val):.1f}" rx="4" fill="{c}"/>')
        p.append(f'<text x="{cx:.1f}" y="{py_ate(val)-14:.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="29" font-weight="800" fill="{PLUM_DARK if best else MID}">{val:.2f} cm</text>')
        p.append(f'<text x="{cx:.1f}" y="{y1+32}" text-anchor="middle" font-family="Inter,sans-serif" font-size="20" font-weight="700" fill="{INK}">{name}</text>')
        p.append(f'<text x="{cx:.1f}" y="{y1+58}" text-anchor="middle" font-family="Inter,sans-serif" font-size="17.5" font-weight="{700 if best else 500}" fill="{PLUM if best else MID}">{sub}</text>')
        p.append(mini_layer_bar(cx - 88, y1 + 74, 176, base_s, add_s))
        p.append(f'<text x="{cx:.1f}" y="{y1+110}" text-anchor="middle" font-family="Inter,sans-serif" font-size="15" font-weight="{700 if best else 500}" fill="{PLUM if best else MUTE}">{"+ L10, L16, L19 (plum)" if best else "L11 – L15 core"}</text>')

    cx0, cx1 = rx0 + 0.5 * rstep, rx0 + 1.5 * rstep
    p.append(f'<polyline points="{cx0+64:.1f},{py_ate(7.23)+26:.1f} {cx1:.1f},{py_ate(7.23)+26:.1f} {cx1:.1f},{py_ate(3.35)-58:.1f}" fill="none" stroke="{PLUM}" stroke-width="2.2" stroke-dasharray="6 4"/>')
    p.append(f'<polygon points="{cx1-6:.1f},{py_ate(3.35)-58:.1f} {cx1+6:.1f},{py_ate(3.35)-58:.1f} {cx1:.1f},{py_ate(3.35)-48:.1f}" fill="{PLUM}"/>')
    p.append(f'<rect x="{cx1-82:.1f}" y="{py_ate(7.23)-18:.1f}" width="164" height="38" rx="6" fill="{LAV_SOFT}" stroke="{PLUM}" stroke-width="1.5"/>')
    p.append(f'<text x="{cx1:.1f}" y="{py_ate(7.23)+8:.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="19.5" font-weight="800" fill="{PLUM}">−53.7% ATE</text>')
    p.append("</svg>")
    return "\n".join(p)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 07: 3-STAGE PIPELINE OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
def svg_07_pipeline() -> str:
    W, H = 1504, 604
    p = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']

    p.append(f'<rect x="0" y="10" width="1102" height="106" rx="10" fill="{LAV_SOFT}" stroke="{PLUM}" stroke-width="2.2"/>')
    p.append(f'<text x="36" y="56" font-family="Inter,sans-serif" font-size="25" font-weight="800" fill="{PLUM_DARK}">Frozen VGGT-1B Teacher</text>')
    p.append(f'<text x="36" y="88" font-family="Inter,sans-serif" font-size="18.5" fill="{BODY}">1.26B frozen · 4,080 unlabeled indoor RGB frames</text>')
    lx0 = 532
    for l in range(24):
        is_s = (10 <= l <= 16) or (l == 19)
        p.append(f'<rect x="{lx0 + l*19.5:.1f}" y="42" width="15" height="36" rx="2" fill="{PLUM if is_s else "#C5C2CC"}"/>')
    p.append(f'<text x="1012" y="67" font-family="Inter,sans-serif" font-size="19" font-weight="800" fill="{PLUM}">16L+8L</text>')

    boxes = [
        (0, 318, "Stage 1", "16L Linear", "逐层拟合低秩注意力", "MSE + Cos output match", "16 diffuse layers → O(N)", False),
        (392, 318, "Stage 2", "8L Indexer", "蒸馏高秩稀疏索引器", "KL / Top-K block routing", "L10–L16 + L19 anchor", False),
        (784, 318, "Stage 3", "Joint E2E", "联合端到端轻微调", "LoRA r = 8 (16L + 8L)", "stop-grad sparse indexer", True),
        (1186, 318, "Output", "LinearVGGT", "最终混合推理模型", "44.6 MB delta weights", "0.79% trainable · 0 ms fold", True),
    ]
    edges = [
        ("freeze\nbackbone", 318, 392),
        ("assemble\n16L + 8L", 710, 784),
        ("fold LoRA\n(0 ms)", 1102, 1186),
    ]
    by, bh = 216, 266
    for i, (x, w, step_lbl, title, zh, sub1, sub2, hi) in enumerate(boxes):
        cx = x + w / 2
        if i < 3:
            p.append(f'<line x1="{cx:.1f}" y1="116" x2="{cx:.1f}" y2="{by-10}" stroke="{ARROW}" stroke-width="2.6" stroke-dasharray="6 4"/>')
            p.append(f'<polyline points="{cx-8:.1f},{by-20} {cx:.1f},{by-8} {cx+8:.1f},{by-20}" fill="none" stroke="{ARROW}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>')
            p.append(f'<text x="{cx+14:.1f}" y="172" font-family="Inter,sans-serif" font-size="16.5" font-style="italic" fill="{MID}">teacher target</text>')

        fc = LAV_SOFT if hi else "#FFFFFF"
        sc = PLUM if hi else INK
        p.append(f'<rect x="{x}" y="{by}" width="{w}" height="{bh}" rx="10" fill="{fc}" stroke="{sc}" stroke-width="{2.6 if i==3 else 1.8}"/>')
        p.append(f'<text x="{cx:.1f}" y="{by+38}" text-anchor="middle" font-family="Inter,sans-serif" font-size="15.5" font-weight="800" letter-spacing="1.2" fill="{PLUM if hi else MUTE}">{step_lbl.upper()}</text>')
        p.append(f'<text x="{cx:.1f}" y="{by+80}" text-anchor="middle" class="svg-serif" font-size="33" font-weight="600" fill="{PLUM_DARK if hi else INK}">{title}</text>')
        p.append(f'<text letter-spacing="0.3" x="{cx:.1f}" y="{by+122}" text-anchor="middle" class="svg-serif" font-size="21" font-weight="500" fill="{BODY}">{zh}</text>')
        p.append(f'<line x1="{x+28}" y1="{by+150}" x2="{x+w-28}" y2="{by+150}" stroke="{LAV_BORDER if hi else RULE}" stroke-width="1.3"/>')
        p.append(f'<text x="{cx:.1f}" y="{by+190}" text-anchor="middle" font-family="Inter,sans-serif" font-size="18" font-weight="700" fill="{PLUM if hi else INK}">{sub1}</text>')
        p.append(f'<text x="{cx:.1f}" y="{by+224}" text-anchor="middle" font-family="Inter,sans-serif" font-size="16.5" fill="{MID}">{sub2}</text>')

    for lbl, x1e, x2e in edges:
        ym = by + bh / 2
        p.append(f'<line x1="{x1e+5}" y1="{ym:.1f}" x2="{x2e-8}" y2="{ym:.1f}" stroke="{ARROW}" stroke-width="3"/>')
        p.append(f'<polyline points="{x2e-18},{ym-9:.1f} {x2e-6},{ym:.1f} {x2e-18},{ym+9:.1f}" fill="none" stroke="{ARROW}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>')
        lines = lbl.split("\n")
        xm = (x1e + x2e) / 2
        p.append(f'<text x="{xm:.1f}" y="{ym+36:.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="14.5" font-style="italic" fill="{MID}">{lines[0]}</text>')
        p.append(f'<text x="{xm:.1f}" y="{ym+56:.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="14.5" font-style="italic" fill="{MID}">{lines[1]}</text>')

    p.append(f'<rect x="0" y="524" width="{W}" height="64" rx="8" fill="#FAF9FC" stroke="{RULE}" stroke-width="1.4"/>')
    p.append(f'<text letter-spacing="0.3" x="752" y="564" text-anchor="middle" class="svg-serif" font-size="20" fill="{BODY}">Total training: <tspan font-weight="500" fill="{PLUM}">~1.8 hours</tspan> on 1× A800-80GB · 100% scene-disjoint unlabeled RGB · operator internals detailed next</text>')
    p.append("</svg>")
    return "\n".join(p)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 09 [REBUILT]: WHAT IS LINEAR ATTENTION? (EXPLICIT KERNEL + ALL SHAPES!)
# ══════════════════════════════════════════════════════════════════════════════
def svg_09_what_is_linear() -> str:
    W, H = 1504, 684
    p = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']

    # Step 1: Explicit Softmax Taylor Kernel Trick (HUGE!)
    p.append(f'<text x="0" y="24" font-family="Inter,sans-serif" font-size="19.5" font-weight="800" fill="{PLUM}">1. Explicit kernel trick of Softmax attention (infinite-dim Taylor expansion)</text>')
    p.append(TX.place("s09_taylor", 0, 96, scale=2.95, align="left", valign="mid", max_w=1490))
    p.append(TX.place("s09_psi", 0, 166, scale=2.05, align="left", valign="mid", max_w=1490))
    p.append(f'<line x1="0" y1="206" x2="{W}" y2="206" stroke="{RULE}" stroke-width="1.6"/>')

    # Step 2: Matrix Associativity with EVERY SINGLE MATRIX SHAPE BOLDLY LABELED!
    p.append(f'<text x="0" y="242" font-family="Inter,sans-serif" font-size="19.5" font-weight="800" fill="{PLUM}">2. Matrix associativity: drop N×N → O(N·D·d)</text>')
    p.append(TX.place("s09_assoc", 476, 238, scale=2.1, align="left", valign="mid"))

    ym, bh = 278, 174
    # Left: ( Q[N×d] · K^T[d×N] ) = [N×N] · V[N×d]
    p.append(f'<text x="2" y="{ym+118}" font-family="Inter,sans-serif" font-size="102" font-weight="200" fill="{ARROW}">(</text>')
    p.append(f'<rect x="40" y="{ym}" width="48" height="{bh}" rx="4" fill="#FFFFFF" stroke="{INK}" stroke-width="1.8"/>')
    p.append(TX.place("s09_Q", 64, ym + bh / 2, scale=2.2, align="center", valign="mid"))
    p.append(f'<text x="64" y="{ym+bh+26}" text-anchor="middle" font-family="Inter,sans-serif" font-size="17" font-weight="800" fill="{INK}">N × d</text>')

    p.append(f'<text x="103" y="{ym+bh/2+8}" text-anchor="middle" font-family="Inter,sans-serif" font-size="24" fill="{MID}">·</text>')
    p.append(f'<rect x="118" y="{ym+62}" width="150" height="50" rx="4" fill="#FFFFFF" stroke="{INK}" stroke-width="1.8"/>')
    p.append(TX.place("s09_KT", 193, ym + bh / 2, scale=2.0, align="center", valign="mid"))
    p.append(f'<text x="193" y="{ym+138}" text-anchor="middle" font-family="Inter,sans-serif" font-size="17" font-weight="800" fill="{INK}">d × N</text>')
    p.append(f'<text x="276" y="{ym+118}" font-family="Inter,sans-serif" font-size="102" font-weight="200" fill="{ARROW}">)</text>')

    p.append(f'<text x="320" y="{ym+bh/2+8}" text-anchor="middle" font-family="Inter,sans-serif" font-size="24" font-weight="800" fill="{MID}">=</text>')
    p.append(f'<rect x="346" y="{ym}" width="174" height="{bh}" rx="6" fill="{MIST}" stroke="{MUTED_INK}" stroke-width="2.2" stroke-dasharray="6 4"/>')
    p.append(f'<text x="433" y="{ym+78}" text-anchor="middle" class="svg-serif" font-size="38" font-weight="600" fill="{MUTED_INK}">N × N</text>')
    p.append(f'<text x="433" y="{ym+114}" text-anchor="middle" font-family="Inter,sans-serif" font-size="17.5" font-weight="800" fill="{MUTED_INK}">O(N²d) wall</text>')
    p.append(f'<text x="433" y="{ym+bh+26}" text-anchor="middle" font-family="Inter,sans-serif" font-size="16.5" font-weight="700" fill="{MUTED_INK}">1M × 1M matrix</text>')

    p.append(f'<text x="536" y="{ym+bh/2+8}" text-anchor="middle" font-family="Inter,sans-serif" font-size="24" fill="{MID}">·</text>')
    p.append(f'<rect x="552" y="{ym}" width="48" height="{bh}" rx="4" fill="#FFFFFF" stroke="{INK}" stroke-width="1.8"/>')
    p.append(TX.place("s09_V", 576, ym + bh / 2, scale=2.2, align="center", valign="mid"))
    p.append(f'<text x="576" y="{ym+bh+26}" text-anchor="middle" font-family="Inter,sans-serif" font-size="17" font-weight="800" fill="{INK}">N × d</text>')

    # Reorder Arrow
    p.append(f'<line x1="622" y1="{ym+bh/2}" x2="710" y2="{ym+bh/2}" stroke="{PLUM}" stroke-width="3.2"/>')
    p.append(f'<polyline points="698,{ym+bh/2-10} 712,{ym+bh/2} 698,{ym+bh/2+10}" fill="none" stroke="{PLUM}" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>')
    p.append(f'<text x="666" y="{ym+bh/2-18}" text-anchor="middle" font-family="Inter,sans-serif" font-size="16.5" font-weight="800" font-style="italic" fill="{PLUM}">reorder</text>')

    # Right: Φ(Q)[N×D] · ( Φ(K)^T[D×N] · V[N×d] ) = S[D×d] — ALL SHAPES LABELED!
    rx = 734
    p.append(f'<rect x="{rx}" y="{ym}" width="72" height="{bh}" rx="4" fill="#FFFFFF" stroke="{INK}" stroke-width="1.8"/>')
    p.append(TX.place("s09_pQ", rx + 36, ym + bh / 2, scale=1.75, align="center", valign="mid"))
    p.append(f'<text x="{rx+36}" y="{ym+bh+26}" text-anchor="middle" font-family="Inter,sans-serif" font-size="17" font-weight="800" fill="{PLUM}">N × D</text>')

    p.append(f'<text x="{rx+90}" y="{ym+bh/2+8}" text-anchor="middle" font-family="Inter,sans-serif" font-size="24" fill="{MID}">·</text>')
    p.append(f'<text x="{rx+104}" y="{ym+118}" font-family="Inter,sans-serif" font-size="102" font-weight="200" fill="{PLUM}">(</text>')

    # Φ(K)^T with BOLD D × N shape!
    p.append(f'<rect x="{rx+140}" y="{ym+58}" width="166" height="58" rx="4" fill="{LAV_SOFT}" stroke="{PLUM}" stroke-width="2.0"/>')
    p.append(TX.place("s09_pKT", rx + 223, ym + bh / 2, scale=1.82, align="center", valign="mid"))
    p.append(f'<text x="{rx+223}" y="{ym+144}" text-anchor="middle" font-family="Inter,sans-serif" font-size="18.5" font-weight="800" fill="{PLUM}">D × N</text>')

    p.append(f'<text x="{rx+322}" y="{ym+bh/2+8}" text-anchor="middle" font-family="Inter,sans-serif" font-size="24" fill="{PLUM}">·</text>')

    # V with BOLD N × d shape!
    p.append(f'<rect x="{rx+338}" y="{ym}" width="54" height="{bh}" rx="4" fill="{LAV_SOFT}" stroke="{PLUM}" stroke-width="2.0"/>')
    p.append(TX.place("s09_V", rx + 365, ym + bh / 2, scale=2.2, align="center", valign="mid"))
    p.append(f'<text x="{rx+365}" y="{ym+bh+26}" text-anchor="middle" font-family="Inter,sans-serif" font-size="18.5" font-weight="800" fill="{PLUM}">N × d</text>')

    p.append(f'<text x="{rx+400}" y="{ym+118}" font-family="Inter,sans-serif" font-size="102" font-weight="200" fill="{PLUM}">)</text>')

    # = S [D × d] -> O(N D d)
    p.append(f'<text x="{rx+448}" y="{ym+bh/2+8}" text-anchor="middle" font-family="Inter,sans-serif" font-size="24" font-weight="800" fill="{INK}">⇒</text>')
    p.append(f'<rect x="{rx+480}" y="{ym+36}" width="102" height="102" rx="8" fill="{PLUM}"/>')
    p.append(TX.place("s09_Swhite", rx + 531, ym + bh / 2, scale=3.6, align="center", valign="mid"))
    p.append(f'<text x="{rx+531}" y="{ym+164}" text-anchor="middle" font-family="Inter,sans-serif" font-size="18.5" font-weight="800" fill="{INK}">S : D × d</text>')
    p.append(f'<text x="{rx+531}" y="{ym+194}" text-anchor="middle" font-family="Inter,sans-serif" font-size="18.5" font-weight="800" fill="{PLUM}">O(N·D·d) = O(N)</text>')
    p.append(f'<text x="{rx+223}" y="{ym+170}" text-anchor="middle" font-family="Inter,sans-serif" font-size="16" font-weight="800" fill="{PLUM}">(N collapses)</text>')

    # Step 3: Additive RNN / Outer-Product Sum (HUGE!)
    p.append(f'<line x1="0" y1="510" x2="{W}" y2="510" stroke="{RULE}" stroke-width="1.6"/>')
    p.append(f'<text x="0" y="548" font-family="Inter,sans-serif" font-size="19.5" font-weight="800" fill="{PLUM}">3. Equivalent additive RNN state — and its fatal flaw</text>')
    p.append(TX.place("s09_rnn", 0, 624, scale=2.75, align="left", valign="mid", max_w=975))
    p.append(f'<rect x="1008" y="576" width="496" height="92" rx="8" fill="{MIST}" stroke="{MUTED_INK}" stroke-width="1.8"/>')
    p.append(f'<text letter-spacing="0.3" x="1256" y="614" text-anchor="middle" class="svg-serif" font-size="21.5" font-weight="500" fill="{MUTED_INK}">仅做盲目外积累加</text>')
    p.append(f'<text letter-spacing="0.3" x="1256" y="648" text-anchor="middle" class="svg-serif" font-size="19.5" fill="{BODY}">旧键无法擦除，重复背景无限累加</text>')
    p.append("</svg>")
    return "\n".join(p)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 10 [REBUILT]: DELTA RULE — KDA (KIMI LINEAR) & GATED DELTANET VIA TTT
# ZERO EMPTY HOLLOW BOXES! MASSIVE FULL-WIDTH EQUATIONS!
# ══════════════════════════════════════════════════════════════════════════════
def svg_10_delta_rule() -> str:
    W, H = 1504, 600
    p = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']

    # Row 1 (y=0..150): Online TTT Regression Objective
    p.append(f'<rect x="0" y="0" width="{W}" height="148" rx="8" fill="#FAF9FC" stroke="{RULE}" stroke-width="1.6"/>')
    p.append(f'<rect x="0" y="0" width="7" height="148" rx="2" fill="{PLUM}"/>')
    p.append(f'<text x="32" y="38" font-family="Inter,sans-serif" font-size="19" font-weight="800" fill="{PLUM}">1. Test-Time Training (TTT) view: treat memory state S as fast weights</text>')
    p.append(TX.place("s10_ttt_obj", 32, 98, scale=3.1, align="left", valign="mid", max_w=730))
    p.append(f'<text letter-spacing="0.3" x="804" y="88" class="svg-serif" font-size="21" font-weight="500" fill="{INK}">在线联想记忆回归目标</text>')
    p.append(f'<text letter-spacing="0.3" x="804" y="122" class="svg-serif" font-size="19" fill="{MID}">每到来一个 token (k<tspan font-size="13" dy="4">t</tspan><tspan dy="-4">, v</tspan><tspan font-size="13" dy="4">t</tspan><tspan dy="-4">)，更新 S 使 Sᵀφ(k</tspan><tspan font-size="13" dy="4">t</tspan><tspan dy="-4">) ≈ v</tspan><tspan font-size="13" dy="4">t</tspan><tspan dy="-4"></tspan></text>')

    # Row 2 (y=172..460): 1-Step Online SGD = Delta Rule (MASSIVE CENTERPIECE!)
    p.append(f'<rect x="0" y="172" width="{W}" height="288" rx="8" fill="{LAV_SOFT}" stroke="{PLUM}" stroke-width="2.4"/>')
    p.append(f'<text x="32" y="212" font-family="Inter,sans-serif" font-size="19.5" font-weight="800" fill="{PLUM_DARK}">2. One step of online SGD = Delta Rule  (Read → Erase old error → Write new value)</text>')
    p.append(TX.place("s10_ttt_sgd", 752, 298, scale=2.95, align="center", valign="mid", max_w=1430))
    p.append(f'<line x1="32" y1="368" x2="1472" y2="368" stroke="{LAV_BORDER}" stroke-width="1.4"/>')
    p.append(f'<text x="32" y="422" font-family="Inter,sans-serif" font-size="19.5" font-weight="800" fill="{MID}">Householder form:</text>')
    p.append(TX.place("s10_ttt_hh", 232, 416, scale=2.75, align="left", valign="mid", max_w=740))
    p.append(f'<text letter-spacing="0.3" x="994" y="422" class="svg-serif" font-size="19.5" font-weight="500" fill="{PLUM_DARK}">先沿 φ<tspan font-size="13" dy="4">t</tspan><tspan dy="-4"> 方向擦除旧记忆，再精准写入新值</tspan></text>')

    # Row 3 (y=486..592): Direct Contrast Strip
    p.append(f'<rect x="0" y="486" width="600" height="106" rx="8" fill="#FFFFFF" stroke="{RULE}" stroke-width="1.6"/>')
    p.append(f'<text x="26" y="520" font-family="Inter,sans-serif" font-size="17" font-weight="800" fill="{MUTE}">ADDITIVE LINEAR ATTENTION</text>')
    p.append(TX.place("s10_add_short", 26, 562, scale=2.25, align="left", valign="mid"))
    p.append(f'<text letter-spacing="0.3" x="330" y="566" class="svg-serif" font-size="18.5" font-weight="500" fill="{MUTED_INK}">盲目叠加 · 无擦除</text>')

    p.append(f'<rect x="632" y="486" width="872" height="106" rx="8" fill="#FFFFFF" stroke="{PLUM}" stroke-width="2.0"/>')
    p.append(f'<text x="658" y="520" font-family="Inter,sans-serif" font-size="17" font-weight="800" fill="{PLUM}">DELTA RULE (KDA · GATED DELTANET)</text>')
    p.append(TX.place("s10_delta_short", 658, 562, scale=2.25, align="left", valign="mid", max_w=540))
    p.append(f'<text letter-spacing="0.3" x="1220" y="566" class="svg-serif" font-size="18.5" font-weight="500" fill="{PLUM}">读旧值 · 擦误差 · 写入</text>')
    p.append("</svg>")
    return "\n".join(p)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 11 [SPLIT A]: GLOBAL UNORDERED LEAST-SQUARES OBJECTIVE (NO REG YET!)
# ══════════════════════════════════════════════════════════════════════════════
def svg_11_global_objective() -> str:
    W, H = 1504, 684
    p = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']

    # Top Compact Contrast Row (y=0..204)
    p.append(f'<rect x="0" y="0" width="728" height="202" rx="8" fill="#FFFFFF" stroke="{RULE}" stroke-width="1.8"/>')
    p.append(f'<text x="28" y="38" font-family="Inter,sans-serif" font-size="21" font-weight="800" fill="{MID}">LLM · 1D Causal Streaming TTT</text>')
    p.append(f'<text letter-spacing="0.3" x="28" y="68" class="svg-serif" font-size="18.5" fill="{MID}">写入 t 时刻看不见未来 token → 被迫串行单步 SGD</text>')
    ny = 138
    for i in range(5):
        nx = 68 + i * 124
        is_past = i < 3
        p.append(f'<circle cx="{nx}" cy="{ny}" r="24" fill="{PLUM if is_past else "#FFFFFF"}" stroke="{PLUM if is_past else "#B8B4C4"}" stroke-width="2" stroke-dasharray="{"none" if is_past else "4 3"}"/>')
        p.append(f'<text x="{nx}" y="{ny+6}" text-anchor="middle" font-family="Inter,sans-serif" font-size="17" font-weight="700" fill="{"#FFFFFF" if is_past else MUTE}">t{i+1}</text>')
        if i < 4:
            p.append(f'<line x1="{nx+28}" y1="{ny}" x2="{nx+94}" y2="{ny}" stroke="{PLUM if i<2 else ARROW}" stroke-width="2"/>')
            p.append(f'<polyline points="{nx+85},{ny-6} {nx+95},{ny} {nx+85},{ny+6}" fill="none" stroke="{PLUM if i<2 else ARROW}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>')
    p.append(f'<line x1="378" y1="96" x2="378" y2="180" stroke="{MUTED_INK}" stroke-width="2.2" stroke-dasharray="5 4"/>')

    p.append(f'<rect x="776" y="0" width="728" height="202" rx="8" fill="{LAV_SOFT}" stroke="{PLUM}" stroke-width="2.2"/>')
    p.append(f'<text x="804" y="38" font-family="Inter,sans-serif" font-size="21" font-weight="800" fill="{PLUM}">3D Multi-View · Unordered Bidirectional Set</text>')
    p.append(f'<text letter-spacing="0.3" x="804" y="68" class="svg-serif" font-size="18.5" font-weight="500" fill="{BODY}">全视角 L 个 token 同时可见且置换不变 → 全局一步求解</text>')
    gcx, gcy, gr = 928, 138, 48
    pts = [(gcx + gr * math.cos(math.radians(-90 + i * 72)), gcy + gr * math.sin(math.radians(-90 + i * 72))) for i in range(5)]
    for i in range(5):
        for j in range(i + 1, 5):
            p.append(f'<line x1="{pts[i][0]:.1f}" y1="{pts[i][1]:.1f}" x2="{pts[j][0]:.1f}" y2="{pts[j][1]:.1f}" stroke="{PLUM}" stroke-width="1.4" stroke-opacity="0.38"/>')
    for i, (px, py) in enumerate(pts):
        p.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="16" fill="{PLUM}"/>')
        p.append(f'<text x="{px:.1f}" y="{py+5:.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="13.5" font-weight="700" fill="#FFFFFF">V{i+1}</text>')
    p.append(f'<text x="1038" y="128" font-family="Inter,sans-serif" font-size="19.5" font-weight="800" fill="{PLUM}">No causal mask · No order bias</text>')
    p.append(f'<text letter-spacing="0.3" x="1038" y="160" class="svg-serif" font-size="18.5" fill="{BODY}">直接把在线 TTT 升级为全局联立优化</text>')

    # Centerpiece HUGE Global Objective (y=236..478, NO Weight Decay Yet!)
    p.append(f'<rect x="0" y="236" width="{W}" height="236" rx="8" fill="#FAF9FC" stroke="{PLUM}" stroke-width="2.4"/>')
    p.append(f'<text x="34" y="278" font-family="Inter,sans-serif" font-size="20" font-weight="800" fill="{PLUM}">Global Bidirectional Least-Squares Objective (all L tokens jointly, exact form)</text>')
    p.append(TX.place("s11_global_obj", 752, 376, scale=3.3, align="center", valign="mid", max_w=1424))

    # Bottom Normal Equation Derivation (y=504..674)
    p.append(f'<rect x="0" y="504" width="{W}" height="170" rx="8" fill="#FFFFFF" stroke="{RULE}" stroke-width="1.8"/>')
    p.append(f'<text x="34" y="544" font-family="Inter,sans-serif" font-size="19" font-weight="800" fill="{MID}">First-order optimality condition (strictly convex quadratic → exact normal equation)</text>')
    p.append(TX.place("s11_normal", 752, 616, scale=2.95, align="center", valign="mid", max_w=1430))
    p.append("</svg>")
    return "\n".join(p)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 12 [SPLIT B]: OUR CLOSED-FORM SOLVE VS. LLM DELTA RULE (CIRCLE GRAM!)
# ══════════════════════════════════════════════════════════════════════════════
def svg_12_compare_gram() -> str:
    W, H = 1504, 684
    p = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']

    # ─── TOP PANEL: OUR GLOBAL CLOSED-FORM SOLUTION (y=6..268) ───
    p.append(f'<rect x="0" y="6" width="{W}" height="260" rx="8" fill="{LAV_SOFT}" stroke="{PLUM}" stroke-width="2.6"/>')
    p.append(f'<text x="34" y="48" font-family="Inter,sans-serif" font-size="21.5" font-weight="800" fill="{PLUM_DARK}">Ours · Global Closed-Form Bidirectional Solution (exact solve of global TTT)</text>')

    eq1_y = 160
    sc_big = 3.85
    p.append(TX.place("s12_ours_lhs", 110, eq1_y, scale=sc_big, align="left", valign="mid"))
    lhs_w, _ = TX.size("s12_ours_lhs", sc_big)

    gx_left = 110 + lhs_w + 38
    gw, gh = TX.size("s12_ours_gram", sc_big)
    gx_c = gx_left + gw / 2 + 24
    # Bold sharp-cornered Plum Highlight Frame around (Phi^T Phi)^{-1}!
    p.append(f'<rect x="{gx_left:.1f}" y="{eq1_y - gh/2 - 22:.1f}" width="{gw + 48:.1f}" height="{gh + 44:.1f}" rx="4" fill="#FFFFFF" stroke="{PLUM}" stroke-width="3.6"/>')
    p.append(TX.place("s12_ours_gram", gx_c, eq1_y, scale=sc_big, align="center", valign="mid"))

    rhs_x = gx_left + gw + 74
    p.append(TX.place("s12_ours_rhs", rhs_x, eq1_y, scale=sc_big, align="left", valign="mid"))
    rhs_w, _ = TX.size("s12_ours_rhs", sc_big)

    # Right-side annotation badge
    bx = rhs_x + rhs_w + 68
    p.append(f'<text x="{bx:.1f}" y="136" font-family="Inter,sans-serif" font-size="22" font-weight="800" fill="{PLUM}">Explicit Inverse Gram</text>')
    p.append(f'<text letter-spacing="0.3" x="{bx:.1f}" y="170" class="svg-serif" font-size="20" font-weight="500" fill="{BODY}">单步 256×256 Cholesky 求解</text>')
    p.append(f'<text x="{bx:.1f}" y="202" font-family="Inter,sans-serif" font-size="18.5" font-weight="700" fill="{PLUM}">&lt; 0.15 ms · 严格 O(N) · 置换不变</text>')

    # ─── BOTTOM PANEL: LLM ADDITIVE & STREAMING DELTA RULE (y=386..608) ───
    p.append(f'<rect x="0" y="386" width="{W}" height="222" rx="8" fill="#FFFFFF" stroke="#B6B4C2" stroke-width="2.0"/>')
    p.append(f'<text x="34" y="428" font-family="Inter,sans-serif" font-size="21.5" font-weight="800" fill="{MID}">LLM Linear Attention · Additive Sum &amp; 1-Step Streaming Delta Rule</text>')

    eq2_y = 524
    p.append(TX.place("s12_llm_add", 110, eq2_y, scale=sc_big, align="left", valign="mid"))
    # Dashed red missing-slot box aligned directly under (Phi^T Phi)^{-1}!
    p.append(f'<rect x="{gx_left:.1f}" y="{eq2_y - 42:.1f}" width="{gw + 48:.1f}" height="84" rx="4" fill="{MIST}" stroke="{MUTED_INK}" stroke-width="2.4" stroke-dasharray="7 5"/>')
    p.append(TX.place("s12_llm_eye", gx_c, eq2_y - 6, scale=3.1, align="center", valign="mid"))
    p.append(f'<text x="{gx_c:.1f}" y="{eq2_y + 30:.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="14.5" font-weight="800" fill="{MUTED_INK}">MISSING (ΦᵀΦ)⁻¹</text>')
    p.append(TX.place("s12_llm_rhs", rhs_x, eq2_y, scale=sc_big, align="left", valign="mid"))

    # ─── MIDDLE BRIDGE: CLEAN ZERO-TEXT-CROSSING POINTER! ───
    p.append(f'<line x1="{gx_c:.1f}" y1="{eq1_y + gh/2 + 22:.1f}" x2="{gx_c:.1f}" y2="386" stroke="{PLUM}" stroke-width="3.2" stroke-dasharray="7 5"/>')
    p.append(f'<polygon points="{gx_c-9:.1f},376 {gx_c+9:.1f},376 {gx_c:.1f},388" fill="{PLUM}"/>')
    p.append(f'<line x1="{gx_c:.1f}" y1="446" x2="{gx_c:.1f}" y2="{eq2_y - 48:.1f}" stroke="{PLUM}" stroke-width="2.8" stroke-dasharray="5 4"/>')
    p.append(f'<polygon points="{gx_c-8:.1f},{eq2_y-52:.1f} {gx_c+8:.1f},{eq2_y-52:.1f} {gx_c:.1f},{eq2_y-42:.1f}" fill="{PLUM}"/>')
    p.append(f'<rect x="{gx_c + 26:.1f}" y="294" width="676" height="62" rx="6" fill="#FFFFFF" stroke="{PLUM}" stroke-width="2.2"/>')
    p.append(f'<text letter-spacing="0.3" x="{gx_c + 364:.1f}" y="333" text-anchor="middle" class="svg-serif" font-size="22.5" font-weight="500" fill="{PLUM}">核心差异：多出显式逆 Gram 白化矩阵 (ΦᵀΦ)⁻¹</text>')

    # Streaming Delta Rule equation aligned neatly to the right
    p.append(f'<line x1="{bx - 24:.1f}" y1="454" x2="{bx - 24:.1f}" y2="588" stroke="{RULE}" stroke-width="1.6"/>')
    p.append(f'<text x="{bx:.1f}" y="476" font-family="Inter,sans-serif" font-size="17" font-weight="800" fill="{MUTE}">1-STEP STREAMING DELTA RULE</text>')
    p.append(TX.place("s12_llm_rec", bx, 526, scale=2.15, align="left", valign="mid", max_w=W - bx - 26))
    p.append(f'<text letter-spacing="0.3" x="{bx:.1f}" y="574" class="svg-serif" font-size="18" fill="{MID}">串行单步近似，无法一步消去跨视角键相关性</text>')

    # Bottom Punchline Banner (y=624..682)
    p.append(f'<rect x="0" y="624" width="{W}" height="56" rx="6" fill="#FAF9FC" stroke="{RULE}" stroke-width="1.4"/>')
    p.append(f'<text letter-spacing="0.3" x="32" y="660" class="svg-serif" font-size="20.5" font-weight="500" fill="{INK}">等价条件：仅当所有键严格正交</text>')
    p.append(TX.place("s12_orth", 336, 653, scale=2.1, align="left", valign="mid"))
    p.append(f'<text letter-spacing="0.3" x="444" y="660" class="svg-serif" font-size="20.5" font-weight="500" fill="{INK}">时两者重合 — 下面以 100× 白墙具体计算对比差距</text>')
    p.append("</svg>")
    return "\n".join(p)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 13 [100% REBUILT — PURE CALCULATION! 2x101 EXPLICIT MATRIX, v=1 vs v=2]
# ZERO CARTOONS! SHARP RECTILINEAR BRACKETS! FULL STEP-BY-STEP ARITHMETIC!
# ══════════════════════════════════════════════════════════════════════════════
def svg_13_whitewall_calc() -> str:
    W, H = 1504, 684
    p = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']

    # Row 1 (y=0..186): Explicit 2 x 101 Matrix Setup with Rectilinear Square Bracket (3 clean aligned pieces!)
    p.append(f'<rect x="0" y="0" width="{W}" height="186" rx="4" fill="#FAF9FC" stroke="{INK}" stroke-width="1.8"/>')
    p.append(f'<text letter-spacing="0.3" x="28" y="34" class="svg-serif" font-size="19.5" font-weight="500" fill="{INK}">Step 0 · 场景设定：100 个完全相同的白墙 token (k<tspan font-size="13" dy="4">w</tspan><tspan dy="-4"> = [1, 0]ᵀ, v = 1) + 1 个前景角点 (k</tspan><tspan font-size="13" dy="4">f</tspan><tspan dy="-4"> = [1, 1]ᵀ, v = 2)</tspan></text>')
    s13_sc = 2.02
    w_kt, _ = TX.size("s13_kt", s13_sc)
    w_v, _ = TX.size("s13_v", s13_sc)
    w_q, _ = TX.size("s13_q", s13_sc)
    gap13 = 44.0
    if w_kt + w_v + w_q + 2 * gap13 > W - 48:
        s13_sc *= (W - 48 - 2 * gap13) / (w_kt + w_v + w_q)
        w_kt, _ = TX.size("s13_kt", s13_sc)
        w_v, _ = TX.size("s13_v", s13_sc)
        w_q, _ = TX.size("s13_q", s13_sc)
    x13 = (W - (w_kt + w_v + w_q + 2 * gap13)) / 2.0
    p.append(TX.place("s13_kt", x13, 114, scale=s13_sc, align="left", valign="mid"))
    p.append(TX.place("s13_v", x13 + w_kt + gap13, 114, scale=s13_sc, align="left", valign="mid"))
    p.append(TX.place("s13_q", x13 + w_kt + w_v + 2 * gap13, 114, scale=s13_sc, align="left", valign="mid"))

    # Row 2 (y=204..344): Explicit Computation of K^T V and 2x2 Gram Matrix (K^T K)^{-1}
    p.append(f'<rect x="0" y="204" width="600" height="140" rx="4" fill="#FFFFFF" stroke="{RULE}" stroke-width="1.8"/>')
    p.append(f'<text x="26" y="236" font-family="Inter,sans-serif" font-size="17" font-weight="800" fill="{MID}">STEP 1A · OUTER-PRODUCT SUM (KᵀV)</text>')
    p.append(TX.place("s13_ktv", 300, 294, scale=2.12, align="center", valign="mid", max_w=556))

    p.append(f'<rect x="626" y="204" width="878" height="140" rx="4" fill="{LAV_SOFT}" stroke="{PLUM}" stroke-width="2.2"/>')
    p.append(f'<text x="652" y="236" font-family="Inter,sans-serif" font-size="17" font-weight="800" fill="{PLUM}">STEP 1B · 2×2 GRAM MATRIX &amp; EXACT INVERSE (det = 100)</text>')
    p.append(TX.place("s13_gram", 1065, 294, scale=2.12, align="center", valign="mid", max_w=836))

    # Row 3 (y=364..582): Side-by-Side Query Result — WITHOUT vs WITH (K^T K)^{-1}
    # Left: WITHOUT Inverse Gram (102 vs 1 explosion!)
    p.append(f'<rect x="0" y="364" width="734" height="218" rx="4" fill="{MIST}" stroke="{MUTED_INK}" stroke-width="2.2"/>')
    p.append(f'<text x="28" y="400" font-family="Inter,sans-serif" font-size="20" font-weight="800" fill="{MUTED_INK}">Without (KᵀK)⁻¹  ·  Additive Linear Attention  (S = KᵀV)</text>')
    p.append(TX.place("s13_no_gram", 367, 480, scale=2.15, align="center", valign="mid", max_w=688))
    p.append(f'<text letter-spacing="0.3" x="28" y="556" class="svg-serif" font-size="19.5" font-weight="500" fill="{MUTED_INK}">✗  查白墙直接爆成 102（目标 = 1）；即使归一化，前景也淹没成 1.02</text>')

    # Right: WITH Inverse Gram (EXACT 1 and EXACT 2!)
    p.append(f'<rect x="762" y="364" width="742" height="218" rx="4" fill="{LAV_SOFT}" stroke="{PLUM}" stroke-width="2.6"/>')
    p.append(f'<text x="790" y="400" font-family="Inter,sans-serif" font-size="20" font-weight="800" fill="{PLUM}">With (KᵀK)⁻¹  ·  Exact Closed-Form Bi-Delta  (S* = (KᵀK)⁻¹ KᵀV)</text>')
    p.append(TX.place("s13_with_gram", 1133, 480, scale=2.12, align="center", valign="mid", max_w=698))
    p.append(f'<text letter-spacing="0.3" x="790" y="556" class="svg-serif" font-size="19.5" font-weight="500" fill="{PLUM}">✓  查白墙精确得 1、查前景精确得 2 — 100× 重复碰撞完全消除</text>')

    # Row 4 (y=600..680): Orthogonal-Key Assumption Insight Banner!
    p.append(f'<rect x="0" y="600" width="{W}" height="80" rx="4" fill="#FAF9FC" stroke="{PLUM}" stroke-width="2.0"/>')
    p.append(f'<rect x="0" y="600" width="8" height="80" fill="{PLUM}"/>')
    p.append(f'<text letter-spacing="0.3" x="28" y="633" class="svg-serif" font-size="20" font-weight="500" fill="{INK}">本质结论：仅在正交键假设</text>')
    p.append(TX.place("s13_orth_eq", 274, 626, scale=2.05, align="left", valign="mid"))
    p.append(f'<text letter-spacing="0.3" x="372" y="633" class="svg-serif" font-size="20" font-weight="500" fill="{INK}">下两者才等价 — 这是 TTT 理论推导常用但现实三维中显然不成立的假设；</text>')
    p.append(f'<text letter-spacing="0.3" x="28" y="666" class="svg-serif" font-size="19" font-weight="500" fill="{PLUM}">Bi-Delta 通过显式乘以 (KᵀK)⁻¹ 直接弥补了非正交键碰撞（TUM 无纹理白墙实测：ATE 11.31 → 10.06 cm，8/8 指标超 VGGT-1B）。</text>')
    p.append("</svg>")
    return "\n".join(p)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 14 [100% REBUILT — ZERO JARGON! PLAIN PROBLEM -> MECHANISM -> EFFECT]
# ══════════════════════════════════════════════════════════════════════════════
def svg_14_full_objective() -> str:
    W, H = 1504, 684
    p = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']

    sc = 2.88
    ey = 66.0
    pieces = [
        ("s14_p_min", None, 0, 18, ""),
        ("s14_p_invL", "ink", 15, 15, "①"),
        ("s14_p_sum", None, 0, 13, ""),
        ("s14_p_beta", "plum", 15, 15, "②"),
        ("s14_p_phi", None, 0, 11, ""),
        ("s14_p_vc", "plum_dark", 15, 13, "③"),
        ("s14_p_plus", None, 0, 13, ""),
        ("s14_p_lam", "plum", 15, 13, "②"),
        ("s14_p_end", None, 0, 0, ""),
    ]
    total_w = sum(TX.size(k, sc)[0] + (2 * px if b else 0) + g for k, b, px, g, _ in pieces)
    if total_w > W - 20:
        sc *= (W - 20) / total_w
        total_w = sum(TX.size(k, sc)[0] + (2 * px if b else 0) + g for k, b, px, g, _ in pieces)

    cur_x = (W - total_w) / 2.0
    anchors: dict[str, tuple[float, float]] = {}

    for k, box, pad_x, gap, badge in pieces:
        tw, _ = TX.size(k, sc)
        if box:
            bw, bh = tw + 2 * pad_x, 94.0
            by0 = ey - bh / 2.0
            fc = LAV_SOFT if box in ("plum", "plum_dark") else "#F7F7FA"
            stc = PLUM_DARK if box == "plum_dark" else (PLUM if box == "plum" else INK)
            p.append(f'<rect x="{cur_x:.1f}" y="{by0:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4" fill="{fc}" stroke="{stc}" stroke-width="2.4"/>')
            cx = cur_x + bw / 2.0
            p.append(TX.place(k, cx, ey, scale=sc, align="center", valign="mid"))
            # Small crisp number tag at top-right corner of framed piece
            p.append(f'<circle cx="{cur_x+bw-2:.1f}" cy="{by0+2:.1f}" r="14" fill="{stc}"/>')
            p.append(f'<text x="{cur_x+bw-2:.1f}" y="{by0+7:.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="14" font-weight="800" fill="#FFFFFF">{badge}</text>')
            anchors[k] = (cx, by0 + bh)
            cur_x += bw + gap
        else:
            p.append(TX.place(k, cur_x, ey, scale=sc, align="left", valign="mid"))
            cur_x += tw + gap

    bx_invL, by_invL = anchors["s14_p_invL"]
    bx_beta, by_beta = anchors["s14_p_beta"]
    bx_vc, by_vc = anchors["s14_p_vc"]
    bx_lam, by_lam = anchors["s14_p_lam"]

    # Clean non-crossing stepped connectors to Card 1 (① 1/L), Card 2 (② beta+Lambda), Card 3 (③ V-v_bar)
    p.append(f'<polyline points="{bx_invL:.1f},{by_invL:.1f} {bx_invL:.1f},146 238,146 238,182" fill="none" stroke="{INK}" stroke-width="2.2"/>')
    p.append(f'<circle cx="238" cy="184" r="5" fill="{INK}"/>')

    p.append(f'<polyline points="{bx_beta:.1f},{by_beta:.1f} {bx_beta:.1f},158 752,158 752,182" fill="none" stroke="{PLUM}" stroke-width="2.2"/>')
    p.append(f'<polyline points="{bx_lam:.1f},{by_lam:.1f} {bx_lam:.1f},140 752,140 752,158" fill="none" stroke="{PLUM}" stroke-width="1.8" stroke-dasharray="5 4"/>')
    p.append(f'<circle cx="752" cy="184" r="5" fill="{PLUM}"/>')

    p.append(f'<polyline points="{bx_vc:.1f},{by_vc:.1f} {bx_vc:.1f},150 1266,150 1266,182" fill="none" stroke="{PLUM}" stroke-width="2.2"/>')
    p.append(f'<circle cx="1266" cy="184" r="5" fill="{PLUM}"/>')

    # 3 Plain-Language, Mathematically Rigorous Cards (PROBLEM -> EXACT DERIVATION -> EFFECT!)
    cards = [
        (
            0, 488, INK, "#FFFFFF",
            "① 为什么要除以 L ？", "1 / L  防止长程正则失效",
            "若不除 L，把 L 提到逆外，等效正则",
            "缩成 (1/L)·Λ → 帧数暴涨时正则趋近失效",
            ("s14_f1_bad", "s14_f1_good"), 1.78,
            "引入 1/L 抵消长度尺度 → N=32 到 1,000 恒稳",
        ),
        (
            508, 488, PLUM, LAV_SOFT,
            "② 为什么加权重 β 和正则 Λ ？", "信息加权 + TTT Weight Decay",
            "把 S 看作测试时学习的快速权重：",
            "易过拟合单帧噪声，且背景 token 信息稀疏",
            ("s14_f2_a", "s14_f2_b"), 1.85,
            "β 优先写高信息特征；Weight Decay 抗噪防过拟合",
        ),
        (
            1016, 488, PLUM, "#FFFFFF",
            "③ 为什么要先减均值 v̄ ？", "对齐 Softmax 均值底座",
            "Bi-Delta 无分母且冻结 99.2% 权重仅蒸",
            "4,080 帧；不相关 query 归 0 且浪费容量",
            "s14_f3", 1.98,
            "0 代价补回 Softmax 均值底座，S 专注残差",
        ),
    ]
    for x, w, accent, bg, q_zh, title, prob1, prob2, fk, fs, eff in cards:
        p.append(f'<rect x="{x}" y="192" width="{w}" height="372" rx="8" fill="{bg}" stroke="{accent}" stroke-width="2.2"/>')
        p.append(f'<text letter-spacing="0.3" x="{x+26}" y="232" class="svg-serif" font-size="18.5" font-weight="500" fill="{accent}">{q_zh}</text>')
        p.append(f'<text letter-spacing="0.3" x="{x+26}" y="274" class="svg-serif" font-size="27" font-weight="500" fill="{INK}">{title}</text>')
        p.append(f'<line x1="{x+26}" y1="296" x2="{x+w-26}" y2="296" stroke="{RULE}" stroke-width="1.4"/>')

        # Problem (Crimson tag)
        p.append(f'<rect x="{x+26}" y="314" width="54" height="26" rx="4" fill="{MIST}" stroke="{MUTED_INK}" stroke-width="1.2"/>')
        p.append(f'<text letter-spacing="0.3" x="{x+53}" y="332" text-anchor="middle" class="svg-serif" font-size="14.5" font-weight="500" fill="{MUTED_INK}">问题</text>')
        p.append(f'<text letter-spacing="0.3" x="{x+92}" y="334" class="svg-serif" font-size="18" font-weight="500" fill="{BODY}">{prob1}</text>')
        p.append(f'<text letter-spacing="0.3" x="{x+26}" y="366" class="svg-serif" font-size="18" font-weight="500" fill="{BODY}">{prob2}</text>')

        # Clean compact math
        if isinstance(fk, tuple):
            p.append(TX.place(fk[0], x + w / 2, 418, scale=fs, align="center", valign="mid", max_w=w - 36))
            p.append(TX.place(fk[1], x + w / 2, 466, scale=fs + 0.16, align="center", valign="mid", max_w=w - 36))
        else:
            p.append(TX.place(fk, x + w / 2, 444, scale=fs, align="center", valign="mid", max_w=w - 36))

        # Effect
        p.append(f'<line x1="{x+26}" y1="500" x2="{x+w-26}" y2="500" stroke="{RULE}" stroke-width="1.2"/>')
        p.append(f'<text letter-spacing="0.3" x="{x+26}" y="538" class="svg-serif" font-size="18" font-weight="500" fill="{accent}">→  {eff}</text>')

    # Bottom Closed-Form Solution (CLEAN, NO CLUTTER!)
    p.append(f'<line x1="0" y1="590" x2="{W}" y2="590" stroke="{RULE}" stroke-width="1.6"/>')
    s_sc = 2.28
    w_s, _ = TX.size("s14_sol_S", s_sc)
    w_o, _ = TX.size("s14_sol_O", s_sc)
    gap_so = 68.0
    if w_s + gap_so + w_o > W - 24:
        s_sc *= (W - 24 - gap_so) / (w_s + w_o)
        w_s, _ = TX.size("s14_sol_S", s_sc)
        w_o, _ = TX.size("s14_sol_O", s_sc)
    x0_so = (W - (w_s + gap_so + w_o)) / 2.0
    p.append(TX.place("s14_sol_S", x0_so, 640, scale=s_sc, align="left", valign="mid"))
    p.append(f'<circle cx="{x0_so + w_s + gap_so / 2:.1f}" cy="640" r="4.5" fill="{PLUM}"/>')
    p.append(TX.place("s14_sol_O", x0_so + w_s + gap_so, 640, scale=s_sc, align="left", valign="mid"))
    p.append("</svg>")
    return "\n".join(p)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 16 [NEW]: ADDITIVE LINEAR OPERATOR SURVEY & WHY POLAFORMER BASELINE
# ══════════════════════════════════════════════════════════════════════════════
def svg_16_additive_baseline() -> str:
    W, H = 1504, 608
    p = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']

    # Left half: Clean Trillium comparison table of the 3 surveyed additive linear operators (0 .. 796)
    tw = 796
    p.append(f'<text x="0" y="24" font-family="Inter,sans-serif" font-size="21" font-weight="700" fill="{INK}">Surveyed additive linear operators (iso-data controlled)</text>')
    p.append(f'<text x="0" y="50" font-family="Inter,sans-serif" font-size="16" fill="{MID}">Identical 19L Spectral-5 · LoRA r = 16 · 5-scene zero-shot mean</text>')

    ty = 82
    p.append(f'<rect x="0" y="{ty}" width="{tw}" height="48" fill="{LAV_SOFT}"/>')
    p.append(f'<line x1="0" y1="{ty}" x2="{tw}" y2="{ty}" stroke="{LAV_BORDER}" stroke-width="1.6"/>')
    p.append(f'<line x1="0" y1="{ty+48}" x2="{tw}" y2="{ty+48}" stroke="{LAV_BORDER}" stroke-width="1.6"/>')
    p.append(f'<text x="18" y="{ty+30}" font-family="Inter,sans-serif" font-size="15.5" font-weight="800" fill="{PLUM_DARK}">Operator &amp; Feature Map</text>')
    p.append(f'<text x="516" y="{ty+30}" text-anchor="end" font-family="Inter,sans-serif" font-size="15.5" font-weight="800" fill="{PLUM_DARK}">ATE ↓</text>')
    p.append(f'<text x="614" y="{ty+30}" text-anchor="end" font-family="Inter,sans-serif" font-size="15.5" font-weight="800" fill="{PLUM_DARK}">Rot ↓</text>')
    p.append(f'<text x="720" y="{ty+30}" text-anchor="end" font-family="Inter,sans-serif" font-size="15.5" font-weight="800" fill="{PLUM_DARK}">AUC@30 ↑</text>')
    p.append(f'<text x="786" y="{ty+30}" text-anchor="end" font-family="Inter,sans-serif" font-size="15.5" font-weight="800" fill="{PLUM_DARK}">Cos ↑</text>')

    op_rows = [
        ("ELU+1", "ICML 2020 · φ(x) = ELU(x) + 1 (positive-only)", "7.88 cm", "2.13°", "86.94%", "0.787", False),
        ("Hedgehog", "ICLR 2024 · [exp(Wx), exp(−Wx)] Softmax mimic", "7.77 cm", "1.89°", "87.51%", "0.821", False),
        ("PolaFormer (Selected)", "ICLR 2025 · polarity-aware bipolar [ReLU(x), ReLU(−x)]", "7.23 cm", "1.89°", "88.21%", "0.822", True),
    ]
    row_h = 98
    for i, (name, desc, ate, rot, a30, cosv, hi) in enumerate(op_rows):
        ry = ty + 48 + i * row_h
        if hi:
            p.append(f'<rect x="0" y="{ry}" width="{tw}" height="{row_h+4}" fill="{LAV_SOFT}"/>')
            p.append(f'<rect x="0" y="{ry}" width="5" height="{row_h+4}" fill="{PLUM}"/>')
            p.append(f'<line x1="0" y1="{ry}" x2="{tw}" y2="{ry}" stroke="{PLUM}" stroke-width="1.5"/>')
            p.append(f'<line x1="0" y1="{ry+row_h+4}" x2="{tw}" y2="{ry+row_h+4}" stroke="{PLUM}" stroke-width="1.6"/>')
        else:
            p.append(f'<line x1="0" y1="{ry+row_h}" x2="{tw}" y2="{ry+row_h}" stroke="{RULE}" stroke-width="1.2"/>')
        p.append(f'<text x="18" y="{ry+40}" font-family="Inter,sans-serif" font-size="20" font-weight="800" fill="{PLUM_DARK if hi else INK}">{name}</text>')
        p.append(f'<text x="18" y="{ry+68}" font-family="Inter,sans-serif" font-size="14.5" font-weight="500" fill="{PLUM if hi else MUTE}">{desc}</text>')
        p.append(f'<text x="516" y="{ry+54}" text-anchor="end" font-family="Inter,sans-serif" font-size="18.5" font-weight="{800 if hi else 600}" fill="{PLUM if hi else MID}">{ate}</text>')
        p.append(f'<text x="614" y="{ry+54}" text-anchor="end" font-family="Inter,sans-serif" font-size="18.5" font-weight="{800 if hi else 500}" fill="{PLUM if hi else MID}">{rot}</text>')
        p.append(f'<text x="720" y="{ry+54}" text-anchor="end" font-family="Inter,sans-serif" font-size="18.5" font-weight="{800 if hi else 600}" fill="{PLUM if hi else INK}">{a30}</text>')
        p.append(f'<text x="786" y="{ry+54}" text-anchor="end" font-family="Inter,sans-serif" font-size="17" font-weight="{800 if hi else 500}" fill="{PLUM if hi else MUTE}">{cosv}</text>')

    # Bottom-left synthesis card: why PolaFormer is the exact right baseline
    p.append(f'<rect x="0" y="458" width="{tw}" height="134" rx="6" fill="{LAV_SOFT}" stroke="{LAV_BORDER}" stroke-width="1.5"/>')
    p.append(f'<rect x="0" y="458" width="5" height="134" rx="2" fill="{PLUM}"/>')
    p.append(f'<text x="26" y="490" font-family="Inter,sans-serif" font-size="14.5" font-weight="800" letter-spacing="0.8" fill="{PLUM}">WHY SELECT POLAFORMER AS THE ADDITIVE BASELINE</text>')
    p.append(f'<text letter-spacing="0.3" x="26" y="528" class="svg-serif" font-size="19.5" font-weight="600" fill="{INK}">① 同数据同预算下位姿与拟合全面最优（ATE 7.23 cm · AUC@30 88.21%）</text>')
    p.append(f'<text letter-spacing="0.3" x="26" y="564" class="svg-serif" font-size="18.5" fill="{BODY}">② 与 Bi-Delta 同样保留正负双极几何、唯独缺少逆 Gram 白化 → 精确隔离白化增益</text>')

    # Divider
    p.append(f'<line x1="836" y1="14" x2="836" y2="592" stroke="{RULE}" stroke-width="1.6"/>')

    # Right half: Clean dual bar comparison (ATE ↓ & AUC@30 ↑) (874 .. 1504)
    rx = 874
    p.append(f'<text x="{rx}" y="24" font-family="Inter,sans-serif" font-size="21" font-weight="700" fill="{INK}">5-Scene zero-shot comparison</text>')
    p.append(f'<text x="{rx}" y="50" font-family="Inter,sans-serif" font-size="16" fill="{MID}">PolaFormer leads on both trajectory error and pose accuracy</text>')

    # Sub-chart A (top right): Pose ATE (cm, ↓) horizontal bars (y = 94 .. 294)
    p.append(f'<text x="{rx}" y="94" font-family="Inter,sans-serif" font-size="17" font-weight="800" fill="{PLUM_DARK}">Trajectory ATE (cm, ↓ lower is better)</text>')
    bx0, bw_max = rx + 132, 392
    for i, (nm, val, col, hi) in enumerate([
        ("ELU+1", 7.88, "#D5D2DC", False),
        ("Hedgehog", 7.77, "#C2BACB", False),
        ("PolaFormer", 7.23, PLUM, True),
    ]):
        yy = 114 + i * 56
        w_bar = (val / 8.5) * bw_max
        p.append(f'<text x="{bx0-14}" y="{yy+25}" text-anchor="end" font-family="Inter,sans-serif" font-size="17.5" font-weight="{800 if hi else 600}" fill="{PLUM if hi else INK}">{nm}</text>')
        p.append(f'<rect x="{bx0}" y="{yy+2}" width="{w_bar:.1f}" height="34" rx="4" fill="{col}"/>')
        p.append(f'<text x="{bx0+w_bar+12:.1f}" y="{yy+26}" font-family="Inter,sans-serif" font-size="19" font-weight="800" fill="{PLUM if hi else MID}">{val:.2f} cm</text>')
    p.append(f'<line x1="{bx0}" y1="108" x2="{bx0}" y2="274" stroke="{INK}" stroke-width="1.5"/>')

    # Sub-chart B (bottom right): Pose AUC@30 (%, ↑) horizontal bars (y = 336 .. 536)
    p.append(f'<text x="{rx}" y="336" font-family="Inter,sans-serif" font-size="17" font-weight="800" fill="{PLUM_DARK}">Pose AUC@30 (%, ↑ higher is better)</text>')
    for i, (nm, val, col, hi) in enumerate([
        ("ELU+1", 86.94, "#D5D2DC", False),
        ("Hedgehog", 87.51, "#C2BACB", False),
        ("PolaFormer", 88.21, PLUM, True),
    ]):
        yy = 356 + i * 56
        # Scale nicely on [84, 90] so differences are visually honest & crisp (or [0, 100] with exact labels — use 0..100 scale!)
        w_bar = (val / 100.0) * bw_max
        p.append(f'<text x="{bx0-14}" y="{yy+25}" text-anchor="end" font-family="Inter,sans-serif" font-size="17.5" font-weight="{800 if hi else 600}" fill="{PLUM if hi else INK}">{nm}</text>')
        p.append(f'<rect x="{bx0}" y="{yy+2}" width="{w_bar:.1f}" height="34" rx="4" fill="{col}"/>')
        p.append(f'<text x="{bx0+w_bar+12:.1f}" y="{yy+26}" font-family="Inter,sans-serif" font-size="19" font-weight="800" fill="{PLUM if hi else MID}">{val:.2f}%</text>')
    p.append(f'<line x1="{bx0}" y1="350" x2="{bx0}" y2="516" stroke="{INK}" stroke-width="1.5"/>')

    # Crisp transition footer on right
    p.append(f'<text letter-spacing="0.3" x="{rx}" y="572" class="svg-serif" font-size="17.5" font-weight="500" fill="{PLUM}">下一步 → 将最强加性基线 PolaFormer 升至 16L (r=24) 与 Bi-Delta 决战</text>')

    p.append("</svg>")
    return "\n".join(p)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 17: CONTROLLED LINEAR OPERATOR ABLATION
# ══════════════════════════════════════════════════════════════════════════════
def svg_15_operator_ablation() -> str:
    W, H = 1504, 608
    p = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']
    p.append(f'<text x="0" y="24" font-family="Inter,sans-serif" font-size="21" font-weight="700" fill="{INK}">Stage-1 attention fit · 16L Rel-MSE (↓)</text>')
    p.append(f'<text x="0" y="50" font-family="Inter,sans-serif" font-size="16" fill="{MID}">Iso-data frozen VGGT-1B · identical 16 low-rank layers</text>')

    lx0, lw = 282, 390
    rows = [
        ("No Whitening", "diverged", 290.32, 1.00, "#D5D2DC", True, False),
        ("Bi-Delta + RMSNorm", "Cos 0.697", 0.4395, 0.86, "#C2BECB", False, False),
        ("PolaFormer (Additive)", "Cos 0.881", 0.2385, 0.47, SLATE, False, False),
        ("Bi-Delta (NoPE)", "Cos 0.960", 0.0729, 0.16, "#A69AB5", False, False),
        ("Bi-Delta (Softmax map)", "Cos 0.971", 0.0580, 0.13, "#927EA8", False, False),
        ('Bi-Delta (D<tspan font-size="12.5" dy="3">f</tspan><tspan dy="-3"> = 128)</tspan>', "Cos 0.973", 0.0533, 0.115, PLUM_MED, False, False),
        ('Bi-Delta (D<tspan font-size="12.5" dy="3">f</tspan><tspan dy="-3"> = 256)</tspan>', "Cos 0.985", 0.0309, 0.068, PLUM, False, True),
    ]
    for i, (name, sub, val, frac, col, is_brk, best) in enumerate(rows):
        ry = 76 + i * 74
        p.append(f'<text x="{lx0-16}" y="{ry+21}" text-anchor="end" font-family="Inter,sans-serif" font-size="18" font-weight="{800 if best else 700}" fill="{PLUM if best else INK}">{name}</text>')
        p.append(f'<text x="{lx0-16}" y="{ry+43}" text-anchor="end" font-family="Inter,sans-serif" font-size="15" font-weight="{700 if best else 500}" fill="{PLUM if best else MUTE}">{sub}</text>')
        bw = max(22.0, lw * frac)
        p.append(f'<rect x="{lx0}" y="{ry+6}" width="{bw:.1f}" height="36" rx="4" fill="{col}"/>')
        if is_brk:
            bx = lx0 + bw * 0.72
            p.append(f'<polygon points="{bx-10},{ry+2} {bx+6},{ry+2} {bx-4},{ry+46} {bx-20},{ry+46}" fill="#FFFFFF"/>')
            p.append(f'<line x1="{bx-10}" y1="{ry+2}" x2="{bx-20}" y2="{ry+46}" stroke="{MID}" stroke-width="1.6"/>')
            p.append(f'<line x1="{bx+6}" y1="{ry+2}" x2="{bx-4}" y2="{ry+46}" stroke="{MID}" stroke-width="1.6"/>')
            p.append(f'<text x="{lx0+bw+12:.1f}" y="{ry+31}" font-family="Inter,sans-serif" font-size="22" font-weight="800" fill="{MUTED_INK}">290.3 ✗</text>')
        else:
            p.append(f'<text x="{lx0+bw+12:.1f}" y="{ry+31}" font-family="Inter,sans-serif" font-size="22" font-weight="800" fill="{PLUM if best else MID}">{val:.4f}</text>')
            if best:
                p.append(f'<rect x="{lx0+bw+110:.1f}" y="{ry+4}" width="242" height="38" rx="6" fill="{LAV_SOFT}" stroke="{PLUM}" stroke-width="1.7"/>')
                p.append(f'<text x="{lx0+bw+231:.1f}" y="{ry+29}" text-anchor="middle" font-family="Inter,sans-serif" font-size="17.5" font-weight="800" fill="{PLUM}">−7.72× vs. PolaFormer</text>')
    p.append(f'<line x1="{lx0}" y1="68" x2="{lx0}" y2="594" stroke="{INK}" stroke-width="1.6"/>')

    p.append(f'<line x1="824" y1="14" x2="824" y2="594" stroke="{RULE}" stroke-width="1.6"/>')

    rx0, rx1, y1 = 918, 1492, 502
    ph = 374
    py = lambda v: y1 - (v / 20.0) * ph
    p.append(f'<text x="{rx0}" y="24" font-family="Inter,sans-serif" font-size="21" font-weight="700" fill="{INK}">Downstream 3D CD (cm, ↓) · same 8L dense</text>')
    p.append(f'<text x="{rx0}" y="50" font-family="Inter,sans-serif" font-size="16" fill="{MID}">Best additive PolaFormer (r=24) vs. VGGT-1B vs. Bi-Delta (r=8)</text>')

    p.append(f'<rect x="{rx0}" y="76" width="16" height="16" rx="2" fill="#C4C2CC"/>')
    p.append(f'<text x="{rx0+24}" y="90" font-family="Inter,sans-serif" font-size="16" font-weight="600" fill="{MID}">PolaFormer (r=24)</text>')
    p.append(f'<rect x="{rx0+200}" y="76" width="16" height="16" rx="2" fill="#FFFFFF" stroke="{INK}" stroke-width="1.6"/>')
    p.append(f'<text x="{rx0+224}" y="90" font-family="Inter,sans-serif" font-size="16" font-weight="600" fill="{MID}">VGGT-1B</text>')
    p.append(f'<rect x="{rx0+326}" y="76" width="16" height="16" rx="2" fill="{PLUM}"/>')
    p.append(f'<text x="{rx0+350}" y="90" font-family="Inter,sans-serif" font-size="16" font-weight="800" fill="{PLUM}">Bi-Delta (r=8)</text>')

    for v in [0, 5, 10, 15, 20]:
        yy = py(v)
        p.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx1}" y2="{yy:.1f}" stroke="{INK if v==0 else GRID}" stroke-width="{1.6 if v==0 else 1.2}"/>')
        p.append(f'<text x="{rx0-14}" y="{yy+6:.1f}" text-anchor="end" font-family="Inter,sans-serif" font-size="16.5" fill="{MID}">{v}</text>')
    p.append(f'<line x1="{rx0}" y1="{py(20):.1f}" x2="{rx0}" y2="{y1}" stroke="{INK}" stroke-width="1.6"/>')

    gstep, bw = (rx1 - rx0) / 2.0, 58
    for gi, (glbl, tag, vp, vv, vb) in enumerate([
        ("Long Office (200 views)", "−36.8% vs. PolaFormer", 17.07, 10.98, 10.79),
        ("7-Scene Mean", "beats VGGT-1B", 12.70, 10.67, 10.25),
    ]):
        cx = rx0 + (gi + 0.5) * gstep
        for off, val, fc, sc_b, tc in [
            (-bw - 10, vp, "#C4C2CC", "none", MID),
            (0, vv, "#FFFFFF", INK, INK),
            (bw + 10, vb, PLUM, "none", PLUM),
        ]:
            bx = cx + off - bw / 2
            p.append(f'<rect x="{bx:.1f}" y="{py(val):.1f}" width="{bw}" height="{y1-py(val):.1f}" rx="4" fill="{fc}" stroke="{sc_b}" stroke-width="1.6"/>')
            p.append(f'<text x="{bx+bw/2:.1f}" y="{py(val)-11:.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="20" font-weight="800" fill="{tc}">{val:.2f}</text>')
        p.append(f'<text x="{cx:.1f}" y="{y1+34}" text-anchor="middle" font-family="Inter,sans-serif" font-size="19" font-weight="800" fill="{INK}">{glbl}</text>')
        p.append(f'<text x="{cx:.1f}" y="{y1+60}" text-anchor="middle" font-family="Inter,sans-serif" font-size="17" font-weight="700" fill="{PLUM}">{tag}</text>')

    p.append("</svg>")
    return "\n".join(p)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 17 [CLEANED]: 2D-HILBERT BLOCK-SPARSE ROUTING (NO CLUTTERED BOTTOM STATS!)
# ══════════════════════════════════════════════════════════════════════════════
def svg_17_block_sparse() -> str:
    W, H = 1504, 684
    p = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']

    top_y, box_h = 36, 566
    mid_y = top_y + box_h / 2

    # Step 1: 2D Hilbert Spatial Blocking (0 .. 310)
    p.append(f'<rect x="0" y="{top_y}" width="310" height="{box_h}" rx="10" fill="#FFFFFF" stroke="{INK}" stroke-width="1.8"/>')
    p.append(f'<text x="26" y="{top_y+42}" font-family="Inter,sans-serif" font-size="16" font-weight="800" fill="{MUTE}">1. SPATIAL BLOCKING</text>')
    p.append(f'<text x="26" y="{top_y+82}" class="svg-serif" font-size="31" font-weight="600" fill="{INK}">2D Hilbert Order</text>')
    gx, gy, gs = 43, top_y + 114, 56
    for r in range(4):
        for c in range(4):
            p.append(f'<rect x="{gx+c*gs}" y="{gy+r*gs}" width="{gs-4}" height="{gs-4}" rx="4" fill="#FAF9FC" stroke="{RULE}" stroke-width="1.4"/>')
    h_ord = [(0,0),(0,1),(1,1),(1,0),(2,0),(3,0),(3,1),(2,1),(2,2),(3,2),(3,3),(2,3),(1,3),(1,2),(0,2),(0,3)]
    h_pts = " ".join(f"{gx+c*gs+(gs-4)/2:.1f},{gy+r*gs+(gs-4)/2:.1f}" for r, c in h_ord)
    p.append(f'<polyline points="{h_pts}" fill="none" stroke="{PLUM}" stroke-width="4" stroke-linejoin="round" stroke-linecap="round"/>')
    p.append(f'<circle cx="{gx+(gs-4)/2:.1f}" cy="{gy+(gs-4)/2:.1f}" r="6" fill="{INK}"/>')
    p.append(f'<circle cx="{gx+3*gs+(gs-4)/2:.1f}" cy="{gy+(gs-4)/2:.1f}" r="6" fill="{PLUM}"/>')

    p.append(f'<text x="155" y="{top_y+384}" text-anchor="middle" font-family="Inter,sans-serif" font-size="19.5" font-weight="800" fill="{INK}">64-token 2D local blocks</text>')
    p.append(f'<text letter-spacing="0.3" x="155" y="{top_y+420}" text-anchor="middle" class="svg-serif" font-size="17" fill="{BODY}">重排保 2D 连续表面（不切碎行）</text>')
    p.append(f'<text letter-spacing="0.3" x="155" y="{top_y+450}" text-anchor="middle" class="svg-serif" font-size="17" fill="{PLUM}" font-weight="500">对齐硬件块访存 · 收紧 Box 包围盒</text>')
    p.append(f'<line x1="28" y1="{top_y+482}" x2="282" y2="{top_y+482}" stroke="{RULE}" stroke-width="1.3"/>')
    p.append(f'<text x="155" y="{top_y+518}" text-anchor="middle" font-family="Inter,sans-serif" font-size="16" font-weight="600" fill="{MID}">+ resident camera / reg anchors</text>')

    p.append(f'<line x1="314" y1="{mid_y:.1f}" x2="354" y2="{mid_y:.1f}" stroke="{ARROW}" stroke-width="3"/>')
    p.append(f'<polyline points="342,{mid_y-9:.1f} 356,{mid_y:.1f} 342,{mid_y+9:.1f}" fill="none" stroke="{ARROW}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>')

    # Step 2: Dual Block Scoring (362 .. 808, w=446)
    p.append(f'<text x="362" y="22" font-family="Inter,sans-serif" font-size="17" font-weight="800" fill="{PLUM}">2. DUAL-PATH BLOCK SCORING (16 INDEPENDENT HEADS)</text>')
    p.append(f'<rect x="362" y="{top_y}" width="446" height="258" rx="10" fill="#FFFFFF" stroke="{INK}" stroke-width="1.8"/>')
    p.append(f'<text x="388" y="{top_y+42}" font-family="Inter,sans-serif" font-size="17.5" font-weight="800" fill="{MID}">Score A · Learned soft-pool (MSA2)</text>')
    p.append(TX.place("s17_scA", 388, top_y + 114, scale=2.55, align="left", valign="mid", max_w=394))
    p.append(TX.place("s17_scA_sub", 388, top_y + 180, scale=1.82, align="left", valign="mid", max_w=394))
    p.append(f'<text letter-spacing="0.3" x="388" y="{top_y+228}" class="svg-serif" font-size="18" fill="{BODY}">可学习 Softmax 池化提炼块内峰值摘要</text>')

    p.append(f'<circle cx="585" cy="{mid_y:.1f}" r="20" fill="{PLUM}"/>')
    p.append(f'<text x="585" y="{mid_y+9:.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="27" font-weight="800" fill="#FFFFFF">+</text>')

    p.append(f'<rect x="362" y="{top_y+308}" width="446" height="258" rx="10" fill="{LAV_SOFT}" stroke="{PLUM}" stroke-width="2.4"/>')
    p.append(f'<text x="388" y="{top_y+350}" font-family="Inter,sans-serif" font-size="17.5" font-weight="800" fill="{PLUM}">Score B · Box-envelope upper bound</text>')
    p.append(TX.place("s17_scB", 388, top_y + 432, scale=1.92, align="left", valign="mid", max_w=394))
    p.append(f'<text letter-spacing="0.3" x="388" y="{top_y+510}" class="svg-serif" font-size="18.5" font-weight="500" fill="{PLUM}">块内 max 严格上界 · 下一页详解性质 →</text>')

    p.append(f'<line x1="812" y1="{mid_y:.1f}" x2="852" y2="{mid_y:.1f}" stroke="{ARROW}" stroke-width="3"/>')
    p.append(f'<polyline points="840,{mid_y-9:.1f} 854,{mid_y:.1f} 840,{mid_y+9:.1f}" fill="none" stroke="{ARROW}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>')

    # Step 3: Constant-budget Top-K (860 .. 1154, w=294)
    p.append(f'<rect x="860" y="{top_y}" width="294" height="{box_h}" rx="10" fill="#FFFFFF" stroke="{INK}" stroke-width="1.8"/>')
    p.append(f'<text x="886" y="{top_y+42}" font-family="Inter,sans-serif" font-size="16" font-weight="800" fill="{PLUM}">3. CONSTANT BUDGET</text>')
    p.append(f'<text x="886" y="{top_y+82}" class="svg-serif" font-size="31" font-weight="600" fill="{INK}">Top-K Selection</text>')
    sx, sy = 886, top_y + 124
    selected = {(0,0),(0,1),(0,5),(0,7),(1,0),(1,2),(1,5),(2,0),(2,3),(2,6),(3,0),(3,4),(3,7),(4,0),(4,2),(4,6),(5,0),(5,1),(5,5)}
    for r in range(6):
        for c in range(8):
            fc = INK if c == 0 else (PLUM if (r, c) in selected else "#EFEBF2")
            p.append(f'<rect x="{sx+c*30}" y="{sy+r*38}" width="26" height="33" rx="3" fill="{fc}"/>')
    p.append(f'<text x="1007" y="{top_y+410}" text-anchor="middle" font-family="Inter,sans-serif" font-size="20" font-weight="800" fill="{INK}">K = 528 (std) / 400</text>')
    p.append(f'<text x="1007" y="{top_y+448}" text-anchor="middle" font-family="Inter,sans-serif" font-size="17" fill="{BODY}">constant cap → strict O(N·K)</text>')
    p.append(f'<text letter-spacing="0.3" x="1007" y="{top_y+482}" text-anchor="middle" class="svg-serif" font-size="16.5" fill="{MID}">KL 蒸馏 + stop-grad（DSA 范式）</text>')
    p.append(f'<text x="1007" y="{top_y+526}" text-anchor="middle" font-family="Inter,sans-serif" font-size="15.5" font-weight="700" fill="{PLUM}">■ Top-K<tspan dx="12" fill="{INK}">■ Anchor</tspan><tspan dx="12" fill="{MUTE}">□ Tail</tspan></text>')

    p.append(f'<line x1="1158" y1="{mid_y:.1f}" x2="1198" y2="{mid_y:.1f}" stroke="{ARROW}" stroke-width="3"/>')
    p.append(f'<polyline points="1186,{mid_y-9:.1f} 1200,{mid_y:.1f} 1186,{mid_y+9:.1f}" fill="none" stroke="{ARROW}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>')

    # Step 4: Unified Softmax Output (1206 .. 1504, w=298)
    p.append(f'<rect x="1206" y="{top_y}" width="298" height="{box_h}" rx="10" fill="{LAV_SOFT}" stroke="{PLUM}" stroke-width="2.4"/>')
    p.append(f'<text x="1232" y="{top_y+42}" font-family="Inter,sans-serif" font-size="16" font-weight="800" fill="{PLUM}">4. MERGED OUTPUT</text>')
    p.append(f'<text x="1232" y="{top_y+82}" class="svg-serif" font-size="31" font-weight="600" fill="{PLUM_DARK}">Unified Softmax</text>')

    p.append(f'<circle cx="1244" cy="{top_y+162}" r="5.5" fill="{PLUM}"/>')
    p.append(f'<text x="1262" y="{top_y+169}" font-family="Inter,sans-serif" font-size="20.5" font-weight="800" fill="{INK}">Resident anchors</text>')
    p.append(f'<text x="1262" y="{top_y+202}" font-family="Inter,sans-serif" font-size="17" fill="{BODY}">Camera + Frame-0 tokens</text>')

    p.append(f'<circle cx="1244" cy="{top_y+288}" r="5.5" fill="{PLUM}"/>')
    p.append(f'<text x="1262" y="{top_y+295}" font-family="Inter,sans-serif" font-size="20.5" font-weight="800" fill="{INK}">Top-K exact blocks</text>')
    p.append(f'<text x="1262" y="{top_y+328}" font-family="Inter,sans-serif" font-size="17" fill="{BODY}">Full 64-tok KV precision</text>')

    p.append(f'<circle cx="1244" cy="{top_y+414}" r="5.5" fill="{PLUM}"/>')
    p.append(f'<text x="1262" y="{top_y+421}" font-family="Inter,sans-serif" font-size="20.5" font-weight="800" fill="{INK}">Compressed tail</text>')
    p.append(TX.place("s17_tail", 1262, top_y + 474, scale=1.95, align="left", valign="mid", max_w=222))

    # Clean single-line lineage bar (NO cluttered miscellaneous stats!)
    p.append(f'<rect x="0" y="622" width="{W}" height="56" rx="6" fill="#FAF9FC" stroke="{RULE}" stroke-width="1.4"/>')
    p.append(f'<text letter-spacing="0.3" x="752" y="657" text-anchor="middle" class="svg-serif" font-size="19" fill="{BODY}"><tspan font-weight="500" fill="{PLUM}">架构主干源自 MSA2</tspan>（块级选择 + 软池化 + 压缩尾块）· <tspan font-weight="500" fill="{INK}">蒸馏范式源自 DeepSeek-V3.2 DSA</tspan>（KL 蒸馏 + stop-grad + 恒定 Top-K）</text>')
    p.append("</svg>")
    return "\n".join(p)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 18 [3D EDITORIAL RENDER]: WHY BOX-ENVELOPE? UPPER BOUND ON BLOCK-MAX
# ══════════════════════════════════════════════════════════════════════════════
def svg_18_box_envelope() -> str:
    W, H = 1504, 684
    b64_img = base64.b64encode(BOX_3D_IMG.read_bytes()).decode("ascii")
    p = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']

    # ─── LEFT HALF (0 .. 736): SEAMLESS 3D TRANSLUCENT LAVENDER BOUNDING BOX ───
    ix, iy, iw, ih = -18, 22, 760, 475
    p.append(f'<image href="data:image/png;base64,{b64_img}" x="{ix}" y="{iy}" width="{iw}" height="{ih}" preserveAspectRatio="xMidYMid meet"/>')

    # Surgical pure-vector LaTeX labels overlaid cleanly onto the 3D artwork
    p.append(TX.place("s18_kmean", ix + iw * 0.16, iy + ih * 0.56, scale=2.15, align="center", valign="mid"))
    p.append(f'<text letter-spacing="0.3" x="{ix + iw * 0.16:.1f}" y="{iy + ih * 0.65:.1f}" text-anchor="middle" class="svg-serif" font-size="16.5" font-weight="500" fill="{MID}">块均值</text>')

    p.append(TX.place("s18_kstar", ix + iw * 0.45, iy + ih * 0.16, scale=2.25, align="center", valign="mid"))
    p.append(f'<text letter-spacing="0.3" x="{ix + iw * 0.45:.1f}" y="{iy + ih * 0.08:.1f}" text-anchor="middle" class="svg-serif" font-size="16.5" font-weight="600" fill="{PLUM}">稀疏峰值</text>')

    p.append(TX.place("s18_kbox", ix + iw * 0.80, iy + ih * 0.11, scale=2.15, align="center", valign="mid"))
    p.append(f'<text letter-spacing="0.3" x="{ix + iw * 0.80:.1f}" y="{iy + ih * 0.04:.1f}" text-anchor="middle" class="svg-serif" font-size="16.5" font-weight="600" fill="{PLUM_DARK}">包围盒角点</text>')

    p.append(TX.place("s18_q", ix + iw * 0.89, iy + ih * 0.30, scale=2.4, align="left", valign="mid"))

    # Clean monochrome inequality card centered neatly below the 3D render
    p.append(f'<rect x="28" y="534" width="668" height="84" rx="8" fill="{LAV_SOFT}" stroke="{LAV_BORDER}" stroke-width="1.6"/>')
    p.append(TX.place("s18_chain", 362, 576, scale=2.3, align="center", valign="mid", max_w=624))

    # Vertical hairline separator
    p.append(f'<line x1="752" y1="20" x2="752" y2="636" stroke="{RULE}" stroke-width="1.5"/>')

    # ─── RIGHT HALF (796 .. 1504): CONCISE CALM INSIGHT + PURE-VECTOR PROOF ───
    rx, rw = 796, 708

    # Block 1: Minimal calm motivation (2 crisp lines, ZERO clutter, ZERO exclamation marks)
    p.append(f'<rect x="{rx}" y="30" width="5" height="162" rx="2" fill="{PLUM}"/>')
    p.append(f'<text letter-spacing="0.3" x="{rx+26}" y="66" class="svg-serif" font-size="29" font-weight="600" fill="{INK}">关心块内峰值 max，而非平均 mean</text>')
    p.append(f'<text letter-spacing="0.3" x="{rx+26}" y="120" class="svg-serif" font-size="21" font-weight="400" fill="{BODY}">•  稀疏匹配由块内少数关键点主导，均值会稀释峰值强度</text>')
    p.append(f'<text letter-spacing="0.3" x="{rx+26}" y="164" class="svg-serif" font-size="21" font-weight="400" fill="{MID}">•  叠加 2D RoPE 旋转相位后，块内均值还会因相位相消趋近于零</text>')

    # Block 2: Exact Analytical Upper Bound -> Single BF16 GEMM (Soft Lavender Hero Card)
    p.append(f'<rect x="{rx}" y="242" width="{rw}" height="376" rx="10" fill="{LAV_SOFT}" stroke="{PLUM}" stroke-width="2.0"/>')
    p.append(f'<text x="{rx+34}" y="286" font-family="Inter,sans-serif" font-size="16" font-weight="700" letter-spacing="0.8" fill="{PLUM}">EXACT UPPER BOUND · PURE BF16 GEMM</text>')

    p.append(TX.place("s18_step1", rx + rw / 2, 370, scale=2.12, align="center", valign="mid", max_w=rw - 56))
    p.append(f'<line x1="{rx+34}" y1="438" x2="{rx+rw-34}" y2="438" stroke="{LAV_BORDER}" stroke-width="1.4"/>')
    p.append(TX.place("s18_step2", rx + rw / 2, 502, scale=2.38, align="center", valign="mid", max_w=rw - 56))

    p.append(f'<text letter-spacing="0.3" x="{rx+34}" y="582" class="svg-serif" font-size="20" font-weight="500" fill="{PLUM_DARK}">按 q 逐维正负自动选取包围盒角点，零 exp 一次矩阵乘给出严格上界</text>')
    p.append("</svg>")
    return "\n".join(p)


def svg_20_sparse_ablation() -> str:
    """Slide 23: True single-variable 4-step sparse routing ablation (all retrained from scratch) & budget switch."""
    W, H = 1504, 608
    p = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']

    # Left panel: Zero-Stage-2 4-step single-variable staircase AUC@5 bars (0 .. 738)
    lx0, lx1, y1 = 68, 738, 466
    ph = 316
    py = lambda v: y1 - (v / 80.0) * ph
    p.append(f'<text x="0" y="22" font-family="Inter,sans-serif" font-size="21" font-weight="700" fill="{INK}">Single-variable routing ablation · AUC@5 (% ↑)</text>')
    p.append(f'<text x="0" y="48" font-family="Inter,sans-serif" font-size="15.5" fill="{MID}">Frozen 16L VGGT-1B dense · Long Office 200f · d = 0.15 · each retrained from scratch</text>')

    # Top horizontal 3-pill single-variable attribution strip (zero overlap with bars!)
    pills = [
        (0, 214, "① G: 4 → 16", "+24.0 pp", False),
        (226, 286, "② +Box (isolated)", "+5.6 pp (+8.8 @ 0.10)", True),
        (524, 214, "③ +Compressed Tail", "+14.3 pp", False),
    ]
    for px, pw, lbl, dlt, hi_p in pills:
        p.append(f'<rect x="{px}" y="68" width="{pw}" height="42" rx="6" fill="{LAV_SOFT if hi_p else MIST}" stroke="{PLUM if hi_p else SLATE_BORDER}" stroke-width="{1.6 if hi_p else 1.2}"/>')
        p.append(f'<text x="{px+12}" y="86" font-family="Inter,sans-serif" font-size="12.5" font-weight="700" fill="{PLUM if hi_p else MID}">{lbl}</text>')
        p.append(f'<text x="{px+12}" y="103" font-family="Inter,sans-serif" font-size="14" font-weight="800" fill="{PLUM_DARK if hi_p else INK}">{dlt}</text>')

    for v in [0, 20, 40, 60, 80]:
        yy = py(v)
        p.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx1}" y2="{yy:.1f}" stroke="{INK if v==0 else GRID}" stroke-width="{1.6 if v==0 else 1.2}"/>')
        p.append(f'<text x="{lx0-12}" y="{yy+6:.1f}" text-anchor="end" font-family="Inter,sans-serif" font-size="15.5" fill="{MID}">{v}%</text>')
    p.append(f'<line x1="{lx0}" y1="{py(80):.1f}" x2="{lx0}" y2="{y1}" stroke="{INK}" stroke-width="1.6"/>')

    # Reference ceiling: VGGT-1B 8L Dense 70.12%
    y_ref = py(70.12)
    p.append(f'<line x1="{lx0}" y1="{y_ref:.1f}" x2="{lx1}" y2="{y_ref:.1f}" stroke="{PLUM}" stroke-width="1.5" stroke-dasharray="6,5"/>')
    p.append(f'<text x="{lx0+10}" y="{y_ref-9:.1f}" text-anchor="start" font-family="Inter,sans-serif" font-size="15" font-weight="700" fill="{PLUM}">VGGT-1B 8L Dense · 70.12%</text>')

    bars = [
        ("4-Group", "No Box · No Tail", "ATE 10.78", 23.70, "#D5D2DC", MID, False, False),
        ("16-Head", "No Box · No Tail", "ATE 5.20", 47.68, "#BEB6CA", INK, False, False),
        ("16-Head+Box", "No Tail", "ATE 4.66", 53.31, "#9476AA", PLUM_DARK, False, False),
        ("16-Head+Box", "+Tail (Ours)", "ATE 4.03", 67.57, PLUM, "#FFFFFF", True, True),
    ]
    step = (lx1 - lx0) / 4.0
    bw = 92
    for i, (l1, l2, sub, val, col, tc, best, inside_lbl) in enumerate(bars):
        cx = lx0 + (i + 0.5) * step
        bx = cx - bw / 2
        by = py(val)
        p.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{y1-by:.1f}" rx="5" fill="{col}"/>')
        if inside_lbl:
            p.append(f'<text x="{cx:.1f}" y="{by+32:.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="21" font-weight="800" fill="{tc}">{val:.1f}%</text>')
        else:
            p.append(f'<text x="{cx:.1f}" y="{by-10:.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="21" font-weight="800" fill="{tc}">{val:.1f}%</text>')
        p.append(f'<text x="{cx:.1f}" y="{y1+26}" text-anchor="middle" font-family="Inter,sans-serif" font-size="16" font-weight="{800 if best else 700}" fill="{PLUM if best else INK}">{l1}</text>')
        p.append(f'<text x="{cx:.1f}" y="{y1+48}" text-anchor="middle" font-family="Inter,sans-serif" font-size="14.5" font-weight="600" fill="{PLUM if best else MID}">{l2}</text>')
        p.append(f'<text x="{cx:.1f}" y="{y1+70}" text-anchor="middle" font-family="Inter,sans-serif" font-size="14" fill="{MUTE}">{sub} cm</text>')

    # Bottom summary note left
    p.append(f'<text letter-spacing="0.3" x="0" y="582" class="svg-serif" font-size="16.5" fill="{BODY}">无 Box 短程验证 KL 更低（0.227 vs 0.311）但 200 帧外推全面落后 → 零参数包围盒有效抗分布偏移</text>')

    # Divider
    p.append(f'<line x1="772" y1="14" x2="772" y2="592" stroke="{RULE}" stroke-width="1.6"/>')

    # Right panel: Full Assembled Single-Checkpoint Budget Switch Table (808 .. 1504)
    rx = 808
    tw = 696
    p.append(f'<text x="{rx}" y="24" font-family="Inter,sans-serif" font-size="21" font-weight="700" fill="{INK}">Full assembled model · constant-budget switch</text>')
    p.append(f'<text x="{rx}" y="50" font-family="Inter,sans-serif" font-size="16" fill="{MID}">+16L Bi-Delta · single 44.6 MB checkpoint · zero retraining</text>')

    ty = 86
    p.append(f'<rect x="{rx}" y="{ty}" width="{tw}" height="48" fill="{LAV_SOFT}"/>')
    p.append(f'<line x1="{rx}" y1="{ty}" x2="{rx+tw}" y2="{ty}" stroke="{LAV_BORDER}" stroke-width="1.6"/>')
    p.append(f'<line x1="{rx}" y1="{ty+48}" x2="{rx+tw}" y2="{ty+48}" stroke="{LAV_BORDER}" stroke-width="1.6"/>')
    p.append(f'<text x="{rx+18}" y="{ty+30}" font-family="Inter,sans-serif" font-size="15.5" font-weight="800" fill="{PLUM_DARK}">8L High-Rank Config</text>')
    p.append(f'<text x="{rx+348}" y="{ty+30}" text-anchor="end" font-family="Inter,sans-serif" font-size="15.5" font-weight="800" fill="{PLUM_DARK}">AUC@5</text>')
    p.append(f'<text x="{rx+452}" y="{ty+30}" text-anchor="end" font-family="Inter,sans-serif" font-size="15.5" font-weight="800" fill="{PLUM_DARK}">AUC@30</text>')
    p.append(f'<text x="{rx+560}" y="{ty+30}" text-anchor="end" font-family="Inter,sans-serif" font-size="15.5" font-weight="800" fill="{PLUM_DARK}">3D CD</text>')
    p.append(f'<text x="{rx+680}" y="{ty+30}" text-anchor="end" font-family="Inter,sans-serif" font-size="15.5" font-weight="800" fill="{PLUM_DARK}">1K Speed</text>')

    trows = [
        ("VGGT-1B (24L Dense)", "70.12%", "94.43%", "10.98 cm", "1.00×", False, False),
        ("Frame-Sparse (v2, k=48)", "—", "89.18%", "16.43 cm", "O(N²)", False, False),
        ("Bi-Delta + 8L Dense", "67.44%", "93.93%", "10.79 cm", "O(N²)", False, False),
        ("Box-MSA2 (Std · K=528)", "67.56%", "93.88%", "10.40 cm", "13.68×", True, False),
        ("Box-MSA2 (Fast · K=400)", "65.83%", "93.61%", "10.60 cm", "14.54×", False, True),
    ]
    for i, (cfg, a5, a30, cd, sp, hi, hi2) in enumerate(trows):
        ry = ty + 48 + i * 68
        if hi:
            p.append(f'<rect x="{rx}" y="{ry}" width="{tw}" height="68" fill="{LAV_SOFT}"/>')
            p.append(f'<rect x="{rx}" y="{ry}" width="4" height="68" fill="{PLUM}"/>')
        elif hi2:
            p.append(f'<rect x="{rx}" y="{ry}" width="{tw}" height="68" fill="{MIST}"/>')
        p.append(f'<line x1="{rx}" y1="{ry+68}" x2="{rx+tw}" y2="{ry+68}" stroke="{PLUM if hi else RULE}" stroke-width="{1.4 if hi else 1.2}"/>')
        p.append(f'<text x="{rx+18}" y="{ry+41}" font-family="Inter,sans-serif" font-size="17" font-weight="{800 if (hi or hi2) else 600}" fill="{PLUM_DARK if hi else INK}">{cfg}</text>')
        p.append(f'<text x="{rx+348}" y="{ry+41}" text-anchor="end" font-family="Inter,sans-serif" font-size="17" font-weight="{800 if hi else 500}" fill="{PLUM if hi else MID}">{a5}</text>')
        p.append(f'<text x="{rx+452}" y="{ry+41}" text-anchor="end" font-family="Inter,sans-serif" font-size="17" font-weight="{800 if hi else 500}" fill="{PLUM if hi else MID}">{a30}</text>')
        p.append(f'<text x="{rx+560}" y="{ry+41}" text-anchor="end" font-family="Inter,sans-serif" font-size="17" font-weight="{800 if (hi or hi2) else 500}" fill="{PLUM if (hi or hi2) else MID}">{cd}</text>')
        p.append(f'<text x="{rx+680}" y="{ry+41}" text-anchor="end" font-family="Inter,sans-serif" font-size="17.5" font-weight="{800 if (hi or hi2) else 600}" fill="{PLUM if (hi or hi2) else MUTE}">{sp}</text>')

    # Takeaway box right bottom
    p.append(f'<rect x="{rx}" y="504" width="{tw}" height="88" rx="6" fill="{LAV_SOFT}" stroke="{LAV_BORDER}" stroke-width="1.4"/>')
    p.append(f'<rect x="{rx}" y="504" width="4" height="88" rx="2" fill="{PLUM}"/>')
    p.append(f'<text letter-spacing="0.3" x="{rx+24}" y="538" class="svg-serif" font-size="18.5" font-weight="600" fill="{PLUM_DARK}">块级路由较旧版帧级稀疏（v2）大幅压降 CD −36.7%</text>')
    p.append(f'<text letter-spacing="0.3" x="{rx+24}" y="570" class="svg-serif" font-size="16.5" fill="{BODY}">且相比 8 层全稠密零损（AUC@5 +0.12 pp），单权重推理期可自由切换 K 档位</text>')

    p.append("</svg>")
    return "\n".join(p)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 21: AMDAHL BREAKDOWN + 8-BENCHMARK TABLE
# ══════════════════════════════════════════════════════════════════════════════
def svg_18_amdahl() -> str:
    W, H = 560, 646
    p = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']
    p.append(f'<text x="0" y="24" font-family="Inter,sans-serif" font-size="20.5" font-weight="800" fill="{INK}">N = 1,000 latency (1.04M tokens)</text>')
    p.append(f'<text x="0" y="54" font-family="Inter,sans-serif" font-size="16.5" fill="{MID}">Global attn drops below 29.1 s fixed backbone floor</text>')

    max_w = 532.0
    scale = lambda s: (s / 760.0) * max_w
    bars = [
        ("VGGT-1B Dense", 728.8, 29.1, 757.9, "1.00×", "#C4C2CC", False),
        ("LinearVGGT (K = 528)", 26.5, 29.1, 55.4, "13.68×", PLUM_MED, False),
        ("LinearVGGT (K = 400)", 23.0, 29.1, 52.1, "14.54×", PLUM, True),
    ]
    for i, (name, g_s, f_s, tot, sp, col, hi) in enumerate(bars):
        ry = 112 + i * 136
        p.append(f'<text x="0" y="{ry}" font-family="Inter,sans-serif" font-size="19.5" font-weight="800" fill="{PLUM if hi else INK}">{name}</text>')
        p.append(f'<text x="{max_w:.1f}" y="{ry}" text-anchor="end" font-family="Inter,sans-serif" font-size="22" font-weight="800" fill="{PLUM if hi else MID}">{tot:.1f} s ({sp})</text>')
        wf, wg = max(22.0, scale(f_s)), max(18.0, scale(g_s))
        p.append(f'<rect x="0" y="{ry+16}" width="{wf:.1f}" height="46" rx="4" fill="#EAE8EE" stroke="{MID}" stroke-width="1.3"/>')
        p.append(f'<rect x="{wf+3:.1f}" y="{ry+16}" width="{wg:.1f}" height="46" rx="4" fill="{col}"/>')
        if i == 0:
            p.append(f'<text x="{wf+wg/2:.1f}" y="{ry+46}" text-anchor="middle" font-family="Inter,sans-serif" font-size="17.5" font-weight="800" fill="{INK}">24L Global Attn · 728.8 s (96.2%)</text>')
        else:
            p.append(f'<text x="{wf+wg+16:.1f}" y="{ry+46}" font-family="Inter,sans-serif" font-size="17.5" font-weight="800" fill="{col}">Global {g_s:.1f} s ({728.8/g_s:.1f}×) + Fixed 29.1 s</text>')

    p.append(f'<rect x="0" y="510" width="18" height="18" rx="3" fill="#EAE8EE" stroke="{MID}" stroke-width="1.3"/>')
    p.append(f'<text x="28" y="525" font-family="Inter,sans-serif" font-size="16.5" fill="{BODY}">Untouched DINOv2 + Frame Attn + Heads (29.1 s)</text>')
    p.append(f'<rect x="0" y="544" width="18" height="18" rx="3" fill="{PLUM}"/>')
    p.append(f'<text x="28" y="559" font-family="Inter,sans-serif" font-size="16.5" font-weight="700" fill="{INK}">24L Global Attention (728.8 s → 23.0 s, 31.67×)</text>')
    p.append(f'<line x1="0" y1="590" x2="{max_w:.1f}" y2="590" stroke="{RULE}" stroke-width="1.6"/>')
    p.append(f'<text x="0" y="628" font-family="Inter,sans-serif" font-size="19" font-weight="800" fill="{INK}">Peak VRAM @ N=1,000: <tspan fill="{PLUM}">75.6 GB</tspan> <tspan font-weight="500" fill="{MID}">(VGGT: 71.6 GB)</tspan></text>')
    p.append("</svg>")
    return "\n".join(p)


def html_18_trillium_table() -> str:
    rows = [
        ("TUM RGB-D", "Indoor · 6", "89.64", "89.57", False, "12.03", "11.56 cm", True, False),
        ("7-Scenes", "Indoor · 6", "80.24", "80.22", False, "6.86", "6.90 cm", False, False),
        ("NRGBD", "Synth · 9", "95.89", "95.64", False, "8.59", "8.00 cm", True, False),
        ("Replica", "Synth · 8", "91.57", "90.11", False, "7.12", "7.99 cm", False, False),
        ("DTU MVS", "Object · 22", "98.00", "97.90", False, "4.5", "5.2 mm", False, False),
        ("MPI-Sintel", "Dynamic · 14", "61.76", "60.56", False, "15.37*", "15.34* cm", True, False),
        ("KITTI (N=32)", "Driving · 5", "61.99", "62.37", True, "9.45*", "10.29* m", False, False),
        ("Oxford (N=32)", "Urban · 3", "45.65", "50.73", True, "1.49*", "1.09* m", True, True),
    ]
    trs = []
    for name, dom, v_a, o_a, wa, v_g, o_g, wg, hi in rows:
        cls = ' class="hi-row"' if hi else ""
        sa = f'style="color:{PLUM};font-weight:800;"' if (hi or wa) else ""
        sg = f'style="color:{PLUM};font-weight:800;"' if (hi or wg) else ""
        trs.append(
            f"<tr{cls}><td><strong>{name}</strong> <span class='t-sub'>{dom}</span></td>"
            f"<td>{v_a}</td><td {sa}>{o_a}</td><td>{v_g}</td><td {sg}>{o_g}</td></tr>"
        )
    return f"""
    <div style="width:100%;">
      <div style="font-size:20.5px;font-weight:800;color:{INK};margin-bottom:5px;">
        All 8 zero-shot benchmarks (81 sequences · K = 528)
      </div>
      <div style="font-size:16px;color:{MID};margin-bottom:16px;">
        Single 44.6 MB indoor checkpoint · * = trajectory ATE where GT mesh is unavailable
      </div>
      <table class="tril-table">
        <thead>
          <tr><th>Benchmark</th><th>VGGT AUC@30</th><th>Ours AUC@30</th><th>VGGT CD/ATE</th><th>Ours CD/ATE</th></tr>
        </thead>
        <tbody>
          {"".join(trs)}
          <tr class="sum-row">
            <td><strong>Macro Average (10 configs)</strong></td>
            <td>73.43%</td><td style="color:{PLUM};font-weight:800;">73.81% (+0.38)</td>
            <td>100%</td><td style="color:{PLUM};font-weight:800;">100.7% Comp</td>
          </tr>
        </tbody>
      </table>
    </div>"""


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 19: HONEST RESIDUAL BOUNDARIES + CLOSING
# ══════════════════════════════════════════════════════════════════════════════
def svg_19_limits() -> str:
    W, H = 1504, 684
    p = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']

    p.append(f'<text x="0" y="26" font-family="Inter,sans-serif" font-size="17.5" font-weight="800" fill="{PLUM}">1. Long-horizon strict pose · Long Office (200 views)</text>')
    p.append(f'<text x="0" y="68" class="svg-serif" font-size="34" fill="{INK}">AUC@5 gap (−2.56 pp) sits in linear state width</text>')

    bx0, by1, bh = 54, 386, 232
    py = lambda v: by1 - (v / 80.0) * bh
    p.append(f'<line x1="{bx0}" y1="{by1}" x2="684" y2="{by1}" stroke="{INK}" stroke-width="1.8"/>')
    p.append(f'<line x1="{bx0}" y1="{py(70.12):.1f}" x2="684" y2="{py(70.12):.1f}" stroke="{GRID}" stroke-width="1.6" stroke-dasharray="6 4"/>')
    p.append(f'<text x="42" y="{by1+6}" text-anchor="end" font-family="Inter,sans-serif" font-size="16" fill="{MID}">0%</text>')
    for i, (lbl, val, fc, sc_b, tc) in enumerate([
        ("VGGT-1B Dense", 70.12, "#FFFFFF", "#A8A8B4", INK),
        ("Bi-Delta + 8L Dense", 67.44, "#C6C4CE", "none", MID),
        ("Bi-Delta + 8L Sparse", 67.56, PLUM, "none", PLUM),
    ]):
        cx = bx0 + 108 + i * 208
        p.append(f'<rect x="{cx-58}" y="{py(val):.1f}" width="116" height="{by1-py(val):.1f}" rx="4" fill="{fc}" stroke="{sc_b}" stroke-width="1.8"/>')
        p.append(f'<text x="{cx}" y="{py(val)-14:.1f}" text-anchor="middle" font-family="Inter,sans-serif" font-size="24" font-weight="800" fill="{tc}">{val:.2f}%</text>')
        p.append(f'<text x="{cx}" y="{by1+32}" text-anchor="middle" font-family="Inter,sans-serif" font-size="17" font-weight="700" fill="{BODY}">{lbl}</text>')

    p.append(f'<text letter-spacing="0.3" x="0" y="472" class="svg-serif" font-size="20.5" font-weight="500" fill="{BODY}">稀疏路由反而 +0.12 pp；微差来自 16 层状态维度 D<tspan font-size="14" dy="5">f</tspan><tspan dy="-5"> = 256 上限</tspan></text>')
    p.append(f'<text x="0" y="510" font-family="Inter,sans-serif" font-size="18.5" font-style="italic" fill="{MID}">Direction: scale D<tspan font-size="13" dy="4">f</tspan><tspan dy="-4"> → 512 or multi-head hybrid state capacity</tspan></text>')

    p.append(f'<line x1="734" y1="8" x2="734" y2="536" stroke="{RULE}" stroke-width="1.6"/>')

    rx = 782
    p.append(f'<text x="{rx}" y="26" font-family="Inter,sans-serif" font-size="17.5" font-weight="800" fill="{PLUM}">2. Dynamic foreground edges · TUM Walking</text>')
    p.append(f'<text x="{rx}" y="68" class="svg-serif" font-size="34" fill="{INK}">Pose parity holds; moving edges soften (+2.8 cm)</text>')

    tw = 722
    p.append(f'<rect x="{rx}" y="114" width="{tw}" height="52" fill="{LAV_SOFT}"/>')
    p.append(f'<line x1="{rx}" y1="114" x2="{rx+tw}" y2="114" stroke="{LAV_BORDER}" stroke-width="1.6"/>')
    p.append(f'<line x1="{rx}" y1="166" x2="{rx+tw}" y2="166" stroke="{LAV_BORDER}" stroke-width="1.6"/>')
    p.append(f'<text x="{rx+22}" y="147" font-family="Inter,sans-serif" font-size="17.5" font-weight="800" fill="{PLUM_DARK}">Metric</text>')
    p.append(f'<text x="{rx+370}" y="147" text-anchor="end" font-family="Inter,sans-serif" font-size="17.5" font-weight="800" fill="{PLUM_DARK}">VGGT-1B</text>')
    p.append(f'<text x="{rx+534}" y="147" text-anchor="end" font-family="Inter,sans-serif" font-size="17.5" font-weight="800" fill="{PLUM_DARK}">LinearVGGT</text>')
    p.append(f'<text x="{rx+702}" y="147" text-anchor="end" font-family="Inter,sans-serif" font-size="17.5" font-weight="800" fill="{PLUM_DARK}">Delta</text>')

    for i, (m, v1, v2, st, hi) in enumerate([
        ("Camera ATE", "1.37 cm", "1.37 cm", "parity ✓", False),
        ("Pose AUC@30", "90.37%", "90.40%", "+0.03 pp ✓", False),
        ("3D Pointcloud CD", "13.76 cm", "16.58 cm", "+2.82 cm", True),
    ]):
        yy = 224 + i * 76
        if hi:
            p.append(f'<rect x="{rx}" y="{yy-42}" width="{tw}" height="68" fill="{LAV_SOFT}"/>')
        p.append(f'<text x="{rx+22}" y="{yy}" font-family="Inter,sans-serif" font-size="21" font-weight="700" fill="{INK}">{m}</text>')
        p.append(f'<text x="{rx+370}" y="{yy}" text-anchor="end" font-family="Inter,sans-serif" font-size="21" fill="{MID}">{v1}</text>')
        p.append(f'<text x="{rx+534}" y="{yy}" text-anchor="end" font-family="Inter,sans-serif" font-size="21.5" font-weight="800" fill="{PLUM if hi else INK}">{v2}</text>')
        p.append(f'<text x="{rx+702}" y="{yy}" text-anchor="end" font-family="Inter,sans-serif" font-size="19.5" font-weight="800" fill="{MUTED_INK if hi else PLUM}">{st}</text>')
        p.append(f'<line x1="{rx}" y1="{yy+26}" x2="{rx+tw}" y2="{yy+26}" stroke="{RULE}" stroke-width="1.3"/>')

    p.append(f'<text letter-spacing="0.3" x="{rx}" y="472" class="svg-serif" font-size="20.5" font-weight="500" fill="{BODY}">无标注蒸馏语料 100% 为静态室内帧，未见过运动前景边缘</text>')
    p.append(f'<text x="{rx}" y="510" font-family="Inter,sans-serif" font-size="18.5" font-style="italic" fill="{MID}">Direction: mix unlabeled dynamic video clips into Stage-3 distillation</text>')

    p.append(f'<line x1="0" y1="572" x2="{W}" y2="572" stroke="{RULE}" stroke-width="1.8"/>')
    p.append(f'<text x="0" y="642" class="svg-serif" font-size="46" fill="{INK}">Thank you.  <tspan fill="{PLUM}">Questions?</tspan></text>')
    p.append(f'<text x="{W}" y="636" text-anchor="end" font-family="Inter,sans-serif" font-size="22" font-weight="600" fill="{PLUM}" text-decoration="underline">github.com/kevin258258/LinearVGGT</text>')
    p.append("</svg>")
    return "\n".join(p)


def svg_03_bg_setup() -> str:
    """Slide 2: Background — Four Paradigms of Multi-View 3D Reconstruction (for teammate opening)."""
    W, H = 1504, 608
    p = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']

    # ── 4 horizontal paradigm progression cards (y=12..468, w=352 each, gap=32) ──
    cards = [
        (
            "01 · CLASSICAL GEOMETRY", "传统多视角几何", "COLMAP · MVSNet",
            "SIFT 匹配 → RANSAC → BA → MVS",
            "✓ 静态富纹理几何精确",
            "× 弱纹理白墙注册崩溃",
            "× 动态飞点多、BA 耗时长",
            "CPU-bound · Sparse + MVS", False,
        ),
        (
            "02 · PAIRWISE POINTMAPS", "成对点图回归", "DUSt3R · MASt3R",
            "ViT 双视图直出局部 3D 点图",
            "✓ 摆脱 SIFT 脆弱特征匹配",
            "× 需两两配对 O(N²) 图构建",
            "× 依赖离线全局对齐后处理",
            "Pairwise · Global Align", False,
        ),
        (
            "03 · GLOBAL FEED-FORWARD", "全局单次前向", "VGGT-1B (CVPR 2025)",
            "DINOv2 → 24L 帧内+全局注意力",
            "✓ 单次前向联合输出位姿+稠密点云",
            "✓ 弱纹理 100% 注册 · 动态稳健",
            "× 24L 全局注意力呈 O(N²) 爆炸",
            "Focus · 757.9 s @ N=1,000", True,
        ),
        (
            "04 · STREAMING / SLAM", "流式长序列重建", "LingBot-Map · MASt3R-SLAM",
            "滑窗 / 状态递推在线增量更新",
            "✓ 原生支持长视频与在线流式输入",
            "× 丢弃单次全全局双向跨帧交互",
            "× 长程易累积漂移、需回环优化",
            "Online · Recurrent / Window", False,
        ),
    ]

    cw, ch, gap = 352, 456, 32
    y0 = 12
    for i, (tag, zh_t, rep, mech, b1, b2, b3, foot, hi) in enumerate(cards):
        cx = i * (cw + gap)
        bg = LAV_SOFT if hi else "#FFFFFF"
        st = PLUM if hi else SLATE_BORDER
        sw = "2.4" if hi else "1.6"
        p.append(f'<rect x="{cx}" y="{y0}" width="{cw}" height="{ch}" rx="8" fill="{bg}" stroke="{st}" stroke-width="{sw}"/>')
        if hi:
            p.append(f'<rect x="{cx}" y="{y0}" width="{cw}" height="7" rx="3" fill="{PLUM}"/>')

        # Category tag + Serif Chinese title + Representative models
        p.append(f'<text x="{cx+24}" y="{y0+42}" font-family="Inter,sans-serif" font-size="13.5" font-weight="800" letter-spacing="0.8" fill="{PLUM if hi else MUTED_INK}">{tag}</text>')
        p.append(f'<text letter-spacing="0.3" x="{cx+24}" y="{y0+84}" class="svg-serif" font-size="30" font-weight="600" fill="{PLUM_DARK if hi else INK}">{zh_t}</text>')
        p.append(f'<text x="{cx+24}" y="{y0+116}" font-family="Inter,sans-serif" font-size="16.5" font-weight="700" fill="{PLUM if hi else MID}">{rep}</text>')

        # Mechanism pill box
        p.append(f'<rect x="{cx+22}" y="{y0+136}" width="{cw-44}" height="48" rx="5" fill="{"#FFFFFF" if hi else MIST}" stroke="{LAV_BORDER if hi else RULE}" stroke-width="1.3"/>')
        p.append(f'<text letter-spacing="0.2" x="{cx+cw/2:.1f}" y="{y0+166}" text-anchor="middle" class="svg-serif" font-size="15.5" font-weight="500" fill="{PLUM_DARK if hi else BODY}">{mech}</text>')

        # 3 concise bullets
        p.append(f'<line x1="{cx+24}" y1="{y0+206}" x2="{cx+cw-24}" y2="{y0+206}" stroke="{LAV_BORDER if hi else RULE}" stroke-width="1.2"/>')
        for bi, btxt in enumerate([b1, b2, b3]):
            by = y0 + 246 + bi * 52
            is_pos = btxt.startswith("✓")
            col = PLUM_DARK if (hi and is_pos) else (INK if is_pos else (PLUM if hi else MID))
            fw = "600" if (hi or is_pos) else "400"
            p.append(f'<text letter-spacing="0.2" x="{cx+24}" y="{by}" class="svg-serif" font-size="17.5" font-weight="{fw}" fill="{col}">{btxt}</text>')

        # Bottom paradigm summary badge
        p.append(f'<line x1="{cx+24}" y1="{y0+396}" x2="{cx+cw-24}" y2="{y0+396}" stroke="{LAV_BORDER if hi else RULE}" stroke-width="1.2"/>')
        p.append(f'<text x="{cx+24}" y="{y0+432}" font-family="Inter,sans-serif" font-size="14.5" font-weight="{"800" if hi else "600"}" fill="{PLUM if hi else MUTE}">{foot}</text>')

        # Subtle progression arrow between cards 0->1->2 (and parallel separator 2|3)
        if i < 2:
            ax = cx + cw + 5
            ay = y0 + 160
            p.append(f'<line x1="{ax}" y1="{ay}" x2="{ax+20}" y2="{ay}" stroke="{ARROW}" stroke-width="2.4"/>')
            p.append(f'<polyline points="{ax+13},{ay-7} {ax+20},{ay} {ax+13},{ay+7}" fill="none" stroke="{ARROW}" stroke-width="2.4" stroke-linecap="round"/>')
        elif i == 2:
            ax = cx + cw + 16
            p.append(f'<line x1="{ax}" y1="{y0+30}" x2="{ax}" y2="{y0+ch-30}" stroke="{RULE}" stroke-width="1.5" stroke-dasharray="5,5"/>')

    # ── Bottom Motivation & Handoff Strip (y=496..594) ──
    p.append(f'<rect x="0" y="496" width="{W}" height="98" rx="6" fill="{LAV_SOFT}" stroke="{PLUM}" stroke-width="1.8"/>')
    p.append(f'<rect x="0" y="496" width="6" height="98" rx="2" fill="{PLUM}"/>')
    p.append(f'<text x="30" y="532" font-family="Inter,sans-serif" font-size="14.5" font-weight="800" letter-spacing="0.8" fill="{PLUM}">PROJECT POSITIONING &amp; NEXT STEP</text>')
    p.append(f'<text letter-spacing="0.3" x="30" y="570" class="svg-serif" font-size="21.5" font-weight="600" fill="{INK}">流式方法牺牲了单次全全局交互，而全局模型 VGGT-1B 卡死在 O(N²) —— <tspan fill="{PLUM}">先实测 COLMAP vs. VGGT-1B 边界，再用 LinearVGGT 打破算力墙</tspan></text>')

    p.append("</svg>")
    return "\n".join(p)


def svg_04_part_a_repro() -> str:
    """Slide 4: Part A Baseline Reproduction — Real 3D Point Clouds, Camera Trajectories & Scaling Wall."""
    W, H = 1504, 608
    b64_pcd = base64.b64encode(PART_A_PCD_IMG.read_bytes()).decode("ascii")
    p = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']

    # Left (0 .. 928): Real 3D Point Clouds + Trajectories composite PNG (clean thin frame)
    p.append(f'<rect x="0" y="6" width="926" height="546" rx="6" fill="#FFFFFF" stroke="{RULE}" stroke-width="1.4"/>')
    p.append(f'<image href="data:image/png;base64,{b64_pcd}" x="8" y="14" width="910" height="530" preserveAspectRatio="xMidYMid meet"/>')
    p.append(f'<text letter-spacing="0.3" x="0" y="584" class="svg-serif" font-size="16" fill="{MID}">实测输出：COLMAP 动态场景仅 2,549 稀疏点（含 1,094 飞点）、白墙失效；VGGT-1B 稳定重建稠密几何</text>')

    # Right (958 .. 1504, w=546): Part A quantitative table + Motivation bridge
    rx, tw = 958, 546
    p.append(f'<text x="{rx}" y="24" font-family="Inter,sans-serif" font-size="20" font-weight="700" fill="{INK}">Part A quantitative comparison</text>')
    p.append(f'<text x="{rx}" y="48" font-family="Inter,sans-serif" font-size="15" fill="{MID}">Pose error · 3D geometry · runtime &amp; GPU VRAM</text>')

    ty = 68
    p.append(f'<rect x="{rx}" y="{ty}" width="{tw}" height="44" fill="{LAV_SOFT}"/>')
    p.append(f'<line x1="{rx}" y1="{ty}" x2="{rx+tw}" y2="{ty}" stroke="{LAV_BORDER}" stroke-width="1.5"/>')
    p.append(f'<line x1="{rx}" y1="{ty+44}" x2="{rx+tw}" y2="{ty+44}" stroke="{LAV_BORDER}" stroke-width="1.5"/>')
    p.append(f'<text x="{rx+14}" y="{ty+28}" font-family="Inter,sans-serif" font-size="14.5" font-weight="800" fill="{PLUM_DARK}">Scene / Metric</text>')
    p.append(f'<text x="{rx+344}" y="{ty+28}" text-anchor="end" font-family="Inter,sans-serif" font-size="14.5" font-weight="800" fill="{PLUM_DARK}">COLMAP</text>')
    p.append(f'<text x="{rx+534}" y="{ty+28}" text-anchor="end" font-family="Inter,sans-serif" font-size="14.5" font-weight="800" fill="{PLUM_DARK}">VGGT-1B</text>')

    part_a_rows = [
        ("TUM Desk (32f) ATE", "2.69 cm", "1.92 cm", False),
        ("TUM Walking (32f) CD", "109.9 cm", "15.0 cm", False),
        ("No-Texture (32f) Reg.", "0 / 32 (fail)", "32 / 32 (100%)", False),
        ("Office (32f) Cost", "1.70 s (CPU)", "1.77 s · 9.3 GB", False),
        ("Office (100f) Cost", "11.1 s (CPU)", "10.0 s · 12.9 GB", False),
        ("N = 1,000 (1.04M tok)", "—", "757.9 s · 71.6 GB", True),
    ]
    rh = 48
    for i, (scn, colm, vggt, hi) in enumerate(part_a_rows):
        ry = ty + 44 + i * rh
        if hi:
            p.append(f'<rect x="{rx}" y="{ry}" width="{tw}" height="{rh+2}" fill="{LAV_SOFT}"/>')
            p.append(f'<rect x="{rx}" y="{ry}" width="4" height="{rh+2}" fill="{PLUM}"/>')
        p.append(f'<line x1="{rx}" y1="{ry+rh}" x2="{rx+tw}" y2="{ry+rh}" stroke="{PLUM if hi else RULE}" stroke-width="{1.5 if hi else 1.1}"/>')
        p.append(f'<text x="{rx+14}" y="{ry+30}" font-family="Inter,sans-serif" font-size="15.5" font-weight="{800 if hi else 600}" fill="{PLUM_DARK if hi else INK}">{scn}</text>')
        p.append(f'<text x="{rx+344}" y="{ry+30}" text-anchor="end" font-family="Inter,sans-serif" font-size="15.5" font-weight="500" fill="{MUTE if hi else MID}">{colm}</text>')
        p.append(f'<text x="{rx+534}" y="{ry+30}" text-anchor="end" font-family="Inter,sans-serif" font-size="15.5" font-weight="800" fill="{PLUM if hi else PLUM_DARK}">{vggt}</text>')

    # Motivation bridge box (y=424..592)
    p.append(f'<rect x="{rx}" y="424" width="{tw}" height="168" rx="6" fill="{LAV_SOFT}" stroke="{PLUM}" stroke-width="1.8"/>')
    p.append(f'<rect x="{rx}" y="424" width="5" height="168" rx="2" fill="{PLUM}"/>')
    p.append(f'<text x="{rx+24}" y="456" font-family="Inter,sans-serif" font-size="14" font-weight="800" letter-spacing="0.8" fill="{PLUM}">CORE RESEARCH QUESTION</text>')
    p.append(f'<text letter-spacing="0.3" x="{rx+24}" y="492" class="svg-serif" font-size="19.5" font-weight="600" fill="{INK}">VGGT-1B 全面击败经典 SfM，却撞上 O(N²) 算力墙</text>')
    p.append(f'<text letter-spacing="0.3" x="{rx+24}" y="528" class="svg-serif" font-size="17.5" fill="{BODY}">千帧总耗时 757.9 s 中，24 层全局注意力独占 96.2%（728.8 s）</text>')
    p.append(f'<text letter-spacing="0.3" x="{rx+24}" y="564" class="svg-serif" font-size="18" font-weight="600" fill="{PLUM_DARK}">→ 如何仅用 &lt;1% 参数无标注蒸馏打破 O(N²) 且保真 8 大基准？</text>')

    p.append("</svg>")
    return "\n".join(p)


def svg_03_related_work() -> str:
    """Slide 5: Clean, objective 4-row positioning against 2026 VGGT acceleration models (VGG-T³, VGGT-Prime, Zebra3D)."""
    W, H = 1464, 610
    p = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']

    # Column x-coordinates (total width 1464)
    cols = [
        (22, "Method (2026)", "start"),
        (286, "Linear / Sparse Mechanism", "start"),
        (680, "Selection Granularity", "start"),
        (930, "Speedup", "start"),
        (1088, "Design Positioning", "start"),
    ]

    # Table header band
    ty = 12
    hdr_h = 52
    p.append(f'<rect x="0" y="{ty}" width="{W}" height="{hdr_h}" fill="{LAV_SOFT}"/>')
    p.append(f'<line x1="0" y1="{ty}" x2="{W}" y2="{ty}" stroke="{LAV_BORDER}" stroke-width="1.6"/>')
    p.append(f'<line x1="0" y1="{ty+hdr_h}" x2="{W}" y2="{ty+hdr_h}" stroke="{LAV_BORDER}" stroke-width="1.6"/>')
    for cx, lbl, anch in cols:
        p.append(
            f'<text x="{cx}" y="{ty+33}" text-anchor="{anch}" font-family="Inter,sans-serif" '
            f'font-size="16" font-weight="800" fill="{PLUM_DARK}">{lbl}</text>'
        )

    rows = [
        ("VGG-T³", "NVIDIA, CVPR 2026", "迭代 TTT 更新固定 MLP 压缩全局 KV", "Uniform (All Global)", "11.6× @ 1K", "迭代梯度更新，未利用置换等变全局闭式解", False),
        ("VGGT-Prime", "arXiv 2026.09", "逐头动态路由（Mean / 线性代理 / 精确）", "Head-wise Dynamic", "8×", "头级动态异构路由，硬件访存规整度受限", False),
        ("Zebra3D", "arXiv 2026.10", "加性线性核 + Tile-Sparse 混合", "Layer-wise (Early / Late)", "6.2×", "浅深两段静态切分，采用加性线性近似", False),
        ("LinearVGGT (Ours)", "Spectral 16L + 8L Hybrid", "16L 单步闭式 Bi-Delta + 8L 二维块稀疏", "SVD Spectral (16L + 8L)", "14.54× @ 1K", "置换等变全局闭式解 + 频谱选层 · 0.79% 蒸馏", True),
    ]

    row_h = 88
    y0 = ty + hdr_h
    for i, (name, venue, mech, order_c, scale, gap, is_ours) in enumerate(rows):
        ry = y0 + i * row_h
        if is_ours:
            p.append(f'<rect x="0" y="{ry}" width="{W}" height="{row_h+4}" fill="{LAV_SOFT}"/>')
            p.append(f'<rect x="0" y="{ry}" width="5" height="{row_h+4}" fill="{PLUM}"/>')
            p.append(f'<line x1="0" y1="{ry}" x2="{W}" y2="{ry}" stroke="{PLUM}" stroke-width="1.6"/>')
            p.append(f'<line x1="0" y1="{ry+row_h+4}" x2="{W}" y2="{ry+row_h+4}" stroke="{PLUM}" stroke-width="1.6"/>')
        else:
            p.append(f'<line x1="0" y1="{ry+row_h}" x2="{W}" y2="{ry+row_h}" stroke="{RULE}" stroke-width="1.2"/>')

        name_col = PLUM_DARK if is_ours else INK
        body_col = PLUM_DARK if is_ours else BODY
        wt_main = "800" if is_ours else "700"
        wt_zh = "600" if is_ours else "400"
        wt_en = "700" if is_ours else "500"

        p.append(f'<text x="22" y="{ry+38}" font-family="Inter,sans-serif" font-size="19.5" font-weight="{wt_main}" fill="{name_col}">{name}</text>')
        p.append(f'<text x="22" y="{ry+64}" font-family="Inter,sans-serif" font-size="14" font-weight="500" fill="{PLUM if is_ours else MUTE}">{venue}</text>')

        p.append(f'<text letter-spacing="0.2" x="286" y="{ry+50}" class="svg-serif" font-size="18" font-weight="{wt_zh}" fill="{body_col}">{mech}</text>')
        p.append(f'<text x="680" y="{ry+50}" font-family="Inter,sans-serif" font-size="16" font-weight="{wt_en}" fill="{body_col}">{order_c}</text>')
        p.append(f'<text x="930" y="{ry+50}" font-family="Inter,sans-serif" font-size="17" font-weight="{"800" if is_ours else "600"}" fill="{PLUM if is_ours else INK}">{scale}</text>')
        p.append(f'<text letter-spacing="0.2" x="1088" y="{ry+50}" class="svg-serif" font-size="17" font-weight="{wt_zh}" fill="{PLUM_DARK if is_ours else MID}">{gap}</text>')

    # Bottom synthesis cards: two core principled axes
    by = 462
    bh = 122
    bw = 716
    p.append(f'<rect x="0" y="{by}" width="{bw}" height="{bh}" rx="6" fill="{MIST}" stroke="{SLATE_BORDER}" stroke-width="1.4"/>')
    p.append(f'<rect x="0" y="{by}" width="5" height="{bh}" rx="2" fill="{INK}"/>')
    p.append(f'<text x="26" y="{by+36}" font-family="Inter,sans-serif" font-size="14.5" font-weight="800" letter-spacing="0.8" fill="{MUTED_INK}">PERMUTATION-EQUIVARIANT CLOSED-FORM SOLVE</text>')
    p.append(f'<text letter-spacing="0.3" x="26" y="{by+74}" class="svg-serif" font-size="20.5" font-weight="600" fill="{INK}">利用无序三维置换等变性，单步闭式解替代迭代 TTT</text>')
    p.append(f'<text letter-spacing="0.3" x="26" y="{by+104}" class="svg-serif" font-size="17" fill="{MID}">无需二阶微分与大规模重训，仅 0.79% 无标注室内参数（1.8 h）完成迁移</text>')

    rx = bw + 32
    p.append(f'<rect x="{rx}" y="{by}" width="{bw}" height="{bh}" rx="6" fill="{LAV_SOFT}" stroke="{LAV_BORDER}" stroke-width="1.5"/>')
    p.append(f'<rect x="{rx}" y="{by}" width="5" height="{bh}" rx="2" fill="{PLUM}"/>')
    p.append(f'<text x="{rx+26}" y="{by+36}" font-family="Inter,sans-serif" font-size="14.5" font-weight="800" letter-spacing="0.8" fill="{PLUM}">SPECTRAL LAYER SELECTION + 2D BLOCK-SPARSE</text>')
    p.append(f'<text letter-spacing="0.3" x="{rx+26}" y="{by+74}" class="svg-serif" font-size="20.5" font-weight="600" fill="{PLUM_DARK}">按 384 头频谱精准选层分流，兼顾硬件规整与精度</text>')
    p.append(f'<text letter-spacing="0.3" x="{rx+26}" y="{by+104}" class="svg-serif" font-size="17" fill="{BODY}">16 层低秩线性化 + 8 层二维块稀疏，千帧端到端提速 14.54× 且 8 基准保真</text>')

    p.append("</svg>")
    return "\n".join(p)


# ══════════════════════════════════════════════════════════════════════════════
# ASSEMBLE ALL 21 SLIDES
# ══════════════════════════════════════════════════════════════════════════════
def build_html() -> str:
    fonts_css = load_embedded_fonts_css()

    s01 = f"""
<section class="slide" data-slide="1">
  <div class="cover-mark">{brand_mark_svg(112)}</div>
  <div class="cover-wrap">
    <h1 class="cover-title">LinearVGGT: Sub-Quadratic<br>Multi-View 3D Reconstruction</h1>
    <div class="cover-rule"></div>
    <div class="cover-meta">
      <div class="cm-main">频谱引导的闭式双向 Delta 与块稀疏混合注意力</div>
      <div class="cm-plum">Spectral-Guided Closed-Form Bi-Delta &amp; 2D-Hilbert Block-Sparse Attention</div>
      <div class="cm-sub">SUSTech AI206 · Track 2 Final Defense · Group 4: 陶飞翔 (12512619), 陈展鹏 (12511732) · Fall 2026</div>
      <div class="cm-link">Code &amp; Report: <span>github.com/kevin258258/LinearVGGT</span></div>
    </div>
  </div>
  {footer_html(1, show_mark=False)}
</section>"""

    slides = [
        s01,
        content_slide(
            2,
            "VGGT excels at multi-view 3D — but hits an O(N²) wall",
            svg_02_motivation(),
            eyebrow="INTRODUCTION · PROBLEM & MOTIVATION",
            lead_html=(
                'Since CVPR 2025, <span class="hl">VGGT-1B</span> has become the standard feed-forward 3D backbone '
                '— overcoming COLMAP’s weak-texture and dynamic failures — yet its 24L global attention explodes to '
                '<span class="hl">757.9 s (96.2%)</span> at N = 1,000.'
            ),
            cite="VGGT-1B (Wang et al., CVPR 2025) · Measured on NVIDIA A800-80GB",
        ),
        content_slide(
            3,
            "14.54× faster at N = 1,000, matching VGGT-1B across 8 benchmarks",
            svg_02_intro(),
            eyebrow="OUR CONTRIBUTION · LINEARVGGT OVERVIEW",
            lead_html=(
                'Single-pass 1.04M-token inference drops from 757.9 s to <span class="hl">52.1 s</span>; '
                'only <span class="hl">0.79%</span> unlabeled indoor-distilled params retain '
                '<span class="hl">100.5% AUC@30</span>, <span class="hl">100.0% AUC@15</span>, and <span class="hl">100.7% 3D Comp</span>.'
            ),
            cite="NVIDIA A800-80GB · BF16",
        ),
        content_slide(
            4,
            "Positioning among 2026 linear, TTT & hybrid VGGT models",
            svg_03_related_work(),
            eyebrow="RELATED WORK · VGGT LINEAR & HYBRID ACCELERATION (2026)",
            lead_html=(
                'Recent VGGT adaptations explore iterative TTT (<span class="hl">VGG-T³</span>), '
                'dynamic head routing (<span class="hl">VGGT-Prime</span>), or shallow/deep linear–sparse hybrids (<span class="hl">Zebra3D</span>) — '
                'LinearVGGT combines <span class="hl">permutation-equivariant closed-form solving</span> with SVD spectral layer routing.'
            ),
            cite="Concurrent 2026 VGGT Linear / TTT / Hybrid Distillation Literature",
        ),
        divider_slide(
            5,
            "Part 1: Spectral Discovery & Pipeline",
            "Why 16 diffuse layers linearize cleanly while 8 high-rank layers require sparse routing",
        ),
        content_slide(
            6,
            "How do we diagnose each global attention head?",
            svg_04_spectral_metrics(),
            eyebrow="PART 1 · SPECTRAL METRICS",
            cite="VGGT-1B · 24 Global Layers × 16 Heads",
        ),
        content_slide(
            7,
            "384 global attention heads split into 16 diffuse and 8 sparse layers",
            svg_05_spectral_matrix(),
            eyebrow="PART 1 · SPECTRAL DISCOVERY",
            cite="VGGT-1B (Wang et al., CVPR 2025)",
        ),
        content_slide(
            8,
            "Respecting spectral boundaries is decisive (+66.2 pp)",
            svg_06_layer_ablation(),
            eyebrow="PART 1 · SPECTRAL ABLATION",
            lead_html=(
                'Under an identical 5-layer exact budget (<span class="hl">Hedgehog 19L, r = 16</span>), '
                'uniform spacing collapses to 21.3% AUC@30, while spectral selection reaches <span class="hl">87.5%</span>.'
            ),
        ),
        content_slide(
            9,
            "Three-stage unlabeled distillation (0.79% trainable params)",
            svg_07_pipeline(),
            eyebrow="PART 1 · OVERVIEW",
            lead_html=(
                'We freeze VGGT-1B and distill <span class="hl">16 linear layers</span>, '
                '<span class="hl">8 sparse indexers</span>, and a lightweight <span class="hl">joint LoRA</span> stage — '
                'zero 3D ground-truth labels required.'
            ),
        ),
        divider_slide(
            10,
            "Part 2: Closed-Form Bidirectional Delta",
            "From Softmax kernel and KDA / Gated DeltaNet to exact inverse Gram whitening",
        ),
        content_slide(
            11,
            "What is Linear Attention?",
            svg_09_what_is_linear(),
            eyebrow="PART 2 · LINEAR ATTENTION PRIMER",
            cite="Katharopoulos et al., ICML 2020",
        ),
        content_slide(
            12,
            "Delta Rule: KDA & Gated DeltaNet via Test-Time Training",
            svg_10_delta_rule(),
            eyebrow="PART 2 · FRONTIER LINEAR ATTENTION",
            lead_html=(
                'Following frontier hybrid LLMs — <span class="hl">Kimi Delta Attention (KDA, adopted in Kimi Linear)</span> '
                'and <span class="hl">Gated DeltaNet (GDN / GDA2)</span> — we adopt the error-correcting '
                '<span class="hl">Delta Rule</span> via online TTT.'
            ),
            cite="Kimi Linear / KDA (Moonshot AI, 2025) · Gated DeltaNet (ICLR 2025)",
        ),
        content_slide(
            13,
            "Unordered 3D views: global least-squares objective",
            svg_11_global_objective(),
            eyebrow="PART 2 · BI-DELTA FORMULATION",
            cite="Global Bidirectional Extension of Delta Rule",
        ),
        content_slide(
            14,
            "Our global solve vs. LLM Delta Rule: the Gram matrix",
            svg_12_compare_gram(),
            eyebrow="PART 2 · CORE THEORETICAL DIFFERENCE",
            cite="Exact Bidirectional Closed Form vs. 1-Step Streaming TTT",
        ),
        content_slide(
            15,
            "100× white-wall calculation: why (KᵀK)⁻¹ changes everything",
            svg_13_whitewall_calc(),
            eyebrow="PART 2 · CONCRETE NUMERICAL PROOF",
        ),
        content_slide(
            16,
            "From ideal solve to 1,000-view 3D: three practical pieces",
            svg_14_full_objective(),
            eyebrow="PART 2 · COMPLETE BI-DELTA OBJECTIVE",
        ),
        content_slide(
            17,
            "Selecting the strongest additive baseline: why PolaFormer?",
            svg_16_additive_baseline(),
            eyebrow="PART 2 · ADDITIVE LINEAR BASELINE SELECTION",
            lead_html=(
                'Under identical 19L Spectral-5 training (<span class="hl">r = 16, iso-data</span>), '
                '<span class="hl">PolaFormer (ICLR 2025)</span> outperforms ELU+1 and Hedgehog on every pose metric — '
                'and shares our bipolar sign split, isolating inverse Gram whitening.'
            ),
            cite="ELU+1 (ICML 2020) · Hedgehog (ICLR 2024) · PolaFormer (ICLR 2025)",
        ),
        content_slide(
            18,
            "Inverse Gram whitening cuts attention fit error by 7.72×",
            svg_15_operator_ablation(),
            eyebrow="PART 2 · BI-DELTA ABLATION VS. POLAFORMER",
            lead_html=(
                'Holding the 8 high-rank layers identically dense, <span class="hl">Bi-Delta (r = 8)</span> '
                'reduces 200-view 3D Chamfer error by <span class="hl">−36.8%</span> over PolaFormer (r = 24).'
            ),
        ),
        divider_slide(
            19,
            "Part 3: Block-Sparse Routing & Results",
            "2D-Hilbert dual-scored sparse routing, N = 1,000 Amdahl scaling, and 8 zero-shot benchmarks",
        ),
        content_slide(
            20,
            "2D-Hilbert block-sparse routing with dual scoring",
            svg_17_block_sparse(),
            eyebrow="PART 3 · 8 HIGH-RANK LAYERS",
            cite="MiniMax MSA2 + DeepSeek-V3.2 DSA (2025–2026)",
        ),
        content_slide(
            21,
            "Why Box-Envelope? Bounding block-max instead of averaging",
            svg_18_box_envelope(),
            eyebrow="PART 3 · SPARSE SCORING GEOMETRY",
            cite="Axis-Aligned Bounding-Box Upper Bound (cf. Quest, ICML 2024)",
        ),
        content_slide(
            22,
            "Single-variable sparse ablation: 16-Head, Box-Envelope & tail",
            svg_20_sparse_ablation(),
            eyebrow="PART 3 · SPARSE ROUTING ABLATION",
            lead_html=(
                'Retraining each indexer from scratch (<span class="hl">Long Office 200f, d = 0.15</span>) isolates '
                '<span class="hl">+24.0 pp</span> from 16-head routing, <span class="hl">+5.6 pp (+8.8 pp @ d = 0.10)</span> '
                'from pure Box-Envelope, and <span class="hl">+14.3 pp</span> from the compressed tail.'
            ),
            cite="Controlled Single-Variable Sparse Ablation · NVIDIA A800-80GB",
        ),
        content_slide(
            23,
            "Global attention drops below the fixed backbone floor",
            f'<div class="two-col-18"><div>{svg_18_amdahl()}</div><div>{html_18_trillium_table()}</div></div>',
            eyebrow="PART 3 · SCALING & FULL EVALUATION",
            cite="Zero-shot · 8 official benchmarks",
        ),
        content_slide(
            24,
            "Two residual boundaries — and clear next directions",
            svg_19_limits(),
            eyebrow="PART 3 · LIMITATIONS & CLOSING",
        ),
    ]

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>LinearVGGT — Final Defense</title>
<style>
{fonts_css}
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
@page {{ size: 1600px 900px; margin: 0; }}
html, body {{
  width: 1600px; background: #FFFFFF; color: {INK};
  font-family: 'Inter', 'Source Han Serif CN', 'Noto Sans CJK SC', sans-serif;
  -webkit-print-color-adjust: exact; print-color-adjust: exact;
  -webkit-font-smoothing: antialiased;
}}
.slide {{
  position: relative; width: 1600px; height: 900px;
  background: #FFFFFF; overflow: hidden;
  page-break-after: always; break-after: page;
}}
.slide.divider {{ background: {LAVENDER}; }}
.div-center {{
  position: absolute; inset: 0;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  padding: 0 110px; text-align: center;
}}
.div-title {{
  font-family: 'Source Serif 4', 'Source Han Serif CN', Georgia, serif;
  font-size: 74px; font-weight: 400; color: {PLUM_DARK};
  letter-spacing: -0.015em; line-height: 1.15;
}}
.div-sub {{
  margin-top: 26px; font-family: 'Source Serif 4', 'Source Han Serif CN', serif;
  font-size: 28px; color: {BODY}; max-width: 1220px; line-height: 1.48;
}}

.cover-mark {{ position: absolute; top: 64px; right: 72px; }}
.cover-wrap {{ position: absolute; top: 156px; left: 76px; right: 76px; }}
.cover-title {{
  font-family: 'Source Serif 4', 'Source Han Serif CN', Georgia, serif;
  font-size: 84px; font-weight: 400; color: {INK};
  line-height: 1.1; letter-spacing: -0.02em; max-width: 1300px;
}}
.cover-rule {{ width: 100%; height: 2px; background: {RULE}; margin: 52px 0 44px 0; }}
.cover-meta {{ display: flex; flex-direction: column; gap: 16px; }}
.cm-main {{
  font-family: 'Source Serif 4', 'Source Han Serif CN', serif;
  font-size: 36px; font-weight: 500; color: {INK};
}}
.cm-plum {{ font-size: 26px; font-weight: 600; color: {PLUM}; margin-top: 2px; }}
.cm-sub {{ font-size: 24px; color: {MID}; }}
.cm-link {{ font-size: 24px; color: {MID}; margin-top: 4px; }}
.cm-link span {{ color: {PLUM}; text-decoration: underline; text-underline-offset: 5px; }}

.pad {{
  position: absolute; top: 34px; left: 48px; right: 48px; bottom: 52px;
  display: flex; flex-direction: column;
}}
.eyebrow {{
  font-size: 15px; font-weight: 800; letter-spacing: 0.1em;
  color: {PLUM}; text-transform: uppercase; margin-bottom: 6px;
}}
.s-title {{
  font-family: 'Source Serif 4', 'Source Han Serif CN', Georgia, serif;
  font-size: 51px; font-weight: 400; color: {INK};
  letter-spacing: -0.015em; line-height: 1.12;
}}
.lead {{
  margin-top: 12px; font-size: 22px; line-height: 1.4;
  color: {BODY}; max-width: 1500px;
}}
.hl {{ color: {PLUM}; font-weight: 700; }}
.stage {{
  flex: 1; display: flex; align-items: center; justify-content: center;
  margin-top: 14px;
}}
.svg-serif {{ font-family: 'Source Serif 4', 'Source Han Serif CN', Georgia, serif; }}
.two-col-18 {{
  width: 100%; display: grid; grid-template-columns: 560px 1fr;
  gap: 36px; align-items: start; padding-top: 8px;
}}

.corner-mark {{ position: absolute; left: 32px; bottom: 14px; opacity: 0.9; }}
.corner-num {{
  position: absolute; right: 44px; bottom: 18px;
  text-align: right; font-size: 15px; color: {MUTE}; line-height: 1.3;
}}
.cite-inline {{ font-size: 14px; color: #8A8A96; }}
.cite-sep {{ margin: 0 8px; color: #C2C0CC; }}

table.tril-table {{
  width: 100%; border-collapse: collapse; font-size: 18.5px;
  font-variant-numeric: tabular-nums;
  border: 1.5px solid {LAV_BORDER};
}}
table.tril-table thead th {{
  text-align: right; padding: 13px 14px; font-size: 16px; font-weight: 800;
  color: {PLUM_DARK}; background: {LAV_SOFT};
  border-bottom: 1.8px solid {LAV_BORDER};
}}
table.tril-table thead th:first-child {{ text-align: left; }}
table.tril-table tbody td {{
  text-align: right; padding: 12.5px 14px;
  border-bottom: 1.2px solid {RULE}; color: {BODY};
}}
table.tril-table tbody td:first-child {{ text-align: left; color: {INK}; }}
table.tril-table .t-sub {{ font-size: 14.5px; color: {MUTE}; font-weight: 400; margin-left: 6px; }}
table.tril-table tr.hi-row td {{ background: {LAV_SOFT}; }}
table.tril-table tr.sum-row td {{
  background: #FAF8FC; border-top: 2px solid {PLUM};
  padding-top: 14px; padding-bottom: 14px;
}}

@media screen {{
  body {{
    width: 100vw; min-height: 100vh; background: #1B1A1F;
    display: flex; flex-direction: column; align-items: center; gap: 28px; padding: 28px 0;
  }}
  .slide {{ box-shadow: 0 18px 54px rgba(0,0,0,0.42); flex-shrink: 0; }}
  body.present {{ height: 100vh; overflow: hidden; padding: 0; gap: 0; justify-content: center; }}
  body.present .slide {{ display: none; box-shadow: none; }}
  body.present .slide.active {{ display: block; }}
}}
</style>
</head>
<body>
{"".join(slides)}
<script>
(function() {{
  const slides = Array.from(document.querySelectorAll('.slide'));
  let cur = 0, presenting = false;
  function fit() {{
    if (!presenting) {{ slides.forEach(s => s.style.transform = ''); return; }}
    const sc = Math.min(window.innerWidth / 1600, window.innerHeight / 900);
    slides[cur].style.transform = `scale(${{sc}})`;
  }}
  function show(i) {{
    cur = Math.max(0, Math.min(slides.length - 1, i));
    slides.forEach((s, k) => s.classList.toggle('active', k === cur));
    fit();
  }}
  window.addEventListener('resize', fit);
  window.addEventListener('keydown', e => {{
    if (e.key === 'p' || e.key === 'P') {{
      presenting = !presenting;
      document.body.classList.toggle('present', presenting);
      if (presenting) show(cur); else fit();
    }} else if (presenting && (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown')) {{
      e.preventDefault(); show(cur + 1);
    }} else if (presenting && (e.key === 'ArrowLeft' || e.key === 'PageUp')) {{
      e.preventDefault(); show(cur - 1);
    }} else if (presenting && e.key === 'Escape') {{
      presenting = false; document.body.classList.remove('present'); fit();
    }}
  }});
}})();
</script>
</body>
</html>"""


def main() -> None:
    html = build_html()
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote standalone offline HTML: {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")
    subprocess.run([
        "chromium", "--headless", "--disable-gpu", "--no-sandbox",
        "--run-all-compositor-stages-before-draw",
        "--print-to-pdf-no-header",
        f"--print-to-pdf={OUT_PDF}",
        OUT_HTML.as_uri(),
    ], check=True)
    print(f"Exported 16:9 vector PDF: {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
