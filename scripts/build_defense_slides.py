#!/usr/bin/env python3
"""Build the 12-slide 16:9 LinearVGGT Final Defense Deck in unified OPSD / Tufte / design-ppt
editorial aesthetic, 1:1 matching report/LinearVGGT_Report_ZH.pdf.

Outputs:
  - report/LinearVGGT_Defense_Slides.html  (100% standalone offline-safe interactive presentation)
  - report/LinearVGGT_Defense_Slides.pdf   (12 crisp 1920x1080 16:9 slides via Chromium print-to-pdf)
"""

from __future__ import annotations

import base64
import io
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
FIG_DIR = REPO / "report" / "figures"
OUT_HTML = REPO / "report" / "LinearVGGT_Defense_Slides.html"
OUT_PDF = REPO / "report" / "LinearVGGT_Defense_Slides.pdf"
TMP_DIR = Path("/tmp/defense_slides_opsd")
TMP_DIR.mkdir(parents=True, exist_ok=True)


def pdf_to_data_uri(pdf_path: Path, dpi: int = 210) -> str:
    stem = TMP_DIR / pdf_path.stem
    subprocess.run(
        ["pdftoppm", "-png", "-r", str(dpi), "-singlefile", str(pdf_path), str(stem)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    png_path = Path(f"{stem}.png")
    im = Image.open(png_path).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def img_to_data_uri(img_path: Path, max_w: int = 1600) -> str:
    im = Image.open(img_path).convert("RGB")
    if im.width > max_w:
        nh = int(im.height * (max_w / im.width))
        im = im.resize((max_w, nh), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_h20_opsd_data_uri() -> str:
    """Render real NVIDIA H20 profiling data from smoke_report.json in unified OPSD / Tufte palette."""
    report_path = REPO / "outputs" / "smoke_test" / "smoke_report.json"
    data = json.loads(report_path.read_text(encoding="utf-8"))
    prof = data["profiling"]

    ns = sorted(int(k) for k in prof.keys())
    patch = np.array([prof[str(n)]["patch_embed"] / 1000.0 for n in ns])
    frame = np.array([prof[str(n)]["frame_attn"] / 1000.0 for n in ns])
    heads = np.array([prof[str(n)]["heads"] / 1000.0 for n in ns])
    glob = np.array([prof[str(n)]["global_attn"] / 1000.0 for n in ns])
    fixed = patch + frame + heads
    pct = np.array([prof[str(n)]["global_attn_pct"] for n in ns])
    vram = np.array([prof[str(n)]["peak_vram_gb"] for n in ns])

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Noto Serif", "Georgia"],
        "axes.edgecolor": "#3A3336",
        "axes.linewidth": 0.9,
        "text.color": "#221E20",
        "axes.labelcolor": "#221E20",
        "xtick.color": "#4A4246",
        "ytick.color": "#4A4246",
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 3.65), dpi=220, facecolor="#FFFFFF")
    for ax in axes:
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="y", color="#ECE8EA", linewidth=0.75)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=10.5)

    # Panel (a): Stacked latency breakdown (Fixed Backbone vs 24L Global Attn)
    ax = axes[0]
    x = np.arange(len(ns))
    w = 0.58
    ax.bar(x, fixed, w, label="Fixed Backbone (DINOv2 + Frame + Heads)", color="#D7D0D4", edgecolor="#5C5458", linewidth=0.7)
    ax.bar(x, glob, w, bottom=fixed, label="24× Global Attention  O(N²)", color="#9E416C", edgecolor="#521E5A", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("Number of Views N", fontsize=11)
    ax.set_ylabel("Latency (s) ↓", fontsize=11)
    ax.set_title("(a) H20 Component Latency (BF16)", fontsize=12.5, fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.annotate("73.3 s", (x[-1], fixed[-1] + glob[-1]), textcoords="offset points", xytext=(0, 5),
                ha="center", fontsize=10, fontweight="bold", color="#521E5A")

    # Panel (b): Global attention share (%) vs N
    ax = axes[1]
    ax.plot(ns, pct, "-o", color="#9E416C", linewidth=2.2, markersize=6.5,
            markerfacecolor="#9E416C", markeredgecolor="#521E5A", markeredgewidth=1.0)
    ax.fill_between(ns, 30, pct, color="#FAF2F5", alpha=0.85, zorder=0)
    ax.axhline(50.0, color="#8A8286", linestyle="--", linewidth=1.0)
    ax.text(252, 52.0, "50% dominance threshold", ha="right", va="bottom", fontsize=9.2, color="#6C6468", style="italic")
    label_ns_b = {8: (14, -10), 32: (22, -6), 64: (0, 9), 128: (0, 9), 200: (0, 9), 256: (-8, 9)}
    for n, p in zip(ns, pct):
        if n in label_ns_b:
            dx, dy = label_ns_b[n]
            ax.annotate(f"{p:.1f}%", (n, p), textcoords="offset points", xytext=(dx, dy),
                        ha="center", fontsize=9.5, fontweight="bold" if n == 256 else "normal",
                        color="#521E5A" if n == 256 else "#3A3336")
    ax.set_ylim(30, 102)
    ax.set_xlim(0, 270)
    ax.set_xlabel("Number of Views N", fontsize=11)
    ax.set_ylabel("Global Attn Share (%)", fontsize=11)
    ax.set_title("(b) Quadratic Bottleneck Share", fontsize=12.5, fontweight="bold", pad=10)

    # Panel (c): Peak VRAM scaling
    ax = axes[2]
    ax.plot(ns, vram, "-s", color="#2F4B68", linewidth=2.2, markersize=6.0,
            markerfacecolor="#FFFFFF", markeredgecolor="#2F4B68", markeredgewidth=1.6, label="VGGT-1B Peak VRAM")
    ax.axhline(24.0, color="#9E416C", linestyle="--", linewidth=1.2, label="24 GB Consumer GPU Limit")
    label_ns_c = {8: (28, -5), 64: (-4, 9), 128: (-6, 9), 200: (-10, 9), 256: (-28, 3)}
    for n, v in zip(ns, vram):
        if n in label_ns_c:
            dx, dy = label_ns_c[n]
            ax.annotate(f"{v:.1f} GB", (n, v), textcoords="offset points", xytext=(dx, dy),
                        ha="center", fontsize=9.5, fontweight="bold" if n == 256 else "normal",
                        color="#2F4B68")
    ax.set_ylim(4, 33.5)
    ax.set_xlim(0, 272)
    ax.set_xlabel("Number of Views N", fontsize=11)
    ax.set_ylabel("Peak GPU VRAM (GB)", fontsize=11)
    ax.set_title("(c) Peak Memory on NVIDIA H20", fontsize=12.5, fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")

    fig.tight_layout(w_pad=2.4)
    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", dpi=220, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_html() -> str:
    figs = {
        "f01": pdf_to_data_uri(FIG_DIR / "fig_01_spectral_matrix.pdf", dpi=220),
        "f02": pdf_to_data_uri(FIG_DIR / "fig_02_multiview_modes.pdf", dpi=210),
        "f03": pdf_to_data_uri(FIG_DIR / "fig_03_arch_overview.pdf", dpi=220),
        "f04": pdf_to_data_uri(FIG_DIR / "fig_04_bidelta_theory.pdf", dpi=220),
        "f05": pdf_to_data_uri(FIG_DIR / "fig_05_sparse_triton.pdf", dpi=220),
        "f06": pdf_to_data_uri(FIG_DIR / "fig_06_distill_flow.pdf", dpi=210),
        "f07": pdf_to_data_uri(FIG_DIR / "fig_07_distill_diag.pdf", dpi=210),
        "p7s": pdf_to_data_uri(FIG_DIR / "paper_fig_7scenes.pdf", dpi=220),
        "psc": pdf_to_data_uri(FIG_DIR / "paper_fig_scaling.pdf", dpi=220),
        "pab": pdf_to_data_uri(FIG_DIR / "paper_fig_ablation.pdf", dpi=220),
        "h20": render_h20_opsd_data_uri(),
    }

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>LinearVGGT — SUSTech AI206 Final Defense</title>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/gsap/3.12.5/gsap.min.js" defer></script>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js" defer></script>
  <style>
    :root {{
      /* 1:1 Unified OPSD + Tufte + design-ppt Editorial System */
      --bg:          #FFFFFF;
      --bg-warm:     #FAF8F9;
      --bg-dark:     #171316;
      --bg-dark-2:   #211B1F;
      --ink:         #221E20;
      --ink-sub:     #5C5458;
      --ink-mute:    #8A8286;
      --ink-light:   #F7F4F5;
      --ink-light-2: rgba(247, 244, 245, 0.72);
      --ink-light-m: rgba(247, 244, 245, 0.45);
      --rule:        #D6D0D3;
      --rule-faint:  #ECE8EA;
      --rule-dark:   rgba(247, 244, 245, 0.14);

      --plum:        #9E416C;
      --plum-deep:   #521E5A;
      --plum-light:  #D98CB0;
      --blush:       #FAF2F5;
      --slate:       #2F4B68;
      --slate-soft:  #EDF2F7;

      --font-serif:  'Source Han Serif CN', 'Noto Serif', 'Songti SC', Georgia, serif;
      --font-sans:   'Noto Sans CJK SC', 'Inter', 'Helvetica Neue', sans-serif;
      --font-mono:   'DejaVu Sans Mono', 'Space Mono', monospace;
    }}

    * {{ margin: 0; padding: 0; box-sizing: border-box; border-radius: 0 !important; }}

    html, body {{
      width: 100vw; height: 100vh; overflow: hidden;
      background: var(--bg); color: var(--ink);
      font-family: var(--font-sans);
      -webkit-font-smoothing: antialiased;
    }}

    #webgl-bg {{
      position: fixed; inset: 0; width: 100vw; height: 100vh;
      z-index: 0; pointer-events: none;
    }}

    .noise-overlay {{
      position: fixed; inset: 0; z-index: 9990; pointer-events: none; opacity: 0.025;
      background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
      background-size: 180px 180px;
    }}

    .slide-container {{ position: relative; width: 100vw; height: 100vh; overflow: hidden; }}

    .slide {{
      position: absolute; inset: 0; width: 100vw; height: 100vh;
      opacity: 0; pointer-events: none; z-index: 5;
      background: var(--bg); color: var(--ink);
      display: flex; flex-direction: column;
      padding: 44px 64px 40px 64px;
      overflow: hidden;
    }}
    .slide.active {{ opacity: 1; pointer-events: all; z-index: 10; }}

    .slide-dark {{ background: var(--bg-dark); color: var(--ink-light); }}

    .grid-guide {{
      position: absolute; inset: 0; pointer-events: none; z-index: 1;
      background-image:
        linear-gradient(to right, rgba(34, 30, 32, 0.032) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(34, 30, 32, 0.032) 1px, transparent 1px);
      background-size: 80px 80px;
    }}
    .slide-dark .grid-guide {{
      background-image:
        linear-gradient(to right, rgba(247, 244, 245, 0.035) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(247, 244, 245, 0.035) 1px, transparent 1px);
    }}

    .svg-deco {{ position: absolute; pointer-events: none; z-index: 2; }}
    .slide-inner {{ position: relative; z-index: 10; display: flex; flex-direction: column; height: 100%; width: 100%; }}

    /* ── Header Bar (Editorial Top Metadata & Title) ── */
    .hdr-meta {{
      display: flex; justify-content: space-between; align-items: center;
      font-family: var(--font-mono); font-size: 12px; letter-spacing: 0.16em;
      text-transform: uppercase; color: var(--ink-mute);
      padding-bottom: 10px; border-bottom: 1px solid var(--rule-faint);
      margin-bottom: 18px; flex-shrink: 0;
    }}
    .slide-dark .hdr-meta {{ color: var(--ink-light-m); border-bottom-color: var(--rule-dark); }}
    .hdr-tag {{ color: var(--plum); font-weight: 700; }}
    .slide-dark .hdr-tag {{ color: var(--plum-light); }}

    .slide-title {{
      font-family: var(--font-serif); font-size: 36px; font-weight: 700;
      line-height: 1.18; letter-spacing: -0.015em; color: var(--ink);
      margin-bottom: 6px; flex-shrink: 0;
    }}
    .slide-dark .slide-title {{ color: var(--ink-light); }}

    .slide-sub {{
      font-family: var(--font-serif); font-style: italic; font-size: 17px;
      color: var(--ink-sub); margin-bottom: 18px; flex-shrink: 0;
    }}
    .slide-dark .slide-sub {{ color: var(--ink-light-2); }}

    /* ── Reusable OPSD / Tufte Components (ZERO rounded cards, ZERO shadows) ── */
    .left-bar {{
      border-left: 3.5px solid var(--plum);
      padding: 8px 0 8px 18px;
    }}
    .left-bar-slate {{
      border-left: 3.5px solid var(--slate);
      padding: 8px 0 8px 18px;
    }}
    .left-bar-ink {{
      border-left: 3.5px solid var(--ink);
      padding: 8px 0 8px 18px;
    }}
    .slide-dark .left-bar {{ border-left-color: var(--plum-light); }}

    .frame-hairline {{
      border: 1px solid var(--rule); background: #FFFFFF; padding: 14px 18px;
    }}
    .frame-plum {{
      border: 1px solid var(--plum); border-left: 4px solid var(--plum);
      background: #FFFFFF; padding: 14px 18px;
    }}
    .slide-dark .frame-dark {{
      border: 1px solid var(--rule-dark); border-left: 3.5px solid var(--plum-light);
      background: var(--bg-dark-2); padding: 14px 18px;
    }}

    .fig-wrap {{
      flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center;
      overflow: hidden;
    }}
    .fig-wrap img {{
      max-width: 100%; max-height: 100%; object-fit: contain; display: block;
    }}

    .eq-box {{
      font-family: var(--font-serif); font-style: italic; font-size: 20px;
      line-height: 1.5; padding: 14px 20px;
      border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule);
      background: var(--bg-warm); color: var(--ink);
    }}
    .slide-dark .eq-box {{
      border-color: var(--rule-dark); background: var(--bg-dark-2); color: var(--ink-light);
    }}

    .strip-3 {{
      display: grid; grid-template-columns: repeat(3, 1fr); gap: 24px;
      padding-top: 14px; border-top: 1px solid var(--rule); flex-shrink: 0;
    }}
    .strip-4 {{
      display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px;
      padding-top: 14px; border-top: 1px solid var(--rule); flex-shrink: 0;
    }}
    .strip-2 {{
      display: grid; grid-template-columns: 1fr 1fr; gap: 28px;
      padding-top: 14px; border-top: 1px solid var(--rule); flex-shrink: 0;
    }}

    .kpi-num {{
      font-family: var(--font-mono); font-size: 38px; font-weight: 700;
      line-height: 1.05; letter-spacing: -0.02em; color: var(--plum);
    }}
    .slide-dark .kpi-num {{ color: var(--plum-light); }}
    .kpi-lbl {{
      font-size: 13px; color: var(--ink-sub); margin-top: 4px; line-height: 1.4;
    }}
    .slide-dark .kpi-lbl {{ color: var(--ink-light-2); }}

    .pt-head {{
      font-size: 16px; font-weight: 700; color: var(--ink); margin-bottom: 4px;
    }}
    .slide-dark .pt-head {{ color: var(--ink-light); }}
    .pt-body {{
      font-size: 14px; color: var(--ink-sub); line-height: 1.5;
    }}
    .slide-dark .pt-body {{ color: var(--ink-light-2); }}

    table.clean-tbl {{
      width: 100%; border-collapse: collapse; font-size: 14px;
      font-variant-numeric: tabular-nums;
    }}
    table.clean-tbl th {{
      text-align: left; font-weight: 700; padding: 8px 10px;
      border-top: 1.5px solid var(--ink); border-bottom: 1px solid var(--ink);
      color: var(--ink); font-size: 13px;
    }}
    table.clean-tbl td {{
      padding: 7px 10px; border-bottom: 1px solid var(--rule-faint); color: var(--ink-sub);
    }}
    table.clean-tbl tr.row-hi td {{
      background: var(--blush); color: var(--ink); font-weight: 700;
      border-top: 1px solid var(--plum); border-bottom: 1.5px solid var(--ink);
    }}
    .num-r {{ text-align: right !important; font-family: var(--font-mono); font-size: 13px; }}
    .plum-b {{ color: var(--plum-deep) !important; font-weight: 700; }}

    /* ── Slide Footer Navigation ── */
    .nav-dots {{
      position: fixed; right: 20px; top: 50%; transform: translateY(-50%);
      z-index: 9999; display: flex; flex-direction: column; gap: 10px;
    }}
    .nav-dot {{
      width: 6px; height: 6px; background: var(--ink-mute); cursor: pointer;
      opacity: 0.45; transition: transform 0.25s ease, opacity 0.25s ease;
    }}
    .nav-dot.active {{ background: var(--plum); opacity: 1; transform: scale(1.7); }}

    .slide-counter {{
      position: fixed; bottom: 14px; right: 64px; z-index: 9999;
      font-family: var(--font-mono); font-size: 11px; letter-spacing: 0.14em;
      color: var(--ink-mute);
    }}
    .progress-bar {{
      position: fixed; bottom: 0; left: 0; height: 3px;
      background: var(--plum); z-index: 9999; transition: width 0.4s ease;
    }}

    /* ── Centered Axis Layout (Slide 12 Closing) ── */
    .center-axis {{
      display: flex; flex-direction: column; align-items: center;
      justify-content: center; text-align: center; height: 100%;
    }}
    .axis-rule {{
      width: 240px; height: 1px; background: rgba(247, 244, 245, 0.28);
      margin: 22px 0;
    }}

    /* ── Exact 16:9 Print-to-PDF (1920 x 1080) ── */
    @media print {{
      @page {{ margin: 0; size: 1920px 1080px; }}
      html, body {{
        width: 1920px; height: auto; overflow: visible !important;
        -webkit-print-color-adjust: exact; print-color-adjust: exact;
      }}
      .slide-container {{ width: 1920px; height: auto; overflow: visible !important; }}
      .slide {{
        position: relative !important; opacity: 1 !important; pointer-events: auto !important;
        width: 1920px !important; height: 1080px !important;
        page-break-after: always; break-after: page;
        padding: 58px 86px 52px 86px;
      }}
      .slide:last-child {{ page-break-after: auto; break-after: auto; }}
      .nav-dots, .slide-counter, .progress-bar, #webgl-bg, .noise-overlay {{ display: none !important; }}
      .slide-elem {{ opacity: 1 !important; transform: none !important; }}
    }}
  </style>
</head>
<body>
  <canvas id="webgl-bg"></canvas>
  <div class="noise-overlay"></div>
  <div class="nav-dots" id="navDots"></div>
  <div class="slide-counter" id="slideCounter">01 / 12</div>
  <div class="progress-bar" id="progressBar" style="width: 8.33%;"></div>

  <div class="slide-container" id="slideContainer">

    <!-- ════════════════════════════════════════════════════════════════════
         SLIDE 01: HERO TITLE (DARK EDITORIAL COVER)
         ════════════════════════════════════════════════════════════════════ -->
    <section class="slide slide-dark active" data-slide="0">
      <div class="grid-guide"></div>
      <svg class="svg-deco" style="top:0; right:0; width:56%; height:100%;" viewBox="0 0 900 1080" fill="none">
        <circle cx="620" cy="460" r="340" stroke="rgba(217,140,176,0.14)" stroke-width="1"/>
        <circle cx="620" cy="460" r="230" stroke="rgba(247,244,245,0.08)" stroke-width="0.8" stroke-dasharray="4 6"/>
        <circle cx="620" cy="460" r="120" stroke="rgba(217,140,176,0.22)" stroke-width="1"/>
        <line x1="620" y1="60" x2="620" y2="860" stroke="rgba(247,244,245,0.06)" stroke-width="0.8"/>
        <line x1="220" y1="460" x2="900" y2="460" stroke="rgba(247,244,245,0.06)" stroke-width="0.8"/>
        <path d="M 320 620 Q 520 260, 820 340" stroke="#C96A93" stroke-width="2" fill="none" opacity="0.65"/>
        <circle cx="620" cy="460" r="5" fill="#D98CB0"/>
      </svg>

      <div class="slide-inner" style="justify-content: space-between;">
        <div class="hdr-meta slide-elem">
          <span><span class="hdr-tag">SUSTech AI206</span> &nbsp;·&nbsp; 3D Vision Perception &amp; Reconstruction (Fall 2026)</span>
          <span>Track 2 &nbsp;·&nbsp; Final Defense</span>
        </div>

        <div style="max-width: 78%; margin: auto 0;">
          <div style="font-family: var(--font-mono); font-size: 14px; letter-spacing: 0.22em; color: var(--plum-light); margin-bottom: 20px;" class="slide-elem">
            SUB-QUADRATIC MILLION-TOKEN 3D RECONSTRUCTION
          </div>
          <h1 style="font-family: var(--font-serif); font-size: 72px; font-weight: 700; line-height: 1.08; letter-spacing: -0.02em; color: var(--ink-light); margin-bottom: 24px;" class="slide-elem">
            LinearVGGT
          </h1>
          <div class="left-bar slide-elem" style="max-width: 820px; margin-bottom: 28px;">
            <div style="font-family: var(--font-serif); font-size: 30px; font-weight: 600; line-height: 1.38; color: var(--ink-light);">
              频谱引导的闭式双向 Delta 与块稀疏混合注意力
            </div>
            <div style="font-family: var(--font-serif); font-style: italic; font-size: 18px; color: var(--ink-light-2); margin-top: 8px;">
              Spectral-Guided Closed-Form Bidirectional Delta &amp; 2D-Hilbert Block-Sparse Attention
            </div>
          </div>
        </div>

        <div class="strip-4 slide-elem" style="border-top-color: var(--rule-dark); padding-top: 22px;">
          <div>
            <div class="kpi-num">14.54×</div>
            <div class="kpi-lbl">N = 1,000 帧端到端加速<br>757.9 s → 52.1 s (1.04M Token)</div>
          </div>
          <div>
            <div class="kpi-num">8 大基准</div>
            <div class="kpi-lbl">81 组零样本全覆盖（室内·物体·动态·室外）<br>全基准宏平均 AUC@30 净胜 +0.38 pp</div>
          </div>
          <div>
            <div class="kpi-num">0.79%</div>
            <div class="kpi-lbl">零泄露无标注蒸馏可训练参数<br>单卡 A800 约 1.8 h · 43 MB 增量</div>
          </div>
          <div style="border-left: 1px solid var(--rule-dark); padding-left: 22px; display:flex; flex-direction:column; justify-content:center;">
            <div style="font-size: 15px; font-weight: 600; color: var(--ink-light);">个人独立项目 · Track 2</div>
            <div style="font-family: var(--font-mono); font-size: 12px; color: var(--ink-light-m); margin-top: 6px;">
              Part A (SfM vs VGGT) + Part E (次二次加速)<br>NVIDIA H20 (95 GB) &amp; A800 (80 GB)
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- ════════════════════════════════════════════════════════════════════
         SLIDE 02: MOTIVATION — PART A BASELINE & QUADRATIC CLIFF
         ════════════════════════════════════════════════════════════════════ -->
    <section class="slide" data-slide="1">
      <div class="grid-guide"></div>
      <div class="slide-inner">
        <div class="hdr-meta slide-elem">
          <span><span class="hdr-tag">01 / MOTIVATION</span> &nbsp;·&nbsp; Part A 基线评测与二次算力瓶颈</span>
          <span>COLMAP vs. VGGT-1B &nbsp;|&nbsp; 02 / 12</span>
        </div>

        <h2 class="slide-title slide-elem">前馈三维模型突破了 SfM 失效边界，却受困于 O(N²) 全局注意力</h2>
        <p class="slide-sub slide-elem">统一 Sim(3) 评测定位两代范式分野：唯一制约千帧大场景扩展的瓶颈是 24 层跨视角全局注意力</p>

        <!-- Top Row: Part A Comparison Table (Left) + Quadratic Law & Research Questions (Right) -->
        <div style="display: grid; grid-template-columns: 1.38fr 1fr; gap: 36px; flex-shrink: 0; margin-bottom: 18px; align-items: stretch;" class="slide-elem">
          <table class="clean-tbl">
            <thead>
              <tr>
                <th>代表性退化场景</th>
                <th>COLMAP (SfM)</th>
                <th>VGGT-1B</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>弱纹理白墙</strong> (No-Texture)</td>
                <td>注册率 0%（配准崩溃）</td>
                <td class="plum-b">100% 注册 · CD 5.77 cm</td>
              </tr>
              <tr>
                <td><strong>动态行人</strong> (Walking)</td>
                <td>漂浮点云 CD 109.9 cm</td>
                <td class="plum-b">全局抑噪 · CD 15.02 cm</td>
              </tr>
              <tr>
                <td><strong>稀疏大基线</strong> (Office 32)</td>
                <td>注册率仅 31.3%</td>
                <td class="plum-b">100% 注册 · AUC@30 95.2%</td>
              </tr>
              <tr class="row-hi">
                <td><strong>长序列代价</strong> (N = 1,000)</td>
                <td>需后端 BA 增量拼接</td>
                <td class="plum-b">757.9 s（全局占 96.2%）</td>
              </tr>
            </tbody>
          </table>

          <div style="display: flex; flex-direction: column; justify-content: space-between; gap: 12px;">
            <div class="eq-box" style="padding: 12px 18px; font-size: 19px;">
              T(N) = 40.70 · N + 1.212 · N<sup>2</sup> &nbsp;(ms, H20)
              <div style="font-style: normal; font-family: var(--font-sans); font-size: 13px; color: var(--ink-sub); margin-top: 5px;">
                DINOv2、帧内注意力与 DPT 头严格线性；超过 34 帧后全局二次项主导延迟。
              </div>
            </div>
            <div class="left-bar" style="padding: 6px 0 6px 16px;">
              <div class="pt-head" style="font-size: 15px;">核心研究问题</div>
              <div class="pt-body" style="font-size: 13.5px; line-height: 1.52;">
                <strong>Q1</strong>：VGGT 内部 24 层全局注意力究竟各自在计算什么？<br>
                <strong>Q2</strong>：能否顺应其内在分工，不牺牲精度地将全网转化为严格 O(N)？
              </div>
            </div>
          </div>
        </div>

        <!-- Bottom Row: Full-Width Unified OPSD 3-Panel H20 Profiling Figure -->
        <div style="flex: 1; min-height: 0; display: flex; flex-direction: column; border-top: 1px solid var(--rule); padding-top: 14px;" class="slide-elem">
          <div class="fig-wrap">
            <img src="{figs['h20']}" alt="H20 Profiling">
          </div>
          <div style="font-size: 13px; color: var(--ink-sub); text-align: center; margin-top: 6px; font-family: var(--font-serif); font-style: italic; flex-shrink: 0;">
            NVIDIA H20 分模块实测：N = 256 时全局注意力占 90.5%；A800 扩展至 N = 1,000 时飙升至 96.2%（728.8 s）
          </div>
        </div>
      </div>
    </section>

    <!-- ════════════════════════════════════════════════════════════════════
         SLIDE 03: DISCOVERY 1 — 384-HEAD SPECTRAL MATRIX & CURVES
         ════════════════════════════════════════════════════════════════════ -->
    <section class="slide" data-slide="2">
      <div class="grid-guide"></div>
      <div class="slide-inner">
        <div class="hdr-meta slide-elem">
          <span><span class="hdr-tag">02 / SPECTRAL DISCOVERY</span> &nbsp;·&nbsp; 384 头全局注意力频谱解剖</span>
          <span>FIG. 01 · SVD eRank / Entropy / Frame-0 &nbsp;|&nbsp; 03 / 12</span>
        </div>

        <h2 class="slide-title slide-elem">24 层全局注意力并非均质，而是清晰的三阶段“三明治”分化</h2>
        <p class="slide-sub slide-elem">对全部 24 层 × 16 头跨视角注意力矩阵实施 SVD 有效秩、香农熵与首帧质量诊断</p>

        <div class="fig-wrap slide-elem" style="margin: 4px 0 12px 0;">
          <img src="{figs['f01']}" alt="384-Head Spectral Anatomy">
        </div>

        <div class="strip-3 slide-elem">
          <div class="left-bar-slate">
            <div class="pt-head" style="color: var(--slate);">浅层 &amp; 深层弥散区 · 16 层</div>
            <div class="pt-body">L00–09、L17–18、L20–23 呈高熵低秩平滑分布，天然适合线性关联记忆压缩。</div>
          </div>
          <div class="left-bar">
            <div class="pt-head" style="color: var(--plum);">中层极线高秩区 · 7 层</div>
            <div class="pt-body">L10–L16 有效秩骤升至峰值 379.4，熵值跌至 0.545——高秩与高稀疏同源共生。</div>
          </div>
          <div class="left-bar-ink">
            <div class="pt-head">L19 首帧坐标锚定枢纽 · 1 层</div>
            <div class="pt-body">虽低秩却将 47.9% 跨帧权重投向第 0 帧，专职维系全局世界坐标系。</div>
          </div>
        </div>
      </div>
    </section>

    <!-- ════════════════════════════════════════════════════════════════════
         SLIDE 04: DISCOVERY 2 — REAL 3-MODE MULTIVIEW & CAUSAL ABLATION
         ════════════════════════════════════════════════════════════════════ -->
    <section class="slide" data-slide="3">
      <div class="grid-guide"></div>
      <div class="slide-inner">
        <div class="hdr-meta slide-elem">
          <span><span class="hdr-tag">03 / ACTIVATION ANATOMY</span> &nbsp;·&nbsp; 空间交互机理与因果选层验证</span>
          <span>FIG. 02 · TUM Long Office &nbsp;|&nbsp; 04 / 12</span>
        </div>

        <h2 class="slide-title slide-elem">空间激活验证三阶段分工：顺应频谱选层净胜 +75.9 pp</h2>
        <p class="slide-sub slide-elem">同一多视角场景在三类层中的真实交互形态，以及固定 5 层预算下的严格对照消融</p>

        <div class="fig-wrap slide-elem" style="margin: 2px 0 12px 0;">
          <img src="{figs['f02']}" alt="3-Mode Multi-View Activation">
        </div>

        <div style="display: grid; grid-template-columns: 1.5fr 1fr; gap: 28px; padding-top: 12px; border-top: 1px solid var(--rule); flex-shrink: 0;" class="slide-elem">
          <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px;">
            <div class="frame-hairline">
              <div style="font-family: var(--font-mono); font-size: 11px; color: var(--ink-mute);">逆向首尾 5 层</div>
              <div style="font-family: var(--font-mono); font-size: 26px; font-weight: 700; color: var(--ink-mute); margin-top: 4px;">5.31%</div>
              <div style="font-size: 12px; color: var(--ink-mute);">Long Office AUC@30</div>
            </div>
            <div class="frame-hairline">
              <div style="font-family: var(--font-mono); font-size: 11px; color: var(--ink-mute);">LLM 惯例等距 5 层</div>
              <div style="font-family: var(--font-mono); font-size: 26px; font-weight: 700; color: var(--ink-sub); margin-top: 4px;">10.75%</div>
              <div style="font-size: 12px; color: var(--ink-mute);">L02/07/12/17/22</div>
            </div>
            <div class="frame-plum">
              <div style="font-family: var(--font-mono); font-size: 11px; color: var(--plum);">SVD 频谱中层 5 层</div>
              <div style="font-family: var(--font-mono); font-size: 26px; font-weight: 700; color: var(--plum-deep); margin-top: 4px;">86.68%</div>
              <div style="font-size: 12px; color: var(--plum); font-weight: 600;">+75.93 pp 净胜</div>
            </div>
          </div>
          <div class="left-bar" style="display:flex; flex-direction:column; justify-content:center;">
            <div class="pt-head">因果结论：16 / 8 非对称架构</div>
            <div class="pt-body">进一步补入过渡肩层 L10/L16 与首帧锚定枢纽 L19 形成最终 8 层后，200 帧闭环 ATE 再降 <strong>61.9%</strong>。</div>
          </div>
        </div>
      </div>
    </section>

    <!-- ════════════════════════════════════════════════════════════════════
         SLIDE 05: METHOD OVERVIEW — LINEARVGGT ARCHITECTURE
         ════════════════════════════════════════════════════════════════════ -->
    <section class="slide" data-slide="4">
      <div class="grid-guide"></div>
      <div class="slide-inner">
        <div class="hdr-meta slide-elem">
          <span><span class="hdr-tag">04 / ARCHITECTURE</span> &nbsp;·&nbsp; LinearVGGT 非对称双路次二次框架</span>
          <span>FIG. 03 · Strict O(N) Bidirectional &nbsp;|&nbsp; 05 / 12</span>
        </div>

        <h2 class="slide-title slide-elem">不搞“一刀切”：16 层闭式线性记忆 + 8 层二维块稀疏协同</h2>
        <p class="slide-sub slide-elem">完整保留原版 DINOv2、帧内注意力与预测头，仅沿频谱边界替换 24 层全局注意力</p>

        <div class="fig-wrap slide-elem" style="margin: 2px 0 12px 0;">
          <img src="{figs['f03']}" alt="LinearVGGT Architecture">
        </div>

        <div class="strip-2 slide-elem">
          <div class="left-bar-slate">
            <div class="pt-head" style="color: var(--slate);">支路 A · 闭式双向 Delta（Bi-Delta，16 层）</div>
            <div class="pt-body">中间状态严格坍缩至极小 <strong>256 × 256</strong> 对称正定系统，单步 Cholesky 求解耗时 &lt; 0.15 ms，全程 O(L·D<sub>f</sub><sup>2</sup>) 且严格置换不变。</div>
          </div>
          <div class="left-bar">
            <div class="pt-head" style="color: var(--plum);">支路 B · 二维 Hilbert 块稀疏（Box-MSA2 / DSA，8 层）</div>
            <div class="pt-body">64-token 空间分块 + 常驻 5 锚点 + 16 头无 exp 包围盒路由 + 恒定预算 K 与压缩尾块统一归约，全程严格 O(L·K)。</div>
          </div>
        </div>
      </div>
    </section>

    <!-- ════════════════════════════════════════════════════════════════════
         SLIDE 06: CORE ORIGINAL CONTRIBUTION — BI-DELTA (DARK SPOTLIGHT)
         ════════════════════════════════════════════════════════════════════ -->
    <section class="slide slide-dark" data-slide="5">
      <div class="grid-guide"></div>
      <div class="slide-inner">
        <div class="hdr-meta slide-elem">
          <span><span class="hdr-tag">05 / ORIGINAL CONTRIBUTION</span> &nbsp;·&nbsp; 闭式双向 Delta 注意力（Bi-Delta）</span>
          <span>FIG. 04 · Key De-Collision &amp; 1-Step Cholesky &nbsp;|&nbsp; 06 / 12</span>
        </div>

        <h2 class="slide-title slide-elem">利用无序三维置换不变性，将 Delta Rule 坍缩为单步闭式解</h2>
        <p class="slide-sub slide-elem">告别因果递归与共轭梯度循环：逆 Gram 白化按 1/频次 自动抑制重复墙面碰撞</p>

        <!-- Top Formula + Core Spectral Effect Strip -->
        <div style="display: grid; grid-template-columns: 1.48fr 1fr; gap: 24px; flex-shrink: 0; margin-bottom: 14px;" class="slide-elem">
          <div class="eq-box" style="font-size: 20px; display: flex; align-items: center; padding: 12px 22px;">
            <span>S* = ( L<sup>−1</sup>Φ(K)<sup>⊤</sup>diag(β)Φ(K) + Λ<sub>h</sub>(L) )<sup>−1</sup> · ( L<sup>−1</sup>Φ(K)<sup>⊤</sup>diag(β)V<sub>c</sub> )</span>
          </div>
          <div class="frame-dark" style="display: flex; flex-direction: column; justify-content: center; padding: 12px 18px;">
            <div style="font-size: 14px; color: var(--plum-light); font-weight: 600;">逆 Gram 谱白化效应 · 较加性核降误 7.72×</div>
            <div style="font-size: 13.5px; color: var(--ink-light-2); margin-top: 4px; line-height: 1.45;">
              重复 M 次的墙面方向按 1 / (M/L + λ) 精确衰减，稀有三维角点信噪比完整保留。
            </div>
          </div>
        </div>

        <!-- Middle Full-Width Crisp Museum Plate for Landscape Fig 04 -->
        <div style="flex: 1; min-height: 0; background: #FFFFFF; border-top: 3px solid var(--plum-light); padding: 22px 32px 18px 32px; display: flex; align-items: center; justify-content: center; margin-bottom: 14px; overflow: hidden;" class="slide-elem">
          <div class="fig-wrap" style="width: 100%; height: 100%;">
            <img src="{figs['f04']}" alt="Bi-Delta Mechanism">
          </div>
        </div>

        <!-- Bottom 3 Key 3D Constructions -->
        <div class="strip-3 slide-elem" style="border-top-color: var(--rule-dark); padding-top: 12px;">
          <div class="left-bar">
            <div class="pt-head">1. 双极 L<sub>2</sub>-SiLU + 完整 2D RoPE</div>
            <div class="pt-body">移除破坏无序性的因果 1D ShortConv；单位球面归一化锁死 Gram 谱范数上界，保证 Cholesky 恒正定。</div>
          </div>
          <div class="left-bar">
            <div class="pt-head">2. Universal Kriging + 长度自适应岭</div>
            <div class="pt-body">先剥离全局加权均值 v̄<sub>β</sub> 再对残差求解，配合 Λ<sub>h</sub>(L) ∝ (L/L<sub>0</sub>)<sup>α<sub>h</sub></sup>，外推 30× 至千帧无幅值衰减。</div>
          </div>
          <div class="left-bar">
            <div class="pt-head" style="color: var(--plum-light);">3. 移除输出端逐头 RMSNorm</div>
            <div class="pt-body">RMSNorm 抹平闭式岭回归校准的逐查询幅值（误差恶化 14×）；改用零初始化门控残差读出。</div>
          </div>
        </div>
      </div>
    </section>

    <!-- ════════════════════════════════════════════════════════════════════
         SLIDE 07: 2D-HILBERT BLOCK-SPARSE & AMPERE TRITON KERNEL
         ════════════════════════════════════════════════════════════════════ -->
    <section class="slide" data-slide="6">
      <div class="grid-guide"></div>
      <div class="slide-inner">
        <div class="hdr-meta slide-elem">
          <span><span class="hdr-tag">06 / BLOCK-SPARSE &amp; KERNEL</span> &nbsp;·&nbsp; 二维 Hilbert 块稀疏与硬件协同</span>
          <span>FIG. 05 · Box-MSA2 &amp; BLOCK_M = 128 &nbsp;|&nbsp; 07 / 12</span>
        </div>

        <h2 class="slide-title slide-elem">细粒度二维空间块稀疏 + Ampere SRAM 成对查询融合核</h2>
        <p class="slide-sub slide-elem">克服整帧稀疏粒度错配与 2D RoPE 相位抵消，将理论线性复杂度转化为真实墙钟加速</p>

        <div class="fig-wrap slide-elem" style="margin: 2px 0 12px 0;">
          <img src="{figs['f05']}" alt="2D-Hilbert Block-Sparse & Triton Kernel">
        </div>

        <div class="strip-3 slide-elem">
          <div class="left-bar">
            <div class="pt-head">16 头无 exp 包围盒路由</div>
            <div class="pt-body">单次 BF16 GEMM 精确计算 [k<sub>min</sub>, k<sub>max</sub>] 坐标上界，根治 2D RoPE 均值相消；较 4 组共享净胜 <strong>+29.6 pp</strong>。</div>
          </div>
          <div class="left-bar-slate">
            <div class="pt-head">恒定预算 K + 压缩尾块守恒</div>
            <div class="pt-body">未选远景块经软池化与 <strong>+log<sub>2</sub>|b|</strong> 偏置并入统一 Softmax 归约，同权重免重训切换 K=528 / 400。</div>
          </div>
          <div class="left-bar-ink">
            <div class="pt-head">五核 Ampere Triton + 流式路由</div>
            <div class="pt-body">成对查询 (2×64=128) 使 KV 带宽减半；分块流式路由使千帧路由显存由 <strong>38 GB → 1.1 GB</strong>（逐比特一致）。</div>
          </div>
        </div>
      </div>
    </section>

    <!-- ════════════════════════════════════════════════════════════════════
         SLIDE 08: ZERO-LEAKAGE TWO-STAGE DISTILLATION & DIAGNOSTICS
         ════════════════════════════════════════════════════════════════════ -->
    <section class="slide" data-slide="7">
      <div class="grid-guide"></div>
      <div class="slide-inner">
        <div class="hdr-meta slide-elem">
          <span><span class="hdr-tag">07 / ZERO-LEAKAGE DISTILLATION</span> &nbsp;·&nbsp; 两阶段无标注解耦蒸馏</span>
          <span>FIG. 06 &amp; 07 · 0.79% Params · 1.8 h &nbsp;|&nbsp; 08 / 12</span>
        </div>

        <h2 class="slide-title slide-elem">仅微调 0.79% 参数、零真值标签，单卡 1.8 小时完成迁移</h2>
        <p class="slide-sub slide-elem">严格物理隔离评测场景；路由梯度阻断 (stop-grad) 与压缩尾块守住弱纹理零样本泛化</p>

        <div style="display: flex; flex-direction: column; gap: 14px; flex: 1; min-height: 0;">
          <div class="fig-wrap slide-elem" style="flex: 1.25;">
            <img src="{figs['f06']}" alt="Two-Stage Distillation Flow">
          </div>
          <div style="border-top: 1px solid var(--rule-faint); padding-top: 10px; flex: 1.0; min-height: 0; display: flex;" class="fig-wrap slide-elem">
            <img src="{figs['f07']}" alt="Distillation Diagnostics & 200-View 3D Loop">
          </div>
        </div>
      </div>
    </section>

    <!-- ════════════════════════════════════════════════════════════════════
         SLIDE 09: ZERO-SHOT QUALITY — ALL 8 OFFICIAL COURSE BENCHMARKS (81 SEQS)
         ════════════════════════════════════════════════════════════════════ -->
    <section class="slide" data-slide="8">
      <div class="grid-guide"></div>
      <div class="slide-inner">
        <div class="hdr-meta slide-elem">
          <span><span class="hdr-tag">08 / ZERO-SHOT QUALITY</span> &nbsp;·&nbsp; 课程全部八大公开基准共 81 组零样本全量评测</span>
          <span>FIG. 08 &amp; TABLE 2 · A800-80GB &nbsp;|&nbsp; 09 / 12</span>
        </div>

        <h2 class="slide-title slide-elem">全部八大基准 81 组零样本实测：室内、物体、动态与室外全面验证</h2>
        <p class="slide-sub slide-elem">单份 43 MB 静态室内蒸馏权重覆盖课程全部 8 个基准；10 组跨基准配置宏平均 AUC@30 反超原版 (+0.38 pp)</p>

        <div class="fig-wrap slide-elem" style="flex: 0.92; margin: 0 0 8px 0;">
          <img src="{figs['p7s']}" alt="All 8 Official Benchmarks Zero-Shot Evaluation">
        </div>

        <div style="display: grid; grid-template-columns: 1.62fr 1fr; gap: 24px; padding-top: 8px; border-top: 1px solid var(--rule); flex-shrink: 0; align-items: center;" class="slide-elem">
          <table class="clean-tbl" style="font-size: 11.8px;">
            <thead>
              <tr>
                <th style="padding: 4px 6px;">八大零样本基准（Ours K=528 / VGGT）</th>
                <th class="num-r" style="padding: 4px 6px;">ATE (↓)</th>
                <th class="num-r" style="padding: 4px 6px;">Rot (°↓)</th>
                <th class="num-r" style="padding: 4px 6px;">AUC@30 (↑)</th>
                <th class="num-r" style="padding: 4px 6px;">CD (↓)</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td style="padding: 3.5px 6px;"><strong>TUM RGB-D</strong>（真实室内，6 组）</td>
                <td class="num-r plum-b" style="padding: 3.5px 6px;">3.98 / 4.06 cm</td>
                <td class="num-r plum-b" style="padding: 3.5px 6px;">2.55 / 2.63</td>
                <td class="num-r" style="padding: 3.5px 6px;">89.57 / 89.64%</td>
                <td class="num-r plum-b" style="padding: 3.5px 6px;">11.56 / 12.03 cm</td>
              </tr>
              <tr>
                <td style="padding: 3.5px 6px;"><strong>7-Scenes</strong>（未见真实，6 场景）</td>
                <td class="num-r" style="padding: 3.5px 6px;">6.64 / 6.63 cm</td>
                <td class="num-r plum-b" style="padding: 3.5px 6px;">3.28 / 3.30</td>
                <td class="num-r" style="padding: 3.5px 6px;">80.22 / 80.24%</td>
                <td class="num-r" style="padding: 3.5px 6px;">6.90 / 6.86 cm</td>
              </tr>
              <tr>
                <td style="padding: 3.5px 6px;"><strong>NRGBD</strong>（合成室内，9 场景）</td>
                <td class="num-r" style="padding: 3.5px 6px;">3.27 / 2.76 cm</td>
                <td class="num-r" style="padding: 3.5px 6px;">0.73 / 0.70</td>
                <td class="num-r" style="padding: 3.5px 6px;">95.64 / 95.89%</td>
                <td class="num-r plum-b" style="padding: 3.5px 6px;">8.00 / 8.59 cm</td>
              </tr>
              <tr>
                <td style="padding: 3.5px 6px;"><strong>Replica</strong>（合成室内，8 场景）</td>
                <td class="num-r" style="padding: 3.5px 6px;">4.69 / 4.12 cm</td>
                <td class="num-r" style="padding: 3.5px 6px;">1.57 / 1.14</td>
                <td class="num-r" style="padding: 3.5px 6px;">90.11 / 91.57%</td>
                <td class="num-r" style="padding: 3.5px 6px;">7.99 / 7.12 cm</td>
              </tr>
              <tr>
                <td style="padding: 3.5px 6px;"><strong>DTU MVS</strong>（物体级，22 扫描）</td>
                <td class="num-r" style="padding: 3.5px 6px;">2.8 / 2.7 mm</td>
                <td class="num-r plum-b" style="padding: 3.5px 6px;">0.41 / 0.41</td>
                <td class="num-r" style="padding: 3.5px 6px;">97.90 / 98.00%</td>
                <td class="num-r" style="padding: 3.5px 6px;">5.2 / 4.5 mm</td>
              </tr>
              <tr>
                <td style="padding: 3.5px 6px;"><strong>MPI-Sintel</strong>（动态电影，14 场景）</td>
                <td class="num-r plum-b" style="padding: 3.5px 6px;">15.34 / 15.37 cm</td>
                <td class="num-r" style="padding: 3.5px 6px;">1.48 / 1.31</td>
                <td class="num-r" style="padding: 3.5px 6px;">60.56 / 61.76%</td>
                <td class="num-r" style="padding: 3.5px 6px;">148.5 / 140.4 cm</td>
              </tr>
              <tr>
                <td style="padding: 3.5px 6px;"><strong>KITTI</strong>（室外驾驶，5 序列 N=100）</td>
                <td class="num-r" style="padding: 3.5px 6px;">11.10 / 9.79 m</td>
                <td class="num-r" style="padding: 3.5px 6px;">10.10 / 9.22</td>
                <td class="num-r" style="padding: 3.5px 6px;">59.83 / 59.97%</td>
                <td class="num-r" style="padding: 3.5px 6px;">—</td>
              </tr>
              <tr class="row-hi">
                <td style="padding: 3.5px 6px;"><strong>Oxford Spires</strong>（古城，3 场景 N=64）</td>
                <td class="num-r plum-b" style="padding: 3.5px 6px;">0.83 / 0.84 m</td>
                <td class="num-r plum-b" style="padding: 3.5px 6px;">8.98 / 9.55</td>
                <td class="num-r plum-b" style="padding: 3.5px 6px;">51.18 / 49.62%</td>
                <td class="num-r" style="padding: 3.5px 6px;">—</td>
              </tr>
            </tbody>
          </table>

          <div class="left-bar" style="display:flex; flex-direction:column; justify-content:center; padding: 6px 0 6px 16px;">
            <div class="pt-head" style="font-size: 14.5px; margin-bottom: 5px;">全八大基准跨域亮点与诚实边界</div>
            <div class="pt-body" style="font-size: 13px; line-height: 1.54;">
              • <strong>三维几何（Acc/Comp/CD）</strong>：TUM、7-Scenes、NRGBD 点云完整度 Comp 全面优于原版（6 几何基准均值 100.7%）；DTU 22 扫描 Comp 差 0.3 mm、位姿差 0.1 mm。<br>
              • <strong>动态 &amp; 室外跨域</strong>：零动态/室外训练样本下，Sintel 轨迹 ATE 占优；Oxford 古城 N=32/64 全部 5 项位姿指标全面反超（+1.56 至 +5.08 pp）。<br>
              • <strong>诚实残余边界</strong>：长闭环 AUC@5、广角 Replica (-1.46 pp) 及动态前景边缘 CD (+5.8%) 仍有小幅微差；全部 81 行逐场景明细列于论文附录 C。
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- ════════════════════════════════════════════════════════════════════
         SLIDE 10: MILLION-TOKEN SCALING & HARDWARE EFFICIENCY
         ════════════════════════════════════════════════════════════════════ -->
    <section class="slide" data-slide="9">
      <div class="grid-guide"></div>
      <div class="slide-inner">
        <div class="hdr-meta slide-elem">
          <span><span class="hdr-tag">09 / SCALING EFFICIENCY</span> &nbsp;·&nbsp; 千帧百万 Token 硬件缩放实测</span>
          <span>FIG. 09 &amp; TABLE 3 · N = 32 → 1,000 &nbsp;|&nbsp; 10 / 12</span>
        </div>

        <h2 class="slide-title slide-elem">千帧单次推理压进 1 分钟以内，全局注意力不再主导延迟</h2>
        <p class="slide-sub slide-elem">A800-80GB (BF16) 完整端到端实测：线性缩放至 104 万 Token，峰值显存与原版同量级</p>

        <div class="fig-wrap slide-elem" style="margin: 2px 0 12px 0;">
          <img src="{figs['psc']}" alt="N=1000 Scaling & Amdahl Breakdown">
        </div>

        <div class="strip-4 slide-elem">
          <div class="left-bar">
            <div class="kpi-num" style="font-size: 30px;">14.54×</div>
            <div class="kpi-lbl">N=1,000 端到端提速 (K=400)<br>757.9 s → 52.1 s (K=528: 55.4 s)</div>
          </div>
          <div class="left-bar">
            <div class="kpi-num" style="font-size: 30px;">31.67×</div>
            <div class="kpi-lbl">纯 24 层全局注意力加速比<br>728.8 s → 23.0 s (&lt; 29.1 s 固定底噪)</div>
          </div>
          <div class="left-bar-slate">
            <div class="kpi-num" style="font-size: 30px; color: var(--slate);">75.6 GB</div>
            <div class="kpi-lbl">千帧峰值显存（原版 71.6 GB）<br>分块流式路由节省逾 45 GB</div>
          </div>
          <div class="left-bar-ink">
            <div class="pt-head" style="font-size: 18px; margin-bottom: 6px;">横向对比同期工作</div>
            <div class="kpi-lbl" style="margin-top: 0;">同为单次全全局范式：<br>FastVGGT ~4× · AVGGT ~8–10×</div>
          </div>
        </div>
      </div>
    </section>

    <!-- ════════════════════════════════════════════════════════════════════
         SLIDE 11: CONTROLLED ABLATIONS & PARETO FRONTIER
         ════════════════════════════════════════════════════════════════════ -->
    <section class="slide" data-slide="10">
      <div class="grid-guide"></div>
      <div class="slide-inner">
        <div class="hdr-meta slide-elem">
          <span><span class="hdr-tag">10 / ABLATION STUDIES</span> &nbsp;·&nbsp; 核心组件受控消融与 Pareto 前沿</span>
          <span>FIG. 10 &amp; TABLE 4 &nbsp;|&nbsp; 11 / 12</span>
        </div>

        <h2 class="slide-title slide-elem">受控消融逐项验证：频谱选层、白化、去 Norm 与块稀疏缺一不可</h2>
        <p class="slide-sub slide-elem">对比旧版加性线性与帧级稀疏路线，LinearVGGT 将 200 帧精度–延迟前沿整体推向左下方</p>

        <div class="fig-wrap slide-elem" style="margin: 4px 0 14px 0;">
          <img src="{figs['pab']}" alt="Ablations & Pareto Frontier">
        </div>

        <div class="strip-4 slide-elem">
          <div class="left-bar">
            <div class="pt-head">去白化 → 发散</div>
            <div class="pt-body">去除逆 Gram 岭求解后 Rel-MSE 飙升至 290.3，证实白化必要性。</div>
          </div>
          <div class="left-bar">
            <div class="pt-head">去 RMSNorm → 降误 14×</div>
            <div class="pt-body">保留 LLM 惯例 RMSNorm 反逊于加性核；移除后收敛至 0.0309。</div>
          </div>
          <div class="left-bar-slate">
            <div class="pt-head">块稀疏替代帧稀疏</div>
            <div class="pt-body">200 帧长闭环 ATE 降 38.8%、CD 降 36.7%，且延迟更低。</div>
          </div>
          <div class="left-bar-ink">
            <div class="pt-head">压缩尾块 + stop-grad</div>
            <div class="pt-body">截断尾块与高秩微调会致白墙退化至 50 cm；解耦纪律守住泛化。</div>
          </div>
        </div>
      </div>
    </section>

    <!-- ════════════════════════════════════════════════════════════════════
         SLIDE 12: CLOSING — CENTERED AXIS (DARK EDITORIAL FINALE)
         ════════════════════════════════════════════════════════════════════ -->
    <section class="slide slide-dark" data-slide="11">
      <div class="grid-guide"></div>
      <svg class="svg-deco" style="inset:0; width:100%; height:100%;" viewBox="0 0 1920 1080" fill="none">
        <circle cx="960" cy="495" r="420" stroke="rgba(247,244,245,0.06)" stroke-width="1"/>
        <circle cx="960" cy="495" r="290" stroke="rgba(217,140,176,0.14)" stroke-width="1"/>
        <circle cx="960" cy="495" r="165" stroke="rgba(247,244,245,0.07)" stroke-width="0.8" stroke-dasharray="3 6"/>
        <line x1="960" y1="40" x2="960" y2="950" stroke="rgba(247,244,245,0.045)" stroke-width="0.8"/>
        <line x1="360" y1="495" x2="1560" y2="495" stroke="rgba(247,244,245,0.045)" stroke-width="0.8"/>
      </svg>

      <div class="slide-inner">
        <div class="hdr-meta slide-elem">
          <span><span class="hdr-tag">11 / CONCLUSION &amp; REPRODUCIBILITY</span> &nbsp;·&nbsp; 总结与开源复现资产</span>
          <span>SUSTech AI206 · Track 2 &nbsp;|&nbsp; 12 / 12</span>
        </div>

        <div class="center-axis">
          <div style="font-family: var(--font-mono); font-size: 13px; letter-spacing: 0.25em; color: var(--plum-light);" class="slide-elem">
            SPECTRAL ANATOMY · BI-DELTA · 2D-HILBERT BLOCK-SPARSE · AMPERE TRITON
          </div>
          <div class="axis-rule slide-elem"></div>
          <h2 style="font-family: var(--font-serif); font-size: 76px; font-weight: 700; letter-spacing: 0.02em; color: var(--ink-light); line-height: 1.08;" class="slide-elem">
            Thank You &amp; Q&amp;A
          </h2>
          <div class="axis-rule slide-elem"></div>
          <p style="font-family: var(--font-serif); font-size: 20px; color: var(--ink-light-2); max-width: 820px; line-height: 1.65;" class="slide-elem">
            顺应预训练三维基础模型的频谱层级律，以 0.79% 无标注静态室内微调实现课程全部八大基准（81 组零样本序列）稳健对齐与千帧 14.54× 端到端加速。
          </p>

          <div style="display: grid; grid-template-columns: 350px 340px 310px; gap: 22px; margin-top: 38px; text-align: left;" class="slide-elem">
            <div class="frame-dark" style="padding: 16px 20px;">
              <div style="font-family: var(--font-mono); font-size: 11px; color: var(--plum-light); letter-spacing: 0.12em;">REPOSITORY</div>
              <div style="font-size: 13.5px; color: var(--ink-light); margin-top: 8px; font-family: var(--font-mono); white-space: nowrap;">github.com/kevin258258/LinearVGGT</div>
            </div>
            <div class="frame-dark" style="padding: 16px 20px;">
              <div style="font-family: var(--font-mono); font-size: 11px; color: var(--plum-light); letter-spacing: 0.12em;">DELTA CHECKPOINT</div>
              <div style="font-size: 13.5px; color: var(--ink-light); margin-top: 8px; font-family: var(--font-mono);">flagship_v3_mesa256_msa2g16.pt</div>
              <div style="font-size: 12px; color: var(--ink-light-2); margin-top: 3px;">43 MB 增量权重（免重训复现）</div>
            </div>
            <div class="frame-dark" style="padding: 16px 20px;">
              <div style="font-family: var(--font-mono); font-size: 11px; color: var(--plum-light); letter-spacing: 0.12em;">ZERO-RETRAIN SWITCH</div>
              <div style="font-size: 13.5px; color: var(--ink-light); margin-top: 8px;">单权重实时切换双预算档位</div>
              <div style="font-size: 12px; color: var(--ink-light-2); margin-top: 3px;">K = 528（标准） / K = 400（极速）</div>
            </div>
          </div>
        </div>
      </div>
    </section>

  </div>

  <script>
  (function() {{
    /* ── Offline-Safe Three.js Ambient Background ── */
    let pMat = null;
    try {{
      if (window.THREE) {{
        const canvas = document.getElementById('webgl-bg');
        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);
        const renderer = new THREE.WebGLRenderer({{ canvas, alpha: true, antialias: true }});
        renderer.setSize(window.innerWidth, window.innerHeight);
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        const pGeom = new THREE.BufferGeometry();
        const pArr = new Float32Array(90 * 3);
        for (let i = 0; i < pArr.length; i++) pArr[i] = (Math.random() - 0.5) * 10;
        pGeom.setAttribute('position', new THREE.BufferAttribute(pArr, 3));
        pMat = new THREE.PointsMaterial({{ size: 0.018, color: 0x9E416C, transparent: true, opacity: 0.28 }});
        const particles = new THREE.Points(pGeom, pMat);
        scene.add(particles);
        camera.position.z = 4.6;
        function loop() {{
          requestAnimationFrame(loop);
          particles.rotation.y += 0.00035;
          particles.rotation.x += 0.0002;
          renderer.render(scene, camera);
        }}
        loop();
        window.addEventListener('resize', () => {{
          camera.aspect = window.innerWidth / window.innerHeight;
          camera.updateProjectionMatrix();
          renderer.setSize(window.innerWidth, window.innerHeight);
        }});
      }}
    }} catch (e) {{}}

    /* ── Offline-Safe Slide Navigation + Optional GSAP Entrance ── */
    const slides = Array.from(document.querySelectorAll('.slide'));
    const navDots = document.getElementById('navDots');
    const counter = document.getElementById('slideCounter');
    const progressBar = document.getElementById('progressBar');
    let current = 0;

    slides.forEach((_, i) => {{
      const dot = document.createElement('div');
      dot.className = 'nav-dot' + (i === 0 ? ' active' : '');
      dot.addEventListener('click', () => goTo(i));
      navDots.appendChild(dot);
    }});

    function showSlide(idx) {{
      slides.forEach((s, i) => s.classList.toggle('active', i === idx));
      document.querySelectorAll('.nav-dot').forEach((d, i) => d.classList.toggle('active', i === idx));
      counter.textContent = `${{String(idx + 1).padStart(2, '0')}} / ${{String(slides.length).padStart(2, '0')}}`;
      progressBar.style.width = `${{((idx + 1) / slides.length) * 100}}%`;
      const isDark = slides[idx].classList.contains('slide-dark');
      document.body.style.background = isDark ? '#171316' : '#FFFFFF';
      counter.style.color = isDark ? 'rgba(247,244,245,0.45)' : '#8A8286';
      if (pMat) pMat.color.setHex(isDark ? 0xD98CB0 : 0x9E416C);
      if (window.gsap) {{
        gsap.fromTo(slides[idx].querySelectorAll('.slide-elem'),
          {{ opacity: 0, y: 18 }},
          {{ opacity: 1, y: 0, duration: 0.55, stagger: 0.05, ease: 'power3.out', overwrite: true }}
        );
      }}
    }}

    function goTo(idx) {{
      if (idx < 0 || idx >= slides.length || idx === current) return;
      current = idx;
      showSlide(current);
    }}

    document.addEventListener('keydown', e => {{
      if (['ArrowRight', 'ArrowDown', ' ', 'PageDown'].includes(e.key)) {{ e.preventDefault(); goTo(current + 1); }}
      if (['ArrowLeft', 'ArrowUp', 'PageUp'].includes(e.key)) {{ e.preventDefault(); goTo(current - 1); }}
    }});

    let wheelAcc = 0;
    document.addEventListener('wheel', e => {{
      wheelAcc += e.deltaY;
      if (Math.abs(wheelAcc) > 45) {{
        goTo(current + (wheelAcc > 0 ? 1 : -1));
        wheelAcc = 0;
      }}
    }}, {{ passive: true }});

    showSlide(0);
  }})();
  </script>
</body>
</html>
"""


def main() -> None:
    html = build_html()
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size / (1024*1024):.2f} MB)")
    subprocess.run(
        [
            "chromium", "--headless", "--disable-gpu", "--no-sandbox",
            f"--print-to-pdf={OUT_PDF}", "--no-pdf-header-footer",
            "--virtual-time-budget=3000", f"file://{OUT_HTML}",
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    print(f"Exported {OUT_PDF} ({OUT_PDF.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
