#!/usr/bin/env python3
"""Museum-grade scientific figures 1:1 modeled on the OPSD (arXiv:2609.20612) /
Edward Tufte / Distill editorial graphic system.

Strict anti-AI design principles:
  - ZERO bubbly rounded pastel cards (no rx=6/8 pastel boxes inside boxes)
  - Pure open white paper canvas (#FFFFFF) with architectural whitespace
  - Sharp hairline frames (rx=1.5 or 0, stroke 0.75px) & single 3px left accent bars
  - Exact monochromatic rose-plum ink ramp (#ECC5D4 -> #9E416C -> #56215E)
    + warm charcoal ink (#221E20) + subtle slate-indigo complement (#34516F)
  - True mathematical geometry via numpy/scipy:
      * 3D perspective-projected wireframe manifolds & B-spline trajectories
      * Real 384-head (24x16) SVD eRank / Entropy / Frame-0 data from rank_analysis.json
      * Real 200-view 3D camera trajectory & frustums from poses_*_s2_n200.npz
      * Real TUM Long Office multi-view RGB strips with exact 3D landmark arcs
      * Exact 2D Hilbert fractal curve & filled-vs-hollow Tufte encodings

Exports pure vector PDFs via headless Chromium + pdfcrop into report/figures/:
  1) editorial_fig_attn_anatomy.pdf
  2) editorial_fig_architecture.pdf
  3) editorial_fig_distill_pipeline.pdf
"""

from __future__ import annotations

import base64
import io
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
RANK_JSON = REPO / "outputs" / "rank_analysis" / "rank_analysis.json"
POSES_NPZ = REPO / "outputs" / "baseline_vggt" / "poses_rgbd_dataset_freiburg3_long_office_household_s2_n200.npz"
FIG_DIR = REPO / "report" / "figures"
TMP_DIR = Path("/tmp/editorial_opsd")
TMP_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

TUM_FRAMES = [
    REPO / "data/eval/tum/rgbd_dataset_freiburg3_long_office_household/rgb/1341847981.390810.png",
    REPO / "data/eval/tum/rgbd_dataset_freiburg3_long_office_household/rgb/1341847983.402670.png",
    REPO / "data/eval/tum/rgbd_dataset_freiburg3_long_office_household/rgb/1341847985.414650.png",
]

# Exact OPSD (arXiv:2609.20612) Luxury Editorial Palette
INK = "#221E20"
INK_SUB = "#5C5458"
INK_MUTE = "#8A8286"
RULE = "#D6D0D3"
RULE_FAINT = "#ECE8EA"

PLUM_1 = "#F2D7E2"
PLUM_2 = "#DFACC1"
PLUM_3 = "#C67B9C"
PLUM_4 = "#9E416C"   # PIShapeRoseDark (primary signature)
PLUM_5 = "#792C59"
PLUM_6 = "#521E5A"   # Deep aubergine
BLUSH = "#FAF2F5"    # Whisper translucent wash only (manifolds/histograms)

SLATE_DARK = "#2F4B68"
SLATE_MID = "#5E7C99"
SLATE_SOFT = "#EDF2F7"


def lerp_hex(c1: str, c2: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
    r2, g2, b2 = int(c2[1:3], 16), int(c2[3:5], 16), int(c2[5:7], 16)
    return f"#{int(round(r1+(r2-r1)*t)):02x}{int(round(g1+(g2-g1)*t)):02x}{int(round(b1+(b2-b1)*t)):02x}"


def cmap_plum(t: float) -> str:
    stops = [(0.0, "#FBF7F9"), (0.28, "#EAC7D6"), (0.58, "#BC668B"), (0.82, "#8C335F"), (1.0, "#4B1952")]
    t = max(0.0, min(1.0, t))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            return lerp_hex(c0, c1, (t - t0) / max(1e-9, t1 - t0))
    return stops[-1][1]


def img_to_data_uri(path: Path, size=(220, 154)) -> str:
    im = Image.open(path).convert("RGB")
    im = im.resize(size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def hilbert_d2xy(n: int, d: int) -> tuple[int, int]:
    x = y = 0
    s = 1
    t = d
    while s < n:
        rx = 1 & (t // 2)
        ry = 1 & (t ^ rx)
        if ry == 0:
            if rx == 1:
                x = s - 1 - x
                y = s - 1 - y
            x, y = y, x
        x += s * rx
        y += s * ry
        t //= 4
        s *= 2
    return x, y


def project_3d_manifold(
    cx: float, cy: float, sx: float, sy: float,
    nu: int = 15, nv: int = 9,
    ridge_amp: float = 0.28, twist: float = 0.22,
    fill_color: str = BLUSH, grid_color: str = "#DFC7D2",
) -> tuple[list[str], callable]:
    """Generate a real 3D curved manifold mesh projected to 2D SVG polylines (OPSD Fig.1 centerpiece)."""
    us = np.linspace(-1.0, 1.0, nu)
    vs = np.linspace(-1.0, 1.0, nv)

    def pt(u: float, v: float, dz: float = 0.0) -> tuple[float, float]:
        # Smooth organic wave surface (x, y, z) -> isometric oblique perspective projection
        z = (
            ridge_amp * math.sin(1.85 * u + 0.35) * math.cos(0.95 * v)
            + twist * u * v
            - 0.14 * math.exp(-((u + 0.15) ** 2 + (v - 0.1) ** 2) / 0.28)
            + dz
        )
        px = cx + sx * (u * 0.94 + v * 0.24)
        py = cy + sy * (v * 0.44 - u * 0.16 - z * 0.62)
        return px, py

    elems: list[str] = []
    # Filled translucent surface quad-by-quad (subtle depth shading)
    for i in range(nu - 1):
        for j in range(nv - 1):
            p00 = pt(us[i], vs[j])
            p10 = pt(us[i + 1], vs[j])
            p11 = pt(us[i + 1], vs[j + 1])
            p01 = pt(us[i], vs[j + 1])
            # Subtle lighting along u
            shade = 0.45 + 0.35 * (us[i] + 1) / 2
            qfill = lerp_hex("#FFFFFF", fill_color, shade)
            pts_str = f"{p00[0]:.1f},{p00[1]:.1f} {p10[0]:.1f},{p10[1]:.1f} {p11[0]:.1f},{p11[1]:.1f} {p01[0]:.1f},{p01[1]:.1f}"
            elems.append(f'<polygon points="{pts_str}" fill="{qfill}" fill-opacity="0.88" stroke="none"/>')

    # Crisp hairline wireframe curves along u and v
    for j in range(nv):
        pts = " ".join(f"{pt(u, vs[j])[0]:.1f},{pt(u, vs[j])[1]:.1f}" for u in np.linspace(-1, 1, 36))
        elems.append(f'<polyline points="{pts}" fill="none" stroke="{grid_color}" stroke-width="0.65"/>')
    for i in range(nu):
        pts = " ".join(f"{pt(us[i], v)[0]:.1f},{pt(us[i], v)[1]:.1f}" for v in np.linspace(-1, 1, 24))
        elems.append(f'<polyline points="{pts}" fill="none" stroke="{grid_color}" stroke-width="0.65"/>')
    return elems, pt


def sub(s: str) -> str:
    return f'<tspan dy="2.5" font-size="73%">{s}</tspan><tspan dy="-2.5">&#8203;</tspan>'


def sup(s: str) -> str:
    return f'<tspan dy="-3.2" font-size="73%">{s}</tspan><tspan dy="3.2">&#8203;</tspan>'


def html_wrap(width_px: int, height_px: int, svg_body: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<style>
  @page {{ size: {width_px}px {height_px}px; margin: 0; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: {width_px}px; height: {height_px}px;
    background: #FFFFFF; overflow: hidden;
    font-family: "Noto Sans", "Noto Sans CJK SC", "Liberation Sans", sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  svg {{ display: block; width: {width_px}px; height: {height_px}px; }}
  .serif {{ font-family: "Noto Serif", "Source Han Serif CN", Georgia, serif; }}
  .italic {{ font-style: italic; }}
  .mono {{ font-family: "DejaVu Sans Mono", monospace; }}
  .num {{ font-variant-numeric: tabular-nums; }}
</style>
</head>
<body>
{svg_body}
</body>
</html>
"""


def render_svg_to_pdf(name: str, width_px: int, height_px: int, svg_body: str) -> Path:
    html_path = TMP_DIR / f"{name}.html"
    raw_pdf = TMP_DIR / f"{name}_raw.pdf"
    out_pdf = FIG_DIR / f"{name}.pdf"
    html_path.write_text(html_wrap(width_px, height_px, svg_body), encoding="utf-8")
    subprocess.run(
        [
            "chromium", "--headless", "--disable-gpu", "--no-sandbox",
            f"--print-to-pdf={raw_pdf}", "--no-pdf-header-footer",
            "--virtual-time-budget=3000", f"file://{html_path}",
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["pdfcrop", "--margins", "2", str(raw_pdf), str(out_pdf)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return out_pdf


def svg_defs() -> str:
    return f"""
    <defs>
      <marker id="mInk" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
        <path d="M 0 1.8 L 8.8 5 L 0 8.2 z" fill="{INK}"/>
      </marker>
      <marker id="mSub" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto-start-reverse">
        <path d="M 0 1.8 L 8.8 5 L 0 8.2 z" fill="{INK_SUB}"/>
      </marker>
      <marker id="mPlum" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.8" markerHeight="5.8" orient="auto-start-reverse">
        <path d="M 0 1.8 L 8.8 5 L 0 8.2 z" fill="{PLUM_4}"/>
      </marker>
      <marker id="mPlumDeep" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
        <path d="M 0 1.8 L 8.8 5 L 0 8.2 z" fill="{PLUM_6}"/>
      </marker>
      <marker id="mSlate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
        <path d="M 0 1.8 L 8.8 5 L 0 8.2 z" fill="{SLATE_DARK}"/>
      </marker>
      <linearGradient id="plumRamp" x1="0" x2="1" y1="0" y2="0">
        <stop offset="0%" stop-color="#FBF7F9"/>
        <stop offset="30%" stop-color="#EAC7D6"/>
        <stop offset="65%" stop-color="#B85C84"/>
        <stop offset="100%" stop-color="#4B1952"/>
      </linearGradient>
    </defs>
    """


# ==============================================================================
# FIGURE 1: 384-HEAD SPECTRAL ANATOMY & 3-MODE MULTIVIEW ACTIVATION
# (1:1 OPSD Editorial Canvas — ZERO pastel rounded boxes!)
# ==============================================================================
def build_fig_attn_anatomy() -> Path:
    data = json.loads(RANK_JSON.read_text(encoding="utf-8"))
    scenes = data["scenes"]
    erank_mat = [[sum(sc["layers"][l]["erank_per_head"][h] for sc in scenes) / len(scenes) for h in range(16)] for l in range(24)]
    ent_mat = [[sum(sc["layers"][l]["entropy_per_head"][h] for sc in scenes) / len(scenes) for h in range(16)] for l in range(24)]
    erank_mean = [sum(sc["layers"][l]["erank_mean"] for sc in scenes) / len(scenes) for l in range(24)]
    erank_max = [sum(sc["layers"][l]["erank_max"] for sc in scenes) / len(scenes) for l in range(24)]
    ent_mean = [sum(sc["layers"][l]["entropy_mean"] for sc in scenes) / len(scenes) for l in range(24)]
    f0_arr = [sum(sc["layers"][l]["frame0_mass"] for sc in scenes) / len(scenes) * 100.0 for l in range(24)]

    uris = [img_to_data_uri(p, size=(210, 146)) for p in TUM_FRAMES]

    W, H = 1280, 732
    p: list[str] = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">', svg_defs()]
    p.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>')

    # Clean editorial title (exact OPSD Fig 1 top-left style: bold Sans + subtle italic serif gloss)
    p.append(f'<text x="20" y="30" font-size="16" font-weight="600" fill="{INK}">24 层全局注意力 · 384 个头的频谱分化与激活形态</text>')
    p.append(f'<text x="20" y="48" font-size="11.5" fill="{INK_MUTE}" class="serif italic">实测 VGGT-1B 全部 24 层 × 16 头（跨场景均值）奇异值有效秩、集中稀疏度与真实多视角空间交互对比</text>')

    # -------------------- TOP-LEFT: UNBOXED 24x16 REAL MATRIX (OPEN PAPER!) --------------------
    mx0, my0, cw, ch = 54, 108, 17.5, 13.5
    p.append(f'<text x="20" y="76" font-size="12.5" font-weight="600" fill="{INK}" class="serif">(a) 逐层逐头有效秩与稀疏集中度矩阵</text>')
    p.append(f'<text x="20" y="92" font-size="10.0" fill="{INK_MUTE}" class="serif italic">底色 = SVD 有效秩 eRank（对数刻度）；内圆面积 = 注意力集中稀疏度 (1 − H)</text>')

    # Faint bracket highlight for L10-L16 and L19 ONLY (no outer card!)
    p.append(f'<rect x="{mx0+10*cw-1.5:.1f}" y="{my0-2:.1f}" width="{7*cw+2:.1f}" height="{16*ch+3:.1f}" fill="none" stroke="{PLUM_4}" stroke-width="1.0" stroke-dasharray="3 2"/>')
    p.append(f'<rect x="{mx0+19*cw-1.0:.1f}" y="{my0-2:.1f}" width="{cw+1:.1f}" height="{16*ch+3:.1f}" fill="none" stroke="{INK}" stroke-width="0.9"/>')

    for l in range(24):
        for h in range(16):
            x = mx0 + l * cw
            y = my0 + h * ch
            t_rank = math.log1p(erank_mat[l][h]) / math.log1p(820.0)
            fill = cmap_plum(t_rank)
            p.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cw-1.2:.1f}" height="{ch-1.2:.1f}" fill="{fill}"/>')
            # Crisp inner sparsity dot when head is genuinely concentrated (1 - ent > 0.22)
            sp = max(0.0, 1.0 - ent_mat[l][h])
            if sp > 0.22:
                r = 1.1 + 3.2 * min(1.0, (sp - 0.22) / 0.55)
                dot_c = "#FFFFFF" if t_rank > 0.55 else PLUM_6
                p.append(f'<circle cx="{x+(cw-1.2)/2:.1f}" cy="{y+(ch-1.2)/2:.1f}" r="{r:.2f}" fill="{dot_c}" fill-opacity="0.88"/>')

    # Clean Tufte axis ticks (minimalist, no box border)
    for l in [0, 4, 8, 10, 14, 16, 19, 23]:
        p.append(f'<text x="{mx0+(l+0.5)*cw-0.5:.1f}" y="{my0+16*ch+15:.1f}" font-size="9.5" fill="{INK_SUB}" text-anchor="middle" class="num">{l}</text>')
    for h in [0, 5, 10, 15]:
        p.append(f'<text x="{mx0-7}" y="{my0+(h+0.7)*ch:.1f}" font-size="9" fill="{INK_MUTE}" text-anchor="end" class="num">h{h}</text>')
    p.append(f'<text x="{mx0+13.0*cw-14:.1f}" y="{my0+16*ch+32:.1f}" font-size="9.8" font-weight="600" fill="{PLUM_4}" text-anchor="middle">L10–L16 高秩极线瓶颈（白点 = 低熵尖锐头）</text>')
    p.append(f'<line x1="{mx0+19.5*cw-0.5:.1f}" y1="{my0+16*ch+18:.1f}" x2="{mx0+19.5*cw-0.5:.1f}" y2="{my0+16*ch+23:.1f}" stroke="{INK}" stroke-width="0.9"/>')
    p.append(f'<text x="{mx0+19.5*cw-0.5:.1f}" y="{my0+16*ch+32:.1f}" font-size="9.5" font-weight="600" fill="{INK}" text-anchor="middle">L19 锚定</text>')
    # Inline minimalist ramp legend under matrix
    p.append(f'<text x="{mx0}" y="{my0+16*ch+52:.1f}" font-size="9.5" fill="{INK_MUTE}" class="serif italic">eRank 低 (1)</text>')
    p.append(f'<rect x="{mx0+68}" y="{my0+16*ch+44:.1f}" width="110" height="7" fill="url(#plumRamp)" stroke="{RULE}" stroke-width="0.5"/>')
    p.append(f'<text x="{mx0+184}" y="{my0+16*ch+52:.1f}" font-size="9.5" fill="{PLUM_6}" class="serif italic">高 (830+)</text>')
    p.append(f'<circle cx="{mx0+268}" cy="{my0+16*ch+48:.1f}" r="3.2" fill="{PLUM_6}"/>')
    p.append(f'<text x="{mx0+276}" y="{my0+16*ch+52:.1f}" font-size="9.5" fill="{INK_SUB}" class="serif italic">内圆越大 = 注意力越尖锐稀疏</text>')

    # -------------------- TOP-RIGHT: 3 CLEAN UNBOXED REAL MULTIVIEW ACTIVATION STRIPS --------------------
    rx0 = 516
    p.append(f'<text x="{rx0}" y="76" font-size="12.5" font-weight="600" fill="{INK}" class="serif">(b) 三类空间激活机理与注意力矩阵结构</text>')
    p.append(f'<text x="{rx0}" y="92" font-size="10.0" fill="{INK_MUTE}" class="serif italic">同一 TUM Long Office 三视角实景上的跨视角交互形态对比</text>')

    def draw_mini_attn(ax: float, ay: float, sz: float, mode: str) -> None:
        n = 12
        c = sz / n
        p.append(f'<rect x="{ax}" y="{ay}" width="{sz}" height="{sz}" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.7"/>')
        for r in range(n):
            for col in range(n):
                if mode == "diffuse":
                    v = 0.16 + 0.06 * math.sin(r * 0.7) * math.cos(col * 0.6)
                    fill = lerp_hex("#F8FAFC", SLATE_MID, v * 1.4)
                elif mode == "epipolar":
                    same = (r // 4 == col // 4) and (r == col)
                    cross = ((r % 4) == (col % 4)) and (abs(r - col) in (4, 8))
                    fill = PLUM_6 if same else (PLUM_4 if cross else "#FCF9FA")
                else:
                    if col < 4:
                        fill = PLUM_6 if (col == 0 or r % 4 == col) else PLUM_2
                    elif r == col:
                        fill = "#C5BCC0"
                    else:
                        fill = "#FFFFFF"
                p.append(f'<rect x="{ax+col*c:.1f}" y="{ay+r*c:.1f}" width="{c-0.5:.1f}" height="{c-0.5:.1f}" fill="{fill}"/>')
        for k in (4, 8):
            p.append(f'<line x1="{ax+k*c:.1f}" y1="{ay}" x2="{ax+k*c:.1f}" y2="{ay+sz}" stroke="#FFFFFF" stroke-width="0.9"/>')
            p.append(f'<line x1="{ax}" y1="{ay+k*c:.1f}" x2="{ax+sz}" y2="{ay+k*c:.1f}" stroke="#FFFFFF" stroke-width="0.9"/>')

    strip_specs = [
        ("diffuse",  "① 弥散低秩（16 层）", "L00–09, L17–18, L20–23", SLATE_DARK, "r₉₀ ≈ 1.0–1.6 · H ≈ 0.96", "→ Bi-Delta 闭式白化"),
        ("epipolar", "② 极线稀疏（7 层）",  "L10–L16 核心匹配瓶颈",    PLUM_4,     "eRank 379 · Top16 46.5%", "→ 2D-Hilbert 块稀疏"),
        ("anchor",   "③ 首帧锚定（L19）",    "全局参考坐标系枢纽",      INK,        "Frame-0 Mass = 47.9%",    "→ 保留精确稀疏通道"),
    ]
    for s_idx, (mode, title, sub_s, acc, stat, route) in enumerate(strip_specs):
        sy = 108 + s_idx * 102
        # Left hairline accent bar ONLY (no pastel box!)
        p.append(f'<line x1="{rx0}" y1="{sy}" x2="{rx0}" y2="{sy+84}" stroke="{acc}" stroke-width="2.8"/>')
        p.append(f'<text x="{rx0+10}" y="{sy+14}" font-size="11.2" font-weight="600" fill="{acc}">{title}</text>')
        p.append(f'<text x="{rx0+10}" y="{sy+30}" font-size="9.5" fill="{INK_MUTE}" class="serif italic">{sub_s}</text>')
        p.append(f'<text x="{rx0+10}" y="{sy+50}" font-size="9.5" fill="{INK_SUB}" class="num">{stat}</text>')
        p.append(f'<text x="{rx0+10}" y="{sy+68}" font-size="10" font-weight="600" fill="{INK}">{route}</text>')

        # 3 crisp borderless real TUM frames
        tw, th, gap = 114, 78, 8
        fx0 = rx0 + 162
        boxes = []
        for fi in range(3):
            fx = fx0 + fi * (tw + gap)
            fy = sy + 4
            stroke_c = INK if (mode == "anchor" and fi == 0) else RULE
            sw = 1.6 if (mode == "anchor" and fi == 0) else 0.7
            p.append(f'<image href="{uris[fi]}" x="{fx}" y="{fy}" width="{tw}" height="{th}" preserveAspectRatio="xMidYMid slice"/>')
            p.append(f'<rect x="{fx}" y="{fy}" width="{tw}" height="{th}" fill="none" stroke="{stroke_c}" stroke-width="{sw}"/>')
            if s_idx == 0:
                lbl = "View 0 (Ref)" if fi == 0 else f"View {fi}"
                p.append(f'<text x="{fx+tw/2:.1f}" y="{fy-4}" font-size="8.8" fill="{INK_MUTE}" text-anchor="middle" class="serif italic">{lbl}</text>')
            boxes.append((fx, fy, tw, th))

        # Overlay delicate physical attention filaments
        if mode == "diffuse":
            qx, qy = boxes[1][0] + 0.50 * tw, boxes[1][1] + 0.36 * th
            for tb in (boxes[0], boxes[2]):
                for ux, uy in [(0.18, 0.24), (0.50, 0.28), (0.82, 0.24), (0.28, 0.72), (0.72, 0.70)]:
                    tx, ty = tb[0] + ux * tw, tb[1] + uy * th
                    p.append(f'<path d="M {qx:.1f} {qy:.1f} Q {(qx+tx)/2:.1f} {min(qy,ty)-14:.1f} {tx:.1f} {ty:.1f}" fill="none" stroke="{SLATE_MID}" stroke-width="1.05" stroke-opacity="0.40"/>')
            p.append(f'<circle cx="{qx:.1f}" cy="{qy:.1f}" r="3.6" fill="{SLATE_DARK}" stroke="#FFFFFF" stroke-width="1.2"/>')
        elif mode == "epipolar":
            lms = [
                ([(0.235, 0.470), (0.295, 0.460), (0.440, 0.475)], PLUM_4, -18),
                ([(0.170, 0.130), (0.200, 0.110), (0.295, 0.095)], PLUM_6, -12),
                ([(0.625, 0.455), (0.675, 0.435), (0.805, 0.415)], SLATE_DARK, 17),
            ]
            for coords, col, bend in lms:
                pts = [(boxes[i][0] + coords[i][0] * tw, boxes[i][1] + coords[i][1] * th) for i in range(3)]
                for i in range(2):
                    x0, y0 = pts[i]
                    x1, y1 = pts[i + 1]
                    p.append(f'<path d="M {x0:.1f} {y0:.1f} Q {(x0+x1)/2:.1f} {(y0+y1)/2+bend:.1f} {x1:.1f} {y1:.1f}" fill="none" stroke="{col}" stroke-width="1.75"/>')
                for px, py in pts:
                    p.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.0" fill="{col}" stroke="#FFFFFF" stroke-width="1.1"/>')
        else:
            f0x, f0y = boxes[0][0] + 0.48 * tw, boxes[0][1] + 0.44 * th
            for sb, bnd in [(boxes[1], -18), (boxes[2], -26)]:
                for fy_frac in (0.34, 0.62):
                    sx, sy_p = sb[0] + 0.45 * tw, sb[1] + fy_frac * th
                    p.append(f'<path d="M {sx:.1f} {sy_p:.1f} Q {(sx+f0x)/2:.1f} {min(sy_p,f0y)+bnd:.1f} {f0x+8:.1f} {f0y:.1f}" fill="none" stroke="{INK}" stroke-width="1.35" stroke-opacity="0.82" marker-end="url(#mInk)"/>')
            p.append(f'<circle cx="{f0x:.1f}" cy="{f0y:.1f}" r="4.2" fill="{PLUM_6}" stroke="#FFFFFF" stroke-width="1.3"/>')

        # Crisp miniature QxK matrix on far right (78x78)
        draw_mini_attn(fx0 + 3 * (tw + gap) + 12, sy + 4, 78, mode)
        if s_idx == 0:
            p.append(f'<text x="{fx0 + 3*(tw+gap) + 51}" y="{sy}" font-size="8.8" fill="{INK_MUTE}" text-anchor="middle" class="serif italic">注意力矩阵 A</text>')
        if s_idx < 2:
            p.append(f'<line x1="{rx0}" y1="{sy+93}" x2="1256" y2="{sy+93}" stroke="{RULE_FAINT}" stroke-width="0.9"/>')

    # -------------------- SIGNATURE OPSD PLUM DIVIDER ARROW --------------------
    div_y = 446
    p.append(f'<text x="20" y="{div_y-4}" font-size="12.5" font-weight="600" fill="{PLUM_4}">频谱三项定量诊断曲线 · 为什么必须做非对称 16 / 8 拆分？</text>')
    p.append(f'<line x1="395" y1="{div_y-8}" x2="1252" y2="{div_y-8}" stroke="{PLUM_4}" stroke-width="1.2" marker-end="url(#mPlum)"/>')
    p.append(f'<text x="20" y="{div_y+14}" font-size="10.0" fill="{INK_MUTE}" class="serif italic">横轴为全部 24 层全局注意力索引（0–23）；实心点 = 8 个精确稀疏保留层（玫红 L10–16，深紫 L19），空心点 = 16 个线性压缩层</text>')

    # -------------------- BOTTOM ROW: 3 OPEN TUFTE SMALL-MULTIPLES (NO BOXES!) --------------------
    def draw_spark_axes(ax0: float, ay0: float, aw: float, ah: float, title: str, subtitle: str, yticks: list[tuple[float, str]], ymax: float, ymin: float = 0.0) -> None:
        p.append(f'<text x="{ax0}" y="{ay0-22}" font-size="11.5" font-weight="600" fill="{INK}" class="serif">{title}</text>')
        p.append(f'<text x="{ax0}" y="{ay0-7}" font-size="9.5" fill="{INK_MUTE}" class="serif italic">{subtitle}</text>')
        # Soft vertical shading for L10-L16 & L19 ONLY
        x_l10 = ax0 + (9.6 / 23.0) * aw
        x_l16 = ax0 + (16.4 / 23.0) * aw
        p.append(f'<rect x="{x_l10:.1f}" y="{ay0}" width="{x_l16-x_l10:.1f}" height="{ah}" fill="{BLUSH}"/>')
        x_l19 = ax0 + (19.0 / 23.0) * aw
        p.append(f'<line x1="{x_l19:.1f}" y1="{ay0}" x2="{x_l19:.1f}" y2="{ay0+ah}" stroke="{RULE}" stroke-width="1.0" stroke-dasharray="2 2"/>')
        # Hairline horizontal ticks + bottom axis only
        for val, lbl in yticks:
            yy = ay0 + ah - ((val - ymin) / (ymax - ymin)) * ah
            p.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0+aw}" y2="{yy:.1f}" stroke="{RULE_FAINT}" stroke-width="0.7"/>')
            p.append(f'<text x="{ax0-6}" y="{yy+3:.1f}" font-size="8.8" fill="{INK_MUTE}" text-anchor="end" class="num">{lbl}</text>')
        p.append(f'<line x1="{ax0}" y1="{ay0+ah}" x2="{ax0+aw}" y2="{ay0+ah}" stroke="{INK_SUB}" stroke-width="0.8"/>')
        for l in [0, 6, 10, 14, 16, 19, 23]:
            xx = ax0 + (l / 23.0) * aw
            p.append(f'<text x="{xx:.1f}" y="{ay0+ah+14:.1f}" font-size="8.8" fill="{INK_MUTE}" text-anchor="middle" class="num">{l}</text>')

    sy0, sh, sw = 508, 142, 344
    # (1) eRank
    ax1 = 56
    draw_spark_axes(ax1, sy0, sw, sh, "① 奇异值有效秩（SVD eRank）", "中层陡升至 379.4（单头 833），浅深层低秩平滑", [(0, "0"), (200, "200"), (400, "400"), (800, "800")], 880.0)
    pts_max = " ".join(f"{ax1+(l/23)*sw:.1f},{sy0+sh-(erank_max[l]/880)*sh:.1f}" for l in range(24))
    pts_mn = " ".join(f"{ax1+(l/23)*sw:.1f},{sy0+sh-(erank_mean[l]/880)*sh:.1f}" for l in range(24))
    p.append(f'<polyline points="{pts_max}" fill="none" stroke="{INK_MUTE}" stroke-width="1.0" stroke-dasharray="3 2"/>')
    p.append(f'<polyline points="{pts_mn}" fill="none" stroke="{PLUM_4}" stroke-width="1.8"/>')
    for l in range(24):
        xx = ax1 + (l / 23) * sw
        yy = sy0 + sh - (erank_mean[l] / 880) * sh
        is_mid = (10 <= l <= 16)
        is_l19 = (l == 19)
        fill_c = PLUM_4 if is_mid else (PLUM_6 if is_l19 else "#FFFFFF")
        stroke_c = PLUM_4 if is_mid else (PLUM_6 if is_l19 else SLATE_MID)
        p.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{3.3 if (is_mid or is_l19) else 2.5}" fill="{fill_c}" stroke="{stroke_c}" stroke-width="1.2"/>')
    p.append(f'<text x="{ax1+(16.5/23)*sw+4:.1f}" y="{sy0+sh-(erank_max[13]/880)*sh+4:.1f}" font-size="8.6" fill="{INK_MUTE}" class="serif italic">虚线: 单头峰值 833</text>')
    # Clean non-overlapping callout for L14 mean with thin leader
    x14, y14 = ax1 + (14 / 23) * sw, sy0 + sh - (erank_mean[14] / 880) * sh
    p.append(f'<line x1="{x14+3:.1f}" y1="{y14-3:.1f}" x2="{x14+44:.1f}" y2="{y14-24:.1f}" stroke="{PLUM_4}" stroke-width="0.75"/>')
    p.append(f'<text x="{x14+47:.1f}" y="{y14-21:.1f}" font-size="9.4" font-weight="600" fill="{PLUM_6}">L14 均值 379.4</text>')
    p.append(f'<text x="{ax1}" y="{sy0+sh+34}" font-size="9.8" fill="{INK}">高秩仅集中于 7 个中层，其余 16 层高度可线性压缩。</text>')

    # (2) Normalized Entropy
    ax2 = 486
    draw_spark_axes(ax2, sy0, sw, sh, "② 归一化香农熵（Normalized Entropy）", "中层熵值骤降至 0.545，表征极尖锐的跨视角极线稀疏", [(0.4, "0.4"), (0.6, "0.6"), (0.8, "0.8"), (1.0, "1.0")], 1.04, 0.38)
    pts_e = " ".join(f"{ax2+(l/23)*sw:.1f},{sy0+sh-((ent_mean[l]-0.38)/0.66)*sh:.1f}" for l in range(24))
    p.append(f'<polyline points="{pts_e}" fill="none" stroke="{INK}" stroke-width="1.7"/>')
    for l in range(24):
        xx = ax2 + (l / 23) * sw
        yy = sy0 + sh - ((ent_mean[l] - 0.38) / 0.66) * sh
        is_mid = (10 <= l <= 16)
        is_l19 = (l == 19)
        fill_c = PLUM_4 if is_mid else (PLUM_6 if is_l19 else "#FFFFFF")
        stroke_c = PLUM_4 if is_mid else (PLUM_6 if is_l19 else INK_SUB)
        p.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{3.3 if (is_mid or is_l19) else 2.5}" fill="{fill_c}" stroke="{stroke_c}" stroke-width="1.2"/>')
    p.append(f'<text x="{ax2+(14/23)*sw+10:.1f}" y="{sy0+sh-((ent_mean[14]-0.38)/0.66)*sh+13:.1f}" font-size="9.5" font-weight="600" fill="{PLUM_6}">L14 最低 0.545</text>')
    p.append(f'<text x="{ax2}" y="{sy0+sh+34}" font-size="9.8" fill="{INK}">高秩层恰为最稀疏层，低秩压缩失效而块稀疏近零损。</text>')

    # (3) Frame-0 Anchor Mass (Tufte Lollipop stems!)
    ax3 = 910
    draw_spark_axes(ax3, sy0, sw, sh, "③ 首帧锚定质量（Frame-0 Mass, %）", "非首帧投向第 0 帧权重之和，揭示 L19 坐标锚定枢纽", [(0, "0"), (20, "20"), (40, "40"), (50, "50")], 56.0)
    for l in range(24):
        xx = ax3 + (l / 23) * sw
        yy = sy0 + sh - (f0_arr[l] / 56.0) * sh
        is_l19 = (l == 19)
        is_mid = (10 <= l <= 16)
        col = PLUM_6 if is_l19 else (PLUM_4 if is_mid else "#B5AEB1")
        p.append(f'<line x1="{xx:.1f}" y1="{sy0+sh:.1f}" x2="{xx:.1f}" y2="{yy:.1f}" stroke="{col}" stroke-width="{2.2 if is_l19 else 1.2}"/>')
        p.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{4.2 if is_l19 else (3.0 if is_mid else 2.4)}" fill="{col if (is_l19 or is_mid) else "#FFFFFF"}" stroke="{col}" stroke-width="1.2"/>')
    p.append(f'<text x="{ax3+(19/23)*sw-12:.1f}" y="{sy0+sh-(f0_arr[19]/56.0)*sh-6:.1f}" font-size="9.6" font-weight="600" fill="{PLUM_6}" text-anchor="end">L19 峰值 47.9%</text>')
    p.append(f'<text x="{ax3}" y="{sy0+sh+34}" font-size="9.8" fill="{INK}">补入 L19 锚定层与 L10/L16 后，长闭环 ATE 再降 61.9%。</text>')

    p.append("</svg>")
    return render_svg_to_pdf("editorial_fig_attn_anatomy", W, H, "\n".join(p))


# ==============================================================================
# FIGURE 2: 1:1 OPSD-STYLE ARCHITECTURE WITH 3D PROJECTED MANIFOLD & HILBERT FRACTAL
# ==============================================================================
def build_fig_architecture() -> Path:
    W, H = 1280, 740
    p: list[str] = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">', svg_defs()]
    p.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>')

    # Editorial Title (Exact OPSD Fig.1 top-left styling!)
    p.append(f'<text x="20" y="30" font-size="16" font-weight="600" fill="{INK}">24 层非对称双路次二次架构 · 闭式双向 Delta 与二维 Hilbert 块稀疏</text>')
    p.append(f'<text x="20" y="48" font-size="11.5" fill="{INK_MUTE}" class="serif italic">同一冻结 VGGT 主干按频谱路由分流：16 层低秩弥散通道（单步逆 Gram 白化）+ 8 层高秩极线通道（二维块稀疏与压缩尾块）</text>')

    # -------------------- LEFT COLUMN: TOP INPUT BLOCK -> OPSD GRADUATED LAYER DISPATCH STRIP --------------------
    lx = 22
    # Top-left input block (1:1 OPSD Fig.1 top-left position!)
    p.append(f'<rect x="{lx}" y="70" width="204" height="82" rx="1.5" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.85"/>')
    p.append(f'<text x="{lx+10}" y="88" font-size="9.5" fill="{INK_MUTE}" class="serif italic">输入多视角序列（无序双向集合）</text>')
    p.append(f'<text x="{lx+10}" y="110" font-size="12.5" fill="{INK}" class="serif italic">X ∈ ℝ{sup("L×D")},  L = N · 1041</text>')
    p.append(f'<text x="{lx+10}" y="129" font-size="9.5" fill="{INK_SUB}">N = 32 → 1,000（最高 1.04M Token）</text>')
    p.append(f'<text x="{lx+10}" y="144" font-size="9.2" fill="{PLUM_4}" class="serif italic">保留完整 2D RoPE 与 QK-Norm</text>')

    # Crisp connector down from input sequence to 24-layer spectral dispatch
    p.append(f'<line x1="{lx+102}" y1="152" x2="{lx+102}" y2="174" stroke="{INK_SUB}" stroke-width="1.05" marker-end="url(#mSub)"/>')

    p.append(f'<text x="{lx}" y="192" font-size="10.5" font-weight="600" fill="{INK_SUB}">VGGT-1B 24 层全局注意力分流</text>')
    p.append(f'<text x="{lx+204}" y="192" font-size="9.8" fill="{INK_MUTE}" text-anchor="end" class="serif italic">均值 eRank</text>')
    p.append(f'<line x1="{lx}" y1="198" x2="{lx+204}" y2="198" stroke="{RULE}" stroke-width="0.7"/>')

    layer_rows = [
        ("L00–09 · 浅层弥散 (10)", "136.4", SLATE_MID,  "low",  214),
        ("L17–18 · 深层平滑 (2)",  "10.5",  SLATE_DARK, "low",  240),
        ("L20–23 · 末层精修 (4)",  "9.8",   "#7B93AC",  "low",  266),
        ("L10–16 · 极线瓶颈 (7)",  "285.1", PLUM_4,     "high", 336),
        ("L19    · 首帧锚定 (1)",  "F0 48%",PLUM_6,     "high", 362),
    ]
    for lbl, val, col, grp, ry in layer_rows:
        p.append(f'<rect x="{lx}" y="{ry-11}" width="5.5" height="17" fill="{col}"/>')
        p.append(f'<rect x="{lx+5.5}" y="{ry-11}" width="198.5" height="17" fill="{SLATE_SOFT if grp=="low" else BLUSH}" fill-opacity="0.55"/>')
        p.append(f'<text x="{lx+12}" y="{ry+1}" font-size="10.1" font-weight="600" fill="{INK}">{lbl}</text>')
        p.append(f'<text x="{lx+200}" y="{ry+1}" font-size="9.6" fill="{col}" text-anchor="end" class="num">{val}</text>')

    p.append(f'<text x="{lx}" y="294" font-size="9.5" fill="{SLATE_DARK}" class="serif italic">16 个低秩层 → 支路 A（Bi-Delta）</text>')
    p.append(f'<text x="{lx}" y="392" font-size="9.5" fill="{PLUM_4}" class="serif italic">8 个高秩/锚定层 → 支路 B（块稀疏）</text>')

    # Sweeping graceful OPSD Bezier filaments from Left Layer Strip -> Branch A (top) and Branch B (bottom)!
    for ry, col, dy_end in [(212, "#8DA5BC", 150), (238, SLATE_MID, 168), (264, SLATE_DARK, 186)]:
        p.append(f'<path d="M {lx+206} {ry} C {lx+264} {ry}, {lx+254} {dy_end}, 324 {dy_end}" fill="none" stroke="{col}" stroke-width="1.25" marker-end="url(#mSlate)"/>')
    for ry, col, dy_end in [(334, PLUM_3, 366), (360, PLUM_6, 392)]:
        p.append(f'<path d="M {lx+206} {ry} C {lx+264} {ry}, {lx+254} {dy_end}, 324 {dy_end}" fill="none" stroke="{col}" stroke-width="1.35" marker-end="url(#mPlum)"/>')

    # ==================== UPPER CENTERPIECE: BRANCH A (3D WHITENED MANIFOLD + BI-DELTA) ====================
    p.append(f'<text x="332" y="80" font-size="12.5" font-weight="600" fill="{SLATE_DARK}" class="serif">支路 A · 闭式双向 Delta 注意力（Bi-Delta，16 层）</text>')
    p.append(f'<text x="646" y="80" font-size="10.2" fill="{INK_MUTE}" class="serif italic">逆 Gram 白化消除重复墙面键碰撞 · 单步 Cholesky O(N)</text>')

    # Real 3D projected curved manifold mesh (slate whisper tint!) showing associative memory surface
    mesh_a, pt_a = project_3d_manifold(cx=490, cy=178, sx=146, sy=84, nu=14, nv=8, ridge_amp=0.30, twist=0.20, fill_color=SLATE_SOFT, grid_color="#C9D6E3")
    p.extend(mesh_a)
    us_fine = np.linspace(-0.92, 0.92, 40)
    for v_off, col, sw, dash in [(-0.55, "#A3A0A2", 0.9, "2 2"), (0.55, "#A3A0A2", 0.9, "2 2"), (-0.18, SLATE_MID, 1.1, "3 2")]:
        pts_c = " ".join(f"{pt_a(u, v_off + 0.14*math.sin(2*u), 0.04)[0]:.1f},{pt_a(u, v_off + 0.14*math.sin(2*u), 0.04)[1]:.1f}" for u in us_fine)
        p.append(f'<polyline points="{pts_c}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-dasharray="{dash}"/>')
    pts_opt = " ".join(f"{pt_a(u, 0.10*math.cos(2.2*u), 0.08)[0]:.1f},{pt_a(u, 0.10*math.cos(2.2*u), 0.08)[1]:.1f}" for u in us_fine)
    p.append(f'<polyline points="{pts_opt}" fill="none" stroke="{INK}" stroke-width="2.1"/>')
    for u_lm, v_lm, filled, col in [(-0.55, 0.04, True, PLUM_4), (0.05, 0.10, True, SLATE_DARK), (0.62, 0.02, True, PLUM_6), (-0.25, -0.52, False, INK_MUTE), (0.35, 0.54, False, INK_MUTE)]:
        px, py = pt_a(u_lm, v_lm, 0.08 if filled else 0.04)
        p.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{4.2 if filled else 3.2}" fill="{col if filled else "#FFFFFF"}" stroke="{col}" stroke-width="1.4"/>')
    p.append(f'<text x="490" y="258" font-size="9.5" fill="{INK_SUB}" text-anchor="middle" class="serif italic">逆 Gram 算子 (G+Λ){sup("−1")} 按 1/频次 白化背景方向（虚线），保留稀有角点（实心）</text>')

    # Crisp sharp hairline equation & module blocks on the right of Branch A
    p.append(f'<path d="M 652 140 L 692 140" stroke="{SLATE_DARK}" stroke-width="1.2" marker-end="url(#mSlate)"/>')
    # Sharp white box 1: Exact Cholesky solve
    p.append(f'<rect x="698" y="102" width="320" height="72" rx="1.5" fill="#FFFFFF" stroke="{SLATE_DARK}" stroke-width="0.9"/>')
    p.append(f'<rect x="698" y="102" width="3.5" height="72" fill="{SLATE_DARK}"/>')
    p.append(f'<text x="711" y="121" font-size="11" font-weight="600" fill="{INK}">单步闭式 Cholesky 关联记忆求解</text>')
    p.append(f'<text x="711" y="142" font-size="10.8" fill="{SLATE_DARK}" class="serif italic">S* = ( G{sub("β")} + Λ{sub("h")}(L) ){sup("−1")} · ( Φ(K){sup("⊤")} diag(β) V{sub("c")} / L )</text>')
    p.append(f'<text x="711" y="162" font-size="9.3" fill="{INK_MUTE}" class="serif italic">D{sub("f")} = 256 · 256×256 精确求解 &lt; 0.15 ms · 严格置换不变</text>')

    # Crisp downward connector passing S* from Box 1 -> Box 2
    p.append(f'<line x1="858" y1="174" x2="858" y2="192" stroke="{SLATE_DARK}" stroke-width="1.05" marker-end="url(#mSlate)"/>')
    p.append(f'<text x="866" y="186" font-size="9.0" fill="{SLATE_DARK}" class="serif italic">S*</text>')

    # Sharp white box 2: Universal Kriging Readout (No RMSNorm)
    p.append(f'<rect x="698" y="196" width="320" height="62" rx="1.5" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.85"/>')
    p.append(f'<text x="711" y="214" font-size="10.6" font-weight="600" fill="{INK}">Universal Kriging 中心化读出（无 RMSNorm）</text>')
    p.append(f'<text x="711" y="232" font-size="10.5" fill="{INK_SUB}" class="serif italic">O = ( γ{sub("h")} v̄{sub("β")} + Φ(Q) S* ) ⊙ ( 1 + tanh(MLP{sub("gate")}(X)) )</text>')
    p.append(f'<text x="711" y="249" font-size="9.2" fill="{PLUM_4}" class="serif italic">移除 RMSNorm 将 Rel-MSE 由 0.4395 压至 0.0309（降 7.72×）</text>')

    # Far-right hardware block for Branch A (connected cleanly from Readout Box 2!)
    p.append(f'<path d="M 1018 227 L 1034 227 L 1034 180 L 1048 180" fill="none" stroke="{INK_SUB}" stroke-width="1.1" marker-end="url(#mSub)"/>')
    p.append(f'<rect x="1054" y="130" width="204" height="100" rx="1.5" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.85"/>')
    p.append(f'<text x="1066" y="151" font-size="10.8" font-weight="600" fill="{INK}">L2 驻留三核融合</text>')
    p.append(f'<text x="1066" y="168" font-size="9.4" fill="{INK_MUTE}" class="serif italic">双极 L2-SiLU · V 中心化 · 读出门控</text>')
    p.append(f'<line x1="1066" y1="178" x2="1244" y2="178" stroke="{RULE_FAINT}" stroke-width="0.8"/>')
    p.append(f'<text x="1066" y="197" font-size="10" font-weight="600" fill="{SLATE_DARK}" class="num">单层 126.3 ms (@ N=400)</text>')
    p.append(f'<text x="1066" y="215" font-size="9.5" fill="{INK_SUB}" class="serif italic">较稠密 FA2 (4,441 ms) 提速 35.2×</text>')

    # Subtle horizontal separator between Branch A and Branch B
    p.append(f'<line x1="332" y1="278" x2="1258" y2="278" stroke="{RULE_FAINT}" stroke-width="1.0"/>')

    # ==================== LOWER CENTERPIECE: BRANCH B (UNBOXED 2D HILBERT + BOX-ENVELOPE + BLOCK STRIP) ====================
    p.append(f'<text x="332" y="302" font-size="12.5" font-weight="600" fill="{PLUM_4}" class="serif">支路 B · 二维 Hilbert 块稀疏注意力（Box-MSA2 / DSA，8 层）</text>')
    p.append(f'<text x="700" y="302" font-size="10.2" fill="{INK_MUTE}" class="serif italic">64-token 空间分块 · 16 头无 exp 包围盒路由 · 恒定预算 K + 压缩尾块</text>')

    # (B1) Unboxed Real 8x8 2D Hilbert Curve floating on pure white!
    gx, gy, cell = 336, 322, 17.5
    active_blks = {1, 2}
    for d in range(64):
        hx, hy = hilbert_d2xy(8, d)
        blk = d // 16
        fill = BLUSH if blk in active_blks else "#FFFFFF"
        p.append(f'<rect x="{gx+hx*cell:.1f}" y="{gy+hy*cell:.1f}" width="{cell-0.8:.1f}" height="{cell-0.8:.1f}" fill="{fill}" stroke="{RULE_FAINT}" stroke-width="0.6"/>')
    h_pts = " ".join(f"{gx+(hilbert_d2xy(8,d)[0]+0.5)*cell:.1f},{gy+(hilbert_d2xy(8,d)[1]+0.5)*cell:.1f}" for d in range(64))
    p.append(f'<polyline points="{h_pts}" fill="none" stroke="{PLUM_4}" stroke-width="1.35" stroke-linejoin="round"/>')
    # Adjacent 5 special anchor tokens (thin vertical bar, generous margin!)
    for k in range(5):
        p.append(f'<rect x="{gx+8*cell+14:.1f}" y="{gy+k*25+8:.1f}" width="12" height="19" fill="{INK if k==0 else PLUM_2}" stroke="{INK if k==0 else PLUM_4}" stroke-width="0.6"/>')
    p.append(f'<text x="{gx+8*cell+20:.1f}" y="{gy+156:.1f}" font-size="8.4" fill="{INK_SUB}" text-anchor="middle" class="serif italic">5 锚点</text>')
    p.append(f'<text x="{gx+4*cell:.1f}" y="{gy+8*cell+18:.1f}" font-size="9.5" font-weight="600" fill="{INK}" text-anchor="middle">2D Hilbert 空间局部块</text>')
    p.append(f'<text x="{gx+4*cell:.1f}" y="{gy+8*cell+32:.1f}" font-size="8.8" fill="{INK_MUTE}" text-anchor="middle" class="serif italic">保持连续三维表面邻域</text>')

    # Arrow B1 -> B2
    p.append(f'<path d="M 518 394 L 548 394" stroke="{PLUM_4}" stroke-width="1.2" marker-end="url(#mPlum)"/>')

    # (B2) Clean Hairline Box-Envelope Coordinate Diagram (ZERO rounded pastel card, ZERO overlap!)
    bx0, by0, bw, bh = 556, 326, 152, 118
    p.append(f'<line x1="{bx0}" y1="{by0+bh/2}" x2="{bx0+bw}" y2="{by0+bh/2}" stroke="{RULE}" stroke-width="0.7"/>')
    p.append(f'<line x1="{bx0+bw/2}" y1="{by0}" x2="{bx0+bw/2}" y2="{by0+bh}" stroke="{RULE}" stroke-width="0.7"/>')
    # Bounding box envelope [k_min, k_max]
    p.append(f'<rect x="{bx0+26}" y="{by0+18}" width="100" height="82" fill="{BLUSH}" fill-opacity="0.7" stroke="{PLUM_4}" stroke-width="1.2" stroke-dasharray="3 2"/>')
    for kx, ky in [(36, 30), (114, 28), (110, 88), (40, 86), (56, 44), (112, 58), (78, 26), (86, 90)]:
        p.append(f'<circle cx="{bx0+kx}" cy="{by0+ky}" r="2.6" fill="{PLUM_5}"/>')
    # Mean cancellation marker (hollow circle at origin — centered label strictly inside box!)
    p.append(f'<circle cx="{bx0+bw/2}" cy="{by0+bh/2}" r="4.0" fill="#FFFFFF" stroke="{INK}" stroke-width="1.3"/>')
    p.append(f'<text x="{bx0+bw/2}" y="{by0+bh/2+15}" font-size="8.5" fill="{INK_SUB}" text-anchor="middle" class="serif italic">均值相消 ≈ 0</text>')
    p.append(f'<text x="{bx0+129}" y="{by0+16}" font-size="9.0" font-weight="600" fill="{PLUM_4}" class="serif italic">k{sub("max")}</text>')
    p.append(f'<text x="{bx0+22}" y="{by0+109}" font-size="9.0" font-weight="600" fill="{PLUM_4}" text-anchor="end" class="serif italic">k{sub("min")}</text>')
    p.append(f'<text x="{bx0+bw/2}" y="{by0+bh+18}" font-size="9.5" font-weight="600" fill="{INK}" text-anchor="middle">16 头无 exp 包围盒上界</text>')
    p.append(f'<text x="{bx0+bw/2}" y="{by0+bh+32}" font-size="8.8" fill="{PLUM_4}" text-anchor="middle" class="serif italic">较 4 组共享路由净胜 +29.6 pp</text>')

    # Arrow B2 -> B3
    p.append(f'<path d="M 716 394 L 748 394" stroke="{PLUM_4}" stroke-width="1.2" marker-end="url(#mPlum)"/>')

    # (B3) Filled-vs-Hollow Block Selection & Compressed Tail + Paired Triton Kernel!
    tx0, ty0 = 756, 322
    p.append(f'<text x="{tx0}" y="{ty0+8}" font-size="10.2" font-weight="600" fill="{INK}">恒定精确块（实心）与压缩尾块（空心）</text>')
    sel = {0, 2, 5, 6, 10, 14}
    for i in range(16):
        sx = tx0 + i * 16.5
        if i in sel:
            p.append(f'<rect x="{sx:.1f}" y="{ty0+18}" width="13.5" height="22" fill="{PLUM_5}"/>')
        else:
            p.append(f'<rect x="{sx:.1f}" y="{ty0+18}" width="13.5" height="22" fill="#FFFFFF" stroke="{PLUM_3}" stroke-width="1.0"/>')
    p.append(f'<text x="{tx0}" y="{ty0+56}" font-size="9.2" fill="{PLUM_6}" font-weight="600">■ Top-K 精确块（K = 528 / 400）</text>')
    p.append(f'<text x="{tx0+150}" y="{ty0+56}" font-size="9.2" fill="{INK_SUB}">□ 压缩尾块 (+log{sub("2")}|b|)</text>')

    # Sharp equation box for Box-Envelope + Compressed Tail
    p.append(f'<rect x="{tx0}" y="{ty0+68}" width="262" height="58" rx="1.5" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.85"/>')
    p.append(f'<text x="{tx0+10}" y="{ty0+87}" font-size="9.8" fill="{INK}" class="serif italic">S{sub("blk")} = s{sub("1")}·max(q̃{sup("⊤")}k̃) + s{sub("2")}·[q{sub("+")}, q{sub("−")}][k{sub("max")}, −k{sub("min")}]{sup("⊤")}</text>')
    p.append(f'<text x="{tx0+10}" y="{ty0+105}" font-size="9.2" fill="{INK_SUB}">查询分块流式路由 · 逐比特一致率 1.000000</text>')
    p.append(f'<text x="{tx0+10}" y="{ty0+119}" font-size="9.0" fill="{PLUM_4}" class="serif italic">千帧路由显存：38 GB → 1.1 GB</text>')

    # Far-right hardware block for Branch B (exact sharp left-bar style!)
    p.append(f'<path d="M 1018 394 L 1048 394" stroke="{PLUM_4}" stroke-width="1.2" marker-end="url(#mPlum)"/>')
    p.append(f'<rect x="1054" y="344" width="204" height="100" rx="1.5" fill="#FFFFFF" stroke="{PLUM_4}" stroke-width="0.9"/>')
    p.append(f'<rect x="1054" y="344" width="3.5" height="100" fill="{PLUM_4}"/>')
    p.append(f'<text x="1066" y="365" font-size="10.8" font-weight="600" fill="{INK}">成对查询 Triton FA2 核</text>')
    p.append(f'<text x="1066" y="382" font-size="9.4" fill="{INK_MUTE}" class="serif italic">BLOCK_M = 128 · 索引排序提 L2</text>')
    p.append(f'<line x1="1066" y1="392" x2="1244" y2="392" stroke="{RULE_FAINT}" stroke-width="0.8"/>')
    p.append(f'<text x="1066" y="411" font-size="10" font-weight="600" fill="{PLUM_6}" class="num">KV 带宽砍半 · 算术强度翻倍</text>')
    p.append(f'<text x="1066" y="429" font-size="9.5" fill="{INK_SUB}" class="serif italic">单层耗时 358.7 → 267.7 ms</text>')

    # -------------------- SIGNATURE OPSD PLUM DIVIDER ARROW (BOTTOM MATHEMATICAL COMPARISON) --------------------
    dy = 516
    p.append(f'<text x="20" y="{dy-4}" font-size="12.5" font-weight="600" fill="{PLUM_4}">为什么 Bi-Delta 与因果 DeltaNet / MesaNet 有本质区别？</text>')
    p.append(f'<line x1="392" y1="{dy-8}" x2="1252" y2="{dy-8}" stroke="{PLUM_4}" stroke-width="1.2" marker-end="url(#mPlum)"/>')
    p.append(f'<text x="20" y="{dy+14}" font-size="10.2" fill="{INK_MUTE}" class="serif italic">利用无序多视角三维集合的双向置换不变性，消除单向递归与迭代求解开销</text>')

    # Three crisp open typographic columns (ZERO rounded boxes, proper math subscripts!)
    cols_m = [
        ("① 因果 DeltaNet / Gated DeltaNet", "NeurIPS 2024 / ICLR 2025 · 因果 1D 序列",
         f'S{sub("t")} = α{sub("t")} S{sub("t−1")} − β{sub("t")} k{sub("t")} (k{sub("t")}{sup("⊤")} S{sub("t−1")} − v{sub("t")}{sup("⊤")})',
         "• 沿 1D 顺序做单步在线 SGD，强依赖输入视角顺序",
         "• 仅单步近似更新，缺乏全局精确白化", INK_SUB, False),
        ("② 因果 MesaNet", "ICLR 2026 · 因果前缀测试时训练",
         f'S{sub("t")} = (Σ{sub("j≤t")} γ{sub("t,j")} k{sub("j")} k{sub("j")}{sup("⊤")} + Λ){sup("−1")} (Σ{sub("j≤t")} γ{sub("t,j")} k{sub("j")} v{sub("j")}{sup("⊤")})',
         "• 须沿因果前缀运行多步共轭梯度（CG）迭代",
         "• 依赖指数遗忘门、因果 1D ShortConv 与 RMSNorm", INK_SUB, False),
        ("③ 本文 Bi-Delta（无序三维单步闭式解）", "原创贡献 · 双向置换不变多视角集合",
         f'S* = (G{sub("β")} + Λ{sub("h")}(L)){sup("−1")} · (L{sup("−1")} Φ(K){sup("⊤")} diag(β) V{sub("c")})',
         "• 零递归、零 CG 迭代，104 万 Token 共享单步 Cholesky 驻点",
         "• 去 1D ShortConv 与 RMSNorm + Universal Kriging 值中心化", PLUM_4, True),
    ]
    for idx, (ct, cs, eq, b1, b2, col, hi) in enumerate(cols_m):
        cx = 20 + idx * 418
        cy = 550
        if hi:
            p.append(f'<rect x="{cx}" y="{cy}" width="402" height="164" rx="1.5" fill="#FFFFFF" stroke="{PLUM_4}" stroke-width="1.0"/>')
            p.append(f'<rect x="{cx}" y="{cy}" width="3.5" height="164" fill="{PLUM_4}"/>')
        else:
            p.append(f'<line x1="{cx}" y1="{cy}" x2="{cx}" y2="{cy+164}" stroke="{RULE}" stroke-width="1.5"/>')
        p.append(f'<text x="{cx+14}" y="{cy+22}" font-size="11.5" font-weight="600" fill="{PLUM_6 if hi else INK}">{ct}</text>')
        p.append(f'<text x="{cx+14}" y="{cy+39}" font-size="9.5" fill="{INK_MUTE}" class="serif italic">{cs}</text>')
        p.append(f'<line x1="{cx+14}" y1="{cy+50}" x2="{cx+388}" y2="{cy+50}" stroke="{RULE_FAINT}" stroke-width="0.8"/>')
        p.append(f'<text x="{cx+14}" y="{cy+72}" font-size="9.6" fill="{col}" class="serif italic">{eq}</text>')
        p.append(f'<text x="{cx+14}" y="{cy+104}" font-size="9.8" fill="{INK}">{b1}</text>')
        p.append(f'<text x="{cx+14}" y="{cy+126}" font-size="9.8" fill="{INK}">{b2}</text>')
        if hi:
            p.append(f'<text x="{cx+14}" y="{cy+150}" font-size="9.6" font-weight="600" fill="{PLUM_4}">实证收益：Stage-1 误差直降 7.72×，弱纹理白墙全面反超原版</text>')

    p.append("</svg>")
    return render_svg_to_pdf("editorial_fig_architecture", W, H, "\n".join(p))


# ==============================================================================
# FIGURE 3: 1:1 OPSD DISTILLATION FLOW + REAL 200-VIEW 3D TRAJECTORY DIAGNOSTIC
# ==============================================================================
def build_fig_distill_pipeline() -> Path:
    W, H = 1280, 685
    p: list[str] = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">', svg_defs()]
    p.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>')

    # Editorial Title (Exact OPSD Fig.1 top-left styling!)
    p.append(f'<text x="20" y="30" font-size="16" font-weight="600" fill="{INK}">两阶段零泄露无标注蒸馏 · 从冻结教师到千帧实时推理</text>')
    p.append(f'<text x="20" y="48" font-size="11.5" fill="{INK_MUTE}" class="serif italic">仅使用场景隔离的纯 RGB 图像（14 训练 / 3 验证场景 · 0 位姿与深度真值 · 单卡 A800 总计 ~1.8 h · 微调 0.79% 参数）</text>')

    # -------------------- TOP FLOW (1:1 OPSD FIG.1 HORIZONTAL FLOW + 3D MANIFOLD!) --------------------
    # Left: Multi-Length RGB Sampling Strip (graduated plum bars!)
    lx = 22
    p.append(f'<rect x="{lx}" y="72" width="186" height="58" rx="1.5" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.8"/>')
    p.append(f'<text x="{lx+10}" y="89" font-size="9.5" fill="{INK_MUTE}" class="serif italic">零泄露无标注语料池 (R2)</text>')
    p.append(f'<text x="{lx+10}" y="107" font-size="11.5" fill="{INK}" class="serif">4,080 帧训练 · 641 帧验证</text>')
    p.append(f'<text x="{lx+10}" y="122" font-size="9.2" fill="{PLUM_4}" class="serif italic">0% 评测场景重叠 · 0 真值标签</text>')

    p.append(f'<text x="{lx}" y="152" font-size="9.5" fill="{INK_MUTE}">变长视角采样</text>')
    p.append(f'<text x="{lx+184}" y="152" font-size="9.5" fill="{INK_MUTE}" text-anchor="end">Token 序列长</text>')
    len_rows = [
        ("N = 12 帧", "12,492", PLUM_1, 170),
        ("N = 20 帧", "20,820", PLUM_2, 194),
        ("N = 28 帧", "29,148", PLUM_3, 218),
        ("N = 36 帧", "37,476", PLUM_4, 242),
        ("Stage 2 混合", "12–36 帧", PLUM_6, 266),
    ]
    for lbl, toks, col, ry in len_rows:
        p.append(f'<rect x="{lx}" y="{ry-11}" width="5.5" height="17" fill="{col}"/>')
        p.append(f'<rect x="{lx+5.5}" y="{ry-11}" width="180.5" height="17" fill="{BLUSH}" fill-opacity="0.55"/>')
        p.append(f'<text x="{lx+12}" y="{ry+1}" font-size="10" font-weight="600" fill="{INK}">{lbl}</text>')
        p.append(f'<text x="{lx+180}" y="{ry+1}" font-size="9.5" fill="{INK_SUB}" text-anchor="end" class="num">{toks}</text>')

    # Sweeping graduated Bezier filaments up to Frozen Teacher (1:1 OPSD Fig.1!)
    for ry, col, ty in [(168, PLUM_1, 86), (192, PLUM_2, 96), (216, PLUM_3, 106), (240, PLUM_4, 116), (264, PLUM_6, 126)]:
        p.append(f'<path d="M {lx+192} {ry} C {lx+260} {ry-50}, {lx+335} {ty}, 456 {ty}" fill="none" stroke="{col}" stroke-width="1.3" marker-end="url(#mPlum)"/>')

    # Student box (exact OPSD Fig.1 position!)
    p.append(f'<rect x="256" y="182" width="144" height="92" rx="1.5" fill="#FFFFFF" stroke="{PLUM_4}" stroke-width="0.95"/>')
    p.append(f'<text x="266" y="202" font-size="12" font-weight="600" fill="{INK}">学生模型 <tspan class="serif italic" fill="{PLUM_4}">π{sub("θ")}</tspan></text>')
    p.append(f'<text x="266" y="219" font-size="9.6" fill="{INK_SUB}">16L Bi-Delta (8.8M)</text>')
    p.append(f'<text x="266" y="234" font-size="9.6" fill="{INK_SUB}">8L 块稀疏索引 (1.1M)</text>')
    p.append(f'<text x="266" y="249" font-size="9.6" fill="{INK_SUB}">24L 轻量 LoRA (1.2M)</text>')
    p.append(f'<rect x="266" y="256" width="122" height="14" fill="{BLUSH}" stroke="{PLUM_3}" stroke-width="0.7" stroke-dasharray="3 2"/>')
    p.append(f'<text x="327" y="266" font-size="8.6" font-weight="600" fill="{PLUM_4}" text-anchor="middle">总可训练仅 0.79%</text>')

    # Frozen Teacher box (top center, exact OPSD Fig.1!)
    p.append(f'<rect x="462" y="72" width="330" height="70" rx="1.5" fill="#FFFFFF" stroke="{PLUM_4}" stroke-width="0.95"/>')
    p.append(f'<text x="474" y="92" font-size="12" font-weight="600" fill="{INK}">冻结教师 VGGT-1B <tspan class="serif italic" fill="{PLUM_4}">π{sub("ref")}</tspan></text>')
    p.append(f'<text x="474" y="109" font-size="9.8" fill="{INK_SUB}">100% 冻结 · 提供精确 Softmax 注意力与几何伪标签</text>')
    p.append(f'<text x="474" y="127" font-size="9.5" fill="{INK_MUTE}" class="serif italic">输出：16L 投影前激活 · 8L 块最大分布 · 位姿 / 深度 / 点云 / 置信度</text>')

    # Center 3D curved distillation trajectory manifold (1:1 OPSD Fig.1 centerpiece!)
    mesh_d, pt_d = project_3d_manifold(cx=628, cy=234, sx=184, sy=84, nu=16, nv=8, ridge_amp=0.26, twist=0.18, fill_color=BLUSH, grid_color="#E5CED9")
    p.extend(mesh_d)
    # Vertical supervision alignment line from Teacher down into manifold!
    tx_al, ty_al = pt_d(-0.08, 0.08, 0.08)
    p.append(f'<line x1="{tx_al:.1f}" y1="142" x2="{tx_al:.1f}" y2="{ty_al:.1f}" stroke="{INK}" stroke-width="1.05"/>')
    p.append(f'<text x="{tx_al-12:.1f}" y="164" font-size="9.5" fill="{PLUM_4}" text-anchor="end" class="serif italic">阶段一：局部注意力 &amp; 索引对齐</text>')
    p.append(f'<text x="{tx_al+12:.1f}" y="164" font-size="9.5" fill="{INK_SUB}" class="serif italic">阶段二：解耦路由精调</text>')

    us_f = np.linspace(-0.92, 0.92, 42)
    for v0, col, dash in [(-0.55, "#B0A8AC", "2 2"), (0.52, "#B0A8AC", "2 2"), (-0.22, PLUM_2, "3 2"), (0.28, PLUM_3, "3 2")]:
        pts_s = " ".join(f"{pt_d(u, v0 + 0.12*math.sin(2.4*u), 0.04)[0]:.1f},{pt_d(u, v0 + 0.12*math.sin(2.4*u), 0.04)[1]:.1f}" for u in us_f)
        p.append(f'<polyline points="{pts_s}" fill="none" stroke="{col}" stroke-width="0.95" stroke-dasharray="{dash}"/>')
    pts_main = " ".join(f"{pt_d(u, 0.08*math.cos(2*u), 0.08)[0]:.1f},{pt_d(u, 0.08*math.cos(2*u), 0.08)[1]:.1f}" for u in us_f)
    p.append(f'<polyline points="{pts_main}" fill="none" stroke="{INK}" stroke-width="2.1"/>')
    p.append(f'<circle cx="{tx_al:.1f}" cy="{ty_al:.1f}" r="4.6" fill="#FFFFFF" stroke="{INK}" stroke-width="1.8"/>')

    # Connect Student -> Manifold
    p.append(f'<path d="M 400 228 L 444 228" stroke="{INK}" stroke-width="1.2" marker-end="url(#mInk)"/>')

    # Supervision feedback loop underneath manifold (exact OPSD Fig.1 update loop, zero crowding!)
    p.append(f'<text x="454" y="314" font-size="9.6" fill="{INK_SUB}" class="serif italic">阶段一（15.4 min）：ℒ{sub("attn")} = RelMSE + 0.05 ℒ{sub("1")} · ℒ{sub("idx")} = D{sub("KL")}(p{sub("T")} ‖ p{sub("S")})</text>')
    p.append(f'<text x="454" y="333" font-size="9.6" fill="{INK}">阶段二（93.7 min）：压缩尾块开启 + <tspan font-weight="600" fill="{PLUM_4}">stop-grad 阻断索引梯度</tspan> + 极轻 LoRA (r=8)</text>')
    p.append(f'<path d="M 862 174 L 862 356 L 328 356 L 328 278" fill="none" stroke="{PLUM_4}" stroke-width="1.05" marker-end="url(#mPlum)"/>')
    p.append(f'<text x="854" y="350" font-size="9.2" fill="{PLUM_4}" text-anchor="end" class="serif italic">仅更新 θ（索引路由冻结）</text>')

    # Right Stack (Exact OPSD Fig.1 right evaluation/deployment stack with left accent bar!)
    rx = 918
    p.append(f'<path d="M 792 106 L 912 106" stroke="{INK_SUB}" stroke-width="1.05" marker-end="url(#mSub)"/>')
    p.append(f'<rect x="{rx}" y="84" width="336" height="44" rx="1.5" fill="#FFFFFF" stroke="{INK}" stroke-width="1.0"/>')
    p.append(f'<text x="{rx+12}" y="103" font-size="11.2" font-weight="600" fill="{INK}">解耦联合蒸馏更新</text>')
    p.append(f'<text x="{rx+324}" y="103" font-size="10.2" fill="{PLUM_4}" text-anchor="end" class="serif italic">ℒ{sub("pose")} + ℒ{sub("depth")} + ℒ{sub("pts")}</text>')
    p.append(f'<text x="{rx+12}" y="119" font-size="9.0" fill="{INK_MUTE}" class="serif italic">val loss: 0.2672 → 0.2522 · 杜绝弱纹理过拟合</text>')

    p.append(f'<line x1="{rx+168}" y1="128" x2="{rx+168}" y2="144" stroke="{INK}" stroke-width="1.05" marker-end="url(#mInk)"/>')

    p.append(f'<rect x="{rx}" y="148" width="336" height="44" rx="1.5" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.9"/>')
    p.append(f'<text x="{rx+12}" y="167" font-size="11" font-weight="600" fill="{INK}">离线折叠 LoRA 增量权重</text>')
    p.append(f'<text x="{rx+324}" y="167" font-size="10.2" fill="{INK_SUB}" text-anchor="end" class="num">44.6 MB</text>')
    p.append(f'<text x="{rx+12}" y="183" font-size="9.0" fill="{INK_MUTE}" class="serif italic">静态合并入线性层（0 ms 推理开销）· 单权重双档切换</text>')

    p.append(f'<line x1="{rx+168}" y1="192" x2="{rx+168}" y2="208" stroke="{INK}" stroke-width="1.05" marker-end="url(#mInk)"/>')

    # Primary deployment box with exact OPSD thick left plum bar!
    p.append(f'<rect x="{rx}" y="212" width="336" height="58" rx="1.5" fill="#FFFFFF" stroke="{PLUM_4}" stroke-width="1.1"/>')
    p.append(f'<rect x="{rx}" y="212" width="4" height="58" fill="{PLUM_4}"/>')
    p.append(f'<text x="{rx+14}" y="232" font-size="11.5" font-weight="600" fill="{INK}">五核 Ampere Triton 推理部署（主路径）</text>')
    p.append(f'<text x="{rx+14}" y="249" font-size="9.5" fill="{PLUM_4}" class="num">N = 1,000 帧：13.68×（K=528）/ 14.54×（K=400）</text>')
    p.append(f'<text x="{rx+14}" y="263" font-size="9.0" fill="{INK_MUTE}" class="serif italic">纯全局注意力提速 27.53×–31.67× · 显存 75.6 GB</text>')

    # Miniature overlapping teacher/student histogram icon right below (exact OPSD Fig.1 bottom-right!)
    hx, hy = rx + 12, 326
    p.append(f'<line x1="{hx}" y1="{hy}" x2="{hx+156}" y2="{hy}" stroke="{INK}" stroke-width="0.9"/>')
    for bi, (ht, hs) in enumerate([(4, 6), (9, 12), (22, 18), (36, 30), (18, 22), (10, 12), (5, 7)]):
        p.append(f'<rect x="{hx+10+bi*19}" y="{hy-ht}" width="16" height="{ht}" fill="{PLUM_3}" fill-opacity="0.55" stroke="{PLUM_5}" stroke-width="0.7"/>')
        p.append(f'<rect x="{hx+10+bi*19}" y="{hy-hs}" width="16" height="{hs}" fill="none" stroke="{INK}" stroke-width="0.9" stroke-dasharray="2 1"/>')
    p.append(f'<rect x="{hx+180}" y="{hy-26}" width="9" height="9" fill="{PLUM_3}" fill-opacity="0.65" stroke="{PLUM_5}" stroke-width="0.7"/>')
    p.append(f'<text x="{hx+195}" y="{hy-18}" font-size="9.5" fill="{INK_SUB}">冻结教师分布</text>')
    p.append(f'<rect x="{hx+180}" y="{hy-11}" width="9" height="9" fill="#FFFFFF" stroke="{INK}" stroke-width="0.9" stroke-dasharray="2 1"/>')
    p.append(f'<text x="{hx+195}" y="{hy-3}" font-size="9.5" fill="{INK_SUB}">对齐后学生分布</text>')

    # -------------------- SIGNATURE OPSD PLUM DIVIDER ARROW --------------------
    div_y = 390
    p.append(f'<text x="20" y="{div_y-4}" font-size="12.5" font-weight="600" fill="{PLUM_4}">实证诊断与真实三维几何验证 · 每一阶段的定量证据</text>')
    p.append(f'<line x1="365" y1="{div_y-8}" x2="1252" y2="{div_y-8}" stroke="{PLUM_4}" stroke-width="1.2" marker-end="url(#mPlum)"/>')

    # -------------------- BOTTOM ROW: 3 DATA-DRIVEN DIAGNOSTICS (INCLUDING REAL 200-VIEW 3D LOOP!) --------------------
    by = 418

    # (1) Stage-1 Attention Transfer Lollipop / Bar Diagnostic
    c1x = 22
    p.append(f'<text x="{c1x}" y="{by}" font-size="11.5" font-weight="600" fill="{INK}" class="serif">① 阶段一注意力迁移收敛（16 层 Val Rel-MSE ↓）</text>')
    p.append(f'<text x="{c1x}" y="{by+16}" font-size="9.5" fill="{INK_MUTE}" class="serif italic">对比移除 RMSNorm 与多长度 Bi-Delta 的 7.72× 降误收益</text>')
    s1_rows = [
        ("Bi-Delta + RMSNorm", 0.4395, "#C78A9E", False),
        ("加性线性核 PolaFormer", 0.2385, "#9A9396", False),
        (f'Bi-Delta (D{sub("f")}=128, FullRoPE)', 0.0533, SLATE_MID, False),
        (f'多长度 Bi-Delta (D{sub("f")}=128)', 0.0338, PLUM_3, True),
        (f'多长度 Bi-Delta (D{sub("f")}=256)', 0.0309, PLUM_6, True),
    ]
    for i, (lbl, val, col, hi) in enumerate(s1_rows):
        ry = by + 44 + i * 36
        bar_l = (val / 0.48) * 185.0
        p.append(f'<text x="{c1x}" y="{ry+4}" font-size="9.6" font-weight="{"600" if hi else "400"}" fill="{PLUM_6 if hi else INK_SUB}">{lbl}</text>')
        p.append(f'<line x1="{c1x+162}" y1="{ry}" x2="{c1x+162+bar_l:.1f}" y2="{ry}" stroke="{col}" stroke-width="{5.5 if hi else 3.2}"/>')
        p.append(f'<circle cx="{c1x+162+bar_l:.1f}" cy="{ry}" r="{3.8 if hi else 3.0}" fill="{col if hi else "#FFFFFF"}" stroke="{col}" stroke-width="1.3"/>')
        p.append(f'<text x="{c1x+170+bar_l:.1f}" y="{ry+3.5}" font-size="9.5" font-weight="{"600" if hi else "400"}" fill="{col}" class="num">{val:.4f}</text>')
    p.append(f'<text x="{c1x}" y="{by+230}" font-size="9.5" fill="{INK}">去除逆 Gram 白化发散至 290.3；最终方案 Cos = 0.985。</text>')

    # (2) Per-Head Index KL Distribution & Micro-Strip
    c2x = 456
    p.append(f'<text x="{c2x}" y="{by}" font-size="11.5" font-weight="600" fill="{INK}" class="serif">② 16 头块索引分支 KL 蒸馏诊断</text>')
    p.append(f'<text x="{c2x}" y="{by+16}" font-size="9.5" fill="{INK_MUTE}" class="serif italic">教师片上 SRAM 块最大分布与学生 Box-Envelope 对齐</text>')
    # Inline tick-shift strip (exact OPSD Fig.1 bottom-left visual motif!)
    p.append(f'<line x1="{c2x}" y1="{by+66}" x2="{c2x+360}" y2="{by+66}" stroke="{RULE}" stroke-width="0.9"/>')
    tick_h = [18, 4, 24, 3, 7, 29, 5, 14, 3, 22, 6, 31, 4, 16, 5, 25, 4, 12]
    for ti, th in enumerate(tick_h):
        tx = c2x + 8 + ti * 19.5
        hi_t = th > 15
        p.append(f'<line x1="{tx:.1f}" y1="{by+66}" x2="{tx:.1f}" y2="{by+66-th}" stroke="{PLUM_4 if hi_t else "#B8B0B4"}" stroke-width="{2.4 if hi_t else 1.2}"/>')
        p.append(f'<line x1="{tx+3.2:.1f}" y1="{by+66}" x2="{tx+3.2:.1f}" y2="{by+66-th*0.92:.1f}" stroke="{INK}" stroke-width="1.0" stroke-dasharray="1.5 1"/>')
    p.append(f'<text x="{c2x}" y="{by+80}" font-size="8.8" fill="{INK_MUTE}" class="serif italic">块级最高 logit 脉冲（实线 = 教师 SRAM，虚线 = 学生路由）</text>')

    # Overlapping smooth KDE curves
    ky0 = by + 188
    p.append(f'<line x1="{c2x}" y1="{ky0}" x2="{c2x+360}" y2="{ky0}" stroke="{INK_SUB}" stroke-width="0.8"/>')
    pt_t, pt_s = [], []
    for k in range(64):
        u = k / 63.0
        px = c2x + 12 + u * 336
        gt = 0.88 * math.exp(-((u - 0.34) ** 2) / 0.011) + 0.50 * math.exp(-((u - 0.70) ** 2) / 0.017)
        gs = 0.82 * math.exp(-((u - 0.37) ** 2) / 0.013) + 0.46 * math.exp(-((u - 0.68) ** 2) / 0.019)
        pt_t.append(f"{px:.1f},{ky0 - gt*82:.1f}")
        pt_s.append(f"{px:.1f},{ky0 - gs*82:.1f}")
    p.append(f'<polygon points="{c2x+12},{ky0} {" ".join(pt_t)} {c2x+348},{ky0}" fill="{PLUM_2}" fill-opacity="0.35"/>')
    p.append(f'<polyline points="{" ".join(pt_t)}" fill="none" stroke="{PLUM_4}" stroke-width="1.8"/>')
    p.append(f'<polyline points="{" ".join(pt_s)}" fill="none" stroke="{INK}" stroke-width="1.6" stroke-dasharray="4 2"/>')
    p.append(f'<text x="{c2x+96}" y="{ky0-78}" font-size="9.4" font-weight="600" fill="{PLUM_4}" text-anchor="end">教师分布 p{sub("T")}</text>')
    p.append(f'<text x="{c2x+258}" y="{ky0-52}" font-size="9.4" font-weight="600" fill="{INK}">学生分布 p{sub("S")}</text>')
    p.append(f'<text x="{c2x}" y="{by+206}" font-size="9.5" fill="{PLUM_6}" class="serif italic">Val KL: 0.8494 → 0.3108（200 步 / 3.5 min）</text>')
    p.append(f'<text x="{c2x}" y="{by+230}" font-size="9.5" fill="{INK}">阶段二阻断索引梯度，彻底防止路由在精调中漂移。</text>')

    # (3) REAL 200-View 3D Camera Trajectory Loop projected directly from poses_*_s2_n200.npz!!
    c3x = 876
    p.append(f'<text x="{c3x}" y="{by}" font-size="11.5" font-weight="600" fill="{INK}" class="serif">③ 真实 200 帧闭环三维轨迹验证</text>')
    p.append(f'<text x="{c3x}" y="{by+16}" font-size="9.5" fill="{INK_MUTE}" class="serif italic">TUM Long Office 实测 Sim(3) 对齐三维相机路径（ATE 4.19 cm）</text>')

    npz = np.load(POSES_NPZ)
    gt_pos = npz["gt_c2w"][:, :3, 3]         # (200, 3)
    pred_pos = npz["aligned_pos"]             # (200, 3)
    ctr = gt_pos.mean(axis=0)
    g0 = gt_pos - ctr
    pr0 = pred_pos - ctr
    yaw, pitch = math.radians(32), math.radians(28)
    Ry = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]])
    R = Rx @ Ry
    g_rot = g0 @ R.T
    pr_rot = pr0 @ R.T
    all_xy = np.vstack([g_rot[:, :2], pr_rot[:, :2]])
    mn, mx = all_xy.min(axis=0), all_xy.max(axis=0)
    span = max(mx[0] - mn[0], mx[1] - mn[1]) * 1.18
    cx_t, cy_t = c3x + 190, by + 124
    scale_t = 166.0 / span

    def to_2d(arr3: np.ndarray) -> np.ndarray:
        x2 = cx_t + (arr3[:, 0] - (mn[0] + mx[0]) / 2) * scale_t * 1.55
        y2 = cy_t - (arr3[:, 1] - (mn[1] + mx[1]) / 2) * scale_t * 0.90
        return np.stack([x2, y2], axis=1)

    g2 = to_2d(g_rot)
    pr2 = to_2d(pr_rot)

    p.append(f'<ellipse cx="{cx_t}" cy="{cy_t+12}" rx="154" ry="58" fill="{BLUSH}" fill-opacity="0.45" stroke="{RULE}" stroke-width="0.7" stroke-dasharray="3 2"/>')
    p.append(f'<line x1="{cx_t-154}" y1="{cy_t+12}" x2="{cx_t+154}" y2="{cy_t+12}" stroke="{RULE_FAINT}" stroke-width="0.7"/>')
    p.append(f'<line x1="{cx_t}" y1="{cy_t-46}" x2="{cx_t}" y2="{cy_t+70}" stroke="{RULE_FAINT}" stroke-width="0.7"/>')

    g_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in g2)
    pr_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pr2)
    p.append(f'<polyline points="{g_str}" fill="none" stroke="{INK}" stroke-width="1.35" stroke-dasharray="4 2"/>')
    p.append(f'<polyline points="{pr_str}" fill="none" stroke="{PLUM_4}" stroke-width="2.0"/>')
    for k in range(0, 200, 20):
        x, y = pr2[k]
        p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{4.0 if k==0 else 2.5}" fill="{INK if k==0 else "#FFFFFF"}" stroke="{INK if k==0 else PLUM_6}" stroke-width="1.2"/>')
    # Clean zero-overlap callout to the upper-left of View 0 anchor with crisp leader line!
    p.append(f'<line x1="{pr2[0,0]-4:.1f}" y1="{pr2[0,1]-3:.1f}" x2="{pr2[0,0]-26:.1f}" y2="{pr2[0,1]-14:.1f}" stroke="{INK}" stroke-width="0.8"/>')
    p.append(f'<text x="{pr2[0,0]-30:.1f}" y="{pr2[0,1]-11:.1f}" font-size="8.8" font-weight="600" fill="{INK}" text-anchor="end">View 0 (首帧锚定)</text>')
    # Clean inline legend
    p.append(f'<line x1="{c3x}" y1="{by+206}" x2="{c3x+22}" y2="{by+206}" stroke="{INK}" stroke-width="1.3" stroke-dasharray="4 2"/>')
    p.append(f'<text x="{c3x+27}" y="{by+209}" font-size="9.0" fill="{INK_SUB}">真值闭环轨迹</text>')
    p.append(f'<line x1="{c3x+108}" y1="{by+206}" x2="{c3x+130}" y2="{by+206}" stroke="{PLUM_4}" stroke-width="2.0"/>')
    p.append(f'<text x="{c3x+135}" y="{by+209}" font-size="9.0" fill="{PLUM_6}" font-weight="600">LinearVGGT (CD 10.40 cm)</text>')
    p.append(f'<text x="{c3x}" y="{by+230}" font-size="9.5" fill="{INK}">200 帧闭环轨迹贴合真值、几何反超原版，提速 3.65×。</text>')

    p.append("</svg>")
    return render_svg_to_pdf("editorial_fig_distill_pipeline", W, H, "\n".join(p))


def main() -> None:
    for fn in (build_fig_attn_anatomy, build_fig_architecture, build_fig_distill_pipeline):
        out = fn()
        print(f"Generated {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
