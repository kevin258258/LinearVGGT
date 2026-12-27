#!/usr/bin/env python3
"""Visual-first scientific figures fusing OPSD (arXiv:2609.20612), DeepSeek NSA
(arXiv:2502.11089), VGGT (CVPR'25), and Edward Tufte design grammar.

Strict visual-first discipline:
  - ZERO wordy paragraphs or bullet lists inside diagrams; 1-4 word crisp labels only
  - Rich visual geometry: real 384-head data, real TUM multi-view frames, true tensor/matrix
    shapes, 3D isometric Q-tile stacks, SRAM/HBM kernel tiling (NSA Fig.3), 3-way attention
    masks (NSA Fig.2), 3D curved manifolds (OPSD Fig.1), and real 200-view 3D camera trajectory
  - Compact 920px canvas width => crisp 7-9pt printed legibility on A4 single-column pages
  - Unified monochromatic rose-plum ramp (#F2D7E2 -> #9E416C -> #521E5A)
    + warm charcoal (#221E20) + subtle slate-indigo (#2F4B68), zero rounded pastel cards

Emits 7 focused vector PDFs into report/figures/:
  1) fig_01_spectral_matrix.pdf   (Sec 3.2: 384-head matrix + 3 aligned layer curves)
  2) fig_02_multiview_modes.pdf   (Sec 3.2: Large 3-mode real TUM multi-view activation)
  3) fig_03_arch_overview.pdf     (Sec 4.1: Visual VGGT+NSA dual-path tensor architecture)
  4) fig_04_bidelta_theory.pdf    (Sec 4.2: Vector/spectrum whitening + causal graph contrast)
  5) fig_05_sparse_triton.pdf     (Sec 4.3/4.5: NSA Fig.2 masks + NSA Fig.3 SRAM/HBM kernel)
  6) fig_06_distill_flow.pdf      (Sec 4.4: Clean 1:1 OPSD Fig.1 two-stage distillation flow)
  7) fig_07_distill_diag.pdf      (Sec 4.4: Stage-1, KL alignment & real 200-view 3D loop)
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
TMP_DIR = Path("/tmp/editorial_nsa_opsd")
TMP_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

TUM_FRAMES = [
    REPO / "data/eval/tum/rgbd_dataset_freiburg3_long_office_household/rgb/1341847981.390810.png",
    REPO / "data/eval/tum/rgbd_dataset_freiburg3_long_office_household/rgb/1341847983.402670.png",
    REPO / "data/eval/tum/rgbd_dataset_freiburg3_long_office_household/rgb/1341847985.414650.png",
]

# Unified OPSD Luxury Editorial Palette
INK = "#221E20"
INK_SUB = "#5C5458"
INK_MUTE = "#8A8286"
RULE = "#D6D0D3"
RULE_FAINT = "#ECE8EA"
STONE = "#EAE6E8"

PLUM_1 = "#F2D7E2"
PLUM_2 = "#DFACC1"
PLUM_3 = "#C67B9C"
PLUM_4 = "#9E416C"   # Primary signature rose-plum
PLUM_5 = "#792C59"
PLUM_6 = "#521E5A"   # Deep aubergine
BLUSH = "#FAF2F5"

SLATE_DARK = "#2F4B68"
SLATE_MID = "#5E7C99"
SLATE_LIGHT = "#A6BCD0"
SLATE_SOFT = "#EDF2F7"


def sub(s: str) -> str:
    return f'<tspan dy="2.6" font-size="73%">{s}</tspan><tspan dy="-2.6">&#8203;</tspan>'


def sup(s: str) -> str:
    return f'<tspan dy="-3.3" font-size="73%">{s}</tspan><tspan dy="3.3">&#8203;</tspan>'


def lerp_hex(c1: str, c2: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
    r2, g2, b2 = int(c2[1:3], 16), int(c2[3:5], 16), int(c2[5:7], 16)
    return f"#{int(round(r1+(r2-r1)*t)):02x}{int(round(g1+(g2-g1)*t)):02x}{int(round(b1+(b2-b1)*t)):02x}"


def cmap_plum(t: float) -> str:
    stops = [
        (0.00, "#FAF8F9"),
        (0.18, "#F2DCE6"),
        (0.42, "#DC9FB9"),
        (0.70, "#9E3868"),
        (1.00, "#3D1047"),
    ]
    t = max(0.0, min(1.0, t))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            return lerp_hex(c0, c1, (t - t0) / max(1e-9, t1 - t0))
    return stops[-1][1]


def img_to_data_uri(path: Path, size=(280, 186)) -> str:
    im = Image.open(path).convert("RGB")
    im = im.resize(size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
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
    nu: int = 14, nv: int = 8,
    ridge_amp: float = 0.28, twist: float = 0.20,
    fill_color: str = BLUSH, grid_color: str = "#DFC7D2",
) -> tuple[list[str], callable]:
    us = np.linspace(-1.0, 1.0, nu)
    vs = np.linspace(-1.0, 1.0, nv)

    def pt(u: float, v: float, dz: float = 0.0) -> tuple[float, float]:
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
    for i in range(nu - 1):
        for j in range(nv - 1):
            p00, p10 = pt(us[i], vs[j]), pt(us[i + 1], vs[j])
            p11, p01 = pt(us[i + 1], vs[j + 1]), pt(us[i], vs[j + 1])
            shade = 0.45 + 0.38 * (us[i] + 1) / 2
            qfill = lerp_hex("#FFFFFF", fill_color, shade)
            pts_str = f"{p00[0]:.1f},{p00[1]:.1f} {p10[0]:.1f},{p10[1]:.1f} {p11[0]:.1f},{p11[1]:.1f} {p01[0]:.1f},{p01[1]:.1f}"
            elems.append(f'<polygon points="{pts_str}" fill="{qfill}" fill-opacity="0.90" stroke="none"/>')
    for j in range(nv):
        pts = " ".join(f"{pt(u, vs[j])[0]:.1f},{pt(u, vs[j])[1]:.1f}" for u in np.linspace(-1, 1, 32))
        elems.append(f'<polyline points="{pts}" fill="none" stroke="{grid_color}" stroke-width="0.7"/>')
    for i in range(nu):
        pts = " ".join(f"{pt(us[i], v)[0]:.1f},{pt(us[i], v)[1]:.1f}" for v in np.linspace(-1, 1, 22))
        elems.append(f'<polyline points="{pts}" fill="none" stroke="{grid_color}" stroke-width="0.7"/>')
    return elems, pt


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
        <stop offset="0%" stop-color="#FAF8F9"/>
        <stop offset="18%" stop-color="#F2DCE6"/>
        <stop offset="42%" stop-color="#DC9FB9"/>
        <stop offset="70%" stop-color="#9E3868"/>
        <stop offset="100%" stop-color="#3D1047"/>
      </linearGradient>
      <linearGradient id="depthGrad" x1="0" x2="1" y1="0" y2="1">
        <stop offset="0%" stop-color="{PLUM_6}"/>
        <stop offset="50%" stop-color="{PLUM_4}"/>
        <stop offset="100%" stop-color="{PLUM_1}"/>
      </linearGradient>
      <linearGradient id="beamSlate" x1="0" x2="0" y1="0" y2="1">
        <stop offset="0%" stop-color="{SLATE_MID}" stop-opacity="0.18"/>
        <stop offset="100%" stop-color="{SLATE_MID}" stop-opacity="0.02"/>
      </linearGradient>
      <linearGradient id="beamPlum" x1="0" x2="0" y1="0" y2="1">
        <stop offset="0%" stop-color="{PLUM_4}" stop-opacity="0.16"/>
        <stop offset="100%" stop-color="{PLUM_4}" stop-opacity="0.02"/>
      </linearGradient>
    </defs>
    """


# ==============================================================================
# FIG 1 (Sec 3.2): 384-HEAD SPECTRAL MATRIX + 3 ALIGNED LAYER CURVES (920x412)
# ==============================================================================
def build_fig_01_spectral_matrix() -> Path:
    data = json.loads(RANK_JSON.read_text(encoding="utf-8"))
    scenes = data["scenes"]
    erank_mat = [[sum(sc["layers"][l]["erank_per_head"][h] for sc in scenes) / len(scenes) for h in range(16)] for l in range(24)]
    ent_mat = [[sum(sc["layers"][l]["entropy_per_head"][h] for sc in scenes) / len(scenes) for h in range(16)] for l in range(24)]
    erank_mean = [sum(sc["layers"][l]["erank_mean"] for sc in scenes) / len(scenes) for l in range(24)]
    erank_max = [sum(sc["layers"][l]["erank_max"] for sc in scenes) / len(scenes) for l in range(24)]
    ent_mean = [sum(sc["layers"][l]["entropy_mean"] for sc in scenes) / len(scenes) for l in range(24)]
    f0_arr = [sum(sc["layers"][l]["frame0_mass"] for sc in scenes) / len(scenes) * 100.0 for l in range(24)]

    W, H = 920, 422
    p = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">', svg_defs()]
    p.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>')

    p.append(f'<text x="16" y="23" font-size="13.2" font-weight="600" fill="{INK}" class="serif">(a) 384 头 SVD 有效秩与稀疏集中度</text>')
    p.append(f'<text x="16" y="40" font-size="10.4" fill="{INK_MUTE}" class="serif italic">底色 = eRank（线性刻度 0–600+）；内圆 = 集中稀疏度 (1 − H)</text>')

    mx0, my0, cw, ch = 64, 54, 17.5, 16.5
    # Explicit rotated Y-axis title so Head 0-15 is unmistakable!
    p.append(f'<text x="16" y="{my0+8*ch:.1f}" font-size="10.4" font-weight="600" fill="{INK_SUB}" text-anchor="middle" transform="rotate(-90 16 {my0+8*ch:.1f})">注意力头编号（Head 0–15）</text>')

    p.append(f'<rect x="{mx0+10*cw-1.5:.1f}" y="{my0-2:.1f}" width="{7*cw+2:.1f}" height="{16*ch+3:.1f}" fill="none" stroke="{PLUM_4}" stroke-width="1.25" stroke-dasharray="3 2"/>')
    p.append(f'<rect x="{mx0+19*cw-1.0:.1f}" y="{my0-2:.1f}" width="{cw+1:.1f}" height="{16*ch+3:.1f}" fill="none" stroke="{INK}" stroke-width="1.05"/>')

    for l in range(24):
        for h in range(16):
            x, y = mx0 + l * cw, my0 + h * ch
            # Pure linear scale (0..600+) for razor-sharp visual separation between L00-09, L10-16, and L17-23!
            t_rank = min(1.0, max(0.0, erank_mat[l][h] / 600.0))
            p.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cw-1.3:.1f}" height="{ch-1.3:.1f}" fill="{cmap_plum(t_rank)}"/>')
            sp = max(0.0, 1.0 - ent_mat[l][h])
            if sp > 0.22:
                r = 1.3 + 3.6 * min(1.0, (sp - 0.22) / 0.55)
                dot_c = "#FFFFFF" if t_rank > 0.50 else PLUM_6
                p.append(f'<circle cx="{x+(cw-1.3)/2:.1f}" cy="{y+(ch-1.3)/2:.1f}" r="{r:.2f}" fill="{dot_c}" fill-opacity="0.92"/>')

    for l in [0, 4, 8, 10, 14, 16, 19, 23]:
        p.append(f'<text x="{mx0+(l+0.5)*cw-0.6:.1f}" y="{my0+16*ch+16:.1f}" font-size="10.2" fill="{INK_SUB}" text-anchor="middle" class="num">{l}</text>')
    for h in [0, 5, 10, 15]:
        p.append(f'<text x="{mx0-7}" y="{my0+(h+0.68)*ch:.1f}" font-size="10.0" fill="{INK_SUB}" text-anchor="end" class="num">{h}</text>')

    p.append(f'<text x="{mx0+13.0*cw-14:.1f}" y="{my0+16*ch+34:.1f}" font-size="10.4" font-weight="600" fill="{PLUM_4}" text-anchor="middle">L10–L16 极线高秩区</text>')
    p.append(f'<line x1="{mx0+19.5*cw-0.6:.1f}" y1="{my0+16*ch+19:.1f}" x2="{mx0+19.5*cw-0.6:.1f}" y2="{my0+16*ch+24:.1f}" stroke="{INK}" stroke-width="0.9"/>')
    p.append(f'<text x="{mx0+19.5*cw-0.6:.1f}" y="{my0+16*ch+34:.1f}" font-size="10.0" font-weight="600" fill="{INK}" text-anchor="middle">L19</text>')
    p.append(f'<text x="{mx0+12*cw:.1f}" y="{my0+16*ch+52:.1f}" font-size="10.2" fill="{INK_SUB}" text-anchor="middle">全局注意力层索引（Layer 0–23）</text>')

    ly_leg = my0 + 16 * ch + 74
    p.append(f'<text x="{mx0}" y="{ly_leg:.1f}" font-size="9.8" fill="{INK_MUTE}" class="serif italic">eRank 0</text>')
    p.append(f'<rect x="{mx0+48}" y="{ly_leg-8:.1f}" width="118" height="8" fill="url(#plumRamp)" stroke="{RULE}" stroke-width="0.6"/>')
    p.append(f'<text x="{mx0+107}" y="{ly_leg+10:.1f}" font-size="8.4" fill="{INK_MUTE}" text-anchor="middle" class="num">300</text>')
    p.append(f'<text x="{mx0+172}" y="{ly_leg:.1f}" font-size="9.8" font-weight="600" fill="{PLUM_6}" class="serif italic">600+</text>')
    p.append(f'<circle cx="{mx0+236}" cy="{ly_leg-4:.1f}" r="3.6" fill="{PLUM_6}"/>')
    p.append(f'<text x="{mx0+245}" y="{ly_leg:.1f}" font-size="9.8" fill="{INK_SUB}" class="serif italic">内圆 = 稀疏度 (1−H)</text>')

    rx0, rw = 540, 358
    p.append(f'<text x="{rx0-24}" y="23" font-size="13.2" font-weight="600" fill="{INK}" class="serif">(b) 逐层频谱定量诊断</text>')
    p.append(f'<text x="{rx0-24}" y="40" font-size="10.4" fill="{INK_MUTE}" class="serif italic">实心 = 稀疏保留层（L10–16, L19）；空心 = 线性层</text>')

    def draw_band(by: float, bh: float, title: str, yticks: list[tuple[float, str]], ymin: float, ymax: float, show_x: bool = False) -> None:
        p.append(f'<text x="{rx0}" y="{by-6}" font-size="10.6" font-weight="600" fill="{INK}">{title}</text>')
        x10, x16 = rx0 + (9.6 / 23.0) * rw, rx0 + (16.4 / 23.0) * rw
        p.append(f'<rect x="{x10:.1f}" y="{by}" width="{x16-x10:.1f}" height="{bh}" fill="{BLUSH}"/>')
        x19 = rx0 + (19.0 / 23.0) * rw
        p.append(f'<line x1="{x19:.1f}" y1="{by}" x2="{x19:.1f}" y2="{by+bh}" stroke="{RULE}" stroke-width="1.0" stroke-dasharray="2 2"/>')
        for val, lbl in yticks:
            yy = by + bh - ((val - ymin) / (ymax - ymin)) * bh
            p.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rw}" y2="{yy:.1f}" stroke="{RULE_FAINT}" stroke-width="0.7"/>')
            p.append(f'<text x="{rx0-6}" y="{yy+3.5:.1f}" font-size="9.5" fill="{INK_MUTE}" text-anchor="end" class="num">{lbl}</text>')
        p.append(f'<line x1="{rx0}" y1="{by+bh}" x2="{rx0+rw}" y2="{by+bh}" stroke="{INK_SUB}" stroke-width="0.85"/>')
        if show_x:
            for l in [0, 4, 8, 10, 14, 16, 19, 23]:
                xx = rx0 + (l / 23.0) * rw
                p.append(f'<text x="{xx:.1f}" y="{by+bh+15:.1f}" font-size="10.0" fill="{INK_SUB}" text-anchor="middle" class="num">{l}</text>')
            p.append(f'<text x="{rx0+rw/2:.1f}" y="{by+bh+32:.1f}" font-size="10.2" fill="{INK_SUB}" text-anchor="middle">Global Attention Layer Index</text>')

    b1y, bh = 74, 84
    draw_band(b1y, bh, "SVD Effective Rank (eRank)", [(0, "0"), (400, "400"), (800, "800")], 0.0, 880.0)
    pts_max = " ".join(f"{rx0+(l/23)*rw:.1f},{b1y+bh-(erank_max[l]/880)*bh:.1f}" for l in range(24))
    pts_mn = " ".join(f"{rx0+(l/23)*rw:.1f},{b1y+bh-(erank_mean[l]/880)*bh:.1f}" for l in range(24))
    p.append(f'<polyline points="{pts_max}" fill="none" stroke="{INK_MUTE}" stroke-width="1.0" stroke-dasharray="3 2"/>')
    p.append(f'<polyline points="{pts_mn}" fill="none" stroke="{PLUM_4}" stroke-width="1.9"/>')
    for l in range(24):
        xx, yy = rx0 + (l / 23) * rw, b1y + bh - (erank_mean[l] / 880) * bh
        is_m, is_19 = (10 <= l <= 16), (l == 19)
        fc = PLUM_4 if is_m else (PLUM_6 if is_19 else "#FFFFFF")
        sc = PLUM_4 if is_m else (PLUM_6 if is_19 else SLATE_MID)
        p.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{3.3 if (is_m or is_19) else 2.5}" fill="{fc}" stroke="{sc}" stroke-width="1.2"/>')
    p.append(f'<text x="{rx0+(16.6/23)*rw+6:.1f}" y="{b1y+11}" font-size="9.2" fill="{INK_MUTE}" class="serif italic">Max head 833</text>')
    x14, y14 = rx0 + (14 / 23) * rw, b1y + bh - (erank_mean[14] / 880) * bh
    p.append(f'<line x1="{x14+3:.1f}" y1="{y14-2:.1f}" x2="{x14+44:.1f}" y2="{y14-16:.1f}" stroke="{PLUM_4}" stroke-width="0.8"/>')
    p.append(f'<text x="{x14+47:.1f}" y="{y14-12:.1f}" font-size="9.8" font-weight="600" fill="{PLUM_6}">L14: 379.4</text>')

    b2y = 188
    draw_band(b2y, bh, "Normalized Shannon Entropy", [(0.5, "0.5"), (0.75, "0.75"), (1.0, "1.0")], 0.42, 1.04)
    pts_e = " ".join(f"{rx0+(l/23)*rw:.1f},{b2y+bh-((ent_mean[l]-0.42)/0.62)*bh:.1f}" for l in range(24))
    p.append(f'<polyline points="{pts_e}" fill="none" stroke="{INK}" stroke-width="1.8"/>')
    for l in range(24):
        xx, yy = rx0 + (l / 23) * rw, b2y + bh - ((ent_mean[l] - 0.42) / 0.62) * bh
        is_m, is_19 = (10 <= l <= 16), (l == 19)
        fc = PLUM_4 if is_m else (PLUM_6 if is_19 else "#FFFFFF")
        sc = PLUM_4 if is_m else (PLUM_6 if is_19 else INK_SUB)
        p.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{3.3 if (is_m or is_19) else 2.5}" fill="{fc}" stroke="{sc}" stroke-width="1.2"/>')
    p.append(f'<text x="{rx0+(14/23)*rw+12:.1f}" y="{b2y+bh-((ent_mean[14]-0.42)/0.62)*bh+10:.1f}" font-size="9.8" font-weight="600" fill="{PLUM_6}">L14: 0.545</text>')

    b3y, bh3 = 302, 76
    draw_band(b3y, bh3, "Frame-0 Anchor Mass (%)", [(0, "0"), (25, "25"), (50, "50")], 0.0, 56.0, show_x=True)
    for l in range(24):
        xx, yy = rx0 + (l / 23) * rw, b3y + bh3 - (f0_arr[l] / 56.0) * bh3
        is_m, is_19 = (10 <= l <= 16), (l == 19)
        col = PLUM_6 if is_19 else (PLUM_4 if is_m else "#B5AEB1")
        p.append(f'<line x1="{xx:.1f}" y1="{b3y+bh3:.1f}" x2="{xx:.1f}" y2="{yy:.1f}" stroke="{col}" stroke-width="{2.3 if is_19 else 1.25}"/>')
        p.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{4.2 if is_19 else (3.0 if is_m else 2.4)}" fill="{col if (is_19 or is_m) else "#FFFFFF"}" stroke="{col}" stroke-width="1.2"/>')
    p.append(f'<text x="{rx0+(19/23)*rw-12:.1f}" y="{b3y+bh3-(f0_arr[19]/56.0)*bh3-2:.1f}" font-size="9.8" font-weight="600" fill="{PLUM_6}" text-anchor="end">L19: 47.9%</text>')

    p.append("</svg>")
    return render_svg_to_pdf("fig_01_spectral_matrix", W, H, "\n".join(p))


# ==============================================================================
# FIG 2 (Sec 3.2): LARGE REAL 3-MODE MULTIVIEW ACTIVATION STRIPS (920x355)
# ==============================================================================
def build_fig_02_multiview_modes() -> Path:
    uris = [img_to_data_uri(p, size=(280, 186)) for p in TUM_FRAMES]
    W, H = 920, 354
    p = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">', svg_defs()]
    p.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>')

    def draw_mini_attn(ax: float, ay: float, sz: float, mode: str) -> None:
        n = 12
        c = sz / n
        p.append(f'<rect x="{ax}" y="{ay}" width="{sz}" height="{sz}" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.8"/>')
        for r in range(n):
            for col in range(n):
                if mode == "diffuse":
                    v = 0.16 + 0.06 * math.sin(r * 0.7) * math.cos(col * 0.6)
                    fill = lerp_hex("#F8FAFC", SLATE_MID, v * 1.45)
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
            p.append(f'<line x1="{ax+k*c:.1f}" y1="{ay}" x2="{ax+k*c:.1f}" y2="{ay+sz}" stroke="#FFFFFF" stroke-width="1.0"/>')
            p.append(f'<line x1="{ax}" y1="{ay+k*c:.1f}" x2="{ax+sz}" y2="{ay+k*c:.1f}" stroke="#FFFFFF" stroke-width="1.0"/>')

    strips = [
        ("diffuse",  "弥散低秩（16 层）", "L00–09, L17–18, L20–23", SLATE_DARK, f'r{sub("90")} ≈ 1.0–1.6 · H ≈ 0.96', "→ Bi-Delta"),
        ("epipolar", "极线稀疏（7 层）",  "L10–L16",                PLUM_4,     "eRank 379 · Top16 46.5%",       "→ 2D-Hilbert 稀疏"),
        ("anchor",   "首帧锚定（L19）",    "全局参考系",              INK,        "Frame-0 Mass 47.9%",            "→ 保留精确稀疏"),
    ]
    tw, th, gap = 166, 98, 10
    fx0 = 242
    for idx, (mode, title, sub_t, acc, stat, route) in enumerate(strips):
        sy = 26 + idx * 110
        p.append(f'<line x1="16" y1="{sy}" x2="16" y2="{sy+98}" stroke="{acc}" stroke-width="3.2"/>')
        p.append(f'<text x="28" y="{sy+18}" font-size="12.5" font-weight="600" fill="{acc}">{title}</text>')
        p.append(f'<text x="28" y="{sy+37}" font-size="10.4" fill="{INK_MUTE}" class="serif italic">{sub_t}</text>')
        p.append(f'<text x="28" y="{sy+62}" font-size="10.4" fill="{INK_SUB}" class="num">{stat}</text>')
        p.append(f'<text x="28" y="{sy+85}" font-size="11.0" font-weight="600" fill="{INK}">{route}</text>')

        boxes = []
        for fi in range(3):
            fx, fy = fx0 + fi * (tw + gap), sy
            stroke_c = INK if (mode == "anchor" and fi == 0) else RULE
            sw = 1.8 if (mode == "anchor" and fi == 0) else 0.75
            p.append(f'<image href="{uris[fi]}" x="{fx}" y="{fy}" width="{tw}" height="{th}" preserveAspectRatio="xMidYMid slice"/>')
            p.append(f'<rect x="{fx}" y="{fy}" width="{tw}" height="{th}" fill="none" stroke="{stroke_c}" stroke-width="{sw}"/>')
            if idx == 0:
                lbl = "View 0 (Ref)" if fi == 0 else f"View {fi}"
                p.append(f'<text x="{fx+tw/2:.1f}" y="{fy-7}" font-size="10.2" fill="{INK_MUTE}" text-anchor="middle" class="serif italic">{lbl}</text>')
            boxes.append((fx, fy, tw, th))

        if mode == "diffuse":
            qx, qy = boxes[1][0] + 0.50 * tw, boxes[1][1] + 0.36 * th
            for tb in (boxes[0], boxes[2]):
                for ux, uy in [(0.16, 0.24), (0.50, 0.28), (0.84, 0.24), (0.26, 0.72), (0.74, 0.70)]:
                    tx, ty = tb[0] + ux * tw, tb[1] + uy * th
                    p.append(f'<path d="M {qx:.1f} {qy:.1f} Q {(qx+tx)/2:.1f} {min(qy,ty)-16:.1f} {tx:.1f} {ty:.1f}" fill="none" stroke="{SLATE_MID}" stroke-width="1.2" stroke-opacity="0.44"/>')
            p.append(f'<circle cx="{qx:.1f}" cy="{qy:.1f}" r="4.3" fill="{SLATE_DARK}" stroke="#FFFFFF" stroke-width="1.4"/>')
        elif mode == "epipolar":
            lms = [
                ([(0.235, 0.470), (0.295, 0.460), (0.440, 0.475)], PLUM_4, -20),
                ([(0.170, 0.130), (0.200, 0.110), (0.295, 0.095)], PLUM_6, -13),
                ([(0.625, 0.455), (0.675, 0.435), (0.805, 0.415)], SLATE_DARK, 19),
            ]
            for coords, col, bend in lms:
                pts = [(boxes[i][0] + coords[i][0] * tw, boxes[i][1] + coords[i][1] * th) for i in range(3)]
                for i in range(2):
                    x0, y0, x1, y1 = pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]
                    p.append(f'<path d="M {x0:.1f} {y0:.1f} Q {(x0+x1)/2:.1f} {(y0+y1)/2+bend:.1f} {x1:.1f} {y1:.1f}" fill="none" stroke="{col}" stroke-width="2.1"/>')
                for px, py in pts:
                    p.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.6" fill="{col}" stroke="#FFFFFF" stroke-width="1.3"/>')
        else:
            f0x, f0y = boxes[0][0] + 0.48 * tw, boxes[0][1] + 0.44 * th
            for sb, bnd in [(boxes[1], -20), (boxes[2], -28)]:
                for fy_frac in (0.34, 0.64):
                    sx, sy_p = sb[0] + 0.45 * tw, sb[1] + fy_frac * th
                    p.append(f'<path d="M {sx:.1f} {sy_p:.1f} Q {(sx+f0x)/2:.1f} {min(sy_p,f0y)+bnd:.1f} {f0x+9:.1f} {f0y:.1f}" fill="none" stroke="{INK}" stroke-width="1.5" stroke-opacity="0.86" marker-end="url(#mInk)"/>')
            p.append(f'<circle cx="{f0x:.1f}" cy="{f0y:.1f}" r="4.8" fill="{PLUM_6}" stroke="#FFFFFF" stroke-width="1.5"/>')

        mx_a = fx0 + 3 * (tw + gap) + 18
        draw_mini_attn(mx_a, sy, 98, mode)
        if idx == 0:
            p.append(f'<text x="{mx_a+49}" y="{sy-7}" font-size="10.2" fill="{INK_MUTE}" text-anchor="middle" class="serif italic">Attention A</text>')
        if idx < 2:
            p.append(f'<line x1="16" y1="{sy+104}" x2="906" y2="{sy+104}" stroke="{RULE_FAINT}" stroke-width="0.9"/>')

    p.append("</svg>")
    return render_svg_to_pdf("fig_02_multiview_modes", W, H, "\n".join(p))


# ==============================================================================
# FIG 3 (Sec 4.1): PURE VISUAL VGGT + NSA TENSOR ARCHITECTURE (ZERO PROSE BULLETS!)
# ==============================================================================
def build_fig_03_arch_overview() -> Path:
    uris = [img_to_data_uri(p, size=(120, 82)) for p in TUM_FRAMES]
    W, H = 920, 382
    p = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">', svg_defs()]
    p.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>')

    # ---- STAGE 1: REAL MULTI-VIEW INPUT + DINOv2 PATCH TOKENS (VGGT Fig.2 visual grammar!) ----
    p.append(f'<text x="48" y="22" font-size="11.0" font-weight="600" fill="{INK}" text-anchor="middle">N Views</text>')
    for i in range(3):
        iy = 44 + i * 96
        p.append(f'<image href="{uris[i]}" x="14" y="{iy}" width="68" height="48" preserveAspectRatio="xMidYMid slice"/>')
        # Overlay subtle 3x4 patch grid lines just like VGGT Fig. 2!
        for gx_i in range(1, 4):
            p.append(f'<line x1="{14+gx_i*17}" y1="{iy}" x2="{14+gx_i*17}" y2="{iy+48}" stroke="#FFFFFF" stroke-width="0.7" stroke-opacity="0.8"/>')
        for gy_i in range(1, 3):
            p.append(f'<line x1="14" y1="{iy+gy_i*16}" x2="82" y2="{iy+gy_i*16}" stroke="#FFFFFF" stroke-width="0.7" stroke-opacity="0.8"/>')
        p.append(f'<rect x="14" y="{iy}" width="68" height="48" fill="none" stroke="{INK_SUB}" stroke-width="0.8"/>')
        p.append(f'<path d="M 86 {iy+24} L 106 {iy+24}" stroke="{INK_SUB}" stroke-width="1.1" marker-end="url(#mSub)"/>')

        # Encoded token strip [Cam | Reg | Patches]
        tx = 112
        tok_cols = [INK if i == 0 else PLUM_6, PLUM_2, SLATE_LIGHT if i != 1 else PLUM_3, SLATE_SOFT if i != 1 else PLUM_1]
        for k, tc in enumerate(tok_cols):
            p.append(f'<rect x="{tx}" y="{iy+2+k*11}" width="12" height="9.5" fill="{tc}" stroke="{INK_SUB}" stroke-width="0.45"/>')

    p.append(f'<text x="95" y="130" font-size="9.0" fill="{INK_MUTE}" text-anchor="middle" class="serif italic">DINOv2</text>')
    p.append(f'<text x="118" y="316" font-size="9.2" fill="{INK_SUB}" text-anchor="middle" class="num">L = N·1041</text>')
    p.append(f'<text x="118" y="330" font-size="8.6" fill="{INK_MUTE}" text-anchor="middle" class="serif italic">+ 2D RoPE</text>')

    # Arrow from token strips -> 24-layer Backbone Stack (clean clearance above L9)
    p.append(f'<path d="M 130 116 L 154 116" stroke="{INK}" stroke-width="1.2" marker-end="url(#mInk)"/>')

    # ---- STAGE 2: 24-LAYER SPECTRAL ALTERNATING STACK (VISUAL 24-BAR TOWER!) ----
    sx0 = 160
    p.append(f'<text x="{sx0+44}" y="22" font-size="11.0" font-weight="600" fill="{INK}" text-anchor="middle">24L Aggregator</text>')
    p.append(f'<rect x="{sx0}" y="34" width="88" height="296" rx="1.5" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.9" stroke-dasharray="3 2"/>')

    # Draw all 24 layers as crisp visual bars: Left half = Frozen Frame Attn, Right half = Spectral Global Attn!
    p.append(f'<text x="{sx0+22}" y="48" font-size="8.2" fill="{INK_MUTE}" text-anchor="middle">Frame</text>')
    p.append(f'<text x="{sx0+65}" y="48" font-size="8.2" fill="{INK_SUB}" text-anchor="middle">Global</text>')
    for l in range(24):
        ly = 55 + l * 11.2
        is_hi = (10 <= l <= 16)
        is_19 = (l == 19)
        g_col = PLUM_6 if is_19 else (PLUM_4 if is_hi else SLATE_MID)
        # Frame Attn (frozen stone)
        p.append(f'<rect x="{sx0+6}" y="{ly:.1f}" width="32" height="8.5" fill="{STONE}" stroke="#C8C2C5" stroke-width="0.4"/>')
        # Global Attn (spectral color coded!)
        p.append(f'<rect x="{sx0+44}" y="{ly:.1f}" width="38" height="8.5" fill="{g_col}"/>')
        if l in (0, 9, 10, 16, 19, 23):
            p.append(f'<text x="{sx0-4}" y="{ly+7.0:.1f}" font-size="7.8" fill="{g_col}" text-anchor="end" class="num">L{l}</text>')

    # Legend dots under tower
    p.append(f'<rect x="{sx0+2}" y="340" width="8" height="8" fill="{SLATE_MID}"/>')
    p.append(f'<text x="{sx0+14}" y="348" font-size="8.8" fill="{SLATE_DARK}">16L Bi-Delta</text>')
    p.append(f'<rect x="{sx0+2}" y="355" width="8" height="8" fill="{PLUM_4}"/>')
    p.append(f'<text x="{sx0+14}" y="363" font-size="8.8" fill="{PLUM_4}">8L Sparse (+L19)</text>')

    # ---- VISUAL ZOOM BEAMS FROM 24L STACK -> TOP (BI-DELTA MATRIX SHAPE) & BOTTOM (NSA 3-WAY SPARSE) ----
    # Slate zoom polygon from L00-09 -> Top Branch A box
    p.append(f'<polygon points="{sx0+84},55 294,30 294,178 {sx0+84},164" fill="url(#beamSlate)"/>')
    p.append(f'<line x1="{sx0+84}" y1="108" x2="294" y2="104" stroke="{SLATE_DARK}" stroke-width="1.2" marker-end="url(#mSlate)"/>')
    # Plum zoom polygon from L10-16 -> Bottom Branch B box
    p.append(f'<polygon points="{sx0+84},168 294,204 294,358 {sx0+84},244" fill="url(#beamPlum)"/>')
    p.append(f'<line x1="{sx0+84}" y1="205" x2="294" y2="276" stroke="{PLUM_4}" stroke-width="1.25" marker-end="url(#mPlum)"/>')
    p.append(f'<path d="M {sx0+84} 272 C {sx0+104} 272, 270 298, 294 298" fill="none" stroke="{PLUM_6}" stroke-width="1.15" stroke-dasharray="3 1.5" marker-end="url(#mPlumDeep)"/>')

    # ==== TOP ZOOM: BI-DELTA VISUAL MATRIX MULTIPLICATION FLOW (ZERO SENTENCES!) ====
    bx, by, bw, bh = 300, 26, 474, 152
    p.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="1.5" fill="#FFFFFF" stroke="{SLATE_DARK}" stroke-width="1.0"/>')
    p.append(f'<rect x="{bx}" y="{by}" width="4" height="{bh}" fill="{SLATE_DARK}"/>')
    p.append(f'<text x="{bx+14}" y="{by+19}" font-size="11.2" font-weight="600" fill="{SLATE_DARK}" class="serif">Bi-Delta (16 Low-Rank Layers) · O(L·D{sub("f")}{sup("2")})</text>')

    # Visual Matrix Shapes!
    # 1) Phi(K)^T [256 x L] (wide horizontal slate bar)
    p.append(f'<rect x="{bx+18}" y="{by+44}" width="64" height="22" fill="{SLATE_SOFT}" stroke="{SLATE_DARK}" stroke-width="0.9"/>')
    p.append(f'<text x="{bx+50}" y="{by+59}" font-size="9.4" fill="{SLATE_DARK}" text-anchor="middle" class="serif italic">Φ(K){sup("⊤")}</text>')
    p.append(f'<text x="{bx+50}" y="{by+39}" font-size="8.0" fill="{INK_MUTE}" text-anchor="middle" class="num">256 × L</text>')

    # 2) diag(beta) Phi(K) [L x 256] (tall narrow bar) -> Gram G [256x256]
    p.append(f'<text x="{bx+91}" y="{by+59}" font-size="11" fill="{INK_SUB}" text-anchor="middle">×</text>')
    p.append(f'<rect x="{bx+100}" y="{by+32}" width="22" height="46" fill="{SLATE_SOFT}" stroke="{SLATE_DARK}" stroke-width="0.9"/>')
    p.append(f'<text x="{bx+111}" y="{by+59}" font-size="8.8" fill="{SLATE_DARK}" text-anchor="middle" class="serif italic">Φ(K)</text>')
    p.append(f'<text x="{bx+111}" y="{by+88}" font-size="8.0" fill="{INK_MUTE}" text-anchor="middle" class="num">L × 256</text>')

    # 3) V_c [L x 64] below for RHS M_v
    p.append(f'<rect x="{bx+18}" y="{by+104}" width="64" height="20" fill="#FFFFFF" stroke="{SLATE_MID}" stroke-width="0.9"/>')
    p.append(f'<text x="{bx+50}" y="{by+118}" font-size="9.2" fill="{INK}" text-anchor="middle" class="serif italic">V{sub("c")} = V − v̄{sub("β")}</text>')
    p.append(f'<text x="{bx+50}" y="{by+136}" font-size="8.0" fill="{INK_MUTE}" text-anchor="middle">Kriging Center</text>')

    # Arrows -> Tiny 256x256 Cholesky Square!
    p.append(f'<path d="M {bx+126} {by+55} L {bx+158} {by+55}" stroke="{SLATE_DARK}" stroke-width="1.15" marker-end="url(#mSlate)"/>')
    p.append(f'<path d="M {bx+86} {by+114} L {bx+181} {by+114} L {bx+181} {by+96}" fill="none" stroke="{SLATE_MID}" stroke-width="1.05" marker-end="url(#mSlate)"/>')

    # Cholesky SPD square [256x256] (highlighted!)
    p.append(f'<rect x="{bx+162}" y="{by+36}" width="46" height="46" fill="{SLATE_DARK}"/>')
    # Diagonal ridge band inside SPD square
    p.append(f'<line x1="{bx+165}" y1="{by+39}" x2="{bx+205}" y2="{by+79}" stroke="#FFFFFF" stroke-width="2.2" stroke-opacity="0.75"/>')
    p.append(f'<text x="{bx+185}" y="{by+62}" font-size="9.2" font-weight="600" fill="#FFFFFF" text-anchor="middle">(G+Λ){sup("−1")}</text>')
    p.append(f'<text x="{bx+185}" y="{by+31}" font-size="8.2" font-weight="600" fill="{SLATE_DARK}" text-anchor="middle">Cholesky</text>')
    p.append(f'<text x="{bx+185}" y="{by+93}" font-size="8.0" fill="{INK_MUTE}" text-anchor="middle" class="num">256×256</text>')

    # -> Optimal Memory S* [256 x 64]
    p.append(f'<path d="M {bx+212} {by+59} L {bx+238} {by+59}" stroke="{SLATE_DARK}" stroke-width="1.15" marker-end="url(#mSlate)"/>')
    p.append(f'<rect x="{bx+242}" y="{by+38}" width="28" height="44" fill="{PLUM_2}" stroke="{PLUM_5}" stroke-width="0.95"/>')
    p.append(f'<text x="{bx+256}" y="{by+63}" font-size="10.2" font-weight="600" fill="{PLUM_6}" text-anchor="middle" class="serif italic">S*</text>')
    p.append(f'<text x="{bx+256}" y="{by+93}" font-size="7.8" fill="{INK_MUTE}" text-anchor="middle" class="num">256×64</text>')

    # Multiply with Phi(Q) [L x 256]
    p.append(f'<text x="{bx+280}" y="{by+63}" font-size="11" fill="{INK_SUB}" text-anchor="middle">×</text>')
    p.append(f'<rect x="{bx+290}" y="{by+32}" width="24" height="58" fill="{SLATE_SOFT}" stroke="{SLATE_DARK}" stroke-width="0.9"/>')
    p.append(f'<text x="{bx+302}" y="{by+64}" font-size="8.8" fill="{SLATE_DARK}" text-anchor="middle" class="serif italic">Φ(Q)</text>')
    p.append(f'<text x="{bx+302}" y="{by+101}" font-size="7.8" fill="{INK_MUTE}" text-anchor="middle" class="num">L×256</text>')

    # + gamma v_bar -> Gated Readout (No RMSNorm!)
    p.append(f'<path d="M {bx+318} {by+61} L {bx+344} {by+61}" stroke="{INK}" stroke-width="1.15" marker-end="url(#mInk)"/>')
    p.append(f'<circle cx="{bx+354}" cy="{by+61}" r="8" fill="#FFFFFF" stroke="{INK}" stroke-width="1.0"/>')
    p.append(f'<text x="{bx+354}" y="{by+64.5}" font-size="11" fill="{INK}" text-anchor="middle">+</text>')
    p.append(f'<path d="M {bx+354} {by+110} L {bx+354} {by+73}" stroke="{SLATE_MID}" stroke-width="1.0" marker-end="url(#mSlate)"/>')
    p.append(f'<text x="{bx+354}" y="{by+122}" font-size="9.0" fill="{SLATE_DARK}" text-anchor="middle" class="serif italic">γ{sub("h")} v̄{sub("β")}</text>')

    p.append(f'<path d="M {bx+364} {by+61} L {bx+386} {by+61}" stroke="{INK}" stroke-width="1.15" marker-end="url(#mInk)"/>')
    p.append(f'<rect x="{bx+390}" y="{by+42}" width="72" height="38" rx="1.5" fill="#FFFFFF" stroke="{INK}" stroke-width="0.95"/>')
    p.append(f'<text x="{bx+426}" y="{by+59}" font-size="9.4" font-weight="600" fill="{INK}" text-anchor="middle">Gate Out</text>')
    p.append(f'<text x="{bx+426}" y="{by+72}" font-size="8.0" fill="{PLUM_4}" text-anchor="middle" class="serif italic">No RMSNorm</text>')

    # ==== BOTTOM ZOOM: NSA-STYLE 3-WAY 2D-HILBERT BLOCK-SPARSE VISUAL SCHEMATIC (ZERO SENTENCES!) ====
    by2 = 200
    bh2 = 160
    p.append(f'<rect x="{bx}" y="{by2}" width="{bw}" height="{bh2}" rx="1.5" fill="#FFFFFF" stroke="{PLUM_4}" stroke-width="1.0"/>')
    p.append(f'<rect x="{bx}" y="{by2}" width="4" height="{bh2}" fill="{PLUM_4}"/>')
    p.append(f'<text x="{bx+14}" y="{by2+19}" font-size="11.2" font-weight="600" fill="{PLUM_4}" class="serif">2D-Hilbert Block-Sparse (8 High-Rank / Anchor Layers) · O(L·K)</text>')

    # Top KV sequence bar split into Hilbert 64-tok blocks (NSA Fig.2 exact visual motif!)
    kv_x, kv_y = bx + 18, by2 + 30
    for bi in range(16):
        is_anc = (bi == 0)
        is_sel = bi in (2, 5, 9, 13)
        fc = INK if is_anc else (PLUM_5 if is_sel else PLUM_1)
        p.append(f'<rect x="{kv_x+bi*22}" y="{kv_y}" width="20" height="14" fill="{fc}" stroke="{PLUM_5 if not is_anc else INK}" stroke-width="0.5"/>')
    p.append(f'<text x="{kv_x+360}" y="{kv_y+11}" font-size="9.0" fill="{INK_SUB}" class="serif italic">K, V (Hilbert)</text>')

    # Three crisp NSA parallel paths branching down from KV strip!
    # Path 1: Always-on 5 Anchors
    p1x = bx + 18
    p.append(f'<line x1="{kv_x+10}" y1="{kv_y+14}" x2="{p1x+46}" y2="{by2+68}" stroke="{INK}" stroke-width="1.0" marker-end="url(#mInk)"/>')
    p.append(f'<rect x="{p1x}" y="{by2+72}" width="92" height="44" rx="1.5" fill="#FFFFFF" stroke="{INK}" stroke-width="0.9"/>')
    p.append(f'<text x="{p1x+46}" y="{by2+89}" font-size="9.4" font-weight="600" fill="{INK}" text-anchor="middle">5 Anchors</text>')
    for k in range(5):
        p.append(f'<rect x="{p1x+14+k*13}" y="{by2+96}" width="10" height="12" fill="{INK if k==0 else PLUM_3}"/>')

    # Path 2: Box-Envelope Router -> Top-K Exact Blocks (K=528/400)
    p2x = bx + 126
    p.append(f'<line x1="{kv_x+142}" y1="{kv_y+14}" x2="{p2x+74}" y2="{by2+68}" stroke="{PLUM_4}" stroke-width="1.15" marker-end="url(#mPlum)"/>')
    p.append(f'<rect x="{p2x}" y="{by2+72}" width="148" height="44" rx="1.5" fill="{BLUSH}" stroke="{PLUM_4}" stroke-width="1.0"/>')
    p.append(f'<text x="{p2x+74}" y="{by2+88}" font-size="9.4" font-weight="600" fill="{PLUM_6}" text-anchor="middle">Top-K Exact (16-Head)</text>')
    # Mini selected blocks inside
    for k in range(7):
        p.append(f'<rect x="{p2x+18+k*16}" y="{by2+95}" width="12" height="13" fill="{PLUM_5 if k in (0,2,4,5) else "#FFFFFF"}" stroke="{PLUM_4}" stroke-width="0.7"/>')

    # Path 3: Compressed Tail (+log2|b|)
    p3x = bx + 290
    p.append(f'<line x1="{kv_x+274}" y1="{kv_y+14}" x2="{p3x+58}" y2="{by2+68}" stroke="{PLUM_3}" stroke-width="1.05" marker-end="url(#mPlum)"/>')
    p.append(f'<rect x="{p3x}" y="{by2+72}" width="116" height="44" rx="1.5" fill="#FFFFFF" stroke="{PLUM_3}" stroke-width="0.9"/>')
    p.append(f'<text x="{p3x+58}" y="{by2+88}" font-size="9.4" font-weight="600" fill="{INK_SUB}" text-anchor="middle">Compressed Tail</text>')
    for k in range(5):
        p.append(f'<rect x="{p3x+16+k*17}" y="{by2+96}" width="13" height="11" fill="{PLUM_1}" stroke="{PLUM_3}" stroke-width="0.6"/>')

    # Merge all 3 paths into Unified Softmax FA2!
    for mx in (p1x + 46, p2x + 74, p3x + 58):
        p.append(f'<path d="M {mx} {by2+116} L {mx} {by2+127} L {bx+230} {by2+127}" fill="none" stroke="{PLUM_4}" stroke-width="1.0"/>')
    p.append(f'<rect x="{bx+138}" y="{by2+130}" width="184" height="22" rx="1.5" fill="{PLUM_6}"/>')
    p.append(f'<text x="{bx+230}" y="{by2+144.5}" font-size="9.5" font-weight="600" fill="#FFFFFF" text-anchor="middle">Unified Softmax · Triton FA2</text>')
    p.append(f'<text x="{bx+438}" y="{by2+96}" font-size="8.6" fill="{PLUM_4}" text-anchor="middle" class="serif italic">+log{sub("2")}|b|</text>')

    # ---- STAGE 3: FROZEN PREDICTION HEADS WITH REAL VISUAL ICONS (VGGT Fig.2 style!) ----
    hx0 = 804
    p.append(f'<path d="M {bx+bw} 102 C 790 102, 788 148, {hx0-4} 148" fill="none" stroke="{SLATE_DARK}" stroke-width="1.2" marker-end="url(#mSlate)"/>')
    p.append(f'<path d="M {bx+bw} 280 C 790 280, 788 232, {hx0-4} 232" fill="none" stroke="{PLUM_4}" stroke-width="1.2" marker-end="url(#mPlum)"/>')

    # Camera Head + 3D Frustum wireframe icon
    p.append(f'<rect x="{hx0}" y="94" width="102" height="92" rx="1.5" fill="#FFFFFF" stroke="{INK}" stroke-width="0.9"/>')
    p.append(f'<text x="{hx0+51}" y="112" font-size="10.0" font-weight="600" fill="{INK}" text-anchor="middle">Camera Head</text>')
    # Two crisp 3D camera frustum icons
    for fx, fc in [(hx0 + 20, PLUM_4), (hx0 + 58, PLUM_6)]:
        p.append(f'<polygon points="{fx},152 {fx+24},136 {fx+24},168" fill="{BLUSH}" stroke="{fc}" stroke-width="1.15"/>')
        p.append(f'<rect x="{fx+24}" y="{136}" width="7" height="32" fill="none" stroke="{fc}" stroke-width="1.1"/>')
        p.append(f'<circle cx="{fx}" cy="152" r="2.2" fill="{INK}"/>')
    p.append(f'<text x="{hx0+51}" y="179" font-size="8.6" fill="{INK_MUTE}" text-anchor="middle" class="serif italic">SE(3) Poses</text>')

    # DPT Head + Depth / 3D Point Cloud icon
    p.append(f'<rect x="{hx0}" y="198" width="102" height="100" rx="1.5" fill="#FFFFFF" stroke="{INK}" stroke-width="0.9"/>')
    p.append(f'<text x="{hx0+51}" y="216" font-size="10.0" font-weight="600" fill="{INK}" text-anchor="middle">DPT Head</text>')
    # Miniature depth gradient tile + 3D scatter point cloud icon
    p.append(f'<rect x="{hx0+14}" y="226" width="32" height="38" fill="url(#depthGrad)" stroke="{INK_SUB}" stroke-width="0.6"/>')
    rng = np.random.default_rng(7)
    for _ in range(28):
        px = hx0 + 58 + rng.uniform(0, 32)
        py = 228 + rng.uniform(0, 34)
        p.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.4" fill="{PLUM_5 if rng.random()>0.4 else SLATE_DARK}"/>')
    p.append(f'<text x="{hx0+51}" y="281" font-size="8.6" fill="{INK_MUTE}" text-anchor="middle" class="serif italic">Depth &amp; 3D Pts</text>')
    p.append(f'<text x="{hx0+51}" y="324" font-size="10.4" font-weight="600" fill="{PLUM_4}" text-anchor="middle" class="num">1,000 Views</text>')
    p.append(f'<text x="{hx0+51}" y="340" font-size="10.2" font-weight="600" fill="{PLUM_6}" text-anchor="middle" class="num">13.7×–14.5×</text>')

    p.append("</svg>")
    return render_svg_to_pdf("fig_03_arch_overview", W, H, "\n".join(p))


# ==============================================================================
# FIG 4 (Sec 4.2): BI-DELTA VISUAL MECHANISM — VECTOR/SPECTRUM WHITENING + COMPUTE GRAPHS
# (ZERO prose bullets — pure geometric & graph schematics!)
# ==============================================================================
def build_fig_04_bidelta_theory() -> Path:
    W, H = 920, 346
    p = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">', svg_defs()]
    p.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>')

    # ==== LEFT (a): VISUAL KEY COLLISION vs INVERSE-GRAM WHITENING (VECTORS + EIGEN-SPECTRUM!) ====
    p.append(f'<text x="16" y="23" font-size="12.8" font-weight="600" fill="{INK}" class="serif">(a) Hebbian 键碰撞 vs. 逆 Gram 谱白化</text>')

    # Top sub-diagram: Additive Hebbian Collision
    ax, ay = 18, 42
    p.append(f'<text x="{ax}" y="{ay+12}" font-size="10.4" font-weight="600" fill="{INK_SUB}">加性线性 S{sub("add")} = Σ Φ(K)V{sup("⊤")}</text>')
    # Polar vector fan: 7 dense overlapping wall rays crushing 1 tiny corner ray!
    ox, oy = ax + 88, ay + 114
    p.append(f'<line x1="{ox-68}" y1="{oy}" x2="{ox+84}" y2="{oy}" stroke="{RULE}" stroke-width="0.7"/>')
    p.append(f'<line x1="{ox}" y1="{oy-80}" x2="{ox}" y2="{oy+16}" stroke="{RULE}" stroke-width="0.7"/>')
    for ang_deg in (-12, -8, -4, 0, 4, 8, 12):
        rad = math.radians(ang_deg + 24)
        ex, ey = ox + 78 * math.cos(rad), oy - 78 * math.sin(rad)
        p.append(f'<line x1="{ox}" y1="{oy}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="#B0A8AC" stroke-width="1.6" stroke-opacity="0.72"/>')
    # Giant resultant dominated vector M * u_bg
    p.append(f'<line x1="{ox}" y1="{oy}" x2="{ox+78:.1f}" y2="{oy-35:.1f}" stroke="{INK}" stroke-width="2.6" marker-end="url(#mInk)"/>')
    p.append(f'<text x="{ox+82:.1f}" y="{oy-38:.1f}" font-size="9.6" font-weight="600" fill="{INK}" class="serif italic">M·u{sub("bg")}</text>')
    # Tiny crushed rare corner vector!
    p.append(f'<line x1="{ox}" y1="{oy}" x2="{ox-16:.1f}" y2="{oy-24:.1f}" stroke="{PLUM_3}" stroke-width="1.3" stroke-dasharray="2 1.5" marker-end="url(#mPlum)"/>')
    p.append(f'<text x="{ox-24:.1f}" y="{oy-28:.1f}" font-size="9.0" fill="{PLUM_3}" text-anchor="end" class="serif italic">u{sub("corner")}</text>')

    # Mini singular value spectrum bar chart on right of top sub-diagram (1 massive wall spike!)
    sx = ax + 242
    p.append(f'<text x="{sx}" y="{ay+30}" font-size="9.0" fill="{INK_MUTE}" class="serif italic">奇异值谱 σ{sub("i")}</text>')
    p.append(f'<line x1="{sx}" y1="{oy}" x2="{sx+118}" y2="{oy}" stroke="{INK_SUB}" stroke-width="0.8"/>')
    for bi, bh_v in enumerate([68, 9, 6, 4, 3, 2.5]):
        p.append(f'<rect x="{sx+8+bi*18}" y="{oy-bh_v}" width="11" height="{bh_v}" fill="{INK if bi==0 else "#CFC9CC"}"/>')
    p.append(f'<text x="{sx+13}" y="{oy-72}" font-size="8.4" fill="{INK}" text-anchor="middle" class="serif italic">Wall</text>')

    p.append(f'<line x1="18" y1="184" x2="394" y2="184" stroke="{RULE_FAINT}" stroke-width="0.9"/>')

    # Bottom sub-diagram: Bi-Delta Whitened (G + Lambda)^{-1}
    ay2 = 198
    p.append(f'<text x="{ax}" y="{ay2+12}" font-size="10.4" font-weight="600" fill="{PLUM_4}">闭式白化 S* = (G+Λ){sup("−1")} M{sub("v")}</text>')
    oy2 = ay2 + 114
    p.append(f'<line x1="{ox-68}" y1="{oy2}" x2="{ox+84}" y2="{oy2}" stroke="{RULE}" stroke-width="0.7"/>')
    p.append(f'<line x1="{ox}" y1="{oy2-80}" x2="{ox}" y2="{oy2+16}" stroke="{RULE}" stroke-width="0.7"/>')
    # Unit whitened circle!
    p.append(f'<circle cx="{ox}" cy="{oy2}" r="56" fill="none" stroke="{PLUM_2}" stroke-width="0.9" stroke-dasharray="3 2"/>')
    # Equalized background vector (rescaled by 1/M) & tall crisp landmark corner vectors!
    p.append(f'<line x1="{ox}" y1="{oy2}" x2="{ox+50:.1f}" y2="{oy2-22:.1f}" stroke="{SLATE_MID}" stroke-width="1.8" marker-end="url(#mSlate)"/>')
    p.append(f'<text x="{ox+56:.1f}" y="{oy2-22:.1f}" font-size="9.4" fill="{SLATE_DARK}" class="serif italic">u{sub("bg")} / M</text>')
    for ang, col, lbl in [(116, PLUM_4, f'u{sub("c1")}'), (64, PLUM_6, f'u{sub("c2")}')]:
        rad = math.radians(ang)
        ex, ey = ox + 55 * math.cos(rad), oy2 - 55 * math.sin(rad)
        p.append(f'<line x1="{ox}" y1="{oy2}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="{col}" stroke-width="2.2" marker-end="url(#mPlum)"/>')
        p.append(f'<text x="{ex+(8 if ang<90 else -8):.1f}" y="{ey-6:.1f}" font-size="9.6" font-weight="600" fill="{col}" text-anchor="middle" class="serif italic">{lbl}</text>')

    # Balanced flat whitened spectrum bar chart!
    p.append(f'<text x="{sx}" y="{ay2+30}" font-size="9.0" fill="{PLUM_4}" class="serif italic">白化有效增益</text>')
    p.append(f'<line x1="{sx}" y1="{oy2}" x2="{sx+118}" y2="{oy2}" stroke="{INK_SUB}" stroke-width="0.8"/>')
    for bi, bh_v in enumerate([44, 42, 41, 39, 36, 33]):
        p.append(f'<rect x="{sx+8+bi*18}" y="{oy2-bh_v}" width="11" height="{bh_v}" fill="{SLATE_MID if bi==0 else PLUM_4}"/>')
    p.append(f'<text x="{sx+62}" y="{oy2-52}" font-size="8.6" font-weight="600" fill="{PLUM_6}" text-anchor="middle">1 / (M/L + λ)</text>')

    # ==== RIGHT (b): VISUAL COMPUTATION GRAPHS — CAUSAL DELTANET vs MESANET vs OUR BI-DELTA ====
    rx = 428
    p.append(f'<text x="{rx}" y="23" font-size="12.8" font-weight="600" fill="{INK}" class="serif">(b) 计算图对比：因果递归 vs. 无序单步闭式解</text>')

    # Row 1: Causal DeltaNet (Serial 1D chain S_1 -> S_2 -> S_3 -> S_t)
    r1y = 44
    p.append(f'<line x1="{rx}" y1="{r1y}" x2="{rx}" y2="{r1y+74}" stroke="{RULE}" stroke-width="2.0"/>')
    p.append(f'<text x="{rx+12}" y="{r1y+14}" font-size="10.8" font-weight="600" fill="{INK}">Causal DeltaNet / Gated DeltaNet</text>')
    p.append(f'<text x="{rx+472}" y="{r1y+14}" font-size="9.0" fill="{INK_MUTE}" text-anchor="end" class="serif italic">Serial 1D SGD</text>')
    for k, lbl in enumerate(["S₁", "S₂", "S₃", "Sₜ"]):
        nx = rx + 26 + k * 78
        p.append(f'<rect x="{nx}" y="{r1y+32}" width="38" height="24" rx="1.5" fill="#FFFFFF" stroke="{INK_SUB}" stroke-width="0.9"/>')
        p.append(f'<text x="{nx+19}" y="{r1y+48}" font-size="10.0" fill="{INK}" text-anchor="middle" class="serif italic">{lbl}</text>')
        if k < 3:
            p.append(f'<path d="M {nx+38} {r1y+44} L {nx+74} {r1y+44}" stroke="{INK_SUB}" stroke-width="1.1" marker-end="url(#mSub)"/>')
        # Input arrow from below
        p.append(f'<line x1="{nx+19}" y1="{r1y+68}" x2="{nx+19}" y2="{r1y+58}" stroke="{INK_MUTE}" stroke-width="0.9" marker-end="url(#mSub)"/>')
    p.append(f'<text x="{rx+348}" y="{r1y+48}" font-size="9.5" fill="{INK_SUB}" class="serif italic">Order-dependent</text>')

    # Row 2: Causal MesaNet (Prefix CG loops + 1D ShortConv + RMSNorm)
    r2y = 132
    p.append(f'<line x1="{rx}" y1="{r2y}" x2="{rx}" y2="{r2y+82}" stroke="{RULE}" stroke-width="2.0"/>')
    p.append(f'<text x="{rx+12}" y="{r2y+14}" font-size="10.8" font-weight="600" fill="{INK}">Causal MesaNet (ICLR 2026)</text>')
    p.append(f'<text x="{rx+472}" y="{r2y+14}" font-size="9.0" fill="{INK_MUTE}" text-anchor="end" class="serif italic">Prefix CG Loop</text>')
    for k, lbl in enumerate(["H₁", "H₂", "Hₜ"]):
        nx = rx + 26 + k * 96
        p.append(f'<rect x="{nx}" y="{r2y+36}" width="44" height="24" rx="1.5" fill="{STONE}" stroke="{INK_SUB}" stroke-width="0.9"/>')
        p.append(f'<text x="{nx+22}" y="{r2y+52}" font-size="10.0" fill="{INK}" text-anchor="middle" class="serif italic">{lbl}</text>')
        # Self-loop CG iteration arrow above each prefix state!
        p.append(f'<path d="M {nx+12} {r2y+36} C {nx+6} {r2y+20}, {nx+38} {r2y+20}, {nx+32} {r2y+34}" fill="none" stroke="{INK_SUB}" stroke-width="0.95" marker-end="url(#mSub)"/>')
        p.append(f'<text x="{nx+22}" y="{r2y+23}" font-size="7.6" fill="{INK_MUTE}" text-anchor="middle">CG ×k</text>')
        if k < 2:
            p.append(f'<path d="M {nx+44} {r2y+48} L {nx+92} {r2y+48}" stroke="{INK_SUB}" stroke-width="1.1" marker-end="url(#mSub)"/>')
    p.append(f'<rect x="{rx+316}" y="{r2y+36}" width="72" height="24" rx="1.5" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.9"/>')
    p.append(f'<text x="{rx+352}" y="{r2y+52}" font-size="9.2" fill="{INK_SUB}" text-anchor="middle">RMSNorm</text>')
    p.append(f'<path d="M {rx+262} {r2y+48} L {rx+312} {r2y+48}" stroke="{INK_SUB}" stroke-width="1.0" marker-end="url(#mSub)"/>')
    p.append(f'<text x="{rx+398}" y="{r2y+52}" font-size="9.0" fill="{INK_MUTE}" class="serif italic">+1D Conv</text>')

    # Row 3: OURS Bi-Delta (Unordered Parallel Set -> ONE Cholesky S* -> Kriging Readout!)
    r3y = 228
    p.append(f'<rect x="{rx}" y="{r3y}" width="478" height="106" rx="1.5" fill="#FFFFFF" stroke="{PLUM_4}" stroke-width="1.1"/>')
    p.append(f'<rect x="{rx}" y="{r3y}" width="4" height="106" fill="{PLUM_4}"/>')
    p.append(f'<text x="{rx+14}" y="{r3y+19}" font-size="11.2" font-weight="600" fill="{PLUM_6}">Bi-Delta (Ours · Unordered 3D Set)</text>')
    p.append(f'<text x="{rx+468}" y="{r3y+19}" font-size="9.2" font-weight="600" fill="{PLUM_4}" text-anchor="end" class="serif italic">Permutation-Invariant</text>')

    # Unordered parallel view token squares fanning simultaneously into ONE Cholesky SPD block!
    for k in range(4):
        vy = r3y + 32 + k * 16
        p.append(f'<rect x="{rx+18}" y="{vy}" width="32" height="12" fill="{BLUSH}" stroke="{PLUM_4}" stroke-width="0.75"/>')
        p.append(f'<text x="{rx+34}" y="{vy+9.2}" font-size="8.2" fill="{PLUM_6}" text-anchor="middle" class="num">V{k if k<3 else "N"}</text>')
        p.append(f'<path d="M {rx+50} {vy+6} C {rx+84} {vy+6}, {rx+92} {r3y+62}, {rx+124} {r3y+62}" fill="none" stroke="{PLUM_4}" stroke-width="1.05"/>')

    # Single shared Cholesky block
    p.append(f'<rect x="{rx+128}" y="{r3y+36}" width="112" height="52" rx="1.5" fill="{PLUM_6}"/>')
    p.append(f'<text x="{rx+184}" y="{r3y+57}" font-size="10.2" font-weight="600" fill="#FFFFFF" text-anchor="middle">1-Step Cholesky</text>')
    p.append(f'<text x="{rx+184}" y="{r3y+76}" font-size="9.4" fill="{PLUM_1}" text-anchor="middle" class="serif italic">S* = (G+Λ){sup("−1")}M{sub("v")}</text>')

    # Arrow -> Kriging Readout (No RMSNorm)
    p.append(f'<path d="M {rx+240} {r3y+62} L {rx+274} {r3y+62}" stroke="{PLUM_4}" stroke-width="1.3" marker-end="url(#mPlum)"/>')
    p.append(f'<rect x="{rx+278}" y="{r3y+36}" width="112" height="52" rx="1.5" fill="{BLUSH}" stroke="{PLUM_4}" stroke-width="1.0"/>')
    p.append(f'<text x="{rx+334}" y="{r3y+57}" font-size="10.0" font-weight="600" fill="{PLUM_6}" text-anchor="middle">Kriging Readout</text>')
    p.append(f'<text x="{rx+334}" y="{r3y+75}" font-size="9.2" fill="{PLUM_4}" text-anchor="middle" class="serif italic">γ v̄{sub("β")} + Φ(Q)S*</text>')

    # Compact metric badge on right (zero prose!)
    p.append(f'<text x="{rx+434}" y="{r3y+56}" font-size="10.4" font-weight="600" fill="{PLUM_4}" text-anchor="middle" class="num">−7.72×</text>')
    p.append(f'<text x="{rx+434}" y="{r3y+72}" font-size="8.6" fill="{INK_SUB}" text-anchor="middle">Rel-MSE</text>')
    p.append(f'<text x="{rx+434}" y="{r3y+88}" font-size="8.2" fill="{INK_MUTE}" text-anchor="middle" class="serif italic">0 CG · 0 Norm</text>')

    p.append("</svg>")
    return render_svg_to_pdf("fig_04_bidelta_theory", W, H, "\n".join(p))


# ==============================================================================
# FIG 5 (Sec 4.3/4.5): 1:1 DEEPSEEK NSA FIG.2 (MASKS) + FIG.3 (SRAM/HBM KERNEL)
# (Pure visual hardware + sparse mask schematic — ZERO sentences!)
# ==============================================================================
def build_fig_05_sparse_triton() -> Path:
    W, H = 920, 358
    p = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">', svg_defs()]
    p.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>')

    # ==== LEFT (a): 2D HILBERT + BOX-ENVELOPE + NSA FIG.2 THREE ATTENTION MASKS ====
    p.append(f'<text x="16" y="23" font-size="12.6" font-weight="600" fill="{INK}" class="serif">(a) 2D Hilbert 分块、包围盒路由与稀疏掩码</text>')

    # Mini 8x8 2D Hilbert fractal (top-left)
    gx, gy, cell = 18, 42, 16.0
    for d in range(64):
        hx, hy = hilbert_d2xy(8, d)
        fill = BLUSH if (d // 16) in (1, 2) else "#FFFFFF"
        p.append(f'<rect x="{gx+hx*cell:.1f}" y="{gy+hy*cell:.1f}" width="{cell-0.7:.1f}" height="{cell-0.7:.1f}" fill="{fill}" stroke="{RULE_FAINT}" stroke-width="0.55"/>')
    h_pts = " ".join(f"{gx+(hilbert_d2xy(8,d)[0]+0.5)*cell:.1f},{gy+(hilbert_d2xy(8,d)[1]+0.5)*cell:.1f}" for d in range(64))
    p.append(f'<polyline points="{h_pts}" fill="none" stroke="{PLUM_4}" stroke-width="1.35" stroke-linejoin="round"/>')
    p.append(f'<text x="{gx+4*cell:.1f}" y="{gy+8*cell+15:.1f}" font-size="9.4" font-weight="600" fill="{INK}" text-anchor="middle">2D Hilbert (64-tok)</text>')

    # Box-Envelope coordinate plot (bottom-left)
    bx0, by0, bw, bh = 18, 204, 128, 114
    p.append(f'<line x1="{bx0}" y1="{by0+bh/2}" x2="{bx0+bw}" y2="{by0+bh/2}" stroke="{RULE}" stroke-width="0.7"/>')
    p.append(f'<line x1="{bx0+bw/2}" y1="{by0}" x2="{bx0+bw/2}" y2="{by0+bh}" stroke="{RULE}" stroke-width="0.7"/>')
    p.append(f'<rect x="{bx0+22}" y="{by0+18}" width="84" height="78" fill="{BLUSH}" fill-opacity="0.75" stroke="{PLUM_4}" stroke-width="1.2" stroke-dasharray="3 2"/>')
    for kx, ky in [(30, 28), (98, 26), (94, 86), (34, 84), (48, 42), (96, 56), (68, 25), (76, 88)]:
        p.append(f'<circle cx="{bx0+kx}" cy="{by0+ky}" r="2.6" fill="{PLUM_5}"/>')
    p.append(f'<circle cx="{bx0+bw/2}" cy="{by0+bh/2}" r="3.8" fill="#FFFFFF" stroke="{INK}" stroke-width="1.3"/>')
    p.append(f'<text x="{bx0+bw/2}" y="{by0+bh/2+15}" font-size="8.4" fill="{INK_SUB}" text-anchor="middle" class="serif italic">mean ≈ 0</text>')
    p.append(f'<text x="{bx0+108}" y="{by0+17}" font-size="9.0" font-weight="600" fill="{PLUM_4}" class="serif italic">k{sub("max")}</text>')
    p.append(f'<text x="{bx0+19}" y="{by0+106}" font-size="9.0" font-weight="600" fill="{PLUM_4}" text-anchor="end" class="serif italic">k{sub("min")}</text>')
    p.append(f'<text x="{bx0+bw/2}" y="{by0+bh+17}" font-size="9.4" font-weight="600" fill="{INK}" text-anchor="middle">16-Head Box-Envelope</text>')

    # Arrows feeding right into 3 stacked NSA Fig.2 Attention Masks!
    p.append(f'<path d="M 152 106 L 178 106" stroke="{PLUM_4}" stroke-width="1.2" marker-end="url(#mPlum)"/>')
    p.append(f'<path d="M 152 260 L 178 260" stroke="{PLUM_4}" stroke-width="1.2" marker-end="url(#mPlum)"/>')

    # Three crisp stacked Attention Mask grids (1:1 NSA Fig.2 right-side layout!)
    mx0 = 188
    mw, mh = 228, 72
    mask_specs = [
        ("5-Token Anchor & Frame-0 Mask", 42,  "anchor"),
        ("Selected Top-K Block Mask (K=528/400)", 142, "selected"),
        ("Compressed Tail Mask (+log₂|b|)", 242, "compressed"),
    ]
    rows_m, cols_m = 6, 18
    cw_m, ch_m = mw / cols_m, mh / rows_m
    sel_coords = {(0,2),(0,3),(0,9),(0,14),(1,3),(1,4),(1,10),(1,15),(2,1),(2,5),(2,6),(2,12),
                  (3,2),(3,7),(3,8),(3,16),(4,4),(4,9),(4,10),(4,17),(5,1),(5,6),(5,13),(5,14)}
    for m_title, my, m_kind in mask_specs:
        p.append(f'<rect x="{mx0}" y="{my}" width="{mw}" height="{mh}" fill="#FFFFFF" stroke="{INK_SUB}" stroke-width="0.8"/>')
        for r in range(rows_m):
            for c in range(cols_m):
                if m_kind == "anchor":
                    fc = INK if c == 0 else (PLUM_2 if c in (1, 2) else "#FFFFFF")
                elif m_kind == "selected":
                    fc = PLUM_5 if ((r, c) in sel_coords or c == r * 3) else "#FFFFFF"
                else:
                    fc = PLUM_1 if not ((r, c) in sel_coords or c == r * 3 or c == 0) else "#FFFFFF"
                p.append(f'<rect x="{mx0+c*cw_m:.1f}" y="{my+r*ch_m:.1f}" width="{cw_m-0.4:.1f}" height="{ch_m-0.4:.1f}" fill="{fc}" stroke="{RULE_FAINT}" stroke-width="0.45"/>')
        p.append(f'<text x="{mx0+mw/2}" y="{my+mh+14}" font-size="9.2" font-weight="600" fill="{INK}" text-anchor="middle">{m_title}</text>')

    # Subtle vertical divider separating Algorithm (a) and Hardware Kernel (b)
    p.append(f'<line x1="436" y1="18" x2="436" y2="342" stroke="{RULE}" stroke-width="0.9" stroke-dasharray="3 3"/>')

    # ==== RIGHT (b): 1:1 DEEPSEEK NSA FIG.3 HARDWARE-ALIGNED AMPERE TRITON KERNEL TILING ====
    p.append(f'<text x="454" y="23" font-size="12.6" font-weight="600" fill="{INK}" class="serif">(b) 成对查询 Triton 块稀疏内核（BLOCK_M = 128）</text>')

    # Top Horizontal K Block Strip (Inner Loop)
    kx0, ky0 = 548, 62
    kw_blk = 28
    p.append(f'<text x="{kx0-6}" y="{ky0-12}" font-size="10.8" font-weight="600" fill="{INK}" text-anchor="end">K</text>')
    p.append(f'<text x="{kx0+126}" y="{ky0-16}" font-size="9.6" font-weight="600" fill="{INK_SUB}" text-anchor="middle">Inner Loop (Sorted KV Blocks)</text>')
    p.append(f'<line x1="{kx0+42}" y1="{ky0-7}" x2="{kx0+210}" y2="{ky0-7}" stroke="{INK}" stroke-width="1.1" marker-end="url(#mInk)"/>')
    for i in range(9):
        fc = PLUM_5 if i == 2 else (SLATE_SOFT if i in (0, 2, 4, 6, 8) else "#FFFFFF")
        p.append(f'<rect x="{kx0+i*kw_blk}" y="{ky0}" width="{kw_blk}" height="18" fill="{fc}" stroke="{INK}" stroke-width="0.8"/>')

    # Left Vertical 3D Isometric Stacked Q Tiles (1:1 NSA Fig.3 signature visual!!)
    qx0 = 492
    p.append(f'<text x="{qx0}" y="72" font-size="11.0" font-weight="600" fill="{INK}" text-anchor="middle">Q</text>')
    p.append(f'<text x="458" y="182" font-size="9.4" font-weight="600" fill="{INK_SUB}" text-anchor="middle" transform="rotate(-90 458 182)">Grid Loop (Pair Q)</text>')
    p.append(f'<line x1="468" y1="106" x2="468" y2="256" stroke="{INK}" stroke-width="1.1" marker-end="url(#mInk)"/>')

    for i in range(10):
        cy_d = 98 + i * 16.5
        is_pair = i in (4, 5)
        fc = PLUM_4 if is_pair else SLATE_MID
        sc = PLUM_6 if is_pair else INK
        pts_d = f"{qx0},{cy_d-9} {qx0+21},{cy_d} {qx0},{cy_d+9} {qx0-21},{cy_d}"
        p.append(f'<polygon points="{pts_d}" fill="{fc}" fill-opacity="{0.95 if is_pair else 0.72}" stroke="{sc}" stroke-width="{1.2 if is_pair else 0.7}"/>')
    # Bracket labeling Paired 2x64 = BLOCK_M=128
    p.append(f'<text x="{qx0}" y="282" font-size="8.8" font-weight="600" fill="{PLUM_4}" text-anchor="middle">2×64 = 128</text>')

    # Center Sparse Attention Grid (9 cols x 8 rows)
    gx_k, gy_k = 548, 92
    gw_k, gh_k = 28, 22
    active_k = {(0,0),(0,3),(0,6),(1,1),(1,4),(1,7),(2,0),(2,2),(2,5),(3,2),(3,4),(3,8),
                (4,0),(4,2),(4,5),(4,7),(5,0),(5,2),(5,5),(5,7),(6,1),(6,3),(6,6),(7,2),(7,8)}
    for r in range(8):
        for c in range(9):
            fc = PLUM_1 if (r, c) in active_k else "#FFFFFF"
            p.append(f'<rect x="{gx_k+c*gw_k}" y="{gy_k+r*gh_k}" width="{gw_k}" height="{gh_k}" fill="{fc}" stroke="{RULE_FAINT}" stroke-width="0.65"/>')

    # Highlighted Loaded K Tile inside grid top & Compute on SRAM Tile (rows 4-5, col 2!)
    p.append(f'<rect x="{gx_k+2*gw_k}" y="{gy_k+4}" width="{gw_k}" height="15" fill="{PLUM_5}" stroke="{INK}" stroke-width="0.9"/>')
    p.append(f'<text x="{gx_k+2*gw_k+14}" y="{gy_k+30}" font-size="8.6" fill="{INK}" text-anchor="middle" class="serif italic">B{sub("K")}=64</text>')

    # Paired Compute on SRAM block (spanning 2 rows = 128 queries!)
    sram_x, sram_y = gx_k + 2 * gw_k, gy_k + 4 * gh_k
    p.append(f'<rect x="{sram_x}" y="{sram_y}" width="{gw_k}" height="{2*gh_k}" fill="{PLUM_4}" stroke="{INK}" stroke-width="1.2"/>')
    p.append(f'<text x="{sram_x+gw_k+8}" y="{sram_y+26}" font-size="10.4" font-weight="600" fill="{INK}">Compute on <tspan fill="{PLUM_4}">SRAM</tspan></text>')

    # Right Vertical V Strip (Inner Loop)
    vx0, vy0 = 834, 92
    p.append(f'<text x="{vx0+10}" y="{vy0-10}" font-size="10.8" font-weight="600" fill="{INK}" text-anchor="middle">V</text>')
    for i in range(8):
        fc = PLUM_5 if i == 4 else (SLATE_SOFT if i in (0, 2, 4, 6) else "#FFFFFF")
        p.append(f'<rect x="{vx0}" y="{vy0+i*gh_k}" width="20" height="{gh_k}" fill="{fc}" stroke="{INK}" stroke-width="0.8"/>')
    p.append(f'<text x="876" y="180" font-size="9.2" font-weight="600" fill="{INK_SUB}" text-anchor="middle" transform="rotate(90 876 180)">Inner Loop</text>')
    p.append(f'<line x1="864" y1="114" x2="864" y2="246" stroke="{INK}" stroke-width="1.1" marker-end="url(#mInk)"/>')

    # Crisp NSA Fig.3 Load / Select In arrows!
    # Q -> SRAM
    p.append(f'<path d="M {qx0+23} {sram_y+22} L {sram_x-4} {sram_y+22}" stroke="{PLUM_4}" stroke-width="1.5" marker-end="url(#mPlum)"/>')
    p.append(f'<text x="{sram_x-30}" y="{sram_y+14}" font-size="9.0" font-weight="600" fill="{PLUM_4}" text-anchor="middle">Load</text>')
    # K -> SRAM
    p.append(f'<path d="M {gx_k+2*gw_k+14} {ky0+18} L {gx_k+2*gw_k+14} {gy_k+3}" stroke="{INK}" stroke-width="1.1" marker-end="url(#mInk)"/>')
    p.append(f'<path d="M {gx_k+2*gw_k+14} {gy_k+33} L {gx_k+2*gw_k+14} {sram_y-3}" stroke="{PLUM_4}" stroke-width="1.4" marker-end="url(#mPlum)"/>')
    # V -> SRAM (clean orthogonal elbow!)
    p.append(f'<path d="M {vx0} {sram_y+11} L {sram_x+gw_k+4} {sram_y+11}" stroke="{PLUM_4}" stroke-width="1.4" marker-end="url(#mPlum)"/>')
    p.append(f'<text x="{vx0-42}" y="{sram_y+4}" font-size="8.8" font-weight="600" fill="{PLUM_4}" text-anchor="middle">cp.async Load</text>')

    # Bottom Output to HBM Strip
    oy_k = 294
    p.append(f'<text x="{gx_k-8}" y="{oy_k+14}" font-size="10.2" font-weight="600" fill="{INK}" text-anchor="end">Output</text>')
    for i in range(9):
        fc = PLUM_6 if i == 5 else SLATE_SOFT
        p.append(f'<rect x="{gx_k+i*gw_k}" y="{oy_k}" width="{gw_k}" height="18" fill="{fc}" stroke="{INK}" stroke-width="0.8"/>')
    # SRAM -> Output HBM elbow arrow
    p.append(f'<path d="M {sram_x+14} {sram_y+2*gh_k} L {sram_x+14} {oy_k-14} L {gx_k+5*gw_k+14} {oy_k-14} L {gx_k+5*gw_k+14} {oy_k-3}" fill="none" stroke="{INK}" stroke-width="1.4" marker-end="url(#mInk)"/>')
    p.append(f'<text x="{gx_k+4.2*gw_k}" y="{oy_k-19}" font-size="9.6" font-weight="600" fill="{INK}" text-anchor="middle">Output to <tspan fill="{SLATE_DARK}">HBM</tspan></text>')
    p.append(f'<text x="{gx_k+126}" y="{oy_k+36}" font-size="9.4" font-weight="600" fill="{PLUM_6}" text-anchor="middle">KV Bandwidth −50% · 358.7 → 267.7 ms</text>')

    p.append("</svg>")
    return render_svg_to_pdf("fig_05_sparse_triton", W, H, "\n".join(p))


# ==============================================================================
# FIG 6 (Sec 4.4): DECLUTTERED 1:1 OPSD FIG.1 TWO-STAGE DISTILLATION FLOW (920x346)
# ==============================================================================
def build_fig_06_distill_flow() -> Path:
    W, H = 920, 344
    p = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">', svg_defs()]
    p.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>')

    # Left: Pool + 5-row Multi-Length Sampling Strip
    lx = 16
    p.append(f'<rect x="{lx}" y="18" width="160" height="54" rx="1.5" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.85"/>')
    p.append(f'<text x="{lx+9}" y="35" font-size="9.5" fill="{INK_MUTE}" class="serif italic">Zero-Leakage RGB Pool</text>')
    p.append(f'<text x="{lx+9}" y="52" font-size="11.2" font-weight="600" fill="{INK}">4,080 Train · 641 Val</text>')
    p.append(f'<text x="{lx+9}" y="66" font-size="9.0" fill="{PLUM_4}" class="serif italic">0% Eval Overlap · 0 GT</text>')

    p.append(f'<text x="{lx}" y="94" font-size="9.4" fill="{INK_MUTE}">Multi-Length</text>')
    p.append(f'<text x="{lx+160}" y="94" font-size="9.4" fill="{INK_MUTE}" text-anchor="end">Tokens</text>')
    len_rows = [
        ("N = 12", "12,492", PLUM_1, 112),
        ("N = 20", "20,820", PLUM_2, 136),
        ("N = 28", "29,148", PLUM_3, 160),
        ("N = 36", "37,476", PLUM_4, 184),
        ("Stage 2", "12–36", PLUM_6, 208),
    ]
    for lbl, toks, col, ry in len_rows:
        p.append(f'<rect x="{lx}" y="{ry-11}" width="5.5" height="17" fill="{col}"/>')
        p.append(f'<rect x="{lx+5.5}" y="{ry-11}" width="154.5" height="17" fill="{BLUSH}" fill-opacity="0.58"/>')
        p.append(f'<text x="{lx+11}" y="{ry+1.5}" font-size="9.8" font-weight="600" fill="{INK}">{lbl}</text>')
        p.append(f'<text x="{lx+156}" y="{ry+1.5}" font-size="9.4" fill="{INK_SUB}" text-anchor="end" class="num">{toks}</text>')

    # Sweeping graduated Bezier curves up to Frozen Teacher
    for ry, col, ty in [(110, PLUM_1, 32), (134, PLUM_2, 42), (158, PLUM_3, 52), (182, PLUM_4, 62), (206, PLUM_6, 72)]:
        p.append(f'<path d="M {lx+164} {ry} C {lx+216} {ry-42}, {lx+264} {ty}, 346 {ty}" fill="none" stroke="{col}" stroke-width="1.35" marker-end="url(#mPlum)"/>')

    # Student Box
    p.append(f'<rect x="200" y="132" width="128" height="92" rx="1.5" fill="#FFFFFF" stroke="{PLUM_4}" stroke-width="1.0"/>')
    p.append(f'<text x="209" y="151" font-size="11.6" font-weight="600" fill="{INK}">Student <tspan class="serif italic" fill="{PLUM_4}">π{sub("θ")}</tspan></text>')
    p.append(f'<text x="209" y="169" font-size="9.5" fill="{INK_SUB}">16L Bi-Delta (8.8M)</text>')
    p.append(f'<text x="209" y="185" font-size="9.5" fill="{INK_SUB}">8L Indexer (1.1M)</text>')
    p.append(f'<text x="209" y="200" font-size="9.5" fill="{INK_SUB}">24L LoRA r=8 (1.2M)</text>')
    p.append(f'<rect x="209" y="206" width="108" height="14" fill="{BLUSH}" stroke="{PLUM_3}" stroke-width="0.7" stroke-dasharray="3 2"/>')
    p.append(f'<text x="263" y="216" font-size="8.8" font-weight="600" fill="{PLUM_4}" text-anchor="middle">0.79% Trainable</text>')

    # Frozen Teacher Box (top center)
    p.append(f'<rect x="352" y="18" width="276" height="62" rx="1.5" fill="#FFFFFF" stroke="{PLUM_4}" stroke-width="1.0"/>')
    p.append(f'<text x="364" y="38" font-size="11.8" font-weight="600" fill="{INK}">Frozen Teacher VGGT-1B <tspan class="serif italic" fill="{PLUM_4}">π{sub("ref")}</tspan></text>')
    p.append(f'<text x="364" y="55" font-size="9.6" fill="{INK_SUB}">16L Pre-Proj Attn · 8L Block-Max</text>')
    p.append(f'<text x="364" y="70" font-size="9.2" fill="{INK_MUTE}" class="serif italic">Pseudo-GT: Pose / Depth / 3D Points</text>')

    # Center 3D alignment manifold
    mesh_d, pt_d = project_3d_manifold(cx=490, cy=180, sx=136, sy=72, nu=14, nv=8, ridge_amp=0.26, twist=0.18, fill_color=BLUSH, grid_color="#E5CED9")
    p.extend(mesh_d)
    tx_al, ty_al = pt_d(-0.08, 0.08, 0.08)
    p.append(f'<line x1="{tx_al:.1f}" y1="80" x2="{tx_al:.1f}" y2="{ty_al:.1f}" stroke="{INK}" stroke-width="1.1"/>')
    p.append(f'<text x="{tx_al-10:.1f}" y="106" font-size="9.6" fill="{PLUM_4}" text-anchor="end" class="serif italic">Stage 1: Attn &amp; KL</text>')
    p.append(f'<text x="{tx_al+10:.1f}" y="106" font-size="9.6" fill="{INK_SUB}" class="serif italic">Stage 2: Decoupled FT</text>')

    us_f = np.linspace(-0.92, 0.92, 38)
    for v0, col, dash in [(-0.55, "#B0A8AC", "2 2"), (0.52, "#B0A8AC", "2 2"), (-0.22, PLUM_2, "3 2"), (0.28, PLUM_3, "3 2")]:
        pts_s = " ".join(f"{pt_d(u, v0 + 0.12*math.sin(2.4*u), 0.04)[0]:.1f},{pt_d(u, v0 + 0.12*math.sin(2.4*u), 0.04)[1]:.1f}" for u in us_f)
        p.append(f'<polyline points="{pts_s}" fill="none" stroke="{col}" stroke-width="0.95" stroke-dasharray="{dash}"/>')
    pts_main = " ".join(f"{pt_d(u, 0.08*math.cos(2*u), 0.08)[0]:.1f},{pt_d(u, 0.08*math.cos(2*u), 0.08)[1]:.1f}" for u in us_f)
    p.append(f'<polyline points="{pts_main}" fill="none" stroke="{INK}" stroke-width="2.1"/>')
    p.append(f'<circle cx="{tx_al:.1f}" cy="{ty_al:.1f}" r="4.6" fill="#FFFFFF" stroke="{INK}" stroke-width="1.8"/>')

    p.append(f'<path d="M 328 178 L 354 178" stroke="{INK}" stroke-width="1.2" marker-end="url(#mInk)"/>')

    # Crisp math-only supervision loop underneath manifold (ZERO wire collision!)
    p.append(f'<text x="346" y="256" font-size="9.8" fill="{INK_SUB}" class="serif italic">Stage 1 (15 min): ℒ{sub("attn")} = RelMSE + 0.05 ℒ{sub("1")} · ℒ{sub("idx")} = D{sub("KL")}(p{sub("T")} ‖ p{sub("S")})</text>')
    p.append(f'<text x="346" y="276" font-size="9.8" fill="{INK}">Stage 2 (94 min): Tail ON + <tspan font-weight="600" fill="{PLUM_4}">stop-grad(Indexer)</tspan> + LoRA (r=8)</text>')
    p.append(f'<path d="M 656 126 L 656 312 L 264 312 L 264 228" fill="none" stroke="{PLUM_4}" stroke-width="1.2" marker-end="url(#mPlum)"/>')
    p.append(f'<text x="646" y="305" font-size="9.4" fill="{PLUM_4}" text-anchor="end" class="serif italic">update θ (router frozen)</text>')

    # Right Deployment Stack
    rx = 678
    p.append(f'<path d="M 628 49 L 672 49" stroke="{INK_SUB}" stroke-width="1.1" marker-end="url(#mSub)"/>')
    p.append(f'<rect x="{rx}" y="26" width="228" height="46" rx="1.5" fill="#FFFFFF" stroke="{INK}" stroke-width="1.0"/>')
    p.append(f'<text x="{rx+10}" y="46" font-size="10.8" font-weight="600" fill="{INK}">Decoupled Update</text>')
    p.append(f'<text x="{rx+218}" y="46" font-size="9.6" fill="{PLUM_4}" text-anchor="end" class="serif italic">ℒ{sub("pose")}+ℒ{sub("depth")}+ℒ{sub("pts")}</text>')
    p.append(f'<text x="{rx+10}" y="63" font-size="9.0" fill="{INK_MUTE}" class="serif italic">val: 0.2672 → 0.2522</text>')

    p.append(f'<line x1="{rx+114}" y1="72" x2="{rx+114}" y2="90" stroke="{INK}" stroke-width="1.05" marker-end="url(#mInk)"/>')

    p.append(f'<rect x="{rx}" y="94" width="228" height="44" rx="1.5" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.9"/>')
    p.append(f'<text x="{rx+10}" y="114" font-size="10.8" font-weight="600" fill="{INK}">Offline LoRA Fold</text>')
    p.append(f'<text x="{rx+218}" y="114" font-size="10.0" fill="{INK_SUB}" text-anchor="end" class="num">44.6 MB</text>')
    p.append(f'<text x="{rx+10}" y="130" font-size="9.0" fill="{INK_MUTE}" class="serif italic">0 ms overhead · K=528 / 400</text>')

    p.append(f'<line x1="{rx+114}" y1="138" x2="{rx+114}" y2="156" stroke="{INK}" stroke-width="1.05" marker-end="url(#mInk)"/>')

    p.append(f'<rect x="{rx}" y="160" width="228" height="58" rx="1.5" fill="#FFFFFF" stroke="{PLUM_4}" stroke-width="1.1"/>')
    p.append(f'<rect x="{rx}" y="160" width="4" height="58" fill="{PLUM_4}"/>')
    p.append(f'<text x="{rx+12}" y="180" font-size="11.0" font-weight="600" fill="{INK}">5-Kernel Triton Stack</text>')
    p.append(f'<text x="{rx+12}" y="197" font-size="9.8" fill="{PLUM_4}" class="num">N=1,000: 13.68× / 14.54×</text>')
    p.append(f'<text x="{rx+12}" y="212" font-size="9.0" fill="{INK_MUTE}" class="serif italic">Global 27.5×–31.7× · 75.6 GB</text>')

    # Mini overlapping teacher/student histogram icon
    hx, hy = rx + 6, 304
    p.append(f'<line x1="{hx}" y1="{hy}" x2="{hx+126}" y2="{hy}" stroke="{INK}" stroke-width="0.9"/>')
    for bi, (ht, hs) in enumerate([(4, 6), (9, 12), (24, 19), (38, 32), (19, 24), (10, 13), (5, 7)]):
        p.append(f'<rect x="{hx+6+bi*16}" y="{hy-ht}" width="13" height="{ht}" fill="{PLUM_3}" fill-opacity="0.55" stroke="{PLUM_5}" stroke-width="0.7"/>')
        p.append(f'<rect x="{hx+6+bi*16}" y="{hy-hs}" width="13" height="{hs}" fill="none" stroke="{INK}" stroke-width="0.9" stroke-dasharray="2 1"/>')
    p.append(f'<rect x="{hx+138}" y="{hy-26}" width="9" height="9" fill="{PLUM_3}" fill-opacity="0.65" stroke="{PLUM_5}" stroke-width="0.7"/>')
    p.append(f'<text x="{hx+152}" y="{hy-18}" font-size="9.4" fill="{INK_SUB}">Teacher</text>')
    p.append(f'<rect x="{hx+138}" y="{hy-10}" width="9" height="9" fill="#FFFFFF" stroke="{INK}" stroke-width="0.9" stroke-dasharray="2 1"/>')
    p.append(f'<text x="{hx+152}" y="{hy-2}" font-size="9.4" fill="{INK_SUB}">Student</text>')

    p.append("</svg>")
    return render_svg_to_pdf("fig_06_distill_flow", W, H, "\n".join(p))


# ==============================================================================
# FIG 7 (Sec 4.4): DEDICATED 3-PANEL EMPIRICAL DIAGNOSTIC + REAL 200-VIEW 3D LOOP (920x246)
# ==============================================================================
def build_fig_07_distill_diag() -> Path:
    W, H = 920, 248
    p = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">', svg_defs()]
    p.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>')

    by = 22
    # (a) Stage-1 Attention Transfer Convergence
    c1x = 16
    p.append(f'<text x="{c1x}" y="{by}" font-size="11.8" font-weight="600" fill="{INK}" class="serif">(a) Stage-1 Val Rel-MSE ↓</text>')
    p.append(f'<text x="{c1x}" y="{by+16}" font-size="9.6" fill="{INK_MUTE}" class="serif italic">16L attention transfer (Cos = 0.985)</text>')

    s1_rows = [
        ("Bi-Delta + RMSNorm", 0.4395, "#C78A9E", False),
        ("PolaFormer (Additive)", 0.2385, "#9A9396", False),
        (f'Bi-Delta (D{sub("f")}=128)', 0.0533, SLATE_MID, False),
        (f'Multi-Len (D{sub("f")}=128)', 0.0338, PLUM_3, True),
        (f'Multi-Len (D{sub("f")}=256)', 0.0309, PLUM_6, True),
    ]
    for i, (lbl, val, col, hi) in enumerate(s1_rows):
        ry = by + 46 + i * 35
        bar_l = (val / 0.48) * 112.0
        p.append(f'<text x="{c1x}" y="{ry+4}" font-size="9.8" font-weight="{"600" if hi else "400"}" fill="{PLUM_6 if hi else INK_SUB}">{lbl}</text>')
        p.append(f'<line x1="{c1x+124}" y1="{ry}" x2="{c1x+124+bar_l:.1f}" y2="{ry}" stroke="{col}" stroke-width="{5.2 if hi else 3.2}"/>')
        p.append(f'<circle cx="{c1x+124+bar_l:.1f}" cy="{ry}" r="{3.9 if hi else 3.1}" fill="{col if hi else "#FFFFFF"}" stroke="{col}" stroke-width="1.35"/>')
        p.append(f'<text x="{c1x+132+bar_l:.1f}" y="{ry+3.5}" font-size="9.8" font-weight="{"600" if hi else "400"}" fill="{col}" class="num">{val:.4f}</text>')

    # (b) 16-Head Index KL Alignment
    c2x = 324
    p.append(f'<text x="{c2x}" y="{by}" font-size="11.8" font-weight="600" fill="{INK}" class="serif">(b) 16-Head Indexer KL</text>')
    p.append(f'<text x="{c2x}" y="{by+16}" font-size="9.6" fill="{INK_MUTE}" class="serif italic">Val KL: 0.8494 → 0.3108 (3.5 min)</text>')

    p.append(f'<line x1="{c2x}" y1="{by+66}" x2="{c2x+262}" y2="{by+66}" stroke="{RULE}" stroke-width="0.9"/>')
    tick_h = [18, 4, 24, 3, 8, 30, 5, 14, 4, 22, 6, 31, 4, 17, 5, 25]
    for ti, th in enumerate(tick_h):
        tx = c2x + 7 + ti * 16.0
        hi_t = th > 15
        p.append(f'<line x1="{tx:.1f}" y1="{by+66}" x2="{tx:.1f}" y2="{by+66-th}" stroke="{PLUM_4 if hi_t else "#B8B0B4"}" stroke-width="{2.5 if hi_t else 1.25}"/>')
        p.append(f'<line x1="{tx+3.0:.1f}" y1="{by+66}" x2="{tx+3.0:.1f}" y2="{by+66-th*0.92:.1f}" stroke="{INK}" stroke-width="1.05" stroke-dasharray="1.5 1"/>')
    p.append(f'<text x="{c2x}" y="{by+81}" font-size="8.8" fill="{INK_MUTE}" class="serif italic">Block-max logit (solid = Teacher, dash = Student)</text>')

    ky0 = by + 188
    p.append(f'<line x1="{c2x}" y1="{ky0}" x2="{c2x+262}" y2="{ky0}" stroke="{INK_SUB}" stroke-width="0.85"/>')
    pt_t, pt_s = [], []
    for k in range(60):
        u = k / 59.0
        px = c2x + 8 + u * 246
        gt = 0.88 * math.exp(-((u - 0.34) ** 2) / 0.012) + 0.50 * math.exp(-((u - 0.70) ** 2) / 0.018)
        gs = 0.82 * math.exp(-((u - 0.37) ** 2) / 0.014) + 0.46 * math.exp(-((u - 0.68) ** 2) / 0.020)
        pt_t.append(f"{px:.1f},{ky0 - gt*80:.1f}")
        pt_s.append(f"{px:.1f},{ky0 - gs*80:.1f}")
    p.append(f'<polygon points="{c2x+8},{ky0} {" ".join(pt_t)} {c2x+254},{ky0}" fill="{PLUM_2}" fill-opacity="0.38"/>')
    p.append(f'<polyline points="{" ".join(pt_t)}" fill="none" stroke="{PLUM_4}" stroke-width="1.9"/>')
    p.append(f'<polyline points="{" ".join(pt_s)}" fill="none" stroke="{INK}" stroke-width="1.65" stroke-dasharray="4 2"/>')
    p.append(f'<text x="{c2x+74}" y="{ky0-74}" font-size="9.8" font-weight="600" fill="{PLUM_4}" text-anchor="end">Teacher p{sub("T")}</text>')
    p.append(f'<text x="{c2x+188}" y="{ky0-50}" font-size="9.8" font-weight="600" fill="{INK}">Student p{sub("S")}</text>')

    # (c) REAL 200-View 3D Closed-Loop Trajectory
    c3x = 618
    p.append(f'<text x="{c3x}" y="{by}" font-size="11.8" font-weight="600" fill="{INK}" class="serif">(c) 200-View 3D Closed Loop</text>')
    p.append(f'<text x="{c3x}" y="{by+16}" font-size="9.6" fill="{INK_MUTE}" class="serif italic">Long Office Sim(3) · ATE 4.19 cm</text>')

    npz = np.load(POSES_NPZ)
    gt_pos = npz["gt_c2w"][:, :3, 3]
    pred_pos = npz["aligned_pos"]
    ctr = gt_pos.mean(axis=0)
    g0, pr0 = gt_pos - ctr, pred_pos - ctr
    yaw, pitch = math.radians(32), math.radians(28)
    Ry = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]])
    R = Rx @ Ry
    g_rot, pr_rot = g0 @ R.T, pr0 @ R.T
    all_xy = np.vstack([g_rot[:, :2], pr_rot[:, :2]])
    mn, mx = all_xy.min(axis=0), all_xy.max(axis=0)
    span = max(mx[0] - mn[0], mx[1] - mn[1]) * 1.18
    cx_t, cy_t = c3x + 146, by + 124
    scale_t = 152.0 / span

    def to_2d(arr3: np.ndarray) -> np.ndarray:
        x2 = cx_t + (arr3[:, 0] - (mn[0] + mx[0]) / 2) * scale_t * 1.38
        y2 = cy_t - (arr3[:, 1] - (mn[1] + mx[1]) / 2) * scale_t * 0.90
        return np.stack([x2, y2], axis=1)

    g2, pr2 = to_2d(g_rot), to_2d(pr_rot)
    p.append(f'<ellipse cx="{cx_t}" cy="{cy_t+10}" rx="126" ry="54" fill="{BLUSH}" fill-opacity="0.48" stroke="{RULE}" stroke-width="0.75" stroke-dasharray="3 2"/>')
    p.append(f'<line x1="{cx_t-126}" y1="{cy_t+10}" x2="{cx_t+126}" y2="{cy_t+10}" stroke="{RULE_FAINT}" stroke-width="0.7"/>')
    p.append(f'<line x1="{cx_t}" y1="{cy_t-44}" x2="{cx_t}" y2="{cy_t+64}" stroke="{RULE_FAINT}" stroke-width="0.7"/>')

    g_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in g2)
    pr_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pr2)
    p.append(f'<polyline points="{g_str}" fill="none" stroke="{INK}" stroke-width="1.45" stroke-dasharray="4 2"/>')
    p.append(f'<polyline points="{pr_str}" fill="none" stroke="{PLUM_4}" stroke-width="2.1"/>')
    for k in range(0, 200, 20):
        x, y = pr2[k]
        p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{4.2 if k==0 else 2.6}" fill="{INK if k==0 else "#FFFFFF"}" stroke="{INK if k==0 else PLUM_6}" stroke-width="1.25"/>')
    p.append(f'<line x1="{pr2[0,0]-4:.1f}" y1="{pr2[0,1]-3:.1f}" x2="{pr2[0,0]-22:.1f}" y2="{pr2[0,1]-13:.1f}" stroke="{INK}" stroke-width="0.85"/>')
    p.append(f'<text x="{pr2[0,0]-26:.1f}" y="{pr2[0,1]-10:.1f}" font-size="9.4" font-weight="600" fill="{INK}" text-anchor="end">View 0 (Ref)</text>')

    p.append(f'<line x1="{c3x}" y1="{by+205}" x2="{c3x+20}" y2="{by+205}" stroke="{INK}" stroke-width="1.4" stroke-dasharray="4 2"/>')
    p.append(f'<text x="{c3x+25}" y="{by+208}" font-size="9.4" fill="{INK_SUB}">GT Loop</text>')
    p.append(f'<line x1="{c3x+80}" y1="{by+205}" x2="{c3x+100}" y2="{by+205}" stroke="{PLUM_4}" stroke-width="2.1"/>')
    p.append(f'<text x="{c3x+105}" y="{by+208}" font-size="9.4" fill="{PLUM_6}" font-weight="600">LinearVGGT (CD 10.4 cm)</text>')

    p.append("</svg>")
    return render_svg_to_pdf("fig_07_distill_diag", W, H, "\n".join(p))


def main() -> None:
    builders = [
        build_fig_01_spectral_matrix,
        build_fig_02_multiview_modes,
        build_fig_03_arch_overview,
        build_fig_04_bidelta_theory,
        build_fig_05_sparse_triton,
        build_fig_06_distill_flow,
        build_fig_07_distill_diag,
    ]
    for fn in builders:
        out = fn()
        print(f"Generated {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
