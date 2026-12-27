#!/usr/bin/env python3
"""Generate 3 bespoke, Distill/Anthropic/ICLR-Oral-grade editorial vector diagrams.

Builds self-contained HTML+SVG figures combining:
  - Real 24x16 per-head spectral heatmaps from outputs/rank_analysis/rank_analysis.json
  - Real TUM Long Office multi-view RGB frames (embedded base64, center-cropped)
  - Hand-crafted Bezier arcs, 2D Hilbert curve, key-collision whitening schematics,
    KL distribution curves, and 3-column pastel-header visual story panels

Exports via headless Chromium -> pure vector PDF -> pdfcrop into report/figures/:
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

from PIL import Image

REPO = Path(__file__).resolve().parent.parent
RANK_JSON = REPO / "outputs" / "rank_analysis" / "rank_analysis.json"
FIG_DIR = REPO / "report" / "figures"
TMP_DIR = Path("/tmp/editorial_diagrams")
TMP_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

TUM_FRAMES = [
    REPO / "data/eval/tum/rgbd_dataset_freiburg3_long_office_household/rgb/1341847981.390810.png",
    REPO / "data/eval/tum/rgbd_dataset_freiburg3_long_office_household/rgb/1341847983.402670.png",
    REPO / "data/eval/tum/rgbd_dataset_freiburg3_long_office_household/rgb/1341847985.414650.png",
]


def img_to_data_uri(path: Path, size=(240, 180)) -> str:
    im = Image.open(path).convert("RGB")
    im = im.resize(size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def lerp_hex(c1: str, c2: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
    r2, g2, b2 = int(c2[1:3], 16), int(c2[3:5], 16), int(c2[5:7], 16)
    r = int(round(r1 + (r2 - r1) * t))
    g = int(round(g1 + (g2 - g1) * t))
    b = int(round(b1 + (b2 - b1) * t))
    return f"#{r:02x}{g:02x}{b:02x}"


def cmap_erank(v: float) -> str:
    # Warm ivory -> soft steel -> deep navy
    t = math.log1p(max(0.0, v)) / math.log1p(800.0)
    if t < 0.45:
        return lerp_hex("#F9F7F2", "#B7CFE0", t / 0.45)
    elif t < 0.78:
        return lerp_hex("#B7CFE0", "#3B6E9C", (t - 0.45) / 0.33)
    return lerp_hex("#3B6E9C", "#163554", (t - 0.78) / 0.22)


def cmap_spikiness(ent: float) -> str:
    # Low entropy (spiky/sparse) = rich plum/rose; High entropy (diffuse) = pale ivory
    s = max(0.0, min(1.0, (1.0 - ent) / 0.72))
    if s < 0.35:
        return lerp_hex("#FAF8F5", "#E9D1DC", s / 0.35)
    elif s < 0.72:
        return lerp_hex("#E9D1DC", "#A64B75", (s - 0.35) / 0.37)
    return lerp_hex("#A64B75", "#5F1E41", (s - 0.72) / 0.28)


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


def html_wrap(width_px: int, height_px: int, svg_body: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<style>
  @page {{
    size: {width_px}px {height_px}px;
    margin: 0;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: {width_px}px;
    height: {height_px}px;
    background: #FFFFFF;
    overflow: hidden;
    font-family: "Noto Sans CJK SC", "Source Han Sans CN", "Noto Sans", sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  svg {{
    display: block;
    width: {width_px}px;
    height: {height_px}px;
  }}
  .serif {{ font-family: "Source Han Serif CN", "Noto Serif", Georgia, serif; }}
  .mono  {{ font-family: "DejaVu Sans Mono", monospace; }}
  .italic {{ font-style: italic; }}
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


# ==============================================================================
# FIGURE 1: ANATOMY OF VGGT GLOBAL ATTENTION (REAL 24x16 HEATMAPS + 3-ZONE VISUAL)
# ==============================================================================
def build_fig_attn_anatomy() -> Path:
    data = json.loads(RANK_JSON.read_text(encoding="utf-8"))
    scenes = data["scenes"]
    # Average per-head (24 x 16) across both scenes
    erank_mat = [
        [
            sum(sc["layers"][l]["erank_per_head"][h] for sc in scenes) / len(scenes)
            for h in range(16)
        ]
        for l in range(24)
    ]
    ent_mat = [
        [
            sum(sc["layers"][l]["entropy_per_head"][h] for sc in scenes) / len(scenes)
            for h in range(16)
        ]
        for l in range(24)
    ]
    f0_arr = [
        sum(sc["layers"][l]["frame0_mass"] for sc in scenes) / len(scenes) * 100.0
        for l in range(24)
    ]

    uris = [img_to_data_uri(p, size=(220, 165)) for p in TUM_FRAMES]

    W, H = 1280, 795
    parts: list[str] = []
    parts.append(f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">')
    parts.append("""
    <defs>
      <marker id="arrTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#2A7668"/>
      </marker>
      <marker id="arrSteel" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#2B5B84"/>
      </marker>
      <marker id="arrAmber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#B4741B"/>
      </marker>
      <marker id="arrRose" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#A63A5B"/>
      </marker>
      <linearGradient id="gradErank" x1="0" x2="1" y1="0" y2="0">
        <stop offset="0%" stop-color="#F9F7F2"/>
        <stop offset="45%" stop-color="#B7CFE0"/>
        <stop offset="78%" stop-color="#3B6E9C"/>
        <stop offset="100%" stop-color="#163554"/>
      </linearGradient>
      <linearGradient id="gradEnt" x1="0" x2="1" y1="0" y2="0">
        <stop offset="0%" stop-color="#FAF8F5"/>
        <stop offset="35%" stop-color="#E9D1DC"/>
        <stop offset="72%" stop-color="#A64B75"/>
        <stop offset="100%" stop-color="#5F1E41"/>
      </linearGradient>
    </defs>
    """)

    # Subtle outer header
    parts.append('<rect x="0" y="0" width="1280" height="795" fill="#FFFFFF"/>')
    parts.append('<text x="24" y="30" font-size="16" font-weight="700" fill="#1F242D">VGGT-1B 全部 24 层 × 16 头全局注意力激活解剖 · 弥散低秩 vs. 极线稀疏 vs. 首帧锚定</text>')
    parts.append('<text x="24" y="48" font-size="11.5" fill="#646D7A" class="italic">实测 384 个注意力头（跨场景均值）奇异值有效秩、集中度与多视角空间激活机理对照</text>')
    parts.append('<line x1="24" y1="58" x2="1256" y2="58" stroke="#E2E6EC" stroke-width="1.2"/>')

    # ==================== TOP BAND: REAL 24x16 HEATMAPS + F0 STRIP ====================
    # Panel A: eRank 24x16 heatmap
    hx1, hy1, cw, ch = 64, 92, 16.5, 11.2
    parts.append('<rect x="24" y="68" width="468" height="242" rx="6" fill="#FAFBFD" stroke="#DCE2EA" stroke-width="1"/>')
    parts.append('<text x="38" y="85" font-size="12" font-weight="700" fill="#1F242D">(a) 逐层逐头 SVD 有效秩（eRank，384 个头实测）</text>')
    for l in range(24):
        for h in range(16):
            x = hx1 + l * cw
            y = hy1 + h * ch
            col = cmap_erank(erank_mat[l][h])
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cw-1.0:.1f}" height="{ch-1.0:.1f}" rx="1.2" fill="{col}"/>')
    # Highlight L10-L16 box
    parts.append(f'<rect x="{hx1+10*cw-1.5:.1f}" y="{hy1-1.5:.1f}" width="{7*cw+2.0:.1f}" height="{16*ch+2.0:.1f}" rx="2" fill="none" stroke="#2B5B84" stroke-width="1.8" stroke-dasharray="4 2"/>')
    parts.append(f'<text x="{hx1+13.5*cw:.1f}" y="{hy1+16*ch+15:.1f}" font-size="10" font-weight="700" fill="#2B5B84" text-anchor="middle">L10–L16 高秩极线带</text>')
    # Axis ticks
    for l in [0, 4, 8, 10, 14, 16, 19, 23]:
        parts.append(f'<text x="{hx1+(l+0.5)*cw:.1f}" y="{hy1+16*ch+28:.1f}" font-size="9" fill="#646D7A" text-anchor="middle" class="mono">{l}</text>')
    parts.append(f'<text x="42" y="{hy1+8*ch:.1f}" font-size="9.5" fill="#646D7A" text-anchor="middle" transform="rotate(-90 42 {hy1+8*ch:.1f})">Head 0–15</text>')
    # Colorbar
    parts.append('<rect x="366" y="75" width="76" height="8" rx="2" fill="url(#gradErank)" stroke="#CBD5E1" stroke-width="0.6"/>')
    parts.append('<text x="362" y="82.5" font-size="8.5" fill="#646D7A" text-anchor="end">低</text>')
    parts.append('<text x="446" y="82.5" font-size="8.5" fill="#163554">高 (800+)</text>')

    # Panel B: Spikiness (1 - Entropy) 24x16 heatmap
    hx2 = 548
    parts.append('<rect x="508" y="68" width="468" height="242" rx="6" fill="#FAFBFD" stroke="#DCE2EA" stroke-width="1"/>')
    parts.append('<text x="522" y="85" font-size="12" font-weight="700" fill="#1F242D">(b) 注意力集中稀疏度（1 − 归一化香农熵）</text>')
    for l in range(24):
        for h in range(16):
            x = hx2 + l * cw
            y = hy1 + h * ch
            col = cmap_spikiness(ent_mat[l][h])
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cw-1.0:.1f}" height="{ch-1.0:.1f}" rx="1.2" fill="{col}"/>')
    parts.append(f'<rect x="{hx2+10*cw-1.5:.1f}" y="{hy1-1.5:.1f}" width="{7*cw+2.0:.1f}" height="{16*ch+2.0:.1f}" rx="2" fill="none" stroke="#8C2F57" stroke-width="1.8" stroke-dasharray="4 2"/>')
    parts.append(f'<rect x="{hx2+19*cw-1.2:.1f}" y="{hy1-1.5:.1f}" width="{cw+1.4:.1f}" height="{16*ch+2.0:.1f}" rx="2" fill="none" stroke="#B4741B" stroke-width="1.6"/>')
    parts.append(f'<text x="{hx2+13.5*cw:.1f}" y="{hy1+16*ch+15:.1f}" font-size="10" font-weight="700" fill="#8C2F57" text-anchor="middle">尖锐稀疏（低熵集中）</text>')
    parts.append(f'<text x="{hx2+19.5*cw:.1f}" y="{hy1+16*ch+15:.1f}" font-size="9.5" font-weight="700" fill="#B4741B" text-anchor="middle">L19</text>')
    for l in [0, 4, 8, 10, 14, 16, 19, 23]:
        parts.append(f'<text x="{hx2+(l+0.5)*cw:.1f}" y="{hy1+16*ch+28:.1f}" font-size="9" fill="#646D7A" text-anchor="middle" class="mono">{l}</text>')
    parts.append(f'<text x="526" y="{hy1+8*ch:.1f}" font-size="9.5" fill="#646D7A" text-anchor="middle" transform="rotate(-90 526 {hy1+8*ch:.1f})">Head 0–15</text>')
    parts.append('<rect x="850" y="75" width="76" height="8" rx="2" fill="url(#gradEnt)" stroke="#CBD5E1" stroke-width="0.6"/>')
    parts.append('<text x="846" y="82.5" font-size="8.5" fill="#646D7A" text-anchor="end">弥散</text>')
    parts.append('<text x="930" y="82.5" font-size="8.5" fill="#5F1E41">极尖锐</text>')

    # Panel C: Frame-0 Anchor Mass Bar Profile (Vertical layer bars)
    parts.append('<rect x="992" y="68" width="264" height="242" rx="6" fill="#FAFBFD" stroke="#DCE2EA" stroke-width="1"/>')
    parts.append('<text x="1006" y="85" font-size="12" font-weight="700" fill="#1F242D">(c) 首帧坐标锚定质量（%）</text>')
    bx0, by0, bw, bh = 1024, 102, 214, 166
    # grid lines
    for pct in [0, 20, 40, 50]:
        gy = by0 + bh - (pct / 55.0) * bh
        parts.append(f'<line x1="{bx0}" y1="{gy:.1f}" x2="{bx0+bw}" y2="{gy:.1f}" stroke="#E6EAF0" stroke-width="0.8"/>')
        parts.append(f'<text x="{bx0-6}" y="{gy+3:.1f}" font-size="8.5" fill="#646D7A" text-anchor="end" class="mono">{pct}</text>')
    bar_w = bw / 24.0
    for l in range(24):
        v = f0_arr[l]
        h_px = (v / 55.0) * bh
        col = "#B4741B" if l == 19 else ("#3B6E9C" if 10 <= l <= 16 else "#B8C7C4")
        parts.append(f'<rect x="{bx0 + l*bar_w + 1.0:.1f}" y="{by0 + bh - h_px:.1f}" width="{bar_w - 2.0:.1f}" height="{h_px:.1f}" rx="1.2" fill="{col}"/>')
    # Callout on L19
    l19x = bx0 + 19.5 * bar_w
    l19y = by0 + bh - (f0_arr[19] / 55.0) * bh
    parts.append(f'<circle cx="{l19x:.1f}" cy="{l19y:.1f}" r="3.2" fill="#B4741B" stroke="#FFFFFF" stroke-width="1.2"/>')
    parts.append(f'<path d="M {l19x-24:.1f} {l19y-12:.1f} Q {l19x-10:.1f} {l19y-14:.1f} {l19x-4:.1f} {l19y-4:.1f}" fill="none" stroke="#B4741B" stroke-width="1.2" marker-end="url(#arrAmber)"/>')
    parts.append(f'<text x="{l19x-28:.1f}" y="{l19y-9:.1f}" font-size="10" font-weight="700" fill="#B4741B" text-anchor="end">L19 峰值 47.9%</text>')
    for l in [0, 6, 12, 19, 23]:
        parts.append(f'<text x="{bx0+(l+0.5)*bar_w:.1f}" y="{by0+bh+14:.1f}" font-size="8.8" fill="#646D7A" text-anchor="middle" class="mono">{l}</text>')
    parts.append('<text x="1131" y="296" font-size="9.5" fill="#646D7A" text-anchor="middle">Layer Index（L19 将非首帧锚定至第 0 帧）</text>')

    # ==================== DIVIDER & SECTION TRANSITION ====================
    parts.append('<text x="24" y="334" font-size="12.5" font-weight="700" fill="#1F242D">三种典型跨视角注意力激活模式（同一多视角场景 TUM Long Office 的空间交互与注意力矩阵特征）</text>')
    parts.append('<line x1="652" y1="330" x2="1256" y2="330" stroke="#E2E6EC" stroke-width="1"/>')

    # Helper to draw 3 real thumbnails inside a card
    def draw_thumbnails(card_x: float, card_y: float) -> list[tuple[float, float, float, float]]:
        tw, th, gap = 112, 84, 10
        boxes = []
        for idx in range(3):
            tx = card_x + 16 + idx * (tw + gap)
            ty = card_y + 52
            parts.append(f'<rect x="{tx-1}" y="{ty-1}" width="{tw+2}" height="{th+2}" rx="4" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>')
            parts.append(f'<image href="{uris[idx]}" x="{tx}" y="{ty}" width="{tw}" height="{th}" preserveAspectRatio="xMidYMid slice"/>')
            tag = "View 0 (参考帧)" if idx == 0 else f"View {idx}"
            tag_bg = "#FEF3C7" if idx == 0 else "#F1F5F9"
            tag_fg = "#92400E" if idx == 0 else "#475569"
            parts.append(f'<rect x="{tx+4}" y="{ty+th-17}" width="{78 if idx==0 else 42}" height="14" rx="2.5" fill="{tag_bg}" fill-opacity="0.92"/>')
            parts.append(f'<text x="{tx+8}" y="{ty+th-6.5}" font-size="8.5" font-weight="700" fill="{tag_fg}">{tag}</text>')
            boxes.append((tx, ty, tw, th))
        return boxes

    # Helper to draw miniature 12x12 schematic QxK matrix
    def draw_mini_matrix(mx: float, my: float, mode: str, accent: str) -> None:
        sz = 92
        n = 12
        c = sz / n
        parts.append(f'<rect x="{mx-1}" y="{my-1}" width="{sz+2}" height="{sz+2}" rx="3" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>')
        for r in range(n):
            for col in range(n):
                if mode == "diffuse":
                    # Smooth uniform low-rank wash with tiny soft banding
                    val = 0.24 + 0.08 * math.sin(r * 0.7) * math.cos(col * 0.5) + (0.09 if col in (0, 4, 8) else 0.0)
                    fill = lerp_hex("#F4FAF8", "#5FA899", val)
                elif mode == "epipolar":
                    # Sharp diagonal + sparse cross-frame epipolar correspondences
                    same_frame = (r // 4) == (col // 4) and r == col
                    cross_corr = ((r % 4) == (col % 4)) and (abs(r - col) in (4, 8))
                    if same_frame:
                        fill = "#1D4E89"
                    elif cross_corr:
                        fill = "#3B82B6" if (r + col) % 2 == 0 else "#7FB0D6"
                    else:
                        fill = "#F8FAFC"
                else:
                    # Bright Frame-0 vertical anchor columns (col 0..3)
                    if col < 4:
                        val = 0.75 if (col == 0 or (r % 4 == col)) else 0.42
                        fill = lerp_hex("#FEF7E8", "#B4741B", val)
                    elif r == col:
                        fill = "#DFC295"
                    else:
                        fill = "#FCFBF8"
                parts.append(f'<rect x="{mx+col*c:.1f}" y="{my+r*c:.1f}" width="{c-0.6:.1f}" height="{c-0.6:.1f}" fill="{fill}"/>')
        # 3x3 view block grid dividers
        for k in (4, 8):
            parts.append(f'<line x1="{mx+k*c:.1f}" y1="{my}" x2="{mx+k*c:.1f}" y2="{my+sz}" stroke="#FFFFFF" stroke-width="1.2"/>')
            parts.append(f'<line x1="{mx}" y1="{my+k*c:.1f}" x2="{mx+sz}" y2="{my+k*c:.1f}" stroke="#FFFFFF" stroke-width="1.2"/>')
        parts.append(f'<text x="{mx+sz/2:.1f}" y="{my+sz+13}" font-size="8.3" fill="#646D7A" text-anchor="middle">注意力矩阵 A = softmax(QKᵀ/√d)</text>')

    # ---------- CARD 1: ZONE I DIFFUSE LOW-RANK ----------
    c1x, cy, cw_card, ch_card = 24, 348, 396, 424
    parts.append(f'<rect x="{c1x}" y="{cy}" width="{cw_card}" height="{ch_card}" rx="8" fill="#FAFDFC" stroke="#BFE0D8" stroke-width="1.2"/>')
    parts.append(f'<rect x="{c1x+14}" y="{cy+12}" width="368" height="28" rx="5" fill="#E6F4F0"/>')
    parts.append(f'<text x="{c1x+26}" y="{cy+30}" font-size="12" font-weight="700" fill="#1E5F52">① 弥散低秩激活 · 16 层（L00–09, L17–18, L20–23）</text>')
    b1 = draw_thumbnails(c1x, cy)
    # Query dot in View 1 center (desk/wall) -> wide soft translucent diffuse fan across View 0 & View 2
    qx, qy = b1[1][0] + 0.50 * b1[1][2], b1[1][1] + 0.35 * b1[1][3]
    for target_box in (b1[0], b1[2]):
        for fx, fy in [(0.2, 0.25), (0.5, 0.3), (0.8, 0.25), (0.25, 0.7), (0.65, 0.65), (0.82, 0.72)]:
            tx = target_box[0] + fx * target_box[2]
            ty = target_box[1] + fy * target_box[3]
            mx = (qx + tx) / 2
            my = min(qy, ty) - 20
            parts.append(f'<path d="M {qx:.1f} {qy:.1f} Q {mx:.1f} {my:.1f} {tx:.1f} {ty:.1f}" fill="none" stroke="#2A7668" stroke-opacity="0.28" stroke-width="1.5"/>')
            parts.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="2.2" fill="#2A7668" fill-opacity="0.45"/>')
    parts.append(f'<circle cx="{qx:.1f}" cy="{qy:.1f}" r="4.5" fill="#2A7668" stroke="#FFFFFF" stroke-width="1.5"/>')
    parts.append(f'<text x="{c1x+198}" y="{cy+156}" font-size="10" fill="#2A7668" text-anchor="middle" class="italic">权重近均匀铺散至整幅背景（墙面、桌面、地板），无明显局部尖峰</text>')

    # Mini matrix + bullet facts
    draw_mini_matrix(c1x + 28, cy + 178, "diffuse", "#2A7668")
    parts.append(f'<text x="{c1x+134}" y="{cy+193}" font-size="10.8" font-weight="700" fill="#1F242D">频谱与统计特征</text>')
    parts.append(f'<text x="{c1x+134}" y="{cy+212}" font-size="10" fill="#374151">• 90% 能量秩极低（r₉₀ ≈ 1.0–1.6）</text>')
    parts.append(f'<text x="{c1x+134}" y="{cy+229}" font-size="10" fill="#374151">• 归一化香农熵高（H ≈ 0.95–0.99）</text>')
    parts.append(f'<text x="{c1x+134}" y="{cy+246}" font-size="10" fill="#374151">• Top-16 占比 &lt; 7%，执行宽泛语义汇总</text>')
    parts.append(f'<text x="{c1x+134}" y="{cy+263}" font-size="10" fill="#646D7A" class="italic">→ 重复背景键易碰撞，极适合逆 Gram 白化</text>')

    # Bottom routing pill
    parts.append(f'<rect x="{c1x+16}" y="{cy+306}" width="364" height="102" rx="6" fill="#FFFFFF" stroke="#2A7668" stroke-width="1.2"/>')
    parts.append(f'<rect x="{c1x+16}" y="{cy+306}" width="6" height="102" rx="2" fill="#2A7668"/>')
    parts.append(f'<text x="{c1x+34}" y="{cy+327}" font-size="11.5" font-weight="700" fill="#1E5F52">匹配算子：闭式双向 Delta 注意力（Bi-Delta）</text>')
    parts.append(f'<text x="{c1x+34}" y="{cy+347}" font-size="10" fill="#374151">将全部视角键压缩至 D_f=256 精确岭回归记忆矩阵 S*，</text>')
    parts.append(f'<text x="{c1x+34}" y="{cy+364}" font-size="10" fill="#374151">以单步 Cholesky 逆 Gram 自动按 1/频次 白化背景墙面，</text>')
    parts.append(f'<text x="{c1x+34}" y="{cy+381}" font-size="10" fill="#374151">复杂度严格 O(N)，较加性线性核降误 7.72×（RelMSE 0.031）。</text>')

    # ---------- CARD 2: ZONE II EPIPOLAR SPARSE ----------
    c2x = c1x + cw_card + 22
    parts.append(f'<rect x="{c2x}" y="{cy}" width="{cw_card}" height="{ch_card}" rx="8" fill="#FAFBFD" stroke="#BDD3E6" stroke-width="1.2"/>')
    parts.append(f'<rect x="{c2x+14}" y="{cy+12}" width="368" height="28" rx="5" fill="#E6F0F8"/>')
    parts.append(f'<text x="{c2x+26}" y="{cy+30}" font-size="12" font-weight="700" fill="#1F4A70">② 极线集中稀疏激活 · 7 层（L10–L16）</text>')
    b2 = draw_thumbnails(c2x, cy)
    # Sharp epipolar correspondence arcs on REAL 3D landmarks across views!
    # Yellow Dice: (0.235,0.470), (0.295,0.460), (0.440,0.475)
    # Blue Globe:  (0.170,0.130), (0.200,0.110), (0.295,0.095)
    # Red Toy:     (0.625,0.455), (0.675,0.435), (0.805,0.415)
    landmarks = [
        ([(0.235, 0.470), (0.295, 0.460), (0.440, 0.475)], "#D97706", -26),
        ([(0.170, 0.130), (0.200, 0.110), (0.295, 0.095)], "#2563EB", -16),
        ([(0.625, 0.455), (0.675, 0.435), (0.805, 0.415)], "#BE123C", 24),
    ]
    for coords, col, bend in landmarks:
        pts = [(b2[i][0] + coords[i][0] * b2[i][2], b2[i][1] + coords[i][1] * b2[i][3]) for i in range(3)]
        for i in range(2):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2 + bend
            parts.append(f'<path d="M {x0:.1f} {y0:.1f} Q {mx:.1f} {my:.1f} {x1:.1f} {y1:.1f}" fill="none" stroke="{col}" stroke-width="2.0" stroke-opacity="0.92"/>')
        for px, py in pts:
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.8" fill="{col}" stroke="#FFFFFF" stroke-width="1.3"/>')
    parts.append(f'<text x="{c2x+198}" y="{cy+156}" font-size="10" fill="#2B5B84" text-anchor="middle" class="italic">权重高度锁死于同名三维实体块（骰子、地球仪、模型），呈极尖锐稀疏</text>')

    draw_mini_matrix(c2x + 28, cy + 178, "epipolar", "#2B5B84")
    parts.append(f'<text x="{c2x+134}" y="{cy+193}" font-size="10.8" font-weight="700" fill="#1F242D">频谱与统计特征</text>')
    parts.append(f'<text x="{c2x+134}" y="{cy+212}" font-size="10" fill="#374151">• 有效秩陡升（L14 峰值 eRank = 379.4）</text>')
    parts.append(f'<text x="{c2x+134}" y="{cy+229}" font-size="10" fill="#374151">• 香农熵骤降至 0.545（尖锐集中）</text>')
    parts.append(f'<text x="{c2x+134}" y="{cy+246}" font-size="10" fill="#374151">• Top-16 仅占千分之一却汇集 46.5% 权重</text>')
    parts.append(f'<text x="{c2x+134}" y="{cy+263}" font-size="10" fill="#646D7A" class="italic">→ 不可低秩压缩，天然适配细粒度块稀疏</text>')

    parts.append(f'<rect x="{c2x+16}" y="{cy+306}" width="364" height="102" rx="6" fill="#FFFFFF" stroke="#2B5B84" stroke-width="1.2"/>')
    parts.append(f'<rect x="{c2x+16}" y="{cy+306}" width="6" height="102" rx="2" fill="#2B5B84"/>')
    parts.append(f'<text x="{c2x+34}" y="{cy+327}" font-size="11.5" font-weight="700" fill="#1F4A70">匹配算子：二维 Hilbert 块稀疏（Box-MSA2/DSA）</text>')
    parts.append(f'<text x="{c2x+34}" y="{cy+347}" font-size="10" fill="#374151">按二维 Hilbert 曲线构造 64-token 局部紧凑块，16 头独立</text>')
    parts.append(f'<text x="{c2x+34}" y="{cy+364}" font-size="10" fill="#374151">包围盒路由筛选恒定 Top-K 精确块，未选远景块经软池化</text>')
    parts.append(f'<text x="{c2x+34}" y="{cy+381}" font-size="10" fill="#374151">压缩为尾块（+log₂|b|），实现近似零精度损失的 O(N) 稀疏。</text>')

    # ---------- CARD 3: ZONE III FRAME-0 ANCHOR ----------
    c3x = c2x + cw_card + 22
    parts.append(f'<rect x="{c3x}" y="{cy}" width="{cw_card}" height="{ch_card}" rx="8" fill="#FEFDF9" stroke="#E9D3AD" stroke-width="1.2"/>')
    parts.append(f'<rect x="{c3x+14}" y="{cy+12}" width="368" height="28" rx="5" fill="#FBF0D9"/>')
    parts.append(f'<text x="{c3x+26}" y="{cy+30}" font-size="12" font-weight="700" fill="#8C5410">③ 深层首帧坐标锚定 · 1 层（L19 枢纽）</text>')
    b3 = draw_thumbnails(c3x, cy)
    # Highlight Frame 0 border in amber + arrows from View 1 & View 2 converging to Frame 0!
    parts.append(f'<rect x="{b3[0][0]-2}" y="{b3[0][1]-2}" width="{b3[0][2]+4}" height="{b3[0][3]+4}" rx="4" fill="none" stroke="#B4741B" stroke-width="2.2"/>')
    f0_cx, f0_cy = b3[0][0] + 0.50 * b3[0][2], b3[0][1] + 0.42 * b3[0][3]
    for src_box, dy_bend in [(b3[1], -28), (b3[2], -40)]:
        for fy in (0.30, 0.58):
            sx, sy = src_box[0] + 0.45 * src_box[2], src_box[1] + fy * src_box[3]
            mx, my = (sx + f0_cx) / 2, min(sy, f0_cy) + dy_bend
            parts.append(f'<path d="M {sx:.1f} {sy:.1f} Q {mx:.1f} {my:.1f} {f0_cx+12:.1f} {f0_cy:.1f}" fill="none" stroke="#B4741B" stroke-width="1.8" stroke-opacity="0.88" marker-end="url(#arrAmber)"/>')
            parts.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="3.0" fill="#B4741B" stroke="#FFFFFF" stroke-width="1"/>')
    parts.append(f'<circle cx="{f0_cx:.1f}" cy="{f0_cy:.1f}" r="5.5" fill="#B4741B" stroke="#FFFFFF" stroke-width="1.6"/>')
    parts.append(f'<text x="{c3x+198}" y="{cy+156}" font-size="10" fill="#8C5410" text-anchor="middle" class="italic">全部后续视角向第 0 帧集中投射注意力，校准统一世界坐标系</text>')

    draw_mini_matrix(c3x + 28, cy + 178, "anchor", "#B4741B")
    parts.append(f'<text x="{c3x+134}" y="{cy+193}" font-size="10.8" font-weight="700" fill="#1F242D">频谱与统计特征</text>')
    parts.append(f'<text x="{c3x+134}" y="{cy+212}" font-size="10" fill="#374151">• 有效秩虽回落（r₉₀ ≈ 2.0）</text>')
    parts.append(f'<text x="{c3x+134}" y="{cy+229}" font-size="10" fill="#374151">• 但首帧锚定质量飙升至全网最高 47.9%</text>')
    parts.append(f'<text x="{c3x+134}" y="{cy+246}" font-size="10" fill="#374151">• 注意力矩阵呈显著左侧参考帧竖带</text>')
    parts.append(f'<text x="{c3x+134}" y="{cy+263}" font-size="10" fill="#646D7A" class="italic">→ 若误归线性压缩将引发全局漂移</text>')

    parts.append(f'<rect x="{c3x+16}" y="{cy+306}" width="364" height="102" rx="6" fill="#FFFFFF" stroke="#B4741B" stroke-width="1.2"/>')
    parts.append(f'<rect x="{c3x+16}" y="{cy+306}" width="6" height="102" rx="2" fill="#B4741B"/>')
    parts.append(f'<text x="{c3x+34}" y="{cy+327}" font-size="11.5" font-weight="700" fill="#8C5410">路由决策：划入精确稀疏通道（共 8 层）</text>')
    parts.append(f'<text x="{c3x+34}" y="{cy+347}" font-size="10" fill="#374151">将 L19 纳入精确块稀疏通道并与每帧 5 个特殊锚定 Token</text>')
    parts.append(f'<text x="{c3x+34}" y="{cy+364}" font-size="10" fill="#374151">常驻保留协同，实证对照表明补入 L10/L16/L19 后长闭环</text>')
    parts.append(f'<text x="{c3x+34}" y="{cy+381}" font-size="10" fill="#374151">轨迹绝对误差 ATE 进一步大幅下降 61.9%。</text>')

    parts.append("</svg>")
    return render_svg_to_pdf("editorial_fig_attn_anatomy", W, H, "\n".join(parts))


# ==============================================================================
# FIGURE 2: ARCHITECTURE & GEOMETRIC INTUITION (BI-DELTA + 2D-HILBERT BOX-MSA2)
# ==============================================================================
def build_fig_architecture() -> Path:
    W, H = 1280, 790
    parts: list[str] = []
    parts.append(f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">')
    parts.append("""
    <defs>
      <marker id="aInk" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#4B5563"/>
      </marker>
      <marker id="aTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#2A7668"/>
      </marker>
      <marker id="aSteel" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#2B5B84"/>
      </marker>
      <marker id="aPlum" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#7C3A62"/>
      </marker>
    </defs>
    """)

    parts.append('<rect x="0" y="0" width="1280" height="790" fill="#FFFFFF"/>')
    parts.append('<text x="24" y="30" font-size="16" font-weight="700" fill="#1F242D">LinearVGGT 非对称双路架构与几何机理 · 闭式双向 Delta 注意力 + 二维 Hilbert 块稀疏</text>')
    parts.append('<text x="24" y="48" font-size="11.5" fill="#646D7A" class="italic">上路针对 16 个低秩弥散层消除背景键碰撞；下路针对 8 个高秩极线与锚定层实现硬件对齐的细粒度 O(N) 稀疏</text>')
    parts.append('<line x1="24" y1="58" x2="1256" y2="58" stroke="#E2E6EC" stroke-width="1.2"/>')

    # ==================== TOP HALF: BRANCH A (BI-DELTA) ====================
    parts.append('<rect x="24" y="72" width="1232" height="338" rx="9" fill="#FAFDFC" stroke="#BFE0D8" stroke-width="1.3"/>')
    parts.append('<rect x="38" y="84" width="445" height="26" rx="5" fill="#E4F3EE"/>')
    parts.append('<text x="50" y="101.5" font-size="12" font-weight="700" fill="#1E5F52">支路 A · 16 个低秩弥散层：原创闭式双向 Delta 注意力（Bi-Delta）</text>')
    parts.append('<text x="1240" y="101" font-size="10.5" fill="#2A7668" text-anchor="end" class="mono">O(L·D_f²) = O(N) · Cholesky &lt; 0.15 ms · 置换不变</text>')

    # Sub-panel A1: Key Collision vs Inverse-Gram Whitening (x=38..410, y=122..394)
    parts.append('<rect x="38" y="122" width="374" height="272" rx="7" fill="#FFFFFF" stroke="#D5E5E0" stroke-width="1"/>')
    parts.append('<circle cx="56" cy="140" r="9" fill="#2A7668"/><text x="56" y="143.5" font-size="10" font-weight="700" fill="#FFFFFF" text-anchor="middle">1</text>')
    parts.append('<text x="72" y="144" font-size="11.5" font-weight="700" fill="#1F242D">核心几何动机：背景键碰撞 vs. 逆 Gram 白化</text>')

    # Left circle: Hebbian additive collision
    cx1, cy1, rad = 128, 242, 66
    parts.append(f'<circle cx="{cx1}" cy="{cy1}" r="{rad}" fill="#FAF8F6" stroke="#E5E7EB" stroke-width="1" stroke-dasharray="3 2"/>')
    parts.append(f'<line x1="{cx1-rad}" y1="{cy1}" x2="{cx1+rad}" y2="{cy1}" stroke="#E5E7EB" stroke-width="0.7"/>')
    parts.append(f'<line x1="{cx1}" y1="{cy1-rad}" x2="{cx1}" y2="{cy1+rad}" stroke="#E5E7EB" stroke-width="0.7"/>')
    # Huge elongated gray wall cluster lobe
    parts.append(f'<ellipse cx="{cx1+24}" cy="{cy1-14}" rx="42" ry="13" transform="rotate(-26 {cx1+24} {cy1-14})" fill="#9CA3AF" fill-opacity="0.28" stroke="#6B7280" stroke-width="1.1"/>')
    for ang_deg, length in [(-34, 56), (-30, 62), (-26, 65), (-22, 60), (-18, 54), (-28, 58), (-24, 52)]:
        rad_a = math.radians(ang_deg)
        ex, ey = cx1 + length * math.cos(rad_a), cy1 + length * math.sin(rad_a)
        parts.append(f'<line x1="{cx1}" y1="{cy1}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="#6B7280" stroke-width="1.2" stroke-opacity="0.65"/>')
    # Tiny overwhelmed corner landmarks
    for ang_deg, length, col in [(130, 18, "#2563EB"), (65, 16, "#BE123C")]:
        rad_a = math.radians(ang_deg)
        ex, ey = cx1 + length * math.cos(rad_a), cy1 + length * math.sin(rad_a)
        parts.append(f'<line x1="{cx1}" y1="{cy1}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="{col}" stroke-width="2.2"/>')
        parts.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="2.6" fill="{col}"/>')
    parts.append(f'<text x="{cx1}" y="{cy1-72}" font-size="9.8" font-weight="700" fill="#6B7280" text-anchor="middle">加性 Hebbian 叠加（键碰撞）</text>')
    parts.append(f'<text x="{cx1+22}" y="{cy1-32}" font-size="8.6" fill="#4B5563">重复墙面×N</text>')
    parts.append(f'<text x="{cx1-18}" y="{cy1+32}" font-size="8.6" fill="#2563EB" text-anchor="middle">稀有角点被淹没</text>')

    # Arrow between left & right circles
    parts.append(f'<path d="M 200 242 L 234 242" stroke="#2A7668" stroke-width="1.8" marker-end="url(#aTeal)"/>')
    parts.append('<text x="217" y="232" font-size="9" font-weight="700" fill="#2A7668" text-anchor="middle">(G+Λ)⁻¹</text>')

    # Right circle: Inverse-Gram Whitened balanced space
    cx2, cy2 = 318, 242
    parts.append(f'<circle cx="{cx2}" cy="{cy2}" r="{rad}" fill="#F3FAF8" stroke="#BFE0D8" stroke-width="1.1"/>')
    parts.append(f'<circle cx="{cx2}" cy="{cy2}" r="42" fill="#2A7668" fill-opacity="0.10" stroke="#2A7668" stroke-width="1.1" stroke-dasharray="3 2"/>')
    parts.append(f'<line x1="{cx2-rad}" y1="{cy2}" x2="{cx2+rad}" y2="{cy2}" stroke="#DCECE7" stroke-width="0.7"/>')
    parts.append(f'<line x1="{cx2}" y1="{cy2-rad}" x2="{cx2}" y2="{cy2+rad}" stroke="#DCECE7" stroke-width="0.7"/>')
    # Compressed wall direction (1/count)
    for ang_deg, length in [(-30, 32), (-24, 34), (-20, 30)]:
        rad_a = math.radians(ang_deg)
        ex, ey = cx2 + length * math.cos(rad_a), cy2 + length * math.sin(rad_a)
        parts.append(f'<line x1="{cx2}" y1="{cy2}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="#6B7280" stroke-width="1.3"/>')
    # Restored full-strength geometric landmarks!
    for ang_deg, length, col in [(130, 50, "#2563EB"), (65, 48, "#BE123C"), (-115, 46, "#D97706")]:
        rad_a = math.radians(ang_deg)
        ex, ey = cx2 + length * math.cos(rad_a), cy2 + length * math.sin(rad_a)
        parts.append(f'<line x1="{cx2}" y1="{cy2}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="{col}" stroke-width="2.4"/>')
        parts.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="3.4" fill="{col}" stroke="#FFFFFF" stroke-width="0.9"/>')
    parts.append(f'<text x="{cx2}" y="{cy2-72}" font-size="9.8" font-weight="700" fill="#1E5F52" text-anchor="middle">Bi-Delta 逆 Gram 白化</text>')
    parts.append(f'<text x="{cx2+16}" y="{cy2-46}" font-size="8.4" fill="#4B5563">按 1/频次 抑制</text>')
    parts.append(f'<text x="{cx2-8}" y="{cy2+56}" font-size="8.6" font-weight="700" fill="#1E5F52" text-anchor="middle">稀有角点与相机锚点完整保留</text>')

    parts.append('<text x="225" y="346" font-size="9.5" fill="#4B5563" text-anchor="middle">去除逆 Gram 白化导致验证误差发散至 290.3；</text>')
    parts.append('<text x="225" y="363" font-size="9.5" fill="#1E5F52" font-weight="700" text-anchor="middle">闭式岭白化在弱纹理白墙场景一举反超原版 VGGT-1B</text>')

    # Sub-panel A2: Evolution from Causal DeltaNet/MesaNet -> Our Permutation-Invariant Bi-Delta (x=426..836)
    parts.append('<rect x="426" y="122" width="414" height="272" rx="7" fill="#FFFFFF" stroke="#D5E5E0" stroke-width="1"/>')
    parts.append('<circle cx="444" cy="140" r="9" fill="#2A7668"/><text x="444" y="143.5" font-size="10" font-weight="700" fill="#FFFFFF" text-anchor="middle">2</text>')
    parts.append('<text x="460" y="144" font-size="11.5" font-weight="700" fill="#1F242D">从因果 Delta Rule 坍缩至无序三维单步闭式解</text>')

    # Two muted causal comparison strips
    parts.append('<rect x="442" y="158" width="382" height="44" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.9"/>')
    parts.append('<text x="454" y="175" font-size="10" font-weight="700" fill="#475569">因果 DeltaNet / Gated DeltaNet（NeurIPS’24 / ICLR’25）</text>')
    parts.append('<text x="454" y="192" font-size="9.3" fill="#64748B">沿 1D 顺序执行单步在线 SGD：S_t = αS_{t-1} − βk_t(k_tᵀS_{t-1}−v_tᵀ) · 顺序依赖</text>')

    parts.append('<rect x="442" y="210" width="382" height="44" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.9"/>')
    parts.append('<text x="454" y="227" font-size="10" font-weight="700" fill="#475569">因果 MesaNet（ICLR’26）</text>')
    parts.append('<text x="454" y="244" font-size="9.3" fill="#64748B">沿前缀做多步共轭梯度 CG 迭代 + 指数遗忘 + 1D ShortConv + Headwise RMSNorm</text>')

    parts.append('<path d="M 633 255 L 633 272" stroke="#2A7668" stroke-width="1.8" marker-end="url(#aTeal)"/>')
    parts.append('<text x="644" y="267" font-size="8.8" font-weight="700" fill="#2A7668">无序多视角对称性：全局共享同一最优驻点</text>')

    # Highlighted Our Bi-Delta box
    parts.append('<rect x="442" y="276" width="382" height="106" rx="6" fill="#EEF8F5" stroke="#2A7668" stroke-width="1.5"/>')
    parts.append('<text x="454" y="295" font-size="10.8" font-weight="700" fill="#1E5F52">本文原创 · 闭式双向 Delta 注意力（Bi-Delta）</text>')
    parts.append('<rect x="454" y="303" width="358" height="40" rx="4" fill="#173330"/>')
    parts.append('<text x="633" y="319" font-size="8.3" fill="#A7F3D0" text-anchor="middle" class="mono">S* = (1/L·Φ(K)ᵀ diag(β) Φ(K) + Λ_h(L))⁻¹ (1/L·Φ(K)ᵀ diag(β) V_c)</text>')
    parts.append('<text x="633" y="335" font-size="8.6" fill="#FFFFFF" text-anchor="middle" class="mono">O  = (γ_h v̄_β + Φ(Q) S*) ⊙ (1 + tanh(MLP_gate(X)))</text>')
    parts.append('<text x="454" y="360" font-size="9.5" fill="#1F242D">• 零递归、零 CG 迭代、严格置换不变（单步 256×256 Cholesky &lt; 0.15 ms）</text>')
    parts.append('<text x="454" y="375" font-size="9.5" fill="#1F242D">• 彻底移除破坏无序性的 1D ShortConv 与破坏岭幅度的 Headwise RMSNorm</text>')

    # Sub-panel A3: 4 3D-specific constructs (x=854..1242)
    parts.append('<rect x="854" y="122" width="388" height="272" rx="7" fill="#FFFFFF" stroke="#D5E5E0" stroke-width="1"/>')
    parts.append('<circle cx="872" cy="140" r="9" fill="#2A7668"/><text x="872" y="143.5" font-size="10" font-weight="700" fill="#FFFFFF" text-anchor="middle">3</text>')
    parts.append('<text x="888" y="144" font-size="11.5" font-weight="700" fill="#1F242D">四项三维多视角专属构造与消融收益</text>')

    items_a3 = [
        ("双极 L₂-SiLU 映射 + 完整 2D RoPE", "Φ(x)=Norm₂([SiLU(z),SiLU(-z)]), D_f=256 保留符号几何", "#EBF5F2", "#1E5F52"),
        ("Universal Kriging 值中心化（V_c = V − v̄_β）", "先去加权均值再做岭求解，杜绝千帧外推向零收缩", "#EBF5F2", "#1E5F52"),
        ("长度自适应对角岭 Λ_h(L) = λ_h(L/L₀)^α", "在 N=12→1,000 跨 30× 外推中维持条件数平稳", "#EBF5F2", "#1E5F52"),
        ("反直觉移除 Headwise RMSNorm + 零初始化门", "保护闭式岭精确幅度：RelMSE 从 0.4395 骤降至 0.0309", "#FAF0F5", "#7C3A62"),
    ]
    for i, (t1, t2, bg, fg) in enumerate(items_a3):
        iy = 160 + i * 56
        parts.append(f'<rect x="868" y="{iy}" width="360" height="46" rx="5" fill="{bg}" stroke="{fg}" stroke-opacity="0.32" stroke-width="0.9"/>')
        parts.append(f'<text x="880" y="{iy+18}" font-size="10.2" font-weight="700" fill="{fg}">{t1}</text>')
        parts.append(f'<text x="880" y="{iy+35}" font-size="9.3" fill="#4B5563">{t2}</text>')

    # ==================== BOTTOM HALF: BRANCH B (2D HILBERT BOX-MSA2/DSA) ====================
    parts.append('<rect x="24" y="426" width="1232" height="342" rx="9" fill="#FAFBFD" stroke="#BDD3E6" stroke-width="1.3"/>')
    parts.append('<rect x="38" y="438" width="490" height="26" rx="5" fill="#E6F0F8"/>')
    parts.append('<text x="50" y="455.5" font-size="12" font-weight="700" fill="#1F4A70">支路 B · 8 个高秩极线与锚定层：二维 Hilbert 块稀疏注意力（Box-MSA2 / DSA）</text>')
    parts.append('<text x="1240" y="455" font-size="10.5" fill="#2B5B84" text-anchor="end" class="mono">64-Token Spatial Blocks · G=16 Heads · 恒定预算 K + 尾块</text>')

    # Sub-panel B1: ACTUAL 2D Hilbert curve on 8x8 patch grid + Special Anchor Tokens (x=38..396)
    parts.append('<rect x="38" y="476" width="362" height="278" rx="7" fill="#FFFFFF" stroke="#D1DFEC" stroke-width="1"/>')
    parts.append('<circle cx="56" cy="494" r="9" fill="#2B5B84"/><text x="56" y="497.5" font-size="10" font-weight="700" fill="#FFFFFF" text-anchor="middle">1</text>')
    parts.append('<text x="72" y="498" font-size="11.5" font-weight="700" fill="#1F242D">二维 Hilbert 空间分块与特殊 Token 隔离</text>')

    # Draw 8x8 Hilbert grid with 4 colored 4x4 spatial blocks!
    gx, gy, cell = 64, 524, 21.5
    q_fills = ["#E8F2FA", "#EBF7F4", "#FAF0F5", "#FDF5E6"]
    for d in range(64):
        hx, hy = hilbert_d2xy(8, d)
        blk = d // 16
        parts.append(f'<rect x="{gx+hx*cell:.1f}" y="{gy+hy*cell:.1f}" width="{cell-1.2:.1f}" height="{cell-1.2:.1f}" rx="2" fill="{q_fills[blk]}" stroke="#CBD5E1" stroke-width="0.6"/>')
    # Draw continuous Hilbert path
    h_pts = []
    for d in range(64):
        hx, hy = hilbert_d2xy(8, d)
        h_pts.append(f"{gx+(hx+0.5)*cell:.1f},{gy+(hy+0.5)*cell:.1f}")
    parts.append(f'<polyline points="{" ".join(h_pts)}" fill="none" stroke="#2B5B84" stroke-width="1.65" stroke-linejoin="round" stroke-linecap="round"/>')
    # Label 4 blocks
    parts.append(f'<text x="{gx+4*cell:.1f}" y="{gy+8*cell+16:.1f}" font-size="9.5" fill="#1F4A70" text-anchor="middle" font-weight="700">64-token 局部紧凑块（二维邻域连续）</text>')
    parts.append(f'<text x="{gx+4*cell:.1f}" y="{gy+8*cell+31:.1f}" font-size="8.8" fill="#646D7A" text-anchor="middle" class="italic">避免整帧粗粒度冗余与光栅行断裂</text>')

    # Special anchor tokens column on the right of Hilbert grid
    sx0 = 266
    parts.append(f'<rect x="{sx0}" y="524" width="116" height="170" rx="6" fill="#FEFBF3" stroke="#DFC089" stroke-width="1.1"/>')
    parts.append(f'<text x="{sx0+58}" y="544" font-size="9.8" font-weight="700" fill="#8C5410" text-anchor="middle">常驻锚定块</text>')
    for idx, tok_lbl in enumerate(["Camera Token", "Register 1", "Register 2", "Register 3", "Register 4"]):
        ty = 554 + idx * 24
        bg = "#FDE68A" if idx == 0 else "#FEF3C7"
        parts.append(f'<rect x="{sx0+10}" y="{ty}" width="96" height="19" rx="3" fill="{bg}" stroke="#D97706" stroke-width="0.7"/>')
        parts.append(f'<text x="{sx0+58}" y="{ty+12.8}" font-size="8.8" font-weight="700" fill="#78350F" text-anchor="middle">{tok_lbl}</text>')
    parts.append(f'<text x="{sx0+58}" y="685" font-size="8.4" fill="#8C5410" text-anchor="middle">始终免稀疏全连接</text>')

    # Sub-panel B2: Per-Head Box-Envelope Routing (x=414..814)
    parts.append('<rect x="414" y="476" width="400" height="278" rx="7" fill="#FFFFFF" stroke="#D1DFEC" stroke-width="1"/>')
    parts.append('<circle cx="432" cy="494" r="9" fill="#2B5B84"/><text x="432" y="497.5" font-size="10" font-weight="700" fill="#FFFFFF" text-anchor="middle">2</text>')
    parts.append('<text x="448" y="498" font-size="11.5" font-weight="700" fill="#1F242D">16 头独立解耦索引与无 exp 包围盒路由</text>')

    # Box-Envelope geometric schematic inside B2
    parts.append('<rect x="430" y="514" width="174" height="122" rx="5" fill="#FAFBFD" stroke="#CBD5E1" stroke-width="0.9"/>')
    parts.append('<text x="517" y="530" font-size="9.2" font-weight="700" fill="#475569" text-anchor="middle">块内 2D RoPE 键向量包络</text>')
    # Axis & bounding box [k_min, k_max]
    ox, oy = 517, 586
    parts.append(f'<line x1="444" y1="{oy}" x2="590" y2="{oy}" stroke="#CBD5E1" stroke-width="0.8"/>')
    parts.append(f'<line x1="{ox}" y1="538" x2="{ox}" y2="628" stroke="#CBD5E1" stroke-width="0.8"/>')
    # Bounding box rectangle
    parts.append('<rect x="472" y="550" width="90" height="66" rx="2" fill="#2B5B84" fill-opacity="0.10" stroke="#2B5B84" stroke-width="1.4" stroke-dasharray="4 2"/>')
    # Scatter rotated keys inside box
    for kx, ky in [(480, 560), (552, 558), (546, 608), (484, 605), (502, 574), (532, 594), (512, 556), (528, 610)]:
        parts.append(f'<circle cx="{kx}" cy="{ky}" r="2.7" fill="#3B6E9C"/>')
    # Cancelled mean near origin (red X)
    parts.append(f'<circle cx="{ox}" cy="{oy}" r="4.0" fill="#FEE2E2" stroke="#BE123C" stroke-width="1.2"/>')
    parts.append(f'<text x="{ox}" y="{oy+14}" font-size="7.9" fill="#BE123C" text-anchor="middle">均值相消 ≈ 0</text>')
    parts.append('<text x="564" y="553" font-size="8.3" font-weight="700" fill="#2B5B84">k_max</text>')
    parts.append('<text x="444" y="622" font-size="8.3" font-weight="700" fill="#2B5B84">k_min</text>')

    # Right side of B2: 16-head decoupled scoring equation + gain
    parts.append('<rect x="614" y="514" width="186" height="122" rx="5" fill="#F4F8FC" stroke="#BDD3E6" stroke-width="0.9"/>')
    parts.append('<text x="707" y="532" font-size="9.6" font-weight="700" fill="#1F4A70" text-anchor="middle">逐头独立路由（G = 16）</text>')
    # 16 tiny colored head pills
    for h in range(16):
        px = 626 + (h % 8) * 20.5
        py = 543 + (h // 8) * 20
        col = "#2B5B84" if h % 3 == 0 else ("#3B7A9E" if h % 3 == 1 else "#5B94B8")
        parts.append(f'<rect x="{px:.1f}" y="{py:.1f}" width="17" height="14" rx="2.5" fill="{col}"/>')
        parts.append(f'<text x="{px+8.5:.1f}" y="{py+10:.1f}" font-size="7.5" fill="#FFFFFF" text-anchor="middle" class="mono">{h}</text>')
    parts.append('<text x="707" y="598" font-size="8.8" fill="#374151" text-anchor="middle">每头独享 d_idx=32 索引分支</text>')
    parts.append('<text x="707" y="613" font-size="8.8" fill="#374151" text-anchor="middle">保留各头极线视角分工</text>')
    parts.append('<text x="707" y="628" font-size="9" font-weight="700" fill="#1E5F52" text-anchor="middle">较 G=4 共享净胜 +29.6 pp</text>')

    # Equation strip at bottom of B2
    parts.append('<rect x="430" y="648" width="370" height="44" rx="5" fill="#172A3E"/>')
    parts.append('<text x="615" y="666" font-size="8.6" fill="#93C5FD" text-anchor="middle" class="mono">S_blk = s₁·max(q̃ᵀk̃) + s₂·[ReLU(q),ReLU(−q)][k_max,−k_min]ᵀ + b</text>')
    parts.append('<text x="615" y="683" font-size="9.2" fill="#E2E8F0" text-anchor="middle">纯 BF16 Tensor Core 矩阵乘算出精确包围盒上界，零 exp 路由开销</text>')
    parts.append('<text x="615" y="714" font-size="9.4" fill="#4B5563" text-anchor="middle">结合查询分块流式路由（逐比特一致率 1.000000），</text>')
    parts.append('<text x="615" y="730" font-size="9.4" fill="#1F4A70" font-weight="700" text-anchor="middle">千帧路由峰值显存由 38 GB 压降至 1.1 GB</text>')

    # Sub-panel B3: Hybrid Exact Top-K + Compressed Tail + Paired Triton Tiling (x=828..1242)
    parts.append('<rect x="828" y="476" width="414" height="278" rx="7" fill="#FFFFFF" stroke="#D1DFEC" stroke-width="1"/>')
    parts.append('<circle cx="846" cy="494" r="9" fill="#2B5B84"/><text x="846" y="497.5" font-size="10" font-weight="700" fill="#FFFFFF" text-anchor="middle">3</text>')
    parts.append('<text x="862" y="498" font-size="11.5" font-weight="700" fill="#1F242D">恒定预算精确块 + 压缩尾块 → 成对 Triton 核</text>')

    # Visual block strip (Exact Top-K vs Compressed Tail)
    parts.append('<text x="844" y="525" font-size="9.5" font-weight="700" fill="#374151">每个查询块面对的全部空间键值块（千帧约 1.6 万块）：</text>')
    selected_idx = {0, 2, 5, 6, 10, 14}
    for b in range(16):
        bx = 844 + b * 23.6
        if b in selected_idx:
            parts.append(f'<rect x="{bx:.1f}" y="534" width="20.5" height="26" rx="3" fill="#2B5B84"/>')
            parts.append(f'<text x="{bx+10.2:.1f}" y="550.5" font-size="8" font-weight="700" fill="#FFFFFF" text-anchor="middle">精确</text>')
        else:
            parts.append(f'<rect x="{bx:.1f}" y="534" width="20.5" height="26" rx="3" fill="#E6F4F0" stroke="#78B2A5" stroke-width="0.9"/>')
            parts.append(f'<text x="{bx+10.2:.1f}" y="550.5" font-size="8" fill="#1E5F52" text-anchor="middle">尾</text>')

    # Two flowing arrows into Exact branch & Compressed Tail branch
    parts.append('<path d="M 935 562 L 935 588" stroke="#2B5B84" stroke-width="1.6" marker-end="url(#aSteel)"/>')
    parts.append('<path d="M 1128 562 L 1128 588" stroke="#2A7668" stroke-width="1.6" marker-end="url(#aTeal)"/>')

    parts.append('<rect x="844" y="592" width="184" height="62" rx="5" fill="#EFF5FA" stroke="#2B5B84" stroke-width="1.1"/>')
    parts.append('<text x="936" y="611" font-size="10" font-weight="700" fill="#1F4A70" text-anchor="middle">恒定 Top-K 精确块</text>')
    parts.append('<text x="936" y="627" font-size="9" fill="#374151" text-anchor="middle">K = 528（标准）/ 400（极速）</text>')
    parts.append('<text x="936" y="642" font-size="8.6" fill="#646D7A" text-anchor="middle">全 64-token 精确极线匹配</text>')

    parts.append('<rect x="1040" y="592" width="186" height="62" rx="5" fill="#EEF8F5" stroke="#2A7668" stroke-width="1.1"/>')
    parts.append('<text x="1133" y="611" font-size="10" font-weight="700" fill="#1E5F52" text-anchor="middle">未选块 → 压缩尾块</text>')
    parts.append('<text x="1133" y="627" font-size="9" fill="#374151" text-anchor="middle">学习式 Softmax 池化为 1 向量</text>')
    parts.append('<text x="1133" y="642" font-size="8.6" fill="#1E5F52" text-anchor="middle">精确对数权重 + log₂|b|</text>')

    # Merge into Paired 128-row Triton kernel
    parts.append('<path d="M 936 654 L 936 670 L 1035 670 L 1035 680" fill="none" stroke="#2B5B84" stroke-width="1.5" marker-end="url(#aSteel)"/>')
    parts.append('<path d="M 1133 654 L 1133 670 L 1035 670" fill="none" stroke="#2A7668" stroke-width="1.5"/>')

    parts.append('<rect x="844" y="684" width="382" height="56" rx="6" fill="#1F2937"/>')
    parts.append('<text x="1035" y="704" font-size="10.5" font-weight="700" fill="#93C5FD" text-anchor="middle">硬件对齐成对查询块稀疏 Triton FA2 内核（BLOCK_M = 128）</text>')
    parts.append('<text x="1035" y="722" font-size="9.2" fill="#E5E7EB" text-anchor="middle">相邻 64-token 查询块成对合并加载 · KV 带宽减半 · 算术强度翻倍 · L2 索引排序</text>')

    parts.append("</svg>")
    return render_svg_to_pdf("editorial_fig_architecture", W, H, "\n".join(parts))


# ==============================================================================
# FIGURE 3: 3-COLUMN TWO-STAGE DECOUPLED DISTILLATION & HARDWARE DEPLOYMENT
# (Inspired directly by User Reference Image 3!)
# ==============================================================================
def build_fig_distill_pipeline() -> Path:
    W, H = 1280, 590
    parts: list[str] = []
    parts.append(f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">')
    parts.append("""
    <defs>
      <marker id="dTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#2A7668"/>
      </marker>
      <marker id="dPlum" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#7C3A62"/>
      </marker>
      <marker id="dSteel" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#2B5B84"/>
      </marker>
      <marker id="dRed" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#B84A39"/>
      </marker>
    </defs>
    """)

    parts.append('<rect x="0" y="0" width="1280" height="590" fill="#FFFFFF"/>')
    parts.append('<text x="24" y="30" font-size="16" font-weight="700" fill="#1F242D">参数高效的两阶段零泄露无标注蒸馏与推理部署管线</text>')
    parts.append('<text x="24" y="48" font-size="11.5" fill="#646D7A" class="italic">全程仅使用场景物理隔离的纯 RGB 图像（0 位姿/深度真值），单卡 A800 总耗时 ~1.8 小时，仅微调 0.79% 参数（44.6 MB 增量权重）</text>')
    parts.append('<line x1="24" y1="58" x2="1256" y2="58" stroke="#E2E6EC" stroke-width="1.2"/>')

    col_w = 396
    col_y = 74
    col_h = 496

    # ==================== COLUMN 1: STAGE 1A (BI-DELTA ATTENTION TRANSFER) ====================
    x1 = 24
    parts.append(f'<rect x="{x1}" y="{col_y}" width="{col_w}" height="{col_h}" rx="8" fill="#FAFDFC" stroke="#C5E2DA" stroke-width="1.2"/>')
    parts.append(f'<rect x="{x1+14}" y="{col_y+12}" width="368" height="30" rx="5" fill="#E3F3EE"/>')
    parts.append(f'<text x="{x1+198}" y="{col_y+31.5}" font-size="12.2" font-weight="700" fill="#1E5F52" text-anchor="middle">阶段一 (A) · 多长度 Bi-Delta 注意力迁移</text>')

    # Multi-length view stack pills
    parts.append(f'<text x="{x1+198}" y="{col_y+62}" font-size="10" fill="#4B5563" text-anchor="middle">无标注多视角变长采样（学会自适应调节岭正则 Λ_h(L)）</text>')
    for i, n_lbl in enumerate(["N = 12", "N = 20", "N = 28", "N = 36"]):
        px = x1 + 36 + i * 84
        parts.append(f'<rect x="{px}" y="{col_y+72}" width="72" height="24" rx="4" fill="#FFFFFF" stroke="#2A7668" stroke-width="1"/>')
        parts.append(f'<text x="{px+36}" y="{col_y+88}" font-size="10" font-weight="700" fill="#1E5F52" text-anchor="middle" class="mono">{n_lbl}</text>')

    # Teacher vs Student parallel blocks
    parts.append(f'<path d="M {x1+120} {col_y+98} L {x1+120} {col_y+124}" stroke="#6B7280" stroke-width="1.4" marker-end="url(#dTeal)"/>')
    parts.append(f'<path d="M {x1+276} {col_y+98} L {x1+276} {col_y+124}" stroke="#2A7668" stroke-width="1.4" marker-end="url(#dTeal)"/>')

    parts.append(f'<rect x="{x1+28}" y="{col_y+128}" width="160" height="62" rx="6" fill="#F3F4F6" stroke="#9CA3AF" stroke-width="1.1"/>')
    parts.append(f'<text x="{x1+108}" y="{col_y+149}" font-size="10.5" font-weight="700" fill="#374151" text-anchor="middle">冻结教师 VGGT-1B</text>')
    parts.append(f'<text x="{x1+108}" y="{col_y+166}" font-size="9.2" fill="#6B7280" text-anchor="middle">16 层精确 Softmax</text>')
    parts.append(f'<text x="{x1+108}" y="{col_y+180}" font-size="8.8" fill="#6B7280" text-anchor="middle" class="mono">O_teacher (frozen)</text>')

    parts.append(f'<rect x="{x1+208}" y="{col_y+128}" width="160" height="62" rx="6" fill="#EEF8F5" stroke="#2A7668" stroke-width="1.4"/>')
    parts.append(f'<text x="{x1+288}" y="{col_y+149}" font-size="10.5" font-weight="700" fill="#1E5F52" text-anchor="middle">学生 Bi-Delta 支路</text>')
    parts.append(f'<text x="{x1+288}" y="{col_y+166}" font-size="9.2" fill="#2A7668" text-anchor="middle">仅训 16 层核映射（8.8M）</text>')
    parts.append(f'<text x="{x1+288}" y="{col_y+180}" font-size="8.8" fill="#1E5F52" text-anchor="middle" class="mono">O_student (D_f=256)</text>')

    # Bidirectional matching loss box
    parts.append(f'<path d="M {x1+108} {col_y+190} L {x1+108} {col_y+212} L {x1+198} {col_y+212} L {x1+198} {col_y+224}" fill="none" stroke="#6B7280" stroke-width="1.3"/>')
    parts.append(f'<path d="M {x1+288} {col_y+190} L {x1+288} {col_y+212} L {x1+198} {col_y+212}" fill="none" stroke="#2A7668" stroke-width="1.3"/>')
    parts.append(f'<rect x="{x1+36}" y="{col_y+226}" width="324" height="44" rx="5" fill="#FFFFFF" stroke="#2A7668" stroke-width="1.1"/>')
    parts.append(f'<text x="{x1+198}" y="{col_y+244}" font-size="10.2" font-weight="700" fill="#1E5F52" text-anchor="middle">逐层投影前注意力迁移损失</text>')
    parts.append(f'<text x="{x1+198}" y="{col_y+261}" font-size="9.6" fill="#374151" text-anchor="middle" class="mono">L_attn = RelMSE(O_S, O_T) + 0.05 · L1(O_S, O_T)</text>')

    # Miniature visual convergence bars (editorial diagnostic!)
    parts.append(f'<rect x="{x1+28}" y="{col_y+288}" width="340" height="190" rx="6" fill="#FFFFFF" stroke="#D5E5E0" stroke-width="1"/>')
    parts.append(f'<text x="{x1+42}" y="{col_y+308}" font-size="10.2" font-weight="700" fill="#1F242D">阶段一迁移误差收敛对比（Val Rel-MSE ↓）</text>')
    mini_bars = [
        ("Bi-Delta + RMSNorm", 0.4395, 228, "#C2604F"),
        ("加性线性核 PolaFormer", 0.2385, 132, "#9CA3AF"),
        ("单长度 Bi-Delta (128)", 0.0533, 36, "#5B8DB8"),
        ("多长度 Bi-Delta (256)", 0.0309, 22, "#2A7668"),
    ]
    for i, (lbl, val, bw_px, col) in enumerate(mini_bars):
        by = col_y + 324 + i * 33
        parts.append(f'<text x="{x1+42}" y="{by+10}" font-size="9.2" fill="#374151">{lbl}</text>')
        parts.append(f'<rect x="{x1+42}" y="{by+14}" width="{bw_px}" height="10" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{x1+48+bw_px}" y="{by+22.5}" font-size="9.2" font-weight="700" fill="{col}" class="mono">{val:.4f}</text>')
    parts.append(f'<text x="{x1+198}" y="{col_y+468}" font-size="9.4" font-weight="700" fill="#1E5F52" text-anchor="middle">单卡 11.9 min · 较加性线性核降误 7.72×（Cos 0.985）</text>')

    # ==================== COLUMN 2: STAGE 1B (PER-HEAD INDEX KL DISTILLATION) ====================
    x2 = x1 + col_w + 22
    parts.append(f'<rect x="{x2}" y="{col_y}" width="{col_w}" height="{col_h}" rx="8" fill="#FDFBFC" stroke="#E4CBD8" stroke-width="1.2"/>')
    parts.append(f'<rect x="{x2+14}" y="{col_y+12}" width="368" height="30" rx="5" fill="#F6E8F0"/>')
    parts.append(f'<text x="{x2+198}" y="{col_y+31.5}" font-size="12.2" font-weight="700" fill="#7C3A62" text-anchor="middle">阶段一 (B) · 逐头块索引 KL 蒸馏</text>')

    parts.append(f'<text x="{x2+198}" y="{col_y+62}" font-size="10" fill="#4B5563" text-anchor="middle">冻结全部主干，仅监督 8 层 × 16 头轻量路由分支（1.1M）</text>')

    # Token-block logit comparison strips (directly echoing Reference Image 3!)
    parts.append(f'<rect x="{x2+26}" y="{col_y+74}" width="344" height="150" rx="6" fill="#FFFFFF" stroke="#E4CBD8" stroke-width="1"/>')
    parts.append(f'<text x="{x2+198}" y="{col_y+93}" font-size="10" font-weight="700" fill="#8C5410" text-anchor="middle">教师精确块最大分布 p_T（片上 SRAM 块最大核）</text>')
    t_vals = ["0.91", "0.03", "0.78", "0.02", "0.64", "0.05", "0.85"]
    s_vals = ["0.88", "0.04", "0.75", "0.03", "0.61", "0.06", "0.82"]
    for i in range(7):
        bx = x2 + 40 + i * 45.5
        t_hi = float(t_vals[i]) > 0.5
        parts.append(f'<rect x="{bx:.1f}" y="{col_y+102}" width="39" height="26" rx="3.5" fill="{"#FEF3C7" if t_hi else "#F8FAFC"}" stroke="{"#B4741B" if t_hi else "#CBD5E1"}" stroke-width="1.1"/>')
        parts.append(f'<text x="{bx+19.5:.1f}" y="{col_y+119}" font-size="9.5" font-weight="700" fill="{"#92400E" if t_hi else "#94A3B8"}" text-anchor="middle" class="mono">{t_vals[i]}</text>')
        # vertical double arrow
        parts.append(f'<line x1="{bx+19.5:.1f}" y1="{col_y+131}" x2="{bx+19.5:.1f}" y2="{col_y+155}" stroke="#7C3A62" stroke-width="1.2" stroke-dasharray="2 2"/>')
        parts.append(f'<rect x="{bx:.1f}" y="{col_y+158}" width="39" height="26" rx="3.5" fill="{"#F6E8F0" if t_hi else "#F8FAFC"}" stroke="{"#7C3A62" if t_hi else "#CBD5E1"}" stroke-width="1.1"/>')
        parts.append(f'<text x="{bx+19.5:.1f}" y="{col_y+175}" font-size="9.5" font-weight="700" fill="{"#7C3A62" if t_hi else "#94A3B8"}" text-anchor="middle" class="mono">{s_vals[i]}</text>')
    parts.append(f'<text x="{x2+198}" y="{col_y+207}" font-size="10" font-weight="700" fill="#7C3A62" text-anchor="middle">学生 16 头 Box-Envelope 路由预测 p_S</text>')

    # KL Bell-Curve Distribution schematic (echoing Reference Image 3 bottom-right!)
    parts.append(f'<rect x="{x2+26}" y="{col_y+240}" width="344" height="176" rx="6" fill="#FFFFFF" stroke="#E4CBD8" stroke-width="1"/>')
    parts.append(f'<text x="{x2+198}" y="{col_y+260}" font-size="10.2" font-weight="700" fill="#1F242D" text-anchor="middle">块级重要度分布对齐（DSA KL 散度）</text>')
    # Axes
    parts.append(f'<line x1="{x2+54}" y1="{col_y+360}" x2="{x2+342}" y2="{col_y+360}" stroke="#94A3B8" stroke-width="1"/>')
    # Teacher Gaussian curve (warm amber)
    pts_t, pts_s = [], []
    for k in range(60):
        u = k / 59.0
        px = x2 + 64 + u * 268
        gt = 0.85 * math.exp(-((u - 0.36) ** 2) / 0.012) + 0.45 * math.exp(-((u - 0.72) ** 2) / 0.018)
        gs = 0.78 * math.exp(-((u - 0.41) ** 2) / 0.015) + 0.40 * math.exp(-((u - 0.69) ** 2) / 0.020)
        pts_t.append(f"{px:.1f},{col_y+360 - gt*78:.1f}")
        pts_s.append(f"{px:.1f},{col_y+360 - gs*78:.1f}")
    parts.append(f'<polygon points="{x2+64},{col_y+360} {" ".join(pts_t)} {x2+332},{col_y+360}" fill="#B4741B" fill-opacity="0.14"/>')
    parts.append(f'<polyline points="{" ".join(pts_t)}" fill="none" stroke="#B4741B" stroke-width="2"/>')
    parts.append(f'<polygon points="{x2+64},{col_y+360} {" ".join(pts_s)} {x2+332},{col_y+360}" fill="#7C3A62" fill-opacity="0.16"/>')
    parts.append(f'<polyline points="{" ".join(pts_s)}" fill="none" stroke="#7C3A62" stroke-width="2" stroke-dasharray="5 2"/>')
    parts.append(f'<text x="{x2+110}" y="{col_y+282}" font-size="9" font-weight="700" fill="#B4741B">教师分布 p_T</text>')
    parts.append(f'<text x="{x2+262}" y="{col_y+294}" font-size="9" font-weight="700" fill="#7C3A62">学生路由 p_S</text>')
    parts.append(f'<text x="{x2+198}" y="{col_y+386}" font-size="10" fill="#7C3A62" font-weight="700" text-anchor="middle" class="mono">L_idx = D_KL( p_T(b) || p_S(b) )</text>')
    parts.append(f'<text x="{x2+198}" y="{col_y+404}" font-size="9.2" fill="#4B5563" text-anchor="middle">验证集 KL 散度：0.8494 → 0.3108（单卡 3.5 min）</text>')

    parts.append(f'<rect x="{x2+26}" y="{col_y+428}" width="344" height="50" rx="5" fill="#F6E8F0"/>')
    parts.append(f'<text x="{x2+198}" y="{col_y+449}" font-size="9.8" font-weight="700" fill="#7C3A62" text-anchor="middle">关键价值：零端到端微调前即锁定高命中极线块</text>')
    parts.append(f'<text x="{x2+198}" y="{col_y+466}" font-size="9.2" fill="#4B5563" text-anchor="middle">为阶段二解耦路由奠定稳定初始化，杜绝联合训练崩溃</text>')

    # ==================== COLUMN 3: STAGE 2 (DECOUPLED LORA + TRITON DEPLOYMENT) ====================
    x3 = x2 + col_w + 22
    parts.append(f'<rect x="{x3}" y="{col_y}" width="{col_w}" height="{col_h}" rx="8" fill="#FAFBFD" stroke="#BDD3E6" stroke-width="1.2"/>')
    parts.append(f'<rect x="{x3+14}" y="{col_y+12}" width="368" height="30" rx="5" fill="#E6F0F8"/>')
    parts.append(f'<text x="{x3+198}" y="{col_y+31.5}" font-size="12.2" font-weight="700" fill="#1F4A70" text-anchor="middle">阶段二 · 解耦路由轻度精调与硬件部署</text>')

    # Assembled student diagram with explicit red stop-grad scissor barrier!
    parts.append(f'<rect x="{x3+26}" y="{col_y+56}" width="344" height="178" rx="6" fill="#FFFFFF" stroke="#D1DFEC" stroke-width="1"/>')
    parts.append(f'<text x="{x3+198}" y="{col_y+75}" font-size="10.2" font-weight="700" fill="#1F242D" text-anchor="middle">组装全网：16L Bi-Delta + 8L 块稀疏（压缩尾块开启）</text>')

    # Two boxes inside: Trainable LoRA + Bi-Delta vs Detached Index Router
    parts.append(f'<rect x="{x3+40}" y="{col_y+88}" width="152" height="54" rx="5" fill="#EFF5FA" stroke="#2B5B84" stroke-width="1.2"/>')
    parts.append(f'<text x="{x3+116}" y="{col_y+108}" font-size="9.8" font-weight="700" fill="#1F4A70" text-anchor="middle">Bi-Delta + 轻量 LoRA</text>')
    parts.append(f'<text x="{x3+116}" y="{col_y+124}" font-size="8.8" fill="#374151" text-anchor="middle">r=8 · lr=4×10⁻⁵ · 仅 0.79%</text>')

    parts.append(f'<rect x="{x3+204}" y="{col_y+88}" width="152" height="54" rx="5" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1.1" stroke-dasharray="4 2"/>')
    parts.append(f'<text x="{x3+280}" y="{col_y+108}" font-size="9.8" font-weight="700" fill="#475569" text-anchor="middle">8L 逐头路由索引分支</text>')
    parts.append(f'<text x="{x3+280}" y="{col_y+124}" font-size="8.8" fill="#B84A39" font-weight="700" text-anchor="middle">✂ stop-grad 阻断漂移</text>')

    # Gradient arrows from 4 multi-task geometric heads
    parts.append(f'<path d="M {x3+116} {col_y+170} L {x3+116} {col_y+146}" stroke="#2B5B84" stroke-width="1.8" marker-end="url(#dSteel)"/>')
    parts.append(f'<path d="M {x3+280} {col_y+170} L {x3+280} {col_y+152}" stroke="#B84A39" stroke-width="1.6" stroke-dasharray="3 2"/>')
    parts.append(f'<line x1="{x3+266}" y1="{col_y+152}" x2="{x3+294}" y2="{col_y+152}" stroke="#B84A39" stroke-width="2.2"/>')

    # 4 geometric supervision pills
    for i, head_lbl in enumerate(["相机位姿", "对数深度", "三维点云", "置信度/特征"]):
        hx = x3 + 38 + i * 81
        parts.append(f'<rect x="{hx}" y="{col_y+174}" width="74" height="24" rx="4" fill="#EEF8F5" stroke="#2A7668" stroke-width="0.9"/>')
        parts.append(f'<text x="{hx+37}" y="{col_y+190}" font-size="8.8" font-weight="700" fill="#1E5F52" text-anchor="middle">{head_lbl}</text>')
    parts.append(f'<text x="{x3+198}" y="{col_y+220}" font-size="9" fill="#4B5563" text-anchor="middle">对齐冻结教师 VGGT-1B 几何输出（单卡 93.7 min）</text>')

    # Downward arrow to deployment
    parts.append(f'<path d="M {x3+198} {col_y+236} L {x3+198} {col_y+260}" stroke="#2B5B84" stroke-width="1.8" marker-end="url(#dSteel)"/>')
    parts.append(f'<text x="{x3+208}" y="{col_y+252}" font-size="8.8" font-weight="700" fill="#2B5B84">离线折叠 LoRA（零推理开销）</text>')

    # Hardware-aligned Triton v4 deployment stack
    parts.append(f'<rect x="{x3+26}" y="{col_y+264}" width="344" height="148" rx="6" fill="#192330"/>')
    parts.append(f'<text x="{x3+198}" y="{col_y+286}" font-size="10.8" font-weight="700" fill="#93C5FD" text-anchor="middle">硬件对齐五核 Ampere Triton 推理栈</text>')
    hw_items = [
        ("L2 驻留三核 Bi-Delta", "单层 126 ms · 提速 35.2×"),
        ("成对 BM=128 块稀疏 FA2", "带宽减半 · 算术强度翻倍"),
        ("分块流式低显存路由", "逐比特一致 · 节省 37 GB"),
    ]
    for i, (h1, h2) in enumerate(hw_items):
        hy = col_y + 298 + i * 34
        parts.append(f'<rect x="{x3+40}" y="{hy}" width="316" height="26" rx="4" fill="#253447"/>')
        parts.append(f'<text x="{x3+52}" y="{hy+16.5}" font-size="9.4" font-weight="700" fill="#F8FAFC">{h1}</text>')
        parts.append(f'<text x="{x3+344}" y="{hy+16.5}" font-size="9.2" fill="#5EEAD4" text-anchor="end" class="mono">{h2}</text>')

    # Final bottom badge
    parts.append(f'<rect x="{x3+26}" y="{col_y+428}" width="344" height="50" rx="5" fill="#E6F0F8"/>')
    parts.append(f'<text x="{x3+198}" y="{col_y+449}" font-size="10" font-weight="700" fill="#1F4A70" text-anchor="middle">单组 44.6 MB 权重 · 零重训双预算切换</text>')
    parts.append(f'<text x="{x3+198}" y="{col_y+466}" font-size="9.4" fill="#1E5F52" font-weight="700" text-anchor="middle">千帧端到端 13.68×–14.54× · 7 场景均值反超原版</text>')

    # Inter-column connecting arrows
    parts.append(f'<path d="M {x1+col_w+2} {col_y+250} L {x2-2} {col_y+250}" stroke="#94A3B8" stroke-width="1.8" marker-end="url(#dPlum)"/>')
    parts.append(f'<path d="M {x2+col_w+2} {col_y+250} L {x3-2} {col_y+250}" stroke="#94A3B8" stroke-width="1.8" marker-end="url(#dSteel)"/>')

    parts.append("</svg>")
    return render_svg_to_pdf("editorial_fig_distill_pipeline", W, H, "\n".join(parts))


def main() -> None:
    outs = [
        build_fig_attn_anatomy(),
        build_fig_architecture(),
        build_fig_distill_pipeline(),
    ]
    for p in outs:
        print(f"Generated {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
