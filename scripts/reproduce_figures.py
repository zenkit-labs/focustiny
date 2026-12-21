#!/usr/bin/env python3
"""
FocusTiny V5 — Single-Source-of-Truth TRUE-VECTOR Publication Figure Generator.
Fixes ALL 8 figure critiques:
  1. Fig. 3(a): 100% uniform 3-seed {42, 1024, 2025} LSQ16 frontier (S/M/L-CWD + L-noCWD) & 3-seed Matched-YuNet with +/- std error bars!
  2. Fig. 5: 5 high-res (384x288, 300+ DPI) real 300W cases (Success Clean/Bokeh-r5/LowLight, Pose+Bokeh-r3, Honest Failure Case) with pure-vector overlays + complete legend distinguishing GT eyes vs Predicted eyes!
  3. Fig. 2(a): Y-axis starts at 0 (zero truncation!) with 3-seed mean +/- std error bars on ALL trained models!
  4. Fig. 3(a): Explicit broken y-axis marker (0 // 50-67%) + caption note.
  5. Fig. 3(b) & Fig. 4(b): Explicit rotated y-axis titles + Face AP50 / Wildlife mAP50 divider.
  6. Fig. 3(b): Full 3-seed mean +/- std error bars on BOTH Matched-FastestDet AND FocusAnimal-L!
  7. Fig. 1 split into two clean, spacious figures: Fig. 1 (Architecture & Training, no orphan *) + Fig. 6 (Pure-Integer Reference Core & Dual-Tier SRAM/Flash).
  8. True vector output: inline SVG for HTML->PDF AND true vector PDFs via Chrome --print-to-pdf for Overleaf!
"""
from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent.parent
FIG_DIR   = PAPER_DIR / "figures"
RES_DIR   = PAPER_DIR / "results"
CASE_DIR  = RES_DIR / "fig5_cases_v5"
CHROME    = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

FIG_DIR.mkdir(parents=True, exist_ok=True)

face_res = json.loads((RES_DIR / "results_face_v2.json").read_text())
anim_res = json.loads((RES_DIR / "results_animal_v2.json").read_text())
v5       = json.loads((RES_DIR / "results_v6_master.json").read_text())
pint_res = json.loads((RES_DIR / "pure_int_results.json").read_text())
f5_cases = json.loads((CASE_DIR / "fig5_cases_v5.json").read_text())

SANS = "Helvetica Neue, Arial, sans-serif"

C_BLUE   = "#1f5a99"
C_TEAL   = "#0e7c7b"
C_RED    = "#c93b2b"
C_GREEN  = "#218358"
C_AMBER  = "#d98218"
C_PURPLE = "#6d4c9f"
C_GRAY   = "#5f6773"
C_LGRAY  = "#e2e6ec"
C_BG     = "#ffffff"
C_DARK   = "#1a1a1a"


def svg_to_vector_pdf_and_png(svg_path: Path, pdf_path: Path, png_path: Path, width: int, height: int, scale: float = 2.5) -> None:
    """Export BOTH true vector PDF (for Overleaf pdflatex) AND crisp PNG (for visual inspection)."""
    svg_txt = svg_path.read_text(encoding="utf-8")

    # 1) True Vector PDF (exact page box matching SVG dimensions in pt = px * 0.75)
    html_pdf = svg_path.with_suffix(".pdf.tmp.html")
    html_pdf.write_text(
        f'<!DOCTYPE html><html><head><style>'
        f'@page{{size:{width}px {height}px;margin:0;}}'
        f'html,body{{margin:0;padding:0;width:{width}px;height:{height}px;background:#fff;overflow:hidden;}}'
        f'svg{{width:{width}px;height:{height}px;display:block;}}'
        f'</style></head><body>{svg_txt}</body></html>',
        encoding="utf-8",
    )
    # 2) Inspection PNG at 2.5x scale
    pw, ph = int(round(width * scale)), int(round(height * scale))
    html_png = svg_path.with_suffix(".png.tmp.html")
    html_png.write_text(
        f'<!DOCTYPE html><html><head><style>'
        f'html,body{{margin:0;padding:0;background:#fff;overflow:hidden;}}'
        f'svg{{width:{pw}px;height:{ph}px;display:block;}}'
        f'</style></head><body>{svg_txt}</body></html>',
        encoding="utf-8",
    )
    try:
        subprocess.run([
            CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
            "--user-data-dir=/tmp/focustiny_chrome_render",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}", f"file://{html_pdf}",
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run([
            CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
            "--user-data-dir=/tmp/focustiny_chrome_render",
            f"--window-size={pw},{ph}", "--hide-scrollbars",
            f"--screenshot={png_path}", f"file://{html_png}",
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally:
        html_pdf.unlink(missing_ok=True)
        html_png.unlink(missing_ok=True)


def save_fig(stem: str, svg_str: str, w: int, h: int) -> None:
    svg_p = FIG_DIR / f"{stem}.svg"
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = FIG_DIR / f"{stem}.png"
    svg_p.write_text(svg_str, encoding="utf-8")
    svg_to_vector_pdf_and_png(svg_p, pdf_p, png_p, w, h)
    print(f"  [OK] {stem}.svg + {stem}.pdf (vector) + {stem}.png ({w}x{h})")


def draw_errbar(L, cx, y_hi, y_lo, col=C_DARK, cap=3.2, sw=1.15):
    L.append(f'<line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" y2="{y_lo:.1f}" stroke="{col}" stroke-width="{sw}"/>')
    L.append(f'<line x1="{cx-cap:.1f}" y1="{y_hi:.1f}" x2="{cx+cap:.1f}" y2="{y_hi:.1f}" stroke="{col}" stroke-width="{sw}"/>')
    L.append(f'<line x1="{cx-cap:.1f}" y1="{y_lo:.1f}" x2="{cx+cap:.1f}" y2="{y_lo:.1f}" stroke="{col}" stroke-width="{sw}"/>')


# =============================================================================
# FIGURE 1: Clean Architecture & Training Pipeline (De-crowded! No SRAM/LUT clutter, no orphan *)
# =============================================================================
def build_fig1_arch() -> None:
    W, H = 920, 286
    L = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="{C_BG}"/>',
        '<defs>',
        '  <marker id="arr1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        f'    <path d="M 0 1 L 10 5 L 0 9 z" fill="{C_DARK}"/>',
        '  </marker>',
        '  <marker id="arrA" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        f'    <path d="M 0 1 L 10 5 L 0 9 z" fill="{C_AMBER}"/>',
        '  </marker>',
        '</defs>',
        f'<rect x="10" y="10" width="248" height="266" rx="8" fill="#f6f9fd" stroke="{C_BLUE}" stroke-width="1.3" stroke-dasharray="5,3"/>',
        f'<text x="134" y="30" text-anchor="middle" font-family="{SANS}" font-size="11.8" font-weight="700" fill="{C_BLUE}">(a) Training-Only Degradation</text>',

        f'<rect x="272" y="10" width="334" height="266" rx="8" fill="#faf7fc" stroke="{C_PURPLE}" stroke-width="1.3" stroke-dasharray="5,3"/>',
        f'<text x="439" y="30" text-anchor="middle" font-family="{SANS}" font-size="11.8" font-weight="700" fill="{C_PURPLE}">(b) RepDS Backbone &amp; Tiny FPN</text>',

        f'<rect x="620" y="10" width="290" height="266" rx="8" fill="#f5fbf7" stroke="{C_GREEN}" stroke-width="1.3" stroke-dasharray="5,3"/>',
        f'<text x="765" y="30" text-anchor="middle" font-family="{SANS}" font-size="11.8" font-weight="700" fill="{C_GREEN}">(c) Heads &amp; Linear Rep-Fusion</text>',
    ]

    def box(x, y, w, h, title, sub="", sub2="", fill="#fff", stroke=C_DARK, tc=C_DARK, fs=11.0):
        out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.35"/>']
        if sub2:
            out.append(f'<text x="{x+w/2}" y="{y+20}" text-anchor="middle" font-family="{SANS}" font-size="{fs}" font-weight="700" fill="{tc}">{title}</text>')
            out.append(f'<text x="{x+w/2}" y="{y+38}" text-anchor="middle" font-family="{SANS}" font-size="10.2" fill="#2d343e">{sub}</text>')
            out.append(f'<text x="{x+w/2}" y="{y+54}" text-anchor="middle" font-family="{SANS}" font-size="9.9" fill="#4f5866">{sub2}</text>')
        elif sub:
            out.append(f'<text x="{x+w/2}" y="{y+h/2-4}" text-anchor="middle" font-family="{SANS}" font-size="{fs}" font-weight="700" fill="{tc}">{title}</text>')
            out.append(f'<text x="{x+w/2}" y="{y+h/2+13}" text-anchor="middle" font-family="{SANS}" font-size="10.2" fill="#3a424d">{sub}</text>')
        else:
            out.append(f'<text x="{x+w/2}" y="{y+h/2+4}" text-anchor="middle" font-family="{SANS}" font-size="{fs}" font-weight="700" fill="{tc}">{title}</text>')
        return "\n".join(out)

    def arr(x1, y1, x2, y2, col=C_DARK, dash="", m="arr1"):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="1.55"{da} marker-end="url(#{m})"/>'

    # Panel (a)
    L.append(box(24, 44, 220, 52, "Dual-Scale Views", "Full-Frame + Drifted ROI", fill="#eaf2fb", stroke=C_BLUE, tc=C_BLUE))
    L.append(arr(134, 96, 134, 114))
    L.append(box(24, 116, 220, 68, "Synthetic Degradations", "Disk PSF · Motion Blur", "Poisson-Gauss · 4:2:0 · Log", fill="#fff", stroke=C_BLUE, tc=C_DARK))
    L.append(arr(134, 184, 134, 200))
    L.append(box(24, 202, 220, 60, "Hard Negs &amp; Curriculum", "Bg negs · Linear anneal", "1.0 → 0.25 (final 15 ep)", fill="#fff5e6", stroke=C_AMBER, tc="#8a4c06"))
    L.append(arr(244, 150, 282, 150))

    # Panel (b)
    L.append(box(286, 44, 138, 44, "Stem + S1 (↓4)", "16→24/32ch (Deploy)", fill="#f3eef9", stroke=C_PURPLE, tc=C_PURPLE, fs=10.6))
    L.append(arr(355, 88, 355, 100))
    L.append(box(286, 102, 138, 44, "Stage 2 (P3, ↓8)", "RepDS 48/56ch", fill="#f3eef9", stroke=C_PURPLE, tc=C_PURPLE, fs=10.6))
    L.append(arr(355, 146, 355, 158))
    L.append(box(286, 160, 138, 44, "Stage 3 (P4, ↓16)", "RepDS 80/96ch", fill="#f3eef9", stroke=C_PURPLE, tc=C_PURPLE, fs=10.6))
    L.append(arr(355, 204, 355, 216))
    L.append(box(286, 218, 138, 44, "Stage 4 (P5, ↓32)", "RepDS 112/128ch", fill="#f3eef9", stroke=C_PURPLE, tc=C_PURPLE, fs=10.6))

    L.append(box(456, 44, 138, 44, "Clean Teacher", "224M CWD (Train-Only)", fill="#fff3e0", stroke=C_AMBER, tc="#8a4c06", fs=10.4))
    L.append(box(456, 102, 138, 44, "FPN F3 (32/48ch)", "1×1 lat + 2×↑ + Add", fill="#ede7f6", stroke=C_PURPLE, tc=C_DARK, fs=10.4))
    L.append(box(456, 160, 138, 44, "FPN F4 (32/48ch)", "1×1 lat + 2×↑ + Add", fill="#ede7f6", stroke=C_PURPLE, tc=C_DARK, fs=10.4))
    L.append(box(456, 218, 138, 44, "FPN F5 (32/48ch)", "1×1 lateral conv", fill="#ede7f6", stroke=C_PURPLE, tc=C_DARK, fs=10.4))

    L.append(arr(424, 124, 454, 124))
    L.append(arr(424, 182, 454, 182))
    L.append(arr(424, 240, 454, 240))
    L.append(arr(525, 218, 525, 206))
    L.append(arr(525, 160, 525, 148))
    L.append(arr(525, 88, 525, 100, col=C_AMBER, dash="3,2", m="arrA"))
    L.append(arr(594, 150, 632, 150))

    # Panel (c)
    L.append(box(634, 44, 262, 58, "Classification Head (INT8)", "RepDS 3×3 + 1×1 Conv", "Focal + QFL (Cls &amp; Obj)", fill="#e8f6ee", stroke=C_GREEN, tc=C_GREEN, fs=10.8))
    L.append(box(634, 114, 262, 62, "Regression &amp; Eye Head", "CIoU + Wing + Eye Vis", "LSQ + INT16 reg weights", fill="#e3f2fd", stroke=C_BLUE, tc=C_BLUE, fs=10.8))
    L.append(box(634, 188, 262, 74, "Rep-Fusion (Train → Deploy)", "4-path train → 1× INT8 Conv", "Err &lt; 10⁻⁴ · +0.00M MACs", fill="#fffaf0", stroke=C_AMBER, tc="#8a4c06", fs=10.6))

    L.append("</svg>")
    save_fig("fig1_arch", "\n".join(L), W, H)


# =============================================================================
# FIGURE 2: Defocus Sweep (Y-AXIS FROM 0, 3-seed error bars!) + Low-Light (3-seed error bars!)
# =============================================================================
def build_fig2_defocus() -> None:
    W, H = 920, 344
    yn_sw  = face_res["yunet_2023_official"]["defocus_sweep_ap50"]
    my_sw3 = v5["matched_yunet_3seed"]["int8_ptq"]["defocus_sweep"]
    fm_sw3 = v5["focusface_m_cwd_3seed_lsq"]["defocus_sweep"]
    fln_sw3 = v5["focusface_l_nocwd_3seed"]["lsq_int16head_qat"]["defocus_sweep"]
    flc_sw3 = v5["focusface_l_cwd_3seed"]["lsq_int16head_qat"]["defocus_sweep"]
    radii  = [0, 2, 3, 5, 7]

    L = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="{C_BG}"/>',
    ]

    # Left panel: Y-axis starts cleanly at 0 -> 80 (ZERO truncation!)
    x0, y0, pw, ph = 58, 36, 420, 232
    L.append(f'<text x="{x0+pw/2}" y="20" text-anchor="middle" font-family="{SANS}" font-size="11.2" font-weight="700" fill="{C_DARK}">(a) Synthetic Disk PSF Sweep (WIDER 3,226 Imgs, ≥10 px)</text>')
    L.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#fafbfd" stroke="#cbd5e1" stroke-width="1"/>')

    ymin, ymax = 0.0, 80.0
    def sx(r): return x0 + 22 + (r / 7.0) * (pw - 76)
    def sy(v): return y0 + ph - ((v - ymin) / (ymax - ymin)) * ph

    for tick in (0, 20, 40, 60, 80):
        yy = sy(tick)
        L.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{C_LGRAY}" stroke-width="0.9"/>')
        L.append(f'<text x="{x0-7}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{SANS}" font-size="9.5" fill="{C_GRAY}">{tick}</text>')
    for r in radii:
        xx = sx(r)
        L.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="#eef1f5" stroke-width="0.8"/>')
        L.append(f'<text x="{xx:.1f}" y="{y0+ph+15}" text-anchor="middle" font-family="{SANS}" font-size="9.5" fill="{C_DARK}">r={r}</text>')

    L.append(f'<text x="{x0+pw/2}" y="{y0+ph+35}" text-anchor="middle" font-family="{SANS}" font-size="10.2" font-weight="700" fill="{C_DARK}">Synthetic Circular Disk PSF Radius r (px at 128×96)</text>')
    L.append(f'<text x="17" y="{y0+ph/2}" text-anchor="middle" font-family="{SANS}" font-size="10.2" font-weight="700" fill="{C_DARK}" transform="rotate(-90 17 {y0+ph/2})">WIDER AP@0.50 (%)</text>')

    series = [
        ("Matched-YuNet INT8 (3s, 96 KiB)",       my_sw3,  C_PURPLE, "5,3", "square", -3.0),
        ("FocusFace-L-CWD LSQ16 (3s, 84 KiB)",    flc_sw3, C_AMBER,  "2,2", "star",    0.0),
        ("FocusFace-L-noCWD LSQ16 (3s, 84 KiB)",  fln_sw3, C_BLUE,   "",    "circle", +3.0),
        ("FocusFace-M-CWD LSQ16 (3s, 84 KiB)",    fm_sw3,  C_GREEN,  "",    "diamond", 0.0),
        ("YuNet-2023 Official FP32 (144 KiB)",    None,    C_RED,    "4,3", "tri",     0.0),
    ]
    for label, sw3, col, dash, shape, x_off in series:
        vals = [sw3[f"r{r}"]["mean"] for r in radii] if sw3 is not None else [yn_sw[f"r{r}"] for r in radii]
        stds = [sw3[f"r{r}"]["std"] for r in radii] if sw3 is not None else [None] * len(radii)
        pts = [(sx(r), sy(v)) for r, v in zip(radii, vals)]
        d_str = " ".join(f"{'M' if i==0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        L.append(f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="2.1"{da}/>')
        for r, (px, py), v, sd in zip(radii, pts, vals, stds):
            if sd is not None and sd > 0.01:
                draw_errbar(L, px + x_off * 0.5, sy(v + sd), sy(v - sd), col=col, cap=2.6, sw=1.05)
            if shape == "circle":
                L.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.6" fill="{col}" stroke="#fff" stroke-width="0.9"/>')
            elif shape == "square":
                L.append(f'<rect x="{px-3.0:.1f}" y="{py-3.0:.1f}" width="6.0" height="6.0" fill="{col}" stroke="#fff" stroke-width="0.9"/>')
            elif shape == "diamond":
                L.append(f'<polygon points="{px:.1f},{py-4.0:.1f} {px+4.0:.1f},{py:.1f} {px:.1f},{py+4.0:.1f} {px-4.0:.1f},{py:.1f}" fill="{col}" stroke="#fff" stroke-width="0.9"/>')
            elif shape == "star":
                L.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.2" fill="{col}" stroke="#fff" stroke-width="0.9"/>')
            else:
                L.append(f'<polygon points="{px:.1f},{py-4.0:.1f} {px+3.8:.1f},{py+3.0:.1f} {px-3.8:.1f},{py+3.0:.1f}" fill="{col}" stroke="#fff" stroke-width="0.9"/>')

    # Clean r=7 bracket annotation
    p_fl7, p_yn7 = sy(fln_sw3["r7"]["mean"]), sy(yn_sw["r7"])
    x7 = sx(7)
    L.append(f'<line x1="{x7+10:.1f}" y1="{p_fl7:.1f}" x2="{x7+10:.1f}" y2="{p_yn7:.1f}" stroke="{C_BLUE}" stroke-width="1.5"/>')
    L.append(f'<line x1="{x7+7:.1f}" y1="{p_fl7:.1f}" x2="{x7+13:.1f}" y2="{p_fl7:.1f}" stroke="{C_BLUE}" stroke-width="1.3"/>')
    L.append(f'<line x1="{x7+7:.1f}" y1="{p_yn7:.1f}" x2="{x7+13:.1f}" y2="{p_yn7:.1f}" stroke="{C_BLUE}" stroke-width="1.3"/>')
    gain_r7 = fln_sw3["r7"]["mean"] - yn_sw["r7"]
    L.append(f'<text x="{x7+15:.1f}" y="{(p_fl7+p_yn7)/2+3:.1f}" text-anchor="start" font-family="{SANS}" font-size="8.8" font-weight="700" fill="{C_BLUE}">+{gain_r7:.1f}</text>')

    lx, ly = x0 + 8, y0 + ph - 84
    L.append(f'<rect x="{lx}" y="{ly}" width="218" height="78" rx="5" fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1" stroke-width="0.9"/>')
    for idx, (label, _, col, dash, _, _) in enumerate(series):
        yy = ly + 13 + idx * 14
        da = f' stroke-dasharray="{dash}"' if dash else ""
        L.append(f'<line x1="{lx+7}" y1="{yy-3}" x2="{lx+23}" y2="{yy-3}" stroke="{col}" stroke-width="2.1"{da}/>')
        L.append(f'<text x="{lx+28}" y="{yy}" font-family="{SANS}" font-size="8.3" fill="{C_DARK}">{label}</text>')

    # Right Panel: Low-Light PG+4:2:0 (3-seed error bars on EVERY trained model!)
    rx0, ry0, rpw, rph = 538, 36, 368, 232
    L.append(f'<text x="{rx0+rpw/2}" y="20" text-anchor="middle" font-family="{SANS}" font-size="11.2" font-weight="700" fill="{C_DARK}">(b) Low-Light Poisson-Gaussian + BT.601 4:2:0 (−2 EV)</text>')
    L.append(f'<rect x="{rx0}" y="{ry0}" width="{rpw}" height="{rph}" fill="#fafbfd" stroke="#cbd5e1" stroke-width="1"/>')
    L.append(f'<text x="{rx0-34}" y="{ry0+rph/2}" text-anchor="middle" font-family="{SANS}" font-size="10.0" font-weight="700" fill="{C_DARK}" transform="rotate(-90 {rx0-34} {ry0+rph/2})">WIDER AP@0.50 (%)</text>')

    fs_low  = v5["focusface_s_cwd_3seed"]["lsq_int16head_qat"]["lowlight_pg"]
    fm_low  = v5["focusface_m_cwd_3seed_lsq"]["lowlight_pg"]
    fln_low = v5["focusface_l_nocwd_3seed"]["lsq_int16head_qat"]["lowlight_pg"]
    flc_low = v5["focusface_l_cwd_3seed"]["lsq_int16head_qat"]["lowlight_pg"]
    my_low  = v5["matched_yunet_3seed"]["int8_ptq"]["lowlight_pg"]

    bars = [
        ("SCRFD\nINT8",      v5["scrfd_500m_int8_unified"]["wider_lowlight_pg"]["ap50"], None, C_GRAY),
        ("Teacher\nFP32",    v5["teacher_full_eval"]["suite"]["wider_lowlight_pg"]["ap50"], None, "#8c95a3"),
        ("YuNet\nFP32",      face_res["yunet_2023_official"]["wider_lowlight_pg"]["ap50"], None, C_RED),
        ("Face-S\nLSQ 3s",   fs_low["mean"],  fs_low["std"],  C_TEAL),
        ("Face-M\nLSQ 3s",   fm_low["mean"],  fm_low["std"],  C_GREEN),
        ("Face-L\nnoCWD 3s", fln_low["mean"], fln_low["std"], C_BLUE),
        ("Face-L\nCWD 3s",   flc_low["mean"], flc_low["std"], C_AMBER),
        ("Match-YN\nINT8 3s",my_low["mean"],  my_low["std"],  C_PURPLE),
    ]
    bmax = 65.0
    def rsy(v): return ry0 + rph - (v / bmax) * rph
    for tick in (0, 15, 30, 45, 60):
        yy = rsy(tick)
        L.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rpw}" y2="{yy:.1f}" stroke="{C_LGRAY}" stroke-width="0.9"/>')
        L.append(f'<text x="{rx0-6}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{SANS}" font-size="9.5" fill="{C_GRAY}">{tick}</text>')

    bw = 30
    gap = (rpw - 20 - len(bars) * bw) / max(1, len(bars) - 1)
    for i, (lbl, val, std, col) in enumerate(bars):
        bx = rx0 + 10 + i * (bw + gap)
        by = rsy(val)
        bh = (ry0 + rph) - by
        L.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="2.5" fill="{col}"/>')
        if std is not None:
            yh, yl = rsy(val + std), rsy(val - std)
            draw_errbar(L, bx + bw / 2, yh, yl, col=C_DARK, cap=3.0, sw=1.1)
            ly_txt = yh - 3.5
        else:
            ly_txt = by - 4.5
        L.append(f'<text x="{bx+bw/2:.1f}" y="{ly_txt:.1f}" text-anchor="middle" font-family="{SANS}" font-size="8.3" font-weight="700" fill="{col}">{val:.1f}</text>')
        for li, part in enumerate(lbl.split("\n")):
            L.append(f'<text x="{bx+bw/2:.1f}" y="{ry0+rph+13+li*10.5}" text-anchor="middle" font-family="{SANS}" font-size="7.7" fill="{C_DARK}">{part}</text>')

    ratio_sc = flc_low["mean"] / v5["scrfd_500m_int8_unified"]["wider_lowlight_pg"]["ap50"]
    L.append(f'<text x="{rx0+rpw/2}" y="{ry0+rph+43}" text-anchor="middle" font-family="{SANS}" font-size="9.1" font-weight="700" fill="{C_BLUE}">Error bars: 3-seed std (ddof=1) · Face-L-CWD yields {ratio_sc:.2f}× SCRFD-INT8</text>')
    L.append("</svg>")
    save_fig("fig2_defocus", "\n".join(L), W, H)


# =============================================================================
# FIGURE 3: Uniform 3-Seed Pareto (Broken Y-Axis Marked!) + 3-Seed Wildlife Bars (Y-Axis Labeled!)
# =============================================================================
def build_fig3_pareto() -> None:
    W, H = 920, 344
    L = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="{C_BG}"/>',
    ]

    # Left: Sub-100 KiB SRAM Scaling Frontier + Unconstrained Extension to Matched-YuNet!
    x0, y0, pw, ph = 60, 36, 404, 232
    L.append(f'<text x="{x0+pw/2}" y="20" text-anchor="middle" font-family="{SANS}" font-size="11.0" font-weight="700" fill="{C_DARK}">(a) Sub-100 KiB SRAM Scaling vs. Compute (Uniform 3-Seed)</text>')
    L.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#fafbfd" stroke="#cbd5e1" stroke-width="1"/>')

    xmin, xmax = 2.0, 21.8
    # Reserve bottom 18 px for clean broken-axis stub (0 // 50)
    y_zero = y0 + ph
    y_brk  = y0 + ph - 18
    ymin, ymax = 50.0, 67.8
    def sx(m): return x0 + ((m - xmin) / (xmax - xmin)) * pw
    def sy(v): return y_brk - ((v - ymin) / (ymax - ymin)) * (ph - 18)

    # Zero tick + explicit diagonal axis break marker (//) on left spine
    L.append(f'<text x="{x0-7}" y="{y_zero+3.5:.1f}" text-anchor="end" font-family="{SANS}" font-size="9.2" fill="{C_GRAY}">0</text>')
    L.append(f'<rect x="{x0+1}" y="{y_brk+3:.1f}" width="{pw-2}" height="8" fill="#f1f5f9" fill-opacity="0.85"/>')
    L.append(f'<line x1="{x0}" y1="{y_brk+3:.1f}" x2="{x0+pw}" y2="{y_brk+3:.1f}" stroke="#94a3b8" stroke-width="0.8" stroke-dasharray="3,3"/>')
    L.append(f'<line x1="{x0}" y1="{y_brk+11:.1f}" x2="{x0+pw}" y2="{y_brk+11:.1f}" stroke="#94a3b8" stroke-width="0.8" stroke-dasharray="3,3"/>')
    L.append(f'<rect x="{x0-5}" y="{y_brk+1:.1f}" width="10" height="12" fill="{C_BG}"/>')
    L.append(f'<line x1="{x0-6}" y1="{y_brk+9:.1f}" x2="{x0+6}" y2="{y_brk+3:.1f}" stroke="{C_DARK}" stroke-width="1.8"/>')
    L.append(f'<line x1="{x0-6}" y1="{y_brk+14:.1f}" x2="{x0+6}" y2="{y_brk+8:.1f}" stroke="{C_DARK}" stroke-width="1.8"/>')

    for tick in (52, 56, 60, 64):
        yy = sy(tick)
        L.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{C_LGRAY}" stroke-width="0.9"/>')
        L.append(f'<text x="{x0-7}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{SANS}" font-size="9.5" fill="{C_GRAY}">{tick}</text>')
    for tick in (4, 8, 12, 16, 20):
        xx = sx(tick)
        L.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="#eef1f5" stroke-width="0.9"/>')
        L.append(f'<text x="{xx:.1f}" y="{y0+ph+15}" text-anchor="middle" font-family="{SANS}" font-size="9.5" fill="{C_DARK}">{tick}M</text>')

    L.append(f'<text x="{x0+pw/2}" y="{y0+ph+35}" text-anchor="middle" font-family="{SANS}" font-size="10.0" font-weight="700" fill="{C_DARK}">Inference Compute (Million MACs @ 128×96)</text>')
    L.append(f'<text x="17" y="{y0+ph/2}" text-anchor="middle" font-family="{SANS}" font-size="10.0" font-weight="700" fill="{C_DARK}" transform="rotate(-90 17 {y0+ph/2})">Bokeh-r3 AP@0.50 (%) [broken axis]</text>')

    fs_b  = v5["focusface_s_cwd_3seed"]["lsq_int16head_qat"]["bokeh_r3"]
    fm_b  = v5["focusface_m_cwd_3seed_lsq"]["bokeh_r3"]
    flc_b = v5["focusface_l_cwd_3seed"]["lsq_int16head_qat"]["bokeh_r3"]
    fln_b = v5["focusface_l_nocwd_3seed"]["lsq_int16head_qat"]["bokeh_r3"]
    my_b  = v5["matched_yunet_3seed"]["int8_ptq"]["bokeh_r3"]

    # UNIFORM 3-SEED LSQ16 CWD-On Frontier: S -> M -> L
    cwd_frontier = [
        ("FocusFace-S-CWD 3s (72 KiB)", 4.25, fs_b["mean"],  fs_b["std"],  C_TEAL,  8.0, (-34, 24)),
        ("FocusFace-M-CWD 3s (84 KiB)", 5.42, fm_b["mean"],  fm_b["std"],  C_GREEN, 8.8, (12, 4)),
        ("FocusFace-L-CWD 3s (84 KiB)", 7.80, flc_b["mean"], flc_b["std"], C_BLUE,  9.2, (-110, -24)),
    ]
    ft_xy = [(sx(p[1]), sy(p[2])) for p in cwd_frontier]
    # Blue dashed line = Sub-100 KiB working SRAM scaling frontier (S -> M -> L)
    L.append(f'<path d="M{ft_xy[0][0]:.1f},{ft_xy[0][1]:.1f} L{ft_xy[1][0]:.1f},{ft_xy[1][1]:.1f} L{ft_xy[2][0]:.1f},{ft_xy[2][1]:.1f}" fill="none" stroke="{C_BLUE}" stroke-width="2.1" stroke-dasharray="5,2.5"/>')
    # Purple dotted line = Unconstrained (>100 KiB working SRAM) compute-accuracy extension to Matched-YuNet
    L.append(f'<line x1="{ft_xy[2][0]:.1f}" y1="{ft_xy[2][1]:.1f}" x2="{sx(8.79):.1f}" y2="{sy(my_b["mean"]):.1f}" stroke="{C_PURPLE}" stroke-width="1.8" stroke-dasharray="2,2.5"/>')
    # Compact legend in top-right (high) / bottom-left? Top-right right edge is clear if shifted slightly right & narrower!
    # Actually bottom-right above 16M-20M is below SCRFD (53.58), whereas top-right (13M-21M, 62-67%) is 100% empty!
    L.append(f'<rect x="{x0+pw-154}" y="{y0+6}" width="148" height="32" rx="4" fill="#fff" fill-opacity="0.95" stroke="#cbd5e1" stroke-width="0.8"/>')
    L.append(f'<line x1="{x0+pw-147}" y1="{y0+16}" x2="{x0+pw-129}" y2="{y0+16}" stroke="{C_BLUE}" stroke-width="2.0" stroke-dasharray="5,2.5"/>')
    L.append(f'<text x="{x0+pw-125}" y="{y0+19}" font-family="{SANS}" font-size="7.4" font-weight="700" fill="{C_BLUE}">Sub-100 KiB SRAM frontier</text>')
    L.append(f'<line x1="{x0+pw-147}" y1="{y0+30}" x2="{x0+pw-129}" y2="{y0+30}" stroke="{C_PURPLE}" stroke-width="1.8" stroke-dasharray="2,2.5"/>')
    L.append(f'<text x="{x0+pw-125}" y="{y0+33}" font-family="{SANS}" font-size="7.4" fill="{C_PURPLE}">&gt;100 KiB compute ext.</text>')
    for lbl, mac, val, std, col, rad, (ox, oy) in cwd_frontier:
        px, py = sx(mac), sy(val)
        draw_errbar(L, px, sy(val + std), sy(val - std), col=col, cap=3.0, sw=1.2)
        L.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{rad}" fill="{col}" fill-opacity="0.88" stroke="#fff" stroke-width="1.3"/>')
        L.append(f'<text x="{px+ox:.1f}" y="{py+oy:.1f}" font-family="{SANS}" font-size="8.0" font-weight="700" fill="{col}">{lbl}</text>')
        L.append(f'<text x="{px+ox:.1f}" y="{py+oy+10.0:.1f}" font-family="{SANS}" font-size="7.7" fill="#444">{val:.2f}±{std:.2f}% @ {mac:.2f}M</text>')

    # FocusFace-L-noCWD (3-seed LSQ16)
    px_nc, py_nc = sx(7.80), sy(fln_b["mean"])
    draw_errbar(L, px_nc + 2.5, sy(fln_b["mean"] + fln_b["std"]), sy(fln_b["mean"] - fln_b["std"]), col=C_BLUE, cap=2.8, sw=1.1)
    L.append(f'<circle cx="{px_nc:.1f}" cy="{py_nc:.1f}" r="6.0" fill="#ffffff" stroke="{C_BLUE}" stroke-width="2.0"/>')
    L.append(f'<text x="{px_nc+12:.1f}" y="{py_nc+18:.1f}" font-family="{SANS}" font-size="7.9" font-weight="700" fill="{C_BLUE}">FocusFace-L-noCWD 3s</text>')
    L.append(f'<text x="{px_nc+12:.1f}" y="{py_nc+28:.1f}" font-family="{SANS}" font-size="7.6" fill="#555">{fln_b["mean"]:.2f}±{fln_b["std"]:.2f}% (84 KiB)</text>')

    # Baselines (Matched-YuNet 3s with error bar, YuNet FP32, SCRFD INT8)
    baselines_f = [
        ("Matched-YN INT8 3s (96 KiB)",  8.79, my_b["mean"], my_b["std"], C_PURPLE, 9.0, (12, -8)),
        ("YuNet-2023 FP32 (144 KiB)",   10.33, face_res["yunet_2023_official"]["wider_bokeh"]["ap50"], None, C_RED, 10.0, (12, 16)),
        ("SCRFD-500M INT8",            19.65, v5["scrfd_500m_int8_unified"]["wider_bokeh"]["ap50"], None, C_GRAY, 10.8, (-74, 22)),
    ]
    for lbl, mac, val, std, col, rad, (ox, oy) in baselines_f:
        px, py = sx(mac), sy(val)
        if std is not None:
            draw_errbar(L, px, sy(val + std), sy(val - std), col=col, cap=3.0, sw=1.2)
        L.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{rad}" fill="{col}" fill-opacity="0.84" stroke="#fff" stroke-width="1.3"/>')
        L.append(f'<text x="{px+ox:.1f}" y="{py+oy:.1f}" font-family="{SANS}" font-size="8.0" font-weight="700" fill="{col}">{lbl}</text>')
        val_txt = f"{val:.2f}±{std:.2f}%" if std is not None else f"{val:.2f}%"
        L.append(f'<text x="{px+ox:.1f}" y="{py+oy+10.0:.1f}" font-family="{SANS}" font-size="7.6" fill="#444">{val_txt} @ {mac:.2f}M</text>')

    # Right: Wildlife 4-Class with EXPLICIT Y-axis title + 3-seed error bars on BOTH Matched-FastestDet AND FocusAnimal-L!
    rx0, ry0, rpw, rph = 540, 36, 368, 232
    L.append(f'<text x="{rx0+rpw/2}" y="20" text-anchor="middle" font-family="{SANS}" font-size="11.1" font-weight="700" fill="{C_DARK}">(b) Custom 4-Class Wildlife Eval (2,005 Imgs, 160×128)</text>')
    L.append(f'<rect x="{rx0}" y="{ry0}" width="{rpw}" height="{rph}" fill="#fafbfd" stroke="#cbd5e1" stroke-width="1"/>')
    L.append(f'<text x="{rx0-34}" y="{ry0+rph/2}" text-anchor="middle" font-family="{SANS}" font-size="10.0" font-weight="700" fill="{C_DARK}" transform="rotate(-90 {rx0-34} {ry0+rph/2})">4-Class mAP@0.50 (%)</text>')

    al3 = v5["focusanimal_l_3seed"]["lsq_int16head_qat"]
    fd3 = v5["matched_fastestdet_50ep_3seed"]["int8_ptq"]
    w_models = [
        ("No-Opt-Aug\n(1s, 9.56M)",     (anim_res["focusanimal_l_no_opt_aug"]["int8_ptq"]["det4_clean"]["mAP50"],
                                         anim_res["focusanimal_l_no_opt_aug"]["int8_ptq"]["det4_bokeh"]["mAP50"],
                                         anim_res["focusanimal_l_no_opt_aug"]["int8_ptq"]["det4_lowlight_pg"]["mAP50"]), None),
        ("Matched-FD 50ep\nINT8 3s (13.23M)",(fd3["clean_map50"]["mean"], fd3["bokeh_r3"]["mean"], fd3["lowlight_pg"]["mean"]),
                                        (fd3["clean_map50"]["std"],  fd3["bokeh_r3"]["std"],  fd3["lowlight_pg"]["std"])),
        ("Animal-M\nLSQ 1s (8.03M)",    (anim_res["focusanimal_m_v2"]["lsq_int16head_qat"]["det4_clean"]["mAP50"],
                                         anim_res["focusanimal_m_v2"]["lsq_int16head_qat"]["det4_bokeh"]["mAP50"],
                                         anim_res["focusanimal_m_v2"]["lsq_int16head_qat"]["det4_lowlight_pg"]["mAP50"]), None),
        ("Animal-L\nLSQ 3s (9.56M)",    (al3["clean_map50"]["mean"], al3["bokeh_r3"]["mean"], al3["lowlight_pg"]["mean"]),
                                        (al3["clean_map50"]["std"],  al3["bokeh_r3"]["std"],  al3["lowlight_pg"]["std"])),
    ]
    wmax = 36.0
    def wsy(v): return ry0 + rph - (v / wmax) * rph
    for tick in (0, 10, 20, 30):
        yy = wsy(tick)
        L.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rpw}" y2="{yy:.1f}" stroke="{C_LGRAY}" stroke-width="0.9"/>')
        L.append(f'<text x="{rx0-6}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{SANS}" font-size="9.5" fill="{C_GRAY}">{tick}</text>')

    grp_w = rpw / len(w_models)
    sub_w = 21
    mcols = [C_BLUE, C_GREEN, C_AMBER]
    mlbls = ["Clean", "Bokeh-r3", "Low-Light (−2 EV)"]
    for gi, (mlbl, vals, stds) in enumerate(w_models):
        gx = rx0 + gi * grp_w + (grp_w - 3 * sub_w - 6) / 2
        for mi, v in enumerate(vals):
            bx = gx + mi * (sub_w + 3)
            by = wsy(v)
            bh = (ry0 + rph) - by
            L.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{sub_w}" height="{bh:.1f}" rx="2" fill="{mcols[mi]}"/>')
            if stds is not None:
                yh, yl = wsy(v + stds[mi]), wsy(v - stds[mi])
                draw_errbar(L, bx + sub_w / 2, yh, yl, col=C_DARK, cap=2.6, sw=1.05)
                ty = yh - 3.0
            else:
                ty = by - 3.5
            L.append(f'<text x="{bx+sub_w/2:.1f}" y="{ty:.1f}" text-anchor="middle" font-family="{SANS}" font-size="7.6" font-weight="700" fill="{mcols[mi]}">{v:.1f}</text>')
        for li, part in enumerate(mlbl.split("\n")):
            L.append(f'<text x="{rx0+(gi+0.5)*grp_w:.1f}" y="{ry0+rph+13+li*10.5}" text-anchor="middle" font-family="{SANS}" font-size="8.0" fill="{C_DARK}">{part}</text>')

    lx2, ly2 = rx0 + 10, ry0 + 8
    L.append(f'<rect x="{lx2}" y="{ly2}" width="224" height="20" rx="4" fill="#fff" fill-opacity="0.93" stroke="#cbd5e1" stroke-width="0.8"/>')
    for mi, (ml, mc) in enumerate(zip(mlbls, mcols)):
        xx = lx2 + 8 + mi * 68
        L.append(f'<rect x="{xx}" y="{ly2+5}" width="9" height="9" rx="1.5" fill="{mc}"/>')
        L.append(f'<text x="{xx+13}" y="{ly2+13}" font-family="{SANS}" font-size="8.1" fill="{C_DARK}">{ml}</text>')

    diff_b = al3["bokeh_r3"]["mean"] - fd3["bokeh_r3"]["mean"]
    L.append(f'<text x="{rx0+rpw/2}" y="{ry0+rph+43}" text-anchor="middle" font-family="{SANS}" font-size="8.9" font-weight="700" fill="{C_BLUE}">Animal-L LSQ16 beats 50-ep Matched-FD PTQ by +{diff_b:.2f} Bokeh (−27.7% MACs)</text>')
    L.append("</svg>")
    save_fig("fig3_pareto", "\n".join(L), W, H)


# =============================================================================
# FIGURE 4: Controlled Ablations (Explicit Y-Axis + Face AP50 / Wildlife mAP50 Divider + 3s Error Bars!)
# =============================================================================
def build_fig4_ablation() -> None:
    W, H = 920, 326
    ab = face_res["ablations_45ep"]
    L = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="{C_BG}"/>',
    ]

    x0, y0, pw, ph = 58, 36, 446, 212
    L.append(f'<text x="{x0+pw/2}" y="20" text-anchor="middle" font-family="{SANS}" font-size="11.0" font-weight="700" fill="{C_DARK}">(a) Single-Factor Ablation (FocusFace-M, 50 ep, Seed 42)</text>')
    L.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#fafbfd" stroke="#cbd5e1" stroke-width="1"/>')
    L.append(f'<text x="17" y="{y0+ph/2}" text-anchor="middle" font-family="{SANS}" font-size="10.0" font-weight="700" fill="{C_DARK}" transform="rotate(-90 17 {y0+ph/2})">WIDER AP@0.50 (%)</text>')

    items = [
        ("Full\nV2+CWD",  ab["full_v2_ref"]["int8_ptq"]),
        ("−Opt\nAug",     ab["wo_optical_aug"]["int8_ptq"]),
        ("−Hard\nNegs",   ab["wo_hard_negs"]["int8_ptq"]),
        ("−Rep\nConv",    ab["wo_reparam"]["int8_ptq"]),
        ("−Decoup",       ab["wo_decoupled_head"]["int8_ptq"]),
        ("−CWD\nKD",      ab["wo_cwd_kd"]["int8_ptq"]),
        ("−ROI\nCoTr",    ab["wo_roi_cotrain"]["int8_ptq"]),
    ]
    ymax = 76.0
    def sy(v): return y0 + ph - (v / ymax) * ph
    for tick in (0, 20, 40, 60):
        yy = sy(tick)
        L.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{C_LGRAY}" stroke-width="0.9"/>')
        L.append(f'<text x="{x0-6}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{SANS}" font-size="9.5" fill="{C_GRAY}">{tick}</text>')

    gw = pw / len(items)
    bw = 14
    cols = [C_BLUE, C_GREEN, C_AMBER]
    for i, (lbl, d) in enumerate(items):
        gx = x0 + i * gw + (gw - 3 * bw - 4) / 2
        vals = [d["wider_clean"]["ap50"], d["wider_bokeh"]["ap50"], d["wider_lowlight_pg"]["ap50"]]
        for mi, v in enumerate(vals):
            bx = gx + mi * (bw + 2)
            by = sy(v)
            L.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{(y0+ph)-by:.1f}" rx="1.8" fill="{cols[mi]}"/>')
            L.append(f'<text x="{bx+bw/2:.1f}" y="{by-3:.1f}" text-anchor="middle" font-family="{SANS}" font-size="6.9" font-weight="700" fill="{cols[mi]}">{v:.0f}</text>')
        for li, part in enumerate(lbl.split("\n")):
            L.append(f'<text x="{x0+(i+0.5)*gw:.1f}" y="{y0+ph+13+li*10.5}" text-anchor="middle" font-family="{SANS}" font-size="8.0" fill="{C_DARK}">{part}</text>')

    L.append(f'<rect x="{x0+pw-196}" y="{y0+6}" width="190" height="19" rx="4" fill="#fff" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="0.8"/>')
    for mi, (ml, mc) in enumerate(zip(["Clean", "Bokeh-r3", "LowLight"], cols)):
        xx = x0 + pw - 190 + mi * 61
        L.append(f'<rect x="{xx}" y="{y0+11}" width="8" height="8" rx="1.5" fill="{mc}"/>')
        L.append(f'<text x="{xx+11}" y="{y0+18}" font-family="{SANS}" font-size="7.9" fill="{C_DARK}">{ml}</text>')
    drf_full = ab["full_v2_ref"]["int8_ptq"]["roi_drift_bokeh"]["det_recall_pct"]
    drf_noro = ab["wo_roi_cotrain"]["int8_ptq"]["roi_drift_bokeh"]["det_recall_pct"]
    L.append(f'<text x="{x0+pw/2}" y="{y0+ph+42}" text-anchor="middle" font-family="{SANS}" font-size="8.7" fill="#444">Single-run 50-ep controlled sweep · −ROI Co-Training cuts Drift-ROI bokeh {drf_full:.1f}% → {drf_noro:.1f}%</text>')

    # Right Panel: Quantization Recovery with EXPLICIT Y-axis + Visual Divider between Face AP50 & Wildlife mAP50!
    rx0, ry0, rpw, rph = 562, 36, 346, 212
    L.append(f'<text x="{rx0+rpw/2}" y="20" text-anchor="middle" font-family="{SANS}" font-size="11.0" font-weight="700" fill="{C_DARK}">(b) Quantization Recovery (All 3-Seed ± Std)</text>')
    L.append(f'<rect x="{rx0}" y="{ry0}" width="{rpw}" height="{rph}" fill="#fafbfd" stroke="#cbd5e1" stroke-width="1"/>')
    L.append(f'<text x="{rx0-34}" y="{ry0+rph/2}" text-anchor="middle" font-family="{SANS}" font-size="9.6" font-weight="700" fill="{C_DARK}" transform="rotate(-90 {rx0-34} {ry0+rph/2})">Clean AP@0.50 / mAP@0.50 (%)</text>')

    fln = v5["focusface_l_nocwd_3seed"]
    flc = v5["focusface_l_cwd_3seed"]
    fa  = v5["focusanimal_l_3seed"]
    q_grps = [
        ("Face-L noCWD\n(WIDER AP50)",
         (fln["fp32"]["clean_ap50"]["mean"], fln["int8_ptq"]["clean_ap50"]["mean"], fln["lsq_int16head_qat"]["clean_ap50"]["mean"]),
         (fln["fp32"]["clean_ap50"]["std"],  fln["int8_ptq"]["clean_ap50"]["std"],  fln["lsq_int16head_qat"]["clean_ap50"]["std"])),
        ("Face-L CWD\n(WIDER AP50)",
         (flc["fp32"]["clean_ap50"]["mean"], flc["int8_ptq"]["clean_ap50"]["mean"], flc["lsq_int16head_qat"]["clean_ap50"]["mean"]),
         (flc["fp32"]["clean_ap50"]["std"],  flc["int8_ptq"]["clean_ap50"]["std"],  flc["lsq_int16head_qat"]["clean_ap50"]["std"])),
        ("Animal-L\n(4-Cls mAP50)",
         (fa["fp32"]["clean_map50"]["mean"], fa["int8_ptq"]["clean_map50"]["mean"], fa["lsq_int16head_qat"]["clean_map50"]["mean"]),
         (fa["fp32"]["clean_map50"]["std"],  fa["int8_ptq"]["clean_map50"]["std"],  fa["lsq_int16head_qat"]["clean_map50"]["std"])),
    ]
    qmax = 96.0
    def qsy(v): return ry0 + rph - (v / qmax) * rph
    for tick in (0, 20, 40, 60, 80):
        yy = qsy(tick)
        L.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rpw}" y2="{yy:.1f}" stroke="{C_LGRAY}" stroke-width="0.9"/>')
        L.append(f'<text x="{rx0-6}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{SANS}" font-size="9.5" fill="{C_GRAY}">{tick}</text>')

    # Subtle vertical metric divider between Face (groups 0,1) and Wildlife (group 2)
    div_x = rx0 + (2.0 / 3.0) * rpw
    L.append(f'<line x1="{div_x:.1f}" y1="{ry0+26}" x2="{div_x:.1f}" y2="{ry0+rph}" stroke="#94a3b8" stroke-width="1.1" stroke-dasharray="4,3"/>')

    qgw = rpw / 3.0
    qbw = 24
    qcols = ["#788799", C_RED, C_GREEN]
    qlbls = ["FP32", "INT8 PTQ", "LSQ+INT16 QAT"]
    for gi, (glbl, vals, stds) in enumerate(q_grps):
        gx = rx0 + gi * qgw + (qgw - 3 * qbw - 6) / 2
        for qi, v in enumerate(vals):
            bx = gx + qi * (qbw + 3)
            by = qsy(v)
            L.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{qbw}" height="{(ry0+rph)-by:.1f}" rx="2" fill="{qcols[qi]}"/>')
            yh, yl = qsy(v + stds[qi]), qsy(v - stds[qi])
            draw_errbar(L, bx + qbw / 2, yh, yl, col=C_DARK, cap=2.8, sw=1.05)
            L.append(f'<text x="{bx+qbw/2:.1f}" y="{yh-3.2:.1f}" text-anchor="middle" font-family="{SANS}" font-size="7.8" font-weight="700" fill="{qcols[qi]}">{v:.1f}</text>')
        for li, part in enumerate(glbl.split("\n")):
            L.append(f'<text x="{rx0+(gi+0.5)*qgw:.1f}" y="{ry0+rph+13+li*10.5}" text-anchor="middle" font-family="{SANS}" font-size="8.0" fill="{C_DARK}">{part}</text>')

    L.append(f'<rect x="{rx0+8}" y="{ry0+6}" width="224" height="19" rx="4" fill="#fff" fill-opacity="0.93" stroke="#cbd5e1" stroke-width="0.8"/>')
    for qi, (ql, qc) in enumerate(zip(qlbls, qcols)):
        xx = rx0 + 14 + qi * 69
        L.append(f'<rect x="{xx}" y="{ry0+11}" width="8" height="8" rx="1.5" fill="{qc}"/>')
        L.append(f'<text x="{xx+11}" y="{ry0+18}" font-family="{SANS}" font-size="7.8" fill="{C_DARK}">{ql}</text>')
    L.append(f'<text x="{rx0+rpw/2}" y="{ry0+rph+42}" text-anchor="middle" font-family="{SANS}" font-size="8.7" font-weight="700" fill="{C_GREEN}">LSQ+INT16 QAT recovers PTQ drop across Face &amp; Wildlife (3-seed)</text>')
    L.append("</svg>")
    save_fig("fig4_ablation", "\n".join(L), W, H)


# =============================================================================
# FIGURE 5: 300+ DPI 5-Panel Qualitative Grid with PURE VECTOR Overlays & Complete Legend!
#   (a) Clean, (b) Defocus r=5, (c) Low-Light -2 EV, (d) Strong Yaw + Bokeh r=3, (e) Honest Failure Case
# =============================================================================
def build_fig5_qualitative() -> None:
    W, H = 920, 232
    panels = [
        ("case1_success_clean",    "(a) Clean (Success)"),
        ("case1_success_bokeh5",   "(b) Defocus r=5"),
        ("case1_success_lowlight", "(c) Low-Light −2 EV"),
        ("case2_pose_bokeh3",      "(d) Yaw + Bokeh r=3"),
        ("case3_failure_clean",    "(e) Failure Case (Clean)"),
    ]
    pw, ph = 172, 129   # 4:3 exact aspect ratio matching 384x288 (384/172 * 135 ≈ 300+ DPI in 7.1in PDF!)
    gap = 10
    x_start = (W - (5 * pw + 4 * gap)) / 2.0
    y_top = 46

    L = [
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="{C_BG}"/>',
        # Crisp Vector Legend Bar at Top (Explicitly distinguishes GT vs FocusFace vs YuNet boxes & eyes!)
        f'<rect x="{x_start:.1f}" y="8" width="{W-2*x_start:.1f}" height="28" rx="5" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>',
    ]

    # Legend items (pure vector symbols!)
    leg_y = 22
    # 1. Human GT Box + GT Eyes (Yellow dashed box + Yellow X cross)
    lx = x_start + 14
    L.append(f'<rect x="{lx:.1f}" y="{leg_y-6}" width="13" height="12" fill="none" stroke="#facc15" stroke-width="1.8" stroke-dasharray="3,2"/>')
    L.append(f'<line x1="{lx+20:.1f}" y1="{leg_y-4}" x2="{lx+28:.1f}" y2="{leg_y+4}" stroke="#facc15" stroke-width="2.0"/>')
    L.append(f'<line x1="{lx+28:.1f}" y1="{leg_y-4}" x2="{lx+20:.1f}" y2="{leg_y+4}" stroke="#facc15" stroke-width="2.0"/>')
    L.append(f'<text x="{lx+34:.1f}" y="{leg_y+3.5}" font-family="{SANS}" font-size="9.4" font-weight="700" fill="{C_DARK}">Human GT Box &amp; Eye Centers (×)</text>')

    # 2. FocusFace-L-CWD Pred Box + Pred Eyes (Green box + Cyan filled circles)
    lx2 = x_start + 266
    L.append(f'<rect x="{lx2:.1f}" y="{leg_y-6}" width="13" height="12" fill="none" stroke="#16a34a" stroke-width="2.0"/>')
    L.append(f'<circle cx="{lx2+24:.1f}" cy="{leg_y}" r="4.0" fill="#06b6d4" stroke="#ffffff" stroke-width="1.1"/>')
    L.append(f'<text x="{lx2+34:.1f}" y="{leg_y+3.5}" font-family="{SANS}" font-size="9.4" font-weight="700" fill="{C_DARK}">FocusFace-L-CWD LSQ16 Pred (●)</text>')

    # 3. YuNet-2023 Pred Box + Pred Eyes (Red box + Magenta hollow square)
    lx3 = x_start + 544
    L.append(f'<rect x="{lx3:.1f}" y="{leg_y-6}" width="13" height="12" fill="none" stroke="#ef4444" stroke-width="1.9"/>')
    L.append(f'<rect x="{lx3+20:.1f}" y="{leg_y-4}" width="8" height="8" fill="none" stroke="#e879f9" stroke-width="1.8"/>')
    L.append(f'<text x="{lx3+34:.1f}" y="{leg_y+3.5}" font-family="{SANS}" font-size="9.4" font-weight="700" fill="{C_DARK}">YuNet-2023 FP32 Pred (□)</text>')

    sx_c = pw / 128.0
    sy_c = ph / 96.0

    for i, (key, title) in enumerate(panels):
        c = f5_cases[key]
        px = x_start + i * (pw + gap)
        py = y_top
        img_b64 = base64.b64encode((CASE_DIR / c["file"]).read_bytes()).decode("ascii")

        # Clip group for each high-res photo + pure vector overlays
        L.append(f'<clipPath id="cp{i}"><rect x="{px:.1f}" y="{py:.1f}" width="{pw}" height="{ph}" rx="4"/></clipPath>')
        L.append(f'<g clip-path="url(#cp{i})">')
        L.append(f'  <image x="{px:.1f}" y="{py:.1f}" width="{pw}" height="{ph}" preserveAspectRatio="none" href="data:image/png;base64,{img_b64}"/>')

        # 1) Human GT Box (Yellow dashed)
        gx1, gy1, gx2, gy2 = c["gt_box"]
        L.append(f'  <rect x="{px+gx1*sx_c:.1f}" y="{py+gy1*sy_c:.1f}" width="{(gx2-gx1)*sx_c:.1f}" height="{(gy2-gy1)*sy_c:.1f}" fill="none" stroke="#facc15" stroke-width="1.6" stroke-dasharray="3.5,2"/>')

        # 2) YuNet-2023 Pred Box & Eyes (Red solid + Magenta hollow squares)
        yn = c["yn_pred"]
        if yn is not None:
            x1, y1, x2, y2 = yn["box"]
            L.append(f'  <rect x="{px+x1*sx_c:.1f}" y="{py+y1*sy_c:.1f}" width="{(x2-x1)*sx_c:.1f}" height="{(y2-y1)*sy_c:.1f}" fill="none" stroke="#ef4444" stroke-width="1.7"/>')
            for ex, ey in yn["eyes"]:
                cx, cy = px + ex * sx_c, py + ey * sy_c
                L.append(f'  <rect x="{cx-3.2:.1f}" y="{cy-3.2:.1f}" width="6.4" height="6.4" fill="none" stroke="#e879f9" stroke-width="1.6"/>')

        # 3) FocusFace-L-CWD Pred Box & Eyes (Green solid + Cyan filled circles)
        ff = c["ff_pred"]
        if ff is not None:
            x1, y1, x2, y2 = ff["box"]
            L.append(f'  <rect x="{px+x1*sx_c:.1f}" y="{py+y1*sy_c:.1f}" width="{(x2-x1)*sx_c:.1f}" height="{(y2-y1)*sy_c:.1f}" fill="none" stroke="#22c55e" stroke-width="2.0"/>')
            for ex, ey in ff["eyes"]:
                cx, cy = px + ex * sx_c, py + ey * sy_c
                L.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.4" fill="#06b6d4" stroke="#ffffff" stroke-width="1.0"/>')

        # 4) Human GT Eyes drawn ON TOP as sharp yellow X crosses (with dark halo for legibility!)
        for ex, ey in c["gt_eyes"]:
            cx, cy = px + ex * sx_c, py + ey * sy_c
            L.append(f'  <line x1="{cx-3.5:.1f}" y1="{cy-3.5:.1f}" x2="{cx+3.5:.1f}" y2="{cy+3.5:.1f}" stroke="#000" stroke-width="2.8" stroke-opacity="0.65"/>')
            L.append(f'  <line x1="{cx+3.5:.1f}" y1="{cy-3.5:.1f}" x2="{cx-3.5:.1f}" y2="{cy+3.5:.1f}" stroke="#000" stroke-width="2.8" stroke-opacity="0.65"/>')
            L.append(f'  <line x1="{cx-3.5:.1f}" y1="{cy-3.5:.1f}" x2="{cx+3.5:.1f}" y2="{cy+3.5:.1f}" stroke="#facc15" stroke-width="1.7"/>')
            L.append(f'  <line x1="{cx+3.5:.1f}" y1="{cy-3.5:.1f}" x2="{cx-3.5:.1f}" y2="{cy+3.5:.1f}" stroke="#facc15" stroke-width="1.7"/>')

        L.append('</g>')
        L.append(f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw}" height="{ph}" rx="4" fill="none" stroke="#64748b" stroke-width="1.0"/>')

        # Crisp vector caption + per-panel numeric NME readout underneath (zero overlap on photo!)
        ff_str = f"FF: {ff['nme_diag_pct']:.2f}%" if ff is not None else "FF: MISS"
        yn_str = f"YN: {yn['nme_diag_pct']:.2f}%" if yn is not None else "YN: MISS"
        ff_col = C_GREEN if ff is not None else C_RED
        yn_col = "#b91c1c" if (yn is None or (ff is not None and yn["nme_diag_pct"] > ff["nme_diag_pct"])) else C_BLUE
        L.append(f'<text x="{px+pw/2:.1f}" y="{py+ph+15}" text-anchor="middle" font-family="{SANS}" font-size="9.4" font-weight="700" fill="{C_DARK}">{title}</text>')
        L.append(f'<text x="{px+pw/2:.1f}" y="{py+ph+29}" text-anchor="middle" font-family="{SANS}" font-size="8.6" font-weight="700">'
                 f'<tspan fill="{ff_col}">{ff_str}</tspan><tspan fill="#64748b">  |  </tspan><tspan fill="{yn_col}">{yn_str}</tspan></text>')
        sub_note = {
            "case1_success_clean":    "Both lock GT eyes",
            "case1_success_bokeh5":   "Tight eye lock under r=5",
            "case1_success_lowlight": "YuNet fails; FF locks",
            "case2_pose_bokeh3":      "Strong yaw + defocus",
            "case3_failure_clean":    "Dark tilt: FF misses",
        }[key]
        L.append(f'<text x="{px+pw/2:.1f}" y="{py+ph+42}" text-anchor="middle" font-family="{SANS}" font-size="8.0" fill="#555">{sub_note}</text>')

    L.append("</svg>")
    save_fig("fig5_qualitative", "\n".join(L), W, H)


# =============================================================================
# FIGURE 6: Pure-Integer Reference Core & Dual-Tier SRAM/Flash Accounting (Split from old Fig. 1!)
# =============================================================================
def build_fig6_runtime() -> None:
    W, H = 920, 238
    fl_d = v5["focusface_l_nocwd_3seed"]["lsq_int16head_qat"]["pure_int_delta_ap50"]["mean"]
    L = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="{C_BG}"/>',
        '<defs>',
        '  <marker id="arr6" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        f'    <path d="M 0 1 L 10 5 L 0 9 z" fill="{C_GREEN}"/>',
        '  </marker>',
        '</defs>',
        f'<rect x="10" y="10" width="496" height="218" rx="8" fill="#f5fbf7" stroke="{C_GREEN}" stroke-width="1.3"/>',
        f'<text x="258" y="29" text-anchor="middle" font-family="{SANS}" font-size="10.8" font-weight="700" fill="{C_GREEN}">(a) Pure-Integer 0-FP Runtime (ESP32-S3 MCU &amp; Apple M4 Verified: 0 FP Insns)</text>',

        f'<rect x="518" y="10" width="392" height="218" rx="8" fill="#f6f9fd" stroke="{C_BLUE}" stroke-width="1.3"/>',
        f'<text x="714" y="29" text-anchor="middle" font-family="{SANS}" font-size="11.2" font-weight="700" fill="{C_BLUE}">(b) Accounted Working Arena vs. Read-Only Flash/ROM</text>',
    ]

    # Left: 2x3 integer operator chain
    ops = [
        (24,  44, 146, 56, "1. Q8 Area / Q16 ROI", "Matches INTER_AREA", "MAE 0.002/255 (0 FP)"),
        (185, 44, 146, 56, "2. INT8×INT8 Conv", "INT32 acc + Q31 req.", "Fused bias + ReLU"),
        (346, 44, 146, 56, "3. Q15 Sigmoid LUT", "513-entry 16-bit table", "Max err: 6.7×10⁻⁵"),
        (24,  118, 146, 56, "4. Q16 Exp LUT", "513-entry wh decode", "Max rel err: 0.069%"),
        (185, 118, 146, 56, "5. isqrt32 Joint Score", "p = isqrt(p_cls · p_obj)", "Max err: 2.2×10⁻⁴"),
        (346, 118, 146, 56, "6. Div-Free Q4 NMS", "Cross-mult int IoU", "0/10,000 mismatches"),
    ]
    for x, y, w, h, t, s1, s2 in ops:
        L.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="#fff" stroke="{C_GREEN}" stroke-width="1.2"/>')
        L.append(f'<text x="{x+w/2}" y="{y+17}" text-anchor="middle" font-family="{SANS}" font-size="9.5" font-weight="700" fill="{C_DARK}">{t}</text>')
        L.append(f'<text x="{x+w/2}" y="{y+32}" text-anchor="middle" font-family="{SANS}" font-size="8.6" fill="#374151">{s1}</text>')
        L.append(f'<text x="{x+w/2}" y="{y+46}" text-anchor="middle" font-family="{SANS}" font-size="8.4" font-weight="700" fill="{C_GREEN}">{s2}</text>')

    L.append(f'<line x1="170" y1="72" x2="183" y2="72" stroke="{C_GREEN}" stroke-width="1.5" marker-end="url(#arr6)"/>')
    L.append(f'<line x1="331" y1="72" x2="344" y2="72" stroke="{C_GREEN}" stroke-width="1.5" marker-end="url(#arr6)"/>')
    L.append(f'<line x1="170" y1="146" x2="183" y2="146" stroke="{C_GREEN}" stroke-width="1.5" marker-end="url(#arr6)"/>')
    L.append(f'<line x1="331" y1="146" x2="344" y2="146" stroke="{C_GREEN}" stroke-width="1.5" marker-end="url(#arr6)"/>')
    L.append(f'<path d="M419,100 L419,109 L97,109 L97,116" fill="none" stroke="{C_GREEN}" stroke-width="1.3" marker-end="url(#arr6)"/>')
    L.append(f'<rect x="24" y="186" width="468" height="30" rx="5" fill="#e8f6ee" stroke="{C_GREEN}" stroke-width="1.0"/>')
    L.append(f'<text x="258" y="205" text-anchor="middle" font-family="{SANS}" font-size="8.7" font-weight="700" fill="#14532d">ESP32-S3 (240 MHz LX7+PIE): 0 FP insns · Face-L 51.2 ms (19.5 FPS 2C) / ROI 37.0 ms (27.0 FPS) · ΔAP50={fl_d:+.2f}</text>')

    # Right: Horizontal stacked bar chart of Working SRAM (Act + Scratch/LUT) vs Flash/ROM Weights
    models_mem = [
        ("FocusFace-S (128×96)",  72.0,  5.5,  71.3, C_TEAL),
        ("FocusFace-M (128×96)",  84.0,  5.5,  96.3, C_GREEN),
        ("FocusFace-L (128×96)",  84.0,  5.5, 139.6, C_BLUE),
        ("Matched-YuNet (128×96)",96.0,  5.5,  81.5, C_PURPLE),
        ("FocusAnimal-L (160×128)",120.0, 5.5, 139.6, C_AMBER),
        ("YuNet-2023 (128×96)",  144.0,  5.5,  88.0, C_RED),
    ]
    bx0, by0, bpw, bph = 640, 46, 256, 134
    mmax = 228.0
    def msx(v): return bx0 + (v / mmax) * bpw

    # Budget lines: 100 KiB SRAM limit (Face tier) and 128 KiB SRAM limit (Wildlife tier)
    for bkb, bcol, blbl, dy in [(100.0, C_BLUE, "100 KiB Arena", 11), (128.0, C_AMBER, "128 KiB Arena", 20)]:
        xx = msx(bkb)
        L.append(f'<line x1="{xx:.1f}" y1="{by0}" x2="{xx:.1f}" y2="{by0+bph}" stroke="{bcol}" stroke-width="1.3" stroke-dasharray="3,2"/>')
        L.append(f'<text x="{xx:.1f}" y="{by0+bph+dy}" text-anchor="middle" font-family="{SANS}" font-size="7.4" font-weight="700" fill="{bcol}">{blbl}</text>')

    row_h = bph / len(models_mem)
    for idx, (mlbl, act, scr, rom, col) in enumerate(models_mem):
        yy = by0 + idx * row_h + 3
        bh = row_h - 7
        w_act = msx(act) - bx0
        w_scr = msx(act + scr) - msx(act)
        L.append(f'<text x="{bx0-6}" y="{yy+bh/2+3.2:.1f}" text-anchor="end" font-family="{SANS}" font-size="8.2" font-weight="700" fill="{C_DARK}">{mlbl}</text>')
        L.append(f'<rect x="{bx0}" y="{yy:.1f}" width="{w_act:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
        L.append(f'<rect x="{bx0+w_act:.1f}" y="{yy:.1f}" width="{w_scr:.1f}" height="{bh:.1f}" rx="1" fill="#94a3b8"/>')
        L.append(f'<rect x="{bx0+w_act+w_scr+2.5:.1f}" y="{yy+1.2:.1f}" width="103" height="{bh-2.4:.1f}" rx="2" fill="#f6f9fd" fill-opacity="0.92"/>')
        L.append(f'<text x="{bx0+w_act+w_scr+4:.1f}" y="{yy+bh/2+3.2:.1f}" font-family="{SANS}" font-size="7.7" font-weight="700" fill="{C_DARK}">{act+scr:.1f} KiB (ROM {rom:.0f} KiB)</text>')

    L.append(f'<rect x="530" y="{by0+bph+24}" width="368" height="20" rx="4" fill="#eef4fb" stroke="{C_BLUE}" stroke-width="0.8"/>')
    L.append(f'<text x="714" y="{by0+bph+37}" text-anchor="middle" font-family="{SANS}" font-size="8.1" font-weight="700" fill="{C_BLUE}">Read-only Flash/ROM (weights) is NOT counted toward SRAM threshold</text>')
    L.append("</svg>")
    save_fig("fig6_runtime", "\n".join(L), W, H)


def main() -> None:
    print("=== Generating V5 True-Vector Publication Figures (SVG + Vector PDF + PNG) ===")
    build_fig1_arch()
    build_fig2_defocus()
    build_fig3_pareto()
    build_fig4_ablation()
    build_fig5_qualitative()
    build_fig6_runtime()
    print("=== All 6 V5 Vector Figures Generated ===")


if __name__ == "__main__":
    main()
