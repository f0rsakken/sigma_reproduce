"""Generate 4 benchmark comparison SVG figures for report appendix."""
import math, textwrap

# ── helpers ──────────────────────────────────────────────────────────────────

def svg_open(w, h, title=""):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" font-family="Arial,Helvetica,sans-serif">\n'
            f'<!-- {title} -->\n'
            f'<rect width="{w}" height="{h}" fill="white"/>\n')

def svg_close():
    return '</svg>\n'

def hsv2hex(h, s, v):
    h = h % 360
    c = v * s
    x = c * (1 - abs((h / 60) % 2 - 1))
    m = v - c
    if   h < 60:  r,g,b = c,x,0
    elif h < 120: r,g,b = x,c,0
    elif h < 180: r,g,b = 0,c,x
    elif h < 240: r,g,b = 0,x,c
    elif h < 300: r,g,b = x,0,c
    else:          r,g,b = c,0,x
    return '#{:02x}{:02x}{:02x}'.format(int((r+m)*255),int((g+m)*255),int((b+m)*255))

BLUE   = '#2166ac'
ORANGE = '#d6604d'
GREEN  = '#4dac26'
GREY   = '#999999'
LBLUE  = '#92c5de'
LORANGE= '#f4a582'

# ── Figure A.1: Speedup horizontal bar chart ─────────────────────────────────

def fig_a1():
    labels = [
        'GNMT (128×2048×4096)',
        'GNMT (320×3072×4096)',
        'GNMT (1632×36548×1024)',
        'GNMT (2048×4096×32)',
        'Transformer (31999×1024×84)',
        'Transformer (84×1024×4096)',
        'NCF (2048×1×128)',
        'NCF (256×256×2048)',
        'DeepBench (1024×16×500k)',
        'DeepBench (35×8457×2560)',
    ]
    speedups = [51.24, 30.96, 3.15, 6.01, 27.10, 26.72, 2.07, 0.97, 31.31, 20.44]
    sigma_eff = [47.4, 68.8, 84.6, 15.9, 61.4, 63.5, 1.5, 94.8, 94.6, 78.0]

    W, H = 820, 440
    lm, rm, tm, bm = 220, 120, 50, 60   # margins
    cw = W - lm - rm
    ch = H - tm - bm
    n = len(labels)
    bar_h = ch / n * 0.6
    gap_h = ch / n * 0.4

    max_sp = 55.0
    x_scale = cw / max_sp

    lines = [svg_open(W, H, "Fig A.1 Speedup")]

    # title
    lines.append(f'<text x="{W//2}" y="30" text-anchor="middle" font-size="14" '
                 f'font-weight="bold">Fig A.1 — SIGMA vs. TPU Speedup (Paper Workloads)</text>')
    lines.append(f'<text x="{W//2}" y="46" text-anchor="middle" font-size="11" '
                 f'fill="#444">128 Flex-DPEs × k=64, BW=128  |  baseline: 128×128 TPU</text>')

    # axis
    lines.append(f'<line x1="{lm}" y1="{tm}" x2="{lm}" y2="{tm+ch}" '
                 f'stroke="#333" stroke-width="1.5"/>')
    lines.append(f'<line x1="{lm}" y1="{tm+ch}" x2="{lm+cw}" y2="{tm+ch}" '
                 f'stroke="#333" stroke-width="1.5"/>')

    # x-axis ticks & grid
    ticks = [0, 10, 20, 30, 40, 50]
    for t in ticks:
        x = lm + t * x_scale
        lines.append(f'<line x1="{x:.1f}" y1="{tm}" x2="{x:.1f}" y2="{tm+ch}" '
                     f'stroke="#ddd" stroke-width="1" stroke-dasharray="4,3"/>')
        lines.append(f'<line x1="{x:.1f}" y1="{tm+ch}" x2="{x:.1f}" y2="{tm+ch+5}" '
                     f'stroke="#555" stroke-width="1"/>')
        lines.append(f'<text x="{x:.1f}" y="{tm+ch+18}" text-anchor="middle" '
                     f'font-size="11" fill="#333">{t}×</text>')

    lines.append(f'<text x="{lm+cw/2}" y="{H-8}" text-anchor="middle" '
                 f'font-size="12" fill="#333">Speedup over TPU</text>')

    # baseline line at 1×
    x1 = lm + 1.0 * x_scale
    lines.append(f'<line x1="{x1:.1f}" y1="{tm}" x2="{x1:.1f}" y2="{tm+ch}" '
                 f'stroke="#d6604d" stroke-width="1.5" stroke-dasharray="6,3"/>')

    # bars
    for i, (lbl, sp, eff) in enumerate(zip(labels, speedups, sigma_eff)):
        y_center = tm + i * (ch / n) + (ch / n) / 2
        y_bar = y_center - bar_h / 2
        bar_w = sp * x_scale
        color = BLUE if sp >= 1.0 else ORANGE

        lines.append(f'<rect x="{lm}" y="{y_bar:.1f}" width="{bar_w:.1f}" '
                     f'height="{bar_h:.1f}" fill="{color}" rx="2"/>')
        # value label
        label_x = lm + bar_w + 4
        lines.append(f'<text x="{label_x:.1f}" y="{y_center+4:.1f}" '
                     f'font-size="11" fill="#333">{sp:.1f}×</text>')
        # efficiency annotation
        lines.append(f'<text x="{lm + bar_w - 4:.1f}" y="{y_center+4:.1f}" '
                     f'text-anchor="end" font-size="10" fill="white">eff={eff:.0f}%</text>')
        # y-axis label
        lines.append(f'<text x="{lm-6}" y="{y_center+4:.1f}" text-anchor="end" '
                     f'font-size="10" fill="#333">{lbl}</text>')

    # legend
    lx, ly = lm + cw - 110, tm + 10
    lines.append(f'<rect x="{lx}" y="{ly}" width="12" height="12" fill="{BLUE}" rx="2"/>')
    lines.append(f'<text x="{lx+16}" y="{ly+10}" font-size="11">SIGMA speedup ≥ 1×</text>')
    lines.append(f'<rect x="{lx}" y="{ly+18}" width="12" height="12" fill="{ORANGE}" rx="2"/>')
    lines.append(f'<text x="{lx+16}" y="{ly+28}" font-size="11">SIGMA speedup &lt; 1×</text>')

    lines.append(svg_close())
    return ''.join(lines)


# ── Figure A.2: Sparsity sweep line chart ────────────────────────────────────

def fig_a2():
    sparsity  = [0,   30,   50,   70,   80,   90]
    sigma_eff = [98.5, 95.0, 93.9, 81.6, 49.5, 13.1]
    tpu_eff   = [94.1, 46.1, 23.5,  8.5,  3.8,  0.9]
    speedup   = [0.52, 2.10, 7.99, 53.45, 166.60, 1009.28]

    W, H = 720, 400
    lm, rm, tm, bm = 65, 100, 50, 60
    cw = W - lm - rm
    ch = H - tm - bm

    x_vals = [lm + (s/90.0) * cw for s in sparsity]

    def y_eff(v):   return tm + ch - (v/100.0) * ch
    def y_sp(v):    return tm + ch - (math.log10(max(v,0.1)) / math.log10(1200)) * ch

    lines = [svg_open(W, H, "Fig A.2 Sparsity Sweep")]

    lines.append(f'<text x="{W//2}" y="28" text-anchor="middle" font-size="14" '
                 f'font-weight="bold">Fig A.2 — Efficiency &amp; Speedup vs. Sparsity</text>')
    lines.append(f'<text x="{W//2}" y="44" text-anchor="middle" font-size="11" '
                 f'fill="#444">GNMT 128×2048×4096  |  sparsity applied equally to MK and KN matrices</text>')

    # axes
    lines.append(f'<line x1="{lm}" y1="{tm}" x2="{lm}" y2="{tm+ch}" stroke="#333" stroke-width="1.5"/>')
    lines.append(f'<line x1="{lm}" y1="{tm+ch}" x2="{lm+cw}" y2="{tm+ch}" stroke="#333" stroke-width="1.5"/>')
    lines.append(f'<line x1="{lm+cw}" y1="{tm}" x2="{lm+cw}" y2="{tm+ch}" stroke="#888" stroke-width="1.5"/>')

    # left y-axis labels (efficiency %)
    for v in [0, 25, 50, 75, 100]:
        y = y_eff(v)
        lines.append(f'<line x1="{lm-4}" y1="{y:.1f}" x2="{lm+cw}" y2="{y:.1f}" '
                     f'stroke="#eee" stroke-width="1"/>')
        lines.append(f'<text x="{lm-8}" y="{y+4:.1f}" text-anchor="end" '
                     f'font-size="11" fill="#2166ac">{v}%</text>')
    lines.append(f'<text x="14" y="{tm+ch//2}" text-anchor="middle" '
                 f'font-size="12" fill="{BLUE}" transform="rotate(-90,14,{tm+ch//2})">Efficiency (%)</text>')

    # right y-axis labels (speedup, log scale)
    sp_ticks = [0.5, 1, 2, 5, 10, 50, 100, 500, 1000]
    for v in sp_ticks:
        y = y_sp(v)
        if tm <= y <= tm + ch:
            lines.append(f'<line x1="{lm}" y1="{y:.1f}" x2="{lm+cw+4}" y2="{y:.1f}" '
                         f'stroke="#eee" stroke-width="1" stroke-dasharray="3,3"/>')
            lines.append(f'<text x="{lm+cw+8}" y="{y+4:.1f}" '
                         f'font-size="11" fill="{GREEN}">{v}×</text>')
    lines.append(f'<text x="{W-14}" y="{tm+ch//2}" text-anchor="middle" '
                 f'font-size="12" fill="{GREEN}" transform="rotate(90,{W-14},{tm+ch//2})">Speedup (log)</text>')

    # x-axis ticks
    for s in sparsity:
        x = lm + (s/90.0) * cw
        lines.append(f'<line x1="{x:.1f}" y1="{tm+ch}" x2="{x:.1f}" y2="{tm+ch+5}" stroke="#555" stroke-width="1"/>')
        lines.append(f'<text x="{x:.1f}" y="{tm+ch+18}" text-anchor="middle" font-size="11" fill="#333">{s}%</text>')
    lines.append(f'<text x="{lm+cw//2}" y="{H-8}" text-anchor="middle" font-size="12" fill="#333">Sparsity</text>')

    # SIGMA efficiency line
    pts = ' '.join(f'{x:.1f},{y_eff(v):.1f}' for x,v in zip(x_vals, sigma_eff))
    lines.append(f'<polyline points="{pts}" fill="none" stroke="{BLUE}" stroke-width="2.5"/>')
    for x,v in zip(x_vals, sigma_eff):
        lines.append(f'<circle cx="{x:.1f}" cy="{y_eff(v):.1f}" r="4" fill="{BLUE}"/>')

    # TPU efficiency line
    pts = ' '.join(f'{x:.1f},{y_eff(v):.1f}' for x,v in zip(x_vals, tpu_eff))
    lines.append(f'<polyline points="{pts}" fill="none" stroke="{LBLUE}" stroke-width="2.5" stroke-dasharray="6,3"/>')
    for x,v in zip(x_vals, tpu_eff):
        lines.append(f'<circle cx="{x:.1f}" cy="{y_eff(v):.1f}" r="4" fill="{LBLUE}"/>')

    # Speedup line
    pts = ' '.join(f'{x:.1f},{y_sp(v):.1f}' for x,v in zip(x_vals, speedup))
    lines.append(f'<polyline points="{pts}" fill="none" stroke="{GREEN}" stroke-width="2.5"/>')
    for x,v in zip(x_vals, speedup):
        lines.append(f'<circle cx="{x:.1f}" cy="{y_sp(v):.1f}" r="4" fill="{GREEN}"/>')

    # legend
    lx, ly = lm + 20, tm + 12
    for color, dash, label in [
        (BLUE,  '',     'SIGMA efficiency'),
        (LBLUE, '6,3',  'TPU efficiency'),
        (GREEN, '',     'Speedup (log scale, right axis)'),
    ]:
        lines.append(f'<line x1="{lx}" y1="{ly+6}" x2="{lx+24}" y2="{ly+6}" '
                     f'stroke="{color}" stroke-width="2.5" stroke-dasharray="{dash}"/>')
        lines.append(f'<text x="{lx+30}" y="{ly+10}" font-size="11">{label}</text>')
        ly += 18

    lines.append(svg_close())
    return ''.join(lines)


# ── Figure A.3: Dataflow comparison bar chart ─────────────────────────────────

def fig_a3():
    labels = ['KN-Stationary\n(weight-stat.)', 'MK-Stationary\n(input-stat.)', 'No Local\nReuse']
    cycles = [5279, 3654, 65544]
    eff    = [48.8, 70.6,  3.9]
    colors = [LBLUE, BLUE, GREY]
    best   = [False, True, False]

    W, H = 600, 400
    lm, rm, tm, bm = 70, 90, 60, 60
    cw = W - lm - rm
    ch = H - tm - bm
    n = len(labels)
    bar_w = cw / n * 0.55
    gap   = cw / n

    max_cy = 70000
    y_scale = ch / max_cy

    lines = [svg_open(W, H, "Fig A.3 Dataflow")]

    lines.append(f'<text x="{W//2}" y="28" text-anchor="middle" font-size="14" '
                 f'font-weight="bold">Fig A.3 — Dataflow Comparison</text>')
    lines.append(f'<text x="{W//2}" y="44" text-anchor="middle" font-size="11" '
                 f'fill="#444">GNMT 128×2048×4096, k=64, 128 DPEs</text>')

    # axes
    lines.append(f'<line x1="{lm}" y1="{tm}" x2="{lm}" y2="{tm+ch}" stroke="#333" stroke-width="1.5"/>')
    lines.append(f'<line x1="{lm}" y1="{tm+ch}" x2="{lm+cw}" y2="{tm+ch}" stroke="#333" stroke-width="1.5"/>')
    lines.append(f'<line x1="{lm+cw}" y1="{tm}" x2="{lm+cw}" y2="{tm+ch}" stroke="#888" stroke-width="1.5"/>')

    # y gridlines
    for v in [0, 10000, 20000, 30000, 40000, 50000, 60000, 70000]:
        y = tm + ch - v * y_scale
        lines.append(f'<line x1="{lm}" y1="{y:.1f}" x2="{lm+cw}" y2="{y:.1f}" '
                     f'stroke="#eee" stroke-width="1"/>')
        lines.append(f'<text x="{lm-6}" y="{y+4:.1f}" text-anchor="end" '
                     f'font-size="11" fill="#333">{v//1000}k</text>')
    lines.append(f'<text x="14" y="{tm+ch//2}" text-anchor="middle" '
                 f'font-size="12" fill="#333" transform="rotate(-90,14,{tm+ch//2})">Total Cycles</text>')

    # right axis (efficiency)
    for v in [0, 25, 50, 75, 100]:
        y = tm + ch - (v/100.0) * ch
        lines.append(f'<text x="{lm+cw+8}" y="{y+4:.1f}" '
                     f'font-size="11" fill="{ORANGE}">{v}%</text>')
    lines.append(f'<text x="{W-14}" y="{tm+ch//2}" text-anchor="middle" '
                 f'font-size="12" fill="{ORANGE}" transform="rotate(90,{W-14},{tm+ch//2})">Overall Efficiency (%)</text>')

    # bars
    for i, (lbl, cy, ef, col, is_best) in enumerate(zip(labels, cycles, eff, colors, best)):
        xc = lm + (i + 0.5) * gap
        x0 = xc - bar_w / 2
        bh = cy * y_scale
        y0 = tm + ch - bh

        if is_best:
            lines.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{bar_w:.1f}" '
                         f'height="{bh:.1f}" fill="{col}" rx="3" '
                         f'stroke="#1a5276" stroke-width="2"/>')
            lines.append(f'<text x="{xc:.1f}" y="{y0-6:.1f}" text-anchor="middle" '
                         f'font-size="11" font-weight="bold" fill="#1a5276">★ auto-selected</text>')
        else:
            lines.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{bar_w:.1f}" '
                         f'height="{bh:.1f}" fill="{col}" rx="3"/>')

        lines.append(f'<text x="{xc:.1f}" y="{y0-20 if is_best else y0-6:.1f}" '
                     f'text-anchor="middle" font-size="11">{cy:,}</text>')

        # efficiency dot on right axis
        ey = tm + ch - (ef/100.0) * ch
        lines.append(f'<circle cx="{lm+cw}" cy="{ey:.1f}" r="6" fill="{ORANGE}" stroke="white" stroke-width="1.5"/>')
        lines.append(f'<line x1="{xc:.1f}" y1="{tm+ch//2:.1f}" x2="{lm+cw:.1f}" y2="{ey:.1f}" '
                     f'stroke="{ORANGE}" stroke-width="1" stroke-dasharray="3,2" opacity="0.7"/>')
        lines.append(f'<text x="{lm+cw+14}" y="{ey+4:.1f}" font-size="11" fill="{ORANGE}">{ef}%</text>')

        # x label
        for j, part in enumerate(lbl.split('\n')):
            lines.append(f'<text x="{xc:.1f}" y="{tm+ch+18+j*14}" text-anchor="middle" '
                         f'font-size="11" fill="#333">{part}</text>')

    lines.append(svg_close())
    return ''.join(lines)


# ── Figure A.4: DPE size DSE dual-axis chart ──────────────────────────────────

def fig_a4():
    k_vals  = [8,    16,    32,    64,    128,   256]
    cycles  = [23437, 12346, 6260,  3635,  2332,  1670]
    eff     = [87.8,  83.0,  82.0,  70.6,  55.1,  38.4]

    W, H = 620, 400
    lm, rm, tm, bm = 65, 90, 60, 60
    cw = W - lm - rm
    ch = H - tm - bm
    n = len(k_vals)
    bar_w = cw / n * 0.5
    gap   = cw / n

    max_cy = 26000
    y_scale = ch / max_cy

    lines = [svg_open(W, H, "Fig A.4 DPE DSE")]

    lines.append(f'<text x="{W//2}" y="28" text-anchor="middle" font-size="14" '
                 f'font-weight="bold">Fig A.4 — DPE Size Design-Space Exploration</text>')
    lines.append(f'<text x="{W//2}" y="44" text-anchor="middle" font-size="11" '
                 f'fill="#444">GNMT 128×2048×4096  |  blue bars: total cycles, orange line: overall efficiency</text>')

    # axes
    lines.append(f'<line x1="{lm}" y1="{tm}" x2="{lm}" y2="{tm+ch}" stroke="#333" stroke-width="1.5"/>')
    lines.append(f'<line x1="{lm}" y1="{tm+ch}" x2="{lm+cw}" y2="{tm+ch}" stroke="#333" stroke-width="1.5"/>')
    lines.append(f'<line x1="{lm+cw}" y1="{tm}" x2="{lm+cw}" y2="{tm+ch}" stroke="#888" stroke-width="1.5"/>')

    # y gridlines (left axis - cycles)
    for v in range(0, 27000, 5000):
        y = tm + ch - v * y_scale
        lines.append(f'<line x1="{lm}" y1="{y:.1f}" x2="{lm+cw}" y2="{y:.1f}" '
                     f'stroke="#eee" stroke-width="1"/>')
        lines.append(f'<text x="{lm-6}" y="{y+4:.1f}" text-anchor="end" '
                     f'font-size="11" fill="{BLUE}">{v//1000}k</text>')
    lines.append(f'<text x="14" y="{tm+ch//2}" text-anchor="middle" '
                 f'font-size="12" fill="{BLUE}" transform="rotate(-90,14,{tm+ch//2})">Total Cycles</text>')

    # right axis (efficiency)
    for v in [0, 25, 50, 75, 100]:
        y = tm + ch - (v/100.0) * ch
        lines.append(f'<text x="{lm+cw+8}" y="{y+4:.1f}" '
                     f'font-size="11" fill="{ORANGE}">{v}%</text>')
    lines.append(f'<text x="{W-14}" y="{tm+ch//2}" text-anchor="middle" '
                 f'font-size="12" fill="{ORANGE}" transform="rotate(90,{W-14},{tm+ch//2})">Overall Efficiency (%)</text>')

    # bars + x labels
    xc_list = []
    for i, (k, cy) in enumerate(zip(k_vals, cycles)):
        xc = lm + (i + 0.5) * gap
        xc_list.append(xc)
        x0 = xc - bar_w / 2
        bh = cy * y_scale
        y0 = tm + ch - bh
        lines.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{bar_w:.1f}" '
                     f'height="{bh:.1f}" fill="{BLUE}" rx="3" opacity="0.85"/>')
        lines.append(f'<text x="{xc:.1f}" y="{y0-5:.1f}" text-anchor="middle" '
                     f'font-size="10">{cy//1000}k</text>')
        lines.append(f'<text x="{xc:.1f}" y="{tm+ch+18}" text-anchor="middle" '
                     f'font-size="11" fill="#333">k={k}</text>')

    # efficiency line
    pts = ' '.join(f'{x:.1f},{tm + ch - (e/100.0)*ch:.1f}' for x,e in zip(xc_list, eff))
    lines.append(f'<polyline points="{pts}" fill="none" stroke="{ORANGE}" stroke-width="2.5"/>')
    for x, e in zip(xc_list, eff):
        ey = tm + ch - (e/100.0) * ch
        lines.append(f'<circle cx="{x:.1f}" cy="{ey:.1f}" r="5" fill="{ORANGE}" stroke="white" stroke-width="1.5"/>')
        lines.append(f'<text x="{x:.1f}" y="{ey-8:.1f}" text-anchor="middle" '
                     f'font-size="10" fill="{ORANGE}">{e}%</text>')

    # paper default annotation
    k64_x = xc_list[3]   # k=64
    lines.append(f'<text x="{k64_x:.1f}" y="{tm+ch+36}" text-anchor="middle" '
                 f'font-size="10" fill="#1a5276">★ paper default</text>')

    lines.append(svg_close())
    return ''.join(lines)


# ── write files ───────────────────────────────────────────────────────────────

import os, pathlib
out_dir = pathlib.Path(__file__).parent

for name, fn in [
    ('fig_a1_speedup.svg',    fig_a1),
    ('fig_a2_sparsity.svg',   fig_a2),
    ('fig_a3_dataflow.svg',   fig_a3),
    ('fig_a4_dse.svg',        fig_a4),
]:
    path = out_dir / name
    path.write_text(fn())
    print(f"written: {path}")
