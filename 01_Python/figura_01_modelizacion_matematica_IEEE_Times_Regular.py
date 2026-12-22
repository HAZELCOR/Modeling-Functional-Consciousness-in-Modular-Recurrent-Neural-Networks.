#!/usr/bin/env python3
"""Figure 1 — IEEE Access full-width schematic (6.9 in).

Architecture only: six functional modules, gated workspace exchange,
recurrent state update. No H1–H9 experimental results or intervention protocols.
The routes are conceptual, not the complete 21-block connectivity mask.

Usage: python3 figura_01_modelizacion_matematica_IEEE_Times_Regular.py
Dependency: matplotlib
Outputs: SVG (editable vectors), PDF (vectors), PNG (600 dpi).
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent / 'Figuras_Modelizacion'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Tinos', 'Liberation Serif'],
    'font.size': 8.5, 'font.weight': 'normal',
    'svg.fonttype': 'none', 'pdf.fonttype': 42,
    'savefig.facecolor': 'white',
})
# The supplied IEEE Access template has 6.972 in usable page width.
# 6.90 in fits inside those margins; use as a full-width, not single-column, figure.
fig, ax = plt.subplots(figsize=(6.90, 3.85), dpi=160)
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
ax.set_xlim(0, 100)
ax.set_ylim(0, 56)
ax.axis('off')
fig.subplots_adjust(left=.01, right=.99, top=.99, bottom=.01)

NAVY = '#14263D'
MUTED = '#526277'
CYAN = '#00AEEA'       # neon blue
LIME = '#00C994'       # neon green
PURPLE = '#945BFA'     # neon violet
PINK = '#F0359C'       # neon magenta
AMBER = '#E5A600'      # vivid amber
STROKE = '#DAE3EB'
FILL = '#F8FBFE'

def rect(x, y, w, h, edge=STROKE, face='white', r=1.15, lw=1.0):
    patch = FancyBboxPatch((x, y), w, h,
        boxstyle=f'round,pad=0.04,rounding_size={r}',
        linewidth=lw, edgecolor=edge, facecolor=face, zorder=2)
    ax.add_patch(patch)
    return patch

def txt(x, y, s, size=8, color=NAVY, weight='normal', ha='center', va='center'):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight,
            ha=ha, va=va, zorder=7)

def node(x, y, w, h, heading, detail, color, face='white', heading_size=8.6, detail_size=7.2):
    rect(x, y, w, h, edge=color, face=face, r=1.2, lw=1.55)
    txt(x+w/2, y+h*.64, heading, heading_size, NAVY, 'normal')
    txt(x+w/2, y+h*.29, detail, detail_size, color)

def arrow(p1, p2, color, lw=1.8, double=False, style='solid', ms=10):
    ax.add_patch(FancyArrowPatch(p1, p2,
        arrowstyle='<|-|>' if double else '-|>',
        mutation_scale=ms, linewidth=lw, linestyle=style,
        color=color, connectionstyle='arc3,rad=0',
        shrinkA=0, shrinkB=0, zorder=4))

# Figure header and panel titles. The IEEE figure number/caption should be in Word, not the artwork.
txt(35.8, 53.3, 'SIX-MODULE RECURRENT ARCHITECTURE', 9.0, NAVY, 'normal')
txt(86.1, 53.3, 'WORKSPACE GATING', 7.5, NAVY, 'normal')
rect(.8, 7.6, 70.6, 43.1, edge=STROKE, face='#FBFDFF', r=1.25, lw=1.0)
rect(73.0, 7.6, 26.2, 43.1, edge=STROKE, face='#FBFDFF', r=1.25, lw=1.0)

# Four source/satellite modules. Connections are separated, noncrossing, and land on distinct M3 ports.
left_x, left_w, left_h = 5.0, 24.2, 7.0
modules = [
    (40.4, 'M1  PERCEPTION', 'sensory input', CYAN),
    (30.5, 'M2  MEMORY', 'bistable dynamics', PURPLE),
    (20.6, 'M5  EVALUATION', 'recurrent processing', LIME),
    (10.7, 'M6  ACTION', 'output state', AMBER),
]
for y, heading, detail, color in modules:
    node(left_x, y, left_w, left_h, heading, detail, color)

# M3 has four distinct ports: no crossings or overlaid arrowheads.
node(45.8, 22.8, 14.5, 13.6, 'M3', 'WORKSPACE', CYAN,
     face='#EDF9FF', heading_size=11.0, detail_size=7.2)
# One clear exchange path per module, in neon cyan; positions are schematic.
ports = [33.7, 31.2, 28.7, 26.2]
for (y, _, _, _), py in zip(modules, ports):
    arrow((left_x + left_w + .7, y + left_h/2), (45.2, py), CYAN,
          lw=1.8, double=True, ms=8.8)

# External input enters M1; only M3->M4 is drawn on right.
arrow((1.8, 43.9), (4.6, 43.9), LIME, lw=2.0, ms=10)
txt(2.5, 47.8, 'u(t)', 7.7, LIME, 'normal')
node(62.7, 25.2, 7.3, 8.7, 'M4', 'SELF', PINK, face='#FFF1F8',
     heading_size=10.2, detail_size=7.2)
arrow((60.7, 29.55), (62.3, 29.55), PINK, lw=2.2, ms=10)

# Compact legend, entirely below the diagram, not across any edges.
ax.plot([5.0, 9.0], [9.3, 9.3], color=CYAN, lw=2)
txt(10.2, 9.3, 'schematic recurrent exchange', 6.9, MUTED, ha='left')
ax.plot([38.0, 41.5], [9.3, 9.3], color=PINK, lw=2)
txt(42.7, 9.3, 'self-model projection', 6.9, MUTED, ha='left')

# Right: clean vertical mathematical pipeline. No lines touch text.
steps = [
    (41.4, 'Module activity', r'$a_j=\|x_j\|_2/\sqrt{d}$', PURPLE),
    (31.2, 'Workspace gate', r'$\gamma_{3j}=\sigma(\beta[a_j-\theta])$', CYAN),
    (21.0, 'Weighted input', r'$I_3(t)$: gated block sum', LIME),
    (10.8, 'Recurrent state update', 'leak + activation + noise', PINK),
]
for y, heading, detail, color in steps:
    node(75.0, y, 22.2, 7.5, heading, detail, color,
         heading_size=7.15, detail_size=6.0)
for upper, lower in zip(steps, steps[1:]):
    arrow((86.1, upper[0]-.15), (86.1, lower[0]+7.85), MUTED, lw=1.25, ms=8)

# IEEE template: subfigure labels CENTERED BELOW each panel, 8-point Times New Roman, regular.
# Tinos is metrically compatible and used as a fallback if Times New Roman is unavailable.
ax.text(36.1, 5.7, '(a)', fontsize=8, fontweight='normal', fontfamily=['Times New Roman', 'Tinos'], ha='center', va='center', color=NAVY)
ax.text(86.1, 5.7, '(b)', fontsize=8, fontweight='normal', fontfamily=['Times New Roman', 'Tinos'], ha='center', va='center', color=NAVY)

# Neutral technical note: this is a schematic, not a 21-edge adjacency drawing.
txt(50.0, 3.65,
    'Six modules  |  d = 8 per module  |  21 permitted blocks (including 6 local recurrent blocks)',
    7.2, NAVY)
txt(50.0, 1.2,
    'Functional routing is schematic; the complete directed connectivity is defined by the model.',
    6.9, MUTED)

stem = 'Figure_1_Mathematical_Model_IEEE_Times_Regular'
for ext in ('svg', 'pdf', 'png'):
    fig.savefig(OUT / f'{stem}.{ext}', dpi=600, bbox_inches=None,
                pad_inches=0, facecolor='white')
plt.close(fig)
for ext in ('svg','pdf','png'):
    print(OUT / f'{stem}.{ext}')
