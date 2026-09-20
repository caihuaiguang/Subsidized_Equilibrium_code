#!/usr/bin/env python3
"""Generate fig/braess_network.{pdf,png}: the classic Braess paradox network.

A single clean diagram: four nodes (source s, intermediates v, w, sink t)
and five directed edges with their latency functions:
  s->v : l(f)=f   (load-dependent)   v->t : l=1      (fixed)
  s->w : l=1      (fixed)            w->t : l(f)=f   (load-dependent)
  v->w : l=0      (the free Braess edge, dashed)
This is the textbook Braess network (Nisan et al., Ch. 18).
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

matplotlib.rcParams.update({'font.size': 12, 'figure.dpi': 300})

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, 'fig')
os.makedirs(FIGDIR, exist_ok=True)

# Diamond layout
POS = {'s': (0.0, 0.5), 'v': (1.0, 1.0), 'w': (1.0, 0.0), 't': (2.0, 0.5)}

# (tail, head, latency-label, kind)  kind in {lin, fix, braess}
# Canonical Braess: load-dependent edges on OPPOSITE sides (s->v and w->t),
# fixed edges on v->t and s->w, free Braess edge v->w. Edge labels use the
# fraction x on that edge as the latency (x_{sv}, x_{wt}), matching the text.
EDGES = [
    ('s', 'v', r'$x_{sv}$', 'lin'),
    ('v', 't', r'$1$',       'fix'),
    ('s', 'w', r'$1$',       'fix'),
    ('w', 't', r'$x_{wt}$', 'lin'),
    ('v', 'w', r'$0$',       'braess'),
]

EDGE_LW = {'lin': 2.2, 'fix': 2.2, 'braess': 2.2}
EDGE_COL = {'lin': '#c0392b', 'fix': '#555555', 'braess': '#27ae60'}


def draw():
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylim(-0.45, 1.55)
    ax.set_aspect('equal')
    ax.axis('off')

    for tail, head, label, kind in EDGES:
        x0, y0 = POS[tail]
        x1, y1 = POS[head]
        ls = '--' if kind == 'braess' else '-'
        arrow = FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle='-|>', mutation_scale=16,
            lw=EDGE_LW[kind], color=EDGE_COL[kind], ls=ls, zorder=1)
        ax.add_patch(arrow)
        # label position: midpoint, nudged off the edge
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        if (tail, head) == ('v', 'w'):
            mx += 0.16
        elif (tail, head) in [('s', 'v'), ('v', 't')]:
            my += 0.16
        elif (tail, head) in [('s', 'w'), ('w', 't')]:
            my -= 0.16
        ax.text(mx, my, label, fontsize=12, ha='center', va='center',
                zorder=3,
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none',
                          alpha=0.9))

    # nodes
    for name, (x, y) in POS.items():
        ax.scatter([x], [y], s=320, c='white', ec='k', zorder=4, lw=1.4)
        ax.text(x, y, name, fontsize=13, ha='center', va='center',
                fontweight='bold', zorder=5)

    plt.tight_layout()
    out_pdf = os.path.join(FIGDIR, 'braess_network.pdf')
    out_png = os.path.join(FIGDIR, 'braess_network.png')
    plt.savefig(out_pdf, bbox_inches='tight')
    plt.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"saved {out_pdf}")


if __name__ == '__main__':
    draw()
