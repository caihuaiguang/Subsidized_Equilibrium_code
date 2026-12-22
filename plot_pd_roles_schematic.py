#!/usr/bin/env python3
"""Generate fig/pd_roles.{svg,pdf,png}: Nash vs Welfare-Stability Equilibrium roles in
the Prisoner's Dilemma (Figure 1 of the paper).

Two-panel schematic for the canonical PD (T=0, R=-5, P=-9, S=-15), each panel
showing the payoff matrix flanked by the two players (person icons):
  (a) Nash equilibrium: each player's best response is D, locking in the
      boxed (D,D) = (-9,-9) cell, social welfare -18; with no subsidy the
      coordinator's baseline objective F_alpha^0 = SW = -18.
  (b) Welfare-Stability Equilibrium: a coordinator commits to a public rule
      under which players choose (C,C) and complying players are paid their
      deviation gain plus a small bonus (5 + O(eta) on C; baseline subsidy
      R = 10), making compliance a strict best response; the (C,C) = (-5,-5)
      cell is stabilized, social welfare rises to -10, and at alpha = 1.3 the
      coordinator's baseline objective F_alpha^0 = -10 - 10(0.3) = -13 > -18,
      so the contract is worth its price (the threshold is alpha* = 1.8).
All numbers match the paper (Section 1, Section 4.3, Section 7.2).

Visual discipline: one neutral ink plus one accent per panel (red for the
Nash regime, blue for the WSE regime); two type sizes, bold only on
the social-welfare line. Pipeline: SVG master (glyphs as paths, no font
dependency) -> rsvg-convert -> PDF; PNG for preview. Coordinates are
inch-like (equal aspect), so the person icons stay round.
"""
import os
import subprocess
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import (Circle, Wedge, Rectangle,
                                FancyArrowPatch, FancyBboxPatch)

matplotlib.rcParams.update({'font.size': 12, 'figure.dpi': 300,
                            'svg.fonttype': 'path'})

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, 'fig')
os.makedirs(FIGDIR, exist_ok=True)

INK = '#333333'      # neutral: matrix, players, labels, notes
RED = '#c0392b'      # accent, panel (a): the Nash regime
BLUE = '#2980b9'     # accent, panel (b): coordinator / WSE regime

XW, YH = 3.4, 2.15   # per-panel coordinate span (inch-like, equal aspect)
MW, MH = 0.78, 0.42  # matrix cell width/height
MOX, MOY = 0.92, 0.44  # matrix origin (bottom-left of the 2x2 grid)
P1X, P2X, PY = 0.42, 2.98, 0.60   # player icon positions

FS = 10.5            # the one label size
CELL_FS = 10.0       # payoff pairs: a hair smaller so the parentheses sit
                     # well inside the highlight box and off the grid lines
CELL_TEXT = [[r'$(-5,\,-5)$', r'$(-15,\,0)$'],
             [r'$(0,\,-15)$', r'$(-9,\,-9)$']]


def person(ax, x, y, name, action):
    """Person icon: half-disk torso with the name inside, round head on top,
    action caption below. Always neutral ink."""
    ax.add_patch(Wedge((x, y), 0.30, 0, 180, facecolor='white',
                       edgecolor=INK, lw=1.6, zorder=3))
    ax.add_patch(Circle((x, y + 0.38), 0.13, facecolor='white',
                        edgecolor=INK, lw=1.6, zorder=3))
    ax.text(x, y + 0.09, name, ha='center', va='center', fontsize=FS,
            color=INK, zorder=4)
    ax.text(x, y - 0.22, action, ha='center', va='center', fontsize=FS,
            color=INK, zorder=4)


def matrix(ax, hl, accent):
    """Payoff matrix (rows: P1 C/D top-to-bottom, cols: P2 C/D) with the
    stabilized cell hl=(row, col) boxed in the panel accent."""
    for i in range(3):
        ax.plot([MOX, MOX + 2 * MW], [MOY + i * MH] * 2, color=INK,
                lw=1.0, zorder=2)
        ax.plot([MOX + i * MW] * 2, [MOY, MOY + 2 * MH], color=INK,
                lw=1.0, zorder=2)
    for r in range(2):
        for c in range(2):
            ax.text(MOX + (c + 0.5) * MW, MOY + (1.5 - r) * MH,
                    CELL_TEXT[r][c], ha='center', va='center',
                    fontsize=CELL_FS, zorder=3)
    for r, lab in ((0, 'C'), (1, 'D')):
        ax.text(MOX - 0.09, MOY + (1.5 - r) * MH, lab, ha='center',
                va='center', fontsize=FS, color=INK)
    for c, lab in ((0, 'C'), (1, 'D')):
        ax.text(MOX + (c + 0.5) * MW, MOY + 2 * MH + 0.07, lab,
                ha='center', va='center', fontsize=FS, color=INK)
    r, c = hl
    # Inset the highlight inside the cell so the stroke neither protrudes
    # beyond the matrix border nor crosses the cell text.
    ax.add_patch(Rectangle((MOX + c * MW + 0.03, MOY + (1 - r) * MH + 0.03),
                           MW - 0.06, MH - 0.06,
                           fill=False, edgecolor=accent, lw=2.0, zorder=4))


def arrow(ax, p, q, col, ls='-', lw=1.5, rad=0.0):
    ax.add_patch(FancyArrowPatch(
        p, q, arrowstyle='-|>', mutation_scale=12, lw=lw, color=col,
        ls=ls, zorder=1, shrinkA=2, shrinkB=2,
        connectionstyle=f'arc3,rad={rad}'))


def bottom(ax, sw, f_line, accent):
    """Two-line bottom block: welfare (bold accent) and the F_alpha account
    (neutral ink)."""
    ax.text(XW / 2, 0.27, sw, ha='center', va='center', fontsize=11,
            fontweight='bold', color=accent)
    ax.text(XW / 2, 0.10, f_line, ha='center', va='center', fontsize=FS,
            color=INK)


def new_panel(fig, pos, title):
    ax = fig.add_subplot(pos)
    ax.set_xlim(0, XW)
    ax.set_ylim(0, YH)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=12, pad=2)
    return ax


def draw():
    fig = plt.figure(figsize=(7.0, 2.3))

    # ---- (a) Nash equilibrium ----
    ax = new_panel(fig, 121, '(a) Nash equilibrium')
    matrix(ax, (1, 1), RED)                       # (D,D) cell boxed
    person(ax, P1X, PY, 'P1', 'plays D')
    person(ax, P2X, PY, 'P2', 'plays D')
    arrow(ax, (P1X + 0.35, PY + 0.23), (MOX - 0.03, MOY + 0.28), INK)
    arrow(ax, (P2X - 0.35, PY + 0.23), (MOX + 2 * MW + 0.03, MOY + 0.28), INK)
    ax.text(XW / 2, 1.74, 'unilateral defection pays $0>-5$,\nso both defect',
            ha='center', va='center', fontsize=FS, color=INK)
    bottom(ax, r'social welfare $=-18$',
           r'no subsidy: $R=0$, so $F_{\alpha}^{0}=-18$', RED)

    # ---- (b) Welfare-Stability Equilibrium ----
    ax = new_panel(fig, 122, '(b) Welfare-Stability Equilibrium')
    ax.add_patch(FancyBboxPatch((1.15, 1.76), 1.10, 0.26,
                                boxstyle='round,pad=0.02', facecolor=BLUE,
                                edgecolor=BLUE, zorder=3))
    ax.text(1.70, 1.89, 'Coordinator', ha='center', va='center',
            fontsize=FS, color='white', zorder=4)
    # Dashed arrows from the box sides, bowed outward (wide canopy) so they
    # stay clear of the two annotation lines below the box.
    arrow(ax, (1.16, 1.86), (P1X + 0.05, PY + 0.54), BLUE, ls='--', rad=0.62)
    arrow(ax, (2.24, 1.86), (P2X - 0.05, PY + 0.54), BLUE, ls='--', rad=-0.62)
    ax.text(XW / 2, 1.64, r'players choose $(C,C)$ under $t_i$',
            ha='center', va='center', fontsize=9, color=BLUE)
    ax.text(XW / 2, 1.50, r'pay $5{+}O(\eta)$ on $C$; $R=10$',
            ha='center', va='center', fontsize=9, color=BLUE)
    matrix(ax, (0, 0), BLUE)                      # (C,C) cell boxed
    person(ax, P1X, PY, 'P1', 'plays C')
    person(ax, P2X, PY, 'P2', 'plays C')
    arrow(ax, (P1X + 0.35, PY + 0.23), (MOX - 0.03, MOY + 0.56), INK)
    arrow(ax, (P2X - 0.35, PY + 0.23), (MOX + 2 * MW + 0.03, MOY + 0.56), INK)
    bottom(ax, r'social welfare $=-10$',
           r'at $\alpha=1.3$: $F_{\alpha}^{0}=-10-10(0.3)=-13>-18$', BLUE)

    fig.tight_layout(pad=0.3)
    # SVG is the master; the PDF is derived from it (rsvg-convert).
    svg = os.path.join(FIGDIR, 'pd_roles.svg')
    fig.savefig(svg, bbox_inches='tight')
    print('wrote', svg)
    pdf = os.path.join(FIGDIR, 'pd_roles.pdf')
    subprocess.run(['rsvg-convert', '-f', 'pdf', '-o', pdf, svg], check=True)
    print('wrote', pdf)
    png = os.path.join(FIGDIR, 'pd_roles.png')
    fig.savefig(png, bbox_inches='tight')
    print('wrote', png)
    plt.close(fig)


if __name__ == '__main__':
    draw()
