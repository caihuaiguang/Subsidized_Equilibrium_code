#!/usr/bin/env python3
"""Generate fig/welfare_ratios.{pdf,png}: the coordinator's baseline objective
F_alpha^0 at Nash / max-SW CCE / local WSE from the Nash start / local WSE from
the uniform start, as a share of the welfare optimum, on the uniform random
games of Appendix C.7.

Grid: rows = game classes (2 players / 2 actions, 2 players / 3 actions,
3 players / 2 actions), columns = alpha (1.1, 1.5, 2.0).
Each panel: four violins -- F_alpha^0 at the Nash profile (where R = 0, so
F_alpha^0 = SW), at the welfare-maximizing CCE (a free correlation device
pays no subsidy, so its F_alpha^0 is its SW at every alpha; cce_sweep.py),
at the local WSE BlockAscent reaches from the Nash start, and at the local
WSE BlockAscent reaches from the uniform start (both endpoints certified).
y = F_alpha^0 / OPT, OPT = max SW over pure profiles, the exact welfare
optimum because SW is multi-affine in the mixed strategies, so its maximum
over the product of simplices is attained at a pure profile. Since
F_alpha^0 = SW - (alpha-1) R charges the baseline subsidy, even the global
WSE can sit below the optimum. Reads the shipped results CSVs (uniform-init
endpoints from uniform_init_sweep.py) and redraws the games
with run_sweep.draw_game (deterministic seeds), so the figure is
reproducible end to end from the package.
"""
import csv
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'random_games'))
import run_sweep as rs  # noqa: E402

ALPHAS = rs.ALPHAS
CLASSES = ((('2x2', 'unif', 2, 2, 1), '2 players\n2 actions'),
           (('3x3', 'unif', 2, 3, 5), '2 players\n3 actions'),
           (('3p2a', 'unif', 3, 2, 7), '3 players\n2 actions'))
LEVELS = ('NE', 'CCE', 'local', 'unif')
LEVEL_NAMES = ('Nash', 'CCE', 'local\nWSE\n(Nash)',
               'local\nWSE\n(uniform)')
COL = {'NE': '#b8b8b8', 'CCE': '#e67e22',
       'local': '#5dade2', 'unif': '#1a5276'}


def collect():
    """One row per (game, alpha): the four welfare ratios."""
    rows = []
    rg = os.path.join(HERE, 'random_games')

    def opt_of(u):
        return float(u.sum(axis=-1).max())

    # free-device benchmark, alpha-independent (cce_sweep.py output)
    cce = {(r['class'], int(r['game_id'])): float(r['sw_cce']) / float(r['opt'])
           for r in csv.DictReader(open(os.path.join(rg, 'results_cce.csv')))}
    unif = {(r['class'], int(r['game_id']), float(r['alpha'])): float(r['F_unif'])
            for r in csv.DictReader(open(os.path.join(rg, 'results_uniform.csv')))}
    for r in csv.DictReader(open(os.path.join(rg, 'results_partA.csv'))):
        if r['dist'] != 'unif':
            continue  # the Gaussian slice has negative-opt games; text only
        gid = int(r['game_id'])
        u = rs.draw_game('unif', 2, 2, (1, gid))
        opt = opt_of(u)
        rows.append({'class': '2x2', 'alpha': float(r['alpha']),
                     'NE': float(r['SW_nash']) / opt,      # S=0 at Nash: F=SW
                     'CCE': cce[('2x2', gid)],
                     'local': float(r['F_local']) / opt,
                     'unif': unif[('2x2', gid, float(r['alpha']))] / opt})
    for r in csv.DictReader(open(os.path.join(rg, 'results_partB.csv'))):
        cls = r['game_class']
        gid = int(r['game_id'])
        u = (rs.draw_game('unif', 2, 3, (5, gid)) if cls == '3x3'
             else rs.draw_game('unif', 3, 2, (7, gid)))
        opt = opt_of(u)
        rows.append({'class': cls, 'alpha': float(r['alpha']),
                     'NE': float(r['SW_nash']) / opt,      # S=0 at Nash: F=SW
                     'CCE': cce[(cls, gid)],
                     'local': float(r['F_nashstart']) / opt,
                     'unif': unif[(cls, gid, float(r['alpha']))] / opt})
    return rows


def draw(rows):
    fig, axes = plt.subplots(3, 3, figsize=(7.0, 3.8), sharex=True, sharey=True)
    for i, ((cls, dist, n_p, m, seed_tag), clabel) in enumerate(CLASSES):
        for j, a in enumerate(ALPHAS):
            ax = axes[i, j]
            sub = [r for r in rows if r['class'] == cls and r['alpha'] == a]
            data = [[min(1.0, r[lv]) for r in sub] for lv in LEVELS]
            med = [np.median(d) for d in data]
            vp = ax.violinplot(data, positions=[0, 1, 2, 3], widths=0.78,
                               showmedians=False, showextrema=False)
            for k, body in enumerate(vp['bodies']):
                body.set_facecolor(COL[LEVELS[k]])
                body.set_edgecolor('none')
                body.set_alpha(0.85)
            for k in range(4):
                ax.plot([k - 0.32, k + 0.32], [med[k]] * 2, color='white',
                        lw=1.6, zorder=5, solid_capstyle='butt')
                ax.plot([k - 0.32, k + 0.32], [med[k]] * 2, color='#333333',
                        lw=0.6, zorder=6, solid_capstyle='butt')
            ax.set_xticks([0, 1, 2, 3])
            if i == 0:
                ax.set_title(rf'$\alpha={a}$', fontsize=9, pad=3)
            if j == 0:
                ax.set_ylabel(clabel, fontsize=9, rotation=90, labelpad=6,
                              linespacing=1.4)
            ax.set_ylim(-0.02, 1.06)
            ax.set_xlim(-0.55, 3.55)
            ax.tick_params(labelsize=7, length=2, pad=1.5)
            ax.spines[['top', 'right']].set_visible(False)
    for j in range(3):
        axes[2, j].set_xticklabels(LEVEL_NAMES, fontsize=7)
    fig.text(0.045, 0.5, r'$F_\alpha^0$ / welfare optimum',
             va='center', rotation='vertical', fontsize=9)
    fig.tight_layout(rect=(0.115, 0.01, 1, 1), h_pad=0.6, w_pad=0.4)
    out = os.path.join(HERE, 'fig', 'welfare_ratios.pdf')
    fig.savefig(out, bbox_inches='tight')
    fig.savefig(os.path.join(HERE, 'fig', 'welfare_ratios.png'), dpi=200,
                bbox_inches='tight')
    print('wrote', out, 'and welfare_ratios.png')
    plt.close(fig)


if __name__ == '__main__':
    draw(collect())
