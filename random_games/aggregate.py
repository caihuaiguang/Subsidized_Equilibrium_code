#!/usr/bin/env python3
"""Aggregate the random-game CSVs into the numbers quoted in Appendix C.7.

Read-only: recomputes every statistic from the per-game CSVs produced by
run_sweep.py (Nash starts) and uniform_init_sweep.py (uniform starts),
plus the free-device benchmark results_cce.csv (cce_sweep.py).
Run after the sweeps:  python3 aggregate.py

Note: the shipped partA/partB CSVs also carry the exact-global and
202-start proxy-global columns of this appendix's earlier draft
(F_global, F_best, gap_norm, ...); those columns stay on disk for
provenance but are no longer quoted in the paper and are not printed
here.
"""
import csv
import os

import numpy as np

import run_sweep as rs

HERE = os.path.dirname(os.path.abspath(__file__))
ALPHAS = (1.1, 1.5, 2.0)
TOL = 1e-9

# class -> (n_players, actions, seed_tag, n_games, partA? , nash_start_F key)
CLASSES = (('2x2', 2, 2, 1, 2000, 'F_local'),
           ('3x3', 2, 3, 5, 1000, 'F_nashstart'),
           ('3p2a', 3, 2, 7, 1000, 'F_nashstart'))


def load(name):
    with open(os.path.join(HERE, name)) as f:
        return list(csv.DictReader(f))


def fl(r, k):
    v = r[k]
    if v in ('', 'inf', '-inf', 'nan'):
        return np.nan
    return float(v)


def q(vals, p):
    vals = sorted(vals)
    if not vals:
        return float('nan')
    k = (len(vals) - 1) * p
    lo, hi = int(np.floor(k)), int(np.ceil(k))
    if lo == hi:
        return vals[lo]
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def optimum(cls, gid):
    """Welfare optimum = max SW over pure profiles (exact: SW is
    multi-affine, so its max over the product of simplices is attained
    at a pure profile)."""
    for c, n_p, m, seed, _, _ in CLASSES:
        if c == cls:
            u = rs.draw_game('unif', n_p, m, (seed, gid))
            return float(u.sum(axis=-1).max())
    raise KeyError(cls)


def cells(rows, cls):
    """Uniform-slice rows of one class, grouped by alpha."""
    out = {}
    for a in ALPHAS:
        sub = [r for r in rows
               if r.get('game_class', cls) == cls and r['dist'] == 'unif'
               and fl(r, 'alpha') == a]
        out[a] = sub
    return out


def fig4_view(rows_u, rows_nash, cls, fkey, cce):
    """Figure 4 view: F_alpha at NE / Nash-started local WSE /
    uniform-started local WSE / max-SW CCE, as a share of the optimum."""
    print(f'--- {cls}: F_alpha / optimum (NE, CCE, Nash-start, uniform-start)')
    for a in ALPHAS:
        sub = [r for r in rows_nash
               if r.get('game_class', cls) == cls and r['dist'] == 'unif'
               and fl(r, 'alpha') == a]
        ne, loc, uni, dev = [], [], [], []
        for r in sub:
            gid = int(r['game_id'])
            o = optimum(cls, gid)
            ne.append(fl(r, 'SW_nash') / o)
            loc.append(fl(r, fkey) / o)
            uni.append(fl(rows_u[(cls, gid, a)], 'F_unif') / o)
            dev.append(cce[(cls, gid)])
        for tag, v in (('NE', ne), ('CCE', dev), ('NashWSE', loc),
                       ('UnifWSE', uni)):
            print(f'  a={a} {tag:8s}: median={q(v, .5):.3f} p10={q(v, .1):.3f} '
                  f'mean={np.mean(v):.3f} '
                  f'P(<0.9)={sum(1 for x in v if x < 0.9) / len(v):.3f}')
        drops = [fl(r, fkey) - fl(r, 'SW_nash') for r in sub]
        print(f'  a={a} Nash-start lift: min F(local)-F(NE) = {min(drops):.2e} '
              f'(below -1e-9: {sum(1 for d in drops if d < -TOL)})')


def init_view(rows_u, rows_nash, cls, fkey):
    """Initialization dependence: the two starts per (class, alpha)."""
    print(f'--- {cls}: Nash start vs uniform start')
    all_below = []
    for a in ALPHAS:
        sub = [r for r in rows_nash
               if r.get('game_class', cls) == cls and r['dist'] == 'unif'
               and fl(r, 'alpha') == a]
        same = better = worse = below = 0
        dsum = []
        for r in sub:
            gid = int(r['game_id'])
            o = optimum(cls, gid)
            fu, fn = fl(rows_u[(cls, gid, a)], 'F_unif'), fl(r, fkey)
            fne = fl(r, 'SW_nash')
            d = fu - fn
            if abs(d) <= TOL:
                same += 1
            elif d > 0:
                better += 1
            else:
                worse += 1
            dsum.append(d / o)
            if fu < fne - TOL:
                below += 1
            all_below.append(fu < fne - TOL)
        n = len(sub)
        print(f'  a={a}: coincide={same / n:.3f} unif>nash={better / n:.3f} '
              f'unif<nash={worse / n:.3f} | mean(unif-nash)/opt='
              f'{100 * np.mean(dsum):+.2f} pts | P(unif<F(NE))={below / n:.3f}')
    print(f'  overall P(unif endpoint < F(NE)) = {np.mean(all_below):.3f}')


def alpha_min_view(rowsC):
    """Part C: is the Nash profile already a WSE at alpha = 1?"""
    rowsU = [r for r in rowsC if r['dist'] == 'unif']
    am_fin, n_inf = [], 0
    for r in rowsU:
        if r['alpha_min_lp'] == 'inf':
            n_inf += 1
        else:
            am_fin.append(float(r['alpha_min_lp']))
    n = len(rowsU)
    p_eq1 = sum(1 for v in am_fin if v <= 1 + 1e-9) / n
    print(f'--- alpha_min (2x2, uniform slice): N={n} '
          f'P(alpha_min=1)={p_eq1:.4f} P(alpha_min=inf)={n_inf / n:.4f}')
    print(f'  alpha_min (finite): median={q(am_fin, .5):.3f} '
          f'mean={np.mean(am_fin):.3f} p90={q(am_fin, .9):.3f} '
          f'max={max(am_fin):.3f}')


def main():
    rowsA = load('results_partA.csv')
    rowsB = load('results_partB.csv')
    rowsC = load('results_partC.csv')
    rowsU = load('results_uniform.csv')
    cce = {(r['class'], int(r['game_id'])): fl(r, 'sw_cce') / fl(r, 'opt')
           for r in load('results_cce.csv')}
    unif = {(r['class'], int(r['game_id']), fl(r, 'alpha')): r for r in rowsU}

    nok = sum(int(r['unif_ok']) for r in rowsU)
    print(f'uniform-start endpoints certified: {nok}/{len(rowsU)}, '
          f'lp_failures total={sum(int(r["lp_failures"]) for r in rowsU)}')

    print('=' * 74)
    print('FIGURE 4 VIEW (uniform games only)')
    fig4_view(unif, rowsA, '2x2', 'F_local', cce)
    fig4_view(unif, rowsB, '3x3', 'F_nashstart', cce)
    fig4_view(unif, rowsB, '3p2a', 'F_nashstart', cce)

    print('=' * 74)
    print('INITIALIZATION DEPENDENCE (Nash start vs uniform start)')
    init_view(unif, rowsA, '2x2', 'F_local')
    init_view(unif, rowsB, '3x3', 'F_nashstart')
    init_view(unif, rowsB, '3p2a', 'F_nashstart')

    print('=' * 74)
    alpha_min_view(rowsC)


if __name__ == '__main__':
    main()
