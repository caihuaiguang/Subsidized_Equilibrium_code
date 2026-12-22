#!/usr/bin/env python3
"""Uniform-initialized BlockAscent on the random games of Appendix C.7.

For every uniform game of the local-vs-global scan (same MASTER_SEED, same
run_sweep.draw_game calls), runs the paper's Algorithm 1 (BlockAscent) from
the uniform mixed profile -- each player starts at the barycenter of the
simplex, 1/m per action -- with the same eps/thresholds as the shipped sweep
(BA_EPS = 1e-10, BA_MAXITER = 2000), and LP-certifies the endpoint with the
same oracle (max_dev_gain_lp <= TOL_WSE = 1e-9).  Deterministic: no RNG, the
uniform start is a constant, so one run per (game, alpha).

Output: results_uniform.csv -- one row per (class, game_id, alpha):
  class, dist, game_id, alpha, F_unif, SW_unif, unif_ok (certified),
  unif_ba_steps, lp_failures, plus F_nashstart joined off the shipped
  results_part{A,B}.csv for side-by-side comparison.

Run:  python3 uniform_init_sweep.py [--bench 20]
"""
import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
import run_sweep as rs  # noqa: E402
from run_sweep import (BA_EPS, BA_MAXITER, TOL_WSE, ALPHAS,  # noqa: E402
                       draw_game, nash_2p, nash_3p2a, nash_fallback,
                       select_nash, F_alpha, social_welfare, max_dev_gain_lp)
from algorithms.block_ascent import block_ascent  # noqa: E402


def uniform_start(n_p, m):
    return [np.full(m, 1.0 / m) for _ in range(n_p)]


def work(task):
    game_class, gid = task
    if game_class == '2x2':
        n_p, m = 2, 2
        u = draw_game('unif', n_p, m, (1, gid))
    elif game_class == '3x3':
        n_p, m = 2, 3
        u = draw_game('unif', n_p, m, (5, gid))
    else:
        n_p, m = 3, 2
        u = draw_game('unif', n_p, m, (7, gid))
    rows = []
    t0 = time.perf_counter()
    for alpha in ALPHAS:
        s0 = [s.copy() for s in uniform_start(n_p, m)]
        sig, info = block_ascent(u, alpha, s0, eps=BA_EPS,
                                 max_iter=BA_MAXITER)
        f = F_alpha(u, sig, alpha)
        gain = max_dev_gain_lp(u, sig, alpha)
        rows.append({
            'class': game_class, 'dist': 'unif', 'game_id': gid,
            'alpha': alpha, 'F_unif': f, 'SW_unif': social_welfare(u, sig),
            'unif_ok': int(gain <= TOL_WSE), 'unif_ba_steps': info['steps'],
            'lp_failures': info['lp_failures'],
        })
    return rows, (time.perf_counter() - t0) * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', type=int, default=0,
                    help='only run the first N games per class')
    args = ap.parse_args()

    nA = rs.N_A if not args.bench else args.bench
    nB = rs.N_B if not args.bench else args.bench
    tasks = [('2x2', g) for g in range(nA)]
    tasks += [('3x3', g) for g in range(nB)]
    tasks += [('3p2a', g) for g in range(nB)]
    out = os.path.join(HERE, 'results_uniform.csv')
    t0 = time.time()
    rows = []
    with Pool(6) as pool:
        for i, (rws, ms) in enumerate(pool.imap_unordered(work, tasks)):
            rows.extend(rws)
            if (i + 1) % 500 == 0:
                print(f'[sweep] {i + 1}/{len(tasks)} games, '
                      f'{time.time() - t0:.0f}s', flush=True)
    rows.sort(key=lambda r: (r['class'], r['game_id'], r['alpha']))

    # join the Nash-started endpoint off the shipped sweep outputs
    # (partA column is F_local, partB is F_nashstart -- same quantity)
    shipped = {}
    for f, cls, key in (('results_partA.csv', '2x2', 'F_local'),
                        ('results_partB.csv', '3x3', 'F_nashstart'),
                        ('results_partB.csv', '3p2a', 'F_nashstart')):
        with open(os.path.join(HERE, f)) as h:
            for r in csv.DictReader(h):
                if r.get('game_class', cls) == cls and r['dist'] == 'unif':
                    shipped[(cls, int(r['game_id']),
                             float(r['alpha']))] = float(r[key])
    for r in rows:
        r['F_nashstart'] = shipped[(r['class'], r['game_id'], r['alpha'])]

    cols = ['class', 'dist', 'game_id', 'alpha', 'F_unif', 'SW_unif',
            'unif_ok', 'unif_ba_steps', 'lp_failures', 'F_nashstart']
    with open(out, 'w', newline='') as h:
        w = csv.DictWriter(h, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f'[done] wrote {out} ({len(rows)} rows, '
          f'{time.time() - t0:.0f}s)')
    nfail = sum(r['lp_failures'] for r in rows)
    nok = sum(r['unif_ok'] for r in rows)
    print(f'[done] certified endpoints: {nok}/{len(rows)}, '
          f'lp_failures total: {nfail}')


if __name__ == '__main__':
    main()
