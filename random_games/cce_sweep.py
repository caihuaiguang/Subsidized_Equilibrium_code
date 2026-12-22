#!/usr/bin/env python3
"""Welfare-maximizing CCE benchmark on the random games of Appendix C.7
(2026 arXiv preprint).

For every uniform game of the local-vs-global scan (same MASTER_SEED, same
run_sweep.draw_game calls), computes the welfare-maximizing coarse
correlated equilibrium (CCE) with one LP per game, in the
Papadimitriou-Roughgarden / Moulin-Vial "commit to a pure action" form --
the same system as ce_exp2_pd.py: variables p(a) >= 0 over the M joint
actions, sum_a p(a) = 1, and for every player i and pure action a_i':
    sum_a p(a) * [u_i(a) - u_i(a_i', a_{-i})] >= 0.
Maximize sum_a p(a) * SW(a).  A correlation device charges no subsidy, so
its coordinator value is F_alpha = SW(maxCCE) at every alpha; the paper
compares it with F_alpha at the local WSE (Nash-started BlockAscent) and
the global WSE.

Anchors asserted before the sweep:
  - the paper PD (run_sweep.U_PD, action 0 = C): unique CCE is the Nash
    point mass (D,D), SW = -18 (Appendix D);
  - the worked example of Sec. 7.2 (matrix of ce_exp2_pd.py): max CCE
    = 9365/421 ~ 22.2447 (LP-duality certificate in results/ce_results.txt).

Run:  python3 cce_sweep.py              # anchors + full sweep + report
      python3 cce_sweep.py --bench 20   # quick probe
Output: results_cce.csv -- one row per uniform game:
  class (2x2 / 3x3 / 3p2a), game_id, n_players, M, sw_cce, opt,
  and per-alpha comparisons joined off the shipped results_part{A,B}.csv:
  F_local, F_global, cce_ge_local, cce_ge_global (tolerance 1e-9),
  plus the ratios-to-opt used by the Figure 4 violins.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_sweep as rs  # noqa: E402

ALPHAS = rs.ALPHAS
TOL = 1e-9
TOL_CMP = 1e-9   # F vs SW comparison slack
TOL_ANCHOR = 1e-6

# Worked-example bimatrix (Sec. 7.2; identical to ce_exp2_pd.py).
EXP2_U1 = np.array([[5., 7., 15.],
                    [7., 10., 5.],
                    [1., 12., 12.]])
EXP2_U2 = np.array([[14., 13., 10.],
                    [3., 1., 0.],
                    [2., 0., 14.]])


def max_sw_cce(u):
    """Welfare-maximizing CCE value of a game tensor u[a1..an, player]."""
    n = u.shape[-1]
    grid = u.shape[:-1]
    M = int(np.prod(grid))
    sw = u.sum(axis=-1).reshape(M)                      # SW per joint action
    # constraint rows: player i commits to pure d instead of a_i
    rows = []
    for i in range(n):
        ui = u[..., i]
        for d in range(grid[i]):
            sl = [slice(None)] * len(grid)
            sl[i] = d
            committed = np.expand_dims(ui[tuple(sl)], axis=i)
            rows.append((ui - committed).reshape(M))
    A_ub = -np.asarray(rows)                            # -diff . p <= 0
    res = linprog(-sw, A_ub=A_ub, b_ub=np.zeros(len(rows)),
                  A_eq=np.ones((1, M)), b_eq=np.array([1.0]),
                  bounds=[(0, None)] * M, method='highs')
    assert res.status == 0, res.message
    assert (np.asarray(rows) @ res.x).min() >= -1e-7    # feasibility recheck
    return float(res.fun * -1.0), res.x


def max_sw_cce_loop(u):
    """Independent reimplementation (explicit loops, no broadcasting) for
    cross-validation: same PR/Moulin-Vial system, written per cell."""
    import itertools
    n = u.shape[-1]
    grid = u.shape[:-1]
    acts = list(itertools.product(*[range(g) for g in grid]))
    M = len(acts)
    sw = np.array([sum(u[a + (i,)] for i in range(n)) for a in acts])
    rows = []
    for i in range(n):
        for d in range(grid[i]):
            r = np.zeros(M)
            for k, a in enumerate(acts):
                a2 = list(a)
                a2[i] = d
                r[k] = u[a + (i,)] - u[tuple(a2) + (i,)]
            rows.append(r)
    A_ub = -np.asarray(rows)
    res = linprog(-sw, A_ub=A_ub, b_ub=np.zeros(len(rows)),
                  A_eq=np.ones((1, M)), b_eq=np.array([1.0]),
                  bounds=[(0, None)] * M, method='highs')
    assert res.status == 0, res.message
    return float(-res.fun)


def anchors():
    print('[anchor] paper PD: unique CCE = point mass (D,D), SW = -18 ...',
          flush=True)
    val, p = max_sw_cce(rs.U_PD)
    assert abs(val - (-18.0)) < TOL_ANCHOR, val
    dd = rs.U_PD.shape[0] * rs.U_PD.shape[1] - 1        # flat index of (D,D)
    assert p[dd] > 1 - 1e-6, p                          # all mass on (D,D)
    print(f'[anchor] PD OK: max-SW CCE = {val:.6f}, mass(D,D) = {p[dd]:.6f}',
          flush=True)

    print('[anchor] worked example: max CCE = 9365/421 ~ 22.2447 ...',
          flush=True)
    u = np.stack([EXP2_U1, EXP2_U2], axis=-1)
    val, _ = max_sw_cce(u)
    want = 9365.0 / 421.0
    assert abs(val - want) < 1e-4, (val, want)
    print(f'[anchor] worked example OK: max-SW CCE = {val:.6f} '
          f'(9365/421 = {want:.6f})', flush=True)

    print('[anchor] cross-check vs loop reimplementation, 10 games/class ...',
          flush=True)
    rng = np.random.default_rng(42)
    for shape in ((2, 2, 2), (3, 3, 2), (2, 2, 2, 3)):
        for _ in range(10):
            u = rng.random(shape)
            v1, _ = max_sw_cce(u)
            v2 = max_sw_cce_loop(u)
            assert abs(v1 - v2) < 1e-8, (shape, v1, v2)
    print('[anchor] cross-check OK: vectorized == loop, 30 games',
          flush=True)
    print('[anchor] ALL ANCHORS PASSED', flush=True)


def iter_games():
    """The 4000 uniform games of the scan, with the class tags used in
    results_part{A,B}.csv (game_id ranges match run_sweep.main)."""
    for gid in range(2000):
        yield '2x2', gid, rs.draw_game('unif', 2, 2, (1, gid))
    for gid in range(1000):
        yield '3x3', gid, rs.draw_game('unif', 2, 3, (5, gid))
    for gid in range(1000):
        yield '3p2a', gid, rs.draw_game('unif', 3, 2, (7, gid))


def load_f_values():
    """F_local / F_global per (class, game_id, alpha) from the shipped CSVs."""
    f = {}
    for r in csv.DictReader(open(os.path.join(HERE, 'results_partA.csv'))):
        if r['dist'] != 'unif':
            continue
        k = ('2x2', int(r['game_id']), float(r['alpha']))
        f[k] = (float(r['F_local']), float(r['F_global']),
                float(r['SW_nash']))
    for r in csv.DictReader(open(os.path.join(HERE, 'results_partB.csv'))):
        k = (r['game_class'], int(r['game_id']), float(r['alpha']))
        f[k] = (float(r['F_nashstart']), float(r['F_best']),
                float(r['SW_nash']))
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', type=int, default=0)
    args = ap.parse_args()

    anchors()
    fvals = load_f_values()

    rng = np.random.default_rng(0)
    rows = []
    t0 = time.time()
    n_done = 0
    for cls, gid, u in iter_games():
        if args.bench and n_done >= args.bench:
            break
        sw_cce, _ = max_sw_cce(u)
        opt = float(u.sum(axis=-1).max())
        assert sw_cce <= opt + 1e-9, (cls, gid, sw_cce, opt)
        row = {'class': cls, 'game_id': gid, 'n_players': u.shape[-1],
               'M': int(np.prod(u.shape[:-1])),
               'sw_cce': sw_cce, 'opt': opt}
        for a in ALPHAS:
            f_loc, f_glb, sw_ne = fvals[(cls, gid, a)]
            assert sw_cce >= sw_ne - 1e-7, (cls, gid, a, sw_cce, sw_ne)
            row[f'F_local_a{a}'] = f_loc
            row[f'F_global_a{a}'] = f_glb
            row[f'cce_ge_local_a{a}'] = int(sw_cce > f_loc + TOL_CMP)
            row[f'cce_ge_global_a{a}'] = int(sw_cce > f_glb + TOL_CMP)
        rows.append(row)
        n_done += 1
        if n_done % 500 == 0:
            print(f'[sweep] {n_done} games, {time.time()-t0:.0f}s', flush=True)

    out = os.path.join(HERE, 'results_cce.csv')
    fields = list(rows[0].keys())
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f'[done] wrote {out} ({len(rows)} games, {time.time()-t0:.0f}s)',
          flush=True)

    # ── Report: every number the paper's C.4 CCE paragraph may quote ──────
    print('\n===== CCE vs WSE (uniform games) =====')
    for cls in ('2x2', '3x3', '3p2a'):
        sub = [r for r in rows if r['class'] == cls]
        for a in ALPHAS:
            loc = np.array([r[f'F_local_a{a}'] for r in sub])
            glb = np.array([r[f'F_global_a{a}'] for r in sub])
            cce = np.array([r['sw_cce'] for r in sub])
            opt = np.array([r['opt'] for r in sub])
            print(f"{cls} a={a}: N={len(sub)} "
                  f"P(CCE>=local)={np.mean(cce >= loc - TOL_CMP):.3f} "
                  f"P(CCE>=global)={np.mean(cce >= glb - TOL_CMP):.3f} "
                  f"median sw_cce/opt={np.median(cce/opt):.3f} "
                  f"median F_loc/opt={np.median(loc/opt):.3f} "
                  f"median F_glb/opt={np.median(glb/opt):.3f} "
                  f"mean(F_loc-cce)/opt={np.mean((loc-cce)/opt):+.4f} "
                  f"p10(F_loc-cce)/opt={np.percentile((loc-cce)/opt, 10):+.4f} "
                  f"P(cce=opt)={np.mean(np.abs(cce-opt) <= 1e-9):.3f}")
        # alpha-independent CCE facts
        cce = np.array([r['sw_cce'] for r in sub])
        opt = np.array([r['opt'] for r in sub])
        print(f"{cls}: median sw_cce/opt={np.median(cce/opt):.3f} "
              f"mean={np.mean(cce/opt):.3f} "
              f"p10={np.percentile(cce/opt, 10):.3f} "
              f"P(<0.9)={np.mean(cce/opt < 0.9):.3f} P(=opt)="
              f"{np.mean(np.abs(cce-opt) <= 1e-9):.3f}")


if __name__ == '__main__':
    main()
