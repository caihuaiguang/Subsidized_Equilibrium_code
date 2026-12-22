#!/usr/bin/env python3
"""Sanity check: is the CCE set just the NE set in two-player games?  NO.

Evidence produced by this script:
  1. Chicken, exact: max-SW CCE = 10.5 (device mixes 1/2(C,C) + 1/4(C,D)
     + 1/4(D,C)) vs max SW over all NE = 84/9 ~ 9.333 (the mixed NE);
  2. random 2x2 and 3x3 uniform games: exhaustive NE support enumeration
     (LP per support pair; exact for generic games) vs the max-SW CCE LP --
     counts games where CCE strictly exceeds EVERY Nash equilibrium's
     welfare (must happen, else LP would solve PPAD-complete 2p-NE);
     violation count (CCE < some NE welfare) must be 0 (containment);
  3. random 3p2a games: grid-101 approximate NE best welfare vs CCE
     (conservative: the grid may miss NE, so only large-margin strict
     counts are reported), plus strictness vs the shipped Nash SW.

Run:  python3 cce_vs_ne_check.py
"""
import csv
import itertools

import numpy as np
from scipy.optimize import linprog

import run_sweep as rs
from cce_sweep import max_sw_cce


def ne_max_welfare_2p_exact(u):
    """Max SW over all NE of a generic 2-player game u[m,n,2], by
    exhaustive support enumeration (one LP per support pair, plus an
    alternating-LP welfare polish on each face -- every iterate is an
    exact NE of that support)."""
    U1, U2 = u[..., 0], u[..., 1]
    m, n = U1.shape
    S = U1 + U2
    best = -np.inf
    n_ne = 0
    for k1 in range(1, m + 1):
        for S1 in itertools.combinations(range(m), k1):
            for k2 in range(1, n + 1):
                for S2 in itertools.combinations(range(n), k2):
                    nv = m + n
                    # rows are split by side: x-side rows constrain x only
                    Aeq_x, beq_x, Aub_x, bub_x = [], [], [], []
                    Aeq_y, beq_y, Aub_y, bub_y = [], [], [], []
                    rx = np.zeros((1, nv)); rx[0, :m] = 1
                    Aeq_x.append(rx); beq_x.append(1.0)          # sum x = 1
                    ry = np.zeros((1, nv)); ry[0, m:] = 1
                    Aeq_y.append(ry); beq_y.append(1.0)          # sum y = 1
                    for a in S1[:-1]:                             # on y
                        row = np.zeros((1, nv))
                        row[0, m:] = U1[a, :] - U1[S1[-1], :]
                        Aeq_y.append(row); beq_y.append(0.0)
                    for i in range(m):                            # on y
                        if i in S1:
                            continue
                        row = np.zeros((1, nv))
                        row[0, m:] = U1[i, :] - U1[S1[-1], :]
                        Aub_y.append(row); bub_y.append(0.0)
                    for a in S2[:-1]:                             # on x
                        row = np.zeros((1, nv))
                        row[0, :m] = U2[:, a] - U2[:, S2[-1]]
                        Aeq_x.append(row); beq_x.append(0.0)
                    for j in range(n):                            # on x
                        if j in S2:
                            continue
                        row = np.zeros((1, nv))
                        row[0, :m] = U2[:, j] - U2[:, S2[-1]]
                        Aub_x.append(row); bub_x.append(0.0)
                    Aeq = np.vstack(Aeq_x + Aeq_y)
                    beq = np.array(beq_x + beq_y)
                    Aub = np.vstack(Aub_x + Aub_y) if (Aub_x or Aub_y) \
                        else np.zeros((0, nv))
                    bub = np.array(bub_x + bub_y) if (Aub_x or Aub_y) \
                        else np.zeros(0)
                    bounds = ([(0, 1) if i in S1 else (0, 0) for i in range(m)]
                              + [(0, 1) if j in S2 else (0, 0)
                                 for j in range(n)])
                    res = linprog(np.zeros(nv), A_ub=Aub, b_ub=bub,
                                  A_eq=Aeq, b_eq=beq, bounds=bounds,
                                  method='highs')
                    if res.status != 0:
                        continue
                    x, y = res.x[:m], res.x[m:]
                    n_ne += 1
                    # welfare polish: split the constraints by side (each
                    # row lives entirely on one side) and alternate
                    Aeq_x = np.vstack(Aeq_x)[:, :m]; beq_x = np.array(beq_x)
                    Aeq_y = np.vstack(Aeq_y)[:, m:]; beq_y = np.array(beq_y)
                    Aub_x = np.vstack(Aub_x)[:, :m] if Aub_x else None
                    Aub_y = np.vstack(Aub_y)[:, m:] if Aub_y else None
                    for _ in range(6):
                        r1 = linprog(-(S @ y),
                                     A_ub=Aub_x, b_ub=np.array(bub_x),
                                     A_eq=Aeq_x, b_eq=beq_x,
                                     bounds=bounds[:m], method='highs')
                        x = r1.x
                        r2 = linprog(-(x @ S),
                                     A_ub=Aub_y, b_ub=np.array(bub_y),
                                     A_eq=Aeq_y, b_eq=beq_y,
                                     bounds=bounds[m:], method='highs')
                        y = r2.x
                    best = max(best, float(x @ S @ y))
    return best, n_ne


def chicken():
    CHICK = np.array([[[6., 6.], [2., 7.]], [[7., 2.], [0., 0.]]])
    sw_cce, _ = max_sw_cce(CHICK)
    ne_sw, n_ne = ne_max_welfare_2p_exact(CHICK)
    print("=== Chicken (2-player, exact) ===")
    print(f"max-SW CCE            = {sw_cce:.4f}"
          "   (hand solution 10.5 = 1/2(C,C)+1/4(C,D)+1/4(D,C))")
    print(f"max SW over {n_ne} NE   = {ne_sw:.4f}"
          "   (mixed NE 84/9 = 9.3333)")
    print(f"STRICT CCE > max-NE-welfare: {sw_cce > ne_sw + 1e-6}")
    assert abs(sw_cce - 10.5) < 1e-6 and abs(ne_sw - 84.0 / 9.0) < 1e-6


def two_player_random():
    for cls, npl, na, tag in (('2x2', 2, 2, 1), ('3x3', 2, 3, 5)):
        N = 200
        strict = equal = viol = 0
        cce_eq_opt = opt_pureNE = 0
        for gid in range(N):
            u = rs.draw_game('unif', npl, na, (tag, gid))
            sw_cce, _ = max_sw_cce(u)
            ne_sw, _ = ne_max_welfare_2p_exact(u)
            if sw_cce > ne_sw + 1e-6:
                strict += 1
            elif sw_cce >= ne_sw - 1e-6:
                equal += 1
            else:
                viol += 1
            opt = u.sum(-1).max()
            if sw_cce >= opt - 1e-9:
                cce_eq_opt += 1
                k = np.unravel_index(u.sum(-1).argmax(), u.sum(-1).shape)
                if (u[k[0], :, 0].argmax() == k[1]
                        and u[:, k[1], 1].argmax() == k[0]):
                    opt_pureNE += 1
        print(f"\n=== {cls} uniform random, N={N} (exact support enumeration) ===")
        print(f"CCE > max-NE-welfare strictly : {strict}/{N} = {strict/N:.1%}")
        print(f"CCE = max-NE-welfare          : {equal}/{N} = {equal/N:.1%}")
        print(f"VIOLATIONS (CCE < NE welfare) : {viol}   <- must be 0")
        assert viol == 0
        print(f"CCE reaches opt               : {cce_eq_opt}/{N}"
              f" = {cce_eq_opt/N:.1%}"
              f"  (opt cell itself a pure NE in {opt_pureNE} of those)")


def three_player_grid():
    print("\n=== 3p2a uniform random, N=200 (grid 101^3 approximate NE) ===")
    G = 101
    t = np.linspace(0., 1., G)
    t1g = t[:, None, None]
    t2g = t[None, :, None]
    t3g = t[None, None, :]
    sw_nash = {r['game_id']: float(r['SW_nash']) for r in
               csv.DictReader(open('results_partB.csv'))
               if r['game_class'] == '3p2a'}
    EPS = 1e-3
    N = 200
    strict_grid = strict_shipped = 0
    for gid in range(N):
        u = rs.draw_game('unif', 3, 2, (7, gid))
        sw_cce, _ = max_sw_cce(u)
        opt = u.sum(-1).max()
        # bilinear payoff-difference coefficients: d_i(t_j,t_k) = c0+c1 t_j
        # + c2 t_k + c3 t_j t_k  (payoff of action 1 minus action 0)
        cs = []
        for i in range(3):
            U0 = np.take(u[..., i], 0, axis=i)
            U1 = np.take(u[..., i], 1, axis=i)
            c0 = U0[0, 0] - U1[0, 0]
            c1 = (U0[1, 0] - U1[1, 0]) - c0
            c2 = (U0[0, 1] - U1[0, 1]) - c0
            c3 = (U0[1, 1] - U1[1, 1]) - c0 - c1 - c2
            cs.append((c0, c1, c2, c3))
        SW = u.sum(-1)
        sw_grid = (SW[0, 0, 0] * (1 - t1g) * (1 - t2g) * (1 - t3g)
                   + SW[1, 0, 0] * t1g * (1 - t2g) * (1 - t3g)
                   + SW[0, 1, 0] * (1 - t1g) * t2g * (1 - t3g)
                   + SW[0, 0, 1] * (1 - t1g) * (1 - t2g) * t3g
                   + SW[1, 1, 0] * t1g * t2g * (1 - t3g)
                   + SW[1, 0, 1] * t1g * (1 - t2g) * t3g
                   + SW[0, 1, 1] * (1 - t1g) * t2g * t3g
                   + SW[1, 1, 1] * t1g * t2g * t3g)
        d = []
        for i in range(3):
            c0, c1, c2, c3 = cs[i]
            j, k = [x for x in range(3) if x != i]   # j -> t1-axis, k -> t2-axis
            tj = t1g if j == 0 else (t2g if j == 1 else t3g)
            tk = t1g if k == 0 else (t2g if k == 1 else t3g)
            d.append(c0 + c1 * tj + c2 * tk + c3 * tj * tk)
        ok = True
        for i in range(3):
            ti = (t1g, t2g, t3g)[i]
            ok &= np.where(ti == 0, d[i] <= EPS,
                           np.where(ti == 1, d[i] >= -EPS,
                                    np.abs(d[i]) <= EPS))
        ne_gridmax = sw_grid[ok].max() if ok.any() else -np.inf
        if sw_cce > ne_gridmax + 0.02 * abs(opt) + 1e-6:
            strict_grid += 1
        if sw_cce > sw_nash[str(gid)] + 1e-6:
            strict_shipped += 1
    print(f"CCE > best grid NE by >2% opt : {strict_grid}/{N}"
          f" = {strict_grid/N:.1%}")
    print(f"CCE > shipped Nash SW (strict): {strict_shipped}/{N}"
          f" = {strict_shipped/N:.1%}")
    print("(containment CCE >= every NE holds by construction; the grid may")
    print(" miss NE, so the first line is a conservative count)")


if __name__ == '__main__':
    chicken()
    two_player_random()
    three_player_grid()
