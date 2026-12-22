#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CE / CCE / welfare benchmarks for the Welfare-Stability
Equilibrium paper (2026 arXiv preprint).  Two games, payoffs single-sourced:

  Game 1 "Exp2": the 3x3 bimatrix of the worked example
      (exp2_matrix_demo.py == exp2_lp_verify.py, and the
      matrix printed in the paper, Section 7.2).
      rows = P1 {a,b,c}, cols = P2 {a,b,c}, cell (u1,u2):
        (a,a)=(5,14) (a,b)=(7,13) (a,c)=(15,10)
        (b,a)=(7,3)  (b,b)=(10,1) (b,c)=(5,0)
        (c,a)=(1,2)  (c,b)=(12,0) (c,c)=(12,14)

  Game 2 "PD": the paper's Prisoner's Dilemma B=(0,-5,-9,-15)
      (T=0 temptation, R=-5 reward, P=-9 punishment, S=-15 sucker):
        (C,C)=(-5,-5), (C,D)=(-15,0), (D,C)=(0,-15), (D,D)=(-9,-9).
      Paper intro: "mutual cooperation (-5,-5), mutual defection (-9,-9),
      unilateral defection (0,-15)" -- the defector earns 0, cooperator -15.
      Symmetric game: the (C,D) and (D,C) cells are transposes
      of the same symmetric bimatrix; every quantity below is unchanged.

For each game (all LPs scipy.optimize.linprog, method='highs'):
  (a) welfare-max CE: pi>=0 over A1xA2, sum pi=1, and for each player i,
      recommendation a_i, deviation a_i' != a_i:
        sum_{a_{-i}} pi(a_i,a_{-i}) [u_i(a_i,a_{-i}) - u_i(a_i',a_{-i})] >= 0
      maximize sum_a pi(a) SW(a), SW = u1+u2.
  (b) CCE, reported under BOTH forms:
      (b1) the identical conditional-form system (by construction equals (a));
      (b2) Papadimitriou-Roughgarden / Moulin-Vial "commit to a pure action"
           form: for each player i and pure a_i':
             sum_a pi(a) [u_i(a) - u_i(a_i', a_{-i})] >= 0.
      (b2) is a relaxation: summing the (a) constraints over a_i gives (b2),
      so CE feasible => CCE feasible and val(b) >= val(a).
  (c) max pure-profile SW.
  (d) max SW over PRODUCT distributions (verified == (c); bilinear max sits
      at a vertex) -- lattice + random search.
  (e) NE welfare (Exp2 NE=(b,a) per exp2_lp_verify.py support enumeration;
      PD NE=(D,D), D strictly dominant).

Sanity checks: val(CE) >= SW(NE); val(CE) <= max pure SW; the NE point
delta_NE is CE-feasible (and CCE-feasible); Exp2 WSE anchor recomputed
(SW=25.25, S=0.75, F_2=24.5); whether the WSE product distribution is a CE.
"""
import os
import itertools
import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
OUT = os.path.join(HERE, 'results', 'ce_results.txt')
TOL = 1e-9


class Logger(object):
    def __init__(self, path):
        self.path = path
        self.buf = []

    def __call__(self, s=''):
        print(s)
        self.buf.append(s)

    def flush(self):
        with open(self.path, 'a') as f:
            f.write('\n'.join(self.buf) + '\n')
        self.buf = []


log = Logger(OUT)

# --------------------------------------------------------------------------
# Games
# --------------------------------------------------------------------------
EXP2_U1 = np.array([[5., 7., 15.],
                    [7., 10., 5.],
                    [1., 12., 12.]])
EXP2_U2 = np.array([[14., 13., 10.],
                    [3., 1., 0.],
                    [2., 0., 14.]])
EXP2_ACT = ['a', 'b', 'c']

PD_U1 = np.array([[-5., -15.],
                  [0., -9.]])
PD_U2 = PD_U1.T.copy()
PD_ACT = ['C', 'D']


# --------------------------------------------------------------------------
# Constraint builders
# --------------------------------------------------------------------------
def ce_rows(U1, U2):
    """Rows r with r . pi >= 0 for the CE (conditional) system."""
    n1, n2 = U1.shape
    rows = []
    for i in range(n1):
        for ip in range(n1):
            if ip == i:
                continue
            r = np.zeros(n1 * n2)
            for j in range(n2):
                r[i * n2 + j] += U1[i, j] - U1[ip, j]
            rows.append(r)
    for j in range(n2):
        for jp in range(n2):
            if jp == j:
                continue
            r = np.zeros(n1 * n2)
            for i in range(n1):
                r[i * n2 + j] += U2[i, j] - U2[i, jp]
            rows.append(r)
    return rows


def cce_pr_rows(U1, U2):
    """Rows r with r . pi >= 0 for the PR/Moulin-Vial CCE system:
    sum_a pi(a)[u_i(a) - u_i(a_i', a_{-i})] >= 0 for all i, a_i'."""
    n1, n2 = U1.shape
    rows = []
    for ip in range(n1):                     # player 1 commits to pure ip
        r = np.zeros(n1 * n2)
        for i in range(n1):
            for j in range(n2):
                r[i * n2 + j] += U1[i, j] - U1[ip, j]
        rows.append(r)
    for jp in range(n2):                     # player 2 commits to pure jp
        r = np.zeros(n1 * n2)
        for i in range(n1):
            for j in range(n2):
                r[i * n2 + j] += U2[i, j] - U2[i, jp]
        rows.append(r)
    return rows


def lp_max(objective, rows):
    """max objective . pi  s.t. rows . pi >= 0, sum pi = 1, pi >= 0."""
    M = objective.size
    A_ub = -np.array(rows)
    b_ub = np.zeros(len(rows))
    res = linprog(-objective, A_ub=A_ub, b_ub=b_ub,
                  A_eq=np.ones((1, M)), b_eq=np.array([1.0]),
                  bounds=[(0.0, None)] * M, method='highs')
    assert res.status == 0, res.message
    return res.x, float(objective @ res.x)


def ce_min_violation(U1, U2, pi):
    """Most-violated CE constraint value at distribution pi (>=0 feasible)."""
    n1, n2 = U1.shape
    worst = 0.0
    for i in range(n1):
        for ip in range(n1):
            if ip == i:
                continue
            s = sum(pi[i, j] * (U1[i, j] - U1[ip, j]) for j in range(n2))
            worst = min(worst, s)
    for j in range(n2):
        for jp in range(n2):
            if jp == j:
                continue
            s = sum(pi[i, j] * (U2[i, j] - U2[i, jp]) for i in range(n1))
            worst = min(worst, s)
    return worst


def cce_pr_min_violation(U1, U2, pi):
    n1, n2 = U1.shape
    worst = 0.0
    for ip in range(n1):
        s = sum(pi[i, j] * (U1[i, j] - U1[ip, j])
                for i in range(n1) for j in range(n2))
        worst = min(worst, s)
    for jp in range(n2):
        s = sum(pi[i, j] * (U2[i, j] - U2[i, jp])
                for i in range(n1) for j in range(n2))
        worst = min(worst, s)
    return worst


def max_product_sw(U1, U2, steps=20, n_random=200000, seed=0):
    """Max of SW over product distributions x1 x x2 (lattice + random)."""
    n1, n2 = U1.shape
    SW = U1 + U2

    def lattice(k, s):
        pts = []

        def rec(prefix, remaining, slots):
            if slots == 1:
                pts.append(prefix + [remaining])
                return
            for v in range(remaining + 1):
                rec(prefix + [v], remaining - v, slots - 1)

        rec([], s, k)
        return [np.array(p) / float(s) for p in pts]

    P1, P2 = lattice(n1, steps), lattice(n2, steps)
    best, arg = -np.inf, None
    for x in P1:
        col = SW.T @ x                 # col[j] = sum_i x_i SW[i,j]
        for y in P2:
            v = float(y @ col)
            if v > best:
                best, arg = v, (x.copy(), y.copy())
    rng = np.random.default_rng(seed)
    X = rng.dirichlet(np.ones(n1), size=n_random)
    Y = rng.dirichlet(np.ones(n2), size=n_random)
    vals = np.einsum('ki,ij,kj->k', X, SW, Y)
    rb = float(vals.max())
    return best, arg, rb


def fmt_pi(pi, act1, act2, tol=1e-7):
    n1, n2 = pi.shape
    items = []
    for i in range(n1):
        for j in range(n2):
            if pi[i, j] > tol:
                items.append('pi(%s,%s)=%.4f' % (act1[i], act2[j], pi[i, j]))
    return ', '.join(items) if items else '(all zero)'


# --------------------------------------------------------------------------
# Per-game analysis
# --------------------------------------------------------------------------
def analyze(name, U1, U2, act, ne_cell, ne_note):
    n1, n2 = U1.shape
    SW = U1 + U2
    log('=' * 74)
    log('GAME: %s' % name)
    log('=' * 74)
    log('rows = P1 %s, cols = P2 %s, cell (u1,u2)' % (act, act))
    for i in range(n1):
        log('  P1=%-2s ' % act[i] + '  '.join(
            '(%g,%g)' % (U1[i, j], U2[i, j]) for j in range(n2)))
    log('SW table:')
    for i in range(n1):
        log('  P1=%-2s ' % act[i] + '  '.join(
            '%g' % SW[i, j] for j in range(n2)))
    log.flush()

    # ---- (c) max pure SW -------------------------------------------------
    pure = {(i, j): float(SW[i, j]) for i in range(n1) for j in range(n2)}
    best_pure = max(pure.values())
    argmax_pure = [k for k, v in pure.items() if abs(v - best_pure) < TOL]
    log('')
    log('(c) max pure-profile SW = %.4f at %s'
        % (best_pure, ', '.join('(%s,%s)' % (act[i], act[j])
                                for i, j in argmax_pure)))
    log.flush()

    # ---- (d) max product-distribution SW ---------------------------------
    best_prod, arg_prod, rand_best = max_product_sw(U1, U2)
    x1, x2 = arg_prod
    log('(d) max product-distribution SW = %.4f  (lattice step 1/20; '
        '200k random Dirichlet max %.4f)' % (best_prod, rand_best))
    log('    attained at x1=%s, x2=%s'
        % (np.array2string(x1, precision=4),
           np.array2string(x2, precision=4)))
    log('    (d)==(c): %s' % (abs(best_prod - best_pure) < 1e-6))
    log.flush()

    # ---- (e) NE welfare ---------------------------------------------------
    ne_i, ne_j = ne_cell
    ne_sw = float(SW[ne_i, ne_j])
    log('(e) NE = (%s,%s)  [%s]  SW(NE) = %.4f'
        % (act[ne_i], act[ne_j], ne_note, ne_sw))
    # verify NE: no profitable unilateral deviation
    dev1 = max(U1[i, ne_j] for i in range(n1)) - U1[ne_i, ne_j]
    dev2 = max(U2[ne_i, j] for j in range(n2)) - U2[ne_i, ne_j]
    log('    best unilateral deviation gain: P1 %.4f, P2 %.4f '
        '(both <= 0 => NE confirmed)' % (dev1, dev2))
    log.flush()

    # ---- (a) welfare-max CE ----------------------------------------------
    rows_ce = ce_rows(U1, U2)
    pi_ce, val_ce = lp_max(SW.flatten(), rows_ce)
    pi_ce = pi_ce.reshape(n1, n2)
    log('(a) welfare-max CE value = %.4f' % val_ce)
    log('    optimal CE non-zero cells: %s'
        % fmt_pi(pi_ce, act, act))
    log('    CE feasibility re-check of returned pi: min constraint %.3e'
        % ce_min_violation(U1, U2, pi_ce))
    log.flush()

    # which cells can be positive in ANY CE (polytope sweep)
    log('    cells that can be positive in some CE:')
    for i in range(n1):
        for j in range(n2):
            e = np.zeros(n1 * n2)
            e[i * n2 + j] = 1.0
            _, hi = lp_max(e, rows_ce)
            if hi > 1e-7:
                log('      pi(%s,%s) can reach %.4f' % (act[i], act[j], hi))
    log.flush()

    # ---- (b) CCE ----------------------------------------------------------
    log('(b1) CCE with the conditional (CE-identical) constraint system:')
    log('     identical LP by construction -> value = %.4f' % val_ce)
    rows_pr = cce_pr_rows(U1, U2)
    pi_pr, val_pr = lp_max(SW.flatten(), rows_pr)
    pi_pr = pi_pr.reshape(n1, n2)
    log('(b2) CCE, Papadimitriou-Roughgarden / Moulin-Vial form '
        '(commit to pure a_i\'): value = %.4f' % val_pr)
    log('     optimal CCE-PR non-zero cells: %s' % fmt_pi(pi_pr, act, act))
    log('     feasibility re-check: min constraint %.3e'
        % cce_pr_min_violation(U1, U2, pi_pr))
    log('     relaxation check val(b2) >= val(a): %s'
        % (val_pr >= val_ce - 1e-7))
    # cells that can be positive in any CCE-PR
    log('     cells that can be positive in some CCE-PR:')
    for i in range(n1):
        for j in range(n2):
            e = np.zeros(n1 * n2)
            e[i * n2 + j] = 1.0
            _, hi = lp_max(e, rows_pr)
            if hi > 1e-7:
                log('       pi(%s,%s) can reach %.4f' % (act[i], act[j], hi))
    log.flush()

    # ---- sanity checks ----------------------------------------------------
    pi_ne = np.zeros((n1, n2))
    pi_ne[ne_i, ne_j] = 1.0
    v_ce_ne = ce_min_violation(U1, U2, pi_ne)
    v_pr_ne = cce_pr_min_violation(U1, U2, pi_ne)
    log('SANITY CHECKS')
    log('  1. SW(NE) %.4f <= CE value %.4f: %s'
        % (ne_sw, val_ce, ne_sw <= val_ce + 1e-7))
    log('  2. CE value %.4f <= max pure SW %.4f: %s'
        % (val_ce, best_pure, val_ce <= best_pure + 1e-7))
    log('  3. NE point delta_NE is CE-feasible (min constraint %.3e >= -1e-9):'
        ' %s' % (v_ce_ne, v_ce_ne >= -TOL))
    log('     NE point is CCE-PR-feasible (min constraint %.3e >= -1e-9): %s'
        % (v_pr_ne, v_pr_ne >= -TOL))
    log('  4. sum(pi_CE)=%.6f, min(pi_CE)=%.3e'
        % (pi_ce.sum(), pi_ce.min()))
    log.flush()

    return dict(SW=SW, val_ce=val_ce, pi_ce=pi_ce, val_pr=val_pr,
                pi_pr=pi_pr, best_pure=best_pure, best_prod=best_prod,
                ne_sw=ne_sw, ne_cell=ne_cell)


# ==========================================================================
# Run
# ==========================================================================
with open(OUT, 'w') as f:
    f.write('CE / CCE / welfare benchmarks -- Welfare-Stability Equilibrium paper\n')
    f.write('script: %s\n' % os.path.basename(__file__))
    f.write('scipy linprog method=highs; all numbers recomputed from '
            'payoff matrices\n\n')

log('SOURCE CHECK: Exp2 matrix identical in exp2_matrix_demo.py, '
    'exp2_lp_verify.py, paper Section 7.2:')
log('  (a,a)=(5,14) (a,b)=(7,13) (a,c)=(15,10)')
log('  (b,a)=(7,3)  (b,b)=(10,1) (b,c)=(5,0)')
log('  (c,a)=(1,2)  (c,b)=(12,0) (c,c)=(12,14)')
log('PD: B=(0,-5,-9,-15): (C,C)=(-5,-5) (C,D)=(-15,0) (D,C)=(0,-15) '
    '(D,D)=(-9,-9)')
log('    (defector earns 0, cooperator -15; the transposed (C,D)/(D,C) '
    'listing gives identical numbers)')
log.flush()

r_exp2 = analyze('1  Worked example, 3x3 bimatrix (sec:demo3)',
                 EXP2_U1, EXP2_U2, EXP2_ACT, (1, 0),
                 'unique NE per exp2_lp_verify.py support enumeration')

r_pd = analyze('2  Prisoner\'s Dilemma, B=(0,-5,-9,-15) (intro / sec 4.3)',
               PD_U1, PD_U2, PD_ACT, (1, 1),
               'D strictly dominant -> unique NE')

# --------------------------------------------------------------------------
# PD analytic cross-check: recommended C => deviate to D gains 6 - p
# (opponent cooperates w.p. p:  p(0-(-5)) + (1-p)(-9-(-15)) = 6 - p > 0)
# --------------------------------------------------------------------------
log('=' * 74)
log('PD analytic cross-check: gain from deviating C->D when recommended C')
log('=' * 74)
for p in (0.0, 0.25, 0.5, 0.75, 1.0):
    gain = p * (PD_U1[1, 0] - PD_U1[0, 0]) + (1 - p) * (PD_U1[1, 1] - PD_U1[0, 1])
    log('  opponent C w.p. p=%.2f: gain = %.4f  (6-p = %.4f)  >0: %s'
        % (p, gain, 6 - p, gain > 0))
log('  => no CE/CCE can recommend C to either player; CE=CCE={delta_DD}')
log.flush()

# --------------------------------------------------------------------------
# Exp2: WSE anchor recomputation and CE comparison
# --------------------------------------------------------------------------
log('=' * 74)
log('Exp2: WSE anchor recomputation and comparison')
log('=' * 74)
U1, U2 = EXP2_U1, EXP2_U2
x1 = np.array([0.75, 0.0, 0.25])            # P1 mix, P2 pure c
col = U1[:, 2] + U2[:, 2]                   # SW(a,c), SW(b,c), SW(c,c)
sw_se = float(x1 @ col)
br1 = float(U1[:, 2].max())
br2 = float(max(x1 @ U2[:, j] for j in range(3)))
B_se = br1 + br2
S_se = B_se - sw_se
F2_se = sw_se - S_se
log('WSE x1=(3/4,0,1/4), P2=c:')
log('  SW = %.4f (paper 25.25)' % sw_se)
log('  BR1 = %.4f, BR2 = %.4f, B = %.4f' % (br1, br2, B_se))
log('  S = B - SW = %.4f (paper 0.75)' % S_se)
log('  F_2(alpha=2) = SW - S = %.4f (paper 24.5)' % F2_se)
log('')
log('COMPARISON (Exp2):')
log('  welfare-max CE           = %.4f' % r_exp2['val_ce'])
log('  welfare-max CCE (PR)     = %.4f' % r_exp2['val_pr'])
log('  max product-dist SW (d)  = %.4f  (attained at pure (c,c))'
    % r_exp2['best_prod'])
log('  SW(WSE product dist)      = %.4f' % sw_se)
log('  F_2(WSE)                  = %.4f' % F2_se)
log('  SW(NE)                   = %.4f' % r_exp2['ne_sw'])
log('  => CE welfare exceeds F_2(WSE)=24.5?  %s'
    % ('YES' if r_exp2['val_ce'] > F2_se + 1e-9 else 'NO'))
log('  => CE welfare exceeds SW(WSE)=25.25?  %s'
    % ('YES' if r_exp2['val_ce'] > sw_se + 1e-9 else 'NO'))
log('  => CCE-PR welfare exceeds F_2(WSE)?   %s'
    % ('YES' if r_exp2['val_pr'] > F2_se + 1e-9 else 'NO'))
log('  => (c) max pure SW = %.4f != 25.25, so the WSE does NOT attain the'
    % r_exp2['best_pure'])
log('     product-distribution welfare optimum; it attains %.4f (95.3%% of'
    % sw_se)
log('     the Nash->OPT gap) and is the F_2 optimum (24.5 > 23 = F_2(c,c)).')
log('  => WSE welfare gap over CE: %.4f - %.4f = +%.4f'
    % (sw_se, r_exp2['val_ce'], sw_se - r_exp2['val_ce']))
log.flush()

# Is the WSE product distribution itself a CE?
pi_se = np.outer(x1, np.array([0., 0., 1.]))
v_se = ce_min_violation(U1, U2, pi_se)
log('Is the WSE product distribution pi = x1 (x) delta_c a CE? '
    'min constraint = %.4f  => %s'
    % (v_se, 'YES' if v_se >= -TOL else
       'NO (P1, recommended c, gains 15-12=3 by deviating to a)'))
log('Is it a CCE-PR? min constraint = %.4f  => %s'
    % (cce_pr_min_violation(U1, U2, pi_se),
       'YES' if cce_pr_min_violation(U1, U2, pi_se) >= -TOL else 'NO'))
log.flush()

# --------------------------------------------------------------------------
# Exact rational certificates (Exp2 CCE-PR optimum; Fraction arithmetic)
# --------------------------------------------------------------------------
from fractions import Fraction as Fr

log('=' * 74)
log('EXACT CERTIFICATES (Exp2, fraction arithmetic)')
log('=' * 74)
rows_pr = cce_pr_rows(EXP2_U1, EXP2_U2)
# 1. candidate optimum: pi(a,c)=237/421, pi(b,b)=84/421, pi(c,b)=6/421,
#    pi(c,c)=94/421  (vertex where P1->a, P2->a, P2->c rows bind + simplex)
pi_ex = np.zeros((3, 3))
pi_ex[0, 2], pi_ex[1, 1], pi_ex[2, 1], pi_ex[2, 2] = (237, 84, 6, 94)
pi_ex = pi_ex / 421.0
log('candidate CCE-PR optimum: pi(a,c)=237/421, pi(b,b)=84/421, '
    'pi(c,b)=6/421, pi(c,c)=94/421')
log('  feasibility (exact fractions):')
ok_feas = True
names = ['P1 commits a', 'P1 commits b', 'P1 commits c',
         'P2 commits a', 'P2 commits b', 'P2 commits c']
num = {(0, 2): 237, (1, 1): 84, (2, 1): 6, (2, 2): 94}


def w(i, j):
    return Fr(num.get((i, j), 0), 421)


for pi_idx, nm in enumerate(names):
    val = Fr(0)
    if pi_idx < 3:
        ip = pi_idx
        val = sum(w(i, j) * (Fr(int(EXP2_U1[i, j])) - Fr(int(EXP2_U1[ip, j])))
                   for i in range(3) for j in range(3))
    else:
        jp = pi_idx - 3
        val = sum(w(i, j) * (Fr(int(EXP2_U2[i, j])) - Fr(int(EXP2_U2[i, jp])))
                   for i in range(3) for j in range(3))
    log('    %-13s = %s (%.6f)  >=0: %s'
        % (nm, val, float(val), val >= 0))
    ok_feas = ok_feas and val >= 0
sw_ex = sum(w(i, j) * Fr(int(EXP2_U1[i, j] + EXP2_U2[i, j]))
            for i in range(3) for j in range(3))
log('  exact SW = %s = %.10f  (matches LP: %s)'
    % (sw_ex, float(sw_ex), abs(float(sw_ex) - r_exp2['val_pr']) < 1e-9))

# 2. dual certificate: y>0 on rows P1->a, P2->a, P2->c; mu = 9365/421.
#    Optimality: for every cell k, SW_k + (R^T y)_k <= mu, equality on the
#    support.  All values exact fractions.
y = {0: Fr(1687, 421), 3: Fr(290, 421), 5: Fr(253, 421)}
mu = Fr(9365, 421)
log('dual certificate: y(P1->a)=%s, y(P2->a)=%s, y(P2->c)=%s, mu=%s '
    '(all other y=0)' % (y[0], y[3], y[5], mu))
ok_dual = True
for i in range(3):
    for j in range(3):
        k = i * 3 + j
        red = Fr(int(EXP2_U1[i, j] + EXP2_U2[i, j]))
        for r_idx, yv in y.items():
            red += yv * Fr(int(round(rows_pr[r_idx][k] * 1)))
        tag = 'SUPPORT' if (i, j) in num else ''
        good = red <= mu
        if (i, j) in num:
            good = (red == mu)
        log('    cell (%s,%s): SW+(R^T y) = %9s <= mu: %s  %s'
            % (EXP2_ACT[i], EXP2_ACT[j], float(red), good, tag))
        ok_dual = ok_dual and good
log('  dual feasibility (y>=0, all rows): %s'
    % all(v >= 0 for v in y.values()))
log('  => by LP duality the welfare-max CCE-PR value is EXACTLY %s '
    '= %.10f, and the optimum is unique (all non-support cells strict,'
    % (sw_ex, float(sw_ex)))
log('     all positive duals force the three rows to bind).')
log('  exact certificate valid: %s' % (ok_feas and ok_dual))
log.flush()

# 3. Exp2 CE uniqueness, analytic chain (each line is one CE constraint that
#    forces cells to zero; also certified by the 9 cell-sweep LPs above).
log('Exp2 CE uniqueness (analytic chain, all constraints ">= 0"):')
log('  P2 rec b, dev a : -pi(ab) - 2 pi(bb) - 2 pi(cb) >= 0  =>  '
    'pi(ab)=pi(bb)=pi(cb)=0')
log('  P1 rec c, dev a : -4 pi(ca) + 5 pi(cb) - 3 pi(cc) >= 0  =>  '
    'pi(ca)=pi(cc)=0')
log('  P2 rec c, dev a : -4 pi(ac) - 3 pi(bc) + 12 pi(cc) >= 0  =>  '
    'pi(ac)=pi(bc)=0')
log('  P1 rec a, dev b : -2 pi(aa) - 3 pi(ab) + 10 pi(ac) >= 0  =>  '
    'pi(aa)=0')
log('  remaining mass: pi(ba)=1.  So CE = {delta_(b,a)} (the pure NE), '
    'SW=10; matches the LP cell sweep.')
log.flush()

# --------------------------------------------------------------------------
# Summary table
# --------------------------------------------------------------------------
log('=' * 74)
log('SUMMARY (4 decimals)')
log('=' * 74)
log('%-38s %10s %10s' % ('', 'Exp2 3x3', 'PD'))
rows = [
    ('(a) welfare-max CE', r_exp2['val_ce'], r_pd['val_ce']),
    ('(b1) CCE, conditional form (=CE)', r_exp2['val_ce'], r_pd['val_ce']),
    ('(b2) CCE, PR/Moulin-Vial form', r_exp2['val_pr'], r_pd['val_pr']),
    ('(c) max pure-profile SW', r_exp2['best_pure'], r_pd['best_pure']),
    ('(d) max product-distribution SW', r_exp2['best_prod'],
     r_pd['best_prod']),
    ('(e) SW(NE)', r_exp2['ne_sw'], r_pd['ne_sw']),
]
for lab, v1, v2 in rows:
    log('%-38s %10.4f %10.4f' % (lab, v1, v2))
log('')
log('Exact values: Exp2 CE = 10 exactly (unique: delta_(b,a)).')
log('Exp2 CCE-PR = 9365/421 = %.10f exactly (pi(a,c)=237/421, '
    'pi(b,b)=84/421,' % float(Fr(9365, 421)))
log('  pi(c,b)=6/421, pi(c,c)=94/421; certified by exact dual '
    'y=(1687,0,0,290,0,253)/421).')
log('PD: CE = CCE-PR = -18 exactly (unique: delta_(D,D)).')
log('')
log('Exp2 WSE anchor: SW=25.25, S=0.75, F_2=24.5 -- recomputed: '
    'SW=%.4f S=%.4f F_2=%.4f' % (sw_se, S_se, F2_se))
log('PD WSE context: SW(CC)=-10 > SW(DD)=-18; CE=CCE={DD} => both '
    'correlated solution concepts stay at the Nash outcome.')
log.flush()
log('DONE. All LPs solved with scipy linprog method=highs (status 0).')
log.flush()

print('\nAll output appended to %s' % OUT)
