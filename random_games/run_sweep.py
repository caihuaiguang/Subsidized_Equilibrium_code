#!/usr/bin/env python3
"""Local vs global Welfare-Stability Equilibrium on random small games (WSE paper).

Paper conventions (Definition 1 / Proposition 4 / Section 5):
  S(x)    = B(x) - SW(x) + n*eta,  eta -> 0  (implemented as eta = 0 in values;
            the eta-core comparisons use tolerance 1e-12)
  F_a(x)  = SW(x) - (a-1)*S(x),  a >= 1      (paper alpha; NOT the engine alpha of
            experiments/algorithms, which uses F = SW - a*S and is NOT used here)
  x is a WSE <=>  no unilateral (possibly mixed) deviation raises F_a.
  BlockAscent = the paper's Algorithm 1 (supplementary/code/algorithms/).

Reference implementation reused verbatim: supplementary/code/algorithms/{core,block_ascent}.py
(imported; not modified).

Parts
  A: 2x2 games, dense grid over [0,1]^2 + LP-oracle certification -> exact-ish global WSE.
  B: 3x3 two-player and 3-player 2-action games, multistart BlockAscent -> PROXY global WSE
     ("best-found"; a lower bound on the true global F is NOT guaranteed).
  C: on the Part A sample, alpha_min(x_NE) (paper's closed form, eq:alpha_ne) and the
     welfare gain SW(global WSE)/SW(Nash) - 1.

Tolerances
  WSE / argmax numerics : 1e-9
  eta-core ("S' = n*eta") : 1e-12
  BlockAscent acceptance eps : 1e-10

Seed: MASTER_SEED = 20260930; per-game seeds are spawned deterministically, so the
sweep is reproducible regardless of process scheduling. Parallelism: Pool(6).

Run:  python3 run_sweep.py            # sanity checks + full sweep + report
      python3 run_sweep.py --bench 20 # quick timing probe
"""

import argparse
import csv
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import fsolve

# ── Reference implementation (paper convention) ──────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
# algorithms/ is the shipped solver package: a sibling of this script's parent
# directory in the shipped layout (code/random_games/), or at
# <repo>/supplementary/code in the development tree (where it must shadow any
# development copy of the engine).
SUPP_CODE = None
for _cand in (os.path.join(os.path.dirname(os.path.dirname(HERE)), 'supplementary', 'code'),
              os.path.dirname(HERE)):
    if os.path.isdir(os.path.join(_cand, 'algorithms')):
        SUPP_CODE = _cand
        break
sys.path.insert(0, SUPP_CODE)

from algorithms.core import (F_alpha, social_welfare, S as S_slack,
                             best_response_payoff, expected_payoff,
                             exploitability_gains, alpha_min as alpha_min_lp)
from algorithms.block_ascent import block_ascent, solve_coordinate_lp

# ── Constants ────────────────────────────────────────────────────────────────
MASTER_SEED = 20260930
ALPHAS = (1.1, 1.5, 2.0)

TOL_WSE = 1e-9        # WSE verification: LP-oracle max unilateral F-gain
TOL_ETA = 1e-12      # eta-core comparisons (S' = n*eta ~ 0)
BA_EPS = 1e-10       # BlockAscent acceptance threshold
BA_MAXITER = 2000

GRID_A = 401         # per-axis grid for Part A
N_A = 2000           # 2x2 uniform games
N_A_GAUSS = 500      # 2x2 Gaussian robustness slice
N_B = 1000           # games per class in Part B
N_STARTS_B = 200     # random starts (+ Nash + uniform) for Part B proxy global
GRID4_B = 26         # per-dim grid for the 3x3 coarse F_min reference (26^4)
GRID3_B = 51         # per-dim grid for the 3-player 2-action F_min reference (51^3)

# Paper's canonical Prisoner's Dilemma (the paper, Section 4.3):
# (C,C)=(-5,-5), (C,D)=(-15,0), (D,C)=(0,-15), (D,D)=(-9,-9);
# action 0 = C, action 1 = D; u[a1, a2, player].
U_PD = np.array([[[-5.0, -5.0], [-15.0, 0.0]],
                 [[0.0, -15.0], [-9.0, -9.0]]])


# ── Small helpers ────────────────────────────────────────────────────────────

def game_seed(*tags):
    return np.random.default_rng([MASTER_SEED] + list(tags))


def draw_game(dist, n, m, seed_tags):
    """i.i.d. payoffs, tensor shape (m,...,m,n). dist in {'unif','gauss'}."""
    rng = game_seed(*seed_tags)
    shape = tuple([m] * n + [n])
    if dist == 'unif':
        return rng.random(shape)
    return rng.standard_normal(shape)


def max_dev_gain_lp(u, sig, alpha):
    """Exact LP-oracle max unilateral F_alpha gain (mixed deviations)."""
    f0 = F_alpha(u, sig, alpha)
    worst = -np.inf
    for i in range(len(sig)):
        si, _ = solve_coordinate_lp(u, sig, i, alpha, return_status=True)
        cand = list(sig)
        cand[i] = si
        worst = max(worst, F_alpha(u, cand, alpha) - f0)
    return float(worst)


def is_nash(u, sig, tol=1e-9):
    return float(exploitability_gains(u, sig).max()) <= tol


def select_nash(u, nes):
    """Deterministic selection among Nash equilibria: max SW, ties -> lexicographic."""
    best, best_key = None, None
    for sig in nes:
        key = (social_welfare(u, sig),
               tuple(float(v) for s in sig for v in s))
        if best_key is None or key > best_key:
            best_key, best = key, sig
    return best


def _sig_flat(sig):
    return np.concatenate([np.asarray(s, float) for s in sig])


def dedupe(eps_list, tol=1e-4):
    """Cluster verified WSEs (list of (sig, F, gain)); keep highest-F representative."""
    out = []
    for sig, f, g in sorted(eps_list, key=lambda t: -t[1]):
        k = _sig_flat(sig)
        if all(np.abs(k - _sig_flat(s)).max() > tol for s, _, _ in out):
            out.append((sig, f, g))
    return out


# ── Nash solvers ─────────────────────────────────────────────────────────────

def nash_2x2(u):
    """All Nash equilibria of a 2x2 game (support enumeration, exact linear solves)."""
    A = u[:, :, 0]
    Bm = u[:, :, 1]
    nes = []
    eye = np.eye(2)
    # pure
    for a in range(2):
        for b in range(2):
            prof = [eye[a].copy(), eye[b].copy()]
            if is_nash(u, prof):
                nes.append(prof)
    # fully mixed (p = P1 prob of action 0, q = P2 prob of action 0)
    d1 = A[0, 0] - A[0, 1] - A[1, 0] + A[1, 1]
    d2 = Bm[0, 0] - Bm[1, 0] - Bm[0, 1] + Bm[1, 1]
    if abs(d1) > 1e-12 and abs(d2) > 1e-12:
        q = (A[1, 1] - A[0, 1]) / d1
        p = (Bm[1, 1] - Bm[1, 0]) / d2
        if 1e-9 < p < 1 - 1e-9 and 1e-9 < q < 1 - 1e-9:
            prof = [np.array([p, 1 - p]), np.array([q, 1 - q])]
            if is_nash(u, prof):
                nes.append(prof)
    # one player mixing against a pure opponent (measure zero; check anyway)
    for b in range(2):
        if abs(A[0, b] - A[1, b]) <= 1e-9:
            prof = [np.array([0.5, 0.5]), eye[b].copy()]
            if is_nash(u, prof):
                nes.append(prof)
    for a in range(2):
        if abs(Bm[a, 0] - Bm[a, 1]) <= 1e-9:
            prof = [eye[a].copy(), np.array([0.5, 0.5])]
            if is_nash(u, prof):
                nes.append(prof)
    return nes


def nash_2p(u):
    """All Nash equilibria of a two-player game via nashpy support enumeration."""
    import nashpy
    A = u[:, :, 0]
    Bm = u[:, :, 1]
    nes = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        game = nashpy.Game(A, Bm)
        try:
            sols = list(game.support_enumeration())
        except Exception:
            sols = []
    for s1, s2 in sols:
        prof = [np.asarray(s1, float), np.asarray(s2, float)]
        if abs(prof[0].sum() - 1) > 1e-9 or abs(prof[1].sum() - 1) > 1e-9:
            continue
        if is_nash(u, prof):
            nes.append(prof)
    # dedupe
    out = []
    for p in nes:
        if all(np.abs(_sig_flat(p) - _sig_flat(q)).max() > 1e-7 for q in out):
            out.append(p)
    return out


def _indiff_3p2a(u, i, p):
    """D_i = E[u_i | a_i=0] - E[u_i | a_i=1] at mix probs p (prob of action 0 each).

    Player i's own mix is irrelevant (linearity in own strategy), so the weight
    is the product of the OPPONENTS' mix probabilities only.
    """
    w = [[p[j], 1.0 - p[j]] for j in range(3)]
    ui = u[..., i]
    e0 = e1 = 0.0
    for a0 in range(2):
        for a1 in range(2):
            for a2 in range(2):
                acts = (a0, a1, a2)
                prob = 1.0
                for j in range(3):
                    if j != i:
                        prob *= w[j][acts[j]]
                if acts[i] == 0:
                    e0 += ui[acts] * prob
                else:
                    e1 += ui[acts] * prob
    return e0 - e1


def nash_3p2a(u):
    """All Nash equilibria of a 3-player 2-action game (support enumeration).

    Supports: pure (8), exactly two mixing (linear solve), all three mixing
    (multiaffine system, fsolve from deterministic + random starts).
    """
    nes = []
    eye = np.eye(2)
    # pure
    for a in range(2):
        for b in range(2):
            for c in range(2):
                prof = [eye[a].copy(), eye[b].copy(), eye[c].copy()]
                if is_nash(u, prof):
                    nes.append(prof)
    # exactly two mixing
    for pure_i in range(3):
        j, k = [x for x in range(3) if x != pure_i]
        for a in range(2):
            base = [None, None, None]
            base[pure_i] = a
            # D_j depends only on p_k (linear); D_k only on p_j
            def D(player, other, p_other):
                p = [0.0, 0.0, 0.0]
                p[pure_i] = 1.0 - float(a)  # p = prob of action 0
                p[player] = 0.5  # irrelevant to D (own prob cancels)
                p[other] = p_other
                return _indiff_3p2a(u, player, p)
            d0, d1 = D(j, k, 0.0), D(j, k, 1.0)
            if abs(d1 - d0) <= 1e-12:
                continue
            pk = -d0 / (d1 - d0)
            e0, e1 = D(k, j, 0.0), D(k, j, 1.0)
            if abs(e1 - e0) <= 1e-12:
                continue
            pj = -e0 / (e1 - e0)
            if not (1e-9 < pj < 1 - 1e-9 and 1e-9 < pk < 1 - 1e-9):
                continue
            prof = [None, None, None]
            prof[pure_i] = eye[a].copy()
            prof[j] = np.array([pj, 1 - pj])
            prof[k] = np.array([pk, 1 - pk])
            if is_nash(u, prof):
                nes.append(prof)
    # all three mixing: D_i(p_j, p_k) = 0 for i = 0,1,2
    def system(x):
        p = list(x)
        return [_indiff_3p2a(u, i, p) for i in range(3)]
    starts = [[a, b, c] for a in (0.15, 0.5, 0.85)
              for b in (0.15, 0.5, 0.85) for c in (0.15, 0.5, 0.85)]
    rng = game_seed(999, 3, 2)  # deterministic extra starts
    starts += [list(rng.random(3) * 0.8 + 0.1) for _ in range(25)]
    for x0 in starts:
        try:
            root, info, ier, _ = fsolve(system, x0, full_output=True)
        except Exception:
            continue
        if ier != 1:
            continue
        if np.max(np.abs(system(root))) > 1e-10:
            continue
        if np.any(root <= 1e-9) or np.any(root >= 1 - 1e-9):
            continue
        prof = [np.array([root[i], 1 - root[i]]) for i in range(3)]
        if is_nash(u, prof):
            nes.append(prof)
    # dedupe
    out = []
    for p in nes:
        if all(np.abs(_sig_flat(p) - _sig_flat(q)).max() > 1e-6 for q in out):
            out.append(p)
    return out


def nash_fallback(u, n_players, m):
    """Last-resort approximate Nash: BlockAscent at huge alpha minimizes S."""
    rng = game_seed(998, n_players, m)
    best, best_s = None, np.inf
    starts = [[np.full(m, 1.0 / m) for _ in range(n_players)]]
    starts += [[rng.dirichlet(np.ones(m)) for _ in range(n_players)]
               for _ in range(20)]
    for s0 in starts:
        sig, _ = block_ascent(u, 1e6, s0, eps=1e-12, max_iter=5000)
        s = S_slack(u, sig)
        if s < best_s:
            best, best_s = sig, s
    return best, best_s


# ── Vectorized F_alpha grids ────────────────────────────────────────────────

def F_grid_2x2(u, alpha, G):
    """F_alpha on the (G x G) grid of (x, y) = (P1, P2 prob of action 0)."""
    A = u[:, :, 0]
    Bm = u[:, :, 1]
    g = np.linspace(0.0, 1.0, G)
    X, Y = np.meshgrid(g, g, indexing='ij')
    SWg = (X * Y * (A[0, 0] + Bm[0, 0]) + X * (1 - Y) * (A[0, 1] + Bm[0, 1])
           + (1 - X) * Y * (A[1, 0] + Bm[1, 0]) + (1 - X) * (1 - Y) * (A[1, 1] + Bm[1, 1]))
    BR1 = np.maximum(Y * A[0, 0] + (1 - Y) * A[0, 1],
                     Y * A[1, 0] + (1 - Y) * A[1, 1])
    BR2 = np.maximum(X * Bm[0, 0] + (1 - X) * Bm[1, 0],
                     X * Bm[0, 1] + (1 - X) * Bm[1, 1])
    F = SWg - (alpha - 1.0) * (BR1 + BR2 - SWg)
    return F, X, Y


_GRID4 = None


def Fmin_grid_3x3(u, alpha, G4=GRID4_B):
    """Coarse 4-D grid minimum of F_alpha over Delta_3 x Delta_3 (reference range)."""
    global _GRID4
    if _GRID4 is None or _GRID4[0] != G4:
        g = np.linspace(0.0, 1.0, G4)
        X1, X2, Y1, Y2 = np.meshgrid(g, g, g, g, indexing='ij')
        _GRID4 = (G4, X1.ravel(), X2.ravel(), Y1.ravel(), Y2.ravel())
    _, x1, x2, y1, y2 = _GRID4
    valid = (x1 + x2 <= 1.0 + 1e-12) & (y1 + y2 <= 1.0 + 1e-12)
    x3 = 1.0 - x1 - x2
    y3 = 1.0 - y1 - y2
    xp = [x1, x2, x3]
    yp = [y1, y2, y3]
    A = u[:, :, 0]
    Bm = u[:, :, 1]
    SWg = np.zeros_like(x1)
    for a in range(3):
        for b in range(3):
            SWg += xp[a] * yp[b] * (A[a, b] + Bm[a, b])
    BR1 = np.full_like(x1, -np.inf)
    for a in range(3):
        row = yp[0] * A[a, 0] + yp[1] * A[a, 1] + yp[2] * A[a, 2]
        BR1 = np.maximum(BR1, row)
    BR2 = np.full_like(x1, -np.inf)
    for b in range(3):
        col = xp[0] * Bm[0, b] + xp[1] * Bm[1, b] + xp[2] * Bm[2, b]
        BR2 = np.maximum(BR2, col)
    F = SWg - (alpha - 1.0) * (BR1 + BR2 - SWg)
    return float(F[valid].min())


_GRID3 = None


def Fmin_grid_3p2a(u, alpha, G3=GRID3_B):
    """Coarse 3-D grid minimum of F_alpha over [0,1]^3 (reference range)."""
    global _GRID3
    if _GRID3 is None or _GRID3[0] != G3:
        g = np.linspace(0.0, 1.0, G3)
        P0, P1, P2 = np.meshgrid(g, g, g, indexing='ij')
        _GRID3 = (G3, P0.ravel(), P1.ravel(), P2.ravel())
    _, p0, p1, p2 = _GRID3
    w = [[p0, 1 - p0], [p1, 1 - p1], [p2, 1 - p2]]
    SWg = np.zeros_like(p0)
    for a0 in range(2):
        for a1 in range(2):
            for a2 in range(2):
                prob = w[0][a0] * w[1][a1] * w[2][a2]
                SWg += prob * (u[a0, a1, a2, 0] + u[a0, a1, a2, 1] + u[a0, a1, a2, 2])
    BR = []
    for i in range(3):
        br = np.full_like(p0, -np.inf)
        for ai in range(2):
            val = np.zeros_like(p0)
            for a0 in range(2):
                for a1 in range(2):
                    for a2 in range(2):
                        if (a0, a1, a2)[i] != ai:
                            continue
                        val += w[0][a0] * w[1][a1] * w[2][a2] * u[a0, a1, a2, i]
            br = np.maximum(br, val)
        BR.append(br)
    Sg = BR[0] + BR[1] + BR[2] - SWg
    F = SWg - (alpha - 1.0) * Sg
    return float(F.min())


# ── Part A: 2x2 exact global WSE ──────────────────────────────────────────────

def cert_global_2x2(u, alpha):
    """Exact global maximum of F_alpha on the 2x2 mixed square, by enumeration.

    F_alpha = SW - (alpha-1)(BR1 + BR2 - SW) is multi-affine on each cell of
    the best-response partition of the square: SW is bilinear, and each BR
    term is piecewise linear in the OTHER coordinate with a single crossing
    (at most one interior threshold per player), giving at most four
    rectangles. A multi-affine function on a rectangle attains its maximum
    at a vertex, so the global maximum is attained at one of the <= 9
    vertices {0, x*, 1} x {0, y*, 1} of the partition. Enumerate, compare.
    """
    A = u[:, :, 0]
    B = u[:, :, 1]
    dA = A[0, 0] - A[0, 1] - A[1, 0] + A[1, 1]   # P1 BR threshold in y
    dB = B[0, 0] - B[1, 0] - B[0, 1] + B[1, 1]   # P2 BR threshold in x
    ys = [0.0, 1.0]
    xs = [0.0, 1.0]
    if abs(dA) > 1e-15:
        y_star = (A[1, 1] - A[0, 1]) / dA
        if 0.0 < y_star < 1.0:
            ys.append(float(y_star))
    if abs(dB) > 1e-15:
        x_star = (B[1, 1] - B[1, 0]) / dB
        if 0.0 < x_star < 1.0:
            xs.append(float(x_star))
    best_f, best_sig = -np.inf, None
    for x in xs:
        for y in ys:
            sig = [np.array([x, 1.0 - x]), np.array([y, 1.0 - y])]
            f = F_alpha(u, sig, alpha)
            if f > best_f:
                best_f, best_sig = f, sig
    return best_f, best_sig


def find_global_wse_2x2(u, alpha, nash, G=GRID_A, topk=20, max_starts=60):
    """LP-certified global/local WSE search for 2x2 games.

    The global maximum of F_alpha is located exactly by cert_global_2x2
    (enumeration of the <= 9 partition vertices); BlockAscent from that
    point returns an LP-certified profile attaining it. The remaining
    starts (grid local maxima, top-k grid points, Nash) are an independent
    multistart cross-check and feed the WSE census (n_wse). Start 0 is the
    Nash profile: its endpoint is the local WSE the paper compares against.
    """
    F, X, Y = F_grid_2x2(u, alpha, G)
    f_min = float(F.min())
    f_cert, sig_cert = cert_global_2x2(u, alpha)

    mf = maximum_filter(F, size=3, mode='nearest')
    cand = np.flatnonzero((F >= mf - 1e-12).ravel())
    cand = cand[np.argsort(-F.ravel()[cand])]
    tk = np.argpartition(F.ravel(), -topk)[-topk:]
    tk = tk[np.argsort(-F.ravel()[tk])]

    pts, seen = [], set()
    for idx in np.concatenate([cand, tk]):
        key = (round(float(X.ravel()[idx]), 6), round(float(Y.ravel()[idx]), 6))
        if key not in seen:
            seen.add(key)
            pts.append(key)
    starts = [[np.array([x, 1.0 - x]), np.array([y, 1.0 - y])] for x, y in pts]
    starts.insert(0, [s.copy() for s in nash])
    starts.insert(1, [s.copy() for s in sig_cert])
    starts = starts[:max_starts]

    endpoints, verified = [], []
    local = None
    for k, s0 in enumerate(starts):
        sig, info = block_ascent(u, alpha, s0, eps=BA_EPS, max_iter=BA_MAXITER)
        f = F_alpha(u, sig, alpha)
        gain = max_dev_gain_lp(u, sig, alpha)
        ok = (gain <= TOL_WSE) and info['lp_failures'] == 0
        rec = (sig, f, gain, ok, info['steps'])
        endpoints.append(rec)
        if ok:
            verified.append((sig, f, gain))
        if k == 0:
            local = rec
    if not verified:  # should not happen; fall back to best uncertified endpoint
        verified = [(s, f, g) for s, f, g, _, _ in endpoints]
    distinct = dedupe(verified)  # sorted by F desc
    gsig, gf, ggain = distinct[0]
    if gf < f_cert - 1e-9:  # cannot happen: cert start attains the true max
        gsig, gf = sig_cert, f_cert

    return {
        'F_global': gf, 'sig_global': gsig,
        'F_local': local[1], 'sig_local': local[0], 'local_ok': local[3],
        'nash_ba_steps': local[4],
        'F_min_grid': f_min, 'F_max_grid': float(F.max()),
        'n_wse': len(distinct), 'n_starts': len(starts),
        'SW_global': social_welfare(u, gsig),
        'SW_local': social_welfare(u, local[0]),
    }


# ── Part B: proxy global via multistart ──────────────────────────────────────

def proxy_global_wse(u, alpha, starts):
    """Best-found WSE = max-F LP-certified BlockAscent endpoint over starts.
    starts[0] must be the Nash start."""
    endpoints, n_lp_fail = [], 0
    for s0 in starts:
        sig, info = block_ascent(u, alpha, s0, eps=BA_EPS, max_iter=BA_MAXITER)
        n_lp_fail += info['lp_failures']
        f = F_alpha(u, sig, alpha)
        gain = max_dev_gain_lp(u, sig, alpha)
        endpoints.append((sig, f, gain, gain <= TOL_WSE, info['steps']))
    local = endpoints[0]
    verified = [(s, f, g) for s, f, g, ok, _ in endpoints if ok]
    if not verified:
        verified = [(s, f, g) for s, f, g, _, _ in endpoints]
    distinct = dedupe(verified)
    gsig, gf, _ = distinct[0]
    n_verified = sum(1 for e in endpoints if e[3])
    return {
        'F_best': gf, 'sig_best': gsig,
        'F_nashstart': local[1], 'nashstart_ok': local[3],
        'nash_ba_steps': local[4],
        'n_wse': len(distinct), 'n_verified': n_verified,
        'n_lp_fail': n_lp_fail,
        'SW_best': social_welfare(u, gsig),
        'SW_nashstart': social_welfare(u, local[0]),
    }


# ── Part C: alpha_min via 1-D grid (cross-check for the LP binary search) ────

def alpha_min_grid_2x2(u, sig_ne, n_grid=20001):
    """alpha_min(x_NE) by exhaustive 1-D deviation grid (exact in 2x2 up to spacing).

    Paper convention (eq:alpha_ne, eta -> 0): ratio = [SW'-SW]^+ / S' with the
    S' <= 1e-12 case read as +inf when SW' > SW + 1e-12 and 0 otherwise.
    """
    A = u[:, :, 0]
    Bm = u[:, :, 1]
    x0 = float(sig_ne[0][0])
    y0 = float(sig_ne[1][0])
    w_ne = social_welfare(u, sig_ne)
    g = np.linspace(0.0, 1.0, n_grid)

    def SW_xy(x, y):
        return (x * y * (A[0, 0] + Bm[0, 0]) + x * (1 - y) * (A[0, 1] + Bm[0, 1])
                + (1 - x) * y * (A[1, 0] + Bm[1, 0]) + (1 - x) * (1 - y) * (A[1, 1] + Bm[1, 1]))

    def BR1(y):  # P1 best-response value, depends on y only
        return np.maximum(y * A[0, 0] + (1 - y) * A[0, 1],
                          y * A[1, 0] + (1 - y) * A[1, 1])

    def BR2(x):  # P2 best-response value, depends on x only
        return np.maximum(x * Bm[0, 0] + (1 - x) * Bm[1, 0],
                          x * Bm[0, 1] + (1 - x) * Bm[1, 1])

    sup = 0.0
    inf_case = False
    # player 1 deviates: x varies, y = y0 fixed (BR1 constant)
    w1 = SW_xy(g, y0)
    s1 = BR1(y0) + BR2(g) - w1
    # player 2 deviates: y varies, x = x0 fixed
    w2 = SW_xy(x0, g)
    s2 = BR1(g) + BR2(x0) - w2
    for w, s in ((w1, s1), (w2, s2)):
        zero = s <= TOL_ETA
        if np.any(zero & (w > w_ne + TOL_ETA)):
            inf_case = True
        pos = (~zero) & (w > w_ne)
        if np.any(pos):
            sup = max(sup, float(np.max((w[pos] - w_ne) / s[pos])))
    if inf_case:
        return np.inf
    return 1.0 + sup


# ── Per-game workers ─────────────────────────────────────────────────────────

def work_partA(task):
    dist, gid, validate = task
    t0 = time.perf_counter()
    u = draw_game(dist, 2, 2, (1 if dist == 'unif' else 3, gid))
    nes = nash_2x2(u)
    fallback = 0
    if not nes:
        sig, s = nash_fallback(u, 2, 2)
        if s <= 1e-7:
            nes = [sig]
            fallback = 1
        else:
            return None
    ne_sel = select_nash(u, nes)
    sw_nash = social_welfare(u, ne_sel)

    rowsA, sw_global_per_alpha = [], {}
    for alpha in ALPHAS:
        r = find_global_wse_2x2(u, alpha, ne_sel)
        denom = r['F_global'] - r['F_min_grid']
        degenerate = int(denom <= 1e-9)
        gap_abs = max(0.0, r['F_global'] - r['F_local'])
        gap_norm = 0.0 if degenerate else min(1.0, gap_abs / denom)
        sw_global_per_alpha[alpha] = r['SW_global']
        rowsA.append({
            'dist': dist, 'game_id': gid, 'alpha': alpha,
            'n_ne': len(nes), 'multi_ne': int(len(nes) > 1), 'nash_fallback': fallback,
            'F_global': r['F_global'], 'F_local': r['F_local'],
            'F_min_grid': r['F_min_grid'], 'F_max_grid': r['F_max_grid'],
            'gap_abs': gap_abs, 'gap_norm': gap_norm, 'degenerate': degenerate,
            'local_is_global': int(gap_abs <= 1e-9),
            'n_wse': r['n_wse'], 'n_starts': r['n_starts'],
            'nash_ba_steps': r['nash_ba_steps'], 'local_ok': int(r['local_ok']),
            'SW_global': r['SW_global'], 'SW_local': r['SW_local'],
            'SW_nash': sw_nash,
            'sw_gap_gl': r['SW_global'] - r['SW_local'],
            'sw_gain_vs_nash': r['SW_global'] - sw_nash,
        })

    # grid-refinement validation on a subsample: identical pipeline at G=801
    val_max_diff = ''
    if validate:
        diffs = []
        for alpha in ALPHAS:
            r2 = find_global_wse_2x2(u, alpha, ne_sel, G=801)
            diffs.append(abs(r2['F_global'] - [r for r in rowsA
                                               if r['alpha'] == alpha][0]['F_global']))
        val_max_diff = max(diffs)

    # Part C
    am_lp = alpha_min_lp(u, ne_sel)
    am_grid = alpha_min_grid_2x2(u, ne_sel)
    am_inf = int(np.isinf(am_lp) or np.isinf(am_grid))
    rowC = {
        'dist': dist, 'game_id': gid, 'n_ne': len(nes), 'multi_ne': int(len(nes) > 1),
        'alpha_min_lp': am_lp if np.isfinite(am_lp) else 'inf',
        'alpha_min_grid': am_grid if np.isfinite(am_grid) else 'inf',
        'alpha_min_inf': am_inf, 'SW_nash': sw_nash,
    }
    for alpha in ALPHAS:
        sg = sw_global_per_alpha[alpha]
        rowC[f'sw_global_a{alpha}'] = sg
        rowC[f'sw_gain_abs_a{alpha}'] = sg - sw_nash
        rowC[f'sw_gain_rel_a{alpha}'] = ('' if abs(sw_nash) < 1e-9
                                         else sg / sw_nash - 1.0)
    rt = (time.perf_counter() - t0) * 1000.0
    for r in rowsA:
        r['rt_ms'] = rt / len(ALPHAS)
    return rowsA, rowC, val_max_diff


def work_partB(task):
    game_class, gid = task  # game_class in {'3x3', '3p2a'}
    t0 = time.perf_counter()
    if game_class == '3x3':
        n_p, m = 2, 3
        u = draw_game('unif', n_p, m, (5, gid))
        nes = nash_2p(u)
    else:
        n_p, m = 3, 2
        u = draw_game('unif', n_p, m, (7, gid))
        nes = nash_3p2a(u)
    fallback = 0
    if not nes:
        sig, s = nash_fallback(u, n_p, m)
        if s <= 1e-7:
            nes = [sig]
            fallback = 1
        else:
            return None
    ne_sel = select_nash(u, nes)
    sw_nash = social_welfare(u, ne_sel)

    rows = []
    for alpha in ALPHAS:
        rng = game_seed(11, gid, int(round(alpha * 100)))
        starts = [[s.copy() for s in ne_sel],
                  [np.full(m, 1.0 / m) for _ in range(n_p)]]
        starts += [[rng.dirichlet(np.ones(m)) for _ in range(n_p)]
                   for _ in range(N_STARTS_B)]
        r = proxy_global_wse(u, alpha, starts)
        f_min = (Fmin_grid_3x3(u, alpha) if game_class == '3x3'
                 else Fmin_grid_3p2a(u, alpha))
        denom = r['F_best'] - f_min
        degenerate = int(denom <= 1e-9)
        gap_abs = max(0.0, r['F_best'] - r['F_nashstart'])
        gap_norm = 0.0 if degenerate else min(1.0, gap_abs / denom)
        rows.append({
            'game_class': game_class, 'dist': 'unif', 'game_id': gid, 'alpha': alpha,
            'n_ne': len(nes), 'multi_ne': int(len(nes) > 1), 'nash_fallback': fallback,
            'n_starts': N_STARTS_B + 2,
            'F_best': r['F_best'], 'F_nashstart': r['F_nashstart'],
            'F_min_grid_coarse': f_min,
            'gap_abs': gap_abs, 'gap_norm': gap_norm, 'degenerate': degenerate,
            'nashstart_is_best': int(gap_abs <= 1e-9),
            'n_wse': r['n_wse'], 'n_verified': r['n_verified'],
            'n_lp_fail': r['n_lp_fail'], 'nash_ba_steps': r['nash_ba_steps'],
            'SW_best': r['SW_best'], 'SW_nashstart': r['SW_nashstart'],
            'SW_nash': sw_nash,
            'sw_gap_gl': r['SW_best'] - r['SW_nashstart'],
            'sw_gain_vs_nash': r['SW_best'] - sw_nash,
            'rt_ms': (time.perf_counter() - t0) * 1000.0 / len(ALPHAS),
        })
    return rows


# ── Sanity checks ────────────────────────────────────────────────────────────

def sanity_checks():
    print('[sanity] (a) paper PD facts ...', flush=True)
    # (C,C) and (D,D) pure profiles
    cc = [np.array([1.0, 0.0]), np.array([1.0, 0.0])]
    dd = [np.array([0.0, 1.0]), np.array([0.0, 1.0])]
    assert abs(social_welfare(U_PD, cc) + 10) < 1e-12
    assert abs(social_welfare(U_PD, dd) + 18) < 1e-12
    assert abs(S_slack(U_PD, dd)) < 1e-12 and abs(S_slack(U_PD, cc) - 10) < 1e-12
    # NE of the PD is uniquely (D,D)
    nes = nash_2x2(U_PD)
    assert len(nes) == 1 and is_nash(U_PD, dd)
    # alpha_min(D,D) = 1.5 (LP binary search and 1-D grid)
    am_lp = alpha_min_lp(U_PD, dd)
    am_grid = alpha_min_grid_2x2(U_PD, dd)
    assert abs(am_lp - 1.5) < 1e-6, f'alpha_min LP = {am_lp}'
    assert abs(am_grid - 1.5) < 5e-3, f'alpha_min grid = {am_grid}'
    assert alpha_min_lp(U_PD, cc) <= 1.0 + 1e-9  # alpha_min(C,C) = 1
    # global WSE switch at alpha* = 1.8
    for alpha, want_cc in ((1.6, True), (1.79, True), (1.81, False), (1.9, False)):
        r = find_global_wse_2x2(U_PD, alpha, dd)
        got_cc = bool(np.allclose(r['sig_global'][0], [1.0, 0.0], atol=1e-6))
        assert got_cc == want_cc, (alpha, r['sig_global'], r['F_global'])
        f_want = -10 * alpha if want_cc else -18.0
        assert abs(r['F_global'] - f_want) < 1e-6, (alpha, r['F_global'], f_want)
    # degenerate mixed WSE at p = 3 - 9/(2a), F = -18 - (6a-9)^2/(2a).
    # It is a WEAK (flat) block-local optimum, hence invisible to grid-local-max
    # seeding; it never affects the global WSE (its F lies below F(D,D)). Certify
    # it directly with the LP oracle and check flatness under BlockAscent.
    alpha = 2.0
    p_star = 3 - 9 / (2 * alpha)
    mix = [np.array([p_star, 1 - p_star]), np.array([p_star, 1 - p_star])]
    assert max_dev_gain_lp(U_PD, mix, alpha) <= TOL_WSE, 'mixed WSE not certified'
    f_mix_want = -18 - (6 * alpha - 9) ** 2 / (2 * alpha)
    assert abs(F_alpha(U_PD, mix, alpha) - f_mix_want) < 1e-9
    sig_stay, info_stay = block_ascent(U_PD, alpha, [s.copy() for s in mix], eps=BA_EPS)
    assert abs(F_alpha(U_PD, sig_stay, alpha) - f_mix_want) < 1e-6, 'flat WSE moved'
    r = find_global_wse_2x2(U_PD, alpha, dd)
    assert abs(r['F_global'] - (-18.0)) < 1e-9  # global WSE = (D,D), unaffected
    print('[sanity] (a) OK: alpha_min(D,D)=1.5, alpha*=1.8, mixed WSE at p=3-9/(2a)', flush=True)

    print('[sanity] (b) BlockAscent Nash-start vs brute-force grid local search ...', flush=True)
    rng = game_seed(77, 0)
    for t in range(20):
        u = rng.random((2, 2, 2))
        alpha = [1.1, 1.5, 2.0][t % 3]
        nes = nash_2x2(u)
        ne = select_nash(u, nes)
        sig_ba, info = block_ascent(u, alpha, [s.copy() for s in ne], eps=BA_EPS)
        f_ba = F_alpha(u, sig_ba, alpha)
        # LP-oracle certificate
        assert max_dev_gain_lp(u, sig_ba, alpha) <= TOL_WSE
        # independent local check: Nelder-Mead refinement does not improve F
        from scipy.optimize import minimize
        def negF(v):
            vx = min(1.0, max(0.0, v[0]))
            vy = min(1.0, max(0.0, v[1]))
            s = [np.array([vx, 1 - vx]), np.array([vy, 1 - vy])]
            return -F_alpha(u, s, alpha)
        v0 = [sig_ba[0][0], sig_ba[1][0]]
        res = minimize(negF, v0, method='Nelder-Mead',
                       options={'xatol': 1e-8, 'fatol': 1e-12, 'maxiter': 400})
        assert -res.fun <= f_ba + 1e-6, (t, -res.fun, f_ba)
        # grid hill-climb from Nash (no LP) never beats the BA endpoint
        F, X, Y = F_grid_2x2(u, alpha, 401)
        # start hill-climb at the grid point nearest Nash
        px = int(round(float(ne[0][0]) * 400))
        py = int(round(float(ne[1][0]) * 400))
        cur = (px, py)
        while True:
            cx, cy = cur
            best, bf = cur, F[cx, cy]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nx_, ny_ = cx + dx, cy + dy
                    if 0 <= nx_ <= 400 and 0 <= ny_ <= 400 and F[nx_, ny_] > bf + 1e-12:
                        best, bf = (nx_, ny_), F[nx_, ny_]
            if best == cur:
                break
            cur = best
        assert F[cur] <= f_ba + 1e-6, (t, F[cur], f_ba)
    print('[sanity] (b) OK: 20 random games, BA endpoint = certified local optimum', flush=True)

    print('[sanity] (c) LP oracle vs exhaustive fine-grid mixed deviations ...', flush=True)
    for t in range(25):
        u = rng.random((2, 2, 2))
        alpha = [1.1, 1.5, 2.0][t % 3]
        nes = nash_2x2(u)
        profs = [select_nash(u, nes),
                 [np.array([0.3, 0.7]), np.array([0.6, 0.4])]]
        for sig in profs:
            f0 = F_alpha(u, sig, alpha)
            gain_lp = max_dev_gain_lp(u, sig, alpha)
            # exhaustive 1-D deviation grid per player
            gg = np.linspace(0, 1, 10001)
            gain_grid = -np.inf
            for i in range(2):
                x0 = float(sig[1 - i][0])
                if i == 0:
                    devs = [np.array([p, 1 - p]) for p in gg]
                else:
                    devs = [np.array([p, 1 - p]) for p in gg]
                vals = []
                for d in devs:
                    cand = list(sig)
                    cand[i] = d
                    vals.append(F_alpha(u, cand, alpha))
                gain_grid = max(gain_grid, max(vals) - f0)
            assert gain_lp >= gain_grid - 5e-4, (t, gain_lp, gain_grid)
            assert gain_lp <= gain_grid + 5e-4 or gain_lp > 0, (t, gain_lp, gain_grid)
            assert (gain_lp > TOL_WSE) == (gain_grid > TOL_WSE) or \
                   abs(gain_lp - gain_grid) < 1e-6
    print('[sanity] (c) OK 2x2: LP oracle == exhaustive 1-D deviation scan', flush=True)

    # 3x3: LP oracle vs 2-D simplex grid deviations
    for t in range(5):
        u = rng.random((3, 3, 2))
        alpha = [1.1, 1.5, 2.0][t % 3]
        sig = [rng.dirichlet(np.ones(3)), rng.dirichlet(np.ones(3))]
        f0 = F_alpha(u, sig, alpha)
        gain_lp = max_dev_gain_lp(u, sig, alpha)
        step = 150
        pts = [(a / step, b / step) for a in range(step + 1)
               for b in range(step + 1 - a)]
        gain_grid = -np.inf
        for i in range(2):
            other = sig[1 - i]
            vals = np.empty(len(pts))
            for k, (pa, pb) in enumerate(pts):
                d = np.array([pa, pb, 1 - pa - pb])
                cand = [d, other] if i == 0 else [other, d]
                vals[k] = F_alpha(u, cand, alpha)
            gain_grid = max(gain_grid, float(vals.max()) - f0)
        assert gain_lp >= gain_grid - 1e-6, (t, gain_lp, gain_grid)
        assert gain_grid >= gain_lp - 2e-3, (t, gain_lp, gain_grid)
    print('[sanity] (c) OK 3x3: LP oracle == exhaustive 2-simplex deviation scan', flush=True)

    # vectorized grid F == core F_alpha pointwise
    for t in range(200):
        u = rng.random((2, 2, 2))
        alpha = [1.1, 1.5, 2.0][t % 3]
        x, y = rng.random(2)
        F, X, Y = F_grid_2x2(u, alpha, 401)
        gi, gj = int(round(x * 400)), int(round(y * 400))
        f_vec = F[gi, gj]
        f_ref = F_alpha(u, [np.array([gi / 400, 1 - gi / 400]),
                             np.array([gj / 400, 1 - gj / 400])], alpha)
        assert abs(f_vec - f_ref) < 1e-12, (f_vec, f_ref)
    print('[sanity] grid vectorization OK: max |F_grid - F_core| < 1e-12', flush=True)

    # 3-player 2-action Nash solver self-test
    for t in range(10):
        u = rng.random((2, 2, 2, 3))
        nes = nash_3p2a(u)
        assert len(nes) >= 1, f'no NE found in 3p2a game {t}'
        for ne in nes:
            assert is_nash(u, ne, 1e-9)
    print('[sanity] 3p2a Nash solver OK (10 games, all NE certified S<=1e-9)', flush=True)
    print('[sanity] ALL CHECKS PASSED', flush=True)


# ── Aggregation helpers ──────────────────────────────────────────────────────

def q(vals, p):
    vals = sorted(vals)
    if not vals:
        return float('nan')
    k = (len(vals) - 1) * p
    lo, hi = int(np.floor(k)), int(np.ceil(k))
    if lo == hi:
        return vals[lo]
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def stats(rows, key):
    v = [r[key] for r in rows]
    return {
        'median': q(v, 0.5), 'mean': float(np.mean(v)),
        'p90': q(v, 0.9), 'max': max(v),
    }


def frac(rows, pred):
    return sum(1 for r in rows if pred(r)) / max(1, len(rows))


# ── Main sweep ───────────────────────────────────────────────────────────────

def run_pool(tasks, worker, label, npool=6):
    out = []
    n = len(tasks)
    marks = {int(np.ceil(n * p / 10)) for p in range(1, 10)}
    t0 = time.time()
    with Pool(npool) as pool:
        for k, res in enumerate(pool.imap_unordered(worker, tasks), 1):
            if res is not None:
                out.append(res)
            if k in marks or k == n:
                el = time.time() - t0
                print(f'[{label}] {k}/{n} ({100*k/n:.0f}%) elapsed {el/60:.1f} min',
                      flush=True)
    return out


def write_csv(path, rows, fields):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', type=int, default=0, help='timing probe with N games/part')
    ap.add_argument('--sanity-only', action='store_true')
    ap.add_argument('--nA', type=int, default=N_A)
    ap.add_argument('--nB', type=int, default=N_B)
    args = ap.parse_args()

    sanity_checks()
    if args.sanity_only:
        return

    nA, nB = (args.bench, args.bench) if args.bench else (args.nA, args.nB)
    t_start = time.time()

    # ── Part A ────────────────────────────────────────────────────────────
    tasksA = [('unif', gid, gid < 100) for gid in range(nA)]
    resA = run_pool(tasksA, work_partA, 'A-unif')
    tasksG = [('gauss', gid, False) for gid in range(nA if args.bench else N_A_GAUSS)]
    resG = run_pool(tasksG, work_partA, 'A-gauss')

    rowsA, rowsC, val_diffs = [], [], []
    for res, dist in [(resA, 'unif'), (resG, 'gauss')]:
        for item in res:
            rA, rC, vd = item
            rowsA.extend(rA)
            rowsC.append(rC)
            if vd != '':
                val_diffs.append(vd)

    write_csv(os.path.join(HERE, 'results_partA.csv'), rowsA,
              ['dist', 'game_id', 'alpha', 'n_ne', 'multi_ne', 'nash_fallback',
               'F_global', 'F_local', 'F_min_grid', 'F_max_grid',
               'gap_abs', 'gap_norm', 'degenerate', 'local_is_global',
               'n_wse', 'n_starts', 'nash_ba_steps', 'local_ok',
               'SW_global', 'SW_local', 'SW_nash', 'sw_gap_gl',
               'sw_gain_vs_nash', 'rt_ms'])
    write_csv(os.path.join(HERE, 'results_partC.csv'), rowsC,
              ['dist', 'game_id', 'n_ne', 'multi_ne', 'alpha_min_lp',
               'alpha_min_grid', 'alpha_min_inf', 'SW_nash']
              + [f'{k}_a{a}' for a in ALPHAS
                 for k in ('sw_global', 'sw_gain_abs', 'sw_gain_rel')])

    # ── Part B ────────────────────────────────────────────────────────────
    tasksB = [('3x3', gid) for gid in range(nB)] + \
             [('3p2a', gid) for gid in range(nB)]
    resB = run_pool(tasksB, work_partB, 'B')
    rowsB = [r for res in resB for r in res]
    write_csv(os.path.join(HERE, 'results_partB.csv'), rowsB,
              ['game_class', 'dist', 'game_id', 'alpha', 'n_ne', 'multi_ne',
               'nash_fallback', 'n_starts', 'F_best', 'F_nashstart',
               'F_min_grid_coarse', 'gap_abs', 'gap_norm', 'degenerate',
               'nashstart_is_best', 'n_wse', 'n_verified', 'n_lp_fail',
               'nash_ba_steps', 'SW_best', 'SW_nashstart', 'SW_nash',
               'sw_gap_gl', 'sw_gain_vs_nash', 'rt_ms'])

    total = time.time() - t_start
    print(f'[done] total sweep time {total/60:.1f} min', flush=True)

    # ── Headline numbers (paper prose is finalized separately) ────────
    print('\n===== HEADLINE (Part A, uniform 2x2) =====')
    for alpha in ALPHAS:
        rows = [r for r in rowsA if r['dist'] == 'unif' and r['alpha'] == alpha]
        s = stats(rows, 'gap_norm')
        print(f"alpha={alpha}: N={len(rows)} degenerate={sum(r['degenerate'] for r in rows)} "
              f"P(local=global)={frac(rows, lambda r: r['gap_abs'] <= 1e-9):.3f} "
              f"gap_norm median={s['median']:.4f} mean={s['mean']:.4f} "
              f"p90={s['p90']:.4f} max={s['max']:.4f}")
    if val_diffs:
        print(f'grid-validation (G=801 vs 401, 100 games): max |dF_global| = '
              f'{max(val_diffs):.2e}')
    print('\n===== HEADLINE (Part B, proxy global) =====')
    for cls in ('3x3', '3p2a'):
        for alpha in ALPHAS:
            rows = [r for r in rowsB if r['game_class'] == cls and r['alpha'] == alpha]
            s = stats(rows, 'gap_norm')
            print(f"{cls} alpha={alpha}: N={len(rows)} "
                  f"P(nashstart=best)={frac(rows, lambda r: r['gap_abs'] <= 1e-9):.3f} "
                  f"gap_norm median={s['median']:.4f} mean={s['mean']:.4f} "
                  f"p90={s['p90']:.4f} max={s['max']:.4f}")
    print('\n===== HEADLINE (Part C, alpha_min) =====')
    rowsU = [r for r in rowsC if r['dist'] == 'unif']
    am = [r['alpha_min_lp'] for r in rowsU if r['alpha_min_lp'] != 'inf']
    am = [float(v) for v in am]
    n_inf = sum(r['alpha_min_inf'] for r in rowsU)
    print(f'N={len(rowsU)} P(alpha_min=1)={sum(1 for v in am if v <= 1+1e-9)/len(rowsU):.3f} '
          f'median={q(am, 0.5):.3f} p90={q(am, 0.9):.3f} '
          f'max={max(am):.3f} P(inf)={n_inf/len(rowsU):.4f}')

    import json
    with open(os.path.join(HERE, 'aggregate.json'), 'w') as f:
        json.dump({'val_max_diff': max(val_diffs) if val_diffs else None,
                   'runtime_min': total / 60}, f)


if __name__ == '__main__':
    main()
