#!/usr/bin/env python3
"""Demand-response scaling: BlockAscent on the continuous DR game.

Continuous setting: x_i >= 0 (no grid, no upper bound), per the paper's DR
case study (Section 7.3). BlockAscent (Algorithm 1) is block-coordinate ascent on
F_alpha = SW - (alpha-1)*S: each step updates one player to the global coordinate
maximum of F_alpha, strictly increasing it (F_alpha is a Lyapunov function).

DR is an aggregative quadratic game, so the coordinate step
    max_{x_i >= 0} F_alpha(x_i, x_{-i})
has a closed form: F_alpha is concave in x_i (BR_j is convex in x_i for j!=i,
-i's own BR_i is constant), so its gradient is monotone and the argmax is the
root of dF/dx_i (or 0 if dF/dx_i(0) <= 0), found by bisection. The paper's
DR section notes that no LP is solved -- the coordinate step is this closed
form, not the generic LP of Section "Algorithm: BlockAscent".

B is faithful: BR_i = max_{x_i>=0} u_i(x_i, x_{-i}), clipped to the non-negative
half-line (the only constraint). Nash initialisation (Proposition: welfare
non-regression). Reference points OPT/Nash are computed in the continuous
setting (Gauss-Seidel best-response / L-BFGS-B here; the Appendix F closed
forms are verified against them in verify_dr_closed_forms.py).

Outputs results/dr_scaling.csv with columns:
  n, seed, SW_OPT, SW_Nash, SW_WSE, S_WSE, steps_WSE, alpha_min,
  SW_NE_over_OPT, F_WSE_over_OPT, time_s, X_Nash, X_OPT, X_WSE, converged
where SW_NE_over_OPT = SW_Nash / SW_OPT
      F_WSE_over_OPT  = F_2(WSE) / SW_OPT,  F_2(WSE) = SW_WSE - S_WSE  (paper alpha=2)
"""
import os
import sys
import time
import csv
import numpy as np
from scipy.optimize import minimize as _sp_minimize

# ── Game parameters (paper DR section) ─────────────────────────────────────
A_PAR = 1.0       # load-coupling slope of marginal generation cost
B_PAR = 1.0       # generation cost intercept
# Heterogeneous per-player coefficients:
#   omega_i  ~ Uniform[8, 12]   (value-of-consumption)
#   gamma_i  ~ Uniform[0.5, 1.5] (private-value concavity)

# Comparison paper alpha = 2.0  (F_2 = SW - S)
PAPER_ALPHA = 2.0

NS = [10, 20, 100]
SEEDS = [0, 1, 2, 3, 4]


# ════════════════════════════════════════════════════════════════════════════
# Continuous DR primitives (x_i >= 0, no grid)
# ════════════════════════════════════════════════════════════════════════════
def draw_coeffs(n, seed):
    """Draw heterogeneous omega_i ~ U[8,12], gamma_i ~ U[0.5,1.5] for n players."""
    rng = np.random.default_rng(seed)
    omega = rng.uniform(8.0, 12.0, size=n)
    gamma = rng.uniform(0.5, 1.5, size=n)
    return omega, gamma


def sw(x, omega, gamma, a=A_PAR, b=B_PAR):
    """Social welfare SW(x) = sum_i (w_i x_i - g_i/2 x_i^2) - (a X^2 + b X)."""
    X = x.sum()
    return float(np.sum(omega * x - gamma / 2.0 * x ** 2) - (a * X ** 2 + b * X))


def B(x, omega, gamma, a=A_PAR, b=B_PAR):
    """B(x) = sum_i BR_i(x_{-i}), the total best-response value."""
    X = x.sum(); p = omega - b; d = gamma + 2 * a
    xmi = X - x
    xi_star = np.maximum(0.0, (p - a * xmi) / d)               # BR_i >= 0 (clipped)
    return float(np.sum((p - a * xmi) * xi_star - (gamma / 2.0 + a) * xi_star ** 2))


def S(x, omega, gamma, a=A_PAR, b=B_PAR):
    """Subsidy bill S = B - SW (S = n*prem at Nash; prem -> 0 in the limit)."""
    return B(x, omega, gamma, a, b) - sw(x, omega, gamma, a, b)


def F_alpha(x, omega, gamma, paper_alpha, a=A_PAR, b=B_PAR):
    """F_alpha = alpha*SW - (alpha-1)*B = SW - (alpha-1)*S (paper convention)."""
    al = float(paper_alpha)
    return al * sw(x, omega, gamma, a, b) - (al - 1.0) * B(x, omega, gamma, a, b)


def grad_F_alpha_i(x, i, omega, gamma, paper_alpha, a=A_PAR, b=B_PAR):
    """Analytic dF_alpha/dx_i.

    dSW_i/dx_i = (w_i - b) - g_i x_i - 2a X.
    dB/dx_i = sum_{j!=i, BR_j>0} dBR_j/dx_i, where BR_j = (p_j - a*X_-j)^2/(2 d_j),
      X_-j = X - x_j, dX_-j/dx_i = 1, so dBR_j/dx_i = -a*(p_j - a*X_-j)/d_j  (active only).
    i's own BR_i is constant in x_i (independent), contributing 0.
    """
    al = float(paper_alpha)
    X = x.sum()
    gsw = (omega[i] - b) - gamma[i] * x[i] - 2 * a * X
    p = omega - b - a * (X - x)                                  # p_j = w_j - b - a*X_-j
    d = gamma + 2 * a
    active = p > 0.0
    active[i] = False
    dB = np.sum(-a * p[active] / d[active]) if active.any() else 0.0
    return al * gsw - (al - 1.0) * dB


def _set(x, i, t):
    y = x.copy(); y[i] = t; return y


def coord_argmax_F(x, i, omega, gamma, paper_alpha, a=A_PAR, b=B_PAR):
    """max_{x_i >= 0} F_alpha(x_i, x_{-i}) via bisection on dF/dx_i.

    F_alpha is concave in x_i (dF/dx_i monotone non-increasing), so the argmax is:
      0            if dF/dx_i (at x_i=0) <= 0
      root(dF/dx_i) otherwise, found by bisection on [0, hi] (expanded if needed).

    The boundary guard evaluates the gradient at x_i = 0 (NOT at the current
    x[i]): the argmax over x_i >= 0 depends only on x_{-i}. Because grad is
    monotone non-increasing, grad(current) <= 0 does NOT imply grad(0) <= 0 --
    whenever the current x[i] lies past the peak but the peak is still at some
    t* > 0, evaluating at current would wrongly return 0 instead of t*.
    """
    if grad_F_alpha_i(_set(x, i, 0.0), i, omega, gamma, paper_alpha, a, b) <= 0.0:
        return 0.0
    lo, hi = 0.0, max(8.0, 3.0 * x[i])
    while grad_F_alpha_i(_set(x, i, hi), i, omega, gamma, paper_alpha, a, b) > 0.0 \
            and hi < 1e6:
        hi *= 2.0
    # 44 bisection iterations: hi >= 8 by construction, so the resolution is
    # (hi-lo)/2^44 <= 8/2^44 ~ 4.5e-13, far below the eps=1e-7 acceptance
    # threshold -- enough resolution to detect any F_alpha improvement above
    # eps without slowing the many-step continuous BlockAscent sweeps.
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        if grad_F_alpha_i(_set(x, i, mid), i, omega, gamma, paper_alpha, a, b) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def block_ascent(omega, gamma, x0, paper_alpha, eps=1e-7, max_iter=2000000,
                 a=A_PAR, b=B_PAR):
    """Block-coordinate ascent on F_alpha (Algorithm 1).

    Each sweep, update one player at a time to argmax_{x_i>=0} F_alpha; accept iff
    it strictly improves F_alpha by more than eps (break on first accept, restart
    round-robin). Terminates when a full sweep yields no improvement => eps-WSE.
    Returns (x_wse, steps, converged): converged is True only when a full sweep
    found no eps-improving coordinate move (genuine local WSE); False if max_iter
    was hit without convergence.
    """
    n = len(omega); x = x0.astype(float).copy(); steps = 0; converged = False
    for _ in range(max_iter):
        updated = False
        for i in range(n):
            xi_star = coord_argmax_F(x, i, omega, gamma, paper_alpha, a, b)
            if F_alpha(_set(x, i, xi_star), omega, gamma, paper_alpha, a, b) \
                    - F_alpha(x, omega, gamma, paper_alpha, a, b) > eps:
                x = _set(x, i, xi_star); steps += 1; updated = True; break
        if not updated:
            converged = True
            break
    return x, steps, converged


def nash(omega, gamma, a=A_PAR, b=B_PAR):
    """Bound-constrained Nash = BR fixed point, via Gauss-Seidel best-response
    iteration (uses freshest x; converges for aggregative games where synchronous
    BR diverges). At the fixed point S = 0 in the eta->0 core form (each player
    on her best response; the paid subsidy is n*eta)."""
    n = len(omega); x = np.full(n, 0.5)
    for _ in range(200000):
        maxd = 0.0
        for i in range(n):
            X = x.sum(); xmi = X - x[i]
            bri = max(0.0, (omega[i] - b - a * xmi) / (gamma[i] + 2 * a))
            maxd = max(maxd, abs(bri - x[i])); x[i] = bri
        if maxd < 1e-14:
            break
    return x


def opt(omega, gamma, a=A_PAR, b=B_PAR):
    """OPT = argmax_{x>=0} SW. SW is concave => L-BFGS-B finds the global max."""
    n = len(omega)
    def negsw(x): return -sw(x, omega, gamma, a, b)
    def gnegsw(x):
        X = x.sum(); return -((omega - b) - gamma * x - 2 * a * X)
    r = _sp_minimize(negsw, np.full(n, 0.5), jac=gnegsw, bounds=[(0, None)] * n,
                     method='L-BFGS-B', options={'maxiter': 5000, 'ftol': 1e-15, 'gtol': 1e-12})
    return r.x


def alpha_min(omega, gamma, a=A_PAR, b=B_PAR, n_iters=60):
    """Smallest paper-alpha at which the Nash profile is a WSE (WSE = Nash).

    At the Nash profile x_NE, for each unilateral level x_i that i could play,
    WSE requires F_alpha to not improve over the Nash x_i. We
    binary-search the smallest alpha for which no single-player coordinate move
    improves F_alpha at x_NE -- i.e. x_NE is a coordinate maximum of F_alpha.
    Returns np.inf if no finite alpha makes Nash a WSE (Nash is never a WSE here)."""
    x_ne = nash(omega, gamma, a, b)
    n = len(omega)
    # check whether at very large alpha Nash is a coord max
    def nash_is_coord_max(al):
        for i in range(n):
            xi_star = coord_argmax_F(x_ne, i, omega, gamma, al, a, b)
            if F_alpha(_set(x_ne, i, xi_star), omega, gamma, al, a, b) \
                    - F_alpha(x_ne, omega, gamma, al, a, b) > 1e-7:
                return False
        return True
    if not nash_is_coord_max(1e6):
        return float('inf')
    lo, hi = 1.0, 1e6
    for _ in range(n_iters):
        mid = 0.5 * (lo + hi)
        if nash_is_coord_max(mid):
            hi = mid
        else:
            lo = mid
    return float(hi)


# ════════════════════════════════════════════════════════════════════════════
# One (n, seed) run
# ════════════════════════════════════════════════════════════════════════════
def run_one(n, seed):
    omega, gamma = draw_coeffs(n, seed)
    x_nash = nash(omega, gamma)
    x_opt = opt(omega, gamma)
    t0 = time.time()
    x_wse, steps, converged = block_ascent(omega, gamma, x_nash, PAPER_ALPHA)
    dt = time.time() - t0

    SW_opt = sw(x_opt, omega, gamma)
    SW_nash = sw(x_nash, omega, gamma)
    SW_wse = sw(x_wse, omega, gamma)
    S_wse = S(x_wse, omega, gamma)
    S_nash = S(x_nash, omega, gamma)
    F_wse = SW_wse - S_wse                       # F_2(WSE) = SW(WSE) - S(WSE), paper alpha=2
    F_nash = SW_nash - S_nash                  # = SW(Nash) (S=0 at Nash in the eta->0 core form)
    am = alpha_min(omega, gamma)

    # Welfare-ordering audit: WSE never below Nash, never above OPT.
    order_ok = (SW_wse >= SW_nash - 1e-6) and (SW_wse <= SW_opt + 1e-6)
    # F_alpha monotonicity (BA never regresses F_alpha from Nash init).
    mono_ok = F_wse >= F_nash - 1e-6
    # Nash is a true fixed point: S(Nash) = 0.
    nash_ok = abs(S_nash) < 1e-4

    sw_ne_over_opt = SW_nash / SW_opt if abs(SW_opt) > 1e-12 else float('nan')
    f_wse_over_opt = F_wse / SW_opt if abs(SW_opt) > 1e-12 else float('nan')

    return {
        'n': n, 'seed': seed,
        'SW_OPT': SW_opt, 'SW_Nash': SW_nash, 'SW_WSE': SW_wse,
        'S_WSE': S_wse, 'S_Nash': S_nash, 'F_WSE': F_wse, 'F_Nash': F_nash,
        'steps_WSE': steps, 'alpha_min': am,
        'SW_NE_over_OPT': sw_ne_over_opt, 'F_WSE_over_OPT': f_wse_over_opt,
        'time_s': dt,
        'X_Nash': float(x_nash.sum()), 'X_OPT': float(x_opt.sum()),
        'X_WSE': float(x_wse.sum()),
        'converged': bool(converged),
        '_order_ok': order_ok, '_mono_ok': mono_ok, '_nash_ok': nash_ok,
    }


# ════════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════════
def main():
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             'results'), exist_ok=True)
    out_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'results', 'dr_scaling.csv')

    print("=" * 78)
    print("SCALING RUNS:  paper_alpha=%.2f,  continuous x>=0,  seeds=%s"
          % (PAPER_ALPHA, SEEDS))
    print("=" * 78)
    header = ("{:>4} {:>4} {:>10} {:>10} {:>10} {:>9} {:>7} {:>8} "
              "{:>13} {:>13} {:>9} {:>8}").format(
        "n", "seed", "SW_OPT", "SW_Nash", "SW_WSE", "S_WSE", "steps",
        "alpha_m", "SW_NE/OPT", "F_WSE/OPT", "time_s", "conv")
    print(header)
    print("-" * len(header))

    rows = []
    for n in NS:
        for seed in SEEDS:
            r = run_one(n, seed)
            rows.append(r)
            print("{:>4} {:>4} {:10.4f} {:10.4f} {:10.4f} {:9.4f} {:7d} "
                  "{:8.3f} {:13.6f} {:13.6f} {:9.3f} {:>8}".format(
                      r['n'], r['seed'], r['SW_OPT'], r['SW_Nash'], r['SW_WSE'],
                      r['S_WSE'], r['steps_WSE'], r['alpha_min'],
                      r['SW_NE_over_OPT'], r['F_WSE_over_OPT'],
                      r['time_s'], str(r['converged'])))

    # ── Audits ─────────────────────────────────────────────────────────────
    print("\nAudits:")
    nash_ok = all(r['_nash_ok'] for r in rows)
    order_ok = all(r['_order_ok'] for r in rows)
    mono_ok = all(r['_mono_ok'] for r in rows)
    print("  S(Nash)=0 (Nash fixed point) for all 15:      %s"
          % ("ALL OK" if nash_ok else "FAIL"))
    print("  SW(Nash) <= SW(WSE) <= SW(OPT) for all 15:      %s"
          % ("ALL OK" if order_ok else "FAIL"))
    print("  F_2(WSE) >= F_2(Nash) (BA monotone) for all 15: %s"
          % ("ALL OK" if mono_ok else "FAIL"))
    if not (nash_ok and order_ok and mono_ok):
        print("\nAUDIT FAILED — aborting (no CSV written).")
        sys.exit(1)

    # ── Write CSV ──────────────────────────────────────────────────────────
    fields = ["n", "seed", "SW_OPT", "SW_Nash", "SW_WSE", "S_WSE", "steps_WSE",
              "alpha_min", "SW_NE_over_OPT", "F_WSE_over_OPT", "time_s",
              "X_Nash", "X_OPT", "X_WSE", "converged"]
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(fields)
        for r in rows:
            w.writerow([r['n'], r['seed'], r['SW_OPT'], r['SW_Nash'], r['SW_WSE'],
                        r['S_WSE'], r['steps_WSE'], r['alpha_min'],
                        r['SW_NE_over_OPT'], r['F_WSE_over_OPT'], r['time_s'],
                        r['X_Nash'], r['X_OPT'], r['X_WSE'], str(r['converged'])])
    print("\nWrote %d rows to %s" % (len(rows), out_csv))

    # ── Medians ────────────────────────────────────────────────────────────
    import statistics
    from collections import defaultdict
    g = defaultdict(list)
    for r in rows:
        g[r['n']].append(r)
    print("\n=== MEDIANS (paper alpha=%.1f) ===" % PAPER_ALPHA)
    print("{:>4} {:>10} {:>10} {:>9} {:>7} {:>7}".format(
        "n", "SW_NE/OPT", "F_WSE/OPT", "S_WSE", "steps", "time_s"))
    for n in sorted(g):
        m = lambda k: statistics.median([r[k] for r in g[n]])
        print("{:>4} {:10.4f} {:10.4f} {:9.4f} {:7.0f} {:7.3f}".format(
            n, m('SW_NE_over_OPT'), m('F_WSE_over_OPT'), m('S_WSE'),
            m('steps_WSE'), m('time_s')))


if __name__ == '__main__':
    main()
