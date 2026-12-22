"""Direct nonlinear-optimization baseline for the DR case study (Section 7.3).

For each of the 15 logged scaling instances (alpha = 2), maximizes F_alpha
over x >= 0 with L-BFGS-B (analytic gradients, started at the Nash profile)
and compares the optimum with BlockAscent's logged F_2(WSE) = SW(WSE) - S(WSE).
F_alpha is strictly concave in the DR game (Theorem dr_global), so both
methods target the same unique global maximizer; agreement certifies the
search.

Tolerances are set tight (maxiter 50000, ftol 1e-18, gtol 1e-14, maxls 50):
at looser defaults L-BFGS-B can early-terminate on the largest instances.

Usage:  python3 verify_dr_opt_baseline.py     (reads results/dr_scaling.csv)
"""
import csv, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_dr_scaling import draw_coeffs, sw, S, F_alpha, nash, grad_F_alpha_i
from scipy.optimize import minimize

ALPHA = 2.0
recs = []
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'dr_scaling.csv')) as fh:
    for row in csv.DictReader(fh):
        n, sd = int(row['n']), int(row['seed'])
        sopt, snash = float(row['SW_OPT']), float(row['SW_Nash'])
        f_ba = float(row['SW_WSE']) - float(row['S_WSE'])
        recs.append((n, sd, sopt, snash, f_ba))
print(f"parsed {len(recs)} BlockAscent records from results/dr_scaling.csv (alpha={ALPHA})")

worst_abs = 0.0; n_regen = 0
print(f"{'n':>4} {'seed':>4} {'F_BA(logged)':>13} {'F_LBFGSB':>12} {'|diff|':>10} {'regen':>6}")
for n, sd, sopt, snash, f_ba in sorted(recs):
    omega, gamma = draw_coeffs(n, sd)
    x0 = nash(omega, gamma)
    regen_ok = abs(sw(x0, omega, gamma) - snash) < 1e-6 * max(1, abs(snash))
    if regen_ok: n_regen += 1
    def negF(z): return -F_alpha(z, omega, gamma, ALPHA)
    def jac(z):  return -np.array([grad_F_alpha_i(z, i, omega, gamma, ALPHA) for i in range(n)])
    res = minimize(negF, x0, jac=jac, method='L-BFGS-B',
                   bounds=[(0.0, None)]*n,
                   options={'maxiter': 50000, 'ftol': 1e-18, 'gtol': 1e-14, 'maxls': 50})
    f_opt = -res.fun
    diff = abs(f_opt - f_ba)
    worst_abs = max(worst_abs, diff)
    print(f"{n:4d} {sd:4d} {f_ba:13.6f} {f_opt:12.6f} {diff:10.2e} {'OK' if regen_ok else 'DIFF'}")
print()
print(f"instance regeneration (SW(Nash) vs logged): {n_regen}/{len(recs)}")
print(f"worst |F_LBFGSB - F_BA|: {worst_abs:.3e}")
print("verdict:", "BlockAscent attains the direct-optimizer optimum" if worst_abs < 1e-4 else "MISMATCH -- investigate")
