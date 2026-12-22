#!/usr/bin/env python3
"""Numerically verify the DR closed forms against run_dr_scaling.py (ground truth).

For n in {10,20,100}, seed 0: check that the closed-form Nash / OPT (active-set
fixed points, paper Appendix F) match the code's iterative/numerical solutions
(Gauss-Seidel / L-BFGS-B), that B agrees with its algebraic rearrangement,
that the code's coordinate gradient matches central finite differences of
F_alpha, and probe the alpha_min=inf mechanism at Nash. Ends with
ALL CHECKS PASSED and exit code 0 iff every assertion holds.
"""
import sys
import statistics
import numpy as np
from run_dr_scaling import (draw_coeffs, sw, B, S, F_alpha, grad_F_alpha_i,
                            nash, opt, coord_argmax_F, alpha_min, A_PAR, B_PAR)

a, b = A_PAR, B_PAR

def nash_closed(omega, gamma):
    """Closed-form Nash via active-set fixed point.
    Active i: x_i = (w_i-b-aX)/(g_i+a); X = sum_A(w_i-b)/(g_i+a) / (1+a sum_A 1/(g_i+a))."""
    n = len(omega)
    order = np.argsort(-(omega - b))           # try largest-omega-first active sets
    # iterate over candidate active set sizes (largest w first)
    for k in range(1, n + 1):
        A = order[:k]
        num = np.sum((omega[A] - b) / (gamma[A] + a))
        den = 1 + a * np.sum(1.0 / (gamma[A] + a))
        X = num / den
        x = np.zeros(n)
        x[A] = (omega[A] - b - a * X) / (gamma[A] + a)
        # active set consistent? all chosen active have x>0, next (if any) has x<=0
        if np.all(x[A] > 0):
            if k == n or (omega[order[k]] - b - a * X) <= 0:
                return x
    raise RuntimeError("no consistent active set")

def opt_closed(omega, gamma):
    """Closed-form OPT via active-set fixed point.
    Active i: x_i = (w_i-b-2aX)/g_i; X = sum_A(w_i-b)/g_i / (1+2a sum_A 1/g_i)."""
    n = len(omega)
    order = np.argsort(-(omega - b))
    for k in range(1, n + 1):
        A = order[:k]
        num = np.sum((omega[A] - b) / gamma[A])
        den = 1 + 2 * a * np.sum(1.0 / gamma[A])
        X = num / den
        x = np.zeros(n)
        x[A] = (omega[A] - b - 2 * a * X) / gamma[A]
        if np.all(x[A] > 0):
            if k == n or (omega[order[k]] - b - 2 * a * X) <= 0:
                return x
    raise RuntimeError("no consistent active set")

def B_closed(x, omega, gamma):
    """B = sum_i [max(0, w_i-b-a X_-i)]^2 / (2(g_i+2a))."""
    X = x.sum()
    xmi = X - x
    val = np.maximum(0.0, omega - b - a * xmi)
    return float(np.sum(val ** 2 / (2 * (gamma + 2 * a))))

print("%4s %6s %10s %10s %10s %10s %10s" %
      ("n", "seed", "|NE_cf-cd|", "|OPT_cf-cd|", "|B_cf-cd|", "|S@NE|", "|S@OPT|"))
for n in [10, 20, 100]:
    omega, gamma = draw_coeffs(n, 0)
    xne_cd = nash(omega, gamma)
    xne_cf = nash_closed(omega, gamma)
    xopt_cd = opt(omega, gamma)
    xopt_cf = opt_closed(omega, gamma)
    Bne_cf, Bne_cd = B_closed(xne_cd, omega, gamma), B(xne_cd, omega, gamma)
    Sne = S(xne_cd, omega, gamma)
    Sopt = S(xopt_cd, omega, gamma)
    print("%4d %6d %10.2e %10.2e %10.2e %10.2e %10.2e" % (
        n, 0,
        np.max(np.abs(xne_cf - xne_cd)),
        np.max(np.abs(xopt_cf - xopt_cd)),
        abs(Bne_cf - Bne_cd),
        abs(Sne),                       # should be ~0
        Sopt))
    assert np.max(np.abs(xne_cf - xne_cd)) < 1e-9, \
        f"n={n}: closed-form Nash disagrees with Gauss-Seidel Nash"
    assert np.max(np.abs(xopt_cf - xopt_cd)) < 1e-6, \
        f"n={n}: closed-form OPT disagrees with L-BFGS-B OPT"
    assert abs(Bne_cf - Bne_cd) < 1e-9, f"n={n}: B closed form disagrees with code B"
    assert abs(Sne) < 1e-9, f"n={n}: S(Nash) should be 0, got {Sne:.2e}"

# gradient check at a non-symmetric point, several alphas: the code's gradient
# vs CENTRAL FINITE DIFFERENCES of F_alpha (independent of the closed formula).
print("\n=== gradient: code vs central finite differences (n=20, seed0) ===")
omega, gamma = draw_coeffs(20, 0)
x = opt(omega, gamma) * 0.7 + nash(omega, gamma) * 0.3   # arbitrary interior pt
h = 1e-6
maxerr = 0.0
for al in [1.0, 1.3, 2.0, 3.0, 1e3]:
    for i in [0, 5, 10, 19]:
        xp = x.copy(); xp[i] += h
        xm = x.copy(); xm[i] -= h
        fd = (F_alpha(xp, omega, gamma, al) - F_alpha(xm, omega, gamma, al)) / (2.0 * h)
        gc = grad_F_alpha_i(x, i, omega, gamma, al)
        maxerr = max(maxerr, abs(fd - gc) / max(1.0, abs(gc)))
print("max |FD - grad_code| / max(1,|grad|) over alphas/players: %.2e" % maxerr)
assert maxerr < 1e-5, "code gradient disagrees with finite differences"

# alpha_min = inf mechanism: at Nash, best coordinate move at huge alpha
print("\n=== alpha_min=inf mechanism (n=10,20,100 seed0) ===")
for n in [10, 20, 100]:
    omega, gamma = draw_coeffs(n, 0)
    xne = nash(omega, gamma)
    am = alpha_min(omega, gamma)
    al = 1e6
    SW0, B0, S0 = sw(xne, omega, gamma), B(xne, omega, gamma), S(xne, omega, gamma)
    F0 = F_alpha(xne, omega, gamma, al)
    best_dF, best_i, best_xi = -np.inf, -1, None
    best_dSW = best_dS = None
    for i in range(n):
        xi_star = coord_argmax_F(xne, i, omega, gamma, al)
        xn = xne.copy(); xn[i] = xi_star
        dF = F_alpha(xn, omega, gamma, al) - F0
        if dF > best_dF:
            best_dF, best_i, best_xi = dF, i, xi_star
            best_dSW = sw(xn, omega, gamma) - SW0
            best_dS = S(xn, omega, gamma) - S0
    print("n=%3d  alpha_min=%g  best move at a=1e6: i=%d  x_i %.4f->%.4f (d=%+.2e)  "
          "dF=%.3e  dSW=%.3e  dS=%.3e  dSW/dS=%.4g"
          % (n, am, best_i, xne[best_i], best_xi, best_xi - xne[best_i],
             best_dF, best_dSW, best_dS,
             (best_dSW / best_dS if abs(best_dS) > 0 else float('inf'))))
    assert am == np.inf, f"n={n}: alpha_min should be inf in this DR game"
    assert best_dF > 1e-8, \
        f"n={n}: at alpha=1e6 the best Nash coordinate move should still improve F_alpha"

# n-collapse: SW(NE)/OPT medians over 5 seeds (paper table: 0.55 / 0.41 / 0.21)
print("\n=== n-collapse SW(NE)/OPT (medians over 5 seeds) ===")
paper_median = {10: 0.55, 20: 0.41, 100: 0.21}
for n in [10, 20, 100]:
    rs = []
    for s in range(5):
        omega, gamma = draw_coeffs(n, s)
        xne, xopt = nash(omega, gamma), opt(omega, gamma)
        rs.append(sw(xne, omega, gamma) / sw(xopt, omega, gamma))
    med = statistics.median(rs)
    print("n=%3d  median SW(NE)/OPT = %.3f  (X_NE median=%.2f, X_OPT median=%.2f)" % (
        n, med,
        statistics.median([np.sum(nash(*draw_coeffs(n, s))) for s in range(5)]),
        statistics.median([np.sum(opt(*draw_coeffs(n, s))) for s in range(5)])))
    assert abs(med - paper_median[n]) < 0.005, \
        f"n={n}: median SW(NE)/OPT {med:.4f} does not match the paper's {paper_median[n]}"

print("\nALL CHECKS PASSED")
sys.exit(0)
