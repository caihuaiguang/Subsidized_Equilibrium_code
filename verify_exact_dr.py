#!/usr/bin/env python3
"""Numerically verify the demand-response appendix claims (2026-10-01 external derivations).

DR game: (i) WSE is unique and globally optimal -- an INDEPENDENT global
maximizer (L-BFGS-B on -F_alpha; F_alpha is C1 and jointly strictly concave)
agrees across four starts, and the paper's BlockAscent (eps=1e-7, Nash start)
lands on the same profile; no fine-grid unilateral perturbation improves;
F_alpha(WSE) dominates random profiles; (ii) F_alpha(WSE) >= SW(NE) and
SW(WSE) >= SW(NE) on heterogeneous instances; homogeneous case (extra, beyond the paper): (iii)
closed forms
q_alpha, exact ratios SW(WSE)/OPT = 1-d^2 (t/(1+t))^2,
F_a(WSE)/OPT = 1-d^2 t/(1+t), SW(NE)/OPT = 1-d^2; (iv) large-n collapse of
SW(WSE)/OPT at fixed alpha.

Ends with ALL CHECKS PASSED and exit 0 iff every assertion holds.
"""
import sys
import numpy as np
from scipy.optimize import minimize as _sp_minimize
from run_dr_scaling import (sw, B, S, F_alpha, grad_F_alpha_i, nash, opt,
                            block_ascent, coord_argmax_F, A_PAR, B_PAR, _set)

rng = np.random.default_rng(7)


def lbfgsb_max_F(omega, gamma, al, x0, a=A_PAR, b=B_PAR):
    """Independent global maximizer of F_alpha (strictly concave C1 => global)."""
    n = len(omega)

    def negF(x):
        return -F_alpha(x, omega, gamma, al, a, b)

    def gnegF(x):
        return np.array([-grad_F_alpha_i(x, i, omega, gamma, al, a, b)
                         for i in range(n)])

    r = _sp_minimize(negF, np.asarray(x0, float), jac=gnegF,
                     bounds=[(0.0, None)] * n, method='L-BFGS-B',
                     options={'maxiter': 5000, 'ftol': 1e-16, 'gtol': 1e-13})
    return r.x


# ----------------------------------------------------------------------
print("=== F.5: DR uniqueness / global optimality (heterogeneous) ===")
for n, seeds in [(10, range(3)), (20, range(2))]:
    for sd in seeds:
        for al in [1.1, 2.0]:
            om = rng.uniform(8, 12, n); ga = rng.uniform(0.5, 1.5, n)
            xne = nash(om, ga)
            starts = [xne, opt(om, ga), np.zeros(n), rng.uniform(0, 1, n)]
            outs = [lbfgsb_max_F(om, ga, al, x0) for x0 in starts]
            for k in range(1, len(outs)):
                dmax = np.max(np.abs(outs[k] - outs[0]))
                assert dmax < 1e-5, \
                    f"n={n} sd={sd} al={al}: starts disagree ({dmax:.2e})"
            x_star = outs[0]
            F_star = F_alpha(x_star, om, ga, al)
            # BlockAscent (the paper's algorithm, default eps=1e-7) returns an
            # eps-WSE. Termination property: every coordinate's max improvement
            # at x_wse is <= eps, so their sum is <= n*eps. The rigorous global
            # value certificate uses strong concavity: -Hess(F) >= alpha*min(gamma)*I
            # (since B is convex), hence F* - F(x_wse) <= ||grad F(x_wse)||^2/(2*alpha*min(gamma)).
            x_wse, steps, conv = block_ascent(om, ga, xne, al)
            assert conv, f"n={n} sd={sd} al={al}: BlockAscent no convergence"
            dmax = np.max(np.abs(x_wse - x_star))
            F_ba = F_alpha(x_wse, om, ga, al)
            cert = 0.0
            for i in range(n):
                xs = coord_argmax_F(x_wse, i, om, ga, al)
                cert += F_alpha(_set(x_wse, i, xs), om, ga, al) - F_ba
            assert cert <= n * 1e-7 + 1e-12, \
                f"n={n} sd={sd} al={al}: termination certificate sum {cert:.2e} > n*eps"
            gvec = np.array([grad_F_alpha_i(x_wse, i, om, ga, al) for i in range(n)])
            mu = al * float(np.min(ga))
            grad_bound = float(gvec @ gvec) / (2 * mu)
            gap = F_star - F_ba
            assert -1e-9 <= gap <= grad_bound + 5e-6, \
                f"n={n} sd={sd} al={al}: gap {gap:.2e} > grad certificate {grad_bound:.2e}"
            assert dmax < 2e-3, \
                f"n={n} sd={sd} al={al}: BlockAscent far from global max ({dmax:.2e})"
            # coordinate optimality: no fine-grid unilateral perturbation improves
            # (F is strictly concave in each coordinate, so this is the eps-WSE test)
            worst = 0.0
            for i in range(n):
                sc = max(x_star[i], 1e-3)
                for dl in np.linspace(-3e-3, 3e-3, 15) * sc:
                    if x_star[i] + dl < 0:
                        continue
                    xq = x_star.copy(); xq[i] += dl
                    dF = F_alpha(xq, om, ga, al) - F_star
                    worst = max(worst, dF)
            assert worst < 1e-8, f"n={n} sd={sd} al={al}: perturbation improves by {worst:.2e}"
            # global: dominates random profiles
            hi = max(x_star.max(), xne.max(), 1.0)
            for _ in range(300):
                xr = rng.uniform(0, 2 * hi, n)
                assert F_alpha(xr, om, ga, al) <= F_star + 1e-6, \
                    f"n={n} sd={sd} al={al}: random profile beats WSE"
            # chain corollaries
            assert F_star >= sw(xne, om, ga) - 1e-6, "F_alpha(WSE) < SW(NE)"
            assert sw(x_star, om, ga) >= sw(xne, om, ga) - 1e-6, "SW(WSE) < SW(NE)"
            print(f"  n={n} sd={sd} a={al}: unique (4 L-BFGS-B starts agree), "
                  f"cert={cert:.1e}<=n*eps, gap={gap:.1e}<=grad-bound={grad_bound:.1e} "
                  f"(d={dmax:.1e}, {steps} steps), "
                  f"F(WSE)={F_star:.4f} >= SW(NE)={sw(xne, om, ga):.4f}, "
                  f"perturb max {worst:.1e}")

# ----------------------------------------------------------------------
print("\n=== extra: homogeneous-instance closed forms and exact ratios ===")
def hom_case(v, g, k, n, al):
    d = g + 2 * k; A = g + 2 * k * n; H = g + k * (n + 1)
    q_ne = v / H; q_opt = v / A
    qa = v * (d + (al - 1) * H) / (d * A + (al - 1) * H ** 2)
    delta = (A - H) / H; theta = (al - 1) * H ** 2 / (d * A)
    r_se = 1 - delta ** 2 * (theta / (1 + theta)) ** 2   # SW(WSE)/OPT
    r_f = 1 - delta ** 2 * theta / (1 + theta)           # F_a(WSE)/OPT
    r_ne = 1 - delta ** 2                                # SW(NE)/OPT
    return d, A, H, q_ne, q_opt, qa, r_se, r_f, r_ne

cases = 0
ba_cases = 0
for v in [6.0, 10.0, 14.0]:
    for g in [0.5, 1.0, 1.5]:
        for k in [0.5, 1.0, 2.0]:
            for n in [2, 5, 10, 50]:
                for al in [1.0, 1.3, 2.0, 10.0]:
                    d, A, H, q_ne, q_opt, qa, r_se, r_f, r_ne = hom_case(v, g, k, n, al)
                    assert q_opt - 1e-12 <= qa <= q_ne + 1e-12, "q_alpha not in [q_OPT,q_NE]"
                    # build the homogeneous game (omega = v + lambda, lambda=B_PAR=1)
                    om = np.full(n, v + B_PAR); ga = np.full(n, g)
                    a_par = k
                    x_sym = np.full(n, qa)
                    SW_se = sw(x_sym, om, ga, a_par); SW_ne = sw(np.full(n, q_ne), om, ga, a_par)
                    SW_opt = sw(np.full(n, q_opt), om, ga, a_par)
                    F_se = F_alpha(x_sym, om, ga, al, a_par)
                    # exact ratios
                    assert abs(SW_se / SW_opt - r_se) < 1e-9, f"SW ratio {SW_se/SW_opt:.10f} vs {r_se:.10f}"
                    assert abs(F_se / SW_opt - r_f) < 1e-9, f"F ratio {F_se/SW_opt:.10f} vs {r_f:.10f}"
                    assert abs(SW_ne / SW_opt - r_ne) < 1e-9, f"NE ratio {SW_ne/SW_opt:.10f} vs {r_ne:.10f}"
                    # S closed form n(v-Hq)^2/(2d)
                    s_cf = n * (v - H * qa) ** 2 / (2 * d)
                    assert abs(S(x_sym, om, ga, a_par) - s_cf) < 1e-8, "S closed form"
                    # chain
                    assert SW_ne <= F_se + 1e-9 <= SW_se + 1e-9 <= SW_opt + 1e-9, "chain broken"
                    # q_alpha is the symmetric argmax (golden section on F(q*1))
                    lo, hi = 0.0, 2 * q_ne
                    for _ in range(100):
                        m1 = lo + (hi - lo) * 0.381966; m2 = hi - (hi - lo) * 0.381966
                        if F_alpha(np.full(n, m1), om, ga, al, a_par) < F_alpha(np.full(n, m2), om, ga, al, a_par):
                            lo = m1
                        else:
                            hi = m2
                    assert abs((lo + hi) / 2 - qa) < 1e-6, "q_alpha not symmetric argmax"
                    # BlockAscent agreement on a representative subset
                    if v == 10.0 and g in (0.5, 1.5) and k in (0.5, 2.0) \
                            and n in (2, 10, 50) and al in (1.3, 2.0):
                        x_wse, steps, conv = block_ascent(om, ga, nash(om, ga, a_par), al, a=a_par)
                        assert conv
                        # per-coordinate eps slack allows O(sqrt(eps)) profile
                        # spread across coords; the strong-concavity value
                        # certificate (exact closed-form max) and the mean are
                        # the primary checks. mu = alpha*gamma (homogeneous).
                        gap_h = F_se - F_alpha(x_wse, om, ga, al, a_par)
                        gvec = np.array([grad_F_alpha_i(x_wse, i, om, ga, al, a_par)
                                         for i in range(n)])
                        grad_bound = float(gvec @ gvec) / (2 * al * g)
                        assert -1e-9 <= gap_h <= grad_bound + 5e-6, \
                            f"v={v} g={g} k={k} n={n} al={al}: gap={gap_h:.2e} > grad certificate {grad_bound:.2e}"
                        assert abs(np.mean(x_wse) - qa) < 2e-3, \
                            f"v={v} g={g} k={k} n={n} al={al}: BA mean {np.mean(x_wse):.8f} vs qa {qa:.8f}"
                        ba_cases += 1
                    cases += 1
print(f"  {cases} homogeneous cases: all closed forms, ratios, S form, chain, "
      f"argmax OK; BlockAscent agreement on {ba_cases} representative cases")

# ----------------------------------------------------------------------
print("\n=== extra: homogeneous large-n collapse (v=10,g=1,k=1,alpha=2) ===")
for n in [10, 100, 1000, 10000, 100000]:
    d, A, H, q_ne, q_opt, qa, r_se, r_f, r_ne = hom_case(10.0, 1.0, 1.0, n, 2.0)
    print(f"  n={n:6d}: SW(WSE)/OPT={r_se:.6f}  F(WSE)/OPT={r_f:.6f}  SW(NE)/OPT={r_ne:.6f}")
assert hom_case(10., 1., 1., 10**7, 2.0)[6] < 1e-4, "ratio should -> 0"

print("\nALL CHECKS PASSED")
sys.exit(0)
