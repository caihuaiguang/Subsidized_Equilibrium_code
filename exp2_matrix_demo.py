#!/usr/bin/env python3
"""Experiment 2 reproducer: BlockAscent trajectory on a 2-player 3x3 matrix.

Reproduces the paper's `tab:demo3_traj` (Section "Experiment 2: BlockAscent
and the coordinate LP"): BlockAscent (Algorithm 1) climbs F_alpha from the Nash
equilibrium (b,a) to a *mixed* SE, passing through pure intermediate profiles.
The coordinate LP (eq:lp) is what reaches the mixed SE -- a pure (vertex-check)
update would carry on to (c,c) and stall there with F=23, missing the mixed SE.
This script verifies the trajectory and the final mixed SE against the paper's
closed-form values.

Payoff matrix (rows = P1 actions {a,b,c}, cols = P2 actions {a,b,c},
cell = (u1, u2)):
    (a,a)=(5,14)  (a,b)=(7,13)  (a,c)=(15,10)
    (b,a)=(7, 3)  (b,b)=(10,1)  (b,c)=(5, 0)
    (c,a)=(1, 2)  (c,b)=(12,0)  (c,c)=(12,14)

Conventions: paper alpha throughout, F_alpha = SW - (alpha-1)*S. Paper alpha = 2,
so F_2 = SW - S  (= 2*SW - B). Unique pure Nash = (b,a), W=10, S=0.
Social optimum = (c,c), W=26 (not Nash: P1 wants a, 15>12).

Expected BlockAscent trajectory (paper tab:demo3_traj):
    step 0  (b,a)            W=10    S=0     F=10    [Nash]
    step 1  (a,a)            W=19    S=2     F=17    [pure, P1 moved]
    step 2  (a,c)            W=25    S=4     F=21    [pure, P2 moved]
    step 3  (3/4,0,1/4 ; c)  W=25.25 S=0.75  F=24.5  [mixed SE, P1 LP]

Uniform start (paper tab:demo3_unif) reaches the same mixed SE in the same
three steps, merging with the Nash trajectory at (a,c):
    step 0  (unif,unif)      W=14.56 (131/9)  S=2.44 (22/9)  F=12.11 (109/9)
    step 1  (a,unif)         W=21.33 (64/3)   S=1.67 (5/3)   F=19.67 (59/3)
    step 2  (a,c)            = Nash trajectory step 2
    step 3  (3/4,0,1/4 ; c)  = Nash trajectory step 3
Recovery = (F(SE) - F(Nash)) / (F(OPT) - F(Nash)) = (24.5-10)/(23-10) = 14.5/13...
  note F(OPT=(c,c)) = W - S = 26 - (B-W); B at (c,c) = BR1+BR2 = 15+14 = 29, S=3,
  F=26-3=23. So recovery vs F: (24.5-10)/(23-10) = 14.5/13 ~ 1.12 (>100% because
  F(OPT) < F(SE): OPT is not F_alpha-max). The paper reports SW recovery 95.3%:
  (25.25-10)/(26-10) = 15.25/16 = 0.953.

Also verifies the pure-strategy restriction (paper Appendix I: vertex-check
BlockAscent halts at (c,c), the unique pure SE, from all nine pure starts;
(c,c) is a full SE iff alpha <= 4/3) and the mixed-recommendation arithmetic
(paper Appendix J: kink premium, ex-post budget, drift cost).

Run:  python3 exp2_matrix_demo.py   (from this code/ directory)
"""
import os
import sys
import numpy as np

# Make `algorithms` importable whether run from this code/ dir or its parent.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from algorithms.block_ascent import block_ascent  # paper's Algorithm 1
from algorithms.core import F_alpha, social_welfare, S, best_response_payoff

# ── Game ───────────────────────────────────────────────────────────────────
# u[a1, a2, player]; player 0 = P1, player 1 = P2.
U = np.array([
    [[5, 14], [7, 13], [15, 10]],   # P1 plays a
    [[7,  3], [10, 1], [5,   0]],   # P1 plays b
    [[1,  2], [12, 0], [12, 14]],   # P1 plays c
], dtype=float)

PAPER_ALPHA = 2.0                     # F_2 = SW - (2-1)*S = SW - S

ACTIONS = ['a', 'b', 'c']


def fmt_sigma(s):
    """Format a mixed strategy as e.g. '(3/4, 0, 1/4)' or '(b)' for pure."""
    s = np.asarray(s)
    # Pure?
    nz = [i for i, v in enumerate(s) if v > 1e-9]
    if len(nz) == 1:
        return f"({ACTIONS[nz[0]]})"
    parts = []
    for i, v in enumerate(s):
        if abs(v - round(v)) < 1e-9:
            parts.append(str(int(round(v))))
        else:
            # try a few small denominators for clean fractions
            for d in (2, 3, 4, 5, 8, 16):
                n_ = v * d
                if abs(n_ - round(n_)) < 1e-6:
                    parts.append(f"{int(round(n_))}/{d}")
                    break
            else:
                parts.append(f"{v:.3f}")
    return "(" + ", ".join(parts) + ")"


def main():
    # Nash equilibrium (b, a) = (P1 action 1, P2 action 0).
    sigma_nash = [np.array([0., 1., 0.]), np.array([1., 0., 0.])]

    # Sanity: confirm (b,a) is a Nash equilibrium (S = 0).
    s_nash = S(U, sigma_nash)
    assert abs(s_nash) < 1e-10, f"(b,a) is not Nash: S={s_nash}"
    # Confirm P1's best response to P2=a is b (7 > 5 > 1) and P2's to P1=b is a.
    assert best_response_payoff(U, sigma_nash, 0) == 7.0
    assert best_response_payoff(U, sigma_nash, 1) == 3.0

    # Social optimum (c,c): W=26, not Nash (P1 wants a).
    sigma_opt = [np.array([0., 0., 1.]), np.array([0., 0., 1.])]
    w_opt = social_welfare(U, sigma_opt)
    assert abs(w_opt - 26.0) < 1e-9, f"OPT W != 26: {w_opt}"

    # Run BlockAscent from Nash, recording the trajectory.
    sigma, info = block_ascent(U, PAPER_ALPHA, sigma_nash,
                         eps=1e-8, record_history=True)

    # ── Print trajectory ────────────────────────────────────────────────────
    print("=" * 72)
    print(f"Experiment 2: BlockAscent on 2x3x3 matrix  "
          f"(alpha={PAPER_ALPHA}, F_2 = SW - S)")
    print("=" * 72)
    print(f"{'step':>4}  {'mover':>5}  {'W':>7}  {'S':>6}  {'F':>7}  note")
    print("-" * 60)

    # step 0 = Nash init
    w0 = social_welfare(U, sigma_nash)
    s0 = S(U, sigma_nash)
    f0 = F_alpha(U, sigma_nash, PAPER_ALPHA)
    print(f"{'0':>4}  {'init':>5}  {w0:7.2f}  {s0:6.2f}  {f0:7.2f}  "
          f"Nash = {fmt_sigma(sigma_nash[0])} ; {fmt_sigma(sigma_nash[1])}")

    hist = info['history'] or []
    for h in hist:
        print(f"{h['step']:>4}  {'P'+str(h['player']+1):>5}  "
              f"{h['W']:7.2f}  {h['S']:6.2f}  {h['F']:7.2f}")

    print("-" * 72)
    w_se = social_welfare(U, sigma)
    s_se = S(U, sigma)
    f_se = F_alpha(U, sigma, PAPER_ALPHA)
    print(f"SE     final     {fmt_sigma(sigma[0])+' ; '+fmt_sigma(sigma[1]):>22}  "
          f"{w_se:7.2f}  {s_se:6.2f}  {f_se:7.2f}  [mixed SE]")
    f_opt = F_alpha(U, sigma_opt, PAPER_ALPHA)
    print(f"OPT    (c,c)    {'(c) ; (c)':>22}  {w_opt:7.2f}  "
          f"{S(U, sigma_opt):6.2f}  {f_opt:7.2f}")
    print(f"\nsteps={info['steps']}  converged={info['converged']}  "
          f"iterations={info['iterations']}")

    # ── Verify against paper's closed-form values ───────────────────────────
    print("\n" + "=" * 72)
    print("VERIFICATION vs paper tab:demo3_traj")
    print("=" * 72)
    checks = [
        ("Nash W=10",            abs(w0 - 10.0) < 1e-9),
        ("Nash S=0",             abs(s0) < 1e-9),
        ("Nash F=10",            abs(f0 - 10.0) < 1e-9),
        ("SE W=25.25",           abs(w_se - 25.25) < 1e-6),
        ("SE S=0.75",            abs(s_se - 0.75) < 1e-6),
        ("SE F=24.5",            abs(f_se - 24.5) < 1e-6),
        ("SE P1 mixed (3/4,0,1/4)",
         abs(sigma[0][0] - 0.75) < 1e-6 and abs(sigma[0][1]) < 1e-6
         and abs(sigma[0][2] - 0.25) < 1e-6),
        ("SE P2 = c (pure)",     abs(sigma[1][2] - 1.0) < 1e-9),
        ("OPT F=23 (not F-max)", abs(f_opt - 23.0) < 1e-6),
        ("F(SE) > F(OPT)",       f_se > f_opt),     # BA climbs F, stops at SE not OPT
        ("SW recovery 95.3%",
         abs((w_se - w0) / (w_opt - w0) - 0.953) < 1e-3),
        ("3 accepted steps",     info['steps'] == 3),
        ("converged",            info['converged']),
    ]
    # ── Uniform start (paper tab:demo3_unif) ───────────────────────────────
    print("\n" + "=" * 72)
    print("UNIFORM START (paper tab:demo3_unif)")
    print("=" * 72)
    unif = [np.full(3, 1.0 / 3), np.full(3, 1.0 / 3)]
    w_u, s_u, f_u = social_welfare(U, unif), S(U, unif), F_alpha(U, unif, PAPER_ALPHA)
    print(f"{'0':>4}  {'init':>5}  {w_u:7.2f}  {s_u:6.2f}  {f_u:7.2f}  uniform")
    sig_u, info_u = block_ascent(U, PAPER_ALPHA, unif, eps=1e-8, record_history=True)
    for h in info_u['history']:
        print(f"{h['step']:>4}  {'P'+str(h['player']+1):>5}  "
              f"{h['W']:7.2f}  {h['S']:6.2f}  {h['F']:7.2f}")
    checks += [
        ("uniform W=131/9",        abs(w_u - 131 / 9) < 1e-9),
        ("uniform S=22/9",         abs(s_u - 22 / 9) < 1e-9),
        ("uniform F=109/9",        abs(f_u - 109 / 9) < 1e-9),
        ("uniform step1 (a,unif): W=64/3 S=5/3 F=59/3",
         abs(info_u['history'][0]['W'] - 64 / 3) < 1e-9
         and abs(info_u['history'][0]['S'] - 5 / 3) < 1e-9
         and abs(info_u['history'][0]['F'] - 59 / 3) < 1e-9),
        ("uniform merges at (a,c) step2",
         abs(info_u['history'][1]['W'] - 25.0) < 1e-9
         and abs(info_u['history'][1]['S'] - 4.0) < 1e-9),
        ("uniform 3 accepted steps", info_u['steps'] == 3),
        ("uniform same mixed SE as Nash start",
         np.allclose(sig_u[0], sigma[0]) and np.allclose(sig_u[1], sigma[1])),
        ("uniform monotone F",
         all(info_u['history'][i]['F'] < info_u['history'][i + 1]['F']
             for i in range(len(info_u['history']) - 1))),
    ]

    # ── Pure-strategy restriction (paper Appendix I) ───────────────────────
    print("\n" + "=" * 72)
    print("PURE-STRATEGY RESTRICTION (paper App. I: vertex-check BlockAscent)")
    print("=" * 72)

    def pure_block_ascent(start, alpha):
        """Vertex check: each step moves one player to the best pure action."""
        x = [np.eye(3)[int(np.argmax(s))] for s in start]
        steps = 0
        while True:
            base = F_alpha(U, x, alpha)
            moved = False
            for i in range(2):
                best_a, best_f = None, base
                for ai in range(3):
                    y = [x[0].copy(), x[1].copy()]
                    y[i] = np.eye(3)[ai]
                    f = F_alpha(U, y, alpha)
                    if f > best_f + 1e-12:
                        best_f, best_a = f, ai
                if best_a is not None:
                    x[i] = np.eye(3)[best_a]
                    steps += 1
                    moved = True
                    break
            if not moved:
                return x, steps

    # 9-start sweep: every pure start halts at (c,c) with F=23
    halt_prof, halt_f = set(), None
    for a1 in range(3):
        for a2 in range(3):
            x, _ = pure_block_ascent([np.eye(3)[a1], np.eye(3)[a2]], PAPER_ALPHA)
            halt_prof.add((int(np.argmax(x[0])), int(np.argmax(x[1]))))
            halt_f = F_alpha(U, x, PAPER_ALPHA)
    print(f"pure BA from all 9 pure starts halts at: {sorted(halt_prof)}, F={halt_f:.1f}")

    # (c,c) is the unique profile with no improving *pure* deviation (pure SE),
    # yet at alpha=2 it is not an SE: the mixed deviation (x1*, c) beats it.
    x_cc = [np.eye(3)[2], np.eye(3)[2]]
    pure_se = []
    for a1 in range(3):
        for a2 in range(3):
            base = F_alpha(U, [np.eye(3)[a1], np.eye(3)[a2]], PAPER_ALPHA)
            improves = False
            for p in range(2):
                for ai in range(3):
                    if ai == (a1, a2)[p]:
                        continue
                    y = [np.eye(3)[a1], np.eye(3)[a2]]
                    y[p] = np.eye(3)[ai]
                    if F_alpha(U, y, PAPER_ALPHA) > base + 1e-12:
                        improves = True
            if not improves:
                pure_se.append((a1, a2))
    print(f"pure SEs (no improving pure deviation): {pure_se}")

    # alpha boundary: (c,c) in SE_alpha iff alpha <= 4/3
    def is_se(x0, alpha):
        _, info = block_ascent(U, alpha, [s.copy() for s in x0], eps=1e-8)
        return info['steps'] == 0

    grid = [(a, is_se(x_cc, a)) for a in (1.0, 1.3, 4/3, 1.35, 1.5, 2.0)]
    print("(c,c) SE status: " + ", ".join(f"a={a:.3f}:{s}" for a, s in grid))

    # ── Mixed-recommendation arithmetic (paper Appendix J) ─────────────────
    print("\n" + "=" * 72)
    print("MIXED RECOMMENDATION ARITHMETIC (paper App. J)")
    print("=" * 72)
    x_se = [np.array([0.75, 0.0, 0.25]), np.eye(3)[2]]
    g2 = best_response_payoff(U, x_se, 1) - (0.75 * 10 + 0.25 * 14)
    x_drift = [np.eye(3)[0], np.eye(3)[2]]  # player 1 drifts to pure a
    print(f"P2 deviation gain at SE (kink): {g2:.3f}  -> t_2 = prem only")
    print(f"ex-post budget: 0.75*0 + 0.25*3 = {0.75*0 + 0.25*3:.2f} (== ex-ante core 0.75)")
    print(f"drift (a,c): S={S(U, x_drift):.2f}, F={F_alpha(U, x_drift, PAPER_ALPHA):.1f}")

    checks += [
        ("pure BA halts at (c,c) from all 9 starts",
         halt_prof == {(2, 2)} and abs(halt_f - 23.0) < 1e-9),
        ("(c,c) is the unique pure SE", pure_se == [(2, 2)]),
        ("(c,c) not a full SE at alpha=2 (vertex gap 1.5)",
         not is_se(x_cc, PAPER_ALPHA)),
        ("(c,c) SE iff alpha <= 4/3",
         all(s == (a <= 4/3 + 1e-9) for a, s in grid)),
        ("P2 kink: deviation gain exactly 0", abs(g2) < 1e-12),
        ("ex-post budget = ex-ante core (0.75)",
         abs((0.75 * 0 + 0.25 * 3) - 0.75) < 1e-12),
        ("drift to (a,c): S=4, F=21",
         abs(S(U, x_drift) - 4.0) < 1e-9
         and abs(F_alpha(U, x_drift, PAPER_ALPHA) - 21.0) < 1e-9),
    ]

    allok = True
    for label, ok in checks:
        print(f"  [{'OK' if ok else 'FAIL'}]  {label}")
        allok = allok and ok
    print("-" * 72)
    print("ALL CHECKS PASSED" if allok else "SOME CHECKS FAILED")
    return 0 if allok else 1


if __name__ == '__main__':
    sys.exit(main())
