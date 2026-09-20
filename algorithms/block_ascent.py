"""
BlockAscent (block-coordinate ascent on F_alpha) for the Subsidized-Equilibrium
problem -- the paper's Algorithm 1.

This module implements BlockAscent, which maximises the objective

    F_alpha(sigma) = SW(sigma) - (alpha - 1) * S(sigma)        (paper convention)

over mixed strategy profiles by iteratively solving a linear program (LP)
for one player at a time (the coordinate LP) while holding the others fixed,
accepting an update only when it strictly improves F_alpha. F_alpha serves as
a Lyapunov function (strictly increasing on every accepted step), which
guarantees termination at an eps-subsidized equilibrium (Theorem thm:conv).
``alpha`` is the paper's marginal cost of public funds (alpha >= 1): alpha = 1
is the welfare optimum, alpha -> inf recovers Nash.

Key functions
-------------
  solve_coordinate_lp : solve the coordinate LP for a single player update.
  block_ascent        : run the full BlockAscent loop until convergence or max_iter.

The coordinate LP is derived by linearising F_alpha in sigma_i (the updating
player's strategy) and introducing auxiliary variables v_j to upper-bound each
opponent j's best-response payoff.  See ``solve_coordinate_lp`` for details.
"""

import numpy as np
from scipy.optimize import linprog

from .core import compute_lp_coefficients, F_alpha, social_welfare, S


# ── Single coordinate LP ────────────────────────────────────────────────────

def solve_coordinate_lp(u, sigma, i, alpha, return_status=False):
    """
    Solve the coordinate LP for player i, maximising F_alpha over sigma_i.

    The LP optimises over sigma_i (a probability distribution over player i's
    m_i actions) and auxiliary variables v_j for each opponent j.  The v_j
    variables upper-bound opponent j's best-response payoff, linearising the
    otherwise non-linear term (alpha - 1) * S in F_alpha.

    Primal problem (the paper's eq:lp, maximisation form):

        max   alpha * sum_{a_i} c_i(a_i) * sigma_i(a_i)
              - (alpha - 1) * k_i
              - sum_{j != i} (alpha - 1) * v_j

        s.t.  v_j >= sum_{a_i} sigma_i(a_i) * d_{ij}(a_i, a_j)   for all j != i, a_j
              sum_{a_i} sigma_i(a_i) = 1
              sigma_i(a_i) >= 0                                    for all a_i
              v_j in R                                             for all j != i

    where c_i, k_i, d_{ij} are the LP coefficients from
    ``compute_lp_coefficients``.  The constant -(alpha - 1) * k_i does not
    affect the argmax and is dropped from the LP built below.  At the optimum
    every v_j is tight (v_j = BR_j), so the LP objective equals F_alpha up to
    that constant: the returned sigma_i is the exact global coordinate
    maximiser of F_alpha (F_alpha is block-concave; paper Lemma lem:block).

    Args:
        u     : np.ndarray of shape (m_1, ..., m_n, n) — the payoff tensor.
        sigma : list of np.ndarray — current mixed strategy profile.
        i     : int — index of the player being updated.
        alpha : float — cost-of-public-funds parameter, paper convention
                (>= 1; values below 1 are outside the model and raise
                ValueError).
        return_status : bool, optional (default False) — if True, also return
                a success flag (see Returns).

    Returns:
        np.ndarray of shape (m_i,) : the optimal mixed strategy for player i.
            Falls back to the current strategy sigma[i] if the LP fails.
        (sig, ok) : the strategy plus a bool, when return_status=True.  ok is
            False whenever the fallback was taken (solver failure or a
            degenerate all-zero solution); counting these lets a caller tell
            a genuine convergence certificate from a solver breakdown.
    """
    if alpha < 1.0:
        raise ValueError(
            f"alpha must be >= 1 (paper convention: F_alpha = SW - (alpha-1)*S "
            f"is the model only for alpha >= 1); got alpha={alpha}")

    c_i, k_i, d = compute_lp_coefficients(u, sigma, i)
    n = len(sigma)
    m = [len(s) for s in sigma]
    m_i = m[i]

    # Opponents of player i, in the order their v_j variables are appended.
    other_players = [j for j in range(n) if j != i]

    # Decision variable layout: [sigma_i(0), ..., sigma_i(m_i-1), v_{j0}, v_{j1}, ...]
    n_vars = m_i + len(other_players)

    # ── Objective vector (linprog minimises, so negate the maximisation objective) ──
    # Maximising F_alpha = alpha * (c_i . sigma_i) - (alpha - 1) * k_i
    #                    - sum_{j != i} (alpha - 1) * v_j   (paper convention;
    #                    the constant k_i term is dropped, see docstring).
    obj = np.zeros(n_vars)
    # Welfare term: -alpha * c_i(a_i) for each action a_i.
    obj[:m_i] = -alpha * c_i
    # Penalty term: +(alpha - 1) for each auxiliary variable v_j
    # (minimising = penalising; pushes v_j down onto BR_j).
    for idx, j in enumerate(other_players):
        obj[m_i + idx] = alpha - 1.0

    # ── Inequality constraints: v_j >= sum_{a_i} sigma_i(a_i)*d_ij(a_i,a_j) ──
    # Rearranged for linprog's A_ub @ x <= b_ub form:
    #   sum_{a_i} d_ij(a_i,a_j)*sigma_i(a_i) - v_j <= 0   for each j, a_j
    A_ub_rows = []
    b_ub_rows = []
    for idx, j in enumerate(other_players):
        m_j = m[j]
        for a_j in range(m_j):
            row = np.zeros(n_vars)
            row[:m_i] = d[j][:, a_j]   # coefficients on sigma_i variables
            row[m_i + idx] = -1.0       # coefficient on v_j (moves to LHS)
            A_ub_rows.append(row)
            b_ub_rows.append(0.0)

    # Handle the edge case of a single-player game (no inequality constraints).
    A_ub = np.array(A_ub_rows) if A_ub_rows else np.zeros((0, n_vars))
    b_ub = np.array(b_ub_rows) if b_ub_rows else np.zeros(0)

    # ── Equality constraint: sigma_i sums to 1 ──
    A_eq = np.zeros((1, n_vars))
    A_eq[0, :m_i] = 1.0
    b_eq = np.array([1.0])

    # ── Variable bounds: sigma_i >= 0; v_j unrestricted ──
    bounds = [(0, None)] * m_i + [(None, None)] * len(other_players)

    res = linprog(obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method='highs')

    ok = bool(res.success)
    if ok:
        # Clip numerical noise to non-negative and renormalise to a valid
        # distribution (the division is guarded against a degenerate
        # all-zero solver return, which would otherwise poison every later
        # computation with NaNs).
        sig_opt = np.clip(res.x[:m_i], 0, None)
        total = sig_opt.sum()
        if total > 0.0:
            sig_opt /= total
            return (sig_opt, True) if return_status else sig_opt
        ok = False

    # LP failed (numerical issues, or a degenerate solution): keep the
    # current strategy and report the failure.
    sig = sigma[i].copy()
    return (sig, ok) if return_status else sig


# ── BlockAscent main loop ────────────────────────────────────────────────────

def block_ascent(u, alpha, sigma0, eps=1e-8, max_iter=50000,
                 record_history=False):
    """
    Run BlockAscent (block-coordinate ascent on F_alpha) to find an eps-SE.

    This is the paper's Algorithm 1.  Each sweep scans the players in order;
    for player i it solves the coordinate LP (the exact coordinate maximum
    of F_alpha) and accepts the update if it improves F_alpha by more than
    eps.  The first accepted update ends the sweep and the scan restarts
    from player 0 (the paper's ``break``), because a change to sigma_i may
    open new improvements for players already visited.  The loop terminates
    when a full scan produces no improvement: since the LP maximises exactly,
    no player can then gain more than eps in F_alpha by deviating, which is
    the eps-SE certificate.

    Parameters
    ----------
    u              : np.ndarray of shape (m_1, ..., m_n, n)
                     Payoff tensor.
    alpha          : float
                     Cost-of-public-funds parameter, paper convention
                     (>= 1: alpha = 1 is the welfare optimum, alpha -> inf
                     recovers Nash).
    sigma0         : list of np.ndarray
                     Initial mixed strategy profile.
    eps            : float, optional (default 1e-8)
                     Acceptance threshold: an update is applied only when the
                     F_alpha improvement exceeds eps.
    max_iter       : int, optional (default 50000)
                     Safety cap on outer sweeps.  A sweep ends at its first
                     accepted update, so one sweep corresponds to at most one
                     accepted step and max_iter also caps the number of
                     accepted updates.  The paper's worst-case bound
                     K* = floor(2*alpha*n*U_max/eps) (Theorem thm:conv(c)) is
                     far larger (about 1.2e10 for the Exp 2 game at eps=1e-8);
                     in practice every run in this package converges in a
                     handful of sweeps, well inside the cap.
    record_history : bool, optional (default False)
                     If True, append a snapshot dict to the history list after
                     every accepted update.

    Returns
    -------
    sigma : list of np.ndarray
        The final (eps-subsidized equilibrium) strategy profile.
    info  : dict with the following keys:
        'steps'       : int  — total number of accepted coordinate updates
                       (the quantity bounded by K* in Theorem thm:conv).
        'iterations'  : int  — number of outer sweeps executed.
        'converged'   : bool — True if the loop ended due to no improvement.
        'lp_failures' : int  — coordinate LPs that failed and fell back to
                       the incumbent strategy.  converged=True is a genuine
                       eps-SE certificate only when this is 0.
        'history'     : list or None — per-step snapshots (None unless
                       record_history=True).  Each snapshot is a dict with
                       keys 'step', 'F', 'W', 'S', 'player'.
    """
    n = len(sigma0)
    sigma = [s.copy() for s in sigma0]

    history = [] if record_history else None
    steps = 0        # accepted coordinate updates (bounded by the paper's K*)
    lp_failures = 0  # coordinate LPs that fell back to the incumbent strategy
    iterations = 0   # outer sweeps executed
    updated = False  # whether the LAST sweep accepted an update; False when
                     # no sweep ran (max_iter=0), which then counts as converged

    # F_alpha of the incumbent profile, cached and refreshed on every accepted
    # update.  Acceptance itself is always decided by a from-scratch
    # recomputation of the candidate's F_alpha, never by the LP's internal
    # objective value, so the test stays robust to LP numerical noise.
    f_current = F_alpha(u, sigma, alpha)

    for _ in range(max_iter):
        iterations += 1
        updated = False

        for i in range(n):
            # Solve the coordinate LP for player i.
            sig_star, lp_ok = solve_coordinate_lp(u, sigma, i, alpha,
                                                  return_status=True)
            if not lp_ok:
                lp_failures += 1

            # Tentatively apply the update and measure the F_alpha
            # improvement.  A shallow copy suffices: strategy arrays are
            # never mutated in place anywhere in this package, they are only
            # ever replaced wholesale.
            sigma_candidate = list(sigma)
            sigma_candidate[i] = sig_star
            f_new = F_alpha(u, sigma_candidate, alpha)
            delta = f_new - f_current

            if delta > eps:
                # Accept the update: it strictly improves the objective.
                sigma = sigma_candidate
                f_current = f_new
                steps += 1

                if record_history:
                    history.append({
                        'step':   steps,
                        'F':      f_new,
                        'W':      social_welfare(u, sigma),
                        'S':      S(u, sigma),
                        'player': i,
                    })

                # Restart the player cycle from player 0 after an update,
                # since a change to sigma_i may open new improvements for
                # players already visited in this pass.
                updated = True
                break

        # If no player improved in a full pass, the profile is an eps-SE.
        if not updated:
            break

    info = {
        'steps':       steps,
        'converged':   not updated,
        'iterations':  iterations,
        'lp_failures': lp_failures,
        'history':     history,
    }
    return sigma, info
