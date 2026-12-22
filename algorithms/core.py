"""
Core game-theoretic primitives for normal-form games.

This module provides building blocks used by all solvers in this package:

  - expected_payoff     : compute player i's expected payoff under a mixed strategy profile
  - social_welfare      : sum of all players' expected payoffs
  - best_response_payoff: player i's best-response value against the opponents' strategies
  - B                   : sum of all players' best-response payoffs
  - S                   : total incentive to deviate (B - W >= 0)
  - exploitability_gains: per-player exploitability (deviation gains; zero at Nash)
  - F_alpha             : the welfare-stability-equilibrium objective SW - (alpha-1)*S
  - compute_lp_coefficients : LP coefficients for the BlockAscent coordinate update
  - alpha_min           : smallest alpha at which a given Nash equilibrium is a WSE (local F_alpha threshold)

Conventions
-----------
Payoff tensor shape : (m_1, m_2, ..., m_n, n)
    The last axis indexes the player whose payoff is stored.
Strategy profile    : list of np.arrays ``sigma``, where ``sigma[i]`` has
    shape (m_i,) and sums to 1 (a probability distribution over actions).
Alpha               : the paper convention throughout.  ``alpha`` is the
    marginal cost of public funds: F_alpha = SW - (alpha-1)*S with
    alpha >= 1.  alpha = 1 gives F_1 = SW (welfare optimum); alpha -> inf
    recovers Nash.
"""

import numpy as np


# ── Expected payoff and social welfare ─────────────────────────────────────

def expected_payoff(u, sigma, i):
    """
    Compute player i's expected payoff under the mixed strategy profile sigma.

    The expectation is taken over the joint distribution induced by sigma,
    which is the product measure sigma[0] x sigma[1] x ... x sigma[n-1].
    We iteratively marginalise each dimension via tensordot, reducing the
    payoff slice u[..., i] to a scalar.

    Args:
        u     : np.ndarray of shape (m_1, ..., m_n, n) — the payoff tensor.
        sigma : list of np.ndarray — mixed strategy profile; sigma[j] has
                shape (m_j,) and sums to 1.
        i     : int — index of the player whose payoff is computed.

    Returns:
        float : E_{sigma}[u_i(a)], player i's expected payoff.
    """
    n = len(sigma)

    # Start from the raw payoff slice for player i; copy to avoid mutation.
    val = u[..., i].copy().astype(float)

    for j in range(n):
        # Marginalise the leading dimension (always axis 0 after each contraction)
        # by taking the inner product with sigma[j].
        val = np.tensordot(val, sigma[j], axes=([0], [0]))

    return float(val)


def social_welfare(u, sigma):
    """
    Compute the social welfare W(sigma) = sum_i E_{sigma}[u_i].

    Args:
        u     : np.ndarray of shape (m_1, ..., m_n, n) — the payoff tensor.
        sigma : list of np.ndarray — mixed strategy profile.

    Returns:
        float : total expected payoff summed over all players.
    """
    n = len(sigma)
    return sum(expected_payoff(u, sigma, i) for i in range(n))


# ── Best-response quantities ────────────────────────────────────────────────

def best_response_payoff(u, sigma, i):
    """
    Compute player i's best-response payoff given opponents' strategies sigma_{-i}.

    Evaluates u_i under each pure action for player i (holding sigma_{-j} fixed
    for j != i) and returns the maximum.  By linearity, this equals the best
    response value over all mixed strategies.

    Args:
        u     : np.ndarray of shape (m_1, ..., m_n, n) — the payoff tensor.
        sigma : list of np.ndarray — mixed strategy profile.
        i     : int — index of the player who is best-responding.

    Returns:
        float : max_{a_i} E_{sigma_{-i}}[u_i(a_i, .)].
    """
    n = len(sigma)
    m_i = len(sigma[i])

    action_payoffs = []
    for a_i in range(m_i):
        # Construct a point-mass (pure strategy) on action a_i for player i.
        e_i = np.zeros(m_i)
        e_i[a_i] = 1.0

        # Replace player i's strategy with the pure action, keep others fixed.
        sigma_pure_i = list(sigma)
        sigma_pure_i[i] = e_i

        action_payoffs.append(expected_payoff(u, sigma_pure_i, i))

    return max(action_payoffs)


def B(u, sigma):
    """
    Compute B(sigma) = sum_i BR_i(sigma_{-i}).

    This is the sum of each player's best-response payoff.  It equals W(sigma)
    at a Nash equilibrium, and strictly exceeds it whenever any player has a
    profitable deviation.

    Args:
        u     : np.ndarray of shape (m_1, ..., m_n, n) — the payoff tensor.
        sigma : list of np.ndarray — mixed strategy profile.

    Returns:
        float : sum of all players' best-response payoffs.
    """
    n = len(sigma)
    return sum(best_response_payoff(u, sigma, i) for i in range(n))


def S(u, sigma):
    """
    Compute the total strategic slack S(sigma) = B(sigma) - W(sigma).

    S measures the aggregate incentive to deviate from sigma.  It is always
    non-negative, and equals zero if and only if sigma is a Nash equilibrium
    in the eta->0 core form (the paid subsidy at Nash is n*eta).

    Args:
        u     : np.ndarray of shape (m_1, ..., m_n, n) — the payoff tensor.
        sigma : list of np.ndarray — mixed strategy profile.

    Returns:
        float : B(sigma) - W(sigma) >= 0.
    """
    return B(u, sigma) - social_welfare(u, sigma)


def exploitability_gains(u, sigma):
    """
    Compute per-player subsidy t_i(sigma) = BR_i - E_{sigma}[u_i].

    Each t_i measures how much player i can gain by unilaterally deviating
    from sigma[i] to their best response.  The profile sigma is an
    eps-Nash equilibrium when all gains are at most eps.
    The total exploitability S(sigma) = sum_i t_i(sigma) >= 0,
    with S = 0 iff sigma is a Nash equilibrium in the eta->0 core form
    (the paid subsidy at Nash is n*eta).

    Args:
        u     : np.ndarray of shape (m_1, ..., m_n, n) — the payoff tensor.
        sigma : list of np.ndarray — mixed strategy profile.

    Returns:
        np.ndarray of shape (n,) : per-player exploitability (deviation gains).
    """
    n = len(sigma)
    return np.array([
        best_response_payoff(u, sigma, i) - expected_payoff(u, sigma, i)
        for i in range(n)
    ])


# ── Welfare-stability-equilibrium objective ────────────────────────────────

def F_alpha(u, sigma, alpha):
    """
    Compute the welfare-stability-equilibrium objective F_alpha(sigma) = SW - (alpha-1) * S.

    F_alpha trades off social welfare W against the total strategic slack S.
    A larger alpha penalises profiles that are far from Nash equilibrium.
    BlockAscent (``algorithms.block_ascent``) maximises F_alpha over
    strategy profiles.

    ``alpha`` is the paper's marginal cost of public funds (alpha >= 1):
    alpha = 1 gives F_1 = SW (frictionless subsidies, welfare optimum) and
    alpha -> inf recovers Nash.  Exp 2 and Exp 3 use alpha = 2, so
    F_2 = SW - S.

    Args:
        u     : np.ndarray of shape (m_1, ..., m_n, n) — the payoff tensor.
        sigma : list of np.ndarray — mixed strategy profile.
        alpha : float — cost-of-public-funds parameter (paper convention, >= 1).

    Returns:
        float : SW(sigma) - (alpha - 1) * S(sigma).
    """
    w = social_welfare(u, sigma)
    s = S(u, sigma)
    return w - (alpha - 1.0) * s


# ── LP-BCA coefficient computation ─────────────────────────────────────────

def compute_lp_coefficients(u, sigma, i):
    """
    Compute the LP coefficients needed for player i's coordinate update in
    BlockAscent (see ``algorithms.block_ascent.solve_coordinate_lp``).

    The coordinate LP for player i optimises over sigma_i while treating all
    other players' strategies as fixed.  Three types of coefficients are needed:

      c_i(a_i)        : expected social welfare when player i plays pure action a_i
                        and all others play sigma_{-i}.  Shape (m_i,).

      k_i             : player i's current best-response payoff BR_i(sigma_{-i}).
                        Scalar.  Appears as a constant in the LP objective.

      d_{ij}(a_i, a_j): expected payoff to player j when player i plays pure
                        action a_i, player j plays pure action a_j, and all
                        remaining players play their current mixed strategies.
                        Used to linearise the best-response constraint for j.
                        Shape (m_i, m_j) for each j != i.

    Args:
        u     : np.ndarray of shape (m_1, ..., m_n, n) — the payoff tensor.
        sigma : list of np.ndarray — current mixed strategy profile.
        i     : int — index of the player whose LP coefficients are computed.

    Returns:
        c_i : np.ndarray of shape (m_i,) — social-welfare coefficients for sigma_i.
        k_i : float — player i's best-response payoff under sigma_{-i}.
        d   : dict mapping j (int) -> np.ndarray of shape (m_i, m_j) for j != i.
    """
    n = len(sigma)
    m = [len(s) for s in sigma]
    m_i = m[i]

    # c_i(a_i): social welfare when player i deviates to pure action a_i.
    c_i = np.zeros(m_i)
    for a_i in range(m_i):
        e_i = np.zeros(m_i)
        e_i[a_i] = 1.0

        sigma_with_pure_i = list(sigma)
        sigma_with_pure_i[i] = e_i

        c_i[a_i] = social_welfare(u, sigma_with_pure_i)

    # k_i: player i's best-response payoff given the current opponents' strategies.
    k_i = best_response_payoff(u, sigma, i)

    # d_{ij}(a_i, a_j): payoff to player j when both i and j play pure actions,
    # and all other players play their current mixed strategies.
    d = {}
    for j in range(n):
        if j == i:
            continue

        m_j = m[j]
        d_ij = np.zeros((m_i, m_j))

        for a_i in range(m_i):
            for a_j in range(m_j):
                # Build point-mass strategies for both i and j.
                e_i = np.zeros(m_i)
                e_i[a_i] = 1.0
                e_j = np.zeros(m_j)
                e_j[a_j] = 1.0

                sigma_pure_ij = list(sigma)
                sigma_pure_ij[i] = e_i
                sigma_pure_ij[j] = e_j

                d_ij[a_i, a_j] = expected_payoff(u, sigma_pure_ij, j)

        d[j] = d_ij

    return c_i, k_i, d


# ── Nash-equilibrium analysis ───────────────────────────────────────────────

def alpha_min(u, sigma_ne):
    """
    Compute alpha_min(sigma^NE), the smallest alpha at which the Nash
    equilibrium sigma^NE is a WSE -- i.e. no unilateral deviation raises
    F_alpha (a block-coordinate local maximiser of F_alpha; paper Prop
    eq:alpha_ne).  This is the LOCAL threshold; the global switch between two
    local WSEs happens at alpha*.

    Formally (paper convention, alpha >= 1):
        alpha_min = 1 + sup_{i, sigma_i', S(sigma')>0}  [W(sigma') - W(sigma^NE)]+ / S(sigma')

    where sigma' is obtained from sigma^NE by replacing player i's strategy
    with sigma_i'.

    NOTE: it does NOT suffice to search only over pure deviations.
    Mixed deviations can achieve a higher welfare-gain-per-instability ratio
    than any pure deviation, because S(x_i', x_{-i}^NE) is piecewise-linear
    (not linear) in x_i', creating kinks where the ratio is maximised at
    interior points of the simplex.

    We compute alpha_min correctly by solving a concave maximisation LP
    for each player i:
        max_{sigma_i'}  F_alpha(sigma_i', sigma_{-i}^NE)
    and finding the alpha at which this maximum equals F_alpha(sigma^NE).
    Since F_alpha is affine in alpha for fixed strategies, the threshold
    for player i is:
        alpha_min_i = 1 + max(0, W_dev - W_ne) / S_dev
    where W_dev, S_dev are evaluated at the deviation that maximises this ratio.

    We find this by binary search on alpha: for a candidate alpha, compute
    max_{sigma_i'} F_alpha(sigma_i', sigma_{-i}^NE) via LP; if this exceeds
    F_alpha(sigma^NE) = W_ne, then alpha < alpha_min.

    Special case: if there exists a deviation that strictly increases W
    while keeping S = 0, the Nash equilibrium can never be a WSE
    for any finite alpha, so we return np.inf.

    Args:
        u        : np.ndarray of shape (m_1, ..., m_n, n) — the payoff tensor.
        sigma_ne : list of np.ndarray — a Nash equilibrium strategy profile.

    Returns:
        float : alpha_min value (may be np.inf if no finite threshold exists).
                The binary search brackets alpha in [1, 1e6]: true thresholds
                above 1e6 -- and the inf case reached only via a *mixed*
                deviation onto a better NE (the pre-scan below checks pure
                deviations only) -- are reported as ~1e6.  No game in this
                package hits either case.
    """
    from .block_ascent import solve_coordinate_lp

    n = len(sigma_ne)
    w_ne = social_welfare(u, sigma_ne)

    # First pass: check pure deviations for the degenerate S'=0 case.
    # This case (W' > W_ne, S' = 0) means another Nash with higher welfare,
    # so no finite alpha can make sigma^NE optimal.
    m = [len(s) for s in sigma_ne]
    for i in range(n):
        for a_i in range(m[i]):
            e_i = np.zeros(m[i])
            e_i[a_i] = 1.0
            sigma_dev = list(sigma_ne)
            sigma_dev[i] = e_i
            w_dev = social_welfare(u, sigma_dev)
            s_dev = S(u, sigma_dev)
            if s_dev <= 1e-10 and w_dev > w_ne + 1e-10:
                return np.inf

    # For each player i, binary-search for the alpha threshold.
    # At alpha, player i's best deviation gives:
    #   max_{sigma_i'} F_alpha(sigma_i', sigma_{-i}^NE) = max_{sigma_i'} [W' - (alpha-1) * S']
    # sigma^NE is a WSE iff for all i:  max_{sigma_i'} F_alpha <= F_alpha(sigma^NE) = W_ne
    # (no deviation improves F_alpha).  So alpha_min_i is where
    # max_{sigma_i'} [W' - (alpha-1) * S'] = W_ne.
    # Since the LHS is decreasing in alpha (S' >= 0), binary search works.

    threshold = 1.0  # paper alpha floor: alpha < 1 is out of the model

    for i in range(n):
        # Binary search for alpha_min_i.
        lo, hi = 1.0, 1e6  # search paper alpha in [1, 1e6]

        for _ in range(60):  # ~1e-18 precision
            mid = (lo + hi) / 2.0
            # Solve: max_{sigma_i'} F_mid(sigma_i', sigma_{-i}^NE)
            sig_opt = solve_coordinate_lp(u, sigma_ne, i, mid)
            sigma_dev = list(sigma_ne)
            sigma_dev[i] = sig_opt
            f_dev = F_alpha(u, sigma_dev, mid)

            if f_dev > w_ne + 1e-10:
                # alpha = mid is too low: deviation improves F_alpha.
                lo = mid
            else:
                hi = mid

        if lo > 1.0 + 1e-5:  # meaningful threshold above the alpha=1 floor
            threshold = max(threshold, lo)

    return threshold
