"""
Braess Paradox Network Congestion Game.

Network topology
----------------
Four nodes: S (source), A, B, T (sink).
Five directed edges with the following latency functions:

    Edge      Latency function     Notes
    -------   ------------------   ----------------------------------------
    S -> A    l(f) = f             Load-dependent; f = fraction using this edge
    A -> T    l(f) = 1             Fixed (constant latency)
    S -> B    l(f) = 1             Fixed (constant latency)
    B -> T    l(f) = f             Load-dependent; f = fraction using this edge
    A -> B    l(f) = 0             Free "Braess edge" (the paradox-inducing link)

    The two load-dependent edges (S->A and B->T) sit on opposite sides of the
    diamond, as in the textbook Braess network (Nisan et al., Ch. 18).

Three available routes from S to T:

    Route     Path          Latency formula
    -------   -----------   -----------------------------------------------
    Top       S -> A -> T   f_SA + 1   (S->A load-dep, A->T fixed)
    Bottom    S -> B -> T   1 + f_BT   (S->B fixed, B->T load-dep)
    Middle    S -> A -> B   f_SA + 0 + f_BT  (uses the free Braess edge)
              -> T

where the flow fractions depend on the mixed strategy profile:
    f_SA = P(Top) + P(Middle)      (fraction using edge S->A)
    f_AT = P(Top)                  (fraction using edge A->T)
    f_SB = P(Bottom)               (unused in latency; S->B is fixed)
    f_BT = P(Bottom) + P(Middle)   (fraction using edge B->T)
    f_AB = P(Middle)               (fraction using the Braess edge)

Payoffs and social welfare
--------------------------
Payoff = -latency  (players minimise travel time, so higher payoff = less delay).
Social welfare W(sigma) = -(total expected latency across all players).

Braess paradox
--------------
- **Nash equilibrium**: all players use Middle → latency = 2 for everyone.
- **Social optimum**: equal split between Top and Bottom → avg latency = 1.5.
  Adding the free A->B edge *worsens* the Nash outcome (from 1.5 to 2).

Action encoding: 0 = Top, 1 = Bottom, 2 = Middle.

Atomic vs nonatomic (paper Section 7.1 / Appendix app:braess)
--------------------------------------------------------------
This module builds the *atomic* n-player game (flows are multiples of 1/n).
The paper's Braess analysis is the *nonatomic* (Wardrop) limit, in which
flows are continuous. The two agree in the large-n limit:
  - L(Nash)=2, L(OPT)=3/2, L(WSE)=14/9 are exact in the nonatomic model and
    approached by the atomic game as n grows (the WSE latency carries a 1/n
    self-congestion correction that vanishes).
  - The 22.2% latency reduction and 88.9% gap recovery are nonatomic large-n
    limit values, exact in the nonatomic model (finite n approaches them; e.g.
    n=10 gives ~21% and ~84%). The paper notes these headline figures "depend
    only on the nonatomic latencies L, so they are exact" in the nonatomic
    model.
"""

import numpy as np
from itertools import product as iproduct


# ── Payoff tensor construction ────────────────────────────────────────────────


def make_braess_game(n=10):
    """
    Build the payoff tensor for the n-player Braess paradox congestion game.

    Each player independently chooses one of three routes:
    Top (0), Bottom (1), or Middle (2).  Latency on each edge is a linear
    function of the fraction of players using that edge.

    Parameters
    ----------
    n : int, optional
        Number of players (default 10).

    Returns
    -------
    u : np.ndarray, shape (3, 3, ..., 3, n)
        Payoff tensor with ``n`` action dimensions (each of size 3) plus a
        final player-index dimension.  ``u[a_0, ..., a_{n-1}, i]`` is the
        payoff (negative latency) to player ``i`` under the pure profile ``a``.
    """
    shape = tuple([3] * n + [n])
    u = np.zeros(shape)

    for action_profile in iproduct(*[[0, 1, 2]] * n):

        # ── Compute edge flow fractions ───────────────────────────────────────
        # Each fraction is the number of players using that edge divided by n.

        # S->A is used by Top (0) and Middle (2).
        f_sa = sum(1 for a_i in action_profile if a_i in (0, 2)) / n

        # A->T is used only by Top (0).
        f_at = sum(1 for a_i in action_profile if a_i == 0) / n

        # S->B is used only by Bottom (1).
        # (Its latency is fixed at 1.0, so f_sb does not affect the formula,
        # but it is computed here for completeness and potential extensions.)
        f_sb = sum(1 for a_i in action_profile if a_i == 1) / n  # noqa: F841

        # B->T is used by Bottom (1) and Middle (2).
        f_bt = sum(1 for a_i in action_profile if a_i in (1, 2)) / n

        # A->B (Braess edge) is used only by Middle (2).
        f_ab = sum(1 for a_i in action_profile if a_i == 2) / n  # noqa: F841

        # ── Compute edge latencies (canonical Braess) ─────────────────────────
        # Load-dependent edges on OPPOSITE sides (S->A and B->T), fixed edges on
        # the other two (A->T and S->B), free Braess edge A->B.  This is the
        # textbook assignment under which all-Middle is a Nash (all routes tie).
        lat_sa = f_sa    # load-dependent: S->A
        lat_at = 1.0     # fixed: A->T
        lat_sb = 1.0     # fixed: S->B
        lat_bt = f_bt    # load-dependent: B->T
        lat_ab = 0.0     # Braess edge is free (zero latency)

        # ── Compute route latencies ───────────────────────────────────────────

        # Top route: S -> A -> T
        lat_top    = lat_sa + lat_at           # = f_SA + 1

        # Bottom route: S -> B -> T
        lat_bottom = lat_sb + lat_bt           # = 1 + f_BT

        # Middle route: S -> A -> B -> T  (uses the free Braess edge)
        lat_middle = lat_sa + lat_ab + lat_bt  # = f_SA + 0 + f_BT

        route_latencies = [lat_top, lat_bottom, lat_middle]

        # ── Assign payoffs (negative latency) to each player ─────────────────
        for i in range(n):
            # Each player's payoff equals the negative of their chosen route's
            # latency; minimising latency is equivalent to maximising payoff.
            u[action_profile + (i,)] = -route_latencies[action_profile[i]]

    return u


# ── Benchmark strategy profiles ───────────────────────────────────────────────


def nash_eq_braess(n=10):
    """
    Return the Nash equilibrium strategy profile for the Braess game.

    At equilibrium every player uses the Middle route (the Braess paradox):
    Middle dominates Top and Bottom because the free A->B edge makes it appear
    attractive regardless of congestion — but when everyone uses it, the
    shared S->A edge becomes fully congested and total latency rises to 2.

    Parameters
    ----------
    n : int, optional
        Number of players (default 10).

    Returns
    -------
    list of np.ndarray
        Strategy profile of length ``n``; each array is
        ``[P(Top), P(Bottom), P(Middle)] = [0, 0, 1]``.
    """
    # Pure Middle strategy: [P(Top), P(Bottom), P(Middle)] = [0, 0, 1]
    sigma_all_middle = np.array([0.0, 0.0, 1.0])
    return [sigma_all_middle.copy() for _ in range(n)]


def social_optimum_braess(n=10):
    """
    Return the socially optimal strategy profile for the Braess game.

    The social optimum is an equal split between Top and Bottom routes,
    with no player using Middle.  Under this profile (nonatomic limit):
      - f_SA = 0.5  → lat_SA = 0.5
      - f_BT = 0.5  → lat_BT = 0.5
      - lat_Top    = f_SA + 1 = 1.5
      - lat_Bottom = 1 + f_BT = 1.5
      - Average latency per player = 1.5

    This is strictly better than the Nash outcome (latency = 2 for everyone).

    Parameters
    ----------
    n : int, optional
        Number of players (default 10).

    Returns
    -------
    list of np.ndarray
        Strategy profile of length ``n``; each array is
        ``[P(Top), P(Bottom), P(Middle)] = [0.5, 0.5, 0]``.
    """
    # Equal-split between Top and Bottom; Middle is unused.
    sigma_split = np.array([0.5, 0.5, 0.0])
    return [sigma_split.copy() for _ in range(n)]


# ── Welfare utility ───────────────────────────────────────────────────────────


def compute_total_latency(u, sigma):
    """
    Compute the total expected latency under strategy profile ``sigma``.

    Since payoff equals negative latency, total latency equals the negation
    of social welfare: ``total_latency = -W(sigma)``.

    Parameters
    ----------
    u : np.ndarray, shape (3, ..., 3, n)
        Payoff tensor from ``make_braess_game``.
    sigma : list of np.ndarray
        Mixed strategy profile; each ``sigma[i]`` has shape ``(3,)``.

    Returns
    -------
    float
        Sum over all players of their expected latency.  With the per-player
        payoff tensor from ``make_braess_game`` this equals ``-W(sigma)``;
        divide by ``n`` for the per-player average latency that the paper's
        nonatomic limit reports (L = 2 at Nash, 3/2 at OPT, 14/9 at WSE).
    """
    from algorithms.core import social_welfare
    return -social_welfare(u, sigma)
