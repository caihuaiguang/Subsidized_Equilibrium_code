"""
Network / polymatrix Subsidized-Equilibrium engine (with optional self-payoffs).

BlockAscent (the paper's Algorithm 1) for *polymatrix* (pairwise-additive)
games on networks, using a LOCAL coordinate LP that does NOT materialise the
full n-player payoff tensor (which would be m^n entries). In this package the
evaluators (SW / B / S / F_alpha) are used by plot_pd_falpha_3d.py, which
instantiates the 2-player PD as a single-edge polymatrix game.

Game representation
-------------------
  n players, m actions each (typically m=2).
  adj[i]          : list of neighbours of i.
  P[(i,j)]        : (m x m) matrix; P[(i,j)][a_i,a_j] = i's payoff from edge {i,j}.
  selfP           : optional list of n arrays of shape (m_i,); selfP[i][a_i] is an
                    own-action payoff added to player i (linear in sigma_i).

Player i's total payoff:  u_i = sigma_i.selfP[i] + sum_{j in adj[i]} sigma_i . P[(i,j)] . sigma_j

Conventions (match algorithms/core.py, paper convention throughout)
-------------------------------------------------------------------
  alpha = the paper's marginal cost of public funds (alpha >= 1):
          F_alpha = SW - (alpha-1)*S = alpha*SW - (alpha-1)*B.
          alpha = 1 <=> frictionless transfers (F_1 = SW, welfare optimum);
          alpha -> inf <=> Nash.
  SW=sum_i E[u_i]; BR_i=max_{a_i} E_{sigma_-i}[u_i]; B=sum_i BR_i; S=B-SW>=0.
  F_alpha = SW - (alpha-1)*S.  ``network_lp_bca`` block-coordinate-maximises
  F_alpha (the function name predates the paper's BlockAscent renaming).

Locality: player i's coordinate LP needs only neighbours of i + selfP[i]; it
has m_i + deg(i) variables and O(deg(i)*m) constraint rows, independent of n.
"""
import numpy as np
from scipy.optimize import linprog


def _self(selfP, i, m):
    return selfP[i] if selfP is not None else np.zeros(m)


# ---------------- primitives (local, no full tensor) ----------------

def player_payoff(P, adj, sigma, i, selfP=None):
    s = float(sigma[i] @ _self(selfP, i, len(sigma[i])))
    for j in adj[i]:
        s += float(sigma[i] @ P[(i, j)] @ sigma[j])
    return s

def social_welfare(P, adj, sigma, selfP=None):
    return sum(player_payoff(P, adj, sigma, i, selfP) for i in range(len(sigma)))

def _br_vals(P, adj, sigma, i, selfP):
    m = len(sigma[i])
    vals = _self(selfP, i, m).copy()
    for j in adj[i]:
        vals += P[(i, j)] @ sigma[j]
    return vals

def best_response_value(P, adj, sigma, i, selfP=None):
    return float(_br_vals(P, adj, sigma, i, selfP).max())

def B_total(P, adj, sigma, selfP=None):
    return sum(best_response_value(P, adj, sigma, i, selfP) for i in range(len(sigma)))

def S_total(P, adj, sigma, selfP=None):
    return B_total(P, adj, sigma, selfP) - social_welfare(P, adj, sigma, selfP)

def F_alpha(P, adj, sigma, alpha, selfP=None):
    """F_alpha = SW - (alpha-1)*S  (paper convention, alpha >= 1)."""
    return social_welfare(P, adj, sigma, selfP) \
        - (alpha - 1.0) * S_total(P, adj, sigma, selfP)


# ---------------- local coordinate LP ----------------

def network_coordinate_lp(P, adj, sigma, i, alpha, selfP=None):
    """Local coordinate LP for player i. Returns optimal sigma_i (m_i,).

    Paper convention: maximises F_alpha = alpha*SW - (alpha-1)*B over sigma_i,
    with auxiliary v_j >= BR_j epigraph terms for each neighbour j."""
    m = len(sigma[i])
    nbrs = adj[i]
    # c_i[a_i] = SW-contribution depending on sigma_i
    #          = selfP[i][a_i]  (i's own self payoff)
    #          + sum_j [ (P[(i,j)]@sigma_j)[a_i] + (P[(j,i)].T @ sigma_j)[a_i] ]
    c_i = _self(selfP, i, m).copy()
    for j in nbrs:
        c_i += P[(i, j)] @ sigma[j]
        c_i += P[(j, i)].T @ sigma[j]
    deg = len(nbrs)
    n_vars = m + deg
    obj = np.zeros(n_vars)
    obj[:m] = -alpha * c_i          # welfare term: alpha * (c_i . sigma_i)
    obj[m:] = alpha - 1.0           # BR-penalty: (alpha-1) * v_j per neighbour
    A_ub_rows, b_ub_rows = [], []
    for idx, j in enumerate(nbrs):
        m_j = len(sigma[j])
        # j's expected payoff per own action a_j, holding sigma_i out: j's
        # self-payoff plus all edges to neighbours other than the mover i.
        # (selfP must be included or v_j underestimates BR_j in games with
        # own-action terms.)
        const_j = _self(selfP, j, m_j).copy()
        for k in adj[j]:
            if k == i:
                continue
            const_j += P[(j, k)] @ sigma[k]
        Dj = P[(j, i)]                       # Dj[a_j,a_i] = j's payoff, depends on a_i
        for a_j in range(m_j):
            row = np.zeros(n_vars)
            row[:m] = Dj[a_j, :]
            row[m + idx] = -1.0
            A_ub_rows.append(row)
            b_ub_rows.append(-const_j[a_j])
    A_ub = np.array(A_ub_rows) if A_ub_rows else np.zeros((0, n_vars))
    b_ub = np.array(b_ub_rows) if b_ub_rows else np.zeros(0)
    A_eq = np.zeros((1, n_vars)); A_eq[0, :m] = 1.0
    b_eq = np.array([1.0])
    bounds = [(0, None)] * m + [(None, None)] * deg
    res = linprog(obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method='highs')
    if res.success:
        sig = np.clip(res.x[:m], 0, None)
        tot = sig.sum()
        return sig / tot if tot > 0 else np.ones(m) / m
    return sigma[i].copy()


def network_lp_bca(P, adj, alpha, sigma0, eps=1e-9, max_iter=5000,
                   restart=True, record_history=False, selfP=None):
    """Block-coordinate ascent on F_alpha over the network.
    restart=True: restart sweep from 0 after each accepted update (monotone F;
    matches algorithms/block_ascent.py). restart=False: cyclic sweeps (still
    monotone), cheaper for large n."""
    n = len(sigma0)
    sigma = [s.copy() for s in sigma0]
    history = [] if record_history else None
    steps = 0
    it = 0
    for it in range(max_iter):
        updated = False
        for i in range(n):
            sig_star = network_coordinate_lp(P, adj, sigma, i, alpha, selfP)
            cand = [s.copy() for s in sigma]; cand[i] = sig_star
            dF = F_alpha(P, adj, cand, alpha, selfP) - F_alpha(P, adj, sigma, alpha, selfP)
            if dF > eps:
                sigma = cand; steps += 1; updated = True
                if record_history:
                    history.append({'step': steps, 'F': F_alpha(P, adj, sigma, alpha, selfP),
                                    'W': social_welfare(P, adj, sigma, selfP),
                                    'S': S_total(P, adj, sigma, selfP), 'player': i})
                if restart:
                    break
        if not updated:
            break
    return sigma, {'steps': steps, 'iterations': it + 1,
                   'converged': not updated, 'history': history}
