"""Polished 3D figure (paper-alpha convention) for the paper's fig/ folder.

PRISONER'S DILEMMA, unshifted canonical paper payoffs (T=0, R=-5, P=-9,
S=-15; all negative, no shift).  Mutual cooperate (-5,-5); mutual defect
(-9,-9); unilateral defection (0,-15).  Defect strictly dominates cooperate
=>  unique Nash = (D,D), SW = -18.  (C,C) is the welfare OPTIMUM SW = -10
but is NOT a Nash (each wants to defect given the other cooperates), though
it IS a WSE throughout the empirical band.  Payoffs are the paper's
canonical (negative) PD values; no shift.

Paper convention (matches the paper and network_wse.py):
  F_alpha^0(x) = SW(x) - (alpha-1) R(x),  alpha >= 1,
  where R = B - SW (the code's S_total) is the baseline total exploitability;
  F_alpha and F_alpha^0 share all maximizers for every valid bonus eta > 0.
  alpha = 1  : frictionless subsidies, F_1 = SW  -> welfare optimum.
  alpha -> inf: deadweight loss dominates          -> Nash.
  alpha_min(D,D) = 1.5 : (D,D) becomes a local WSE (its block-coordinate F_alpha
                        peak appears).
  alpha*     = 1.8     : the two local WSEs' F_alpha values cross -> the global WSE
                        switches from (C,C) to (D,D).
  alpha = 2.25 : the degenerate mixed WSE reaches (C,C), which stops being a
                        local WSE (for alpha > 2.25 only (D,D) remains).

Four-panel story (alpha = 1.2, 1.5, 1.8, 2.0) -- one panel per milestone, all
inside [1, 2].  Stars mark EVERY local WSE, not just the global argmax; the
global WSE (tallest star) is drawn larger so the switch reads at a glance:
  alpha = 1.2 (< alpha_min): only (C,C) is a local WSE.
  alpha = 1.5 (= alpha_min): (D,D) becomes a local WSE too (second star appears).
  alpha = 1.8 (= alpha*)   : the two local WSEs tie in F_alpha (global WSE switches).
  alpha = 2.0 (> alpha*)   : (D,D) is the taller local WSE (global WSE).
A degenerate mixed WSE (smaller red star) also exists on the diagonal for
alpha_min < alpha < 2.25 at p=q=3-9/(2 alpha) -- born at the (D,D) corner at
alpha_min, absorbed into (C,C) at alpha=2.25; its F_alpha lies below both
corners', so it is never the global WSE.
(C,D) and (D,C) are never local WSEs, so they never get a star: facing
a cooperator, the defector raises F_alpha by switching to C for alpha < 2.25,
and facing a defector, the cooperator raises F_alpha by switching to D for
alpha > 1.5; one of the two always applies.

Output: fig/wse_motivation.{png,pdf}
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
# network_wse (polymatrix engine) lives alongside this script; the script uses
# it for the 2-player PD as a special case.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import network_wse as ns

FIGDIR = os.path.join(HERE, 'fig')
os.makedirs(FIGDIR, exist_ok=True)

# ---------- PRISONER'S DILEMMA (unshifted canonical paper payoffs) ----------
# Payoffs (player i, opponent j): mutual cooperate (-5,-5); mutual defect
# (-9,-9); unilateral defection (0,-15).  Standard PD ordering T=0 > R=-5 >
# P=-9 > S=-15 (all negative, no shift).  Action 1 = cooperate (C), 0 = defect (D).
# D strictly dominates C  =>  unique Nash = (D,D), SW = -18.
# (C,C) is the welfare OPTIMUM SW = -10 but NOT a Nash (a WSE up to alpha=2.25).
# F_alpha at the three pure profiles (core subsidy S = B - SW, B = sum of best-response payoffs):
#   (C,C): SW=-10, B=0  (each can defect for 0),          S=10, F_alpha = -10*alpha
#   (D,D): SW=-18, B=-18 (defect is already best response), S=0,  F_alpha = -18
#   (C,D): SW=-15, B=-9  (cooperator defects, defector not), S=6,  F_alpha = -9-6*alpha
# (C,D)/(D,C) never local WSE: the defector facing a cooperator raises F_alpha
# by switching to C for alpha < 2.25 (-10*alpha > -9-6*alpha); the cooperator
# facing a defector raises it by switching to D for alpha > 1.5
# (-18 > -9-6*alpha); one of the two always applies.  Thresholds:
# alpha_min(D,D)=1.5 (local WSE birth), alpha*=1.8 (global WSE switch),
# alpha=2.25 (degenerate point absorbed into (C,C), whose star dies).
P1 = np.array([[-9.0, 0.0],
               [-15.0, -5.0]])
P2 = np.array([[-9.0, 0.0],
               [-15.0, -5.0]])
adj = [[1], [0]]
P = {(0, 1): P1, (1, 0): P2}
ALPHA_MIN = 1.5                  # (D,D) becomes a local WSE at alpha >= 1.5
ALPHA_STAR = 1.8                 # global WSE switches corners at alpha = 1.8
ALPHA_ABSORB = 2.25              # degenerate mixed WSE reaches (C,C); (C,C) star dies

def prof(p1, p2):
    return [np.array([1 - p1, p1]), np.array([1 - p2, p2])]
def SW(p1, p2):  return ns.social_welfare(P, adj, prof(p1, p2))
def Ssub(p1, p2): return ns.S_total(P, adj, prof(p1, p2))
def Falpha(p1, p2, a_paper):       # ns.F_alpha takes paper alpha directly
    return ns.F_alpha(P, adj, prof(p1, p2), a_paper)

# A pure profile is a local WSE iff no single player can raise F_alpha by
# flipping their own action (block-coordinate maximum).  (C,D)/(D,C) fail
# at every alpha: the defector facing a cooperator raises F_alpha by
# switching to C for alpha < 2.25, and the cooperator facing a defector
# raises it by switching to D for alpha > 1.5; one of the two always applies.
PURE_PROFILES = [(1.0, 1.0, '(C,C)'), (0.0, 0.0, '(D,D)'),
           (1.0, 0.0, '(C,D)'), (0.0, 1.0, '(D,C)')]
def local_SE_profiles(a):
    out = []
    for (p1, p2, nm) in PURE_PROFILES:
        f = float(Falpha(p1, p2, a))
        if float(Falpha(1 - p1, p2, a)) <= f + 1e-9 and \
           float(Falpha(p1, 1 - p2, a)) <= f + 1e-9:
            out.append((p1, p2, nm, f))
    return out

# Degenerate mixed WSE (interior block-coordinate flat point): F_alpha is
# bilinear, so an interior WSE needs both coordinate slopes zero, which by
# symmetry happens at p=q=3-9/(2*alpha).  It exists for ALPHA_MIN < a <
# ALPHA_ABSORB: born at the (D,D) corner at ALPHA_MIN, absorbed into (C,C)
# at ALPHA_ABSORB.  Its F_alpha lies below both corners', so never global.
def degenerate_mixed_SE(a):
    p0 = 3.0 - 9.0 / (2.0 * a)
    if ALPHA_MIN + 1e-9 < a < ALPHA_ABSORB - 1e-9 and 1e-9 < p0 < 1 - 1e-9:
        return (p0, float(Falpha(p0, p0, a)))
    return None

# grid
G = 97
p = np.linspace(0, 1, G)
P1g, P2g = np.meshgrid(p, p, indexing='xy')
SWg = np.array([[SW(P1g[i, j], P2g[i, j]) for j in range(G)] for i in range(G)])

# unique Nash: mutual defect (0,0). D strictly dominates => no mixed NE.
NE_pts = [(0.0, 0.0, SW(0, 0))]

# paper-alpha sweep: one panel per milestone -- inside the band below alpha_min
# (only (C,C)), AT alpha_min ((D,D) joins), AT alpha* (tie), above alpha*
# (-> (D,D)).  All four inside [1, 2].  1x4.
alphas = [1.2, 1.5, 1.8, 2.0]
Fg_dict, local_SE_per_a = {}, {}
for a in alphas:
    Fg = np.array([[Falpha(P1g[i, j], P2g[i, j], a) for j in range(G)] for i in range(G)])
    Fg_dict[a] = Fg
    local_SE_per_a[a] = local_SE_profiles(a)

# ---------- style ----------
# Double-column figure*: spans \textwidth (~7.0 in).  1x4 layout keeps the
# left-to-right alpha narrative; fonts set at the desired final print size
# (~6-7 pt) with no downscaling.
plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'font.size': 8,
    'axes.linewidth': 0.5,
})

fig = plt.figure(figsize=(7.4, 2.4))
rows, cols = 1, 4

for k, a in enumerate(alphas):
    ax = fig.add_subplot(rows, cols, k + 1, projection='3d')
    # SW reference ceiling: denser steel-blue wireframe (visible, no z-fighting with F_alpha)
    ax.plot_wireframe(P1g, P2g, SWg, color='#2171b5', alpha=0.55,
                      linewidth=0.4, rstride=6, cstride=6)
    # F_alpha surface: viridis (perceptually uniform, scientific), lit (peak = bright = WSE)
    ax.plot_surface(P1g, P2g, Fg_dict[a], cmap='viridis', alpha=1.0,
                    linewidth=0, antialiased=True, shade=True, rstride=1, cstride=1)
    # Stars: EVERY local WSE profile, placed on the F_alpha surface at its peak.
    # The global WSE (tallest F_alpha among local WSEs) gets a larger star so the
    # switch reads at a glance; at the alpha*=1.8 tie both are global.  Drawn FIRST
    # so the Nash dot can sit on top.
    lse = local_SE_per_a[a]
    gmax_f = max(t[3] for t in lse)
    for (px, py, nm, pf) in lse:
        is_global = abs(pf - gmax_f) < 0.05
        size = 150 if is_global else 90
        ax.scatter([px], [py], [pf], c='#c0392b', s=size, marker='*',
                   depthshade=False, edgecolors='white', linewidths=0.4, zorder=4)
    # Degenerate mixed WSE: smaller red star on the diagonal (panels past alpha_min).
    # Never global (its F_alpha lies below both corners'), so always the
    # smaller marker.
    dse = degenerate_mixed_SE(a)
    if dse is not None:
        (px, pf) = dse
        ax.scatter([px], [px], [pf], c='#c0392b', s=70, marker='*',
                   depthshade=False, edgecolors='white', linewidths=0.4,
                   zorder=4)
    # Nash: small black dot drawn AFTER the stars.  At alpha>=alpha_min the (D,D)
    # star and Nash dot coincide -- a depth tie.  Nudge the dot's z up by 0.3
    # (visually negligible on a z-range of ~12) so it renders on top of the
    # star's centre, leaving the star arms visible.
    for (px, py, pz) in NE_pts:
        ax.scatter([px], [py], [pz + 0.3], c='black', s=14, marker='o',
                   depthshade=False, edgecolors='white', linewidths=0.4, zorder=5)
    # clean panes
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor((1, 1, 1, 0.0))
        pane.set_edgecolor((0.75, 0.75, 0.75, 0.6))
    ax.grid(alpha=0.22, lw=0.5)
    ax.set_xlabel(r'$p_1(C)$', labelpad=2, fontsize=7.5)
    ax.set_ylabel(r'$p_2(C)$', labelpad=2, fontsize=7.5)
    # No z-label: mpl_toolkits.mplot3d's set_zlabel is unreliable (label
    # fails to render or gets clipped by the title).  The title's third line
    # / caption states what the z-axis is (F_alpha; SW is the wireframe ceiling).
    ax.set_zlabel('')
    ax.tick_params(labelsize=6.5, pad=1)
    # Sparse, explicit ticks so the z-axis numbers (which sit at each panel's
    # lower-left and would otherwise bleed into the neighbour panel) stay few.
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks([0.0, 0.5, 1.0])
    # Shared, adaptive z-range across all panels. The exploitability term
    # -(alpha-1)*S drives F_alpha below SW as alpha grows (down to -21 at
    # alpha=2.0, at the unilateral-cooperation corners), so a fixed welfare-only
    # window clipped the whole F_alpha surface. Use the true global min over the
    # F_alpha surfaces (rounded) and the SW ceiling.
    if k == 0:
        Fmin = min(float(Fg_dict[a].min()) for a in alphas)
        Zlo = np.floor(Fmin / 2.0) * 2.0      # round down to even
        Zhi = float(SWg.max()) + 0.5
    ax.set_zlim(Zlo, Zhi)
    # Few z-ticks (step 4) keeps the lower-left numeric column narrow.
    ax.set_zticks(np.arange(np.ceil(Zlo / 4.0) * 4.0, Zhi + 0.01, 4.0))
    # title: alpha value + milestone tag (thresholds: alpha_min=1.5, alpha*=1.8)
    if a < ALPHA_MIN - 1e-6:
        tag = r'only $(C,C)$ is a WSE'
    elif abs(a - ALPHA_MIN) < 1e-6:
        tag = r'$(D,D)$ becomes a WSE'
    elif abs(a - ALPHA_STAR) < 1e-6:
        tag = r'$(C,C)$ ties $(D,D)$'
    else:
        tag = r'global WSE at $(D,D)$'
    ax.set_title(rf'$\alpha = {a:g}$' + '\n' + tag, fontsize=7.5, pad=3)
    ax.view_init(elev=20, azim=-58)

# figure-level legend (proxy artists)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
legend_elems = [
    Patch(facecolor='#2171b5', alpha=0.55, label=r'$\mathrm{SW}$ (welfare)'),
    Patch(facecolor='#21918c', alpha=0.9, label=r'$F_\alpha^0=\mathrm{SW}-(\alpha{-}1)R$'),
    Line2D([0], [0], marker='*', color='w', markerfacecolor='#c0392b',
           markersize=11, label=r'local WSE (larger $=$ global)'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='black',
           markersize=6, label='Nash (mutual defect)'),
]
fig.legend(handles=legend_elems, loc='lower center', ncol=4,
           frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.02))

# Use subplots_adjust (not tight_layout) for direct control over inter-panel
# spacing -- tight_layout mis-handles 3D axes bounding boxes.  wspace puts a
# visible gap between panels so labels don't collide.  bottom is set well
# above the legend (y=0.02) so the panels' x-axis tick labels and the
# figure-level legend never overlap; the extra figsize height (2.4) gives
# the 3D panels room so raising bottom does not squash them.
plt.subplots_adjust(left=0.01, right=0.99, bottom=0.23, top=0.88, wspace=0.30)

out_png = os.path.join(FIGDIR, 'wse_motivation.png')
out_pdf = os.path.join(FIGDIR, 'wse_motivation.pdf')
plt.savefig(out_png, dpi=300, bbox_inches='tight')
plt.savefig(out_pdf, bbox_inches='tight')
plt.close()
print('wrote', out_png)
print('wrote', out_pdf)

print("\n=== local WSEs across alpha (PD, alpha_min=1.5, alpha*=1.8) ===")
print(f'{"alpha":>6} {"pure local WSEs":>22} {"degenerate mixed WSE":>30}')
for a in alphas:
    names = ', '.join(nm for (_, _, nm, _) in local_SE_per_a[a])
    dse = degenerate_mixed_SE(a)
    dstr = f'(p=q={dse[0]:.3f}, F={dse[1]:.2f})' if dse else '-'
    print(f'{a:6.2f} {names:>22} {dstr:>30}')

print("\n--- three-corner F_alpha ---")
for (p1, p2, nm) in PURE_PROFILES:
    print(f'  {nm}: SW={SW(p1,p2):.2f}  S={Ssub(p1,p2):.2f}  '
          f'F(1.2)={Falpha(p1,p2,1.2):.2f}  F(1.5)={Falpha(p1,p2,1.5):.2f}  '
          f'F(1.8)={Falpha(p1,p2,1.8):.2f}  F(2.0)={Falpha(p1,p2,2.0):.2f}')
