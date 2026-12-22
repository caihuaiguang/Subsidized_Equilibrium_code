#!/usr/bin/env python3
"""Independent verification of EVERY numeric claim in the paper
Example ex:exp2_lp (the coordinate LP) and the worked example (sec:demo3).

All values recomputed from the raw payoff tensor with numpy/scipy.
Nothing is read from the paper text at runtime.
"""
import sys
import numpy as np
from scipy.optimize import linprog
import itertools

np.set_printoptions(precision=6, suppress=True)

# ── Payoff tensor U[a1, a2, player] ─────────────────────────────────────────
# rows P1 {a,b,c}, cols P2 {a,b,c}, cell=(u1,u2)
U = np.array([
    [[5, 14], [7, 13], [15, 10]],   # P1 = a
    [[7,  3], [10, 1], [5,   0]],   # P1 = b
    [[1,  2], [12, 0], [12, 14]],   # P1 = c
], dtype=float)

A = ['a', 'b', 'c']
PAPER_ALPHA = 2.0   # F_alpha = SW - (alpha-1)*S  ->  F_2 = SW - S

results = []   # (label, paper_value, computed_value, match_bool)

def _to_floats(x):
    if isinstance(x, (list, tuple, np.ndarray)):
        return np.array(x, dtype=float).ravel()
    return float(x)

def rec(label, paper, computed, tol=1e-6):
    try:
        p = _to_floats(paper); c = _to_floats(computed)
        ok = bool(np.allclose(np.atleast_1d(c), np.atleast_1d(p), atol=tol))
        disp_p = paper; disp_c = computed
    except (ValueError, TypeError):
        ok = (str(paper) == str(computed))
        disp_p = paper; disp_c = computed
    results.append((label, disp_p, disp_c, ok))
    return ok

def SW_pure(a1, a2):
    return U[a1, a2, 0] + U[a1, a2, 1]

def BR_i_pure(player, opponents_pure):
    """Best-response payoff for `player` given opponents' pure actions."""
    if player == 0:
        a2 = opponents_pure
        return max(U[a1, a2, 0] for a1 in range(3))
    else:
        a1 = opponents_pure
        return max(U[a1, a2, 1] for a2 in range(3))

def B_pure(a1, a2):
    return BR_i_pure(0, a2) + BR_i_pure(1, a1)

def S_pure(a1, a2):
    # core bill S = B - SW (n*prem -> 0)
    return B_pure(a1, a2) - SW_pure(a1, a2)

def F_pure(a1, a2):
    # F_alpha = SW - (alpha-1)*S = SW - S (paper alpha=2)
    return SW_pure(a1, a2) - (PAPER_ALPHA - 1.0) * S_pure(a1, a2)

idx = {c: i for i, c in enumerate(A)}

print("="*78)
print("CLAIM 1: payoff matrix cells (paper text)")
print("="*78)
paper_cells = {
    ('a','a'):(5,14),('a','b'):(7,13),('a','c'):(15,10),
    ('b','a'):(7,3), ('b','b'):(10,1),('b','c'):(5,0),
    ('c','a'):(1,2), ('c','b'):(12,0),('c','c'):(12,14),
}
for (r,c), (pu1,pu2) in paper_cells.items():
    got = (float(U[idx[r],idx[c],0]), float(U[idx[r],idx[c],1]))
    print(f"  U({r},{c}) paper=({pu1},{pu2}) computed={got}  match={(got==(pu1,pu2))}")
    rec(f"U({r},{c})", (pu1,pu2), got)

print("\n"+"="*78)
print("CLAIM 2: Nash = (b,a), SW=10, unique")
print("="*78)
# Check (b,a) is Nash: P1 best response to a is b (u1(*,a): 5,7,1 -> max 7 at b)
u1_given_a = [U[i,0,0] for i in range(3)]   # P2 plays a
u2_given_b = [U[1,j,1] for j in range(3)]   # P1 plays b
print(f"  P1 u1(*, P2=a) = {u1_given_a} -> argmax b (index 1): {[i for i,v in enumerate(u1_given_a) if v==max(u1_given_a)]}")
print(f"  P2 u2(P1=b, *) = {u2_given_b} -> argmax a (index 0): {[j for j,v in enumerate(u2_given_b) if v==max(u2_given_b)]}")
nash_sw = SW_pure(1,0)   # (b,a)
print(f"  SW(b,a) = {nash_sw}")
rec("SW(Nash (b,a))", 10, nash_sw)
# Uniqueness: enumerate all pure NE
pure_ne = []
for a1 in range(3):
    for a2 in range(3):
        br1 = [i for i in range(3) if U[i,a2,0]==max(U[k,a2,0] for k in range(3))]
        br2 = [j for j in range(3) if U[a1,j,1]==max(U[a1,k,1] for k in range(3))]
        if a1 in br1 and a2 in br2:
            pure_ne.append((A[a1],A[a2]))
print(f"  all pure NE: {pure_ne}")
rec("unique pure Nash {(b,a)}", str([('b','a')]), str(pure_ne))

# Uniqueness among ALL equilibria (pure + mixed): complete support
# enumeration.  For supports (S1, S2), a Nash equilibrium with these supports
# must satisfy, for some v1, v2:
#     U1[i,:] . y  == v1  (i in S1),   <= v1  (i not in S1)
#     x . U2[:,j]  == v2  (j in S2),   <= v2  (j not in S2)
# with x, y probability vectors supported on S1 / S2 -- an LP feasibility
# problem (variables x, y, v1, v2).  Every feasible support pair yields a
# witness NE; the Nash is unique iff all witnesses coincide.
U1, U2 = U[:, :, 0], U[:, :, 1]
witnesses = set()
for k1 in (1, 2, 3):
    for S1 in itertools.combinations(range(3), k1):
        for k2 in (1, 2, 3):
            for S2 in itertools.combinations(range(3), k2):
                A_eq, b_eq, A_ub, b_ub = [], [], [], []
                r = np.zeros(8); r[:3] = 1.0
                A_eq.append(r); b_eq.append(1.0)          # sum x = 1
                r = np.zeros(8); r[3:6] = 1.0
                A_eq.append(r); b_eq.append(1.0)          # sum y = 1
                for i in range(3):
                    r = np.zeros(8); r[3:6] = U1[i, :]; r[6] = -1.0
                    (A_eq if i in S1 else A_ub).append(r)
                    (b_eq if i in S1 else b_ub).append(0.0)
                for j in range(3):
                    r = np.zeros(8); r[:3] = U2[:, j]; r[7] = -1.0
                    (A_eq if j in S2 else A_ub).append(r)
                    (b_eq if j in S2 else b_ub).append(0.0)
                bounds = ([(0.0, None if i in S1 else 0.0) for i in range(3)]
                          + [(0.0, None if j in S2 else 0.0) for j in range(3)]
                          + [(None, None), (None, None)])
                A_ub_m = np.array(A_ub).reshape(len(A_ub), 8)
                A_eq_m = np.array(A_eq).reshape(len(A_eq), 8)
                res = linprog(np.zeros(8), A_ub=A_ub_m, b_ub=np.array(b_ub),
                              A_eq=A_eq_m, b_eq=np.array(b_eq),
                              bounds=bounds, method='highs')
                if res.status == 0:
                    xw = tuple(round(float(v), 6) + 0.0 for v in res.x[:3])
                    yw = tuple(round(float(v), 6) + 0.0 for v in res.x[3:6])
                    witnesses.add((xw, yw))
uniq_ne = sorted(witnesses)
print(f"  support enumeration (pure + mixed): {len(uniq_ne)} distinct NE: {uniq_ne}")
rec("unique Nash over all supports", 1, len(uniq_ne))
rec("the unique NE is the pure (b,a)",
    str([((0.0, 1.0, 0.0), (1.0, 0.0, 0.0))]), str(uniq_ne))

print("\n"+"="*78)
print("CLAIM 3: OPT = (c,c), SW=26, not NE, S=3")
print("="*78)
opt_sw = SW_pure(2,2)
print(f"  SW(c,c) = {opt_sw}")
rec("SW(OPT (c,c))", 26, opt_sw)
# is (c,c) a NE? P1 best response to c: max u1(*,c)=max(15,5,12)=15 at a, not c
br1_to_c = [U[i,2,0] for i in range(3)]
print(f"  P1 u1(*, P2=c) = {br1_to_c} -> argmax = {A[np.argmax(br1_to_c)]} (c is NE only if argmax=c): NOT NE")
opt_s = S_pure(2,2)
print(f"  S(c,c) = B-SW = {B_pure(2,2)} - {opt_sw} = {opt_s}")
rec("S(OPT (c,c))", 3, opt_s)

print("\n"+"="*78)
print("CLAIM 4: trajectory step0 (b,a) SW=10 S=0 F=10")
print("="*78)
s0 = SW_pure(1,0), S_pure(1,0), F_pure(1,0)
print(f"  step0 (b,a): SW={s0[0]} S={s0[1]} F={s0[2]}")
rec("step0 SW", 10, s0[0]); rec("step0 S", 0, s0[1]); rec("step0 F", 10, s0[2])

print("\n"+"="*78)
print("CLAIM 5: step1 (a,a) SW=19 S=2 F=17")
print("="*78)
s1 = SW_pure(0,0), S_pure(0,0), F_pure(0,0)
print(f"  step1 (a,a): SW={s1[0]} S={s1[1]} F={s1[2]}")
rec("step1 SW", 19, s1[0]); rec("step1 S", 2, s1[1]); rec("step1 F", 17, s1[2])

print("\n"+"="*78)
print("CLAIM 6: step2 (a,c) SW=25 S=4 F=21")
print("="*78)
s2 = SW_pure(0,2), S_pure(0,2), F_pure(0,2)
print(f"  step2 (a,c): SW={s2[0]} S={s2[1]} F={s2[2]}")
rec("step2 SW", 25, s2[0]); rec("step2 S", 4, s2[1]); rec("step2 F", 21, s2[2])

print("\n"+"="*78)
print("CLAIM 7: step3 mixed x1=(3/4,0,1/4) P2=c  SW=25.25 S=0.75 F=24.5")
print("="*78)
x = np.array([3/4, 0, 1/4])
# SW = sum_a x_a * SW(a,c)  (P2 pure c)
sw_marg = np.array([SW_pure(i,2) for i in range(3)])
sw3 = float(x @ sw_marg)
print(f"  SW marginal c1=(SW(a,c),SW(b,c),SW(c,c)) = {sw_marg}")
print(f"  SW(x1,c) = x.c1 = {x} . {sw_marg} = {sw3}")
rec("c1=(25,5,26)", (25,5,26), tuple(sw_marg.tolist()))
rec("step3 SW", 25.25, sw3)
# B: BR1 = max_a u1(a,c) (P2 fixed c) = constant in x1
br1 = max(U[i,2,0] for i in range(3))
print(f"  BR1(x1,c)=max_a u1(a,c) = {br1}  (k1)")
rec("k1=max u1(a,c)", 15, br1)
# BR2 = max_{a2} sum_a x_a u2(a, a2)
d12 = U[:,:,1]   # d12[a_i,a_j] = u2(a_i, a_j)  (n=2 -> x_{-12} empty)
print(f"  d12 matrix (=u2):\n{d12}")
print(f"  paper d12 = [[14,13,10],[3,1,0],[2,0,14]]")
rec("d12=u2", [[14,13,10],[3,1,0],[2,0,14]], d12.tolist())
br2_pieces = d12.T @ x   # for each a_j: sum_a x_a u2(a,a_j)
br2 = float(max(br2_pieces))
print(f"  BR2 pieces (per a_j=a,b,c): {br2_pieces} -> BR2 = {br2}")
B3 = br1 + br2
S3 = B3 - sw3
F3 = sw3 - (PAPER_ALPHA - 1.0) * S3
print(f"  B = BR1+BR2 = {br1}+{br2} = {B3}")
print(f"  S = B-SW = {B3}-{sw3} = {S3}")
print(f"  F = SW-S = {sw3}-{S3} = {F3}")
rec("step3 S", 0.75, S3); rec("step3 F", 24.5, F3)
rec("x1=(3/4,0,1/4)", (0.75,0.0,0.25), tuple(x.tolist()))

print("\n"+"="*78)
print("CLAIM 8: LP coefficients c1=(25,5,26), k1=15, d12=u2  [done above]")
print("="*78)

print("\n"+"="*78)
print("CLAIM 9: LP solution x=(3/4,0,1/4) v=11 F=24.5  (solve LP directly)")
print("="*78)
# LP (paper alpha=2): F_2 = alpha*SW - (alpha-1)*B = 2*(25 xa + 5 xb + 26 xc) - (15 + v)
#      max  2*(25 xa + 5 xb + 26 xc) - 15 - v
#      s.t. v >= 14 xa + 3 xb + 2 xc          (a_j=a)
#           v >= 13 xa + 1 xb + 0 xc          (a_j=b)
#           v >= 10 xa + 0 xb + 14 xc         (a_j=c)
#           xa + xb + xc = 1 ;  xa,xb,xc,v >= 0
# Variables: [xa, xb, xc, v]
# linprog minimizes c^T z; objective = -[2*25 xa + 2*5 xb + 2*26 xc - v] + 15(const, drop)
c_obj = np.array([-(2*25), -(2*5), -(2*26), +1.0])   # -2*c1 dot x + v  (minimize)
# Inequalities A_ub z <= b_ub. v - piece >= 0  ->  -piece + v >= 0 -> piece - v <= 0
A_ub = np.array([
    [14, 3, 2, -1],   # 14xa+3xb+2xc - v <= 0
    [13, 1, 0, -1],
    [10, 0, 14, -1],
])
b_ub = np.array([0.0, 0.0, 0.0])
A_eq = np.array([[1.0, 1.0, 1.0, 0.0]])
b_eq = np.array([1.0])
bounds = [(0,None),(0,None),(0,None),(0,None)]
res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
z = res.x
xa,xb,xc,v = z
print(f"  LP status: {res.message}")
print(f"  LP solution: xa={xa:.6f} xb={xb:.6f} xc={xc:.6f} v={v:.6f}")
print(f"  paper:      xa=0.75     xb=0       xc=0.25    v=11")
lp_F = 2*(25*xa+5*xb+26*xc) - 15 - v
print(f"  LP objective F = 2*(25*{xa:.4f}+5*{xb:.4f}+26*{xc:.4f}) -15 - {v:.4f} = {lp_F}")
rec("LP x_a", 0.75, xa); rec("LP x_b", 0.0, xb); rec("LP x_c", 0.25, xc); rec("LP v", 11, v); rec("LP F", 24.5, lp_F)

print("\n"+"="*78)
print("CLAIM 10: two binding epigraph constraints (a_j=a and a_j=c both =11)")
print("="*78)
pieces_at_opt = d12.T @ np.array([xa,xb,xc])
print(f"  pieces at x* (a_j=a,b,c): {pieces_at_opt}")
print(f"  paper: a_j=a -> 11, a_j=b -> 9.75, a_j=c -> 11")
rec("piece a_j=a at x*", 11, pieces_at_opt[0])
rec("piece a_j=c at x*", 11, pieces_at_opt[2])
rec("both a and c bind (=v=11)", True, abs(pieces_at_opt[0]-v)<1e-6 and abs(pieces_at_opt[2]-v)<1e-6)

print("\n"+"="*78)
print("CLAIM 11: a-c edge line search F(p)=21+14p (p<=1/4), 25-2p (p>=1/4), peak p=1/4 F=24.5")
print("="*78)
# x1 = (1-p, 0, p), P2 = c
def F_ac_edge(p):
    sw = 25*(1-p) + 26*p
    br1 = 15.0
    # BR2 = max of three pieces
    p_a = 14*(1-p) + 2*p    # a_j=a
    p_b = 13*(1-p) + 0*p    # a_j=b
    p_c = 10*(1-p) + 14*p   # a_j=c
    br2 = max(p_a, p_b, p_c)
    B = br1 + br2
    S = B - sw
    return sw - S, p_a, p_b, p_c
# closed-form: for p<=1/4 BR2=p_a (14-12p); for p>=1/4 BR2=p_c (10+4p)
ps = np.linspace(0,1,401)
Fvals = np.array([F_ac_edge(p)[0] for p in ps])
pmax = ps[np.argmax(Fvals)]
Fmax = Fvals.max()
print(f"  numeric max over p in [0,1]: p*={pmax:.4f} F*={Fmax:.4f}")
# closed form branches
p_test = np.array([0.0, 0.1, 0.2, 0.25, 0.3, 0.5, 0.75, 1.0])
print(f"  {'p':>6} {'F_numeric':>10} {'21+14p':>9} {'25-2p':>8} {'BR2-piece':>10}")
for p in p_test:
    Fnum, pa, pb, pc = F_ac_edge(p)
    branch_low = 21 + 14*p
    branch_high = 25 - 2*p
    piece = 'a' if pa>=pc else 'c'
    print(f"  {p:6.3f} {Fnum:10.4f} {branch_low:9.4f} {branch_high:8.4f}   {piece}")
# verify the two closed-form branches equal F_numeric on each side of 1/4
ok_low = all(abs(F_ac_edge(p)[0] - (21+14*p)) < 1e-9 for p in [0.0,0.1,0.2,0.24,0.25])
ok_high = all(abs(F_ac_edge(p)[0] - (25-2*p)) < 1e-9 for p in [0.25,0.3,0.5,0.75,1.0])
print(f"  F(p)==21+14p for p<=1/4: {ok_low}")
print(f"  F(p)==25-2p  for p>=1/4: {ok_high}")
rec("F(p)=21+14p for p<=1/4", True, ok_low)
rec("F(p)=25-2p for p>=1/4", True, ok_high)
F_at_quarter = F_ac_edge(0.25)[0]
print(f"  F(1/4) = {F_at_quarter}")
rec("F(1/4)=24.5 peak", 24.5, F_at_quarter)
# verify 1/4 is the kink: piece a == piece c at p=1/4
pa_q, pc_q = F_ac_edge(0.25)[1], F_ac_edge(0.25)[3]
print(f"  at p=1/4: piece a={pa_q}  piece c={pc_q}  (equal => kink/indifference)")
rec("kink at p=1/4 (piece a == piece c)", 11.0, pa_q)

print("\n"+"="*78)
print("CLAIM 12: three pure vertices F=(21,-8,23)")
print("="*78)
for a1, name in [(0,'a'),(1,'b'),(2,'c')]:
    Fv = F_pure(a1, 2)   # P2=c
    sw = SW_pure(a1,2); S = S_pure(a1,2)
    print(f"  F({name},c) = SW({sw}) - S({S}) = {Fv}")
rec("F(a,c) vertex", 21, F_pure(0,2))
rec("F(b,c) vertex", -8, F_pure(1,2))
rec("F(c,c) vertex", 23, F_pure(2,2))

print("\n"+"="*78)
print("CLAIM 13: OPT F=23 < 24.5 (OPT not F_alpha-max)")
print("="*78)
F_opt = F_pure(2,2)
print(f"  F(OPT=(c,c)) = {F_opt}  ; F(WSE)=24.5  -> {F_opt < 24.5}")
rec("F(OPT)=23", 23, F_opt)
rec("F(OPT)<F(WSE)", True, F_opt < 24.5)

print("\n"+"="*78)
print("CLAIM 14: 95.3% SW gap recovery = (25.25-10)/(26-10)")
print("="*78)
recovery = (sw3 - SW_pure(1,0)) / (SW_pure(2,2) - SW_pure(1,0))
print(f"  (SW_WSE - SW_Nash)/(SW_OPT - SW_Nash) = ({sw3}-{SW_pure(1,0)})/({SW_pure(2,2)}-{SW_pure(1,0)}) = {recovery} = {recovery*100:.3f}%")
rec("95.3% SW recovery", 0.953, recovery, tol=1e-3)

print("\n"+"="*78)
print("CLAIM 15: subsidy cost (alpha-1)S = 0.75 = 25.25-24.5")
print("="*78)
subsidy_cost = (PAPER_ALPHA - 1) * S3
gap = sw3 - F3
print(f"  (alpha-1)*S = (2-1)*{S3} = {subsidy_cost}")
print(f"  SW_WSE - F_WSE = {sw3} - {F3} = {gap}")
print(f"  equal: {abs(subsidy_cost - gap) < 1e-9}")
rec("subsidy cost (alpha-1)S=0.75", 0.75, subsidy_cost)
rec("subsidy cost == SW-F gap", True, abs(subsidy_cost - gap) < 1e-9)

print("\n"+"="*78)
print("CLAIM 16: WSE is not NE (P1 wants to revert to a; S=0.75)")
print("="*78)
# At the WSE x1=(3/4,0,1/4), P2=c: P1's expected utility per pure action
u1_pure_at_se = [U[i,2,0] for i in range(3)]   # P2 pure c
print(f"  P1 u1(*, c) = {u1_pure_at_se} -> best is a (15), not the mix's support {{a,c}}")
# P1's expected utility of the mix vs pure a:
u1_mix = x @ np.array(u1_pure_at_se)
print(f"  P1 E[u1] under mix = {u1_mix}; BR1 = 15 (deviate to a) -> S>0 confirms not NE")
rec("WSE not NE (BR1> E[u1] under mix)", True, 15 > u1_mix)

print("\n"+"="*78)
print("SUMMARY")
print("="*78)
npass = sum(1 for *_, ok in results if ok)
nfail = sum(1 for *_, ok in results if not ok)
print(f"  {npass}/{len(results)} PASS, {nfail} FAIL")
print("-"*78)
for label, paper, computed, ok in results:
    flag = "PASS" if ok else "FAIL"
    print(f"  [{flag}] {label:40s}  paper={paper!s:18s} computed={computed!s}")

print()
print("ALL CHECKS PASSED" if nfail == 0 else f"{nfail} CHECK(S) FAILED")
sys.exit(0 if nfail == 0 else 1)
