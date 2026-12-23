<h1 align="center">
  The Welfare-Stability Equilibrium<br>
  <sub>Escaping the Prisoner's Dilemma via Individual Subsidies</sub>
</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.37030"><img src="https://img.shields.io/badge/arXiv-2612.37030-b31b1b.svg" alt="arXiv"></a>
  <a href="MANUAL.md"><img src="https://img.shields.io/badge/Docs-Reference%20Manual-0969da.svg" alt="Reference Manual"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2da44e.svg" alt="License: MIT"></a>
</p>

## Motivation

In the Prisoner's Dilemma below, mutual cooperation pays $(-5, -5)$ (welfare $-10$) and mutual defection pays $(-9, -9)$ (welfare $-18$), while unilateral defection pays $0$ to the defector and $-15$ to the cooperator. Because defecting always pays more ($0 > -5$ and $-9 > -15$), rational play gets stuck at mutual defection and loses $8$ units of social welfare.

The same gap between stability and welfare arises in peak electricity demand, traffic routing, and online platforms: a coordinator can offer **voluntary rebates**, but cannot levy coercive fines.

> **If a coordinator can pay players just enough to offset their temptation to deviate, which outcomes are actually worth paying for, and how do we find them?**

![Nash equilibrium vs. Welfare-Stability Equilibrium in the Prisoner's Dilemma](fig/pd_roles.png)

## Objective and subsidy protocol

In a finite $n$-player game with product mixed profile $x = (x_1, \ldots, x_n) \in \mathcal{X} = \prod_i \Delta(A_i)$, let $\mathrm{SW}(x) = \sum_{i=1}^n u_i(x)$ be expected social welfare, $BR_i(x_{-i}) = \max_{a_i' \in A_i} u_i(a_i', x_{-i})$ be player $i$'s best-response value, and $B(x) = \sum_{i=1}^n BR_i(x_{-i})$. Offsetting every player's unilateral deviation gain requires the **minimal stabilizing subsidy**

$$
R(x) = B(x) - \mathrm{SW}(x) = \sum_{i=1}^n \bigl(BR_i(x_{-i}) - u_i(x)\bigr) \ge 0,
$$

which equals $0$ if and only if $x$ is a Nash equilibrium.

Because transfers are redistributed rather than burned, society only loses the excess burden of raising public funds, captured by the marginal cost of public funds (MCPF) $\alpha \ge 1$ (empirically $\alpha \in [1.1, 1.5]$). This gives the baseline ($\eta = 0$) net social value:

$$
F_\alpha^0(x) = \mathrm{SW}(x) - (\alpha - 1) R(x) = \alpha \mathrm{SW}(x) - (\alpha - 1) B(x).
$$

To enforce both compliance and profile selection, the coordinator commits to a bonus scale $\eta > 0$ with $n \eta (\alpha - 1) < 1$. Each player privately receives an independent action draw $r_i \sim x_i$; after observing the played action $a_i$, the coordinator pays

$$
t_i(r_i, a_i; x) = \mathbf{1}[a_i = r_i] \Bigl( BR_i(x_{-i}) - u_i(r_i, x_{-i}) + \eta \bigl(F_\alpha^0(x) + C_\alpha + 1\bigr) \Bigr),
$$

where the public shift constant

$$
C_\alpha = (\alpha - 1) \sum_{i=1}^n \overline{u}_i - \alpha \sum_{i=1}^n \underline{u}_i \qquad (\underline{u}_i \le u_i(a) \le \overline{u}_i)
$$

guarantees $F_\alpha^0(x) + C_\alpha + 1 \ge 1$, so the compliance bonus is strictly positive ($\ge \eta > 0$, never a fine) at every profile.

Under full compliance ($a_i = r_i$), total expected payouts are $S(x) = R(x) + n \eta (F_\alpha^0(x) + C_\alpha + 1)$. Charging the MCPF deadweight loss $(\alpha - 1)$ on $S(x)$ gives the exact **net social value**:

$$
F_\alpha(x) = \mathrm{SW}(x) - (\alpha - 1) S(x) = \bigl(1 - n \eta (\alpha - 1)\bigr) F_\alpha^0(x) - n \eta (\alpha - 1)(C_\alpha + 1).
$$

Because $1 - n \eta (\alpha - 1) > 0$, $F_\alpha$ is a strictly positive affine transformation of $F_\alpha^0$ (sharing the exact same maximizers and equilibria, independent of $\eta$ and $C_\alpha$) and converges to $F_\alpha^0$ as $\eta \to 0^+$.

A **Welfare-Stability Equilibrium (WSE)** is a profile $x \in \mathcal{X}$ from which no single player can unilaterally increase $F_\alpha$:

$$
F_\alpha(x_i', x_{-i}) \le F_\alpha(x) \qquad \text{for all } i \text{ and all } x_i' \in \Delta(A_i).
$$

Setting $\alpha = 1$ maximizes welfare ($F_1 = \mathrm{SW}$); sending $\alpha \to \infty$ recovers Nash.

Why do self-interested players follow this? Under $t_i$, complying with $r_i$ yields expected payoff

$$
U_i(x) = BR_i(x_{-i}) + \eta \bigl(F_\alpha^0(x) + C_\alpha + 1\bigr),
$$

strictly beating any non-compliant action, which forfeits $t_i$ and pays at most $BR_i(x_{-i})$ (**Lemma 1**). Moreover, since $BR_i(x_{-i})$ does not depend on $x_i$, unilateral strategy changes satisfy $\Delta U_i = \eta \Delta F_\alpha^0 = \frac{\eta}{1 - n \eta (\alpha - 1)} \Delta F_\alpha$: strategy selection over $\mathcal{X}$ is an **exact potential game** whose Nash equilibria are *literally* the WSEs (**Theorem 3**). Unlike $k$-implementation (which fixes a target in advance), WSE endogenously selects which outcome is worth buying.

![WSE landscape across alpha in the Prisoner's Dilemma](fig/wse_motivation.png)

In the Prisoner's Dilemma, stabilizing $(C, C)$ costs $R = 10$ to gain $8$ in welfare. When public funds are cheap ($\alpha = 1.2$), only $(C, C)$ is a WSE; at $\alpha^* = 1.8$, the deadweight loss $(\alpha - 1) \cdot 10 = 8$ cancels the welfare gain; for $\alpha > 1.8$, staying at Nash is genuinely optimal.

## Computation: Lemma 5 (Block concavity) and `BlockAscent`

Computing an approximate Nash equilibrium is PPAD-complete, whereas an approximate WSE is polynomial-time. The structural reason is **block concavity**:

> **Lemma 5 (Block concavity).** For any fixed $x_{-i}$, $\alpha \ge 1$, and $\eta > 0$ with $n \eta (\alpha - 1) < 1$, the map $x_i \mapsto F_\alpha(x_i, x_{-i})$ is **concave** on $\Delta(A_i)$.

**Proof.** Fix $x_{-i}$ and examine the two terms of $F_\alpha^0 = \alpha \mathrm{SW} - (\alpha - 1) B$ as functions of $x_i$:

**1. Welfare is linear.** Because players randomize independently,

$$
\mathrm{SW}(x_i, x_{-i}) = \sum_{a_i \in A_i} x_i(a_i) c_i(a_i), \qquad c_i(a_i) = \mathbb{E}_{x_{-i}}[\mathrm{SW}(a_i, x_{-i})].
$$

**2. Total best-response value is convex.** In $B(x_i, x_{-i}) = BR_i(x_{-i}) + \sum_{j \neq i} BR_j(x_i, x_{-ij})$, player $i$'s term $BR_i(x_{-i})$ is constant in $x_i$. Every opponent $j \neq i$ has

$$
BR_j(x_i, x_{-ij}) = \max_{a_j \in A_j} \sum_{a_i \in A_i} x_i(a_i) d_{ij}(a_i, a_j), \qquad d_{ij}(a_i, a_j) = \mathbb{E}_{x_{-ij}}[u_j(a_j, a_i, x_{-ij})],
$$

a pointwise maximum of $|A_j|$ linear functions of $x_i$, hence convex and piecewise-linear.

**3. Subtracting gives concavity.** Since $\alpha \ge 1$, $F_\alpha^0(\cdot, x_{-i})$ is linear minus convex, hence concave and piecewise-linear on $\Delta(A_i)$. Positive affine scaling by $1 - n \eta (\alpha - 1) > 0$ preserves concavity for $F_\alpha(\cdot, x_{-i})$. $\square$

**From Lemma 5 to `BlockAscent`.** Replacing each opponent's $BR_j$ with an epigraph variable $v_j$ solves $\max_{x_i \in \Delta(A_i)} F_\alpha(x_i, x_{-i})$ via a single exact linear program:

$$
\max_{x_i \in \Delta(A_i), v} \quad \alpha \sum_{a_i \in A_i} x_i(a_i) c_i(a_i) - (\alpha - 1) \left( BR_i(x_{-i}) + \sum_{j \neq i} v_j \right)
$$

subject to

$$
v_j \ge \sum_{a_i \in A_i} x_i(a_i) d_{ij}(a_i, a_j) \qquad (\forall j \neq i, \quad \forall a_j \in A_j).
$$

- **Compact and exact:** $|A_i| + (n - 1)$ variables and $\sum_{j \neq i} |A_j| + 1$ constraints (independent of the joint action count $\prod_k |A_k|$), capturing interior mixed optima that pure best-response checks miss.
- **Polynomial-time convergence:** Cycling this step (**`BlockAscent`**, accepting updates with $\Delta F_\alpha > \varepsilon$; or 1-D bisection in continuous games) strictly ascends the bounded potential $F_\alpha$ and reaches an $\varepsilon$-WSE in $O(n^2 / \varepsilon)$ LPs for $[0, 1]$ payoffs and fixed $\alpha$.
- **Welfare non-regression:** Starting from any Nash equilibrium $x_{\mathrm{NE}}$ guarantees $\mathrm{SW}(\hat{x}) \ge \mathrm{SW}(x_{\mathrm{NE}})$, since $R(x_{\mathrm{NE}}) = 0$ and $R(\hat{x}) \ge 0$.

## Quick start

```bash
pip install -r requirements.txt
python3 exp2_matrix_demo.py   # 3x3 worked example (Table 2)
python3 run_dr_scaling.py     # demand-response scaling (Table 3)
```

For full usage, script-to-artifact mappings, parameters, and expected outputs, see **[`MANUAL.md`](MANUAL.md)**.

## Citation

```bibtex
@misc{cai2026wse,
  title         = {The Welfare-Stability Equilibrium: Escaping the Prisoner's Dilemma via Individual Subsidies},
  author        = {Cai, Huaiguang},
  year          = {2026},
  eprint        = {2612.37030},
  archivePrefix = {arXiv},
  primaryClass  = {cs.GT},
  url           = {https://arxiv.org/abs/2612.37030}
}
```

Released under the [MIT License](LICENSE).
