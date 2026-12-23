# The Welfare-Stability Equilibrium

**Escaping the Prisoner's Dilemma via Individual Subsidies**

[arXiv:2612.37030](https://arxiv.org/abs/2612.37030) · [PDF (`main.pdf`)](main.pdf) · [Full Reference Manual (`MANUAL.md`)](MANUAL.md)

---

## Motivation

In the Prisoner's Dilemma below, mutual cooperation pays $(-5, -5)$ (welfare $-10$) and mutual defection pays $(-9, -9)$ (welfare $-18$), while unilateral defection pays $0$ to the defector and $-15$ to the cooperator. Because defecting always pays more ($0 > -5$ and $-9 > -15$), rational play gets stuck at mutual defection and loses $8$ units of social welfare.

The same gap between stability and welfare arises in peak electricity demand, traffic routing, and online platforms: a coordinator can offer **voluntary rebates**, but cannot levy coercive fines.

> **If a coordinator can pay players just enough to offset their temptation to deviate, which outcomes are actually worth paying for, and how do we find them?**

![Nash equilibrium vs. Welfare-Stability Equilibrium in the Prisoner's Dilemma](fig/pd_roles.png)

## The idea

The coordinator publicly commits to a conditional subsidy rule: any complying player has their unilateral deviation gain reimbursed (plus a vanishing bonus $\eta > 0$), making compliance a best response at minimal total subsidy $R(x)$.

Because transfers are redistributed rather than burned, society only loses the **excess burden of raising public funds**, captured by the marginal cost of public funds (MCPF) $\alpha \ge 1$ (empirically $\alpha \approx 1.1$–$1.5$). Net social value is:

$$
F_\alpha(x) = \mathrm{SW}(x) - (\alpha - 1) S(x) \qquad (\to \mathrm{SW}(x) - (\alpha - 1) R(x) \text{ as } \eta \to 0^+)
$$

A **Welfare-Stability Equilibrium (WSE)** is a profile $x$ from which no single player can unilaterally increase $F_\alpha$. Setting $\alpha = 1$ maximizes welfare; $\alpha \to \infty$ recovers Nash.

![WSE landscape across alpha in the Prisoner's Dilemma](fig/wse_motivation.png)

In the Prisoner's Dilemma, stabilizing $(C, C)$ costs $R = 10$ to gain $8$ in welfare. When public funds are cheap ($\alpha = 1.2$), only $(C, C)$ is a WSE; at $\alpha^* = 1.8$, the deadweight loss $(\alpha - 1)\cdot 10 = 8$ cancels the welfare gain; for $\alpha > 1.8$, staying at Nash is genuinely optimal.

## Why players follow it, and how to compute it

Players do not act altruistically. Adding the tiny bonus proportional to $F_\alpha$ locks two layers together: complying with the chosen profile is a strict best response, and strategy selection becomes an **exact potential game** with potential $F_\alpha$, so its Nash equilibria are *literally* the WSEs. Unlike $k$-implementation (which fixes a target like $(C, C)$ in advance), WSE endogenously decides which target is worth buying.

That potential structure also makes WSE easy to compute. Unlike finding an approximate Nash equilibrium (PPAD-complete), an approximate WSE is a block-coordinate maximum: **`BlockAscent`** optimizes one player's mixed strategy at a time via a small linear program (or 1-D bisection in continuous games), reaches an $\varepsilon$-WSE in polynomial time, and **never degrades welfare** when initialized at Nash.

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
