# Subsidized Equilibrium — reference implementation

Reference implementation for the experiments in **"The Subsidized
Equilibrium: Escaping the Prisoner's Dilemma via Individual Subsidies"**
(the AAMAS 2027 submission, anonymous during double-blind review). It
reproduces the paper's Experiments 2 and 3 and both figures. Experiment 1
(Braess) is closed-form in the paper appendix; this package ships only its
game definition. The solver is BlockAscent (Algorithm 1), a
block-coordinate ascent on `F_alpha` whose coordinate step is an LP for
finite games and a one-dimensional solve (bisection) for the continuous
demand-response game.

## α convention

The code uses the paper's α throughout: `F_alpha = SW − (α−1)·S` with
α ≥ 1. α = 1 is frictionless transfers (`F_1 = SW`, the welfare optimum);
α → ∞ recovers Nash. Experiments 2 and 3 use α = 2, so `F_2 = SW − S`.
Every `alpha` argument in this package is this paper α — there is no
separate engine parameter.

## Quickstart

Run from the repository root:

```bash
pip install -r requirements.txt

# Exp 2: BlockAscent trajectory on a 2x3x3 matrix  (table tab:demo3_traj)
python3 exp2_matrix_demo.py

# Exp 3: demand-response scaling                    (table tab:dr_scaling)
python3 run_dr_scaling.py

# Figures (write to ./fig/)
python3 plot_braess_network.py     # fig:braess_network
python3 plot_pd_falpha_3d.py       # fig:se_motivation
```

Optional verifiers (not required for the paper tables): `exp2_lp_verify.py`
re-derives every Exp 2 number from scratch; `verify_dr_closed_forms.py`
re-derives the DR Nash/OPT/B/S closed forms and the n-collapse medians (the
SE-side table numbers come from rerunning `run_dr_scaling.py`):

```bash
python3 exp2_lp_verify.py          # re-solves the Exp 2 coordinate LP from scratch
python3 verify_dr_closed_forms.py  # checks DR Nash/OPT/B/S/gradient closed forms vs the code
```

`results/dr_scaling.csv` is shipped, so the Exp 3 table can be checked
without rerunning the sweep. The two figure PDFs under `fig/` are also
shipped; they are the exact files the paper includes.

## Artifact → script → output

| Paper artifact | tex label | Script | Output |
|---|---|---|---|
| Exp 1 Braess (closed-form SE) | `sec:braess` / `app:braess` | `braess_game.py` (game def only) | — |
| Exp 2 matrix trajectory | `tab:demo3_traj` | `exp2_matrix_demo.py` | stdout: 28 self-checks |
| Exp 3 DR scaling | `tab:dr_scaling` | `run_dr_scaling.py` | `results/dr_scaling.csv` |
| Braess network diagram | `fig:braess_network` | `plot_braess_network.py` | `fig/braess_network.{pdf,png}` |
| SE motivation (PD 3D) | `fig:se_motivation` | `plot_pd_falpha_3d.py` | `fig/SE_3D_across_alpha.{pdf,png}` |

## Parameters

| Parameter | Value | Where |
|---|---|---|
| Paper α | 2.0 (`F_2 = SW − S`) | Exp 2, Exp 3 |
| BlockAscent ε (Exp 2) | 1e-8 | `exp2_matrix_demo.py` |
| BlockAscent ε (Exp 3) | 1e-7 | `run_dr_scaling.py` |
| DR seeds | 5 (0..4) | per `n` |
| DR `n` | {10, 20, 100} | `run_dr_scaling.py` |
| ω_i (value of consumption) | `U[8, 12]` | `draw_coeffs` |
| γ_i (private-value concavity) | `U[0.5, 1.5]` | `draw_coeffs` |
| DR load-coupling / intercept | `a = b = 1.0` | `A_PAR`, `B_PAR` |
| PD break-even α* | 1.8 | `plot_pd_falpha_3d.py` |
| PD local-SE threshold α_min(D,D) | 1.5 | `plot_pd_falpha_3d.py` |
| PD degenerate-SE absorption α | 2.25 | `plot_pd_falpha_3d.py` |
| 3D α panels | {1.2, 1.5, 1.8, 2.0} | `plot_pd_falpha_3d.py` |

## Expected outputs

**Exp 2 (`exp2_matrix_demo.py`):** prints the BlockAscent trajectory
`(b,a) → (a,a) → (a,c) → (3/4,0,1/4 ; c)` and 28 self-checks, ending with
`ALL CHECKS PASSED`. Key values: Nash W=10 S=0 F=10; SE W=25.25 S=0.75 F=24.5;
OPT (c,c) W=26 F=23 (OPT is not the F_alpha-maximizer); SW-gap recovery 95.3%;
3 accepted steps; converged.

**Exp 3 (`run_dr_scaling.py`):** writes 15 rows to `results/dr_scaling.csv`
and prints three audits (`S(Nash)=0`, `SW(Nash) ≤ SW(SE) ≤ SW(OPT)`,
`F_2(SE) ≥ F_2(Nash)`), all `ALL OK`. Medians over the 5 seeds:

| n | SW_NE/OPT | F_SE/OPT | steps | time |
|---|---|---|---|---|
| 10 | 0.55 | 0.71 | 3021 | 1.7 s |
| 20 | 0.41 | 0.57 | 7771 | 5.7 s |
| 100 | 0.21 | 0.32 | 24709 | 39.7 s |

All 15/15 runs converge; `alpha_min = inf` for every instance (the Nash
profile is never an SE in this DR game, at any finite α).

**Figures:** each plot script creates `fig/<name>.{pdf,png}`. `fig:se_motivation`
shows the PD F_α surface at α = 1.2, 1.5, 1.8, 2.0 (all inside [1, 2]):
(C,C) is the only local SE below α_min = 1.5, (D,D) becomes a local SE at
α = 1.5, and the global SE switches from (C,C) to the NE (D,D) at α* = 1.8;
a degenerate mixed SE (hollow star) appears on the diagonal for 1.5 < α < 2.25.

## Directory layout

```
README.md, requirements.txt, LICENSE, CITATION.cff
exp2_matrix_demo.py        Exp 2 reproducer (tab:demo3_traj)
exp2_lp_verify.py          independent LP re-solve of every Exp 2 claim
run_dr_scaling.py          Exp 3 (continuous DR, BlockAscent, α=2)
verify_dr_closed_forms.py  DR closed-form verifier
plot_braess_network.py     fig:braess_network
plot_pd_falpha_3d.py       fig:se_motivation
algorithms/                BlockAscent (Algorithm 1) + primitives
  block_ascent.py          block-coordinate ascent + coordinate LP
  core.py                  SW, B, S, F_alpha, alpha_min, LP coefficients
braess_game.py             Braess congestion game (Exp 1 game definition)
network_se.py              polymatrix SE engine (used by plot_pd_falpha_3d for the 2-player PD)
results/
  dr_scaling.csv           shipped Exp 3 table (15 rows)
fig/                       figure outputs (shipped; regenerated by the plot scripts)
```

## Conventions

- **BlockAscent** = block-coordinate ascent on `F_alpha` (Algorithm 1). For
  finite games the coordinate step solves an LP (`solve_coordinate_lp` via
  `scipy.optimize.linprog`); for the continuous DR game it is a 1-D
  concave maximization solved by bisection on `dF/dx_i`
  (see `run_dr_scaling.py`).
  `F_alpha` is a Lyapunov function: it strictly increases on every accepted
  step, so BlockAscent terminates at an ε-subsidized equilibrium.
- **B is faithful:** `BR_i = max_{x_i ≥ 0} u_i` with the non-negativity clip.
  `S = B − SW ≥ 0`, and `S = 0` iff the profile is Nash in the eta->0 core
  form (the paid subsidy at Nash is n·eta).
- Layout in one sentence: the repository root holds everything you run
  (experiment scripts, plot scripts, and the two game-definition modules
  `braess_game.py` and `network_se.py`); `algorithms/` is the solver library
  (paper Algorithm 1); `results/` and `fig/` hold the shipped paper
  artifacts. The experiment scripts insert their own directory on
  `sys.path`, so they run whether invoked from the repository root or from
  a parent directory.

## License

MIT (see `LICENSE`). If you use this code, please cite both the software
(`CITATION.cff`) and the paper.
