# Welfare-Stability Equilibrium (WSE) — Reference Manual

For the paper overview and motivation, see [README.md](README.md).

Reference implementation of **BlockAscent** (Algorithm 1) and the experiments in the paper
**"The Welfare-Stability Equilibrium: Escaping the Prisoner's Dilemma via Individual
Subsidies"** (2026; [arXiv:2612.37030](https://arxiv.org/abs/2612.37030)). It reproduces the paper's worked example (Section 7.2,
Table 2), the demand-response case study (Section 7.3, Table 3), the random-game local-WSE
scan (Appendix C.7, Figure 4), and all four figures. The Braess case study (Section 7.1)
is closed-form in the paper appendix; this repository includes only its game definition.
The solver, BlockAscent, is a block-coordinate ascent on the baseline objective `F_alpha^0`
whose coordinate step is an LP for finite games and a one-dimensional solve (bisection)
for the continuous demand-response game.

## The α convention

The code uses the paper's α throughout: it computes the paper's baseline objective
`F_alpha^0 = SW − (α−1)·R` with α ≥ 1, where `R = B − SW` (the code's `S`) is the total
exploitability. By the paper's affine identity (eq. (7)), `F_alpha` is a strictly positive
affine transformation of `F_alpha^0` for every valid bonus scale η > 0, so the two share
all maximizers and WSE thresholds. α = 1 is the frictionless-subsidy case (`F_1 = SW`,
the welfare optimum); α → ∞ recovers Nash. The worked example and the demand-response case
study use α = 2, so `F_2^0 = SW − R`. Every `alpha` argument in this repository is this
paper α — there is no separate engine parameter.

## Installation

CPU only, no GPU or compiled extensions:

```bash
pip install -r requirements.txt
```

One system tool is additionally required for a single figure: `plot_pd_roles_schematic.py`
(Figure 1) writes an SVG master and converts it to PDF with
[rsvg-convert](https://librsvg.sourceforge.io/) — `brew install librsvg` on macOS or
`apt-get install librsvg2-bin` on Debian/Ubuntu. Every other script needs only the pip
dependencies above.

## Quickstart

Run from the repository root:

```bash
# Worked example (Sec. 7.2): BlockAscent 2x3x3 trajectory (Table 2)
python3 exp2_matrix_demo.py

# DR case study (Sec. 7.3): demand-response scaling (Table 3)
python3 run_dr_scaling.py

# Random-game local-WSE scan (App. C.7): full sweep ~20 min (Pool(6))
# python3 random_games/run_sweep.py
# Uniform-start BlockAscent on the same games (App. C.7): ~10 s
# python3 random_games/uniform_init_sweep.py
# Aggregation only (results included): prints every number quoted in App. C.7
python3 random_games/aggregate.py

# Max-SW CCE benchmark on the same games (App. C.7, Figure 4 violin):
# anchors + 4000-game sweep, ~10 s, writes random_games/results_cce.csv
python3 random_games/cce_sweep.py

# Figures (write to ./fig/)
python3 plot_braess_network.py     # Figure 3
python3 plot_pd_falpha_3d.py       # Figure 2
python3 plot_pd_roles_schematic.py # Figure 1 (needs rsvg-convert, see Installation)
python3 plot_welfare_ratios.py     # Figure 4
```

Optional verifiers (not required for the paper tables): `exp2_lp_verify.py` re-derives
every worked-example number from scratch; `verify_dr_closed_forms.py` re-derives the DR
Nash/OPT/B/S closed forms and the n-collapse medians (the WSE-side table numbers come from
rerunning `run_dr_scaling.py`); `verify_exact_dr.py` checks the demand-response appendix
claims (DR uniqueness and global optimality) and, as extra checks beyond the paper, the
homogeneous-instance closed forms and their large-n collapse:

```bash
python3 exp2_lp_verify.py          # re-solves the worked-example coordinate LP
python3 verify_dr_closed_forms.py  # checks DR Nash/OPT/B/S/gradient closed forms vs the code
python3 verify_exact_dr.py         # checks the demand-response appendix claims
python3 ce_exp2_pd.py              # CE/CCE benchmarks, worked example + PD (Appendix D)
python3 verify_dr_opt_baseline.py  # L-BFGS-B baseline vs BlockAscent (Sec. 7.3)
python3 random_games/cce_vs_ne_check.py  # CCE vs NE: Chicken + exact support enumeration + 3p grid
```

Everything is CPU-only and light: the worked-example reproducer, its LP verifier, and all
four figure scripts finish in seconds, and the full DR sweep (15 runs) in about four
minutes, on an Apple M-series laptop (16 GB RAM, macOS arm64, Python 3.13.5, library
floors in `requirements.txt`).

The result CSVs under `results/` and `random_games/` are committed, so every paper table
can be checked without rerunning the sweeps. The four figure PDFs under `fig/` are also
committed; they are the exact files the paper includes.

## Script → paper artifact

| Paper artifact | Script | Output |
|---|---|---|
| Braess case study, closed-form WSE (Sec. 7.1) | `braess_game.py` (game def only) | — |
| Worked-example matrix trajectory (Sec. 7.2, Table 2) | `exp2_matrix_demo.py` | stdout: 28 self-checks |
| DR scaling (Sec. 7.3, Table 3) | `run_dr_scaling.py` | `results/dr_scaling.csv` |
| Local WSE on random games, Nash + uniform starts (App. C.7) | `random_games/run_sweep.py`, `random_games/uniform_init_sweep.py` | `random_games/results_part{A,B,C}.csv`, `random_games/results_uniform.csv` |
| Max-SW CCE benchmark, free-device violin (App. C.7, Fig. 4) | `random_games/cce_sweep.py` | `random_games/results_cce.csv` |
| CE/CCE benchmarks (worked example, PD) (App. D) | `ce_exp2_pd.py` | `results/ce_results.txt` |
| DR direct-optimizer baseline (Sec. 7.3, text) | `verify_dr_opt_baseline.py` | stdout |
| Braess network diagram (Fig. 3) | `plot_braess_network.py` | `fig/braess_network.{pdf,png}` |
| WSE motivation, PD F_α surface (Fig. 2) | `plot_pd_falpha_3d.py` | `fig/wse_motivation.{pdf,png}` |
| PD roles schematic (Fig. 1) | `plot_pd_roles_schematic.py` | `fig/pd_roles.{svg,pdf,png}` (SVG master, PDF via rsvg-convert) |
| Welfare-ratio violin grid (App. C.7, Fig. 4) | `plot_welfare_ratios.py` | `fig/welfare_ratios.{pdf,png}` |

## Parameters

| Parameter | Value | Where |
|---|---|---|
| Paper α | 2.0 (`F_2 = SW − S`) | worked example, DR case study |
| BlockAscent ε (worked example) | 1e-8 | `exp2_matrix_demo.py` |
| BlockAscent ε (DR) | 1e-7 | `run_dr_scaling.py` |
| DR seeds | 5 (0..4) | per `n` |
| DR `n` | {10, 20, 100} | `run_dr_scaling.py` |
| ω_i (value of consumption) | `U[8, 12]` | `draw_coeffs` |
| γ_i (private-value concavity) | `U[0.5, 1.5]` | `draw_coeffs` |
| DR load-coupling / intercept | `a = b = 1.0` | `A_PAR`, `B_PAR` |
| PD break-even α* | 1.8 | `plot_pd_falpha_3d.py` |
| PD local-WSE threshold α_min(D,D) | 1.5 | `plot_pd_falpha_3d.py` |
| PD interior mixed-WSE window (upper end, where it merges into (C,C)) | 2.25 | `plot_pd_falpha_3d.py` |
| 3D α panels | {1.2, 1.5, 1.8, 2.0} | `plot_pd_falpha_3d.py` |
| Random-game α grid | {1.1, 1.5, 2.0} | `random_games/run_sweep.py` |
| Random-game counts | 2000 (2×2 U[0,1]) + 500 (Gaussian); 1000 each (3×3, 3p2a) | `random_games/run_sweep.py` |
| Random-game BlockAscent ε | 1e-10 | `random_games/run_sweep.py` |
| Uniform start | barycenter, 1/m per action | `random_games/uniform_init_sweep.py` |

## Expected outputs

**Worked example (`exp2_matrix_demo.py`):** prints the BlockAscent trajectory
`(b,a) → (a,a) → (a,c) → (3/4,0,1/4 ; c)` and 28 self-checks, ending with
`ALL CHECKS PASSED`. Key values: Nash W=10 S=0 F=10; WSE W=25.25 S=0.75 F=24.5;
OPT (c,c) W=26 F=23 (OPT is not the F_alpha-maximizer); SW-gap recovery 95.3%;
3 accepted steps; converged.

**DR case study (`run_dr_scaling.py`):** writes 15 rows to `results/dr_scaling.csv`
and prints three audits (`S(Nash)=0`, `SW(Nash) ≤ SW(WSE) ≤ SW(OPT)`,
`F_2(WSE) ≥ F_2(Nash)`), all `ALL OK`. Medians over the 5 seeds:

| n | SW_NE/OPT | SW_WSE/OPT | S(WSE) | F_WSE/OPT | steps | time |
|---|---|---|---|---|---|---|
| 10 | 0.55 | 0.80 | 2.33 | 0.71 | 3021 | 1.7 s |
| 20 | 0.41 | 0.67 | 2.57 | 0.57 | 7771 | 5.7 s |
| 100 | 0.21 | 0.40 | 2.29 | 0.32 | 24,709 | 39.7 s |

All 15/15 runs converge; `alpha_min = inf` for every instance (the Nash
profile is never a WSE in this DR game, at any finite α).

**Random-game scan (`random_games/`, Appendix C.7):** the sweep writes
`results_partA.csv` (7500 rows), `results_partB.csv` (6000), and
`results_partC.csv` (2500); `uniform_init_sweep.py` adds
`results_uniform.csv` (12000 rows, ~10 s: BlockAscent from the uniform
mixed profile on the same 4000 uniform games at the same three α,
every endpoint LP-certified, 0 LP failures); `aggregate.py` prints every
number quoted in the appendix. In the coordinator's units (Figure 4,
`plot_welfare_ratios.py`), F_α at Nash / the welfare-maximizing CCE /
the Nash-started local WSE / the uniform-started local WSE as a share
of the welfare optimum (max SW over pure profiles, exact): the NE
median is 1 (0.955 in the three-player class) with 10th percentile 0.70
and 30–41% of games below 0.9; the Nash-started local WSE keeps the
median at 0.98 or above with 10th percentile at least 0.80 and 5–24%
below 0.9 (F(local) ≥ F(NE) in every game, the largest drop over all
12,000 runs being 4e-12, solver noise). The uniform start shows how
much the endpoint depends on the initialization: the two runs end at
different values of F_α in 12–37% of games (uniform nets more F_α in
5–14%, less in 6–27%), and the Nash start is the better default — its
median is at least the uniform start's in every (class, α) cell
(uniform medians 0.95–1.00, 10th percentiles 0.75–0.97), it is ahead on
average in seven of the nine cells by up to 4.0 points of the optimum
(the uniform start leads by at most 0.2 points in the other two), and
its endpoint never falls below F(NE), while the uniform start's does so
in 13% of games overall (5.9–24.3% by cell; worst case 0.61 of the
optimum below). In 66.5% of 2×2 games the Nash profile is already a WSE
at α = 1 (median α_min = 1, 90th percentile 4.7). The full sweep takes
about 20 minutes with `Pool(6)` on an Apple M-series laptop; the
uniform-start sweep about 10 s. The committed partA/partB CSVs also
carry the exact-global and 202-start proxy-global columns of an earlier
draft of these experiments (F_global, F_best, gap_norm, ...), kept for
provenance but no longer quoted in the paper; the Gaussian robustness
slice (500 games) likewise stays in the CSVs only.

**Max-SW CCE benchmark (`random_games/cce_sweep.py`, Appendix C.7):** solves
the welfare-maximizing CCE LP (Papadimitriou–Roughgarden / Moulin–Vial
"commit to a pure action" form, one LP per game) on the same 4,000 uniform
games and writes `results_cce.csv` (~10 s). Anchors asserted before the
sweep: the PD's unique CCE is the Nash point mass (SW = −18); the worked
example's max CCE = 9365/421 ≈ 22.2447 (the `ce_exp2_pd.py` duality
certificate); and a loop reimplementation cross-checks the vectorized
constraint builder on 30 games. A free device pays no subsidy, so its F_α
is its SW at every α: it reaches the welfare optimum in 61% / 51% / 43% of
games (2×2 / 3×3 / 3p2a) and nets at least the Nash-started local WSE in
59–79% of games across classes and α; on average the local WSE still nets
0.6–6.7 points of the optimum more, and in the 39–57% of games whose
optimum the device cannot reach, the local WSE wins 64–100% of them.
`cce_vs_ne_check.py` verifies the benchmark is
distinct from Nash (the CCE set strictly contains the Nash set): exact
support enumeration shows the device's value exceeds the best Nash welfare
in 28% of 3×3 games, while on the random 2×2 games the two values coincide
(they need not: in Chicken the classical correlated equilibrium beats every
Nash equilibrium, 10.5 vs 84/9 ≈ 9.33); a 101³ grid over the three-player
strategy profiles finds the CCE above every grid NE in 94% of games
(conservative, the grid may miss equilibria).

**CE/CCE (`ce_exp2_pd.py`, Appendix D):** welfare-maximizing CE and CCE
for the worked example and the PD, in exact fractions where the LP
solution is rational — worked-example CE = 10 (unique, the pure NE), CCE = 9365/421 ≈ 22.2447 (LP-duality
certificate), both below the WSE's SW = 25.25; PD CE = CCE = −18 (unique,
the Nash point mass) vs. the WSE's −10.

**Optimizer baseline (`verify_dr_opt_baseline.py`, Sec. 7.3):**
maximizes F_α directly with L-BFGS-B (analytic gradients, Nash start) on
all 15 scaling instances and compares with BlockAscent's logged F_2(WSE);
worst absolute difference below 1e-5, i.e. both find the same (unique,
globally optimal) maximizer.

**Figures:** each plot script creates `fig/<name>.{pdf,png}` inside this
directory. Figure 2 shows the PD F_α surface at α = 1.2, 1.5, 1.8,
2.0 (all inside [1, 2]): (C,C) is the only local WSE below α_min = 1.5,
(D,D) becomes a local WSE at α = 1.5, and the global WSE switches from (C,C)
to the NE (D,D) at α* = 1.8; an interior mixed WSE (smaller star) appears on
the diagonal for 1.5 < α < 2.25. Figure 4 (`plot_welfare_ratios.py`)
is the violin grid of Appendix C.7: F_α at the Nash profile, at
the welfare-maximizing CCE (a free device, so its F_α is its SW at every
α; orange violin from `cce_sweep.py`), at the Nash-started local WSE, and at
the uniform-started local WSE (both endpoints LP-certified; endpoints from
`results_uniform.csv`), as a share of
the welfare optimum, one panel per game class
and α (uniform games only; the Gaussian slice has negative-optimum games
and stays out of the figure).

## Repository layout

```
.
├── README.md                  short overview / blog-style intro
├── MANUAL.md                  this reference manual
├── main.pdf                   paper PDF
├── arxiv_source_2026-12-22.zip  arXiv LaTeX source
├── LICENSE, requirements.txt
├── exp2_matrix_demo.py        worked-example reproducer (Table 2)
├── exp2_lp_verify.py          independent LP re-solve of every worked-example claim
├── run_dr_scaling.py          DR case study (continuous DR, BlockAscent, α=2)
├── ce_exp2_pd.py              CE/CCE benchmarks, worked example + PD (Appendix D)
├── verify_dr_opt_baseline.py  L-BFGS-B direct-optimization baseline (Sec. 7.3)
├── verify_dr_closed_forms.py  DR closed-form verifier
├── verify_exact_dr.py         demand-response verifier (needs run_dr_scaling.py)
├── plot_braess_network.py     Figure 3 (Braess network diagram)
├── plot_pd_falpha_3d.py       Figure 2 (PD F_α surface)
├── plot_pd_roles_schematic.py Figure 1 (PD roles schematic; needs rsvg-convert)
├── plot_welfare_ratios.py     Figure 4 (welfare-ratio violin grid)
├── braess_game.py             Braess congestion game (Sec. 7.1 game definition)
├── network_wse.py             polymatrix WSE engine (used by plot_pd_falpha_3d for the 2-player PD)
├── algorithms/                BlockAscent (Algorithm 1) + primitives
│   ├── block_ascent.py        block-coordinate ascent + coordinate LP
│   └── core.py                SW, B, S, F_alpha, alpha_min, LP coefficients
├── results/
│   ├── dr_scaling.csv         DR scaling table (15 rows)
│   └── ce_results.txt         CE/CCE benchmark log (Appendix D)
├── random_games/              random-game local-WSE scan (App. C.7)
│   ├── run_sweep.py           sweep + sanity battery (deterministic seeds, ~20 min)
│   ├── uniform_init_sweep.py  BlockAscent from the uniform start on the same games (~10 s)
│   ├── aggregate.py           read-only aggregation (prints every quoted number)
│   ├── cce_sweep.py           max-SW CCE benchmark, one LP per game (~10 s)
│   ├── cce_vs_ne_check.py     CCE-vs-NE verification (Chicken + support enumeration + 3p grid)
│   ├── results_part{A,B,C}.csv  sweep outputs (7500/6000/2500 rows)
│   ├── results_uniform.csv    uniform-start output (12000 rows)
│   └── results_cce.csv        CCE benchmark output (4000 rows)
└── fig/                       figure outputs (committed; regenerated by the plot scripts)
```

## Conventions

- **BlockAscent** = block-coordinate ascent on `F_alpha^0` (Algorithm 1). For
  finite games the coordinate step solves an LP (`solve_coordinate_lp` via
  `scipy.optimize.linprog`); for the continuous DR game it is a 1-D
  concave maximization solved by bisection on `dF/dx_i`
  (see `run_dr_scaling.py`).
  `F_alpha^0` is a Lyapunov function: it strictly increases on every accepted
  step, so BlockAscent terminates at an ε-WSE.
- **Faithful to Algorithm 1.** The coordinate step solves the LP (14) via
  `scipy.optimize.linprog` and acceptance uses the paper's ε threshold:
  this is the exact-arithmetic variant whose LP-call count Theorem 6
  bounds. The polynomial-bit rounding variant of Appendix C (LP solved
  to ε/8 value precision, grid rounding, ε/2 acceptance) is a device for
  the bit-complexity bound, not a separate algorithm, and is not
  exercised at the tolerances used here.
- **B is faithful:** `BR_i = max_{x_i ≥ 0} u_i` with the non-negativity clip.
  `S = B − SW ≥ 0` is the paper's total exploitability `R`, and `S = 0` iff the profile
  is Nash in the η→0⁺ baseline (under the protocol the paid subsidy is
  `S(x) = R(x) + nη(F_α^0(x) + C_α + 1) ≥ nη`). `eps` below is BlockAscent's numerical
  tolerance and is distinct from η (paper Remark 2).
- **Random-game scan (Appendix C.7).** The local WSE is BlockAscent started
  from the max-welfare Nash profile (ties broken lexicographically); the
  init-dependence comparison reruns the same games from the uniform mixed
  profile (`uniform_init_sweep.py`, same ε/thresholds, deterministic since
  the uniform start is a constant). Every reported endpoint — both starts —
  is LP-certified by the coordinate-LP oracle
  (`max_dev_gain_lp <= TOL_WSE = 1e-9`). Part A (`results_partA.csv`, the
  2×2 games) and Part B (`results_partB.csv`) also carry the exact-global
  and 202-start proxy-global columns of an earlier draft of these
  experiments (`cert_global_2x2` in `run_sweep.py` computes the former);
  those columns stay in the committed CSVs for provenance but are no
  longer quoted.
- Layout in one sentence: the repository root holds everything you run
  (case-study scripts, plot scripts, and the two game-definition modules
  `braess_game.py` and `network_wse.py`); `algorithms/` is the solver library
  (paper Algorithm 1); `results/` and `fig/` hold the committed paper
  artifacts. The case-study scripts insert their own directory on
  `sys.path`, so they run whether invoked from the repository root or from a
  parent directory.

## Citation

If you use this code, please cite the paper:

```bibtex
@misc{cai2026wse,
  title         = {The Welfare-Stability Equilibrium: Escaping the Prisoner's Dilemma
                   via Individual Subsidies},
  author        = {Cai, Huaiguang},
  year          = {2026},
  eprint        = {2612.37030},
  archivePrefix = {arXiv},
  primaryClass  = {cs.GT},
  url           = {https://arxiv.org/abs/2612.37030}
}
```

## License

Released under the [MIT License](LICENSE).
