# amk: experiments for the unified At-Most-k encoding family

Python harness behind the paper "A Unified Framework for Fractional and
Approximate At-Most-k Encodings on SAT" (S. Nishimura; in preparation). It
generates the encoding family E(T, k_top, β⃗) as CNF and measures it: size
metrics, enumeration **coverage** / **soundness**, **unit-propagation
refutation**, and solver **runtime**. The CSVs behind every figure and table
of the paper are committed under `results/`.

E1 to E6 are Studies 1 to 6 of the paper: E1 (lattice sweep), E2 (opening
order), E3 (published-number regression table), E4 (systematic family-wide
sweep), E5 (size at scale, with the counter/hybrid sub-encoders) and E6
(soft-constraint case study). Comments in the code refer to "P1"–"P6",
"session N" and "spec §N"; these are the project's internal development
phases, working sessions and design notes, kept as provenance markers. The
design notes themselves are not part of this repository; the paper is the
reference.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate     # optional
pip install -r requirements.txt
pytest                                           # sanity check
```

`pytest` runs structural tests with no solver, and coverage tests when PySAT is
installed.

## CLI

```bash
python -m amk.cli list
python -m amk.cli measure --encoder sequential --n 16 --k 8
python -m amk.cli measure --encoder pairwise --n 12 --k 6 --no-coverage
python -m amk.cli measure --encoder approximate_hw --n 10 --k 5 --tree 2x3 --m 2
python -m amk.cli measure --encoder fractional_hw  --n 10 --k 5 --tree 2x3 --m 2
python -m amk.cli measure --encoder hw --n 12 --k 6 --tree 2x1,2x3 --m 2 --beta 1,0
python -m amk.cli measure --encoder hw --n 16 --k 8 --tree 2x2,2x2 --m 2 \
    --beta 0,0 --coverage-sampling direct --samples 10000 --seed 0
python -m amk.cli dimacs  --encoder sequential --n 8 --k 3 > out.cnf
```

`measure` prints JSON: `vars, aux, clauses, literals` and (unless
`--no-coverage`) the enumeration coverage. Keep `n` small (≲ 20) when computing
coverage, since it enumerates valid assignments. `--tree` gives the h×w levels
top-first (`2x3,2x2` = level 1 nodes 2×3, level 2 nodes 2×2) and `--m` the leaf
parameter; padding to the requested (k, n) is automatic (spec §6). The `hw`
encoder is the unified generator E(T, k_top, β⃗): `--beta` sets the per-edge
tuning ranges, zero-based as in the paper: β_i ∈ {0,…,l_i−1} is the largest
offset a block on edge i may take (`0,…,0` = Approximate endpoint,
`l_1−1,…,l_d−1` = exact Fractional). Results written before 2026-12-31 used
the one-based numbering (old β = new β + 1).

For `n` beyond enumeration, `--coverage-sampling` estimates coverage by
Monte-Carlo instead: `direct` uses the solver-free ladder judge (β⃗ = 0⃗
encodings only), `solver` asks the SAT solver per sample (any encoder / any
β⃗); `--samples` and `--seed` control the draw (uniform over the ≤ k-true
assignments; both estimators are validated against enumeration in pytest).

## E1 sweep (P4)

```bash
python e1_sweep.py --list            # the instance table
python e1_sweep.py                   # full sweep -> results/e1/e1_sweep.csv (~3 min)
python e1_sweep.py --skip-sampled    # exhaustive instances only (~1 min)
python e1_plot.py                    # -> results/e1/e1_pareto.png
```

`e1_sweep.py` charts (literals, coverage) over the whole β⃗ lattice per
instance: exact coverage via the per-block profile method
(`metrics.coverage_hw_by_profile`) where enumerable, a finite-population-corrected
10-trial sampling protocol (`metrics.coverage_sampling_fpc`) for medium n.
Anchors: the sequential-Counter literal-rate baseline and the
published 5-of-10 point (140 lit / 64.9 %, [Nishimura2023] §3.2). The committed
`results/e1/*.csv` / `.png` are the session-13 run (seeds 0–9).

## E2 opening-order paths (P4)

```bash
python e2_identity_check.py          # accept-set identities (deep = top3; top-edge transparency)
python e2_paths.py --list            # the instance table (d >= 2 only)
python e2_paths.py                   # full sweep -> results/e2/e2_paths.csv (~3.5 min)
python e2_plot.py                    # -> results/e2/e2_paths.png
```

`e2_paths.py` compares the canonical 0⃗ → l⃗−1⃗ opening orders (spec §3:
root-first / leaf-first / uniform-β̂, plus a greedy marginal-efficiency
path) as polylines in the (literals, coverage) plane, cost-normalized per
step (Δcoverage/Δliterals). Instances: E1's d ≥ 2 set + transposed shapes
(l⃗ = (3,2) vs (2,3), (4,2) vs (2,4)). `e2_identity_check.py` pins the
session-13 observation deep-(1,x,y) ≡ top3-(x,y) as an exact accept-set
identity and verifies the full-dial top-edge transparency rule behind it
(both re-pinned at pytest cost in `tests/test_e2_paths.py`). The committed
`results/e2/*.csv` / `.png` are the session-14 run (seeds 0–9).

## E3 published-number regression table (P4)

```bash
python e3_regression.py --list       # section names
python e3_regression.py              # full table -> results/e3/e3_regression.csv (~2 min)
python e3_regression.py --skip-slow  # skip the sampled deep-32 row
python e3_regression.py --only nishimura-sweep   # -> results/e3/e3_sweep.csv
python e3_secondary.py               # UP-refutes + UNSAT solve times -> results/e3/e3_secondary.csv
```

`e3_regression.py` reproduces each prior work's published numbers as
configs of the one generator E(T, k_top, β⃗) — one long-format CSV row per
(source, item, metric) with a `status` column (`reproduced` / `recovered` /
`rederived` / `published-sampled` / `u-axis-variant` / `quarantined` /
`not-regressed`; legend in the module docstring). Highlights: the PoS2023
Fig.4/§3.1/§3.2 sizes and the Fig.6 efficiency series (the
`TheBestEfficiencies.txt` of that paper's repository, parsed and
re-derived — d=1 rows reproduce to float32, d≥2 rows recovered via the
forensic judge port and re-derived truly; where that sweep sampled, the
row's note says whether the sample set archived in the repository
reproduces the published value, which it does for 9 of the 27 sampled
points), and the published tables of the domestic conference papers
[NojiriA14] and [ZaizenA22]. Only publicly disclosed numbers are regressed.
Exits 1 if any row regresses (`MISMATCH`). The same repository's sweep
also holds 108 entries at n = 11..19 that the paper's figure does not
plot; section `nishimura-sweep` runs them through the same pipeline
into their own `e3_sweep.csv` (57 reproduced at d=1, 51 recovered at
d=2, all 108 true values re-derived), outside the regression table.
`e3_secondary.py` starts the
plan's secondary-metrics item: `up_refutes_overfull` + over-full UNSAT
solve times (glucose3/minisat22) per E3 instance and encoding.

## E4 systematic lattice sweep (P6)

```bash
python e4_systematic.py --list       # the enumerated shape space + tier sizes
python e4_systematic.py              # all tiers -> results/e4/*.csv (~15 min)
python e4_systematic.py --tier T1    # one tier (appends when run tier-wise)
python e4_summary.py                 # claims + per-lattice aggregates
```

`e4_systematic.py` sweeps EVERY admissible live-dial tree (all edge ratios
l_i ≥ 2, depth ≤ 3) in an exactness budget — T1: n_g ≤ 16 at every
padding-free k; T2: 16 < n_g ≤ 24 at density 1/2; T3: padded companions;
T0: l_i = 1 shapes paired with their ratio-preserving contractions.
Counts are spec-default pairwise taken through `CountingCNF` (no
materialization — pairwise E6 reaches C(28,15) ≈ 37M clauses in this
space); coverage is profile-exact on the counter-sub-encoded CNF (same
solution set, pinned in pytest). Skipped work is itemized in
`e4_skipped.csv` — no silent caps. `e4_summary.py` reduces the sweep to
the paper's claim table (dead-band necessity/insufficiency, interior
economics on both pairwise and counter cost bases, dead-dial and
contraction verifications, padding response).

## E5 size scaling (P6)

```bash
python e5_size_scaling.py            # -> results/e5/e5_size.csv (seconds)
```

Size-only scaling on the lineage's deep all-2 trees (n = 8..2048,
densities 1/4, 1/2, 3/4): the generator under all three registered
sub-encoders (pairwise / counter / hybrid) vs the sequential counter and
PySAT `CardEnc` baselines. Headline: the approximate endpoint is linear;
full-range pairwise E6 explodes (1e72 x baseline at n = 512); with
counter E6 ("hybrid") the complete encoding crosses below the sequential
counter at n = 32 (density 1/2) and settles near 0.34x.

## E6 soft-constraint demo (P6)

```bash
python e6_soft_demo.py               # -> results/e6/*.csv (~10 min)
python e6_soft_demo.py --seeds 5 --only 2x2-m4-6of12
```

End-to-end downstream tasks over the β⃗ lattice: RC2Stratified MaxSAT
weighted selection (optimality gap vs the top-k optimum, 20 seeds/point)
and blocking-clause enumeration yield (cross-checked against the
profile-exact covered counts). Finding: gaps vanish strictly before
completeness on three of four instances.

## Package layout (`amk/`)

| File | What |
|---|---|
| `cnf.py` | `CNF` container + `VarPool` (targets allocated as 1..n) |
| `encodings.py` | baselines `pairwise`, `sequential`; family: `hw` (the unified generator, β⃗ public), `approximate` (2×2 cascade), `approximate_hw` (β⃗=0⃗ preset), `fractional_hw` (β⃗=l⃗−1⃗ preset, exact), `fractional` (4-var block); `Tree`, `hw_alignment` |
| `metrics.py` | `coverage`, `soundness_violations`, `coverage_hw_by_profile` (exact coverage via per-block profiles — the fast path for whole-lattice sweeps), `hw_profile_verdicts` / `profile_verdicts_cnf` (per-profile accept verdicts — the accept-SET view for identity checks), `hw_direct_accepts` (solver-free β⃗=0⃗ judge), `coverage_sampling_approx` / `coverage_sampling_solver` / `coverage_sampling_fpc` (Monte-Carlo; the latter is the FPC × 10-trial protocol), `fpc_samples`, `up_refutes_overfull`, `solve_time`, `report` |
| `cli.py` | `list` / `measure` / `dimacs` |
| `e1_sweep.py` / `e1_plot.py` | the P4/E1 campaign scripts (top level, next to this README) |
| `figures_tikz.py` | the paper's vector figures (standalone pgfplots, black-and-white safe); the `*_plot.py` matplotlib scripts are the PNG previews |
| `e2_paths.py` / `e2_plot.py` / `e2_identity_check.py` | the P4/E2 campaign scripts (top level, next to this README) |
| `e3_regression.py` / `e3_secondary.py` | the P4/E3 regression table + secondary metrics (top level, next to this README) |
| `tests/` | pytest (incl. published-number regressions, PoS2023 judge forensics, the `approxOrderWith` oracle port, endpoint identities, β⃗-lattice monotonicity, the dead-band verdict map + d=1 ledger judge) |

## Conventions for new encoders

1. Allocate targets via the pool (or `new_target_cnf(n)`), aux via `pool.new_aux()`.
2. Register the encoder in `ENCODERS`.
3. Add a coverage test: exact encodings must score `1.0`; approximate encodings
   record their `< 1.0` coverage as the measured quantity (never a silent bug).

## Source keys

Comments cite prior work by key: [Yonekura2023] (MDPI Electronics 12, 3211),
[Nishimura2023] (Approximate-At-Most-k, PoS 2023 / arXiv, with its public
repository snisimu/ApproximateAtMostK), and the IEICE Kyushu Section student
conference papers [TanakaD03], [NojiriA14] and [ZaizenA22]. Full references
are in the paper. Several tree shapes and the sampling protocol used here
come out of the laboratory's earlier student projects, which the paper
credits in its acknowledgments.

## License

MIT (see `LICENSE`); copyright Shunji Nishimura. `CITATION.cff` gives the
preferred citation.

## Inputs from the PoS 2023 repository

Two regression sections (`nishimura-fig6`, `nishimura-sweep`) and the
tests that pin them read files of the public repository of
[Nishimura2023], which are not copied here: its efficiency sweep
`TheBestEfficiencies.txt` and its archived random samples
`SolutionSpaceRateInRandom/`. They are looked for in a `ref/` directory
next to this repository's root. To fetch them (branch `PoS2023`, commit
`2886eb6`, about 125 MB):

```bash
git clone --branch PoS2023 --depth 1 \
    https://github.com/snisimu/ApproximateAtMostK \
    ../ref/ApproximateAtMostK-PoS2023
```

Without that directory the two sections and those tests skip, so the
suite passes on a fresh clone with a handful of skips; the committed
CSVs already contain their rows.
