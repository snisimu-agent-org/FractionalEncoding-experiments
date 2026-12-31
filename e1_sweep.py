"""E1 sweep: (literals, coverage) over the β⃗ lattice of E(T, k_top, β⃗).

The headline P4 experiment (E1): chart
the cost↔coverage trade-off that the per-edge tuning dial β⃗ opens up, on
tree shapes where the lattice has interior points (some lᵢ > 2 — impossible
on the all-2 (2,2,2) shape), against three anchors:

- the Counter (sequential, [Sinz2005]) literal count for the same (k, n) —
  [Nishimura2023]'s literal-rate baseline (rate 1.0, coverage 1.0);
- the two uniform lattice corners β⃗ = 0⃗ and β⃗ = l⃗−1⃗ = 1⃗ of the
  At-Most-12/24 deep tree, the only points a single global knob reaches;
  the per-edge dial fills the other 14 points;
- the published 5-of-10 endpoint pair on T = [(2,3); 2] ([Nishimura2023]
  §3.2): 140 literals / 64.9 % ↔ 392 literals / 100 % (both regenerated
  and re-verified here).

Sweep-space reductions (session-12 findings, research-log): no swept shape
has a w = 1 edge (dead dial: no sibling donor, the dial buys nothing) or a
unary-width top level (solution-set-transparent, redundant with its child
tree). The dead-band conjecture check (session 13) REFUTED the proposed
range reduction β ∈ {0..⌈(l−1)/2⌉} ∪ {l−1} — completeness thresholds can sit
strictly between ⌈(l−1)/2⌉ and l−1 (e.g. [(1,3);5] At-Most-5/15 completes
first at β = 3) — so the full range βᵢ ∈ {0..lᵢ−1} is swept (β zero-based).

Coverage:
- exhaustive instances: EXACT via `metrics.coverage_hw_by_profile`
  (per-block count profiles + within-block symmetry; solver calls =
  #profiles, not #assignments), overall AND max-count strata;
- sampled instances: `metrics.coverage_sampling_fpc` (FPC 99 % ± 1 %
  trial size, 10 trials, seeds base_seed..base_seed+9, mean).

Usage:
    python e1_sweep.py                      # everything -> results/e1/
    python e1_sweep.py --only 2x3-2x2-m2-12of24     # one instance
    python e1_sweep.py --skip-sampled       # exhaustive instances only
    python e1_sweep.py --list               # show the instance table

Output: results/e1/e1_sweep.csv (one row per (instance, β⃗) plus one
`counter` baseline row per instance). Plot with e1_plot.py.
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from itertools import product

from amk.encodings import (
    Tree,
    at_most_k_hw,
    at_most_k_sequential,
    hw_alignment,
    new_target_cnf,
)
from amk.metrics import coverage_hw_by_profile, coverage_sampling_fpc

# --------------------------------------------------------------------------
# Instance table. mode: "exhaustive" (profile-exact coverage) or "sampled"
# (FPC x 10-trial protocol). anchor: reference values to draw alongside, if any.
# No w=1 edges, no unary-width tops (session-12 reductions).
# --------------------------------------------------------------------------
INSTANCES = [
    # label, levels, m, n, k, mode, note
    ("2x2-m4-6of12", ((2, 2),), 4, 12, 6, "exhaustive",
     "l=4, k_top=2, c_T=2 c_F=2; session-12 interior chain"),
    ("3x3-m3-6of12", ((3, 3),), 3, 12, 6, "exhaustive",
     "l=3, k_top=2, heavy padding c_F=15"),
    ("2x3-m3-6of18", ((2, 3),), 3, 18, 6, "exhaustive",
     "l=3, k_top=2, unpadded; dead-band 'if'-counterexample shape"),
    ("mixed-l23-6of12", ((1, 2), (1, 2)), 3, 12, 6, "exhaustive",
     "d=2, l=(2,3), k_top=1, unpadded"),
    ("mixed-l33-6of15", ((1, 2), (1, 3)), 3, 15, 6, "exhaustive",
     "d=2, l=(3,3), k_top=1, c_T=3; leaf edge N=6 -> pairwise E6 blowup at beta_2=2"),
    ("2x2-m5-10of20", ((2, 2),), 5, 20, 10, "sampled",
     "l=5, k_top=2, unpadded; medium n, interior dial"),
    ("2x3-2x2-m2-12of24", ((2, 3), (2, 2)), 2, 24, 12, "sampled",
     "At-Most-12/24 with no padding (top At-Most-3/6), l=(2,2); a single "
     "global knob reaches only the corners (0,0)/(1,1)"),
    ("deep-l2-12of24", ((2, 2), (2, 2), (2, 2)), 2, 24, 12, "sampled",
     "the same At-Most-12/24 on the all-2 deep tree (padded 24->32, "
     "c_T=4 c_F=4); per-edge dial on the (2,2,2)-family shape"),
    ("published-5of10", ((2, 3),), 2, 10, 5, "exhaustive",
     "published anchor pair: 140 lit / 64.9% <-> 392 lit / 100% (Nishimura2023 sec 3.2)"),
]

# Published reference values attached to specific (label, beta) rows:
# (published_literals, published_coverage, source note). Only genuinely
# PUBLISHED values are anchored (the 392-literal fractional-end companion
# of the 5-of-10 pair is our own regenerated endpoint, not in the PoS2023
# paper, so it carries no anchor).
PUBLISHED_ANCHORS = {
    ("published-5of10", (0,)): (140, 414 / 638, "[Nishimura2023] sec 3.2"),
}

FIELDS = [
    "instance", "levels", "m", "n", "k", "k_top", "c_T", "c_F", "d",
    "l_vec", "beta", "beta_norm", "vars", "aux", "clauses", "literals",
    "counter_literals", "literal_rate", "coverage_method", "coverage",
    "covered", "total", "complete", "mc_coverage", "mc_covered", "mc_total",
    "std", "samples_per_trial", "trials", "base_seed",
    "published_literals", "published_coverage", "anchor_note", "elapsed_s",
]


def counter_literals(n: int, k: int) -> int:
    cnf, xs = new_target_cnf(n)
    at_most_k_sequential(cnf, xs, k)
    return cnf.n_literals


def beta_norm(tree: Tree, beta: tuple[int, ...]) -> str:
    """Normalized β̂ᵢ = βᵢ/(lᵢ−1) (spec §3; β zero-based), '|'-joined."""
    vals = []
    for i, b in enumerate(beta, start=1):
        l = tree.l(i)
        vals.append(1.0 if l == 1 else b / (l - 1))
    return "|".join(f"{v:.3f}" for v in vals)


def sweep_instance(label, levels, m, n, k, mode, note, *, base_seed=0,
                   trials=10, solver_name="glucose3", verbose=True):
    tree = Tree(levels, m)
    ls = [tree.l(i) for i in range(1, tree.d + 1)]
    k_top, c_t, c_f = hw_alignment(tree, n, k)
    ctr_lit = counter_literals(n, k)
    common = {
        "instance": label, "levels": ";".join(f"{h}x{w}" for h, w in levels),
        "m": m, "n": n, "k": k, "k_top": k_top, "c_T": c_t, "c_F": c_f,
        "d": tree.d, "l_vec": "|".join(map(str, ls)),
        "counter_literals": ctr_lit,
    }
    rows = []
    if verbose:
        print(f"=== {label}: T=[{common['levels']};{m}] At-Most-{k}/{n} "
              f"l={ls} k_top={k_top} c_T={c_t} c_F={c_f} ({mode})")
        print(f"    {note}")
    for beta in product(*(range(l) for l in ls)):
        t0 = time.perf_counter()
        cnf, xs = new_target_cnf(n)
        at_most_k_hw(cnf, xs, k, tree, list(beta))
        met = cnf.metrics()
        row = dict(common)
        row.update({
            "beta": "|".join(map(str, beta)),
            "beta_norm": beta_norm(tree, beta),
            **met,
            "literal_rate": met["literals"] / ctr_lit,
        })
        if mode == "exhaustive":
            cov = coverage_hw_by_profile(tree, n, k, list(beta),
                                         solver_name=solver_name)
            mc = coverage_hw_by_profile(tree, n, k, list(beta),
                                        only_max_count=True,
                                        solver_name=solver_name)
            row.update({
                "coverage_method": "exhaustive-profile",
                "coverage": cov["coverage"], "covered": cov["covered"],
                "total": cov["total"], "complete": cov["complete"],
                "mc_coverage": mc["coverage"], "mc_covered": mc["covered"],
                "mc_total": mc["total"],
            })
        else:
            est = coverage_sampling_fpc(
                cnf, n, k, trials=trials, base_seed=base_seed,
                solver_name=solver_name)
            row.update({
                "coverage_method": "sampled-fpc",
                "coverage": est["coverage"], "std": est["std"],
                "samples_per_trial": est["samples_per_trial"],
                "trials": est["trials"], "base_seed": base_seed,
            })
        # anchor columns are always present (blank when unanchored) so the
        # in-memory row has the same shape as the CSV row (session 22)
        pub = PUBLISHED_ANCHORS.get((label, beta), ("", "", ""))
        row.update({"published_literals": pub[0],
                    "published_coverage": pub[1], "anchor_note": pub[2]})
        row["elapsed_s"] = round(time.perf_counter() - t0, 2)
        rows.append(row)
        if verbose:
            cov_s = (f"{row['coverage']:.4f}"
                     + (f"±{row['std']:.4f}" if row.get("std") is not None else ""))
            print(f"  beta={row['beta']}: lit={met['literals']} "
                  f"(rate {row['literal_rate']:.3f}) cov={cov_s} "
                  f"[{row['elapsed_s']}s]")
    # Counter baseline row (rate 1.0, coverage 1.0 by construction).
    rows.append({**common, "beta": "counter", "beta_norm": "",
                 "literals": ctr_lit, "literal_rate": 1.0,
                 "coverage_method": "baseline", "coverage": 1.0,
                 "complete": True})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/e1", help="output directory")
    ap.add_argument("--only", action="append", default=None,
                    metavar="LABEL", help="run only these instance labels")
    ap.add_argument("--skip-sampled", action="store_true",
                    help="run only the exhaustive instances")
    ap.add_argument("--trials", type=int, default=10,
                    help="sampling trials (FPC protocol: 10)")
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--solver", default="glucose3")
    ap.add_argument("--list", action="store_true", help="list instances")
    args = ap.parse_args()

    if args.list:
        for label, levels, m, n, k, mode, note in INSTANCES:
            print(f"{label:18s} T=[{levels};{m}] At-Most-{k}/{n} ({mode}): {note}")
        return

    os.makedirs(args.out, exist_ok=True)
    all_rows = []
    t0 = time.perf_counter()
    for label, levels, m, n, k, mode, note in INSTANCES:
        if args.only and label not in args.only:
            continue
        if args.skip_sampled and mode == "sampled":
            continue
        all_rows.extend(sweep_instance(
            label, levels, m, n, k, mode, note,
            base_seed=args.base_seed, trials=args.trials,
            solver_name=args.solver))
    path = os.path.join(args.out, "e1_sweep.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\n{len(all_rows)} rows -> {path}  "
          f"({time.perf_counter() - t0:.1f}s total)")


if __name__ == "__main__":
    main()
