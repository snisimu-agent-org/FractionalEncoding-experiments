"""E2 sweep: canonical opening-order paths through the β⃗ lattice.

P4's second experiment (E2): starting
from the Approximate corner β⃗ = 0⃗ and ending at the Fractional corner
β⃗ = l⃗−1⃗ (β zero-based), in WHICH ORDER should the per-edge dials be opened? Compared paths
(spec §3 "canonical paths" + plan §R2's greedy):

- root-first:  raise β₁ through 1..l₁−1, then β₂, …;
- leaf-first:  raise β_d first, then upward;
- uniform:     the diagonal β̂ ∈ [0,1], realized per edge by the spec §3
               ceiling convention βᵢ = ⌈β̂·(lᵢ−1)⌉, stepped through its
               exact rational breakpoints (degenerates to the two corners
               when every lᵢ = 2);
- greedy:      best next single-edge increment by marginal coverage per
               literal (ties: cheaper Δliterals, then rootmost edge).

Evaluation is cost-normalized: each step records Δcoverage/Δliterals — the
coverage bought per literal spent — plus the absolute (literals, coverage)
point so paths plot as polylines in the E1 Pareto plane (e2_plot.py).

Only d ≥ 2 instances appear (on d = 1 all paths coincide); the E1
sweep-space reductions stay (no N = 1 dead-dial edges, no unary-width
tops). The instance set = E1's d ≥ 2 instances + TRANSPOSED shapes
(l⃗ = (3,2) vs (2,3), (4,2) vs (2,4) at the same (k, n)) so root-heavy and
leaf-heavy dials are compared on even footing — the shape-class map that
tests whether root-side tuning matters more (on the unpadded 12/24 tree
it does not: leaf-first 94.1 % vs root-first 39.5 %).

Coverage: exhaustive instances EXACT via `metrics.coverage_hw_by_profile`;
sampled instances via the FPC 99 % ± 1 % × 10-trial protocol
(`metrics.coverage_sampling_fpc`, seeds 0-9) — the same machinery and
seeds as e1_sweep.py, so shared lattice points reproduce E1's numbers
exactly.

Usage:
    python e2_paths.py                      # everything -> results/e2/
    python e2_paths.py --only mixed-l23-6of12
    python e2_paths.py --skip-sampled
    python e2_paths.py --list

Output: results/e2/e2_paths.csv, one row per (instance, path, step); β⃗
points shared by several paths are evaluated once and repeated per path.
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from fractions import Fraction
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
# Instance table: E1's d >= 2 instances + transposed shapes. mode as in E1.
# No w=1 (dead-dial) edges, no unary-width tops, d >= 2 throughout.
# --------------------------------------------------------------------------
INSTANCES = [
    # label, levels, m, n, k, mode, note
    ("mixed-l23-6of12", ((1, 2), (1, 2)), 3, 12, 6, "exhaustive",
     "E1 instance; l=(2,3), k_top=1, unpadded"),
    ("mixed-l32-6of12", ((1, 2), (1, 3)), 2, 12, 6, "exhaustive",
     "TRANSPOSE of l23 at the same At-Most-6/12: l=(3,2), k_top=1, unpadded"),
    ("mixed-l24-8of16", ((1, 2), (1, 2)), 4, 16, 8, "exhaustive",
     "l=(2,4), k_top=1, unpadded; leaf-only ceiling 99.30% (session-13 addendum)"),
    ("mixed-l42-8of16", ((1, 2), (1, 4)), 2, 16, 8, "exhaustive",
     "TRANSPOSE of l24 at the same At-Most-8/16: l=(4,2), k_top=1, unpadded"),
    ("mixed-l33-9of18", ((1, 2), (1, 3)), 3, 18, 9, "exhaustive",
     "l=(3,3), k_top=1, unpadded; leaf-only ceiling 93.17% (session-13 "
     "addendum); pairwise-E6 heavy at beta_2=2 (~32M literals)"),
    ("mixed-l33-6of15", ((1, 2), (1, 3)), 3, 15, 6, "exhaustive",
     "E1 instance; same shape padded (c_T=3) at At-Most-6/15"),
    ("2x3-2x2-m2-12of24", ((2, 3), (2, 2)), 2, 24, 12, "sampled",
     "unpadded At-Most-12/24, l=(2,2): no interior, "
     "but the four corners order differently per path"),
    ("deep-l2-12of24", ((2, 2), (2, 2), (2, 2)), 2, 24, 12, "sampled",
     "all-2 deep tree, same 12/24, l=(2,2,2), d=3; "
     "uniform path degenerates to the corners (all l_i=2)"),
]

FIELDS = [
    "instance", "levels", "m", "n", "k", "k_top", "c_T", "c_F", "d",
    "l_vec", "path", "step", "beta", "beta_norm", "vars", "aux", "clauses",
    "literals", "counter_literals", "literal_rate", "coverage_method",
    "coverage", "covered", "total", "complete", "std", "samples_per_trial",
    "trials", "base_seed", "delta_literals", "delta_coverage",
    "eff_cov_per_klit", "elapsed_s",
]


# --------------------------------------------------------------------------
# Canonical paths (spec §3) + greedy (plan §R2). All return the full
# 0⃗ -> l⃗−1⃗ chain including both endpoints, as tuples.
# --------------------------------------------------------------------------
def root_first_path(ls: list[int]) -> list[tuple[int, ...]]:
    beta = [0] * len(ls)
    path = [tuple(beta)]
    for i in range(len(ls)):
        for b in range(1, ls[i]):
            beta[i] = b
            path.append(tuple(beta))
    return path


def leaf_first_path(ls: list[int]) -> list[tuple[int, ...]]:
    beta = [0] * len(ls)
    path = [tuple(beta)]
    for i in reversed(range(len(ls))):
        for b in range(1, ls[i]):
            beta[i] = b
            path.append(tuple(beta))
    return path


def uniform_path(ls: list[int]) -> list[tuple[int, ...]]:
    """Distinct β⃗ realized by β̂: 0 -> 1 under βᵢ = ⌈β̂·(lᵢ−1)⌉ (spec §3).

    Stepped through the exact rational breakpoints j/(lᵢ−1) (Fractions —
    no float-rounding hazards at e.g. 1/3 on l = 4). With every lᵢ = 2 the
    only breakpoints are 0 and 1: the path is just the two corners.
    """
    bps = sorted({Fraction(0)} | {
        Fraction(j, l - 1) for l in ls if l > 1 for j in range(1, l)
    })
    path: list[tuple[int, ...]] = []
    for bh in bps:
        beta = tuple(
            -(-(bh.numerator * (l - 1)) // bh.denominator)  # ceil, exact
            if l > 1 else 0
            for l in ls
        )
        if not path or beta != path[-1]:
            path.append(beta)
    return path


def greedy_path(ls: list[int], evaluate) -> list[tuple[int, ...]]:
    """Steepest coverage-per-literal ascent by single-edge increments.

    `evaluate(β⃗) -> (literals, coverage)`. From each point, move to the
    neighbor (one βᵢ + 1) with max Δcoverage/Δliterals; ties broken by
    smaller Δliterals, then by rootmost edge. Δliterals > 0 always (each
    dial step adds tuning vars and clauses), so the ratio is well-defined.
    """
    top = tuple(l - 1 for l in ls)
    beta = tuple([0] * len(ls))
    path = [beta]
    while beta != top:
        lit0, cov0 = evaluate(beta)
        best = None
        for i in range(len(ls)):
            if beta[i] >= ls[i] - 1:
                continue
            cand = beta[:i] + (beta[i] + 1,) + beta[i + 1:]
            lit1, cov1 = evaluate(cand)
            d_lit, d_cov = lit1 - lit0, cov1 - cov0
            key = (-(d_cov / d_lit), d_lit, i)
            if best is None or key < best[0]:
                best = (key, cand)
        beta = best[1]
        path.append(beta)
    return path


PATHS = ("root-first", "leaf-first", "uniform", "greedy")


def counter_literals(n: int, k: int) -> int:
    cnf, xs = new_target_cnf(n)
    at_most_k_sequential(cnf, xs, k)
    return cnf.n_literals


def beta_norm(tree: Tree, beta: tuple[int, ...]) -> str:
    """Normalized β̂ᵢ = βᵢ/(lᵢ−1) (spec §3), '|'-joined (as in e1_sweep)."""
    vals = []
    for i, b in enumerate(beta, start=1):
        l = tree.l(i)
        vals.append(1.0 if l == 1 else b / (l - 1))
    return "|".join(f"{v:.3f}" for v in vals)


def sweep_instance(label, levels, m, n, k, mode, note, *, base_seed=0,
                   trials=10, solver_name="glucose3", verbose=True):
    tree = Tree(levels, m)
    ls = [tree.l(i) for i in range(1, tree.d + 1)]
    if tree.d < 2:
        raise ValueError(f"{label}: E2 needs d >= 2 (paths coincide at d=1)")
    k_top, c_t, c_f = hw_alignment(tree, n, k)
    ctr_lit = counter_literals(n, k)
    common = {
        "instance": label, "levels": ";".join(f"{h}x{w}" for h, w in levels),
        "m": m, "n": n, "k": k, "k_top": k_top, "c_T": c_t, "c_F": c_f,
        "d": tree.d, "l_vec": "|".join(map(str, ls)),
        "counter_literals": ctr_lit,
    }
    if verbose:
        print(f"=== {label}: T=[{common['levels']};{m}] At-Most-{k}/{n} "
              f"l={ls} k_top={k_top} c_T={c_t} c_F={c_f} ({mode})")
        print(f"    {note}")

    cache: dict[tuple[int, ...], dict] = {}

    def evaluate(beta: tuple[int, ...]) -> dict:
        if beta in cache:
            return cache[beta]
        t0 = time.perf_counter()
        cnf, xs = new_target_cnf(n)
        at_most_k_hw(cnf, xs, k, tree, list(beta))
        met = cnf.metrics()
        row = {
            "beta": "|".join(map(str, beta)),
            "beta_norm": beta_norm(tree, beta),
            **met,
            "literal_rate": met["literals"] / ctr_lit,
        }
        if mode == "exhaustive":
            cov = coverage_hw_by_profile(tree, n, k, list(beta),
                                         solver_name=solver_name)
            row.update({
                "coverage_method": "exhaustive-profile",
                "coverage": cov["coverage"], "covered": cov["covered"],
                "total": cov["total"], "complete": cov["complete"],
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
        row["elapsed_s"] = round(time.perf_counter() - t0, 2)
        cache[beta] = row
        if verbose:
            cov_s = (f"{row['coverage']:.4f}"
                     + (f"±{row['std']:.4f}" if row.get("std") is not None else ""))
            print(f"    eval beta={row['beta']}: lit={met['literals']} "
                  f"cov={cov_s} [{row['elapsed_s']}s]")
        return row

    paths = {
        "root-first": root_first_path(ls),
        "leaf-first": leaf_first_path(ls),
        "uniform": uniform_path(ls),
        "greedy": greedy_path(
            ls, lambda b: (evaluate(b)["literals"], evaluate(b)["coverage"])),
    }
    rows = []
    for pname in PATHS:
        prev = None
        for step, beta in enumerate(paths[pname]):
            ev = evaluate(beta)
            row = dict(common)
            row.update(ev)
            row.update({"path": pname, "step": step})
            if prev is not None:
                d_lit = ev["literals"] - prev["literals"]
                d_cov = ev["coverage"] - prev["coverage"]
                row.update({
                    "delta_literals": d_lit,
                    "delta_coverage": round(d_cov, 6),
                    "eff_cov_per_klit": round(1000 * d_cov / d_lit, 6),
                })
            rows.append(row)
            prev = ev
        if verbose:
            chain = " -> ".join("|".join(map(str, b)) for b in paths[pname])
            print(f"  {pname}: {chain}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/e2", help="output directory")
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
    path = os.path.join(args.out, "e2_paths.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\n{len(all_rows)} rows -> {path}  "
          f"({time.perf_counter() - t0:.1f}s total)")


if __name__ == "__main__":
    main()
