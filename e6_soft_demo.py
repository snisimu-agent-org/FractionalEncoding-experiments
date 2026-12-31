"""E6exp soft-constraint demo: a downstream task working the β⃗ dial, end to end.

P6's third study. The lineage built Approximate for
soft constraints [Nishimura2023] and the paper asserts that role; this driver
WORKS it: two downstream tasks run on the actual CNFs with actual solvers,
so "an interior point does the job at a fraction of the cost" becomes a
measured statement instead of an asserted one. No runtime-competitiveness
claims (paper Scope); wall-clock is recorded descriptively only.

Task 1 — weighted selection (MaxSAT): n items with seeded integer weights,
hard constraint = E(T, k_top, β⃗), soft unit clause (x_i, w_i) per item,
solved with RC2 in its stratified/BLO configuration (RC2Stratified —
plain RC2 already needs ~16 s/call at n = 24 β⃗ = 0 where stratification
takes 0.2 s; recorded per-call wall time stays descriptive only). The
task optimum is the top-k
weight sum (weights positive, so any complete encoding attains it —
Theorem completeness in action); an incomplete β⃗ pays an optimality gap
iff the covered class misses every maximum-weight k-subset. Reported per
(instance, β⃗, seed): attained weight, optimum, gap%, plus the solved CNF's
size and the RC2 wall time.

Task 2 — solution enumeration (the sampling/diversity story): how many
DISTINCT feasible selections can a blocking-clause enumerator actually
extract from the encoding, capped at ENUM_CAP models, split by true-count
stratum. At the exact-tier sizes the per-stratum yields are cross-checked
against the profile-exact covered counts (metrics.coverage_hw_by_profile) —
the end-to-end confirmation that coverage numbers ARE extractable solutions.

Sub-encoder: spec-default pairwise on all four instances (uniform, and
comparable with E1's cost numbers; none has a wide enough edge to make
pairwise E6 heavy). All four stay within profile-exact reach, so every
enumeration yield is cross-checked against exact covered counts.
Instance-size note: n = 32/48 variants ([(2x4);4], [(2x4);6]) were tried
and dropped — RC2, stratified or not, needs minutes per call there at
mid/high β⃗ (recorded observation, not a claim), which would have turned
a coverage demo into an accidental runtime study.

Usage:
    python e6_soft_demo.py                  # -> results/e6/*.csv
    python e6_soft_demo.py --seeds 5        # quicker
    python e6_soft_demo.py --only 2x2-m5-10of20
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import time
from itertools import product

from amk.encodings import Tree, at_most_k_hw, new_target_cnf
from amk.metrics import coverage_hw_by_profile
from e1_sweep import counter_literals
from e4_summary import hybrid_literals

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "results", "e6")
ENUM_CAP = 2000
WEIGHT_LO, WEIGHT_HI = 1, 100

# label, levels, m, n, k, sub_encoder, exact (profile cross-check?)
INSTANCES = [
    ("2x2-m4-6of12", ((2, 2),), 4, 12, 6, "pairwise", True),
    ("mixed-l23-6of12", ((1, 2), (1, 2)), 3, 12, 6, "pairwise", True),
    ("2x2-m5-10of20", ((2, 2),), 5, 20, 10, "pairwise", True),
    ("2x3-m4-12of24", ((2, 3),), 4, 24, 12, "pairwise", True),
]

T1_FIELDS = [
    "instance", "levels", "m", "n", "k", "sub_encoder",
    "beta", "seed", "opt_weight", "got_weight", "gap_pct",
    "clauses", "literals", "solve_s",
    # cost columns the paper's Table 6 prints (review 2026-10-03, B12):
    # the sequential-counter baseline, the literal rate at the solved
    # sub-encoder, and the same lattice point under the counter E6
    # ("hybrid") sub-encoder of Study 5, which has the same solution set.
    "counter_literals", "literal_rate",
    "literals_counter_e6", "rate_counter_e6",
]


_HYBRID_CACHE: dict = {}


def cost_columns(levels, m, n, k, beta, literals) -> dict:
    """The four cost columns of T1_FIELDS for one lattice point."""
    levels_s = ";".join(f"{h}x{w}" for h, w in levels)
    key = (levels_s, m, n, k)
    if key not in _HYBRID_CACHE:
        _HYBRID_CACHE[key] = hybrid_literals(levels_s, m, n, k)
    ctr = counter_literals(n, k)
    hyb = _HYBRID_CACHE[key][tuple(beta)]
    return {"counter_literals": ctr,
            "literal_rate": round(literals / ctr, 4),
            "literals_counter_e6": hyb,
            "rate_counter_e6": round(hyb / ctr, 4)}
T2_FIELDS = [
    "instance", "levels", "m", "n", "k", "sub_encoder", "beta",
    "cap", "models_found", "capped", "stratum_counts",
    "exact_covered_by_stratum", "strata_match", "enum_s",
    "clauses", "literals",
]


def build_cnf(levels, m, n, k, beta, sub_encoder):
    tree = Tree(levels, m)
    cnf, xs = new_target_cnf(n)
    at_most_k_hw(cnf, xs, k, tree, list(beta), sub_encoder=sub_encoder)
    return tree, cnf, xs


def betas_of(levels, m):
    tree = Tree(levels, m)
    ls = [tree.l(i) for i in range(1, tree.d + 1)]
    return list(product(*(range(l) for l in ls)))


# --------------------------------------------------------------------------
# Task 1: RC2 MaxSAT weighted selection
# --------------------------------------------------------------------------
def maxsat_row(label, levels, m, n, k, sub, beta, seed):
    from pysat.examples.rc2 import RC2Stratified
    from pysat.formula import WCNF

    rng = random.Random(seed)
    weights = [rng.randint(WEIGHT_LO, WEIGHT_HI) for _ in range(n)]
    opt = sum(sorted(weights, reverse=True)[:k])

    _tree, cnf, xs = build_cnf(levels, m, n, k, beta, sub)
    wcnf = WCNF()
    for cl in cnf.clauses:
        wcnf.append(cl)
    for x, w in zip(xs, weights):
        wcnf.append([x], weight=w)

    t0 = time.perf_counter()
    with RC2Stratified(wcnf) as rc2:
        model = rc2.compute()
    solve_s = time.perf_counter() - t0
    assert model is not None  # the hard part is satisfiable at every beta
    got = sum(w for x, w in zip(xs, weights) if model[x - 1] > 0)

    return {
        "instance": label,
        "levels": ";".join(f"{h}x{w}" for h, w in levels), "m": m,
        "n": n, "k": k, "sub_encoder": sub,
        "beta": "|".join(map(str, beta)), "seed": seed,
        "opt_weight": opt, "got_weight": got,
        "gap_pct": round(100 * (opt - got) / opt, 4),
        "clauses": cnf.n_clauses, "literals": cnf.n_literals,
        "solve_s": round(solve_s, 3),
        **cost_columns(levels, m, n, k, beta, cnf.n_literals),
    }


# --------------------------------------------------------------------------
# Task 2: blocking-clause enumeration yield
# --------------------------------------------------------------------------
def enumeration_row(label, levels, m, n, k, sub, beta, *, exact,
                    cap=ENUM_CAP, solver_name="glucose3"):
    from pysat.solvers import Solver

    tree, cnf, xs = build_cnf(levels, m, n, k, beta, sub)
    strata: dict[int, int] = {}
    t0 = time.perf_counter()
    found = 0
    with Solver(name=solver_name, bootstrap_with=cnf.clauses) as s:
        while found < cap and s.solve():
            model = s.get_model()
            trues = [x for x in xs if model[x - 1] > 0]
            strata[len(trues)] = strata.get(len(trues), 0) + 1
            found += 1
            # block this projection
            s.add_clause([-x if model[x - 1] > 0 else x for x in xs])
    enum_s = time.perf_counter() - t0

    exact_str = ""
    match = ""
    if exact:
        full = coverage_hw_by_profile(tree, n, k, list(beta),
                                      sub_encoder=sub)
        mc = coverage_hw_by_profile(tree, n, k, list(beta),
                                    only_max_count=True, sub_encoder=sub)
        # consistency: enumerator yield equals total covered when not
        # capped, and the max-count-stratum yield equals mc covered.
        exact_str = f"total={full['covered']};k={mc['covered']}"
        if found < cap:
            match = str(found == full["covered"]
                        and strata.get(k, 0) == mc["covered"])
        else:
            match = "capped"

    return {
        "instance": label,
        "levels": ";".join(f"{h}x{w}" for h, w in levels), "m": m,
        "n": n, "k": k, "sub_encoder": sub,
        "beta": "|".join(map(str, beta)),
        "cap": cap, "models_found": found, "capped": found >= cap,
        "stratum_counts": ";".join(
            f"{t}:{c}" for t, c in sorted(strata.items())),
        "exact_covered_by_stratum": exact_str, "strata_match": match,
        "enum_s": round(enum_s, 3),
        "clauses": cnf.n_clauses, "literals": cnf.n_literals,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--only")
    ap.add_argument("--skip-enum", action="store_true")
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    t1_path = os.path.join(RESULTS_DIR, "e6_soft.csv")
    t2_path = os.path.join(RESULTS_DIR, "e6_sampling.csv")
    with open(t1_path, "w", newline="") as f1, \
            open(t2_path, "w", newline="") as f2:
        w1 = csv.DictWriter(f1, fieldnames=T1_FIELDS)
        w1.writeheader()
        w2 = csv.DictWriter(f2, fieldnames=T2_FIELDS)
        w2.writeheader()
        for label, levels, m, n, k, sub, exact in INSTANCES:
            if args.only and label != args.only:
                continue
            print(f"=== {label} (At-Most-{k}/{n}, {sub})")
            for beta in betas_of(levels, m):
                gaps = []
                for seed in range(args.seeds):
                    row = maxsat_row(label, levels, m, n, k, sub, beta,
                                     seed)
                    w1.writerow(row)
                    gaps.append(row["gap_pct"])
                if not args.skip_enum:
                    row2 = enumeration_row(label, levels, m, n, k, sub,
                                           beta, exact=exact)
                    w2.writerow(row2)
                zero = sum(1 for g in gaps if g == 0)
                print(f"  beta={'|'.join(map(str, beta))}: "
                      f"gap mean {sum(gaps) / len(gaps):.2f}% "
                      f"max {max(gaps):.2f}% zero {zero}/{len(gaps)}"
                      + (f"; enum {row2['models_found']}"
                         f" (match={row2['strata_match']})"
                         if not args.skip_enum else ""))
    print(f"-> {t1_path}\n-> {t2_path}")


if __name__ == "__main__":
    main()
