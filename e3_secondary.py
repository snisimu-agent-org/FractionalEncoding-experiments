"""E3 secondary metrics: UP-refutation + solve time on the E3 instances.

Starts the plan's P4 secondary-metrics item
("UP-refutes (`metrics.up_refutes_overfull`), solve_time on 1-2
solvers"). This is the runtime/UP axis the whole lab line leaves open
([NojiriA14]'s restructuring attempt): when K+1 targets are fixed true, does unit
propagation ALONE refute, and how long does a full solver take?

Per (instance, encoding) row:
- up_refutes      — metrics.up_refutes_overfull (propagate-only, no
                    decisions), one solver;
- unsat_ms_*      — median wall-clock of the same over-full query with
                    full search, per solver (glucose3 / minisat22);
- sizes           — vars/aux/clauses/literals for context.

Encodings: the β⃗ lattice corners of each E3 tree (Approximate β⃗ = 0⃗,
Fractional β⃗ = l⃗−1⃗, plus interior points on the [(2,3);4] tree), the
Counter (Sinz sequential — the UP-friendly baseline), and Pairwise where
small enough. Expectation from the literature (to be MEASURED, not
assumed): Counter UP-refutes, the family encodings do not.

Usage:  python e3_secondary.py [--out results/e3] [--repeats 5]
Output: results/e3/e3_secondary.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import time

from amk.encodings import (
    Tree,
    at_most_k_hw,
    at_most_k_pairwise,
    at_most_k_sequential,
    new_target_cnf,
)
from amk.metrics import solve_time, up_refutes_overfull

# instance label, levels (None = flat baseline only), m, n, k, betas to run
INSTANCES = [
    ("deep-16", ((2, 2), (2, 2)), 2, 16, 8, [(0, 0), (1, 1)]),
    ("published-5of10", ((2, 3),), 2, 10, 5, [(0,), (1,)]),
    ("2x3-2x2-m2-12of24", ((2, 3), (2, 2)), 2, 24, 12, [(0, 0), (1, 1)]),
    ("2x3-m4-12of24", ((2, 3),), 4, 24, 12, [(0,), (1,), (2,), (3,)]),
]

FIELDS = ["instance", "encoding", "n", "k", "vars", "aux", "clauses",
          "literals", "up_refutes", "up_solver", "unsat_ms_glucose3",
          "unsat_ms_minisat22", "repeats", "elapsed_s"]


def measure(label, encoding, cnf, n, k, *, repeats):
    t0 = time.perf_counter()
    overfull = list(range(1, k + 2))  # k+1 trues: violates At-Most-k
    up = up_refutes_overfull(cnf, n, k)
    times = {}
    for solver in ("glucose3", "minisat22"):
        st = solve_time(cnf, assumptions=overfull, solver_name=solver,
                        repeats=repeats)
        assert st["sat"] is False, (label, encoding, solver)
        times[solver] = round(1000 * st["median_s"], 4)
    return {
        "instance": label, "encoding": encoding, "n": n, "k": k,
        **cnf.metrics(),
        "up_refutes": up["up_refutes"], "up_solver": "minisat22",
        "unsat_ms_glucose3": times["glucose3"],
        "unsat_ms_minisat22": times["minisat22"],
        "repeats": repeats,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/e3")
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for label, levels, m, n, k, betas in INSTANCES:
        tree = Tree(levels, m)
        for beta in betas:
            cnf, xs = new_target_cnf(n)
            at_most_k_hw(cnf, xs, k, tree, list(beta))
            enc = "hw beta=" + "|".join(map(str, beta))
            rows.append(measure(label, enc, cnf, n, k,
                                repeats=args.repeats))
        cnf, xs = new_target_cnf(n)
        at_most_k_sequential(cnf, xs, k)
        rows.append(measure(label, "counter", cnf, n, k,
                            repeats=args.repeats))
        if n <= 16:
            cnf, xs = new_target_cnf(n)
            at_most_k_pairwise(cnf, xs, k)
            rows.append(measure(label, "pairwise", cnf, n, k,
                                repeats=args.repeats))
        for r in rows[-4:]:
            if r["instance"] == label:
                print(f"  {label:16s} {r['encoding']:14s} "
                      f"UP-refutes={str(r['up_refutes']):5s} "
                      f"unsat glucose {r['unsat_ms_glucose3']:.2f} ms / "
                      f"minisat {r['unsat_ms_minisat22']:.2f} ms")
    path = os.path.join(args.out, "e3_secondary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {path}")


if __name__ == "__main__":
    main()
