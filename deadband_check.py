"""Dead-band conjecture checker (P4 session 13): the full verdict matrix.

Session-12 finding 2 conjectured

    E(T, k_top, β⃗) is complete  ⟺  2βᵢ ≥ lᵢ − 1 on every edge (β zero-based).

This script decides completeness EXACTLY (via `metrics.coverage_hw_by_profile`)
at every β⃗ lattice point of every matrix instance and compares with the
conjecture's prediction. Result (session 13, research-log): REFUTED both ways
— 13 "if" violations (budget overload / donation cap), 3 "only-if" violations
(all on single-child N = 1 edges). A fast subset of the verdicts is pinned in
tests/test_dead_band.py; this script reproduces the whole matrix.

    python deadband_check.py            # the cheap 95 points (< 5 s)
    python deadband_check.py --heavy    # + the 11 E6-explosive points (~2.5 min,
                                        #   builds C(24,13) ≈ 2.5M-clause E6s)
    python deadband_check.py --heavy --csv results/e1/e1_deadband.csv

The committed results/e1/e1_deadband.csv is the --heavy run over all 106
points of the 22-instance matrix (2026-10-24): 13 "if" violations and
3 "only-if" violations, the latter all on the two single-child (N = 1)
shapes, which contribute 7 of the 106 points.
"""
from __future__ import annotations

import argparse
import csv
import time
from itertools import product
from math import comb

from amk.encodings import Tree, hw_alignment
from amk.metrics import coverage_hw_by_profile

E6_GUARD = 500_000  # pairwise E6 clauses beyond this need --heavy

# (label, levels, m, n, k, note)
MATRIX = [
    ("l3-N2",      ((2, 2),), 3, 12, 6, "N=2, k_top=2, unpadded"),
    ("l3-N2-pad",  ((2, 2),), 3, 10, 5, "N=2, k_top=2, c_T=1 c_F=1"),
    ("l3-N3-h1",   ((1, 3),), 3,  9, 6, "N=3 > k_top=2, h=1, unpadded"),
    ("l3-N3-h2",   ((2, 3),), 3, 18, 6, "N=3 > k_top=2, h=2, unpadded"),
    ("l3-N3-kt1",  ((2, 3),), 3, 18, 3, "N=3, k_top=1, unpadded"),
    ("l3-N3-pad",  ((2, 3),), 3, 16, 5, "N=3, k_top=2, c_T=1 c_F=1"),
    ("l4-N2-pad",  ((2, 2),), 4, 12, 6, "session-12 anchor, c_T=2 c_F=2"),
    ("l4-N2",      ((2, 2),), 4, 16, 8, "N=2, k_top=2, unpadded"),
    ("l4-N4",      ((1, 4),), 4, 16, 4, "N=4, k_top=1, unpadded"),
    ("l4-N4-pad",  ((1, 4),), 4, 15, 3, "N=4, k_top=1, c_T=1"),
    ("l5-N2",      ((1, 2),), 5, 10, 5, "N=2, k_top=1, unpadded"),
    ("l5-N2-pad",  ((1, 2),), 5,  9, 4, "N=2, k_top=1, c_T=1"),
    ("l5-N3",      ((1, 3),), 5, 15, 5, "N=3, k_top=1, unpadded"),
    ("l6-N2",      ((1, 2),), 6, 12, 6, "N=2, k_top=1, unpadded"),
    ("l6-N2-pad",  ((1, 2),), 6, 10, 5, "N=2, k_top=1, c_T=1 c_F=1"),
    ("d2-l23",     ((1, 2), (1, 2)), 3, 12, 6, "l=(2,3), k_top=1"),
    ("d2-l23-pad", ((1, 2), (1, 2)), 3, 10, 5, "l=(2,3), c_T=1 c_F=1"),
    ("d2-l33",     ((1, 2), (1, 3)), 3, 18, 9, "l=(3,3), k_top=1"),
    ("d2-l33-pad", ((1, 2), (1, 3)), 3, 15, 6, "l=(3,3), c_T=3"),
    ("d2-l24",     ((1, 2), (1, 2)), 4, 16, 8, "l=(2,4), k_top=1"),
    ("w1-l4",      ((2, 1),), 4,  8, 4, "N=1 single child (dead dial)"),
    ("w1-l3",      ((3, 1),), 3,  9, 3, "N=1 single child (dead dial)"),
]


def e6_clauses(tree: Tree, beta: list[int]) -> int:
    return sum(
        comb(tree.N(i) * 2 * b, tree.N(i) * b + 1)
        for i, b in enumerate(beta, start=1) if b >= 1
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--heavy", action="store_true",
                    help="also run points whose pairwise E6 exceeds the guard")
    ap.add_argument("--csv", default=None, help="write verdicts to CSV")
    args = ap.parse_args()

    rows = []
    n_viol_if = n_viol_oif = n_pts = n_skip = 0
    t_start = time.perf_counter()
    for label, levels, m, n, k, note in MATRIX:
        tree = Tree(levels, m)
        ls = [tree.l(i) for i in range(1, tree.d + 1)]
        k_top, c_t, c_f = hw_alignment(tree, n, k)
        print(f"=== {label}: T=[{levels};{m}] At-Most-{k}/{n} l={ls} "
              f"k_top={k_top} c_T={c_t} c_F={c_f}  ({note})")
        for beta in product(*(range(l) for l in ls)):
            predict = all(2 * b >= l - 1 for b, l in zip(beta, ls))
            if e6_clauses(tree, list(beta)) > E6_GUARD and not args.heavy:
                print(f"  beta={beta}: skipped (pairwise E6 explosion; --heavy)")
                n_skip += 1
                continue
            r = coverage_hw_by_profile(tree, n, k, list(beta), collect_lost=3)
            n_pts += 1
            agree = r["complete"] == predict
            if not agree and predict:
                n_viol_if += 1
            if not agree and not predict:
                n_viol_oif += 1
            print(f"  beta={beta}: complete={r['complete']} predict={predict}"
                  f" {'OK' if agree else 'VIOLATION'}"
                  f"  cov={r['covered']}/{r['total']}"
                  f"{'  lost=' + str(r['lost_profiles']) if r['lost_profiles'] else ''}")
            rows.append({
                "label": label, "levels": str(levels), "m": m, "n": n, "k": k,
                "beta": "|".join(map(str, beta)), "predict": predict,
                "complete": r["complete"], "covered": r["covered"],
                "total": r["total"],
                "lost": ";".join(map(str, r["lost_profiles"])),
            })
    print(f"\n{n_pts} points checked ({n_skip} skipped), "
          f"{n_viol_if} 'if' violations, {n_viol_oif} 'only-if' violations "
          f"({time.perf_counter() - t_start:.1f}s)")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"-> {args.csv}")


if __name__ == "__main__":
    main()
