"""E5 companion: exact coverage of the Approximate endpoint at scale.

Study 5 measures the size of the family's deep all-ratio-2 trees
T_d = [(2,2)^d; 2] up to n = 2 048 but, with the profile method, coverage
is exact only up to about n = 24. For the Approximate endpoint (range
vector all zeros) coverage needs no solver: `metrics.approx_coverage_exact`
counts the accepted assignments by dynamic programming over the tree. This
driver tabulates it on the Study 5 trees at the three top densities.

Columns: coverage over all assignments with at most k trues, and
coverage_k over the assignments with exactly k trues. Both are exact
rationals; the CSV prints the integer counts for the sizes where they are
short (n <= 128) and six significant digits throughout.

Usage: python e5_approx_coverage.py     # -> results/e5/e5_approx_coverage.csv
"""
from __future__ import annotations

import csv
import os
from fractions import Fraction

from amk.encodings import Tree
from amk.metrics import approx_coverage_exact

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "results", "e5")
FIELDS = ["shape", "d", "n", "k", "k_top", "density",
          "coverage", "coverage_k", "covered", "total",
          "covered_k", "total_k"]
MAX_D = 9
PRINT_COUNTS_UP_TO_N = 128


def sci(x: Fraction) -> str:
    """Six significant digits; exact rationals underflow floats at n >= 512."""
    if x == 0:
        return "0"
    e = 0
    while x >= 10:
        x /= 10
        e += 1
    while x < 1:
        x *= 10
        e -= 1
    return f"{float(x):.5f}e{e:+03d}"


def rows_for(d: int, k_top: int) -> dict:
    r = approx_coverage_exact(Tree(((2, 2),) * d, 2), k_top)
    small = r["n"] <= PRINT_COUNTS_UP_TO_N
    return {
        "shape": f"[(2x2)^{d};2]", "d": d, "n": r["n"], "k": r["k"],
        "k_top": k_top, "density": k_top / 4,
        "coverage": sci(Fraction(r["covered"], r["total"])),
        "coverage_k": sci(Fraction(r["covered_k"], r["total_k"])),
        "covered": r["covered"] if small else "",
        "total": r["total"] if small else "",
        "covered_k": r["covered_k"] if small else "",
        "total_k": r["total_k"] if small else "",
    }


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "e5_approx_coverage.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for d in range(1, MAX_D + 1):
            for k_top in (1, 2, 3):
                row = rows_for(d, k_top)
                w.writerow(row)
                if k_top == 2:
                    print(f"n={row['n']:>5} k={row['k']:>5} "
                          f"coverage {row['coverage']}  "
                          f"coverage_k {row['coverage_k']}")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
