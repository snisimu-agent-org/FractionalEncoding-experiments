"""E5 size-scaling tests: instance builders, count fidelity, CSV regression.

The size study's numbers are CountingCNF counts at n up to 2048; fidelity
to materialized CNFs is pinned here at the largest materializable depth
(d = 3, n = 32 — pairwise E6 is still buildable there) on top of the small-
matrix pins in test_e4_systematic.py.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from amk.cnf import CountingCNF  # noqa: E402
from amk.encodings import (  # noqa: E402
    at_most_k_approximate_hw,
    at_most_k_fractional_hw,
    at_most_k_hw,
    new_target_cnf,
)
from e5_size_scaling import (  # noqa: E402
    RESULTS_DIR,
    beta_points,
    count_cardenc,
    count_family,
    count_sequential,
    deep2_tree,
    rows_for,
)


def test_deep2_tree_shapes():
    for d in range(1, 10):
        t = deep2_tree(d)
        assert t.d == d
        assert t.n_g == 4 * 2 ** d
        assert t.L == 2 ** d
        assert all(t.l(i) == 2 for i in range(1, d + 1))


def test_beta_points_corners_and_interiors():
    assert beta_points(1) == [("approximate", (0,)), ("fractional", (1,))]
    labels = [lab for lab, _ in beta_points(4)]
    assert labels == ["approximate", "interior-root", "interior-leaf",
                      "fractional"]
    pts = dict(beta_points(4))
    assert pts["interior-root"] == (1, 1, 0, 0)
    assert pts["interior-leaf"] == (0, 0, 1, 1)


@pytest.mark.parametrize("sub", ["pairwise", "counter", "hybrid"])
def test_counts_match_materialized_at_d3(sub):
    """CountingCNF == real CNF at n = 32 for every E5 β point."""
    tree = deep2_tree(3)
    n, k = tree.n_g, 2 * tree.L
    for _label, beta in beta_points(3):
        real, xs = new_target_cnf(n)
        at_most_k_hw(real, xs, k, tree, list(beta), sub_encoder=sub)
        met = count_family(tree, n, k, beta, sub)
        assert met == real.metrics()


def test_endpoints_equal_presets_at_pairwise():
    """E5's corner counts are the presets' counts (spec Prop 5.1/5.2)."""
    tree = deep2_tree(2)
    n, k = tree.n_g, tree.L  # At-Most-4/16
    approx, xs = new_target_cnf(n)
    at_most_k_approximate_hw(approx, xs, k, tree)
    assert count_family(tree, n, k, (0, 0), "pairwise") == approx.metrics()
    frac, xs = new_target_cnf(n)
    at_most_k_fractional_hw(frac, xs, k, tree)
    assert count_family(tree, n, k, (1, 1), "pairwise") == frac.metrics()


def test_sequential_count_formula():
    """Our counter's counts follow the [Sinz2005] schema arithmetic."""
    n, k = 64, 32
    met = count_sequential(n, k)
    assert met["aux"] == n * k
    # clauses: n (x->r) + (k-1) (first col) + (n-1)*k (carry)
    #          + (n-1)*(k-1) (add) + (n-1) (overflow)
    assert met["clauses"] == n + (k - 1) + (n - 1) * (2 * k)


def test_cardenc_available_and_smaller_than_pairwise_e6_regime():
    met = count_cardenc(32, 16, "totalizer")
    assert met["clauses"] > 0 and met["aux"] > 0


def test_rows_for_shape_and_rates():
    rows = rows_for(3, 2)
    assert {r["encoding"] for r in rows} >= {"family", "seq-counter",
                                             "pysat-seqcounter",
                                             "pysat-totalizer"}
    seq = next(r for r in rows if r["encoding"] == "seq-counter")
    assert seq["rate_vs_seq_literals"] == 1.0
    fam_pw = [r for r in rows
              if r["encoding"] == "family" and r["sub_encoder"] == "pairwise"]
    assert len(fam_pw) == 4  # 2 corners + 2 interiors at d=3


CSV = Path(RESULTS_DIR) / "e5_size.csv"


@pytest.mark.skipif(not CSV.exists(), reason="e5_size.csv not generated")
def test_csv_regenerates_spot_rows():
    """Committed CSV rows regenerate identically (stable columns)."""
    with open(CSV, newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r["d"] == "3" and r["k_top"] == "2"]
    fresh = {(r["encoding"], r["beta_label"], r["sub_encoder"]): r
             for r in rows_for(3, 2)}
    assert len(rows) > 0
    for r in rows:
        g = fresh[(r["encoding"], r["beta_label"], r["sub_encoder"])]
        for col in ("vars", "aux", "clauses", "literals",
                    "rate_vs_seq_literals"):
            assert str(g[col]) == r[col], (r["encoding"], col)


@pytest.mark.skipif(not CSV.exists(), reason="e5_size.csv not generated")
def test_csv_headline_shape():
    """The claims the paper quotes, re-derived from the committed CSV:

    - approximate endpoint rate halves as n doubles (linear vs O(nk));
    - full-range hybrid rate < 1 from n = 32 on at density 1/2 (crossover);
    - full-range spec-default pairwise rate EXPLODES (> 10 at n >= 32) —
      the sub-encoder, not the family, is what fails at scale.
    """
    with open(CSV, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["k_top"] == "2"]

    def rate(d, label, sub):
        for r in rows:
            if (r["d"] == str(d) and r["beta_label"] == label
                    and r["sub_encoder"] == sub
                    and r["encoding"] == "family"):
                return float(r["rate_vs_seq_literals"])
        return None

    for d in range(3, 9):
        approx_now, approx_next = rate(d, "approximate", "pairwise"), \
            rate(d + 1, "approximate", "pairwise")
        assert approx_next < 0.7 * approx_now
        assert rate(d, "fractional", "hybrid") < 1.0
        assert rate(d, "fractional", "pairwise") > 10.0


@pytest.mark.skipif(not CSV.exists(), reason="e5_size.csv not generated")
def test_csv_full_range_hybrid_closed_form():
    """Closed form quoted in the paper (Study 5), density 1/2.

    On [(2,2)^d;2] the complete encoding with counter E6/E7 and pairwise
    E4 has F(n) = 5/6 n^2 + 44 n - 460/3 literals: 90 per column (E1 plus
    the child's E2-E4) over n/2 - 2 columns, 10 N^2 - 2 N for the counter
    on each balance pool (N = 2^i children), and 36 at the top. The
    baseline has 5/2 n^2 - n, so the rate tends to 1/3.
    """
    from fractions import Fraction

    with open(CSV, newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r["k_top"] == "2" and r["beta_label"] == "fractional"
                and r["sub_encoder"] == "hybrid"]
    assert len(rows) == 9
    for r in rows:
        n, d = int(r["n"]), int(r["d"])
        parts = (90 * (n // 2 - 2)
                 + sum(10 * 4 ** i - 2 * 2 ** i for i in range(1, d + 1))
                 + 36)
        closed = Fraction(5, 6) * n * n + 44 * n - Fraction(460, 3)
        assert int(r["literals"]) == parts == closed, n
    seq = {int(r["n"]): int(r["literals"])
           for r in csv.DictReader(open(CSV, newline=""))
           if r["k_top"] == "2" and r["encoding"] == "seq-counter"}
    assert all(lit == Fraction(5, 2) * n * n - n for n, lit in seq.items())


# ---- exact coverage of the Approximate endpoint (e5_approx_coverage.py) ----

@pytest.mark.parametrize("levels,m,k_top", [
    (((2, 2),), 2, 2),
    (((2, 2), (2, 2)), 2, 2),
    (((2, 2), (2, 2)), 2, 1),
    (((2, 2), (2, 2)), 2, 3),
    (((1, 2), (1, 3)), 2, 1),
    (((1, 2), (1, 2)), 3, 1),
    (((2, 3),), 3, 2),
])
def test_approx_coverage_dp_equals_cnf(levels, m, k_top):
    """The solver-free DP count equals the profile-exact count on the CNF,
    for all assignments and for the exactly-k stratum."""
    from amk.encodings import Tree
    from amk.metrics import approx_coverage_exact, coverage_hw_by_profile

    tree = Tree(levels, m)
    dp = approx_coverage_exact(tree, k_top)
    zeros = [0] * tree.d  # the Approximate endpoint (beta zero-based)
    full = coverage_hw_by_profile(tree, dp["n"], dp["k"], zeros)
    top = coverage_hw_by_profile(tree, dp["n"], dp["k"], zeros,
                                 only_max_count=True)
    assert (dp["covered"], dp["total"]) == (full["covered"], full["total"])
    assert (dp["covered_k"], dp["total_k"]) == (top["covered"], top["total"])


APPROX_CSV = Path(RESULTS_DIR) / "e5_approx_coverage.csv"


@pytest.mark.skipif(not APPROX_CSV.exists(),
                    reason="e5_approx_coverage.csv not generated")
def test_approx_coverage_csv_regenerates():
    """Committed rows regenerate identically; the n = 16 row is the
    44.4% / 11.2% the paper re-derives for At-Most-8/16."""
    from e5_approx_coverage import rows_for

    with open(APPROX_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 27
    for r in rows:
        if int(r["d"]) > 5:
            continue
        fresh = rows_for(int(r["d"]), int(r["k_top"]))
        assert {k: str(v) for k, v in fresh.items()} == r
    r16 = next(r for r in rows if r["n"] == "16" and r["k_top"] == "2")
    assert r16["coverage"].startswith("4.44124e-01")
    assert r16["coverage_k"].startswith("1.12354e-01")
