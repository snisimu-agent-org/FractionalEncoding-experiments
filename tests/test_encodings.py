"""Tests for the baseline encoders and metrics.

The count/structural tests run without a solver. The coverage tests need PySAT
and are skipped automatically if it is not installed.
"""
from __future__ import annotations

from itertools import combinations
from math import comb

import pytest

from amk.encodings import (
    Tree,
    at_most_k_approximate_hw,
    encode,
    at_most_k_pairwise,
    new_target_cnf,
)

try:
    import pysat  # noqa: F401
    HAVE_PYSAT = True
except Exception:
    HAVE_PYSAT = False

pysat_only = pytest.mark.skipif(not HAVE_PYSAT, reason="PySAT not installed")


# --- structural / count tests (no solver) ---------------------------------

def test_pairwise_clause_count():
    n, k = 7, 3
    cnf, _ = encode("pairwise", n, k)
    assert cnf.n_clauses == comb(n, k + 1)
    assert cnf.n_aux == 0


def test_sequential_has_aux_and_is_linear_ish():
    n, k = 10, 4
    cnf, _ = encode("sequential", n, k)
    # n*k register variables
    assert cnf.n_aux == n * k
    # sequential should be far smaller than pairwise for these sizes
    pw, _ = encode("pairwise", n, k)
    assert cnf.n_clauses < pw.n_clauses


def test_trivial_bounds():
    # k >= n  -> no constraint
    cnf, _ = encode("pairwise", 5, 5)
    assert cnf.n_clauses == 0
    # k == 0 (sequential) -> all targets false
    cnf, _ = encode("sequential", 5, 0)
    assert cnf.n_clauses == 5


# --- semantic equivalence by enumeration (no solver) ----------------------

def _models_pairwise(n, k):
    """Brute-force the set of target assignments allowed by pairwise (= exact)."""
    allowed = set()
    xs = list(range(1, n + 1))
    for t in range(0, n + 1):
        for trues in combinations(xs, t):
            if len(trues) <= k:
                allowed.add(frozenset(trues))
    return allowed


@pysat_only
def test_sequential_coverage_is_exact():
    from amk.metrics import coverage
    for n, k in [(6, 2), (8, 3), (8, 4)]:
        cnf, _ = encode("sequential", n, k)
        cov = coverage(cnf, n, k)
        assert cov["coverage"] == 1.0, (n, k, cov)


@pysat_only
def test_pairwise_coverage_is_exact():
    from amk.metrics import coverage
    cnf, _ = encode("pairwise", 7, 3)
    assert coverage(cnf, 7, 3)["coverage"] == 1.0


@pysat_only
def test_sequential_rejects_overfull():
    # Fixing k+1 trues must be UNSAT for an exact encoding.
    from amk.metrics import _solve_with_assumptions
    n, k = 8, 3
    cnf, _ = encode("sequential", n, k)
    xs = list(range(1, n + 1))
    overfull = set(range(1, k + 2))
    assumptions = [v if v in overfull else -v for v in xs]
    assert _solve_with_assumptions(cnf, assumptions, "glucose3") is False


# --- Approximate (2x2 cascade) -------------------------------------------

def test_approximate_requires_power_of_2_n():
    from amk.encodings import at_most_k_approximate, new_target_cnf
    cnf, xs = new_target_cnf(6)
    with pytest.raises(ValueError):
        at_most_k_approximate(cnf, xs, 3)


def test_approximate_requires_compatible_k():
    from amk.encodings import at_most_k_approximate, new_target_cnf
    # n=8 -> r=2 -> denom=4 -> k must be 4 or 8 (8 is trivial)
    cnf, xs = new_target_cnf(8)
    with pytest.raises(ValueError):
        at_most_k_approximate(cnf, xs, 3)


@pysat_only
def test_approximate_single_block_is_exact():
    # n=4 K=2 is a single 2x2 block; the cascade collapses to exact.
    from amk.metrics import coverage
    cnf, _ = encode("approximate", 4, 2)
    assert coverage(cnf, 4, 2)["coverage"] == 1.0


@pysat_only
def test_approximate_loses_coverage_when_cascading():
    # Cascading 2x2 must lose some valid assignments (the "approximate" gap).
    from amk.metrics import coverage
    cov_8 = coverage(encode("approximate", 8, 4)[0], 8, 4)["coverage"]
    cov_16 = coverage(encode("approximate", 16, 8)[0], 16, 8)["coverage"]
    assert cov_8 < 1.0 and cov_16 < cov_8
    # Headline numbers we expect (re-derived in research-log.md, 2026-06-24 PM)
    assert abs(cov_8 - 131 / 163) < 1e-9


@pysat_only
def test_approximate_is_sound():
    # Any (k+1)-subset, with the rest free, must still be UNSAT.
    from itertools import combinations
    from amk.metrics import _solve_with_assumptions
    for n, k in [(4, 2), (8, 4), (16, 8)]:
        cnf, _ = encode("approximate", n, k)
        xs = list(range(1, n + 1))
        # spot-check up to 16 subsets per (n,k)
        for trues in list(combinations(xs, k + 1))[:16]:
            sat = _solve_with_assumptions(cnf, list(trues), "glucose3")
            assert sat is False, (n, k, trues)


# --- Approximate h x w generator (P1: spec-beta-spectrum §2, β⃗ = 0⃗) -------

def _hw(n, k, levels, m):
    cnf, xs = new_target_cnf(n)
    info = at_most_k_approximate_hw(cnf, xs, k, Tree(levels, m))
    return cnf, info


def _canon(clauses):
    return sorted(tuple(sorted(c)) for c in clauses)


def test_tree_validation():
    with pytest.raises(ValueError):  # divisibility: h2*w2=3 not multiple of h1=2
        Tree(((2, 2), (3, 1)), 2)
    with pytest.raises(ValueError):
        Tree((), 2)
    with pytest.raises(ValueError):
        Tree(((2, 0),), 2)
    t = Tree.parse("2x3,2x3", 2)
    assert t.levels == ((2, 3), (2, 3)) and t.m == 2
    assert (t.d, t.l(1), t.l(2), t.L, t.n_g) == (2, 3, 2, 6, 36)


def test_hw_published_sizes_1_2_of_16():
    # [Nishimura2023] §3.1 size figures for approximate-at-most-1/2-of-16.
    cnf, info = _hw(16, 8, ((2, 2), (2, 2)), 2)
    assert (cnf.n_aux, cnf.n_clauses, cnf.n_literals) == (12, 58, 168)
    assert (info["k_top"], info["c_T"], info["c_F"]) == (2, 0, 0)


def test_hw_published_literal_series_1_2():
    # [Nishimura2023] Fig. 5 data: at-most-1/2 of n on the depth-cascaded
    # 2x2 models ((2,2) x d, m=2 with n = 4*2^d).
    for n, want in [(8, 64), (16, 168), (32, 376), (64, 792), (128, 1624)]:
        d = n.bit_length() - 3
        cnf, _ = _hw(n, n // 2, ((2, 2),) * d, 2)
        assert cnf.n_literals == want, (n, cnf.n_literals)


def test_hw_published_5_of_10_best_model():
    # [Nishimura2023] §3.2 best model for 5-of-10: h1=2, w1=3, m=2,
    # at-most-3 on top, fix 1 false + 1 true -> 140 literals.
    cnf, info = _hw(10, 5, ((2, 3),), 2)
    assert cnf.n_literals == 140
    assert (info["k_top"], info["c_T"], info["c_F"]) == (3, 1, 1)


def test_hw_infeasible_25_of_30():
    # [Nishimura2023] §3.2: at-most-25 of 30 cannot be generated by the
    # (2,4),(2,2),m=2 model with any fixing (k_g=28 needs 3 trues, 2 slots).
    with pytest.raises(ValueError, match="c_T=3"):
        _hw(30, 25, ((2, 4), (2, 2)), 2)
    with pytest.raises(ValueError, match="n_g=8"):
        _hw(10, 4, ((2, 2),), 2)  # tree too small for n


def test_hw_25_of_30_alternate_models():
    # The same §3.2 passage: 24- and 26-of-30 DO fit the (2,4),(2,2),m=2
    # model (top at-most-6 -> 24/32 resp. at-most-7 -> 28/32), and 25-of-30
    # fits the (2,3),(2,3),m=2 model instead. Pin the padding arithmetic.
    _, info = _hw(30, 24, ((2, 4), (2, 2)), 2)  # k_g=24: pure n-alignment
    assert (info["k_top"], info["c_T"], info["c_F"]) == (6, 0, 2)
    _, info = _hw(30, 26, ((2, 4), (2, 2)), 2)  # k_g=28 via at-most-7 top
    assert (info["k_top"], info["c_T"], info["c_F"]) == (7, 2, 0)
    _, info = _hw(30, 25, ((2, 3), (2, 3)), 2)  # n_g=36, L=6, k_g=30
    assert (info["k_top"], info["c_T"], info["c_F"]) == (5, 5, 1)


def test_hw_trivial_bounds():
    tree = Tree(((2, 2),), 2)
    cnf, _ = _hw(8, 8, ((2, 2),), 2)  # k >= n: no constraint
    assert cnf.n_clauses == 0
    cnf, _ = _hw(8, 0, ((2, 2),), 2)  # k == 0: unit clauses
    assert cnf.n_clauses == 8 and all(len(c) == 1 for c in cnf.clauses)
    cnf, xs = new_target_cnf(4)
    at_most_k_approximate_hw(cnf, xs, -1, tree)  # k < 0: UNSAT
    assert [] in cnf.clauses


def test_hw_equals_old_2x2_cascade():
    # The hardcoded 2x2 cascade is the T = [(2,1),(2,2)^(r-1); m=2] member of
    # the family; both encoders emit the identical CNF (same var numbering).
    for n, k, levels in [(8, 4, ((2, 1), (2, 2))),
                         (16, 8, ((2, 1), (2, 2), (2, 2)))]:
        old, _ = encode("approximate", n, k)
        new, _ = _hw(n, k, levels, 2)
        assert _canon(old.clauses) == _canon(new.clauses), (n, k)


@pysat_only
def test_hw_coverage_published_5_of_10():
    # [Nishimura2023] §3.2: the best 5-of-10 model covers 64.9% overall.
    from amk.metrics import coverage
    cnf, _ = _hw(10, 5, ((2, 3),), 2)
    cov = coverage(cnf, 10, 5)
    assert (cov["covered"], cov["total"]) == (414, 638)
    assert round(100 * cov["coverage"], 1) == 64.9


@pysat_only
def test_hw_coverage_1_2_of_16_published_split():
    # [Nishimura2023] §3.1 SOURCE DISCREPANCY (session 10): the published
    # size figures (12 aux / 58 clauses / 168 literals) belong to the deep
    # model [(2,2),(2,2); m=2], but the published coverages (68.2% overall,
    # 38.1% max-count) belong to the shallow model [(2,2); m=4]. No 16-leaf
    # admissible tree reproduces both at once (exhaustive sweep, research
    # log 2026-07-13). Both models are pinned here; at n=8 the two families
    # coincide and match the published 80.3%.
    from amk.metrics import coverage
    deep, _ = _hw(16, 8, ((2, 2), (2, 2)), 2)
    cov = coverage(deep, 16, 8)
    assert (cov["covered"], cov["total"]) == (17411, 39203)  # 44.4%, not 68.2%
    covm = coverage(deep, 16, 8, only_max_count=True)
    assert (covm["covered"], covm["total"]) == (1446, 12870)  # 11.2%

    shallow, info = _hw(16, 8, ((2, 2),), 4)
    assert (shallow.n_aux, shallow.n_clauses, shallow.n_literals) == (4, 134, 720)
    cov = coverage(shallow, 16, 8)
    assert (cov["covered"], cov["total"]) == (26755, 39203)
    assert round(100 * cov["coverage"], 1) == 68.2  # the published overall
    covm = coverage(shallow, 16, 8, only_max_count=True)
    assert (covm["covered"], covm["total"]) == (4902, 12870)
    assert round(100 * covm["coverage"], 1) == 38.1  # the published max-count

    eight, _ = _hw(8, 4, ((2, 2),), 2)
    cov = coverage(eight, 8, 4)
    assert (cov["covered"], cov["total"]) == (131, 163)  # published 80.3%


@pysat_only
def test_hw_soundness_and_coverage_matrix():
    # Exhaustive soundness (no >k assignment may extend) on small trees,
    # including mixed edge-ratio vectors l⃗ = (3,2) and (2,3) and padded
    # cases; coverage regressions pinned (session-10 enumeration).
    from amk.metrics import coverage, soundness_violations
    matrix = [
        # (levels, m, n, k, covered, total)
        (((2, 1), (2, 3)), 2, 12, 6, 1646, 2510),   # l⃗=(3,2)
        (((2, 1), (2, 3)), 2, 10, 4, 194, 386),     # l⃗=(3,2), c_T=2
        (((2, 1), (2, 2)), 3, 12, 6, 1808, 2510),   # l⃗=(2,3)
        (((2, 1), (2, 2)), 3, 11, 5, 688, 1024),    # l⃗=(2,3), c_T=1
        (((1, 2), (1, 3)), 2, 12, 6, 127, 2510),    # l⃗=(3,2), unary columns
        (((2, 3),), 2, 10, 5, 414, 638),            # the §3.2 best model
        (((2, 2),), 3, 10, 5, 467, 638),            # §3.2 alt model (2,2,m=3)
        (((2, 2), (2, 2)), 2, 10, 5, 134, 638),     # §3.2 alt model, 3F+3T
    ]
    for levels, m, n, k, covered, total in matrix:
        cnf, _ = _hw(n, k, levels, m)
        snd = soundness_violations(cnf, n, k)
        assert snd["violations"] == 0, (levels, m, n, k, snd)
        cov = coverage(cnf, n, k)
        assert (cov["covered"], cov["total"]) == (covered, total), \
            (levels, m, n, k, cov)


# --- Fractional 4-var block ----------------------------------------------

def test_fractional_block_clause_count():
    # Block: 1 + 1 + 1 + 4 + 6 + 6 + 4 + 1 + 1 = 25 propagation clauses.
    # at_most_k_fractional then adds 4 fixing units (or 2 for k=4).
    from amk.encodings import fractional_block_4, new_target_cnf
    cnf, xs = new_target_cnf(4)
    fractional_block_4(cnf, xs)
    assert cnf.n_clauses == 25
    assert cnf.n_aux == 4


def test_fractional_only_supports_n_4_for_now():
    from amk.encodings import at_most_k_fractional, new_target_cnf
    cnf, xs = new_target_cnf(8)
    with pytest.raises(NotImplementedError):
        at_most_k_fractional(cnf, xs, 4)


@pysat_only
def test_fractional_is_exact_on_n_4():
    # The whole point of fine-tuning vars: completeness restored on n=4.
    from amk.metrics import coverage
    for k in range(0, 5):
        cnf, _ = encode("fractional", 4, k)
        cov = coverage(cnf, 4, k)
        assert cov["coverage"] == 1.0, (k, cov)


@pysat_only
def test_fractional_rejects_overfull():
    from itertools import combinations
    from amk.metrics import _solve_with_assumptions
    for k in range(0, 4):
        cnf, _ = encode("fractional", 4, k)
        for trues in combinations(range(1, 5), k + 1):
            sat = _solve_with_assumptions(cnf, list(trues), "glucose3")
            assert sat is False, (k, trues)
