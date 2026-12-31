"""E4 machinery tests: sub-encoder invariance, CountingCNF, the enumerator.

The three pillars the systematic sweep stands on (study E4):

1. the counter sub-encoder never changes the solution set over the targets
   (paper §4.3's U-axis claim, here pinned by projected-model-set equality
   AND profile-coverage equality);
2. CountingCNF reports exactly the counts a materialized CNF would
   (so spec-default pairwise counts can be taken where materialization
   cannot fit in memory);
3. the shape enumerator is complete and correct on a hand-checkable budget,
   and the T0 contraction is ratio-preserving.
"""
from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from amk.cnf import CNF, CountingCNF, VarPool  # noqa: E402
from amk.encodings import (  # noqa: E402
    Tree,
    at_most_k_hw,
    new_target_cnf,
)
from amk.metrics import coverage_hw_by_profile  # noqa: E402
from e4_systematic import (  # noqa: E402
    contract_once,
    enumerate_shapes,
    lattice_size,
    live_dial,
    native_ks,
    shape_class,
    shape_id,
)

# Small cross-section of the family: d = 1 and 2, l > 2 edges, padding.
MATRIX = [
    (((2, 2),), 4, 12, 6),      # l=4, padded (E1's interior-chain shape)
    (((2, 3),), 2, 10, 5),      # published 5-of-10 anchor shape
    (((1, 2), (1, 2)), 3, 12, 6),   # d=2, l=(2,3)
    (((1, 4),), 4, 16, 8),      # wide edge: pairwise E6 already big
    (((3, 3),), 1, 9, 3),       # m=1 degenerate leaf edge (T0 class)
]

# Model enumeration blocks one clause per PROJECTED model, so its cost is the
# number of ≤k-subsets: keep that test to n ≤ 10 (the profile-coverage test
# covers the full MATRIX — same invariance, solver-side).
MATRIX_ENUM = [row for row in MATRIX if row[2] <= 10]


def _models_projected(cnf, n, solver_name="glucose3"):
    """All models projected onto targets 1..n (targets are ids 1..n)."""
    from pysat.solvers import Solver

    seen = set()
    with Solver(name=solver_name, bootstrap_with=cnf.clauses) as s:
        while s.solve():
            model = s.get_model()
            proj = tuple(1 if model[i - 1] > 0 else 0 for i in range(1, n + 1))
            seen.add(proj)
            s.add_clause([-(i) if proj[i - 1] else i for i in range(1, n + 1)])
    return seen


@pytest.mark.parametrize("levels,m,n,k", MATRIX_ENUM)
def test_counter_subencoder_same_solution_set(levels, m, n, k):
    """Projected model sets identical pairwise vs counter, every β⃗."""
    tree = Tree(levels, m)
    ls = [tree.l(i) for i in range(1, tree.d + 1)]
    for beta in product(*(range(l) for l in ls)):
        sets = []
        for sub in ("pairwise", "counter", "hybrid"):
            cnf, xs = new_target_cnf(n)
            at_most_k_hw(cnf, xs, k, tree, list(beta), sub_encoder=sub)
            sets.append(_models_projected(cnf, n))
        assert sets[0] == sets[1] == sets[2], (levels, m, n, k, beta)


@pytest.mark.parametrize("levels,m,n,k", MATRIX)
def test_counter_subencoder_same_profile_coverage(levels, m, n, k):
    tree = Tree(levels, m)
    ls = [tree.l(i) for i in range(1, tree.d + 1)]
    for beta in product(*(range(l) for l in ls)):
        cp = coverage_hw_by_profile(tree, n, k, list(beta))
        for sub in ("counter", "hybrid"):
            cc = coverage_hw_by_profile(tree, n, k, list(beta),
                                        sub_encoder=sub)
            assert (cp["covered"], cp["total"]) == (
                cc["covered"], cc["total"])


@pytest.mark.parametrize("levels,m,n,k", MATRIX)
@pytest.mark.parametrize("sub", ["pairwise", "counter", "hybrid"])
def test_counting_cnf_matches_materialized(levels, m, n, k, sub):
    """CountingCNF == real CNF on vars/aux/clauses/literals, every β⃗."""
    tree = Tree(levels, m)
    ls = [tree.l(i) for i in range(1, tree.d + 1)]
    for beta in product(*(range(l) for l in ls)):
        real, xs = new_target_cnf(n)
        at_most_k_hw(real, xs, k, tree, list(beta), sub_encoder=sub)
        cnt = CountingCNF()
        xs2 = [cnt.pool.new_target() for _ in range(n)]
        at_most_k_hw(cnt, xs2, k, tree, list(beta), sub_encoder=sub)
        assert real.metrics() == cnt.metrics(), (levels, beta, sub)


def test_counting_cnf_stores_nothing():
    cnt = CountingCNF()
    xs = [cnt.pool.new_target() for _ in range(12)]
    at_most_k_hw(cnt, xs, 6, Tree(((2, 2),), 4), [3])
    assert cnt.clauses == []
    assert cnt.n_clauses > 0
    with pytest.raises(TypeError):
        cnt.to_dimacs()


# --------------------------------------------------------------------------
# Enumerator
# --------------------------------------------------------------------------
def test_enumerator_small_budget_by_hand():
    """n_g ≤ 4, d ≤ 1: exactly the by-hand list of [(h,w);m] with h·w·m ≤ 4."""
    got = {(t.levels, t.m) for t in enumerate_shapes(4, d_max=1)}
    expect = set()
    for h in range(1, 5):
        for w in range(1, 5):
            for m in range(1, 5):
                if h * w * m <= 4:
                    expect.add((((h, w),), m))
    assert got == expect


def test_enumerator_admissible_and_within_budget():
    shapes = enumerate_shapes(16)
    assert len(shapes) == len({(t.levels, t.m) for t in shapes})  # no dups
    for t in shapes:
        assert t.n_g <= 16
        Tree(t.levels, t.m)  # constructor re-checks divisibility


def test_enumerator_contains_published_shapes():
    ids = {shape_id(t) for t in enumerate_shapes(24)}
    assert "[2x3;2]" in ids           # published 5-of-10 [Nishimura2023]
    assert "[2x3,2x2;2]" in ids       # the unpadded 12/24 tree (n_g = 24)
    assert "[2x2;4]" in ids           # E1 interior chain


def test_native_ks_are_padding_free():
    from amk.encodings import hw_alignment

    for t in enumerate_shapes(16):
        if not live_dial(t):
            continue
        for k, ktop in native_ks(t):
            kt, c_t, c_f = hw_alignment(t, t.n_g, k)
            assert (kt, c_t, c_f) == (ktop, 0, 0)


def test_contract_once_ratio_preserving():
    checked = 0
    for t in enumerate_shapes(12):
        if live_dial(t):
            assert contract_once(t) is None or not live_dial(t)
            continue
        pair = contract_once(t)
        if pair is None:
            continue
        con, axis = pair
        ls = [t.l(i) for i in range(1, t.d + 1)]
        ls_con = [con.l(i) for i in range(1, con.d + 1)]
        assert ls[axis - 1] == 1
        assert ls[:axis - 1] + ls[axis:] == ls_con
        assert con.n_g == t.n_g and con.L == t.L
        checked += 1
    assert checked > 100  # the T0 pairing is not vacuous


def test_shape_class_flags():
    assert shape_class(Tree(((1, 2),), 3)) == ""
    assert shape_class(Tree(((2, 1),), 2)) == "unary-top"
    assert shape_class(Tree(((2, 2),), 1)) == "l1-edge"
    assert shape_class(Tree(((1, 2), (2, 1)), 2)) == "w1-edge"


def test_lattice_size():
    assert lattice_size(Tree(((2, 2),), 4)) == 4
    assert lattice_size(Tree(((1, 2), (1, 2)), 3)) == 6
