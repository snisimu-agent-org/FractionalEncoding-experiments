"""E2 (opening-order) tests: path constructors, greedy, profile verdicts,
the deep≡top3 accept-set identity, and the top-edge transparency rule.

The heavyweight full checks live in e2_identity_check.py (run once, logged);
these pins re-verify every load-bearing verdict at pytest-friendly cost.
"""
from itertools import product

import pytest

from amk.encodings import Tree, at_most_k_hw, hw_alignment, new_target_cnf
from amk.metrics import (
    coverage_hw_by_profile,
    hw_profile_verdicts,
    profile_verdicts_cnf,
)
from e2_identity_check import DEEP, MID, TOP3, mid_verdicts, reduce_top
from e2_paths import (
    INSTANCES,
    greedy_path,
    leaf_first_path,
    root_first_path,
    uniform_path,
)


# --------------------------------------------------------------------------
# Canonical path constructors (spec §3)
# --------------------------------------------------------------------------
def test_root_and_leaf_paths_pinned():
    assert root_first_path([2, 3]) == [(0, 0), (1, 0), (1, 1), (1, 2)]
    assert leaf_first_path([2, 3]) == [(0, 0), (0, 1), (0, 2), (1, 2)]
    assert root_first_path([2, 2, 2]) == [
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)]
    assert leaf_first_path([2, 2, 2]) == [
        (0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)]


def test_uniform_path_pinned():
    # ceiling convention beta_i = ceil(bhat*(l_i-1)), exact rationals
    assert uniform_path([2, 3]) == [(0, 0), (1, 1), (1, 2)]
    assert uniform_path([2, 4]) == [(0, 0), (1, 1), (1, 2), (1, 3)]
    assert uniform_path([4, 2]) == [(0, 0), (1, 1), (2, 1), (3, 1)]
    assert uniform_path([3, 3]) == [(0, 0), (1, 1), (2, 2)]
    # every l_i = 2: the diagonal is just the two corners
    assert uniform_path([2, 2, 2]) == [(0, 0, 0), (1, 1, 1)]


@pytest.mark.parametrize("ls", [[2, 3], [3, 2], [2, 4], [4, 2], [3, 3],
                                [2, 2], [2, 2, 2]])
def test_path_invariants(ls):
    top = tuple(l - 1 for l in ls)
    bottom = tuple([0] * len(ls))
    for path in (root_first_path(ls), leaf_first_path(ls), uniform_path(ls)):
        assert path[0] == bottom and path[-1] == top
        assert len(set(path)) == len(path)  # no repeats
        for a, b in zip(path, path[1:]):  # pointwise monotone ascent
            assert all(x <= y for x, y in zip(a, b)) and a != b
    # root/leaf are single-increment chains covering the full dial range
    expected_len = 1 + sum(l - 1 for l in ls)
    assert len(root_first_path(ls)) == expected_len
    assert len(leaf_first_path(ls)) == expected_len


def test_greedy_follows_marginal_efficiency():
    # leaf step buys 0.4/100 lit, root step 0.1/100 -> greedy goes leaf first
    table = {(0, 0): (100, 0.0), (1, 0): (200, 0.1), (0, 1): (200, 0.4),
             (1, 1): (300, 1.0)}
    assert greedy_path([2, 2], lambda b: table[b]) == [
        (0, 0), (0, 1), (1, 1)]
    # tie on efficiency -> cheaper delta-literals wins
    table = {(0, 0): (100, 0.0), (1, 0): (200, 0.2), (0, 1): (300, 0.4),
             (1, 1): (400, 1.0)}
    assert greedy_path([2, 2], lambda b: table[b]) == [
        (0, 0), (1, 0), (1, 1)]
    # tie on both -> rootmost edge wins
    table = {(0, 0): (100, 0.0), (1, 0): (200, 0.2), (0, 1): (200, 0.2),
             (1, 1): (300, 1.0)}
    assert greedy_path([2, 2], lambda b: table[b]) == [
        (0, 0), (1, 0), (1, 1)]


# --------------------------------------------------------------------------
# Instance table: E2 scope rules (d >= 2; E1's sweep-space reductions)
# --------------------------------------------------------------------------
def test_instance_table_reductions():
    labels = [inst[0] for inst in INSTANCES]
    assert len(set(labels)) == len(labels)
    for label, levels, m, n, k, mode, note in INSTANCES:
        tree = Tree(levels, m)
        assert tree.d >= 2, f"{label}: paths only differ at d >= 2"
        assert levels[0][1] >= 2, f"{label}: unary-width top is excluded"
        for i in range(1, tree.d + 1):
            assert tree.N(i) >= 2, f"{label}: N({i})=1 dead dial excluded"
        hw_alignment(tree, n, k)  # must be feasible
    # the transposed pairs really transpose the dial ranges at equal (k, n)
    by_label = {inst[0]: inst for inst in INSTANCES}
    for a, b in (("mixed-l23-6of12", "mixed-l32-6of12"),
                 ("mixed-l24-8of16", "mixed-l42-8of16")):
        ta = Tree(by_label[a][1], by_label[a][2])
        tb = Tree(by_label[b][1], by_label[b][2])
        assert by_label[a][3:5] == by_label[b][3:5]  # same (n, k)
        assert [ta.l(1), ta.l(2)] == [tb.l(2), tb.l(1)]


# --------------------------------------------------------------------------
# Profile verdicts: refinement of coverage_hw_by_profile
# --------------------------------------------------------------------------
@pytest.mark.parametrize("levels,m,n,k,beta", [
    (((2, 3),), 3, 18, 6, [1]),        # dead-band counterexample shape
    (((2, 2),), 4, 12, 6, [1]),        # padded (c_T=2, c_F=2), dummies mid-block
    (((1, 2), (1, 2)), 3, 12, 6, [1, 1]),  # d=2
])
def test_verdict_weights_reproduce_profile_coverage(levels, m, n, k, beta):
    from math import comb, prod

    from amk.metrics import _hw_block_capacities

    tree = Tree(levels, m)
    verdicts = hw_profile_verdicts(tree, n, k, beta)
    caps = [c for c in _hw_block_capacities(tree, n) if c > 0]
    covered = sum(prod(comb(c, t) for c, t in zip(caps, prof))
                  for prof, ok in verdicts.items() if ok)
    total = sum(prod(comb(c, t) for c, t in zip(caps, prof))
                for prof in verdicts)
    cov = coverage_hw_by_profile(tree, n, k, beta)
    assert (covered, total) == (cov["covered"], cov["total"])


def test_verdicts_reject_trivial_k_and_bad_partition():
    tree = Tree(((2, 3),), 3)
    with pytest.raises(ValueError):
        hw_profile_verdicts(tree, 18, 0, [0])
    with pytest.raises(ValueError):
        hw_profile_verdicts(tree, 18, 18, [0])
    cnf, xs = new_target_cnf(4)
    with pytest.raises(ValueError):
        profile_verdicts_cnf(cnf, xs, [0, 0, 1], [2, 2], max_true=2)
    with pytest.raises(ValueError):
        profile_verdicts_cnf(cnf, xs, [0, 0, 1, 1], [2, 1], max_true=2)


# --------------------------------------------------------------------------
# The session-13 sampling observation, upgraded: deep-(1,x,y) and
# top3-(x,y) have IDENTICAL accept sets on At-Most-12/24, decomposed as
# deep-(1,x,y) = mid-(x,y) [top-edge transparency on the padded deep tree]
# and mid-(x,y) = top3-(x,y) [padding/saturated-column collapse]. The
# (0,0)/(1,1) pairs cover the corners, (0,1)/(1,0) the mixed dials (β is
# zero-based); pytest
# runs the full valid set (max_true=12), e2_identity_check.py adds the
# over-full layer 13.
# --------------------------------------------------------------------------
@pytest.mark.parametrize("x,y", list(product((0, 1), repeat=2)))
def test_deep_equals_mid_equals_top3_accept_sets(x, y):
    vd = hw_profile_verdicts(DEEP, 24, 12, [1, x, y])
    vz = hw_profile_verdicts(TOP3, 24, 12, [x, y])
    vm = mid_verdicts(x, y, max_true=12, solver_name="glucose3")
    assert vd == vm == vz


def test_deep_top3_negative_control():
    # beta_1 = 0 < l_1 - 1: the top edge is NOT transparent, sets must differ
    vd = hw_profile_verdicts(DEEP, 24, 12, [0, 1, 1])
    vz = hw_profile_verdicts(TOP3, 24, 12, [1, 1])
    assert set(vd) == set(vz) and vd != vz
    # the E1-observed direction: deep-(0,1,1) is a strict SUBSET (99.966 %)
    assert all(vz[p] for p in vd if vd[p])
    assert sum(vd.values()) < sum(vz.values())


# --------------------------------------------------------------------------
# Full-dial top-edge transparency (the unary-top rule generalized):
# Sol(E([(h1,w1),(h2,w2),..;m], k_top, (l1-1, rest)))
#   = Sol(E([(h2,w1*w2),..;m], l1*k_top, rest)).
# Pinned on an unpadded d=2, a padded d=2, and a d=3 probe + negative.
# --------------------------------------------------------------------------
@pytest.mark.parametrize("levels,m,n,k", [
    (((1, 2), (1, 2)), 3, 12, 6),          # P1: l=(2,3), unpadded
    (((1, 2), (1, 2)), 3, 11, 5),          # P4: padded, c_T=1
    (((1, 2), (1, 2), (1, 2)), 2, 16, 8),  # P5: d=3 -> d=2
])
def test_full_dial_top_edge_is_transparent(levels, m, n, k):
    tree = Tree(levels, m)
    red = reduce_top(tree)
    l1 = tree.l(1)
    assert hw_alignment(red, n, k)[0] == l1 * hw_alignment(tree, n, k)[0]
    for rest in product(*(range(tree.l(i))
                          for i in range(2, tree.d + 1))):
        vo = hw_profile_verdicts(tree, n, k, [l1 - 1, *rest])
        vr = hw_profile_verdicts(red, n, k, list(rest))
        assert vo == vr, f"transparency fails at rest={rest}"


def test_partial_top_dial_is_not_transparent():
    tree = Tree(((1, 2), (1, 2)), 3)
    red = reduce_top(tree)
    for y in (0, 1, 2):
        vo = hw_profile_verdicts(tree, 12, 6, [0, y])
        vr = hw_profile_verdicts(red, 12, 6, [y])
        assert vo != vr  # beta_1 = 0 < l_1 - 1 = 1: reduction must NOT apply


# --------------------------------------------------------------------------
# N = 2 dead-band lemma (session-13 addendum item 1, PROVED session 14 for
# d = 1 — see research-log): on a d = 1 tree whose edge has exactly two
# children (w = 2) and a non-vacuous top bound (1 <= k_top < 2h),
#   E([(h,2); l], k_top, beta) is complete  <=>  2*beta >= l - 1.
# Machine-check of the statement on a small matrix incl. one padded case
# (the seven session-13 instances live in deadband_check.py / the log).
# --------------------------------------------------------------------------
@pytest.mark.parametrize("h,l,n,k", [
    (1, 3, 6, 3), (1, 4, 8, 4), (1, 5, 10, 5),   # k_top = 1
    (2, 3, 12, 3), (2, 3, 12, 6), (2, 3, 12, 9),  # k_top = 1, 2, 3 <= 2h-1
    (2, 3, 11, 5),                                # padded: k_top = 2, c_T = 1
])
def test_n2_deadband_biconditional(h, l, n, k):
    tree = Tree(((h, 2),), l)
    for beta in range(l):
        cov = coverage_hw_by_profile(tree, n, k, [beta])
        assert cov["complete"] == (2 * beta >= l - 1), (h, l, k, beta)


# --------------------------------------------------------------------------
# Sweep smoke: one exhaustive instance end-to-end, rows self-consistent
# --------------------------------------------------------------------------
def test_sweep_instance_rows_consistent():
    from e2_paths import PATHS, sweep_instance

    rows = sweep_instance("mixed-l23-6of12", ((1, 2), (1, 2)), 3, 12, 6,
                          "exhaustive", "test", verbose=False)
    by_path = {p: [r for r in rows if r["path"] == p] for p in PATHS}
    assert all(by_path.values())
    lit = {r["beta"]: r["literals"] for r in rows}
    assert (lit["0|0"], lit["1|0"], lit["1|1"]) == (34, 70, 430)
    for p, prows in by_path.items():
        assert [r["step"] for r in prows] == list(range(len(prows)))
        assert prows[0]["beta"] == "0|0" and prows[-1]["beta"] == "1|2"
        assert prows[-1]["complete"] is True  # spec Thm 4.3 at the top corner
        covs = [r["coverage"] for r in prows]
        assert covs == sorted(covs)  # Prop 3.1 monotonicity along any path
        for a, b in zip(prows, prows[1:]):
            d_lit = b["literals"] - a["literals"]
            d_cov = b["coverage"] - a["coverage"]
            assert b["delta_literals"] == d_lit and d_lit > 0
            assert b["eff_cov_per_klit"] == round(1000 * d_cov / d_lit, 6)
    # greedy on this shape opens the ROOT dial first (session-14 finding)
    assert [r["beta"] for r in by_path["greedy"]] == [
        "0|0", "1|0", "1|1", "1|2"]
