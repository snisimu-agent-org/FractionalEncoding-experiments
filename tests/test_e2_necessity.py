"""E2 (tuning order) is needed for soundness exactly from beta = 2 on.

The paper's Remark "E2 is necessary for soundness when beta >= 2" states
that removing the tuning-order clauses s_{j+1} -> s_j from the generated
CNF admits an over-count on T = [(1,2);3], k_top = 1, beta = 2, and that
no such over-count exists at beta = 1. Both statements are checked here by
enumerating every target assignment with more than k trues.
"""
import itertools

import pytest
from pysat.solvers import Glucose3

from amk.encodings import Tree, at_most_k_hw, new_target_cnf


def _overcount_without_e2(levels, m, n, k, betas):
    """Return (#E2 clauses removed, first over-count found or None)."""
    tree = Tree(levels, m)
    cnf, xs = new_target_cnf(n)
    state = at_most_k_hw(cnf, xs, k, tree, betas)
    e2 = set()
    for tunings in state["tunings"].values():
        for s in tunings:
            for j in range(len(s) - 1):
                e2.add((-s[j + 1], s[j]))
    clauses = [c for c in cnf.clauses if tuple(c) not in e2]
    assert len(clauses) == len(cnf.clauses) - len(e2)
    with Glucose3(bootstrap_with=clauses) as solver:
        for bits in itertools.product([0, 1], repeat=n):
            if sum(bits) <= k:
                continue
            if solver.solve(assumptions=[x if b else -x
                                         for x, b in zip(xs, bits)]):
                return len(e2), bits
    return len(e2), None


def test_remark_counterexample_beta2():
    removed, bits = _overcount_without_e2([(1, 2)], 3, 6, 3, [2])
    assert removed == 6          # two tuning sets of 4 variables
    assert bits is not None and sum(bits) == 4


@pytest.mark.parametrize("levels,m,n,k", [
    ([(1, 2)], 3, 6, 3),
    ([(1, 2)], 4, 8, 4),
    ([(2, 2)], 3, 12, 6),
    ([(1, 3)], 3, 9, 3),
    ([(2, 2)], 2, 8, 4),
])
def test_beta1_stays_sound_without_e2(levels, m, n, k):
    removed, bits = _overcount_without_e2(levels, m, n, k, [1])
    assert removed > 0           # the control: E2 clauses were really removed
    assert bits is None


@pytest.mark.parametrize("levels,m,n,k,beta", [
    ([(1, 2)], 4, 8, 4, 2),
    ([(1, 2)], 4, 8, 4, 3),
    ([(2, 2)], 3, 12, 6, 2),
    ([(1, 3)], 3, 9, 3, 2),
])
def test_beta_ge2_breaks_without_e2(levels, m, n, k, beta):
    _, bits = _overcount_without_e2(levels, m, n, k, [beta])
    assert bits is not None
