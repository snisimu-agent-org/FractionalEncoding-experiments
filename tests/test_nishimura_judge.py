"""Forensics for [Nishimura2023] §3.1's coverage figures (spec §8 item 6).

The PoS2023 paper measures "solution coverage" NOT from the CNF but with a
solver-free arithmetic ladder, `isInTheSolutionSpace` in Evaluation.hs of
the paper's own repository (github.com/snisimu/ApproximateAtMostK, branch
PoS2023, commit 2886eb6a7b03cf655311191d477787c6b6a73ef2). The ladder

  (a) divides each node's RAW leaf-count sum (dropping the per-column
      ceilings of the actual propagation), and
  (b) applies the leaf ratio m at the TOP of the ladder, not at the leaves,

so by ceiling superadditivity it under-estimates the forced top count and
therefore OVER-estimates coverage on every d >= 2 tree (d = 1 is exact).
On the paper's §3.1 instance — the deep tree [(2,2),(2,2); m=2], whose CNF
sizes 12 aux / 58 clauses / 168 literals are the published ones — the
judged solution set collapses to exactly the shallow model [(2,2); m=4]'s
solution set (accept iff ceil(s_half1/4) + ceil(s_half2/4) <= 2). That is
where the published 68.2 % overall / 38.1 % max-count come from; the deep
encoding's true coverage is 44.4 % / 11.2 % (pinned in test_encodings.py).

`_judge` below is a verbatim port of the ladder — kept ONLY as forensic
evidence; the correct direct judge for arbitrary trees is P3 work and must
NOT reuse this code.
"""
from __future__ import annotations

from itertools import product
from math import comb

import pytest

try:
    import pysat  # noqa: F401
    HAVE_PYSAT = True
except Exception:
    HAVE_PYSAT = False

pysat_only = pytest.mark.skipif(not HAVE_PYSAT, reason="PySAT not installed")


def _ceil_div(x: int, y: int) -> int:
    return -(-x // y)


def _judge(hws, m, k_top, leaf_counts) -> bool:
    """Verbatim port of Evaluation.hs `isInTheSolutionSpace`'s ladder.

    hws is top-first like the Haskell ParameterTree; leaf_counts holds the
    true-count of each leaf set (size h_d*m), padding dummies included.
    """
    ls = list(leaf_counts)
    rev = list(reversed(hws))
    while len(rev) >= 2:
        hp, wp = rev[0]  # (h', w'): the deeper of the two levels
        w_all = 1
        for _, wx in rev[1:]:  # product of w over the levels above
            w_all *= wx
        chunk = _ceil_div(len(ls), w_all)  # divideInto wAll ls
        chunks = [ls[i:i + chunk] for i in range(0, len(ls), chunk)]
        h = rev[1][0]
        ls = [_ceil_div(sum(c) * h, hp * wp) for c in chunks]
        rev = rev[1:]
    return sum(_ceil_div(x, m) for x in ls) <= k_top


def _sweep(hws, m, k_top, set_sizes, fixed_trues, k_real, only_max=False):
    """(covered, total) of the judge over real-variable assignments,
    aggregated by leaf-set count vectors with binomial weights."""
    covered = total = 0
    for cs in product(*[range(s + 1) for s in set_sizes]):
        t = sum(cs)
        if (t != k_real) if only_max else (t > k_real):
            continue
        w = 1
        for c, s in zip(cs, set_sizes):
            w *= comb(s, c)
        total += w
        if _judge(hws, m, k_top, [c + f for c, f in zip(cs, fixed_trues)]):
            covered += w
    return covered, total


def test_judge_reproduces_published_1_2_of_16_coverage():
    # The judge on the DEEP tree yields the published §3.1 coverages —
    # which equal the SHALLOW [(2,2);4] model's true coverage
    # (26755/39203, 4902/12870; pinned against the CNF in
    # test_hw_coverage_1_2_of_16_published_split).
    hws, sizes = [(2, 2), (2, 2)], [4, 4, 4, 4]
    assert _sweep(hws, 2, 2, sizes, [0] * 4, 8) == (26755, 39203)  # 68.2%
    assert _sweep(hws, 2, 2, sizes, [0] * 4, 8, True) == (4902, 12870)  # 38.1%


def test_judge_is_exact_on_depth_1_models():
    # d = 1: the ladder is a single ceil(.)/m pass = the real CNF
    # semantics, hence §3.2's published numbers match the encoding
    # (same fractions as pinned via pysat in test_encodings.py).
    assert _sweep([(2, 2)], 2, 2, [4, 4], [0, 0], 4) == (131, 163)  # 80.3%
    # 5-of-10 best model, leaf sets {x1-4},{x5-8},{x9,x10,F,T}:
    assert _sweep([(2, 3)], 2, 3, [4, 4, 2], [0, 0, 1], 5) == (414, 638)  # 64.9%


@pysat_only
def test_judge_overestimates_deep_tree_witness():
    # Sharp witness of the d >= 2 gap: leaf-set counts (1,3,1,3).
    # Judge: halves sum to 4 each -> ceil(4/4)+ceil(4/4) = 2 <= 2: accept.
    # CNF:   per node ceil(1/2)+ceil(3/2) = 3 -> top column ceil(3/2) = 2
    #        per side -> 4 > 2: refute.
    from amk.encodings import Tree, at_most_k_approximate_hw, new_target_cnf
    from amk.metrics import _solve_with_assumptions

    assert _judge([(2, 2), (2, 2)], 2, 2, [1, 3, 1, 3]) is True
    cnf, xs = new_target_cnf(16)
    at_most_k_approximate_hw(cnf, xs, 8, Tree(((2, 2), (2, 2)), 2))
    trues = {1, 5, 6, 7, 9, 13, 14, 15}  # counts (1,3,1,3) per leaf set
    assumptions = [v if v in trues else -v for v in xs]
    assert _solve_with_assumptions(cnf, assumptions, "glucose3") is False
