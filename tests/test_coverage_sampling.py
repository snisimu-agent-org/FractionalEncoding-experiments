"""P3 acceptance tests: Monte-Carlo coverage, validated against enumeration.

Two estimators (metrics.py):

- `coverage_sampling_approx`  -- the solver-free fast path, built
  on the FRESH direct judge `hw_direct_accepts` (the correct ladder:
  per-column ⌈cⱼ/lᵢ⌉, then sum per node, level by level -- session-10
  addendum). NOT the PoS2023 paper's flawed raw-sum ladder.
- `coverage_sampling_solver`  -- the general path (one solver
  call per sample), valid for every β⃗.

Validation: (a) the direct judge
agrees with the CNF POINTWISE on full enumerations, (b) sampled estimates
land near exhaustive truth, and (c) with equal (seed, samples) the two
estimators see the identical sample stream, so on a β⃗ = 0⃗ CNF they agree
EXACTLY.
"""
from __future__ import annotations

from itertools import combinations
from math import comb

import pytest

from amk.encodings import Tree, at_most_k_hw, new_target_cnf
from amk.metrics import (
    coverage_sampling_approx,
    coverage_sampling_solver,
    hw_direct_accepts,
    valid_assignments,
)

try:
    import pysat  # noqa: F401
    HAVE_PYSAT = True
except Exception:
    HAVE_PYSAT = False

pysat_only = pytest.mark.skipif(not HAVE_PYSAT, reason="PySAT not installed")

DEEP16 = Tree(((2, 2), (2, 2)), 2)  # the published §3.1 shape


def _cnf(levels, m, n, k, beta):
    cnf, xs = new_target_cnf(n)
    at_most_k_hw(cnf, xs, k, Tree(levels, m), list(beta))
    return cnf


# --- the direct judge itself --------------------------------------------------

@pysat_only
def test_direct_judge_pointwise_equals_cnf():
    # On ALL 2^n assignments (valid and overfull alike) the ladder must
    # agree with solver-extendability of the β⃗ = 0⃗ CNF: mixed l⃗ = (3,2)
    # unpadded, the padded §3.2 wide-top, and heavy padding on [(3,3);3].
    from pysat.solvers import Solver
    for levels, m, n, k in [(((2, 1), (2, 3)), 2, 12, 6),
                            (((2, 3),), 2, 10, 5),
                            (((3, 3),), 3, 12, 6)]:
        tree = Tree(levels, m)
        cnf = _cnf(levels, m, n, k, [0] * tree.d)
        with Solver(name="glucose3", bootstrap_with=cnf.clauses) as s:
            for t in range(0, n + 1):
                for trues in combinations(range(1, n + 1), t):
                    ts = set(trues)
                    sat = s.solve(assumptions=[v if v in ts else -v
                                               for v in range(1, n + 1)])
                    assert hw_direct_accepts(tree, n, k, ts) == sat, \
                        (levels, m, n, k, sorted(ts))


def test_direct_judge_deep16_published_truth():
    # Exhaustive DIRECT-judge coverage on the deep 2-of-16 model must equal
    # the CNF-derived truth pinned in session 10: 17411/39203 overall
    # (44.4 %) and 1446/12870 max-count (11.2 %) -- NOT the paper's flawed
    # 26755/39203 and 4902/12870 (spec §8 item 6). No solver needed.
    n, k = 16, 8
    overall = sum(hw_direct_accepts(DEEP16, n, k, ts)
                  for ts in valid_assignments(n, k))
    assert (overall, sum(comb(16, t) for t in range(9))) == (17411, 39203)
    just = sum(hw_direct_accepts(DEEP16, n, k, set(ts))
               for ts in combinations(range(1, 17), 8))
    assert (just, comb(16, 8)) == (1446, 12870)


def test_direct_judge_rejects_flawed_ladder_witness():
    # Leaf-set counts (1,3,1,3): the PoS2023 judge accepts, the CNF (and
    # therefore our ladder) refutes -- per-column ceilings give node counts
    # (3,3) and a forced top of 4 > k_top = 2.
    trues = {1, 5, 6, 7, 9, 13, 14, 15}
    assert not hw_direct_accepts(DEEP16, 16, 8, trues)


def test_direct_judge_d1_published_5_of_10():
    # d = 1 sanity on the §3.2 5-of-10 best model [(2,3); 2] (c_T=1, c_F=1):
    # 414/638 = 64.9 %, where the paper's number is also correct (d = 1 is
    # the flawed ladder's exact regime).
    tree = Tree(((2, 3),), 2)
    got = sum(hw_direct_accepts(tree, 10, 5, ts)
              for ts in valid_assignments(10, 5))
    assert (got, sum(comb(10, t) for t in range(6))) == (414, 638)


def test_direct_judge_trivial_bounds():
    assert hw_direct_accepts(DEEP16, 16, 16, range(1, 17))   # k >= n
    assert hw_direct_accepts(DEEP16, 16, 0, [])              # k == 0
    assert not hw_direct_accepts(DEEP16, 16, 0, [3])
    assert not hw_direct_accepts(DEEP16, 16, -1, [])         # k < 0


# --- the samplers -------------------------------------------------------------

def test_sampling_approx_near_exhaustive_deep16():
    # accuracy check: 10k samples vs the exhaustive 17411/39203
    # = 0.44412 (binomial σ ≈ 0.005; tolerance 4σ). Deterministic per seed.
    est = coverage_sampling_approx(DEEP16, 16, 8, samples=10000, seed=0)
    assert est["samples"] == 10000
    assert abs(est["coverage"] - 17411 / 39203) < 0.02
    # max-count stratum vs 1446/12870 = 0.11235
    est = coverage_sampling_approx(DEEP16, 16, 8, samples=10000, seed=0,
                                   only_max_count=True)
    assert abs(est["coverage"] - 1446 / 12870) < 0.02


def test_sampling_approx_seed_deterministic():
    a = coverage_sampling_approx(DEEP16, 16, 8, samples=500, seed=42)
    b = coverage_sampling_approx(DEEP16, 16, 8, samples=500, seed=42)
    assert a == b


@pysat_only
def test_sampling_solver_equals_direct_on_beta_zero():
    # Same (seed, samples) => identical sample stream; pointwise-equal
    # judges (test above) => EXACTLY equal estimates on a β⃗ = 0⃗ CNF.
    cnf = _cnf(((2, 2), (2, 2)), 2, 16, 8, [0, 0])
    direct = coverage_sampling_approx(DEEP16, 16, 8, samples=2000, seed=7)
    solved = coverage_sampling_solver(cnf, 16, 8, samples=2000, seed=7)
    assert direct == solved


@pysat_only
def test_sampling_solver_exact_encoding_gives_one():
    # β⃗ = l⃗−1⃗ is complete, so every sampled valid assignment extends.
    cnf = _cnf(((2, 1), (2, 3)), 2, 12, 6, [2, 1])
    est = coverage_sampling_solver(cnf, 12, 6, samples=500, seed=0)
    assert est["coverage"] == 1.0


@pysat_only
def test_sampling_solver_intermediate_beta_near_exhaustive():
    # The general path on an INTERIOR lattice point: [(2,2); 4] at β = 1,
    # At-Most-6/12, exhaustive truth 2454/2510 = 0.97769 (pinned in
    # test_beta_dial). 2000 samples, tolerance 4σ ≈ 0.013.
    cnf = _cnf(((2, 2),), 4, 12, 6, [1])
    est = coverage_sampling_solver(cnf, 12, 6, samples=2000, seed=3)
    assert abs(est["coverage"] - 2454 / 2510) < 0.015
