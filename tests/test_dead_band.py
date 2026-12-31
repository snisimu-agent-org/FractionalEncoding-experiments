"""P4 session-13: the dead-band conjecture check and the profile coverage tool.

The session-12 conjecture (research-log finding 2) claimed

    E(T, k_top, β⃗) is complete  ⟺  2βᵢ ≥ lᵢ − 1 on every edge

(β zero-based, βᵢ ∈ {0, …, lᵢ−1}; the session-12/13 notes wrote the same
condition as 2β > l in the one-based numbering used until 2026-12-31).

Exhaustive verification over a 22-instance matrix (l ∈ {3,4,5,6}, padded and
unpadded, d ≤ 2, 106 lattice points -- deadband_check.py --heavy; the verdict
table is committed as results/e1/e1_deadband.csv) REFUTED both directions:

- "if" fails (13 points): 2βᵢ ≥ lᵢ − 1 everywhere yet incomplete. Two mechanisms,
  both global-ledger effects the local dead-band picture misses:
  (a) parent-budget overload -- more ceiling-forced children than the level
      budget admits (e.g. [(1,3);3] At-Most-6/9 at β = 1 loses exactly the
      leaf profile (2,2,2): three children each FORCE p_j = 1, Σp = 3 > 2);
  (b) donation-cap shortfall -- positive offsets (floor choices) need donors,
      and each donor gives at most βᵢ (e.g. [(1,4);4] At-Most-4/16 at β = 2
      loses exactly (1,1,1,1): Σδ = +3 needs a donor of 3 but the single
      affordable donor caps at β = 2).
- "only-if" fails ONLY on shapes with a single-child (N = 1) edge -- the
  dead-dial shapes session 12 already excluded from sweeps: with one child,
  over-covering is free of sibling competition (e.g. [(2,1);4] At-Most-4/8 is
  complete at EVERY β including β⃗ = 0⃗).

On every tested shape whose edges all have ≥ 2 children, necessity HELD:
some 2βᵢ ≤ lᵢ − 2 ⟹ incomplete. Completeness thresholds can sit strictly
between ⌈(lᵢ−1)/2⌉ and lᵢ−1 (e.g. [(1,3);5] At-Most-5/15 completes first at
β = 3), so E1 sweeps the full β range (the proposed reduction to
{0..⌈(l−1)/2⌉} ∪ {l−1} is WRONG).

The verdicts are pinned here via `metrics.coverage_hw_by_profile`, the
profile-based exact coverage tool this session added (targets are
exchangeable within a leaf block, so acceptance depends only on per-block
true counts; agreement with the assignment-level `coverage` is pinned
below). A test-local d=1 budget/ledger judge machine-checks that the two
mechanisms above are the WHOLE story for d = 1.
"""
from __future__ import annotations

from itertools import product
from math import ceil, comb

import pytest

from amk.encodings import Tree, at_most_k_hw, hw_alignment, new_target_cnf
from amk.metrics import (
    coverage,
    coverage_hw_by_profile,
    coverage_sampling_fpc,
    fpc_samples,
)

try:
    import pysat  # noqa: F401
    HAVE_PYSAT = True
except Exception:
    HAVE_PYSAT = False

pysat_only = pytest.mark.skipif(not HAVE_PYSAT, reason="PySAT not installed")


# --- 1. the profile method agrees with assignment-level enumeration --------

PROFILE_VS_FULL = [
    # (levels, m, n, k, beta) -- incl. padded instances (dummies mid-block)
    (((2, 2),), 4, 12, 6, [1]),          # c_T=2 c_F=2, interior β
    (((2, 3),), 3, 16, 5, [1]),          # c_T=1 c_F=1, the padded breaker
    (((1, 2), (1, 2)), 3, 10, 5, [1, 1]),  # d=2 padded, interior point
    (((2, 2), (2, 2)), 2, 16, 8, [0, 0]),  # deep-16 published shape
]


@pysat_only
def test_profile_coverage_equals_assignment_coverage():
    for levels, m, n, k, beta in PROFILE_VS_FULL:
        tree = Tree(levels, m)
        prof = coverage_hw_by_profile(tree, n, k, beta)
        cnf, xs = new_target_cnf(n)
        at_most_k_hw(cnf, xs, k, tree, beta)
        full = coverage(cnf, n, k)
        assert (prof["covered"], prof["total"]) == (full["covered"], full["total"]), (
            levels, m, n, k, beta)
        # totals are the whole valid set (Vandermonde over block capacities)
        assert prof["total"] == sum(comb(n, t) for t in range(k + 1))


@pysat_only
def test_profile_coverage_max_count_stratum():
    tree = Tree(((2, 2), (2, 2)), 2)
    r = coverage_hw_by_profile(tree, 16, 8, [0, 0], only_max_count=True)
    # session-10/12 pinned max-count split of the deep-16 published shape
    assert (r["covered"], r["total"]) == (1446, 12870)


# --- 2. the dead-band conjecture verdict map --------------------------------

def _predict(tree: Tree, beta: tuple[int, ...]) -> bool:
    return all(2 * b >= tree.l(i + 1) - 1 for i, b in enumerate(beta))


# (levels, m, n, k) -> {beta: (covered, total)}; the conjecture's verdict is
# recomputed in the test and compared against complete = (covered == total).
# Every mispredicted point is annotated. (Fast subset of the 22-instance
# matrix; the full run is recorded in the research log.)
VERDICTS = {
    # conjecture HOLDS on these (N = 2 children per edge, both k_top):
    (((2, 2),), 3, 12, 6): {
        (0,): (1808, 2510), (1,): (2510, 2510), (2,): (2510, 2510)},
    (((2, 2),), 4, 16, 8): {
        (0,): (26755, 39203), (1,): (37635, 39203),
        (2,): (39203, 39203), (3,): (39203, 39203)},
    (((1, 2),), 6, 12, 6): {  # threshold 3 = ceil((l-1)/2)
        (0,): (127, 2510), (1,): (835, 2510), (2,): (2110, 2510),
        (3,): (2510, 2510), (4,): (2510, 2510), (5,): (2510, 2510)},
    # "if" VIOLATIONS -- mechanism (a), parent-budget overload:
    (((1, 3),), 3, 9, 6): {  # β=1: 2β=2>=l-1 but (2,2,2) forces Σp=3>k_top=2
        (0,): (169, 466), (1,): (439, 466), (2,): (466, 466)},
    (((2, 3),), 3, 18, 6): {  # same at h=2
        (0,): (5233, 31180), (1,): (26185, 31180), (2,): (31180, 31180)},
    # "if" VIOLATIONS -- mechanism (b), donation cap:
    (((2, 3),), 3, 18, 3): {  # β=1 loses (1,1,1): Σδ=+3, one donor of β=1
        (0,): (124, 988), (1,): (772, 988), (2,): (988, 988)},
    (((1, 4),), 4, 16, 4): {  # β=2 loses exactly (1,1,1,1); β=3 verified too
        (0,): (61, 2517), (1,): (637, 2517), (2,): (2261, 2517),
        (3,): (2517, 2517)},
    # threshold strictly interior: first complete at β=3, between
    # ceil((5-1)/2)=2 and l-1=4 -- kills the proposed sweep-range reduction
    (((1, 3),), 5, 15, 5): {
        (0,): (94, 4944), (1,): (919, 4944), (2,): (3444, 4944),
        (3,): (4944, 4944)},
    # padded variant of mechanism (a)+(b) (c_T=1, c_F=1):
    (((2, 3),), 3, 16, 5): {
        (0,): (918, 6885), (1,): (5661, 6885), (2,): (6885, 6885)},
    # d=2 budget interaction (l⃗=(2,3), unpadded and padded):
    (((1, 2), (1, 2)), 3, 12, 6): {
        (0, 0): (127, 2510), (0, 1): (1510, 2510), (0, 2): (2434, 2510),
        (1, 0): (323, 2510), (1, 1): (2294, 2510), (1, 2): (2510, 2510)},
    (((1, 2), (1, 2)), 3, 10, 5): {
        (0, 0): (16, 638), (0, 1): (384, 638), (0, 2): (626, 638),
        (1, 0): (44, 638), (1, 1): (584, 638), (1, 2): (638, 638)},
    # d=2, l⃗=(2,4): minimal complete point (1,2) is INTERIOR on the leaf edge
    (((1, 2), (1, 2)), 4, 16, 8): {
        (0, 0): (511, 39203), (0, 1): (11167, 39203), (0, 2): (32559, 39203),
        (1, 0): (1411, 39203), (1, 1): (21955, 39203), (1, 2): (39203, 39203)},
    # d=2, l⃗=(3,3) 9/18: root dial saturates ((1,1) ≡ (2,1) counts); the
    # β₂=2 column is E6-heavy and lives in deadband_check.py --heavy
    # ((1,2) IS complete -- the minimal complete point has an interior root)
    (((1, 2), (1, 3)), 3, 18, 9): {
        (0, 0): (1023, 155382), (0, 1): (51108, 155382),
        (1, 0): (7638, 155382), (1, 1): (134889, 155382),
        (2, 0): (7638, 155382), (2, 1): (134889, 155382)},
    # "only-if" VIOLATIONS -- single-child (N=1) edges, the dead-dial shapes:
    (((2, 1),), 4, 8, 4): {  # complete at EVERY β incl. β⃗ = 0⃗
        (0,): (163, 163), (1,): (163, 163), (2,): (163, 163), (3,): (163, 163)},
    (((3, 1),), 3, 9, 3): {
        (0,): (130, 130), (1,): (130, 130), (2,): (130, 130)},
}

# The mispredicted points (the conjecture's verdict != reality), as
# (levels, m, n, k, beta) -- exactly these and no others within VERDICTS.
EXPECTED_MISPREDICTIONS = {
    (((1, 3),), 3, 9, 6, (1,)),
    (((2, 3),), 3, 18, 6, (1,)),
    (((2, 3),), 3, 18, 3, (1,)),
    (((1, 4),), 4, 16, 4, (2,)),
    (((1, 3),), 5, 15, 5, (2,)),
    (((2, 3),), 3, 16, 5, (1,)),
    (((1, 2), (1, 2)), 3, 12, 6, (1, 1)),
    (((1, 2), (1, 2)), 3, 10, 5, (1, 1)),
    (((1, 2), (1, 3)), 3, 18, 9, (1, 1)),
    (((1, 2), (1, 3)), 3, 18, 9, (2, 1)),
    (((2, 1),), 4, 8, 4, (0,)),
    (((2, 1),), 4, 8, 4, (1,)),
    (((3, 1),), 3, 9, 3, (0,)),
}


@pysat_only
def test_dead_band_conjecture_verdicts():
    mispredicted = set()
    for (levels, m, n, k), points in VERDICTS.items():
        tree = Tree(levels, m)
        for beta, (exp_cov, exp_tot) in points.items():
            r = coverage_hw_by_profile(tree, n, k, list(beta))
            assert (r["covered"], r["total"]) == (exp_cov, exp_tot), (
                levels, m, n, k, beta)
            if r["complete"] != _predict(tree, beta):
                mispredicted.add((levels, m, n, k, beta))
    assert mispredicted == EXPECTED_MISPREDICTIONS


@pysat_only
def test_dead_band_lost_profiles_pin_the_mechanisms():
    # mechanism (a): [(1,3);3] 6/9 at β=1 loses EXACTLY the profile (2,2,2)
    r = coverage_hw_by_profile(Tree(((1, 3),), 3), 9, 6, [1], collect_lost=10)
    assert r["lost_profiles"] == [(2, 2, 2)]
    # mechanism (b): [(1,4);4] 4/16 at β=2 loses EXACTLY (1,1,1,1)
    r = coverage_hw_by_profile(Tree(((1, 4),), 4), 16, 4, [2], collect_lost=10)
    assert r["lost_profiles"] == [(1, 1, 1, 1)]
    # the lost weight matches the coverage gap: C(4,1)^4 = 256 = 2517-2261
    assert 2517 - 2261 == 4 ** 4


@pysat_only
def test_only_if_direction_held_on_all_multi_child_shapes():
    # On every VERDICTS shape whose edges all have >= 2 children, necessity
    # held: some 2βᵢ <= lᵢ − 2 implies incomplete.
    for (levels, m, n, k), points in VERDICTS.items():
        tree = Tree(levels, m)
        if any(tree.N(i) < 2 for i in range(1, tree.d + 1)):
            continue  # the dead-dial shapes are the documented exception
        for beta, (cov, tot) in points.items():
            if not _predict(tree, beta):
                assert cov < tot, (levels, m, n, k, beta)


# --- 3. d=1 budget/ledger judge: the two mechanisms are the whole story ----

def _d1_accepts(l: int, h: int, k_top: int, beta: int, cs: list[int]) -> bool:
    """Solver-free acceptance for d=1: padded child counts cs, one edge.

    A model needs per child a column count p_j ∈ [0, h] and an offset
    δ_j ∈ [−β, β] with l·p_j + δ_j ≥ c_j (E4), δ_j ≥ 0 at p_j = 0
    (E3, automatic since c_j ≥ 0), Σδ ≤ 0 (E6) and Σp ≤ k_top (E7).
    Feasibility: start from the pointwise-minimal p; spend the leftover
    budget raising p_j's, each raise reducing that child's minimal δ by up
    to l down to the −β floor -- concave per child, so taking the
    largest reduction steps first is optimal.
    """
    p_min = [max(0, ceil((c - beta) / l)) for c in cs]
    if any(pm > h for pm in p_min) or sum(p_min) > k_top:
        return False
    deltas = [max(c - l * pm, -beta) for c, pm in zip(cs, p_min)]
    need = sum(deltas)
    if need <= 0:
        return True
    steps: list[int] = []
    for c, pm, d in zip(cs, p_min, deltas):
        red = min(d + beta, l * (h - pm))  # total reducible on child
        full, part = divmod(red, l)
        steps += [l] * full + ([part] if part else [])
    steps.sort(reverse=True)
    return need - sum(steps[: k_top - sum(p_min)]) <= 0


D1_JUDGE_MATRIX = [
    # (levels, m, n, k) -- swept over the full β range EXCEPT β = l−1 on the
    # three shapes where pairwise E6 explodes (C(24,13) ≈ 2.5M clauses);
    # those β = l−1 points are completeness-verified in the session-13 heavy
    # run (deadband_check.py --heavy) instead
    (((2, 2),), 3, 12, 6, (0, 1, 2)),
    (((1, 3),), 3, 9, 6, (0, 1, 2)),
    (((2, 3),), 3, 18, 6, (0, 1, 2)),
    (((2, 3),), 3, 16, 5, (0, 1, 2)),      # padded: c_T=1 c_F=1
    (((2, 2),), 4, 12, 6, (0, 1, 2, 3)),   # padded: c_T=2 c_F=2
    (((1, 4),), 4, 16, 4, (0, 1, 2)),
    (((1, 3),), 5, 15, 5, (0, 1, 2, 3)),
    (((1, 2),), 6, 12, 6, (0, 1, 2, 3, 4)),
    (((2, 1),), 4, 8, 4, (0, 1, 2, 3)),    # N=1 dead-dial shape
]


@pysat_only
def test_d1_ledger_judge_matches_solver_pointwise():
    # The judge must agree with the CNF on EVERY valid profile of every
    # instance x β -- this machine-checks that budget overload plus
    # donation cap (and nothing else) decide d=1 acceptance.
    from pysat.solvers import Solver

    for levels, m, n, k, betas in D1_JUDGE_MATRIX:
        tree = Tree(levels, m)
        (h, w) = levels[0]
        l = tree.l(1)
        k_top, c_t, c_f = hw_alignment(tree, n, k)
        blk = h * m
        caps = [max(0, min(n, (b + 1) * blk) - b * blk) for b in range(tree.N(1))]
        # true-fixed dummies occupy the LAST c_T slots of the padded tail
        dummy_trues = [0] * tree.N(1)
        for pos in range(n + c_f, tree.n_g):
            dummy_trues[pos // blk] += 1
        for beta in betas:
            cnf, xs = new_target_cnf(n)
            at_most_k_hw(cnf, xs, k, tree, [beta])
            with Solver(name="glucose3", bootstrap_with=cnf.clauses) as s:
                for prof in product(*(range(c + 1) for c in caps)):
                    if sum(prof) > k:
                        continue
                    trues = set()
                    for b, tb in enumerate(prof):
                        start = b * blk + 1
                        trues.update(range(start, start + tb))
                    sat = s.solve(
                        assumptions=[v if v in trues else -v for v in xs])
                    padded = [tb + dt for tb, dt in zip(prof, dummy_trues)]
                    assert _d1_accepts(l, h, k_top, beta, padded) == sat, (
                        levels, m, n, k, beta, prof)


# --- 4. the FPC sampling protocol helpers ------------------------------------

def test_fpc_samples_values():
    # SAMPLING_SIZE = ceil(N0 / (1 + (N0-1)/N)), N0 = 16641
    assert fpc_samples(1) == 1
    assert fpc_samples(638) == 615
    assert fpc_samples(9740686) == 16613   # At-Most-12/24
    assert fpc_samples(10 ** 12) == 16641  # -> N0 as N -> inf
    with pytest.raises(ValueError):
        fpc_samples(0)


@pysat_only
def test_fpc_protocol_on_known_instances():
    # complete encoding -> exactly 1.0 on every trial, std 0
    tree = Tree(((2, 3),), 2)
    cnf, xs = new_target_cnf(10)
    at_most_k_hw(cnf, xs, 5, tree, [1])
    est = coverage_sampling_fpc(cnf, 10, 5, trials=3, base_seed=0)
    assert est["coverage"] == 1.0 and est["std"] == 0.0
    assert est["samples_per_trial"] == 615 and est["n_valid"] == 638
    # approximate endpoint: mean of 3 trials lands near the exact 414/638
    cnf, xs = new_target_cnf(10)
    at_most_k_hw(cnf, xs, 5, tree, [0])
    est = coverage_sampling_fpc(cnf, 10, 5, trials=3, base_seed=0)
    assert abs(est["coverage"] - 414 / 638) < 0.05
    assert len(est["per_trial"]) == 3
    # degenerate stratum (k > n with only_max_count): graceful 1.0, no crash
    est = coverage_sampling_fpc(cnf, 10, 12, only_max_count=True)
    assert est == {"coverage": 1.0, "std": 0.0, "per_trial": [],
                   "samples_per_trial": 0, "trials": 0, "n_valid": 0}
