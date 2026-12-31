"""P3 acceptance tests: the public β⃗ dial of E(T, k_top, β⃗).

Three claims are machine-checked here (the project's encoding specification):

1. **Endpoint identities** (the spectrum claim): `at_most_k_hw` at β⃗ = 0⃗
   emits the SAME CNF as `at_most_k_approximate_hw` and at β⃗ = l⃗−1⃗ the same
   as `at_most_k_fractional_hw` -- clause list, clause multiset, variable
   numbering, structure dict, all identical (spec §9 / Props 5.1-5.2 on
   the implementation level).
2. **Prop 3.1 (coverage monotonicity)**: on small trees whose β⃗ lattice
   has interior points (some lᵢ > 2), the accepted TARGET-ASSIGNMENT SET
   is inclusion-monotone along the whole lattice -- a stronger statement
   than monotone coverage numbers. Alongside, every intermediate lattice
   point is checked sound (soundness_violations == 0) -- the region P2
   left untested.
3. **CLI wiring**: --beta reaches the encoder, endpoint flags behave, and
   the sampling flags are guarded.

β is zero-based (βᵢ ∈ {0, …, lᵢ−1}; renumbered 2026-12-31 to match the paper).
"""
from __future__ import annotations

import json
from itertools import combinations, product

import pytest

from amk.encodings import (
    ENCODERS,
    Tree,
    at_most_k_approximate_hw,
    at_most_k_fractional_hw,
    at_most_k_hw,
    encode,
    new_target_cnf,
)

try:
    import pysat  # noqa: F401
    HAVE_PYSAT = True
except Exception:
    HAVE_PYSAT = False

pysat_only = pytest.mark.skipif(not HAVE_PYSAT, reason="PySAT not installed")


def _hw(n, k, levels, m, beta, **kw):
    cnf, xs = new_target_cnf(n)
    info = at_most_k_hw(cnf, xs, k, Tree(levels, m), list(beta), **kw)
    return cnf, info


# --- 1. endpoint identities ---------------------------------------------------

# (levels, m, n, k): uniform/deep/mixed/wide/unary/degenerate + padded cases,
# a cross-section of the P1/P2 matrices.
ENDPOINT_MATRIX = [
    (((2, 2),), 2, 8, 4),
    (((2, 2),), 2, 6, 3),                  # c_T=1, c_F=1
    (((2, 2), (2, 2)), 2, 16, 8),          # the published §3.1 deep shape
    (((2, 2), (2, 2), (2, 2)), 2, 17, 8),  # d=3, c_F=15
    (((3, 3),), 3, 15, 9),                 # uniform (3,3);3 shape
    (((2, 1), (2, 3)), 2, 12, 6),          # mixed l⃗ = (3,2)
    (((2, 1), (2, 3)), 2, 10, 5),          # mixed + c_T=1, c_F=1
    (((2, 1), (2, 2)), 3, 12, 6),          # mixed l⃗ = (2,3)
    (((2, 3),), 2, 10, 5),                 # the §3.2 5-of-10 shape, padded
    (((1, 2), (1, 3)), 2, 12, 6),          # unary columns
    (((2, 2),), 1, 4, 2),                  # degenerate leaf edge l_d = 1
]


def test_beta_bottom_is_approximate_hw():
    # β⃗ = 0⃗ must reproduce the Approximate preset EXACTLY: same clause
    # list (hence same multiset), same variable numbering, same structure
    # dict. This is Prop 5.1 at the implementation level.
    for levels, m, n, k in ENDPOINT_MATRIX:
        tree = Tree(levels, m)
        mine, info = _hw(n, k, levels, m, [0] * tree.d)
        ref, xs = new_target_cnf(n)
        ref_info = at_most_k_approximate_hw(ref, xs, k, tree)
        assert mine.clauses == ref.clauses, (levels, m, n, k)
        assert mine.n_vars == ref.n_vars and mine.n_aux == ref.n_aux
        assert info == ref_info


def test_beta_top_is_fractional_hw():
    # β⃗ = l⃗−1⃗ must reproduce the exact-Fractional preset, with and without
    # the E5 ceiling clamp. This is Prop 5.2 at the implementation level.
    for levels, m, n, k in ENDPOINT_MATRIX:
        tree = Tree(levels, m)
        l_vec = [tree.l(i) - 1 for i in range(1, tree.d + 1)]
        for clamp in (False, True):
            mine, info = _hw(n, k, levels, m, l_vec, ceiling_clamp=clamp)
            ref, xs = new_target_cnf(n)
            ref_info = at_most_k_fractional_hw(ref, xs, k, tree,
                                               ceiling_clamp=clamp)
            assert mine.clauses == ref.clauses, (levels, m, n, k, clamp)
            assert mine.n_vars == ref.n_vars and mine.n_aux == ref.n_aux
            assert info == ref_info


def test_beta_validation():
    with pytest.raises(ValueError, match="2 entries for 1 edges"):
        _hw(8, 4, ((2, 2),), 2, [0, 0])
    with pytest.raises(ValueError, match="out of range"):
        _hw(8, 4, ((2, 2),), 2, [2])       # l_1 = 2, so β_1 <= 1
    with pytest.raises(ValueError, match="out of range"):
        _hw(8, 4, ((2, 2),), 2, [-1])
    with pytest.raises(ValueError, match="sub_encoder"):
        _hw(8, 4, ((2, 2),), 2, [0], sub_encoder="totalizer")  # not registered
    # "counter" is a registered sub-encoder since P6 (S2 prerequisite).
    cnf, _ = _hw(8, 4, ((2, 2),), 2, [0], sub_encoder="counter")
    assert cnf.n_clauses > 0


def test_beta_registered_encoder():
    # The registry route the CLI uses: ENCODERS["hw"] with tree= and beta=.
    assert ENCODERS["hw"] is at_most_k_hw
    cnf, _ = encode("hw", 12, 6, tree=Tree(((2, 1), (2, 3)), 2), beta=[1, 0])
    direct, _ = _hw(12, 6, ((2, 1), (2, 3)), 2, [1, 0])
    assert cnf.clauses == direct.clauses


# --- 2. Prop 3.1: lattice monotonicity + intermediate soundness ---------------

def _lattice_accept_sets(levels, m, n, k, lattice):
    """Accept-set (frozensets of true target ids) and soundness violations
    per lattice point, by one sweep over all 2^n target assignments."""
    from pysat.solvers import Solver
    out = {}
    for beta in lattice:
        cnf, _ = _hw(n, k, levels, m, beta)
        acc, violations = set(), 0
        with Solver(name="glucose3", bootstrap_with=cnf.clauses) as s:
            for t in range(0, n + 1):
                for trues in combinations(range(1, n + 1), t):
                    ts = set(trues)
                    sat = s.solve(
                        assumptions=[v if v in ts else -v
                                     for v in range(1, n + 1)])
                    if t <= k:
                        if sat:
                            acc.add(frozenset(ts))
                    elif sat:
                        violations += 1
        out[beta] = (acc, violations)
    return out


def _assert_lattice_monotone(res, lattice, n_valid):
    # Prop 3.1 as SET inclusion on every comparable pair (all points, not
    # just adjacent ones), soundness everywhere, completeness at the top.
    for beta, (acc, violations) in res.items():
        assert violations == 0, (beta, violations)
    for b1, b2 in product(lattice, lattice):
        if b1 != b2 and all(x <= y for x, y in zip(b1, b2)):
            assert res[b1][0] <= res[b2][0], (b1, b2)
    top = max(lattice)
    assert len(res[top][0]) == n_valid  # β⃗ = l⃗−1⃗ is complete (Thm 4.3)


@pysat_only
def test_lattice_l3_unpadded():
    # T = [(2,2); 3], At-Most-6/12: unpadded, l⃗ = (3). β = 1 already
    # restores full coverage here -- consistent with the spec §4.1 remark
    # that the remainder "dead band" β < r < l−β is empty iff 2β >= l−1
    # (l = 3, β = 1: empty). The strict step is 0⃗ -> interior.
    lattice = [(0,), (1,), (2,)]
    res = _lattice_accept_sets(((2, 2),), 3, 12, 6, lattice)
    _assert_lattice_monotone(res, lattice, 2510)
    assert [len(res[b][0]) for b in lattice] == [1808, 2510, 2510]


@pysat_only
def test_lattice_l3_uniform_shape_padded():
    # T = [(3,3); 3], At-Most-6/12 (k_top = 2, c_F = 15): same l = 3
    # saturation at β = 1, under heavy false-padding on the uniform [(3,3);3] shape.
    lattice = [(0,), (1,), (2,)]
    res = _lattice_accept_sets(((3, 3),), 3, 12, 6, lattice)
    _assert_lattice_monotone(res, lattice, 2510)
    assert [len(res[b][0]) for b in lattice] == [1376, 2510, 2510]


@pysat_only
def test_lattice_l4_strict_interior():
    # T = [(2,2); 4], At-Most-6/12 (k_top = 2, c_T = 2, c_F = 2): l = 4 is
    # the smallest edge ratio with a STRICT interior point. β = 1 (stuck
    # remainders = {2}, nonempty) sits properly between the endpoints:
    # 1798 < 2454 < 2510 -- the graded dial's first real intermediate
    # coverage value. β = 2 (no stuck remainder) is already complete.
    lattice = [(0,), (1,), (2,), (3,)]
    res = _lattice_accept_sets(((2, 2),), 4, 12, 6, lattice)
    _assert_lattice_monotone(res, lattice, 2510)
    assert [len(res[b][0]) for b in lattice] == [1798, 2454, 2510, 2510]
    assert res[(0,)][0] < res[(1,)][0] < res[(2,)][0]  # strict inclusions


@pysat_only
def test_lattice_2d_mixed_root_dial_inert():
    # T = [(2,1),(2,3); 2], At-Most-6/12: the 2D lattice {0,1,2} x {0,1}
    # of the mixed l⃗ = (3,2) tree. Monotone throughout; the leaf dial
    # alone already completes (β₂ = 1 = l₂−1). PINNED FINDING: the root
    # dial is INERT here -- w₁ = 1 means edge 1 has a single child, so
    # E6 (At-Most-N₁β₁ over one S(C)) forces δ ≤ 0: positive offsets
    # need a sibling donor that does not exist. Raising β₁ therefore buys
    # exactly nothing: the accept SETS are equal, not merely equal-sized.
    # (P4/E2 seed: "root-first opening" is shape-dependent.)
    lattice = list(product((0, 1, 2), (0, 1)))
    res = _lattice_accept_sets(((2, 1), (2, 3)), 2, 12, 6, lattice)
    _assert_lattice_monotone(res, lattice, 2510)
    sizes = {b: len(res[b][0]) for b in lattice}
    assert sizes == {(0, 0): 1646, (1, 0): 1646, (2, 0): 1646,
                     (0, 1): 2510, (1, 1): 2510, (2, 1): 2510}
    assert res[(1, 0)][0] == res[(0, 0)][0]  # inert, as SETS
    assert res[(2, 0)][0] == res[(0, 0)][0]


# --- 3. CLI wiring -------------------------------------------------------------

def _run_cli(argv, capsys):
    from amk import cli
    rc = cli.main(argv)
    assert rc == 0
    return capsys.readouterr().out


def test_cli_beta_measure(capsys):
    out = json.loads(_run_cli(
        ["measure", "--encoder", "hw", "--n", "12", "--k", "6",
         "--tree", "2x1,2x3", "--m", "2", "--beta", "1,0", "--no-coverage"],
        capsys))
    assert out["encoder"] == "hw"
    # β⃗ = (1,0): tuning vars only on edge 1 (2β₁ = 2), aux = 8 P + 2 S.
    assert out["aux"] == 10 and "coverage" not in out


def test_cli_beta_dimacs_matches_endpoint(capsys):
    # hw --beta l⃗−1⃗ and fractional_hw print the identical DIMACS.
    args = ["--n", "10", "--k", "5", "--tree", "2x3", "--m", "2"]
    via_beta = _run_cli(["dimacs", "--encoder", "hw", *args, "--beta", "1"],
                        capsys)
    via_preset = _run_cli(["dimacs", "--encoder", "fractional_hw", *args],
                          capsys)
    assert via_beta == via_preset


def test_cli_beta_guards(capsys):
    from amk import cli
    with pytest.raises(SystemExit):  # hw without --beta
        cli.main(["measure", "--encoder", "hw", "--n", "8", "--k", "4",
                  "--tree", "2x2", "--m", "2"])
    with pytest.raises(SystemExit):  # --beta on a fixed-β⃗ encoder
        cli.main(["measure", "--encoder", "fractional_hw", "--n", "8",
                  "--k", "4", "--tree", "2x2", "--m", "2", "--beta", "0"])
    with pytest.raises(SystemExit):  # direct sampling needs β⃗ = 0⃗
        cli.main(["measure", "--encoder", "hw", "--n", "8", "--k", "4",
                  "--tree", "2x2", "--m", "2", "--beta", "1",
                  "--coverage-sampling", "direct"])
    capsys.readouterr()  # swallow argparse noise


@pysat_only
def test_cli_sampling_flags(capsys):
    out = json.loads(_run_cli(
        ["measure", "--encoder", "approximate_hw", "--n", "16", "--k", "8",
         "--tree", "2x2,2x2", "--m", "2",
         "--coverage-sampling", "direct", "--samples", "2000", "--seed", "1"],
        capsys))
    cs = out["coverage_sampling"]
    assert cs["method"] == "direct" and cs["samples"] == 2000
    assert cs["seed"] == 1 and 0 < cs["coverage"] < 1
    out = json.loads(_run_cli(
        ["measure", "--encoder", "hw", "--n", "12", "--k", "6",
         "--tree", "2x1,2x3", "--m", "2", "--beta", "1,1",
         "--coverage-sampling", "solver", "--samples", "300"],
        capsys))
    assert out["coverage_sampling"]["coverage"] == 1.0  # complete (leaf edge at full range; root edge single-child)
