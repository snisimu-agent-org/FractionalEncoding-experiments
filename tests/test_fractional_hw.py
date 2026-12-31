"""P2 acceptance tests: exact Fractional on general h x w trees.

The headline property is EXACTNESS by enumeration (spec-beta-spectrum.md
Prop 5.2 / Thm 4.3): at β⃗ = l⃗−1⃗ (β zero-based) the generator is sound (soundness_violations
== 0) and complete (coverage == 1.0) on every admissible tree. Cross-checks:

- per block, the emitted CNF is exactly `fractional_block_4`'s 25 clauses
  (the (h,l,β) = (2,2,1) reference block), variable numbering
  included;
- the mirrored ceiling clamp (spec §8 item 5) provably breaks completeness
  on the session-9 addendum counterexample, while E5 proper stays harmless.
"""
from __future__ import annotations


import pytest

from amk.encodings import (
    Tree,
    at_most_k_fractional_hw,
    fractional_block_4,
    new_target_cnf,
)

try:
    import pysat  # noqa: F401
    HAVE_PYSAT = True
except Exception:
    HAVE_PYSAT = False

pysat_only = pytest.mark.skipif(not HAVE_PYSAT, reason="PySAT not installed")


def _frac(n, k, levels, m, **kw):
    cnf, xs = new_target_cnf(n)
    info = at_most_k_fractional_hw(cnf, xs, k, Tree(levels, m), **kw)
    return cnf, info


def _canon(clauses):
    return sorted(tuple(sorted(c)) for c in clauses)


# --- per-block reference: the 25-clause Fractional block ---------------------

def test_block_matches_fractional_block_4():
    # T = [(2,1); 2], k=2: one leaf block at (h,l,β) = (2,2,1) plus the E6
    # balance (At-Most-1 over S) and E7 top (At-Most-1 over the column).
    # fractional_block_4 (= spec E1+E2+E3+E4) allocates the same var ids
    # (p0,p1 = 5,6; a0,a1 = 7,8), so the CNFs must be IDENTICAL.
    mine, info = _frac(4, 2, ((2, 1),), 2)
    assert (info["k_top"], info["c_T"], info["c_F"]) == (1, 0, 0)
    ref, xs = new_target_cnf(4)
    fractional_block_4(ref, xs)  # 25 block clauses
    ref.add([-7, -8])            # E6: At-Most-1 over S = {a0, a1}
    ref.add([-5, -6])            # E7: At-Most-1 over the top column {p0, p1}
    assert _canon(mine.clauses) == _canon(ref.clauses)
    assert mine.n_clauses == 25 + 2 and mine.n_aux == 4


# (levels, m, n, k) covering: uniform 2x2 = [Yonekura2023] shape (d = 1..3),
# the uniform (m_T, l) = (9, 3) shape, all four mixed edge-ratio
# vectors l⃗ from the plan, wide-top shapes, unary columns,
# the degenerate l = 1 edge, and padded (c_T, c_F > 0) variants throughout.
EXACTNESS_MATRIX = [
    # uniform 2x2, d=1 (Yonekura base shape); L=2
    (((2, 2),), 2, 8, 2),
    (((2, 2),), 2, 8, 4),
    (((2, 2),), 2, 8, 6),
    (((2, 2),), 2, 7, 3),    # c_T=1
    (((2, 2),), 2, 6, 3),    # c_T=1, c_F=1
    (((2, 2),), 2, 5, 2),    # c_F=3
    # uniform 2x2, d=2; L=4
    (((2, 2), (2, 2)), 2, 16, 4),
    (((2, 2), (2, 2)), 2, 16, 8),
    (((2, 2), (2, 2)), 2, 16, 12),
    (((2, 2), (2, 2)), 2, 14, 7),   # c_T=1, c_F=1
    (((2, 2), (2, 2)), 2, 13, 5),   # c_T=3
    # uniform 2x2, d=3; L=8
    (((2, 2), (2, 2), (2, 2)), 2, 17, 8),  # c_F=15
    # uniform (m_T, l) = (9, 3): T = [(3,3); 3], n_g=27, L=9
    (((3, 3),), 3, 15, 5),   # c_T=4, c_F=8
    (((3, 3),), 3, 15, 9),
    (((3, 3),), 3, 15, 10),  # k_top=2, c_T=8
    (((3, 3),), 3, 18, 9),
    # mixed l⃗ = (3, 2): T = [(2,1),(2,3); 2], n_g=12, L=6
    (((2, 1), (2, 3)), 2, 12, 6),
    (((2, 1), (2, 3)), 2, 10, 4),   # c_T=2
    (((2, 1), (2, 3)), 2, 10, 5),   # c_T=1, c_F=1
    (((2, 1), (2, 3)), 2, 11, 6),   # c_F=1
    # mixed l⃗ = (2, 3): T = [(2,1),(2,2); 3], n_g=12, L=6
    (((2, 1), (2, 2)), 3, 12, 6),
    (((2, 1), (2, 2)), 3, 11, 5),   # c_T=1
    (((2, 1), (2, 2)), 3, 9, 3),    # c_T=3
    # mixed l⃗ = (4, 2): T = [(2,1),(2,4); 2], n_g=16, L=8
    (((2, 1), (2, 4)), 2, 16, 8),
    (((2, 1), (2, 4)), 2, 13, 5),   # c_T=3
    (((2, 1), (2, 4)), 2, 12, 4),   # c_T=4
    # mixed l⃗ = (2, 4): T = [(2,1),(2,2); 4], n_g=16, L=8
    (((2, 1), (2, 2)), 4, 16, 8),
    (((2, 1), (2, 2)), 4, 14, 7),   # c_T=1, c_F=1
    (((2, 1), (2, 2)), 4, 12, 6),   # c_T=2, c_F=2
    # wide-top shapes
    (((2, 3),), 2, 12, 6),
    (((2, 3),), 2, 10, 5),   # the §3.2 5-of-10 instance, now exact
    (((2, 4),), 2, 16, 8),
    # unary columns (h=1; approximate coverage collapses here, spec/P1 log)
    (((1, 2), (1, 3)), 2, 12, 6),
    (((1, 2), (1, 3)), 2, 10, 4),   # c_T=2
    # degenerate leaf edge l_d = m = 1 (exact copy, no tuning vars)
    (((2, 2),), 1, 4, 2),
    (((2, 2),), 1, 4, 3),
    (((2, 2),), 1, 3, 2),    # c_F=1
]


@pysat_only
def test_fractional_hw_exactness_matrix():
    # THE P2 acceptance criterion: sound AND complete on every instance.
    from amk.metrics import coverage, soundness_violations
    for levels, m, n, k in EXACTNESS_MATRIX:
        cnf, _ = _frac(n, k, levels, m)
        cov = coverage(cnf, n, k)
        assert cov["covered"] == cov["total"], (levels, m, n, k, cov)
        snd = soundness_violations(cnf, n, k)
        assert snd["violations"] == 0, (levels, m, n, k, snd)


@pysat_only
def test_fractional_hw_ceiling_clamp_stays_exact():
    # E5 proper ([Yonekura2023] eq (22) direction) is one clause per tuned
    # block and must NOT change the solution set (spec §8 item 5).
    from amk.metrics import coverage, soundness_violations
    for levels, m, n, k in [(((2, 2),), 2, 8, 6),
                            (((3, 3),), 3, 15, 9),
                            (((2, 1), (2, 3)), 2, 12, 6)]:
        tree = Tree(levels, m)
        clamped, _ = _frac(n, k, levels, m, ceiling_clamp=True)
        plain, _ = _frac(n, k, levels, m)
        n_tuned = sum(tree.N(i) for i in range(1, tree.d + 1) if tree.l(i) >= 2)
        assert clamped.n_clauses == plain.n_clauses + n_tuned
        cov = coverage(clamped, n, k)
        assert cov["covered"] == cov["total"], (levels, m, n, k, cov)
        assert soundness_violations(clamped, n, k)["violations"] == 0


@pysat_only
def test_mirrored_clamp_breaks_completeness():
    # Session-9 addendum / spec §8 item 5: the MIRRORED clamp (v_h ⇒ s_β)
    # bans δ < 0 at full parent count, which
    # forbids full-parent blocks from donating balance budget. On
    # T = [(2,2); 2], k_top = 3 the leaf-count class (3,3) then becomes
    # unreachable -- and NOTHING else: coverage drops by exactly the
    # C(4,3)^2 = 16 such assignments, 247 -> 231. The generator deliberately
    # has no flag for this clamp; the test emits it manually.
    from amk.metrics import _solve_with_assumptions, coverage, soundness_violations
    n, k = 8, 6
    cnf, info = _frac(n, k, ((2, 2),), 2)
    assert info["k_top"] == 3
    assert coverage(cnf, n, k)["coverage"] == 1.0  # sanity: exact without it
    beta = 1
    for col, s in zip(info["columns"][1], info["tunings"][1], strict=True):
        cnf.add([-col[-1], s[beta - 1]])  # (¬v_h ∨ s_β): the mirror
    cov = coverage(cnf, n, k)
    assert (cov["covered"], cov["total"]) == (231, 247)
    # the sharp witness: 3 trues in each leaf set does not extend anymore...
    assert not _solve_with_assumptions(cnf, [1, 2, 3, -4, 5, 6, 7, -8], "glucose3")
    # ...while e.g. counts (4,1) still do, and soundness is untouched
    assert _solve_with_assumptions(cnf, [1, 2, 3, 4, 5, -6, -7, -8], "glucose3")
    assert soundness_violations(cnf, n, k)["violations"] == 0


# --- plumbing: padding, trivial bounds, structure dict ------------------------

def test_fractional_hw_padding_infeasible():
    # Same F-axis arithmetic as the approximate generator (shared walk):
    # k_top = ceil(k/L) may demand more true-fixes than free leaf slots.
    with pytest.raises(ValueError, match="c_T=3"):
        _frac(10, 3, ((2, 1), (2, 2)), 3)  # n_g=12, L=6: k_g=6 needs 3T, 2 slots
    with pytest.raises(ValueError, match="n_g=8"):
        _frac(10, 4, ((2, 2),), 2)


def test_fractional_hw_trivial_bounds():
    cnf, _ = _frac(8, 8, ((2, 2),), 2)  # k >= n: no constraint
    assert cnf.n_clauses == 0
    cnf, _ = _frac(8, 0, ((2, 2),), 2)  # k == 0: unit clauses
    assert cnf.n_clauses == 8 and all(len(c) == 1 for c in cnf.clauses)
    cnf, xs = new_target_cnf(4)
    at_most_k_fractional_hw(cnf, xs, -1, Tree(((2, 2),), 2))  # k < 0: UNSAT
    assert [] in cnf.clauses


def test_fractional_hw_structure_dict():
    # Aux bookkeeping on the mixed tree T = [(2,1),(2,3); 2] (β⃗ = l⃗−1⃗ = (2,1)):
    # #P-aux = Σ N_i h_i = 1*2 + 3*2 = 8, #S-aux = Σ 2N_iβ_i = 1*4 + 3*2
    # = 10 (spec §1 derived quantities).
    cnf, info = _frac(12, 6, ((2, 1), (2, 3)), 2)
    assert cnf.n_aux == 8 + 10
    assert [len(s) for s in info["tunings"][1]] == [4]
    assert [len(s) for s in info["tunings"][2]] == [2, 2, 2]
    assert [len(c) for c in info["columns"][1]] == [2]
    assert [len(b) for b in info["blocks"][1]] == [6]   # the level-2 node
    assert [len(b) for b in info["blocks"][2]] == [4, 4, 4]  # leaf sets
    assert info["blocks"][1][0] == [v for col in info["columns"][2] for v in col]
    assert info["top"] == [v for col in info["columns"][1] for v in col]
