"""E3 pins: published-number regression table (e3_regression.py) +
secondary metrics (e3_secondary.py).

The heavyweight sweeps stay in the scripts; here we pin the parsing, the
counter-convention formula, and the flawed-judge recovery.
"""
from __future__ import annotations

import sys
from math import comb
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from e3_regression import (  # noqa: E402
    BEST_EFF_FILE,
    FIG4,
    flawed_judge_rate,
    hw_cnf,
    n_profiles_upto,
    parse_best_efficiencies,
    pos2023_counter_literals,
)
import e3_regression as e3  # noqa: E402
from amk.encodings import Tree, at_most_k_sequential, new_target_cnf  # noqa: E402

try:
    import pysat  # noqa: F401
    HAVE_PYSAT = True
except Exception:
    HAVE_PYSAT = False

pysat_only = pytest.mark.skipif(not HAVE_PYSAT, reason="PySAT not installed")
ref_only = pytest.mark.skipif(not BEST_EFF_FILE.exists(),
                              reason="ref/ sources absent")


# --- TheBestEfficiencies.txt parsing -----------------------------------------

@ref_only
def test_parse_best_efficiencies_shape_and_spot_row():
    rows = parse_best_efficiencies()
    assert len(rows) == 380
    # the published 5-of-10 row, verbatim from the file
    overall, just = rows[(5, 10)]
    assert overall == (1.0011644, ((2, 3),), 2, 3, 1, 1)
    assert just == (0.6896552, ((2, 2), (2, 2)), 2, 2, 3, 3)
    # d=3 configs parse too (n=30 block)
    assert any(len(pair[0][1]) == 3 for pair in rows.values())


# --- the PoS2023 counter convention ------------------------------------------

def test_pos2023_counter_literals_published_values():
    # all six counter values printed in the paper (Fig.4 + §3.2)
    for n, k, pub in [(8, 4, 133), (16, 8, 585), (32, 16, 2449),
                      (64, 32, 10017), (128, 64, 40513), (10, 5, 216)]:
        assert pos2023_counter_literals(n, k) == pub


def test_pos2023_counter_vs_ours_delta_is_5k_minus_1():
    # his Counter.hs omits the last variable's registers; ours keeps them
    for n, k in [(8, 4), (10, 5), (16, 8), (20, 7)]:
        cnf, xs = new_target_cnf(n)
        at_most_k_sequential(cnf, xs, k)
        assert cnf.n_literals - pos2023_counter_literals(n, k) == 5 * k - 1


def test_pos2023_counter_rejects_trivial_k():
    with pytest.raises(ValueError):
        pos2023_counter_literals(10, 0)
    with pytest.raises(ValueError):
        pos2023_counter_literals(10, 10)


# --- Fig.4 sizes (judge-independent) -----------------------------------------

def test_fig4_literal_series_exact():
    from math import log2
    for n, k, lit_pub, _ in FIG4:
        depth = int(log2(n)) - 2
        cnf, _tree = hw_cnf(n, k, ((2, 2),) * depth, 2)
        assert cnf.n_literals == lit_pub, n


# --- flawed-judge recovery ----------------------------------------------------

@ref_only
def test_flawed_rate_is_exact_on_d1():
    # d=1: the ladder is exact -> published 5-of-10 coverage 414/638
    assert flawed_judge_rate(((2, 3),), 2, 3, 10, 5, 1, 1) == (414, 638)


@ref_only
def test_flawed_recovery_reproduces_published_eff_d2_exhaustive():
    # (9,20): d=2 row of the PUBLISHED Fig.6 of-20 series, his side
    # exhaustive (space <= 1e6). Recovery must hit the file's float32.
    rows = parse_best_efficiencies()
    eff_pub, levels, m, k_top, n_false, n_true = rows[(9, 20)][0]
    assert levels == ((2, 2), (2, 3))  # d=2 -> flawed judge inflates
    cov, tot = flawed_judge_rate(levels, m, k_top, 20, 9, n_false, n_true)
    cnf, _ = hw_cnf(20, 9, levels, m)
    eff_rec = (cov / tot) * pos2023_counter_literals(20, 9) / cnf.n_literals
    assert abs(eff_rec - eff_pub) / eff_pub < 1e-6
    # ... and it IS inflated: the true coverage is lower than the judge's
    if HAVE_PYSAT:
        from amk.metrics import coverage_hw_by_profile
        true = coverage_hw_by_profile(Tree(levels, m), 20, 9, [0, 0])
        assert true["coverage"] < cov / tot


# --- archived samples and the repository-only sweep ---------------------------

samples_only = pytest.mark.skipif(not e3.SAMPLE_DIR.exists(),
                                  reason="ref/ archived samples absent")


@ref_only
@samples_only
def test_archived_samples_reproduce_a_sampled_published_value():
    # (8,30): the source sampled (space > 1e6). Its archived 1000 draws
    # give the published efficiency to float32; no seed is needed.
    rows = parse_best_efficiencies()
    eff_pub, levels, m, k_top, n_false, n_true = rows[(8, 30)][0]
    acc, drawn = e3.archived_sample_rate(levels, m, k_top, n_false, n_true)
    assert (acc, drawn) == (303, 1000)
    cnf, _ = hw_cnf(30, 8, levels, m)
    eff = (acc / drawn) * pos2023_counter_literals(30, 8) / cnf.n_literals
    assert abs(eff - eff_pub) / eff_pub < 1e-6
    # a configuration the repository archives no samples for
    assert e3.archived_sample_rate(((2, 5),), 2, 8, 0, 0) is None


@ref_only
@pysat_only
def test_repository_sweep_n11_to_19_has_no_mismatch():
    # the 108 sweep entries PoS2023 Fig.6 does not plot: d=1 reproduce,
    # d=2 are recovered by the judge port, every true value is rederived
    from collections import Counter
    rows = e3.nishimura_sweep_rows("glucose3")
    assert Counter(r["status"] for r in rows) == {
        "reproduced": 57, "recovered": 51, "rederived": 108}
    by = {r["item"]: r for r in rows}
    # d=1: the published value IS the true one
    for r in rows:
        if r["status"] == "reproduced":
            assert by[r["item"] + "-true"]["ours"] == pytest.approx(r["ours"])
    # d=2: the published value over-states, by up to 15.1x at 5/19
    worst = max(r["published"] / by[r["item"] + "-true"]["ours"]
                for r in rows if r["status"] == "recovered")
    assert worst == pytest.approx(15.1028, abs=1e-3)
    assert min(r["published"] / by[r["item"] + "-true"]["ours"]
               for r in rows if r["status"] == "recovered") > 1.0


# --- profile counting helper --------------------------------------------------

def test_n_profiles_upto_matches_brute_force():
    def brute(caps, k):
        from itertools import product
        return sum(1 for p in product(*[range(c + 1) for c in caps])
                   if sum(p) <= k)
    for caps, k in [([4, 4, 4], 5), ([4, 2, 0, 3], 6), ([8, 8, 8], 12)]:
        assert n_profiles_upto(caps, k) == brute(caps, k)


# --- the [(2,3);4] lattice column at At-Most-12/24 ---------------------------

def test_2x3_m4_lattice_clause_counts():
    tree = ((2, 3),)
    for beta, clauses in [(0, 210), (1, 612), (2, 1779), (3, 45132)]:
        cnf, _ = hw_cnf(24, 12, tree, 4, beta=[beta])
        assert cnf.n_clauses == clauses, beta


@pysat_only
def test_2x3_m4_lattice_coverages():
    from amk.metrics import coverage_hw_by_profile
    tree = Tree(((2, 3),), 4)
    cov1 = coverage_hw_by_profile(tree, 24, 12, [0])
    assert (cov1["covered"], cov1["total"]) == (4421422, 9740686)  # 45.39%
    cov2 = coverage_hw_by_profile(tree, 24, 12, [1])
    assert (cov2["covered"], cov2["total"]) == (8305966, 9740686)  # 85.27%
    cov3 = coverage_hw_by_profile(tree, 24, 12, [2])
    assert cov3["complete"]  # beta=2 -> 100%, before the full dial
    # N=3 edge: completeness threshold 2 = ceil((l-1)/2) here — consistent
    # with (not implied by) the N=2 lemma's ceil((l-1)/2) (spec Lemma 4.4)


# --- [ZaizenA22] Table 1 conventional row = the PoS2023 §3.2 best model ------

def test_a22_table1_conventional_row():
    cnf, _ = hw_cnf(10, 5, ((2, 3),), 2)
    assert (cnf.n_clauses, cnf.n_literals) == (44, 140)


# --- secondary metrics script sanity -------------------------------------------

@pysat_only
def test_secondary_measure_row():
    from e3_secondary import measure
    cnf, xs = new_target_cnf(10)
    at_most_k_sequential(cnf, xs, 5)
    r = measure("t", "counter", cnf, 10, 5, repeats=1)
    assert r["up_refutes"] is True  # Sinz counter UP-refutes over-full
    assert r["unsat_ms_glucose3"] >= 0
    assert r["clauses"] == cnf.n_clauses
