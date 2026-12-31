"""E6exp soft-demo tests: optimality at complete points, gap monotonicity,
enumeration-vs-profile agreement, CSV regression on stable columns."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from e6_soft_demo import (  # noqa: E402
    RESULTS_DIR,
    betas_of,
    enumeration_row,
    maxsat_row,
)

INST = ("t", ((2, 2),), 4, 12, 6, "pairwise")  # E1's interior-chain shape


def test_betas_of_full_lattice():
    assert betas_of(((2, 2),), 4) == [(0,), (1,), (2,), (3,)]
    assert len(betas_of(((1, 2), (1, 2)), 3)) == 6


def test_gap_zero_at_complete_points():
    """Completeness operationalized: RC2 attains the top-k optimum.

    On [2x2;4] At-Most-6/12 the chain completes at β = 2 (E4 data:
    coverage 0.9777 at β = 1, 1.0 at β ≥ 2; β zero-based) — the guarantee
    applies to β ∈ {2, 3} only; β = 1's empirical 20/20 gap-0 record is a campaign
    observation, not asserted here.
    """
    label, levels, m, n, k, sub = INST
    for beta in ((2,), (3,)):
        for seed in (0, 1, 2):
            row = maxsat_row(label, levels, m, n, k, sub, beta, seed)
            assert row["gap_pct"] == 0.0, (beta, seed, row)


def test_gap_monotone_along_chain():
    """Coverage monotonicity (spec Prop 3.1) shows up as task quality."""
    label, levels, m, n, k, sub = INST
    for seed in range(5):
        gaps = [maxsat_row(label, levels, m, n, k, sub, (b,), seed)
                ["gap_pct"] for b in (0, 1, 2, 3)]
        assert gaps == sorted(gaps, reverse=True), (seed, gaps)


def test_enumeration_matches_profile_counts():
    label, levels, m, n, k, sub = INST
    row = enumeration_row(label, levels, m, n, k, sub, (0,), exact=True,
                          cap=100000)
    assert row["strata_match"] == "True"


CSV_PATH = Path(RESULTS_DIR) / "e6_soft.csv"


@pytest.mark.skipif(not CSV_PATH.exists(), reason="e6_soft.csv not generated")
def test_csv_regenerates_spot_rows():
    """Deterministic columns (weights are seeded) reproduce exactly."""
    with open(CSV_PATH, newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r["instance"] == "2x2-m4-6of12" and r["seed"] in
                ("0", "7") and r["beta"] in ("0", "3")]
    assert rows
    for r in rows:
        g = maxsat_row(r["instance"],
                       tuple(tuple(map(int, hw.split("x")))
                             for hw in r["levels"].split(";")),
                       int(r["m"]), int(r["n"]), int(r["k"]),
                       r["sub_encoder"],
                       tuple(int(b) for b in r["beta"].split("|")),
                       int(r["seed"]))
        for col in ("opt_weight", "got_weight", "gap_pct", "clauses",
                    "literals"):
            assert str(g[col]) == r[col], (r["beta"], r["seed"], col)


@pytest.mark.skipif(not CSV_PATH.exists(), reason="e6_soft.csv not generated")
def test_csv_full_corner_always_optimal():
    """In the committed campaign data, the full range β⃗ = l⃗−1⃗ never pays a gap."""
    with open(CSV_PATH, newline="") as f:
        for r in csv.DictReader(f):
            full = {"2x2-m4-6of12": "3", "mixed-l23-6of12": "1|2",
                    "2x2-m5-10of20": "4", "2x3-m4-12of24": "3"}
            if r["beta"] == full.get(r["instance"]):
                assert float(r["gap_pct"]) == 0.0


SAMPLING_CSV = Path(RESULTS_DIR) / "e6_sampling.csv"


@pytest.mark.skipif(not SAMPLING_CSV.exists(),
                    reason="e6_sampling.csv not generated")
def test_csv_exactly_k_coverage_column_of_paper_table():
    """Cov_k of the paper's Table 6 is covered_k / C(n, k) from the
    committed exact stratum counts; it is 1 exactly at the complete points
    and never exceeds the all-assignment coverage."""
    from math import comb

    with open(SAMPLING_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 19
    cov_k = {}
    for r in rows:
        n, k = int(r["n"]), int(r["k"])
        d = dict(x.split("=") for x in r["exact_covered_by_stratum"].split(";"))
        total = sum(comb(n, t) for t in range(k + 1))
        ck = int(d["k"]) / comb(n, k)
        c = int(d["total"]) / total
        assert ck <= c
        assert (ck == 1.0) == (c == 1.0)
        cov_k[(r["instance"], r["beta"])] = ck
    assert round(100 * cov_k[("2x2-m4-6of12", "0")], 1) == 45.5
    assert round(100 * cov_k[("2x2-m4-6of12", "1")], 1) == 93.9
    assert round(100 * cov_k[("2x3-m4-12of24", "0")], 1) == 12.7
