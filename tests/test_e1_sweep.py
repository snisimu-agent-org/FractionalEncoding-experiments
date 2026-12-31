"""Tests for the E1 sweep/plot tooling (e1_sweep.py / e1_plot.py).

The sweep's numbers themselves are pinned where they overlap prior pins
(the published 5-of-10 anchor pair); the instance table is checked against
the session-12 sweep-space reductions (no dead dials, no unary tops); and
the CSV written by the sweep round-trips through the plot loader.
"""
from __future__ import annotations

import csv
import os

import pytest

import e1_plot
import e1_sweep
from amk.encodings import Tree

try:
    import pysat  # noqa: F401
    HAVE_PYSAT = True
except Exception:
    HAVE_PYSAT = False

pysat_only = pytest.mark.skipif(not HAVE_PYSAT, reason="PySAT not installed")


def test_instance_table_obeys_sweep_reductions():
    # session-12 reductions: no single-child edge (N_i = 1 -- the dead dial:
    # no sibling donor, so the dial buys nothing) and no unary-width top
    # (redundant with its child tree); alignment feasible.
    from amk.encodings import hw_alignment

    assert len(e1_sweep.INSTANCES) >= 7
    for label, levels, m, n, k, mode, note in e1_sweep.INSTANCES:
        tree = Tree(levels, m)
        assert levels[0][1] >= 2, (label, "unary-width top excluded")
        for i in range(1, tree.d + 1):
            assert tree.N(i) >= 2, (label, f"edge {i} is a dead dial")
        k_top, c_t, c_f = hw_alignment(tree, n, k)  # must not raise
        assert 0 < k < n <= tree.n_g
        assert mode in ("exhaustive", "sampled")


def test_beta_norm_endpoints():
    tree = Tree(((2, 2),), 4)  # l = 4
    assert e1_sweep.beta_norm(tree, (0,)) == "0.000"
    assert e1_sweep.beta_norm(tree, (3,)) == "1.000"
    assert e1_sweep.beta_norm(tree, (1,)) == "0.333"


def test_pareto_front_non_dominated():
    pts = [(1.0, 0.5), (2.0, 0.4), (2.0, 0.9), (3.0, 1.0), (10.0, 1.0)]
    assert e1_plot.pareto_front(pts) == [(1.0, 0.5), (2.0, 0.9), (3.0, 1.0)]
    # ties on x keep only the dominant point (review finding, session 13):
    # (2.0, 0.4) must lose to its equal-cost dominator (2.0, 0.9)
    assert e1_plot.pareto_front([(1.0, 0.3), (2.0, 0.4), (2.0, 0.9)]) \
        == [(1.0, 0.3), (2.0, 0.9)]
    assert e1_plot.pareto_front([(1.0, 0.5), (1.0, 0.8)]) == [(1.0, 0.8)]


@pysat_only
def test_sweep_published_anchor_instance_and_csv_roundtrip(tmp_path):
    # sweep the anchor instance end to end and pin the published pair
    rows = e1_sweep.sweep_instance(
        "published-5of10", ((2, 3),), 2, 10, 5, "exhaustive",
        "anchor", verbose=False)
    lattice = [r for r in rows if r["beta"] != "counter"]
    assert [r["beta"] for r in lattice] == ["0", "1"]
    assert [r["literals"] for r in lattice] == [140, 392]     # published pair
    assert lattice[0]["covered"] == 414 and lattice[0]["total"] == 638
    assert lattice[1]["complete"] is True
    assert lattice[0]["published_literals"] == 140
    # the 392-literal fractional end is our own regenerated companion, not a
    # published value: it must carry NO anchor (session 22)
    assert lattice[1]["published_literals"] == ""
    assert lattice[1]["published_coverage"] == ""
    counter = rows[-1]
    assert counter["beta"] == "counter" and counter["literal_rate"] == 1.0
    assert counter["literals"] == 240  # Sinz At-Most-5/10
    # max-count stratum recorded alongside overall
    assert lattice[0]["mc_total"] == 252  # C(10,5)

    # CSV roundtrip through the plot loader
    path = os.path.join(tmp_path, "e1_sweep.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=e1_sweep.FIELDS)
        w.writeheader()
        w.writerows(rows)
    loaded = e1_plot.load_rows(path)
    assert set(loaded) == {"published-5of10"}
    got = loaded["published-5of10"]
    assert len(got) == 3
    assert [float(r["literal_rate"]) for r in got if r["beta"] != "counter"] \
        == pytest.approx([140 / 240, 392 / 240])
