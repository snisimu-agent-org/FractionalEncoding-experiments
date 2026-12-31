"""Tests for the paper's vector figure generator (figures_tikz.py).

The generator is on the paper's critical path but produces LaTeX, not
numbers, so the things worth pinning are the ones that fail silently:

- the Pareto front is the same non-dominated set the matplotlib preview
  computes (the two renderers must not disagree about what is on the front);
- the panel title round-trips the CSV's ``levels`` field into the notation
  the prose uses, so a figure never labels an instance differently from the
  text that discusses it;
- the plotted x range always contains rate 1, because every panel draws the
  counter baseline there and an autoscaled range once pushed it off-axis --
  the baseline vanished from three panels and nothing failed;
- every lattice row reaches the emitted document, so a filter change cannot
  quietly drop points.

The 6pt floor on figure text is checked by paper/check-figure-fonts.py at
build time rather than here: it needs the compiled PDF's bounding box.
"""
from __future__ import annotations

import csv
import math
import os

import pytest

import figures_tikz as ft

E1_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "experiments", "results", "e1", "e1_sweep.csv")
if not os.path.exists(E1_CSV):  # running from experiments/ (the usual case)
    E1_CSV = os.path.join("results", "e1", "e1_sweep.csv")

has_e1 = pytest.mark.skipif(not os.path.exists(E1_CSV),
                            reason="E1 sweep CSV not present")

# Sampled E1 points with coverage exactly 1 are certified complete only via the
# exact E4 sweep (figures_tikz.certify_complete, session 22); the figure tests
# therefore load it the same way the CLI's --e4-csv default does.
E4_CSV = os.path.join(os.path.dirname(E1_CSV), "..", "e4", "e4_systematic.csv")
has_e4 = pytest.mark.skipif(not os.path.exists(E4_CSV),
                            reason="E4 systematic CSV not present")


def _e4():
    return ft.load_e4_exact(E4_CSV)


def test_pareto_front_is_non_dominated_and_sorted():
    pts = [(1.0, 0.5), (2.0, 0.4), (2.0, 0.9), (3.0, 0.9), (4.0, 1.0)]
    front = ft.pareto_front(pts)
    assert front == [(1.0, 0.5), (2.0, 0.9), (4.0, 1.0)]
    xs = [x for x, _ in front]
    assert xs == sorted(xs)
    # a point dominated at equal cost never survives the tie-break
    assert (2.0, 0.4) not in front


def test_pareto_front_matches_the_matplotlib_preview():
    """Both renderers must agree, or the paper and the preview differ."""
    e1_plot = pytest.importorskip("e1_plot", reason="matplotlib not installed")
    pts = [(0.1, 0.05), (0.4, 0.6), (0.4, 0.2), (1.2, 0.6), (9.0, 1.0)]
    assert ft.pareto_front(pts) == e1_plot.pareto_front(pts)


def test_panel_title_uses_the_prose_notation():
    row = {"levels": "1x2;1x2", "m": "3", "k": "6", "n": "12"}
    title = ft.panel_title(row)
    assert r"$[(1,2),(1,2);3]$" in title
    assert r"$\AtMost{6}/12$" in title
    row = {"levels": "2x2", "m": "4", "k": "6", "n": "12"}
    assert r"$[(2,2);4]$" in ft.panel_title(row)


def test_beta_label_scalar_and_vector():
    assert ft.beta_label("2") == "$2$"
    assert ft.beta_label("2|3") == "$(2,3)$"


def test_x_range_always_contains_the_counter_baseline():
    # instances whose cheapest point already costs more than the counter
    for xs in ([2.08, 6.58, 30.7], [0.06, 0.2], [1.0]):
        opts = ft.x_axis_opts(xs)
        lo = float(next(o for o in opts if o.startswith("xmin=")).split("=")[1])
        hi = float(next(o for o in opts if o.startswith("xmax=")).split("=")[1])
        assert lo < 1.0 < hi, f"rate 1 outside [{lo}, {hi}] for {xs}"
        assert lo < min(xs) and hi > max(xs)


def test_x_ticks_are_whole_decades_or_fixed_point():
    """Never emit fractional exponents like 10^{-0.2}, which read as typos."""
    opts = ft.x_axis_opts([0.6, 1.7])           # under one decade of spread
    assert "log ticks with fixed point" in opts
    opts = ft.x_axis_opts([0.1, 1e5])           # several decades
    ticks = next(o for o in opts if o.startswith("xtick="))
    for t in ticks[len("xtick={"):-1].split(","):
        exponent = math.log10(float(t))
        assert abs(exponent - round(exponent)) < 1e-9, t


@has_e1
@has_e4
def test_every_lattice_point_reaches_the_document(tmp_path):
    by_inst = ft.load_by_instance(E1_CSV)
    out = tmp_path / "e1.tex"
    ft.render_e1(by_inst, str(out), _e4())
    body = out.read_text()

    n_panels = len(by_inst)
    assert body.count(r"\nextgroupplot") == n_panels
    assert body.startswith("% GENERATED")  # %% in the template, %-formatted
    assert r"\end{document}" in body

    # Coordinates are emitted at 6 significant digits; count the lattice rows
    # (the 'counter' pseudo-row is the baseline, drawn separately) and require
    # each one's coverage value to appear somewhere in the emitted source.
    for rows in by_inst.values():
        for r in rows:
            if r["beta"] == "counter":
                continue
            assert f"{float(r['coverage']):.6g}" in body


@has_e1
@has_e4
def test_complete_and_incomplete_points_are_drawn_differently(tmp_path):
    """Black-and-white safety: completeness must be carried by fill, not hue."""
    by_inst = ft.load_by_instance(E1_CSV)
    out = tmp_path / "e1.tex"
    ft.render_e1(by_inst, str(out), _e4())
    body = out.read_text()
    assert "mark options={fill=ink}" in body
    assert "mark options={fill=white}" in body
    # no third (half-filled) mark may reach the document: every sampled point
    # was classified, so the legend's two marks are the whole story
    assert "fill=ink!50" not in body


@has_e1
def test_render_e1_refuses_unclassified_sampled_points(tmp_path):
    """Without the exact E4 sweep, a sampled point at coverage 1 that is not at
    the full-range corner cannot be certified complete; render_e1 must stop
    rather than draw a mark the caption does not explain (session 22, X2).
    The control: panels whose points are all exact need no E4 at all."""
    by_inst = ft.load_by_instance(E1_CSV)
    needs_e4 = {name: rows for name, rows in by_inst.items()
                if any(ft.certify_complete(r, {}) is None
                       for r in rows if r["beta"] != "counter")}
    exact_only = {name: rows for name, rows in by_inst.items()
                  if name not in needs_e4}
    assert needs_e4, "fixture drift: no sampled coverage-1 point left to refuse"
    assert exact_only, "fixture drift: no exact-only panel left as control"
    with pytest.raises(SystemExit):
        ft.render_e1(needs_e4, str(tmp_path / "bad.tex"), {})
    ft.render_e1(exact_only, str(tmp_path / "ok.tex"), {})   # control
    assert (tmp_path / "ok.tex").exists()


def test_each_e2_path_has_a_unique_line_style_and_mark():
    """Four paths on one panel must stay separable with no colour at all."""
    styles = {(mark, ls) for _c, mark, ls, _l in ft.PATH_STYLE.values()}
    assert len(styles) == len(ft.PATH_STYLE)
    assert len({ls for _c, _m, ls, _l in ft.PATH_STYLE.values()}) == len(ft.PATH_STYLE)
    assert len({m for _c, m, _ls, _l in ft.PATH_STYLE.values()}) == len(ft.PATH_STYLE)
