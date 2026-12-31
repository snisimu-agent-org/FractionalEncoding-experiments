"""E1 plot: per-instance (literal rate, coverage) Pareto fronts.

Reads results/e1/e1_sweep.csv (produced by e1_sweep.py) and renders one
small-multiples figure, one panel per instance:

- x: literal rate = literals / literals(sequential Counter for the same
  (k, n)) — [Nishimura2023]'s normalization, log scale (high-β points are
  dominated by the pairwise-E6 blowup and sit far right);
- y: coverage (overall; exact for exhaustive instances, the
  FPC x 10-trial mean for sampled ones);
- marks: one dot per β⃗ lattice point (filled = complete), the Pareto
  front (min rate, max coverage; non-dominated points) as a step line,
  the Counter baseline as a vertical line at rate 1.0 (its point is
  (1.0, 1.0)), published anchors as X markers;
- labels: β⃗ on Pareto points (all points on small lattices).

Usage:
    python e1_plot.py [--csv results/e1/e1_sweep.csv] [--out results/e1/e1_pareto.png]
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# dataviz default palette (light mode)
BLUE = "#2a78d6"     # lattice points / Pareto front
RED = "#e34948"      # published anchors
INK = "#333333"
MUTED = "#777777"


def load_rows(path: str) -> dict[str, list[dict]]:
    by_inst: dict[str, list[dict]] = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            by_inst[row["instance"]].append(row)
    return by_inst


def pareto_front(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Non-dominated subset (minimize x, maximize y), sorted by x.

    Ties on x keep only the best y (sort visits it first), so a point
    dominated at equal cost never lands on the front.
    """
    front = []
    best_y = -1.0
    for x, y in sorted(points, key=lambda p: (p[0], -p[1])):
        if y > best_y:
            front.append((x, y))
            best_y = y
    return front


def plot_instance(ax, rows: list[dict]) -> None:
    lattice = [r for r in rows if r["beta"] != "counter"]
    pts = [(float(r["literal_rate"]), float(r["coverage"])) for r in lattice]
    complete = [r.get("complete") == "True" for r in lattice]

    # all lattice points: filled when complete, open otherwise
    for (x, y), comp, r in zip(pts, complete, lattice):
        ax.scatter([x], [y], s=42,
                   facecolors=BLUE if comp else "white",
                   edgecolors=BLUE, linewidths=1.4, zorder=3)
        ax.annotate(r["beta"].replace("|", ","), (x, y),
                    textcoords="offset points", xytext=(4, -9),
                    fontsize=6.5, color=MUTED, zorder=4)

    front = pareto_front(pts)
    if len(front) > 1:
        ax.plot([p[0] for p in front], [p[1] for p in front],
                color=BLUE, linewidth=2, drawstyle="steps-post",
                alpha=0.7, zorder=2)

    # error bars for sampled coverages (10-trial std)
    for (x, y), r in zip(pts, lattice):
        if r.get("std"):
            ax.errorbar([x], [y], yerr=[2 * float(r["std"])], fmt="none",
                        ecolor=BLUE, elinewidth=1, capsize=2, zorder=2)

    # Counter baseline: vertical line at rate 1.0 + its (1.0, 1.0) point
    ax.axvline(1.0, color=MUTED, linestyle="--", linewidth=1, zorder=1)
    ax.scatter([1.0], [1.0], marker="s", s=36, facecolors="white",
               edgecolors=MUTED, linewidths=1.4, zorder=3)

    # published anchors
    ctr = float(rows[0]["counter_literals"])
    for r in lattice:
        if r.get("published_literals") or r.get("published_coverage"):
            px = (float(r["published_literals"]) / ctr
                  if r.get("published_literals") else float(r["literal_rate"]))
            py = (float(r["published_coverage"])
                  if r.get("published_coverage") else float(r["coverage"]))
            ax.scatter([px], [py], marker="x", s=70, color=RED,
                       linewidths=2, zorder=5)

    r0 = rows[0]
    ax.set_title(f"[{r0['levels']};{r0['m']}]  At-Most-{r0['k']}/{r0['n']}"
                 f"  (k_top={r0['k_top']}, c_T={r0['c_T']}, c_F={r0['c_F']})",
                 fontsize=8.5, color=INK)
    ax.set_xscale("log")
    # narrow log ranges spray minor tick labels -- keep majors only
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(-0.05, 1.08)
    ax.grid(True, which="both", linewidth=0.3, alpha=0.35)
    ax.tick_params(labelsize=7, colors=INK)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", default="results/e1/e1_sweep.csv")
    ap.add_argument("--out", default="results/e1/e1_pareto.png")
    args = ap.parse_args()

    by_inst = load_rows(args.csv)
    n = len(by_inst)
    ncols = 3
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.3 * nrows))
    axes = [ax for row in (axes if nrows > 1 else [axes]) for ax in row]

    for ax, (label, rows) in zip(axes, by_inst.items()):
        plot_instance(ax, rows)
    for ax in axes[n:]:
        ax.axis("off")

    # shared axis labels + one legend on the figure
    fig.supxlabel("literal rate  (literals / sequential-Counter literals, log)",
                  fontsize=10, color=INK)
    fig.supylabel("coverage (overall)", fontsize=10, color=INK)
    handles = [
        plt.Line2D([], [], marker="o", color=BLUE, linestyle="none",
                   markerfacecolor=BLUE, label="lattice point, complete (exact)"),
        plt.Line2D([], [], marker="o", color=BLUE, linestyle="none",
                   markerfacecolor="white",
                   label="lattice point, incomplete / sampled"),
        plt.Line2D([], [], color=BLUE, linewidth=2, alpha=0.7,
                   label="Pareto front"),
        plt.Line2D([], [], marker="s", color=MUTED, linestyle="--",
                   markerfacecolor="white", label="Counter baseline (rate 1)"),
        plt.Line2D([], [], marker="x", color=RED, linestyle="none",
                   markersize=8, label="published anchor"),
    ]
    fig.legend(handles=handles, loc="lower right", fontsize=8, frameon=False,
               ncol=2, bbox_to_anchor=(0.99, 0.005))
    fig.suptitle("E1 — beta-lattice cost/coverage fronts of E(T, k_top, beta) "
                 "(pairwise sub-encoder)", fontsize=12, color=INK)
    fig.tight_layout(rect=(0.015, 0.03, 1, 0.97))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
