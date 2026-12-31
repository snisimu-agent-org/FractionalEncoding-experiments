"""E2 plot: per-instance opening-order path polylines in the Pareto plane.

Reads results/e2/e2_paths.csv (produced by e2_paths.py) and renders one
small-multiples figure, one panel per instance:

- x: literal rate = literals / literals(sequential Counter for the same
  (k, n)), log scale (as in e1_plot.py);
- y: coverage (exact for exhaustive instances, the FPC x
  10-trial mean for sampled ones);
- lines: one polyline per path (root-first / leaf-first / uniform /
  greedy), each stepping 0⃗ -> l⃗−1⃗ through its β⃗ chain; a path visually
  dominates where its polyline runs above the others;
- marks: dots at path steps (β⃗ labels), Counter baseline at rate 1.

Usage:
    python e2_plot.py [--csv results/e2/e2_paths.csv] [--out results/e2/e2_paths.png]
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

INK = "#333333"
MUTED = "#777777"
# dataviz categorical palette (light mode): one hue per path
PATH_STYLE = {
    "root-first": ("#e34948", "o", "-"),    # red
    "leaf-first": ("#2a78d6", "s", "-"),    # blue
    "uniform":    ("#39a441", "D", "--"),   # green
    "greedy":     ("#8a63c9", "^", ":"),    # purple
}


def load_rows(path: str) -> dict[str, list[dict]]:
    by_inst: dict[str, list[dict]] = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            by_inst[row["instance"]].append(row)
    return by_inst


def plot_instance(ax, rows: list[dict]) -> None:
    by_path: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_path[r["path"]].append(r)
    labelled: set[str] = set()
    for pname, prow in by_path.items():
        color, marker, ls = PATH_STYLE[pname]
        prow.sort(key=lambda r: int(r["step"]))
        xs = [float(r["literal_rate"]) for r in prow]
        ys = [float(r["coverage"]) for r in prow]
        ax.plot(xs, ys, color=color, marker=marker, markersize=4.5,
                linestyle=ls, linewidth=1.6, alpha=0.85, zorder=3,
                markerfacecolor="white", markeredgecolor=color)
        for r, x, y in zip(prow, xs, ys):
            if r["beta"] not in labelled:  # label each lattice point once
                labelled.add(r["beta"])
                ax.annotate(r["beta"].replace("|", ","), (x, y),
                            textcoords="offset points", xytext=(4, -9),
                            fontsize=6.5, color=MUTED, zorder=4)
        for r, x, y in zip(prow, xs, ys):
            if r.get("std"):
                ax.errorbar([x], [y], yerr=[2 * float(r["std"])], fmt="none",
                            ecolor=color, elinewidth=0.9, capsize=2, zorder=2)

    ax.axvline(1.0, color=MUTED, linestyle="--", linewidth=1, zorder=1)
    r0 = rows[0]
    ax.set_title(f"[{r0['levels']};{r0['m']}]  At-Most-{r0['k']}/{r0['n']}"
                 f"  (l=({r0['l_vec'].replace('|', ',')}), k_top={r0['k_top']})",
                 fontsize=8.5, color=INK)
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(-0.05, 1.08)
    ax.grid(True, which="both", linewidth=0.3, alpha=0.35)
    ax.tick_params(labelsize=7, colors=INK)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", default="results/e2/e2_paths.csv")
    ap.add_argument("--out", default="results/e2/e2_paths.png")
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

    fig.supxlabel("literal rate  (literals / sequential-Counter literals, log)",
                  fontsize=10, color=INK)
    fig.supylabel("coverage (overall)", fontsize=10, color=INK)
    handles = [
        plt.Line2D([], [], color=c, marker=m, linestyle=ls,
                   markerfacecolor="white", label=p)
        for p, (c, m, ls) in PATH_STYLE.items()
    ] + [plt.Line2D([], [], color=MUTED, linestyle="--",
                    label="Counter baseline (rate 1)")]
    fig.legend(handles=handles, loc="lower right", fontsize=8, frameon=False,
               ncol=3, bbox_to_anchor=(0.99, 0.005))
    fig.suptitle("E2 — opening-order paths 0⃗ → l⃗−1⃗ through the beta lattice "
                 "(cost-normalized comparison)", fontsize=12, color=INK)
    fig.tight_layout(rect=(0.015, 0.03, 1, 0.97))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
