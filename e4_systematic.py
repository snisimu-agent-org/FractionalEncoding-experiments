"""E4 systematic sweep: the FULL admissible-shape space, not selected exemplars.

P6's first study: E1/E2 draw their conclusions from
nine hand-picked instances; a referee can ask whether the interior economics,
the threshold locations, and the dead-band picture are properties of the
family or of the selection. E4 answers by sweeping EVERY admissible tree
(spec §1 Def 1) within an exactness budget, every padding-free cardinality it
generates, and the full β⃗ lattice of each — same generator, same spec-default
pairwise sub-encoder, same profile-exact coverage as E1.

Tiers (all exact via `coverage_hw_by_profile`; no sampling anywhere). The
main tiers sweep every LIVE-DIAL shape — all edge ratios l_i ≥ 2. An l_i = 1
edge contributes no lattice axis (β_i ranges over {0}; β is zero-based), so such shapes add
rows but no dial content; tier T0 measures, on a paired sample, that they are
also solution-set-redundant (coverage identical to the contracted tree,
strictly more clauses), turning E1's session-12 exclusion into data.

- T0 "degenerate" : every l1-edge shape with n_g ≤ 12, paired with its
                    one-step contraction (leaf: [(...);(hd,wd);1] →
                    [...; h_d·w_d/h_{d−1}]; internal l_i = 1: drop level i+1)
                    when that contraction is admissible (recorded when not);
                    coverage compared pointwise across the shared lattice.
- T1 "all-k"      : every live-dial shape with n_g ≤ 16, native n = n_g,
                    every padding-free k = t·L (t = 1..h1·w1−1), full β⃗
                    lattice.
- T2 "half"       : every live-dial shape with 16 < n_g ≤ 24, native n, the
                    density-1/2 top bound t = round(h1·w1/2) only, full β⃗
                    lattice.
- T3 "padding"    : for every T1 (shape, t) with lattice interior and room to
                    pad, the SAME top bound realized at padded (k', n') =
                    (t·L − c, n_g − 2c) for c = 1, 2 (c < L keeps k_top) —
                    measuring how coverage and completeness move under §6
                    padding (E1's At-Most-6/12 rationale, measured
                    family-wide instead of asserted).

Shapes with w = 1 edges and unary-width tops are NOT excluded from the main
tiers (unlike E1's session-12 reductions): they are classified
(`shape_class` column) and swept, so "dead dial on a single-column edge" and
"unary top transparent" become measured results in e4_summary.py rather than
assumptions.

Native-n note: with n = n_g every k needs k ≡ 0 (mod L) (hw_alignment's
c_F = −c_T ≥ 0 forces c_T = 0), so "every padding-free k" IS the top-bound
range t = 1..h1w1−1; all other (k, n) are padding's territory (T3).

Usage:
    python e4_systematic.py --list            # show the enumerated space
    python e4_systematic.py --tier T1         # one tier -> results/e4/
    python e4_systematic.py                   # all tiers
    python e4_systematic.py --max-lattice 64  # skip huge lattices (recorded)
Output: results/e4/e4_systematic.csv, one row per (tier, shape, k, n, β⃗);
skipped work is itemized in results/e4/e4_skipped.csv (no silent caps).
Aggregate claims are computed by e4_summary.py from the CSV.
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from itertools import product
from math import prod

from amk.cnf import CountingCNF
from amk.encodings import (
    Tree,
    at_most_k_hw,
    at_most_k_sequential,
    hw_alignment,
    new_target_cnf,
)
from amk.metrics import coverage_hw_by_profile

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "results", "e4")

NG_T1 = 16          # exactness budget, all-k tier
NG_T2 = 24          # density-1/2 tier
D_MAX = 3           # deepest shape studied in the lineage is d=3 (deep-l2)
HW_MAX = 16         # h_i, w_i are never larger than the grid they must fit


# --------------------------------------------------------------------------
# Shape enumeration
# --------------------------------------------------------------------------
def enumerate_shapes(ng_max: int, d_max: int = D_MAX) -> list[Tree]:
    """All admissible trees with n_g ≤ ng_max, d ≤ d_max, in a stable order.

    Admissibility is exactly spec §1 Def 1 (h_i, w_i, m ≥ 1; divisibility
    h_{i+1}w_{i+1} ≡ 0 mod h_i on internal edges) — delegated to the Tree
    constructor so the enumerator can never drift from the generator. The
    only extra restriction is the budget n_g = h1·w1·∏l_i ≤ ng_max, which
    also bounds every h_i, w_i, m.
    """
    shapes: list[Tree] = []

    def extend(levels: tuple[tuple[int, int], ...]) -> None:
        # Try to close the tree here with every feasible leaf parameter m.
        base = prod(h * w for h, w in levels[:1])  # h1*w1
        # n_g = h1*w1 * prod l_i; compute the partial product of edge ratios.
        partial = 1
        for i in range(1, len(levels)):
            h_par = levels[i - 1][0]
            h_chi, w_chi = levels[i]
            partial *= (h_chi * w_chi) // h_par
        for m in range(1, ng_max + 1):
            if base * partial * m > ng_max:
                break
            shapes.append(Tree(levels, m))
        # Or grow another internal level (divisibility against current h).
        if len(levels) >= d_max:
            return
        h_par = levels[-1][0]
        for h in range(1, HW_MAX + 1):
            for w in range(1, HW_MAX + 1):
                if (h * w) % h_par != 0:
                    continue
                l_new = (h * w) // h_par
                if base * partial * l_new > ng_max:  # even m=1 won't fit
                    continue
                extend(levels + ((h, w),))

    for h1 in range(1, HW_MAX + 1):
        for w1 in range(1, HW_MAX + 1):
            if h1 * w1 > ng_max:
                continue
            extend(((h1, w1),))
    # Stable, human-scannable order: by n_g, depth, then spec string.
    shapes.sort(key=lambda t: (t.n_g, t.d, str(t.levels), t.m))
    return shapes


def shape_class(tree: Tree) -> str:
    """Classification flags ('' = the class E1 swept).

    - 'unary-top'  : w1 = 1 (E1 excluded as solution-set-transparent);
    - 'w1-edge'    : some later level has w_i = 1 (E1's "dead dial" class);
    - 'l1-edge'    : some edge ratio l_i = 1 (that β_i axis is a point);
    joined by '+' when several apply.
    """
    flags = []
    if tree.levels[0][1] == 1:
        flags.append("unary-top")
    if any(w == 1 for _, w in tree.levels[1:]):
        flags.append("w1-edge")
    if any(tree.l(i) == 1 for i in range(1, tree.d + 1)):
        flags.append("l1-edge")
    return "+".join(flags)


def lattice_size(tree: Tree) -> int:
    return prod(tree.l(i) for i in range(1, tree.d + 1))


# --------------------------------------------------------------------------
# Sweep
# --------------------------------------------------------------------------
def counter_literals(n: int, k: int) -> int:
    cnf, xs = new_target_cnf(n)
    at_most_k_sequential(cnf, xs, k)
    return cnf.n_literals


def beta_norm(tree: Tree, beta: tuple[int, ...]) -> str:
    """Normalized β̂ᵢ = βᵢ/(lᵢ−1) (spec §3), '|'-joined."""
    vals = []
    for i, b in enumerate(beta, start=1):
        l = tree.l(i)
        vals.append(1.0 if l == 1 else b / (l - 1))
    return "|".join(f"{v:.3f}" for v in vals)


FIELDS = [
    "tier", "shape", "levels", "m", "shape_class", "d", "l_vec", "N_vec",
    "n_g",
    "n", "k", "k_top", "c_T", "c_F", "density",
    "beta", "beta_norm", "vars", "aux", "clauses", "literals",
    "counter_literals", "literal_rate",
    "coverage", "covered", "total", "complete",
    "mc_coverage", "mc_covered", "mc_total",
    "n_profiles", "elapsed_s",
]

SKIP_FIELDS = ["tier", "shape", "n", "k", "reason", "detail"]


def shape_id(tree: Tree) -> str:
    return "[" + ",".join(f"{h}x{w}" for h, w in tree.levels) + f";{tree.m}]"


def sweep_point(tier, tree, n, k, beta, *, solver_name="glucose3"):
    """One (tier, shape, k, n, β⃗) row: counts + profile-exact coverage.

    Counts are the spec-default pairwise sub-encoder's, taken through
    `CountingCNF` (no materialization — wide-edge pairwise E6 reaches
    C(28,15) ≈ 37M clauses inside this sweep, far beyond memory). Coverage
    is solved on the counter sub-encoder's CNF, which has the same solution
    set over the targets (paper §4.3; equality of covered/total across
    sub-encoders is pinned in pytest).
    """
    t0 = time.perf_counter()
    k_top, c_t, c_f = hw_alignment(tree, n, k)
    cnf = CountingCNF()
    xs = [cnf.pool.new_target() for _ in range(n)]
    at_most_k_hw(cnf, xs, k, tree, list(beta))
    met = cnf.metrics()
    ctr = counter_literals(n, k)
    cov = coverage_hw_by_profile(tree, n, k, list(beta),
                                 sub_encoder="counter",
                                 solver_name=solver_name)
    mc = coverage_hw_by_profile(tree, n, k, list(beta), only_max_count=True,
                                sub_encoder="counter",
                                solver_name=solver_name)
    ls = [tree.l(i) for i in range(1, tree.d + 1)]
    return {
        "tier": tier, "shape": shape_id(tree),
        "levels": ";".join(f"{h}x{w}" for h, w in tree.levels), "m": tree.m,
        "shape_class": shape_class(tree), "d": tree.d,
        "l_vec": "|".join(map(str, ls)),
        "N_vec": "|".join(str(tree.N(i)) for i in range(1, tree.d + 1)),
        "n_g": tree.n_g,
        "n": n, "k": k, "k_top": k_top, "c_T": c_t, "c_F": c_f,
        "density": round(k / n, 4),
        "beta": "|".join(map(str, beta)), "beta_norm": beta_norm(tree, beta),
        **met,
        "counter_literals": ctr, "literal_rate": met["literals"] / ctr,
        "coverage": cov["coverage"], "covered": cov["covered"],
        "total": cov["total"], "complete": cov["complete"],
        "mc_coverage": mc["coverage"], "mc_covered": mc["covered"],
        "mc_total": mc["total"],
        "n_profiles": cov["n_profiles"],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def native_ks(tree: Tree) -> list[tuple[int, int]]:
    """Padding-free (k, k_top) pairs on n = n_g: k = t·L, t = 1..h1w1−1."""
    h1, w1 = tree.levels[0]
    return [(t * tree.L, t) for t in range(1, h1 * w1)]


def live_dial(tree: Tree) -> bool:
    """Every edge contributes a lattice axis (l_i ≥ 2)."""
    return all(tree.l(i) >= 2 for i in range(1, tree.d + 1))


def contract_once(tree: Tree) -> tuple[Tree, int] | None:
    """Contract the first CLEANLY contractible l_i = 1 edge; None otherwise.

    Returns (contracted tree, dropped 1-based axis index). Clean cases —
    the ones where the remaining edge ratios are unchanged, so the two β⃗
    lattices are identical up to deleting the dropped {1} axis:

    - leaf edge (m = 1, d ≥ 2): T' = [levels[:-1]; h_d·w_d/h_{d−1}]
      (the old l_{d−1} becomes the leaf parameter; axis d dropped);
    - internal edge i with w_{i+1} = 1 (so h_{i+1} = h_i): remove level
      i+1 (new l_i = old l_{i+1}; axis i dropped).

    An internal l_i = 1 edge with w_{i+1} > 1 (e.g. h_i = 4 feeding a
    (2,2) level) has no ratio-preserving one-step contraction; those pairs
    are recorded as unpaired by the T0 runner, not silently dropped.
    """
    for i in range(1, tree.d + 1):
        if tree.l(i) != 1:
            continue
        if i == tree.d:
            if tree.d == 1:
                return None  # [(h,w);1] has no inner tree to contract to
            h_d, w_d = tree.levels[-1]
            m2 = (h_d * w_d) // tree.levels[-2][0]
            return Tree(tree.levels[:-1], m2), i
        if tree.levels[i][1] == 1:  # w_{i+1} = 1: ratio-preserving removal
            return Tree(tree.levels[:i] + tree.levels[i + 1:], tree.m), i
        return None
    return None


def t1_points(shapes):
    for tree in shapes:
        if tree.n_g > NG_T1 or not live_dial(tree):
            continue
        for k, _t in native_ks(tree):
            yield tree, tree.n_g, k


def t2_points(shapes):
    for tree in shapes:
        if not NG_T1 < tree.n_g <= NG_T2 or not live_dial(tree):
            continue
        h1, w1 = tree.levels[0]
        if h1 * w1 < 2:  # no nontrivial native k exists (k = n at t = 1)
            continue
        t = max(1, min(h1 * w1 - 1, round(h1 * w1 / 2)))
        yield tree, tree.n_g, t * tree.L


def t3_points(shapes):
    """Padded companions of T1 points: same tree, same k_top, (k−c, n−2c).

    Padding by (c_T, c_F) = (c, c) moves k and n together and keeps k_top
    (guard c < L) — the E1 rationale's mechanism. Feasibility: c ≤ k−1
    (k' ≥ 1) and n' > k' (nontrivial).
    """
    for tree in shapes:
        if tree.n_g > NG_T1 or not live_dial(tree):
            continue
        if lattice_size(tree) <= 2:  # no interior to observe
            continue
        for k, _t in native_ks(tree):
            for c in (1, 2):
                if c >= tree.L:  # would lower k_top: not the E1 mechanism
                    continue
                k2, n2 = k - c, tree.n_g - 2 * c
                if k2 < 1 or n2 <= k2:
                    continue
                yield tree, n2, k2


def t0_pairs(shapes):
    """(degenerate shape, contraction-or-None) pairs with n_g ≤ 12."""
    for tree in shapes:
        if tree.n_g > 12 or live_dial(tree):
            continue
        yield tree, contract_once(tree)


T0_FIELDS = [
    "shape", "contracted", "dropped_axis", "n", "k", "beta", "beta_con",
    "coverage", "coverage_con", "coverage_equal",
    "literals", "literals_con", "extra_literals",
]


def run_t0(shapes, skipwriter, *, solver_name: str, verbose: bool):
    """Measure the l_i = 1 redundancy claim on every pairable n_g ≤ 12 shape.

    For each (degenerate, contracted) pair, each native k, and each point of
    the shared lattice: exact coverage of both, plus the literal overhead the
    degenerate level costs. Unpairable shapes are recorded in the skip CSV.
    """
    rows = []
    t_start = time.perf_counter()
    n_pairs = 0
    for tree, pair in t0_pairs(shapes):
        if pair is None:
            skipwriter.writerow({
                "tier": "T0", "shape": shape_id(tree), "n": tree.n_g,
                "k": "", "reason": "no-clean-contraction",
                "detail": "internal l=1 edge with w>1 child level (or d=1)"})
            continue
        con, axis = pair
        n_pairs += 1
        ls_con = [con.l(i) for i in range(1, con.d + 1)]
        for k, _t in native_ks(tree):
            for beta_con in product(*(range(l) for l in ls_con)):
                beta_deg = beta_con[:axis - 1] + (0,) + beta_con[axis - 1:]
                r_deg = sweep_point("T0", tree, tree.n_g, k, beta_deg,
                                    solver_name=solver_name)
                r_con = sweep_point("T0", con, con.n_g, k, beta_con,
                                    solver_name=solver_name)
                rows.append({
                    "shape": shape_id(tree), "contracted": shape_id(con),
                    "dropped_axis": axis, "n": tree.n_g, "k": k,
                    "beta": r_deg["beta"], "beta_con": r_con["beta"],
                    "coverage": r_deg["coverage"],
                    "coverage_con": r_con["coverage"],
                    "coverage_equal":
                        r_deg["covered"] == r_con["covered"]
                        and r_deg["total"] == r_con["total"],
                    "literals": r_deg["literals"],
                    "literals_con": r_con["literals"],
                    "extra_literals":
                        r_deg["literals"] - r_con["literals"],
                })
        if verbose:
            print(f"  [T0] {shape_id(tree)} ~ {shape_id(con)} done "
                  f"({time.perf_counter() - t_start:.0f}s elapsed)")
    return rows, {"rows": len(rows), "pairs": n_pairs,
                  "elapsed_s": round(time.perf_counter() - t_start, 1)}


def run(tier: str, shapes, points, writer, skipwriter, *, max_lattice: int,
        max_profiles: int, solver_name: str, verbose: bool) -> dict:
    done = skipped = 0
    t_start = time.perf_counter()
    for tree, n, k in points:
        lat = lattice_size(tree)
        if lat > max_lattice:
            skipwriter.writerow({
                "tier": tier, "shape": shape_id(tree), "n": n, "k": k,
                "reason": "lattice", "detail": f"{lat} > {max_lattice}"})
            skipped += 1
            continue
        # Profile-count estimate: prod(cap_b + 1) over leaf blocks, summed
        # over the swept count layers — cheap upper bound to keep runaway
        # shapes (many tiny blocks) out of the run, itemized when skipped.
        blk = tree.levels[-1][0] * tree.m
        n_blocks = -(-n // blk)
        est = prod([min(blk, n) + 1] * n_blocks)
        if est > max_profiles:
            skipwriter.writerow({
                "tier": tier, "shape": shape_id(tree), "n": n, "k": k,
                "reason": "profiles", "detail": f"~{est} > {max_profiles}"})
            skipped += 1
            continue
        ls = [tree.l(i) for i in range(1, tree.d + 1)]
        for beta in product(*(range(l) for l in ls)):
            row = sweep_point(tier, tree, n, k, beta,
                              solver_name=solver_name)
            writer.writerow(row)
            done += 1
        if verbose:
            print(f"  [{tier}] {shape_id(tree)} At-Most-{k}/{n} "
                  f"lattice={lat} done ({time.perf_counter() - t_start:.0f}s "
                  f"elapsed, {done} rows)")
    return {"rows": done, "skipped": skipped,
            "elapsed_s": round(time.perf_counter() - t_start, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tier", choices=["T0", "T1", "T2", "T3"],
                    action="append",
                    help="run only these tiers (default: all)")
    ap.add_argument("--list", action="store_true",
                    help="print the enumerated space and exit")
    ap.add_argument("--max-lattice", type=int, default=128,
                    help="skip (recorded) lattices larger than this")
    ap.add_argument("--max-profiles", type=int, default=200_000,
                    help="skip (recorded) points whose profile-count "
                         "estimate exceeds this")
    ap.add_argument("--solver", default="glucose3")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    shapes = enumerate_shapes(NG_T2)
    if args.list:
        t0 = list(t0_pairs(shapes))
        t1 = list(t1_points(shapes))
        t2 = list(t2_points(shapes))
        t3 = list(t3_points(shapes))
        n1 = len({shape_id(t) for t, _, _ in t1})
        n2 = len({shape_id(t) for t, _, _ in t2})
        print(f"admissible shapes ≤{NG_T2}: {len(shapes)}; live-dial: "
              f"{sum(1 for t in shapes if live_dial(t))} "
              f"(T1 uses {n1} with n_g ≤ {NG_T1}, T2 uses {n2})")
        print(f"T0: {len(t0)} degenerate shapes "
              f"({sum(1 for _, p in t0 if p is not None)} pairable)")
        for label, pts in (("T1", t1), ("T2", t2), ("T3", t3)):
            lat_rows = sum(lattice_size(t) for t, _, _ in pts)
            print(f"{label}: {len(pts)} (shape,k,n) points, "
                  f"{lat_rows} lattice rows")
        return

    tiers = args.tier or ["T0", "T1", "T2", "T3"]
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "e4_systematic.csv")
    skf = os.path.join(RESULTS_DIR, "e4_skipped.csv")
    t0f = os.path.join(RESULTS_DIR, "e4_t0_pairs.csv")
    append = args.tier is not None and os.path.exists(out)
    mode = "a" if append else "w"
    with open(out, mode, newline="") as f, \
            open(skf, mode, newline="") as g:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        sw = csv.DictWriter(g, fieldnames=SKIP_FIELDS)
        if not append:
            w.writeheader()
            sw.writeheader()
        totals = {}
        for tier in tiers:
            if tier == "T0":
                t0_rows, totals["T0"] = run_t0(
                    shapes, sw, solver_name=args.solver,
                    verbose=not args.quiet)
                with open(t0f, "w", newline="") as h:
                    tw = csv.DictWriter(h, fieldnames=T0_FIELDS)
                    tw.writeheader()
                    tw.writerows(t0_rows)
                continue
            pts = {"T1": t1_points, "T2": t2_points, "T3": t3_points}[tier](
                shapes)
            totals[tier] = run(tier, shapes, pts, w, sw,
                               max_lattice=args.max_lattice,
                               max_profiles=args.max_profiles,
                               solver_name=args.solver,
                               verbose=not args.quiet)
    print("\n== E4 done ==")
    for tier, s in totals.items():
        extra = f", {s['skipped']} skipped" if "skipped" in s else ""
        print(f"{tier}: {s['rows']} rows{extra}, {s['elapsed_s']}s")
    print(f"-> {out}\n-> {skf}\n-> {t0f}")


if __name__ == "__main__":
    main()
