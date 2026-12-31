"""E4 aggregation: turn the systematic sweep into the paper-facing claims.

Reads results/e4/e4_systematic.csv (+ e4_t0_pairs.csv) and produces

- results/e4/e4_lattices.csv — one row per (tier, shape, k, n) lattice with
  the per-lattice aggregates the paper quotes: cheapest complete point and
  its cost relative to the full-range corner, the best coverage bargains at
  25% / 50% of the full-range literals, first-complete location vs the
  half-range bound, dead-band violation counts;
- results/e4/e4_claims.csv — the family-wide claim table (one row per
  claim, with the counts that support or refute it);
- a printed digest of the same.

Claims computed (labels used in the paper's systematic paragraph):

C1 dead-band necessity: no complete point has 2β_i ≤ l_i − 2 on an edge with
   N_i ≥ 2 siblings. Split: C1a on padding-free instances (c_T = 0 — the
   proof's setting; expect 0) vs C1b under k-alignment padding (c_T > 0,
   where true-fixed dummies can complete the encoding below the band —
   the sweep's counterexamples live here). N_i = 1 edges counted apart.
C2 dead-band insufficiency: points with 2β_i ≥ l_i − 1 everywhere that are
   still incomplete (count, and per-lattice presence).
C3 interior completeness: lattices whose cheapest complete point is
   strictly cheaper than the full-range corner β⃗ = l⃗−1⃗ (count + savings
   distribution: max, median of lit(full)/lit(cheapest complete)). Computed
   twice: on the spec-default pairwise counts (comparable with E1, but the
   tail is inflated by the pairwise-E6 blowup at wide full-range corners)
   and on hybrid counts (recomputed here via CountingCNF — the E5 lever,
   artifact-free economics). Suffix -hybrid marks the latter.
C4 interior bargains: lattices offering ≥ 50% / ≥ 80% coverage at ≤ 25%
   (resp. ≤ 50%) of the full-range literals (same two cost bases).
C5 dead dial on N_i = 1 edges: coverage is invariant along a β_i axis
   whose edge has a single child block (violations counted) — the
   session-12 exclusion, measured.
C6 threshold interiority (d = 1 chains): first-complete β strictly between
   ⌈(l−1)/2⌉ and l−1 (the dead-band "if" counterexample class), counted.
C9 where the cheapest complete point sits (hybrid base): full-range
   corner, strictly interior point, mixed corner, or the all-zeros corner.
   The dial is inert on every edge with a single child (N_i = 1; C5), so
   a lattice with such an edge has a complete point cheaper than the
   full-range corner as soon as it has a complete point at all, and counts
   toward C3 trivially. C9 therefore also restates C3/C4 on the lattices
   whose edges all have N_i ≥ 2 (equivalently w_1 ≥ 2), and counts the
   lattices in which a strictly interior complete point is cheaper than
   the full-range corner.
C7 padding response (T3 vs T1): lattice points whose completeness verdict
   changes between the native (k, n_g) and its padded (k−c, n_g−2c)
   companions at the same k_top (counted; coverage deltas summarized).
C8 degenerate redundancy (T0): l_i = 1 shapes vs their contraction —
   coverage-equality violations and the literal overhead distribution.

Usage: python e4_summary.py   (after e4_systematic.py has produced the CSVs)
"""
from __future__ import annotations

import csv
import os
from collections import Counter, defaultdict
from itertools import product
from statistics import median

from amk.cnf import CountingCNF
from amk.encodings import Tree, at_most_k_hw

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "results", "e4")

LATTICE_FIELDS = [
    "tier", "shape", "shape_class", "d", "l_vec", "N_vec", "n", "k",
    "k_top", "density", "lattice_points",
    "full_literals", "full_coverage",
    "n_complete", "cheapest_complete_literals", "cheapest_complete_frac",
    "savings_x",
    "best_cov_at_25pct", "best_cov_at_50pct",
    "full_literals_hybrid", "cheapest_complete_literals_hybrid",
    "cheapest_complete_frac_hybrid",
    "best_cov_at_25pct_hybrid", "best_cov_at_50pct_hybrid",
    "deadband_necessity_viol", "deadband_insuff_points",
    "first_complete_beta", "first_complete_interior",
    "all_edges_multi_child", "cheapest_complete_class_hybrid",
]

CLAIM_FIELDS = ["claim", "universe", "count", "of", "detail"]


def _f(x):
    return float(x) if x not in ("", None) else None


def load_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def parse_vec(s):
    return [int(v) for v in s.split("|")] if s else []


def deadband_ok(beta, ls):
    """2β_i ≥ l_i − 1 on every edge (no dead band; β zero-based)."""
    return all(2 * b >= l - 1 for b, l in zip(beta, ls))


def hybrid_literals(levels_s, m, n, k):
    """literals under the hybrid sub-encoder for every β⃗ of the lattice."""
    levels = tuple(tuple(map(int, hw.split("x")))
                   for hw in levels_s.split(";"))
    tree = Tree(levels, int(m))
    ls = [tree.l(i) for i in range(1, tree.d + 1)]
    out = {}
    for beta in product(*(range(l) for l in ls)):
        cnf = CountingCNF()
        xs = [cnf.pool.new_target() for _ in range(int(n))]
        at_most_k_hw(cnf, xs, int(k), tree, list(beta),
                     sub_encoder="hybrid")
        out[beta] = cnf.n_literals
    return out


def point_class(beta, ls):
    """interior (some 0 < β_i < l_i − 1), else full / all-zeros / mixed corner."""
    if any(0 < b < l - 1 for b, l in zip(beta, ls)):
        return "interior"
    if tuple(beta) == tuple(l - 1 for l in ls):
        return "full-corner"
    if all(b == 0 for b in beta):
        return "all-zeros"
    return "mixed-corner"


def summarize(rows):
    lattices = defaultdict(list)
    for r in rows:
        if r["tier"] not in ("T1", "T2", "T3"):
            continue
        lattices[(r["tier"], r["shape"], r["n"], r["k"])].append(r)

    lat_rows = []
    # claim accumulators
    c1_viol = c1_viol_pad = c1_viol_n1 = 0
    c1_universe = c1_universe_pad = 0
    c2_points = c2_universe = 0
    c3_cheaper = c3h_cheaper = 0
    c3_savings = []
    c3h_savings = []
    c4_50at25 = c4_80at50 = 0
    c4h_50at25 = c4h_80at50 = 0
    c5_viol = c5_axes = 0
    c6_interior = c6_chains = 0
    c9_class = Counter()
    c9_class_multi = Counter()
    n_multi = 0                      # lattices with every N_i >= 2
    c3h_multi = 0
    c3h_multi_savings = []
    c4_multi = Counter()
    n_with_interior = n_with_interior_multi = 0
    c9_interior_cheaper = c9_interior_cheaper_multi = 0

    for (tier, shape, n, k), pts in sorted(lattices.items()):
        ls = parse_vec(pts[0]["l_vec"])
        ns = parse_vec(pts[0]["N_vec"])
        by_beta = {tuple(parse_vec(p["beta"])): p for p in pts}
        full = by_beta.get(tuple(l - 1 for l in ls))
        if full is None:  # partial lattice (skipped rows) — leave out
            continue
        full_lit = int(full["literals"])
        complete_pts = [p for p in pts if p["complete"] == "True"]

        # C1/C2 within this lattice
        nec_viol = 0
        insuff = 0
        for p in pts:
            beta = parse_vec(p["beta"])
            ok = deadband_ok(beta, ls)
            live_viol_edges = [
                i for i, (b, l) in enumerate(zip(beta, ls))
                if 2 * b <= l - 2 and ns[i] >= 2
            ]
            padded = int(p["c_T"]) > 0
            if p["complete"] == "True" and not ok:
                if live_viol_edges:
                    nec_viol += 1
                    if padded:
                        c1_viol_pad += 1
                    else:
                        c1_viol += 1
                else:
                    c1_viol_n1 += 1
            if p["complete"] != "True" and ok:
                insuff += 1
                c2_points += 1
            c2_universe += ok
        n_pad = sum(1 for p in complete_pts if int(p["c_T"]) > 0)
        c1_universe += len(complete_pts) - n_pad
        c1_universe_pad += n_pad

        # C3/C4 economics — pairwise (spec-default, as measured) ...
        cheapest = (min(complete_pts, key=lambda p: int(p["literals"]))
                    if complete_pts else None)
        cheapest_lit = int(cheapest["literals"]) if cheapest else None
        frac = cheapest_lit / full_lit if cheapest else None
        savings = full_lit / cheapest_lit if cheapest else None
        if cheapest and cheapest_lit < full_lit:
            c3_cheaper += 1
            c3_savings.append(savings)
        best25 = max((float(p["coverage"]) for p in pts
                      if int(p["literals"]) <= 0.25 * full_lit), default=None)
        best50 = max((float(p["coverage"]) for p in pts
                      if int(p["literals"]) <= 0.50 * full_lit), default=None)
        if best25 is not None and best25 >= 0.5:
            c4_50at25 += 1
        if best50 is not None and best50 >= 0.8:
            c4_80at50 += 1

        # ... and hybrid (recomputed counts; artifact-free cost base)
        hyb = hybrid_literals(pts[0]["levels"], pts[0]["m"], n, k)
        hfull = hyb[tuple(l - 1 for l in ls)]
        hcheap = (min(hyb[tuple(parse_vec(p["beta"]))]
                      for p in complete_pts) if complete_pts else None)
        hfrac = hcheap / hfull if hcheap else None
        if hcheap and hcheap < hfull:
            c3h_cheaper += 1
            c3h_savings.append(hfull / hcheap)
        hbest25 = max((float(p["coverage"]) for p in pts
                       if hyb[tuple(parse_vec(p["beta"]))]
                       <= 0.25 * hfull), default=None)
        hbest50 = max((float(p["coverage"]) for p in pts
                       if hyb[tuple(parse_vec(p["beta"]))]
                       <= 0.50 * hfull), default=None)
        if hbest25 is not None and hbest25 >= 0.5:
            c4h_50at25 += 1
        if hbest50 is not None and hbest50 >= 0.8:
            c4h_80at50 += 1

        # C9 location of the cheapest complete point (hybrid base), and
        # C3/C4 restated on lattices whose edges all have N_i >= 2
        multi = min(ns) >= 2
        hcheap_beta = (min((tuple(parse_vec(p["beta"]))
                            for p in complete_pts),
                           key=lambda b: (hyb[b], b))
                       if complete_pts else None)
        hclass = point_class(hcheap_beta, ls) if hcheap_beta else ""
        has_interior = any(l > 2 for l in ls)
        interior_cheaper = any(
            point_class(parse_vec(p["beta"]), ls) == "interior"
            and hyb[tuple(parse_vec(p["beta"]))] < hfull
            for p in complete_pts)
        c9_class[hclass] += 1
        n_with_interior += has_interior
        c9_interior_cheaper += interior_cheaper
        if multi:
            n_multi += 1
            c9_class_multi[hclass] += 1
            n_with_interior_multi += has_interior
            c9_interior_cheaper_multi += interior_cheaper
            if hcheap and hcheap < hfull:
                c3h_multi += 1
                c3h_multi_savings.append(hfull / hcheap)
            c4_multi["50at25"] += best25 is not None and best25 >= 0.5
            c4_multi["80at50"] += best50 is not None and best50 >= 0.8
            c4_multi["h50at25"] += hbest25 is not None and hbest25 >= 0.5
            c4_multi["h80at50"] += hbest50 is not None and hbest50 >= 0.8

        # C5 dead-dial: coverage invariant along N_i = 1 axes
        for i, N in enumerate(ns):
            if N != 1 or ls[i] < 2:
                continue
            groups = defaultdict(set)
            for p in pts:
                beta = tuple(parse_vec(p["beta"]))
                rest = beta[:i] + beta[i + 1:]
                groups[rest].add(p["covered"])
            for rest, covs in groups.items():
                c5_axes += 1
                if len(covs) > 1:
                    c5_viol += 1

        # C6 first-complete (chains: d = 1)
        first_beta = ""
        first_interior = ""
        if len(ls) == 1:
            c6_chains += 1
            l = ls[0]
            chain = sorted(pts, key=lambda p: parse_vec(p["beta"])[0])
            fc = next((parse_vec(p["beta"])[0] for p in chain
                       if p["complete"] == "True"), None)
            if fc is not None:
                first_beta = str(fc)
                half = l // 2  # ceil((l-1)/2), the dead-band threshold
                inside = half < fc < l - 1
                first_interior = str(inside)
                if inside:
                    c6_interior += 1
        elif complete_pts:
            first_beta = min(
                (parse_vec(p["beta"]) for p in complete_pts),
                key=lambda b: (sum(b), b))
            first_beta = "|".join(map(str, first_beta))

        lat_rows.append({
            "tier": tier, "shape": shape,
            "shape_class": pts[0]["shape_class"], "d": pts[0]["d"],
            "l_vec": pts[0]["l_vec"], "N_vec": pts[0]["N_vec"],
            "n": n, "k": k, "k_top": pts[0]["k_top"],
            "density": pts[0]["density"], "lattice_points": len(pts),
            "full_literals": full_lit, "full_coverage": full["coverage"],
            "n_complete": len(complete_pts),
            "cheapest_complete_literals": cheapest_lit or "",
            # fractions are written to 6 significant digits, not 4 decimals:
            # on the pairwise base the full corner reaches 1e13 literals and a
            # 4-decimal fraction printed as 0.0 (review 2026-10-03, B8)
            "cheapest_complete_frac":
                f"{frac:.6g}" if frac is not None else "",
            "savings_x": round(savings, 3) if savings is not None else "",
            "best_cov_at_25pct":
                round(best25, 4) if best25 is not None else "",
            "best_cov_at_50pct":
                round(best50, 4) if best50 is not None else "",
            "full_literals_hybrid": hfull,
            "cheapest_complete_literals_hybrid": hcheap or "",
            "cheapest_complete_frac_hybrid":
                f"{hfrac:.6g}" if hfrac is not None else "",
            "best_cov_at_25pct_hybrid":
                round(hbest25, 4) if hbest25 is not None else "",
            "best_cov_at_50pct_hybrid":
                round(hbest50, 4) if hbest50 is not None else "",
            "deadband_necessity_viol": nec_viol,
            "deadband_insuff_points": insuff,
            "first_complete_beta": first_beta,
            "first_complete_interior": first_interior,
            "all_edges_multi_child": multi,
            "cheapest_complete_class_hybrid": hclass,
        })

    n_lat = len(lat_rows)
    claims = [
        {"claim": "C1a-deadband-necessity-violations-native",
         "universe": "complete points with c_T = 0", "count": c1_viol,
         "of": c1_universe,
         "detail": f"violations on N_i=1-only edges: {c1_viol_n1} "
                   "(counted separately; see C5)"},
        {"claim": "C1b-deadband-necessity-violations-padded",
         "universe": "complete points with c_T > 0", "count": c1_viol_pad,
         "of": c1_universe_pad,
         "detail": "true-fixed dummies can complete below the band"},
        {"claim": "C2-deadband-insufficient-points",
         "universe": "points satisfying 2b_i>=l_i-1 everywhere",
         "count": c2_points, "of": c2_universe,
         "detail": "incomplete despite the dead-band condition"},
        {"claim": "C3-lattices-with-cheaper-complete-interior",
         "universe": "lattices (T1+T2+T3)", "count": c3_cheaper, "of": n_lat,
         "detail": (f"savings x: max {max(c3_savings):.2f}, "
                    f"median {median(c3_savings):.2f}"
                    if c3_savings else "none")},
        {"claim": "C3-hybrid-lattices-with-cheaper-complete-interior",
         "universe": "lattices (hybrid cost base)", "count": c3h_cheaper,
         "of": n_lat,
         "detail": (f"savings x: max {max(c3h_savings):.2f}, "
                    f"median {median(c3h_savings):.2f}"
                    if c3h_savings else "none")},
        {"claim": "C4-lattices-cov50-at-25pct-literals",
         "universe": "lattices", "count": c4_50at25, "of": n_lat,
         "detail": f"hybrid cost base: {c4h_50at25}"},
        {"claim": "C4-lattices-cov80-at-50pct-literals",
         "universe": "lattices", "count": c4_80at50, "of": n_lat,
         "detail": f"hybrid cost base: {c4h_80at50}"},
        {"claim": "C5-dead-dial-coverage-varies-on-N1-axis",
         "universe": "held-rest chains along N_i=1 axes",
         "count": c5_viol, "of": c5_axes,
         "detail": "session-12 'dial buys nothing' exclusion, measured"},
        {"claim": "C6-first-complete-strictly-interior(d=1)",
         "universe": "d=1 chains", "count": c6_interior, "of": c6_chains,
         "detail": "first-complete beta with ceil((l-1)/2) < beta < l-1"},
    ]
    for cls in ("full-corner", "interior", "mixed-corner", "all-zeros"):
        claims.append(
            {"claim": f"C9-hybrid-cheapest-complete-at-{cls}",
             "universe": "lattices (hybrid cost base)",
             "count": c9_class[cls], "of": n_lat,
             "detail": f"lattices with every N_i>=2: "
                       f"{c9_class_multi[cls]} of {n_multi}"})
    claims += [
        {"claim": "C9-hybrid-cheaper-complete-point(every N_i>=2)",
         "universe": "lattices with every N_i>=2 (hybrid cost base)",
         "count": c3h_multi, "of": n_multi,
         "detail": (f"savings x: max {max(c3h_multi_savings):.2f}, "
                    f"median {median(c3h_multi_savings):.2f}"
                    if c3h_multi_savings else "none")},
        {"claim": "C9-hybrid-interior-complete-cheaper-than-full",
         "universe": "lattices with some l_i>2 (hybrid cost base)",
         "count": c9_interior_cheaper, "of": n_with_interior,
         "detail": f"lattices with every N_i>=2: "
                   f"{c9_interior_cheaper_multi} of {n_with_interior_multi}"},
        {"claim": "C9-cov50-at-25pct-literals(every N_i>=2)",
         "universe": "lattices with every N_i>=2",
         "count": c4_multi["50at25"], "of": n_multi,
         "detail": f"hybrid cost base: {c4_multi['h50at25']}"},
        {"claim": "C9-cov80-at-50pct-literals(every N_i>=2)",
         "universe": "lattices with every N_i>=2",
         "count": c4_multi["80at50"], "of": n_multi,
         "detail": f"hybrid cost base: {c4_multi['h80at50']}"},
    ]
    return lat_rows, claims


def summarize_t3(lat_rows):
    """C7: completeness/coverage response to padding at fixed k_top.

    The count is the number of padded lattices whose number of complete
    points differs from the unpadded companion's, split into gains and
    losses in the detail (the statistic the paper quotes; review
    2026-10-03, B13). Cost-position changes are not counted: a padded
    lattice has a different full corner, so its fractions are not
    comparable with the companion's.
    """
    native = {}
    for r in lat_rows:
        if r["tier"] == "T1":
            native[(r["shape"], r["k_top"])] = r
    gains = losses = unchanged = total = 0
    deltas = []
    for r in lat_rows:
        if r["tier"] != "T3":
            continue
        nat = native.get((r["shape"], r["k_top"]))
        if nat is None:
            continue
        total += 1
        if r["n_complete"] > nat["n_complete"]:
            gains += 1
        elif r["n_complete"] < nat["n_complete"]:
            losses += 1
        else:
            unchanged += 1
        if r["full_coverage"] and nat["full_coverage"]:
            deltas.append(abs(float(r["full_coverage"])
                              - float(nat["full_coverage"])))
    return {"claim": "C7-padding-changes-lattice-verdicts",
            "universe": "T3 lattices with a native T1 companion",
            "count": gains + losses, "of": total,
            "detail": (f"n_complete: {gains} gains, {losses} losses, "
                       f"{unchanged} unchanged"
                       + (f"; max |dcov(full)|={max(deltas):.4f}"
                          if deltas else ""))}


def summarize_t0(path):
    if not os.path.exists(path):
        return None
    rows = load_rows(path)
    viol = sum(1 for r in rows if r["coverage_equal"] != "True")
    extras = [int(r["extra_literals"]) for r in rows]
    return {"claim": "C8-degenerate-contraction-coverage-mismatch",
            "universe": "paired (shape,k,beta) points", "count": viol,
            "of": len(rows),
            "detail": (f"extra literals: min {min(extras)}, "
                       f"median {median(extras):.0f}, max {max(extras)}"
                       if extras else "")}


def main() -> None:
    rows = load_rows(os.path.join(RESULTS_DIR, "e4_systematic.csv"))
    lat_rows, claims = summarize(rows)
    c7 = summarize_t3(lat_rows)
    claims.append(c7)
    c8 = summarize_t0(os.path.join(RESULTS_DIR, "e4_t0_pairs.csv"))
    if c8:
        claims.append(c8)

    with open(os.path.join(RESULTS_DIR, "e4_lattices.csv"), "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=LATTICE_FIELDS)
        w.writeheader()
        w.writerows(lat_rows)
    with open(os.path.join(RESULTS_DIR, "e4_claims.csv"), "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=CLAIM_FIELDS)
        w.writeheader()
        w.writerows(claims)

    print(f"lattices: {len(lat_rows)}")
    for c in claims:
        print(f"  {c['claim']}: {c['count']}/{c['of']}"
              + (f"  [{c['detail']}]" if c["detail"] else ""))


if __name__ == "__main__":
    main()
