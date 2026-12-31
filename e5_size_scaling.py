"""E5 size scaling: the family's clause/literal growth at large n, measured.

P6's second study. The paper currently reports
small-n literal rates > 1 and CITES the asymptotic size advantage
([Yonekura2023]'s O(K log K)); E5 makes the scaling OUR OWN measurement, on
exactly the regime where the lineage's public negative runtime result lives
(At-Most-16/32 through At-Most-256/512, [NojiriA14]) and beyond. Size only —
no coverage (exponential), no runtime (out of the paper's scope).

What is measured, per (shape, n, k) and per β⃗ point:

- the generator's counts under the three registered sub-encoders —
  spec-default "pairwise" (taken through `CountingCNF`: wide/deep pairwise
  E6 cannot be materialized, but it can be counted exactly), "counter"
  (everything through the guarded sequential counter), and "hybrid"
  (E4 grids pairwise — their blocks are constant-size here — with only the
  unconditional wide constraints E6/E7 swapped to the counter: exactly the
  "cheap exact sub-encoders for E6" lever the paper names in §6.2(c));
- an E6-only cost split (the encoding built with β⃗ = 0⃗ has no E6/tuning
  at all, so E6+tuning cost = full-point count − skeleton count at the same
  β-independent skeleton... measured directly by differencing β⃗ points);
- baselines: our sequential counter [Sinz2005], and PySAT's independent
  implementations (CardEnc seqcounter + totalizer [Bailleux2003]) as an
  external cross-check, materialized where feasible (n ≤ CARD_ENC_MAX).

Instance family: the lineage's native deep all-2 trees
T_d = [(2,2)×d; 2] (n_g = 2^{d+2}), the shapes of [Nishimura2023]'s cascade,
[Yonekura2023]'s 2/4-base and the deep all-2 model — swept d = 1..9
(n = 8..2048) at top densities k_top ∈ {1, 2, 3} (k = k_top·2^d, densities
1/4, 1/2, 3/4). β⃗ points per instance: the two corners (0⃗ approximate,
1⃗ = l⃗−1⃗ fractional; β zero-based) and the two canonical half-open interiors (root-open:
β = 1 on the shallower half of the edges; leaf-open: on the deeper half).

Usage:
    python e5_size_scaling.py            # -> results/e5/e5_size.csv
    python e5_size_scaling.py --d-max 7  # smaller sweep
"""
from __future__ import annotations

import argparse
import csv
import os
import time

from amk.cnf import CountingCNF
from amk.encodings import Tree, at_most_k_hw, at_most_k_sequential

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "results", "e5")
D_MAX = 9            # n = 4*2^d: d=9 -> 2048
CARD_ENC_MAX = 1024  # materialization cap for the PySAT baselines

FIELDS = [
    "shape", "d", "n", "k", "k_top", "density",
    "encoding", "beta_label", "beta", "sub_encoder",
    "vars", "aux", "clauses", "literals",
    "rate_vs_seq_literals", "elapsed_s",
]


def deep2_tree(d: int) -> Tree:
    """T_d = [(2,2),...,(2,2); 2] with d internal levels: n_g = 2^(d+2)."""
    return Tree(tuple((2, 2) for _ in range(d)), 2)


def beta_points(d: int) -> list[tuple[str, tuple[int, ...]]]:
    pts = [("approximate", tuple(0 for _ in range(d))),
           ("fractional", tuple(1 for _ in range(d)))]
    if d >= 2:
        half = d // 2
        pts.insert(1, ("interior-root",
                       tuple(1 if i < half else 0 for i in range(d))))
        pts.insert(2, ("interior-leaf",
                       tuple(1 if i >= d - half else 0 for i in range(d))))
    return pts


def count_family(tree: Tree, n: int, k: int, beta, sub_encoder: str) -> dict:
    cnf = CountingCNF()
    xs = [cnf.pool.new_target() for _ in range(n)]
    at_most_k_hw(cnf, xs, k, tree, list(beta), sub_encoder=sub_encoder)
    return cnf.metrics()


def count_sequential(n: int, k: int) -> dict:
    cnf = CountingCNF()
    xs = [cnf.pool.new_target() for _ in range(n)]
    at_most_k_sequential(cnf, xs, k)
    return cnf.metrics()


def count_cardenc(n: int, k: int, enc_name: str) -> dict | None:
    """PySAT CardEnc baseline (independent implementation), materialized."""
    from pysat.card import CardEnc, EncType

    enc = {"seqcounter": EncType.seqcounter,
           "totalizer": EncType.totalizer}[enc_name]
    c = CardEnc.atmost(lits=list(range(1, n + 1)), bound=k, encoding=enc)
    n_vars = max((max(map(abs, cl)) for cl in c.clauses), default=n)
    return {
        "vars": n_vars, "aux": n_vars - n,
        "clauses": len(c.clauses),
        "literals": sum(len(cl) for cl in c.clauses),
    }


def rows_for(d: int, k_top: int) -> list[dict]:
    tree = deep2_tree(d)
    n = tree.n_g
    k = k_top * tree.L
    if k >= n:
        return []
    seq = count_sequential(n, k)
    common = {"shape": f"[(2x2)^{d};2]", "d": d, "n": n, "k": k,
              "k_top": k_top, "density": round(k / n, 4)}
    rows = []

    def emit(encoding, beta_label, beta, sub, met, t0):
        rows.append({
            **common, "encoding": encoding, "beta_label": beta_label,
            "beta": "|".join(map(str, beta)) if beta else "",
            "sub_encoder": sub, **met,
            "rate_vs_seq_literals":
                round(met["literals"] / seq["literals"], 4),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        })

    for label, beta in beta_points(d):
        for sub in ("pairwise", "counter", "hybrid"):
            t0 = time.perf_counter()
            met = count_family(tree, n, k, beta, sub)
            emit("family", label, beta, sub, met, t0)
    t0 = time.perf_counter()
    emit("seq-counter", "", (), "", seq, t0)
    if n <= CARD_ENC_MAX:
        for enc_name in ("seqcounter", "totalizer"):
            t0 = time.perf_counter()
            met = count_cardenc(n, k, enc_name)
            emit(f"pysat-{enc_name}", "", (), "", met, t0)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--d-max", type=int, default=D_MAX)
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "e5_size.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for d in range(1, args.d_max + 1):
            for k_top in (1, 2, 3):
                for row in rows_for(d, k_top):
                    w.writerow(row)
            print(f"d={d} (n={4 * 2 ** d}) done")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
