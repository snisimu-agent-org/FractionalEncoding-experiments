"""E2 opener: accept-set identity checks (session-13 seed, P4 part 2).

Two questions, both answered EXACTLY at the profile level via
`metrics.hw_profile_verdicts` (per-profile accept verdicts characterize the
whole accept set, by the same within-block exchangeability that powers
`coverage_hw_by_profile`):

A. **deep-(1,x,y) ≡ top3-(x,y)?** (β zero-based throughout) Session 13 observed that on the shared
   At-Most-12/24 constraint, E(deep, 2, (1,x,y)) — the padded
   [(2,2),(2,2),(2,2);2] tree with the TOP edge fully dialed — sampled
   IDENTICALLY to E(top3, 3, (x,y)) — the unpadded [(2,3),(2,2);2] tree —
   at every shared lattice point (0.2416/0.3951/0.9414/1.0). Here the
   observation is upgraded to per-profile set identity, decomposed through a
   middle object to locate the mechanism:

       deep-(1,x,y)  ≟  mid-(x,y)  ≟  top3-(x,y)

   where mid = the top-merged reduction of deep ([(2,4),(2,2);2] at
   k_top = 4 = l₁·k_top(deep), with deep's own leaf padding re-created by
   unit clauses). Link 1 is TOP-EDGE TRANSPARENCY (question B on deep
   itself); link 2 is the padding/saturated-column collapse down to the
   (2,3)-top tree. A negative control (deep at β₁ = 0 instead of 1) shows
   the comparison has teeth.

B. **Does full-dial top-edge transparency generalize?** Conjecture
   (generalizing the session-12 unary-top reduction rule, which removes
   w₁ = 1 tops):

       Sol(E([(h₁,w₁),(h₂,w₂),…;m], k_top, (l₁−1, β₂,…)))
         = Sol(E([(h₂,w₁·w₂),…;m],  l₁·k_top, (β₂,…)))

   i.e. a top edge at FULL dial β₁ = l₁−1 is solution-set-transparent: it can
   be deleted by pooling level 2 into one node with bound l₁·k_top.
   Rationale: the top edge + E7 form a standalone one-edge encoding
   E([(h₁,w₁); l₁], k_top, (β₁)) whose "targets" are the level-2 vars; at
   β₁ = l₁−1 it is complete (spec Thm 4.3), so its projection is exactly
   At-Most-(l₁·k_top) over the pooled level-2 vars — which is the reduced
   tree's E7. Probed on d=2→1 and d=3→2 pairs, padded and unpadded, plus a
   negative control at β₁ < l₁−1. NOTE the reduced bound must be l₁·k_top;
   plain (k, n) alignment on the reduced tree gives ⌈k/L'⌉, which is
   smaller whenever L ∤ k·? — probes below are chosen so alignment agrees
   (asserted), except mid-A which needs the manual build.

Usage:  python e2_identity_check.py [--solver glucose3]
Exit status 0 iff every expected-equal pair matched and every negative
control mismatched. Key verdicts are pinned in tests/test_e2_paths.py.
"""
from __future__ import annotations

import argparse
import sys
import time
from itertools import product

from amk.encodings import Tree, at_most_k_hw, hw_alignment, new_target_cnf
from amk.metrics import hw_profile_verdicts, profile_verdicts_cnf

DEEP = Tree(((2, 2), (2, 2), (2, 2)), 2)  # all-2 deep shape (padded)
TOP3 = Tree(((2, 3), (2, 2)), 2)        # (2,3)-top shape (unpadded)
MID = Tree(((2, 4), (2, 2)), 2)           # top-merged reduction of DEEP


def reduce_top(tree: Tree) -> Tree:
    """Merge the top edge: [(h1,w1),(h2,w2),rest;m] -> [(h2,w1*w2),rest;m]."""
    (h1, w1), (h2, w2), *rest = tree.levels
    return Tree(((h2, w1 * w2), *rest), tree.m)


def mid_verdicts(x: int, y: int, *, max_true: int, solver_name: str):
    """Verdicts of the manual middle object: E(MID, k_top=4, (x,y)) with
    deep's padding (leaves 25-28 false-fixed, 29-32 true-fixed) on targets
    1..24. Built as At-Most-16/32 (alignment gives k_top = 4 = l1*k_top(deep),
    no padding) plus unit clauses reproducing deep's own dummy layout."""
    cnf, xs = new_target_cnf(32)
    at_most_k_hw(cnf, xs, 16, MID, [x, y])
    for v in range(25, 29):
        cnf.add([-v])
    for v in range(29, 33):
        cnf.add([v])
    reals = list(range(1, 25))
    block_of = [(v - 1) // 4 for v in reals]  # 6 real blocks of 4
    return profile_verdicts_cnf(cnf, reals, block_of, [4] * 6,
                                max_true=max_true, solver_name=solver_name)


def diff_summary(va: dict, vb: dict, limit: int = 3) -> str:
    diffs = [p for p in va if va[p] != vb[p]]
    return (f"{len(diffs)} differing profiles"
            + (f", first: {diffs[:limit]}" if diffs else ""))


def check(name: str, va: dict, vb: dict, *, expect_equal: bool,
          failures: list, t0: float) -> None:
    assert set(va) == set(vb), f"{name}: profile domains differ"
    equal = va == vb
    ok = equal == expect_equal
    verdict = "PASS" if ok else "FAIL"
    detail = "identical" if equal else diff_summary(va, vb)
    print(f"  [{verdict}] {name}: {detail}  [{time.perf_counter() - t0:.1f}s]")
    if not ok:
        failures.append(name)


def part_a(solver: str, failures: list) -> None:
    print("A. deep-(1,x,y) = mid-(x,y) = top3-(x,y) on At-Most-12/24 "
          "(profiles over 6 real blocks of 4, all true-counts 0..13 — "
          "13 is an over-full soundness layer):")
    for x, y in product((0, 1), repeat=2):
        t0 = time.perf_counter()
        vd = hw_profile_verdicts(DEEP, 24, 12, [1, x, y], max_true=13,
                                 solver_name=solver)
        vz = hw_profile_verdicts(TOP3, 24, 12, [x, y], max_true=13,
                                 solver_name=solver)
        vm = mid_verdicts(x, y, max_true=13, solver_name=solver)
        check(f"deep-(1,{x},{y}) vs mid-({x},{y})   [transparency link]",
              vd, vm, expect_equal=True, failures=failures, t0=t0)
        check(f"mid-({x},{y})    vs top3-({x},{y}) [padding-collapse link]",
              vm, vz, expect_equal=True, failures=failures, t0=t0)
    # Negative control: half-open top edge must NOT match.
    t0 = time.perf_counter()
    vd1 = hw_profile_verdicts(DEEP, 24, 12, [0, 1, 1], max_true=12,
                              solver_name=solver)
    vz22 = hw_profile_verdicts(TOP3, 24, 12, [1, 1], max_true=12,
                               solver_name=solver)
    check("deep-(0,1,1) vs top3-(1,1)  [negative control]",
          vd1, vz22, expect_equal=False, failures=failures, t0=t0)


# (label, levels, m, n, k, expect_equal, beta1) — beta1 None means full l1-1.
PROBES = [
    ("P1  [(1,2),(1,2);3] 6/12  l=(2,3)", ((1, 2), (1, 2)), 3, 12, 6, True, None),
    ("P2  [(1,2),(1,3);2] 6/12  l=(3,2)", ((1, 2), (1, 3)), 2, 12, 6, True, None),
    ("P3  [(2,2),(2,2);2] 8/16  l=(2,2)", ((2, 2), (2, 2)), 2, 16, 8, True, None),
    ("P4  [(1,2),(1,2);3] 5/11  padded c_T=1", ((1, 2), (1, 2)), 3, 11, 5, True, None),
    ("P5  [(1,2),(1,2),(1,2);2] 8/16 d=3", ((1, 2), (1, 2), (1, 2)), 2, 16, 8, True, None),
    ("N1  [(1,2),(1,2);3] 6/12 at beta1=0<l1-1", ((1, 2), (1, 2)), 3, 12, 6, False, 0),
]


def part_b(solver: str, failures: list) -> None:
    print("\nB. full-dial top-edge transparency probes "
          "(original at (beta1, rest) vs top-merged reduction at rest):")
    for label, levels, m, n, k, expect_equal, beta1 in PROBES:
        tree = Tree(levels, m)
        red = reduce_top(tree)
        l1 = tree.l(1)
        k_top = hw_alignment(tree, n, k)[0]
        k_top_red = hw_alignment(red, n, k)[0]
        assert k_top_red == l1 * k_top, (
            f"{label}: alignment gives k_top'={k_top_red} != l1*k_top="
            f"{l1 * k_top}; this probe needs a manual build")
        b1 = l1 - 1 if beta1 is None else beta1
        rest_ranges = [range(tree.l(i)) for i in range(2, tree.d + 1)]
        mismatched_at = []
        t0 = time.perf_counter()
        for rest in product(*rest_ranges):
            vo = hw_profile_verdicts(tree, n, k, [b1, *rest],
                                     solver_name=solver)
            vr = hw_profile_verdicts(red, n, k, list(rest),
                                     solver_name=solver)
            assert set(vo) == set(vr), f"{label}: profile domains differ"
            if vo != vr:
                mismatched_at.append((rest, diff_summary(vo, vr)))
        if expect_equal:
            ok = not mismatched_at
            detail = ("identical at every rest-vector" if ok
                      else f"mismatch at {mismatched_at}")
        else:
            ok = bool(mismatched_at)
            detail = (f"differs at {[r for r, _ in mismatched_at]} "
                      f"(e.g. {mismatched_at[0][1]})" if ok
                      else "unexpectedly identical")
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {detail}  "
              f"[{time.perf_counter() - t0:.1f}s]")
        if not ok:
            failures.append(label)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--solver", default="glucose3")
    ap.add_argument("--skip-a", action="store_true")
    ap.add_argument("--skip-b", action="store_true")
    args = ap.parse_args()
    failures: list[str] = []
    if not args.skip_a:
        part_a(args.solver, failures)
    if not args.skip_b:
        part_b(args.solver, failures)
    if failures:
        print(f"\n{len(failures)} check(s) off-expectation: {failures}")
        return 1
    print("\nAll checks matched expectation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
