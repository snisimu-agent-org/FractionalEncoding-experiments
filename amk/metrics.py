"""Evaluation: size metrics, enumeration coverage, UP-refutation, runtime.

`coverage` is the key correctness/quality measure for this research line:
the fraction of *valid* target assignments (<= K trues) that the encoding can
actually realize (i.e. that extend to a full satisfying assignment). Exact
encodings give 1.0; approximate encodings give < 1.0.

Exhaustive enumeration caps out around n ~ 20 (plan risk R3); beyond that
use the two Monte-Carlo estimators (validated against enumeration):

- `coverage_sampling_approx`  -- solver-FREE direct judge, β⃗ = 0⃗ trees only
  (the fast path, built on `hw_direct_accepts`);
- `coverage_sampling_solver`  -- one solver call per sample, any encoding
  (general β⃗).

PySAT is imported lazily so the size metrics work even without a solver
installed; coverage/UP/runtime require `pip install -r requirements.txt`.
"""
from __future__ import annotations

import random
import time
from itertools import accumulate, combinations
from math import ceil, comb, prod

from .cnf import CNF
from .encodings import Tree, hw_alignment


def _require_pysat():
    try:
        from pysat.solvers import Solver  # noqa: F401
        from pysat.formula import CNF as _PCNF  # noqa: F401
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "PySAT is required for solving/coverage. "
            "Install with: pip install -r requirements.txt"
        ) from e
    from pysat.solvers import Solver
    return Solver


def _solve_with_assumptions(cnf: CNF, assumptions: list[int], solver_name: str) -> bool:
    Solver = _require_pysat()
    with Solver(name=solver_name, bootstrap_with=cnf.clauses) as s:
        return bool(s.solve(assumptions=assumptions))


def valid_assignments(n: int, k: int):
    """Yield every target assignment (as a set of true target ids 1..n) with <=k trues."""
    xs = list(range(1, n + 1))
    for t in range(0, k + 1):
        for trues in combinations(xs, t):
            yield set(trues)


def coverage(
    cnf: CNF,
    n: int,
    k: int,
    *,
    only_max_count: bool = False,
    solver_name: str = "glucose3",
) -> dict[str, float]:
    """Fraction of valid target assignments realizable under the encoding.

    For each valid target assignment, fix the targets accordingly and ask the
    solver whether the encoding is still satisfiable. Exact encodings -> 1.0.

    only_max_count: restrict to exactly-K-true assignments (max-count coverage).
    Enumerates 2^n-ish assignments -> use small n (<= ~20).
    """
    Solver = _require_pysat()
    counts = range(k, k + 1) if only_max_count else range(0, k + 1)
    total = 0
    covered = 0
    xs = list(range(1, n + 1))
    # One incremental solver for the whole sweep: queries are assumption-only,
    # so reuse is exact and much faster than re-bootstrapping per assignment.
    with Solver(name=solver_name, bootstrap_with=cnf.clauses) as s:
        for t in counts:
            for trues in combinations(xs, t):
                total += 1
                trues_set = set(trues)
                assumptions = [v if v in trues_set else -v for v in xs]
                if s.solve(assumptions=assumptions):
                    covered += 1
    return {
        "covered": covered,
        "total": total,
        "coverage": (covered / total) if total else 1.0,
    }


def soundness_violations(cnf: CNF, n: int, k: int, *, solver_name: str = "glucose3") -> dict:
    """Exhaustively check soundness: no assignment with > k trues may extend.

    Enumerates every target assignment with k+1..n trues and counts how many
    are satisfiable under the encoding. Sound encodings return violations = 0.
    Same enumeration ceiling as `coverage` (small n only).
    """
    Solver = _require_pysat()
    xs = list(range(1, n + 1))
    total = 0
    violations = 0
    with Solver(name=solver_name, bootstrap_with=cnf.clauses) as s:
        for t in range(k + 1, n + 1):
            for trues in combinations(xs, t):
                total += 1
                trues_set = set(trues)
                assumptions = [v if v in trues_set else -v for v in xs]
                if s.solve(assumptions=assumptions):
                    violations += 1
    return {"violations": violations, "total": total}


def hw_direct_accepts(tree: Tree, n: int, k: int, trues) -> bool:
    """Solver-free acceptance judge for E(T, k_top, 1⃗) -- the CORRECT ladder.

    Accepts a target assignment (iterable of true target ids in 1..n) iff it
    extends to a model of the Approximate encoding on `tree`. The β⃗ = 0⃗ CNF
    forces each parent column to count(v) = ⌈count(C)/lᵢ⌉ at minimum and
    nothing else couples the columns, so the minimal witness is: per column
    the ceiling of its child-block count, per node the SUM of its column
    counts, level by level up to the top; accept iff the forced top total
    is <= k_top (session-10 addendum). Padding dummies (spec §6) are accounted for
    before the ladder starts.

    This is NOT the PoS2023 paper's `isInTheSolutionSpace` (Evaluation.hs),
    which divides RAW subtree sums and applies m at the top -- that ladder
    over-estimates coverage on every d >= 2 tree (spec §8 item 6) and is
    kept only as forensic evidence in tests/test_nishimura_judge.py. Do not
    reuse it. Pointwise agreement with the CNF (via solver) is pinned in
    pytest; only valid at β⃗ = 0⃗ -- tuned encodings need the solver path.

    Trivial bounds mirror the generator's shortcuts: k >= n accepts all,
    k == 0 accepts only the empty assignment, k < 0 accepts nothing.
    """
    trues = list(trues)
    if k < 0:
        return False
    if k >= n:
        return True
    if k == 0:
        return not trues
    k_top, c_t, c_f = hw_alignment(tree, n, k)
    blk = tree.levels[-1][0] * tree.m  # leaf-set size h_d*m
    counts = [0] * tree.N(tree.d)
    for v in trues:
        counts[(v - 1) // blk] += 1
    for pos in range(n + c_f, tree.n_g):  # true-fixed dummies sit last
        counts[pos // blk] += 1
    for i in range(tree.d, 0, -1):
        l = tree.l(i)
        cols = [-(-c // l) for c in counts]  # forced count per level-i column
        if i == 1:
            return sum(cols) <= k_top  # E7 over the top node
        w = tree.levels[i - 1][1]  # regroup w_i columns into their node
        counts = [sum(cols[j * w : (j + 1) * w]) for j in range(len(cols) // w)]
    raise AssertionError("unreachable")  # loop always returns at i == 1


def approx_coverage_exact(tree: Tree, k_top: int) -> dict:
    """EXACT coverage of the padding-free E(T, k_top, 1⃗) by dynamic programming.

    Uses the ladder of `hw_direct_accepts` (per column the ceiling of its
    child-block count, per node the sum of its columns, accept iff the top
    total is <= k_top), but counts assignments instead of testing them:
    for one subtree the table maps (true targets t, forced column count p)
    to the number of assignments of its leaves, and sibling subtrees
    combine by convolution because nothing else couples them. The cost is
    polynomial in n_g, so the coverage of the Approximate endpoint is exact
    at sizes far beyond the profile method (n = 2 048 takes seconds).

    Only the padding-free instance At-Most-(k_top*L)/n_g is handled: with
    dummies the leaf blocks are no longer interchangeable. Agreement with
    `coverage_hw_by_profile` (solver on the CNF) is pinned in pytest.

    Returns {n, k, covered, total, coverage, covered_k, total_k,
    coverage_k}; the *_k entries restrict to assignments with exactly k
    trues (the max-count stratum).
    """
    if not 0 <= k_top <= tree.levels[0][0] * tree.levels[0][1]:
        raise ValueError("k_top out of range for the top node")
    blk = tree.levels[-1][0] * tree.m
    l = tree.l(tree.d)
    column: dict[tuple[int, int], int] = {}
    for c in range(blk + 1):  # a leaf set under its column
        key = (c, -(-c // l))
        column[key] = column.get(key, 0) + comb(blk, c)
    for i in range(tree.d, 0, -1):
        node = {(0, 0): 1}
        for _ in range(tree.levels[i - 1][1]):  # w_i columns per node
            nxt: dict[tuple[int, int], int] = {}
            for (t1, p1), a in node.items():
                for (t2, p2), b in column.items():
                    key = (t1 + t2, p1 + p2)
                    nxt[key] = nxt.get(key, 0) + a * b
            node = nxt
        if i == 1:
            break
        l = tree.l(i - 1)  # the node becomes a child block of edge i-1
        column = {}
        for (t, p), a in node.items():
            key = (t, -(-p // l))
            column[key] = column.get(key, 0) + a
    n = tree.n_g
    big_l = 1
    for i in range(1, tree.d + 1):
        big_l *= tree.l(i)
    k = k_top * big_l
    covered = sum(a for (t, p), a in node.items() if p <= k_top)
    covered_k = sum(a for (t, p), a in node.items() if p <= k_top and t == k)
    total = sum(comb(n, t) for t in range(k + 1))
    total_k = comb(n, k)
    return {
        "n": n, "k": k,
        "covered": covered, "total": total, "coverage": covered / total,
        "covered_k": covered_k, "total_k": total_k,
        "coverage_k": covered_k / total_k,
    }


def _hw_block_capacities(tree: Tree, n: int) -> list[int]:
    """Number of REAL target variables (ids 1..n) in each leaf block of `tree`.

    Blocks are the h_d*m leaf sets in reading order; reals occupy positions
    1..n, padding dummies (spec §6) the tail n+1..n_g. Real capacities are
    therefore full blocks up to the boundary, a partial block there, zeros
    after.
    """
    blk = tree.levels[-1][0] * tree.m
    return [
        max(0, min(n, (b + 1) * blk) - b * blk) for b in range(tree.N(tree.d))
    ]


def coverage_hw_by_profile(
    tree: Tree,
    n: int,
    k: int,
    beta: list[int],
    *,
    only_max_count: bool = False,
    ceiling_clamp: bool = False,
    sub_encoder: str = "pairwise",
    solver_name: str = "glucose3",
    collect_lost: int = 0,
) -> dict:
    """EXACT coverage of E(T, k_top, β⃗) via per-block count profiles.

    Within a leaf block the target variables are exchangeable: every clause
    that touches targets is a symmetric At-Most over the whole block (E4's
    conditional-pairwise consequents), and the §6 padding dummies sit at
    fixed tail positions. Permuting the real variables inside a block is
    therefore a CNF automorphism, so acceptance of an assignment depends
    only on its per-block true-count profile (t_1, …, t_N). Enumerating
    profiles instead of assignments and weighting each accepted profile by
    ∏_b C(cap_b, t_b) gives the same counts as the 2^n sweep at a fraction
    of the solver calls (e.g. 84 profiles instead of 31 180 assignments for
    [(2,3);3] At-Most-6/18). Agreement with `coverage` is pinned in pytest,
    including on padded instances where dummies land mid-block.

    Returns {covered, total, coverage, complete, n_profiles, lost_profiles}:
    `complete` ⟺ every valid profile is accepted; `lost_profiles` holds up
    to `collect_lost` rejected profiles (largest true-count first — the
    max-count layer is where incompleteness concentrates).

    Trivial-k semantics mirror the generator's shortcuts (k < 0 rejects
    everything, k = 0 accepts only the empty assignment, k >= n accepts
    everything); the returned counts are over the valid set as in
    `coverage`.
    """
    from .encodings import at_most_k_hw, new_target_cnf

    counts_range = (
        range(k, k + 1) if only_max_count else range(0, min(k, n) + 1)
    )
    if k < 0 or k >= n or k == 0:
        # Same trivial verdicts as the generator/judge: no per-profile work.
        total = sum(comb(n, t) for t in counts_range) if k >= 0 else 0
        return {
            "covered": total,
            "total": total,
            "coverage": 1.0,
            "complete": True,
            "n_profiles": 0,
            "lost_profiles": [],
        }

    caps = _hw_block_capacities(tree, n)
    starts = []  # first real id of each block (for representative picks)
    blk = tree.levels[-1][0] * tree.m
    for b in range(len(caps)):
        starts.append(b * blk + 1)

    cnf, xs = new_target_cnf(n)
    at_most_k_hw(cnf, xs, k, tree, list(beta), ceiling_clamp=ceiling_clamp,
                 sub_encoder=sub_encoder)

    def profiles(t: int):
        """All (t_1, …, t_N) with sum t, 0 <= t_b <= caps[b]."""

        def rec(b: int, rem: int):
            if b == len(caps) - 1:
                if rem <= caps[b]:
                    yield (rem,)
                return
            hi = min(caps[b], rem)
            for tb in range(hi + 1):
                for rest in rec(b + 1, rem - tb):
                    yield (tb,) + rest

        yield from rec(0, t)

    Solver = _require_pysat()
    covered = total = 0
    lost: list[tuple[int, ...]] = []
    n_profiles = 0
    with Solver(name=solver_name, bootstrap_with=cnf.clauses) as s:
        for t in sorted(counts_range, reverse=True):  # max-count layer first
            for prof in profiles(t):
                n_profiles += 1
                weight = prod(comb(c, tb) for c, tb in zip(caps, prof))
                total += weight
                trues = set()
                for b, tb in enumerate(prof):
                    trues.update(range(starts[b], starts[b] + tb))
                if s.solve(assumptions=[v if v in trues else -v for v in xs]):
                    covered += weight
                elif len(lost) < collect_lost:
                    lost.append(prof)
    return {
        "covered": covered,
        "total": total,
        "coverage": (covered / total) if total else 1.0,
        "complete": covered == total,
        "n_profiles": n_profiles,
        "lost_profiles": lost,
    }


def profile_verdicts_cnf(
    cnf: CNF,
    xs: list[int],
    block_of: list[int],
    caps: list[int],
    *,
    max_true: int,
    solver_name: str = "glucose3",
) -> dict[tuple[int, ...], bool]:
    """Per-profile accept verdicts of an arbitrary CNF over a block partition.

    `block_of[j]` is the block index (into `caps`) of target `xs[j]`; the
    partition must make the targets within each block exchangeable for the
    verdicts to characterize the full accept set (the caller's obligation —
    for E(T, k_top, β⃗) use `hw_profile_verdicts`, which derives the leaf-block
    partition that `coverage_hw_by_profile`'s exchangeability argument
    certifies). Returns {profile: accepted} for every profile
    (t_1, …, t_B) with 0 ≤ t_b ≤ caps[b] and Σt_b ≤ max_true.

    This is the accept-SET view that aggregate coverage hides: two encodings
    on the same target set have identical solution projections (over the
    assignments with ≤ max_true trues) iff their verdict dicts are equal —
    the tool for the E2 identity/transparency checks (session 13 sampled the
    deep-(2,x,y) ≡ top3-(x,y) match; this pins it exactly).
    """
    if len(block_of) != len(xs):
        raise ValueError("block_of must assign a block to every target")
    members: list[list[int]] = [[] for _ in caps]
    for x, b in zip(xs, block_of):
        members[b].append(x)
    if [len(ms) for ms in members] != list(caps):
        raise ValueError("caps disagree with the block_of partition")

    def profiles(t: int):
        def rec(b: int, rem: int):
            if b == len(caps) - 1:
                if rem <= caps[b]:
                    yield (rem,)
                return
            for tb in range(min(caps[b], rem) + 1):
                for rest in rec(b + 1, rem - tb):
                    yield (tb,) + rest

        yield from rec(0, t)

    Solver = _require_pysat()
    verdicts: dict[tuple[int, ...], bool] = {}
    with Solver(name=solver_name, bootstrap_with=cnf.clauses) as s:
        for t in range(0, max_true + 1):
            for prof in profiles(t):
                trues = set()
                for b, tb in enumerate(prof):
                    trues.update(members[b][:tb])
                verdicts[prof] = bool(
                    s.solve(assumptions=[v if v in trues else -v for v in xs])
                )
    return verdicts


def hw_profile_verdicts(
    tree: Tree,
    n: int,
    k: int,
    beta: list[int],
    *,
    max_true: int | None = None,
    drop_empty_blocks: bool = True,
    solver_name: str = "glucose3",
) -> dict[tuple[int, ...], bool]:
    """Per-profile accept verdicts of E(T, k_top, β⃗) over its real leaf blocks.

    Same exchangeability argument as `coverage_hw_by_profile` (whose
    aggregate counts these verdicts refine), so the dict characterizes the
    encoding's accept set exactly. `max_true` defaults to min(k, n) (the
    valid set); pass k+1 to include an over-full soundness layer.

    With `drop_empty_blocks` (default), blocks holding no real target —
    all-dummy padding blocks — are removed from the profile KEY, so trees
    that pad the same (k, n) differently (e.g. the unpadded
    [(2,3),(2,2);2] vs the padded [(2,2),(2,2),(2,2);2] for At-Most-12/24)
    yield directly comparable dicts whenever their real-block partitions of
    1..n coincide.
    """
    from .encodings import at_most_k_hw, new_target_cnf

    if k <= 0 or k >= n:
        raise ValueError("trivial k: no per-profile structure to compare")
    caps = _hw_block_capacities(tree, n)
    blk = tree.levels[-1][0] * tree.m
    block_of = [(v - 1) // blk for v in range(1, n + 1)]
    if drop_empty_blocks:
        keep = [b for b, c in enumerate(caps) if c > 0]
        remap = {b: i for i, b in enumerate(keep)}
        caps = [caps[b] for b in keep]
        block_of = [remap[b] for b in block_of]
    cnf, xs = new_target_cnf(n)
    at_most_k_hw(cnf, xs, k, tree, list(beta))
    return profile_verdicts_cnf(
        cnf, xs, block_of, caps,
        max_true=min(k, n) if max_true is None else max_true,
        solver_name=solver_name,
    )


def fpc_samples(n_valid: int) -> int:
    """Per-trial Monte-Carlo sample size of the FPC protocol.

    SAMPLING_SIZE = ⌈N0 / (1 + (N0 − 1)/N)⌉ with N0 = 16641 = ⌈(2.58/0.02)²⌉:
    the finite-population-corrected size for 99 % confidence ± 1 % margin at
    p = 1/2, where N = |valid set| = Σ_{t<=k} C(n, t). The protocol runs 10
    independent trials of this size and averages the coverages
    (`coverage_sampling_fpc`).
    """
    n0 = 16641
    if n_valid <= 0:
        raise ValueError("n_valid must be positive")
    return ceil(n0 / (1 + (n0 - 1) / n_valid))


def coverage_sampling_fpc(
    cnf: CNF,
    n: int,
    k: int,
    *,
    trials: int = 10,
    base_seed: int = 0,
    only_max_count: bool = False,
    solver_name: str = "glucose3",
) -> dict:
    """The full sampling protocol: FPC size × `trials`, averaged.

    Per-trial size is `fpc_samples(|valid set|)` (99 % ± 1 % at
    p = 1/2 with finite-population correction); trials use seeds
    base_seed, base_seed+1, …; the reported coverage is the plain mean of
    the per-trial coverages.
    """
    n_valid = (
        (comb(n, k) if 0 <= k <= n else 0)
        if only_max_count
        else sum(comb(n, t) for t in range(k + 1))  # k < 0 -> empty sum
    )
    if n_valid == 0:
        # empty stratum: same graceful 1.0 as coverage()/the profile method
        return {"coverage": 1.0, "std": 0.0, "per_trial": [],
                "samples_per_trial": 0, "trials": 0, "n_valid": 0}
    size = fpc_samples(n_valid)
    per_trial = [
        coverage_sampling_solver(
            cnf, n, k, samples=size, seed=base_seed + i,
            only_max_count=only_max_count, solver_name=solver_name,
        )["coverage"]
        for i in range(trials)
    ]
    mean = sum(per_trial) / len(per_trial)
    var = sum((c - mean) ** 2 for c in per_trial) / len(per_trial)
    return {
        "coverage": mean,
        "std": var ** 0.5,
        "per_trial": per_trial,
        "samples_per_trial": size,
        "trials": trials,
        "n_valid": n_valid,
    }


def _sampled_true_counts(n: int, k: int, rng: random.Random, samples: int,
                         only_max_count: bool) -> list[int]:
    """Draw `samples` true-counts t for uniform sampling over the valid set.

    Weighting t by C(n, t) over t in 0..k and then picking a uniformly random
    t-subset is EXACTLY uniform over the <=k-true assignments (rejection sampling
    from all 2^n, keeping <=k trues, reaches the same distribution). With
    only_max_count, sample the exactly-k stratum instead (the published
    "just"/max-count splits).
    """
    if only_max_count:
        return [k] * samples
    cum = list(accumulate(comb(n, t) for t in range(k + 1)))
    ts = range(k + 1)
    return [rng.choices(ts, cum_weights=cum)[0] for _ in range(samples)]


def coverage_sampling_approx(
    tree: Tree,
    n: int,
    k: int,
    *,
    samples: int = 10000,
    seed: int = 0,
    only_max_count: bool = False,
) -> dict:
    """Monte-Carlo coverage of the β⃗ = 0⃗ encoding on `tree`, no solver.

    The fast path: judge each sampled assignment directly with
    `hw_direct_accepts`. Only meaningful for the Approximate endpoint --
    the judge has no notion of tuning variables. Same RNG discipline as
    `coverage_sampling_solver` (one true-count draw + one subset draw per
    sample), so equal (seed, samples) yields the identical sample stream:
    on a β⃗ = 0⃗ CNF the two estimators agree exactly (pinned in pytest).
    """
    rng = random.Random(seed)
    accepted = 0
    xs = range(1, n + 1)
    for t in _sampled_true_counts(n, k, rng, samples, only_max_count):
        if hw_direct_accepts(tree, n, k, rng.sample(xs, t)):
            accepted += 1
    return {
        "accepted": accepted,
        "samples": samples,
        "coverage": accepted / samples if samples else 1.0,
    }


def coverage_sampling_solver(
    cnf: CNF,
    n: int,
    k: int,
    *,
    samples: int = 10000,
    seed: int = 0,
    only_max_count: bool = False,
    solver_name: str = "glucose3",
) -> dict:
    """Monte-Carlo coverage of an arbitrary encoding, one solver call/sample.

    Assumption-based incremental solving answers each sample without
    re-bootstrapping the solver. This is the
    general path -- works for any β⃗ (and any encoder), unlike the direct
    judge above.
    """
    Solver = _require_pysat()
    rng = random.Random(seed)
    accepted = 0
    xs = list(range(1, n + 1))
    with Solver(name=solver_name, bootstrap_with=cnf.clauses) as s:
        for t in _sampled_true_counts(n, k, rng, samples, only_max_count):
            trues = set(rng.sample(xs, t))
            if s.solve(assumptions=[v if v in trues else -v for v in xs]):
                accepted += 1
    return {
        "accepted": accepted,
        "samples": samples,
        "coverage": accepted / samples if samples else 1.0,
    }


def up_refutes_overfull(cnf: CNF, n: int, k: int, *, solver_name: str = "minisat22") -> dict:
    """Does unit propagation ALONE refute an over-full assignment?

    Fix K+1 targets true (clearly violates At-Most-K) and run UP only (no search,
    no decisions) via PySAT's propagate(). If UP derives a conflict, the encoding
    is 'UP-refuting' at this point -- the property that drives competitive runtime
    (the open problem of [NojiriA14]). Returns whether UP found the conflict.
    """
    Solver = _require_pysat()
    overfull = list(range(1, k + 2))  # k+1 trues
    with Solver(name=solver_name, bootstrap_with=cnf.clauses, use_timer=True) as s:
        # propagate returns (no_conflict: bool, propagated_literals: list)
        res = s.propagate(assumptions=overfull)
        if res is None:
            no_conflict = False  # some backends signal conflict via None
        else:
            no_conflict = bool(res[0])
    return {"k_plus_1_fixed_true": k + 1, "up_refutes": (not no_conflict)}


def solve_time(
    cnf: CNF,
    assumptions: list[int] | None = None,
    *,
    solver_name: str = "glucose3",
    repeats: int = 3,
) -> dict:
    """Median wall-clock solve time (seconds). Report solver + machine in papers."""
    Solver = _require_pysat()
    assumptions = assumptions or []
    times = []
    sat = None
    for _ in range(repeats):
        with Solver(name=solver_name, bootstrap_with=cnf.clauses) as s:
            t0 = time.perf_counter()
            sat = bool(s.solve(assumptions=assumptions))
            times.append(time.perf_counter() - t0)
    times.sort()
    return {"sat": sat, "median_s": times[len(times) // 2], "runs": repeats}


def report(
    cnf: CNF,
    n: int,
    k: int,
    *,
    with_coverage: bool = True,
    sample_method: str | None = None,
    samples: int = 10000,
    seed: int = 0,
    tree: Tree | None = None,
) -> dict:
    """One-shot summary used by the CLI.

    sample_method: None (exhaustive coverage iff with_coverage), or
    "direct" (ladder judge; needs `tree` and a β⃗ = 0⃗ encoding -- the
    CLI enforces the latter) or "solver" (any encoding).
    Sampling replaces the exhaustive sweep; `samples`/`seed` apply to it.
    """
    out = {"n": n, "k": k, **cnf.metrics()}
    if sample_method is not None:
        if sample_method == "direct":
            if tree is None:
                raise ValueError("direct coverage sampling needs the tree")
            est = coverage_sampling_approx(tree, n, k, samples=samples, seed=seed)
        elif sample_method == "solver":
            est = coverage_sampling_solver(cnf, n, k, samples=samples, seed=seed)
        else:
            raise ValueError(f"unknown sample_method {sample_method!r}")
        out["coverage_sampling"] = {"method": sample_method, "seed": seed, **est}
    elif with_coverage:
        try:
            out["coverage"] = coverage(cnf, n, k)["coverage"]
        except RuntimeError as e:
            out["coverage"] = f"unavailable ({e})"
    return out
