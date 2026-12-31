"""At-Most-K encoders.

Two layers live here:

- **Baselines (exact)** — pairwise and sequential counter. Ground truth used to
  validate everything else and to compare counts/runtime.
- **Family encodings** — the research line (see README.md):
  the spec's generator E(T, k_top, β⃗) on general h x w trees with the graded
  per-edge tuning dial exposed (`at_most_k_hw`, P3) and its two endpoint
  presets — `at_most_k_approximate_hw` (β⃗ = 0⃗, P1) and
  `at_most_k_fractional_hw` (β⃗ = l⃗−1⃗, exact, P2) — plus the hardcoded 2x2
  cascade they generalize and the Fractional 4-var block (the exact
  endpoint's local unit).

Each encoder takes a list of target-variable ids and a bound K, plus the CNF
(whose pool already allocated the targets) and appends clauses for At-Most-K.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import prod

from .cnf import CNF, VarPool


def new_target_cnf(n: int) -> tuple[CNF, list[int]]:
    """Fresh CNF with n target variables allocated as 1..n."""
    cnf = CNF(pool=VarPool())
    xs = [cnf.pool.new_target() for _ in range(n)]
    return cnf, xs


# --------------------------------------------------------------------------
# Baseline 1: Pairwise / binomial encoding (exact, no aux vars)
#   Forbid every (K+1)-subset: at least one of them is false.
#   #clauses = C(n, K+1).  Explodes, but ground truth for small n.
# --------------------------------------------------------------------------
def at_most_k_pairwise(cnf: CNF, xs: list[int], k: int) -> None:
    if k < 0:
        cnf.add([])  # empty clause = UNSAT
        return
    if k >= len(xs):
        return  # trivially satisfied
    for subset in combinations(xs, k + 1):
        cnf.add([-v for v in subset])


# --------------------------------------------------------------------------
# Baseline 2: Sequential counter encoding (Sinz 2005) (exact)
#   The practical baseline to beat; strong unit-propagation behavior.
#   Registers r[i][j], 1<=i<=n, 1<=j<=k.  O(n*k) clauses & aux vars.
# --------------------------------------------------------------------------
def at_most_k_sequential(cnf: CNF, xs: list[int], k: int) -> None:
    n = len(xs)
    if k < 0:
        cnf.add([])
        return
    if k == 0:
        for x in xs:
            cnf.add([-x])
        return
    if k >= n:
        return

    # r[i][j] for i in 0..n-1 (var x_{i+1}), j in 0..k-1 (count j+1)
    r = [[cnf.pool.new_aux() for _ in range(k)] for _ in range(n)]

    # (1) x_i -> r[i][0]
    for i in range(n):
        cnf.add([-xs[i], r[i][0]])
    # (2) first register: only first bit may be set
    for j in range(1, k):
        cnf.add([-r[0][j]])
    for i in range(1, n):
        # (3) r[i-1][j] -> r[i][j]   (monotone carry)
        for j in range(k):
            cnf.add([-r[i - 1][j], r[i][j]])
        # (4) x_i & r[i-1][j-1] -> r[i][j]
        for j in range(1, k):
            cnf.add([-xs[i], -r[i - 1][j - 1], r[i][j]])
        # (5) no overflow: x_i -> ¬r[i-1][k-1]
        cnf.add([-xs[i], -r[i - 1][k - 1]])


# --------------------------------------------------------------------------
# Family encoding 1: Approximate-At-Most-K via recursive 2x2 cascade
# [Nishimura2023] -- the divide-and-propagate skeleton WITHOUT fine-tuning,
# so it is incomplete (some valid assignments are unreachable) and only sound:
# every assignment it accepts has <= K trues.
#
# Cascade shape for n target vars (must be n = 2^(r+1), r >= 1):
#   - Level r (top):     2 vars  (1 column)
#   - Level r-1:         4 vars  (2 columns)
#   - Level r-2:         8 vars  (4 columns)
#     ...
#   - Level 0 (leaves):  n vars  (n/2 columns)  -- these ARE the targets
#
# At each level i >= 1 the vars are arranged into columns of 2, with an order
# encoding inside the column (the bottom var implies the top var). Each column
# (v_top, v_bot) constrains a *block of 4* children at level i-1 via:
#
#   - v_top false  =>  all 4 children false                       (j = 0 case)
#   - v_bot false  =>  AtMost-2 on the 4 children                 (j = 1 case)
#   - (no extra clause needed for j = 2 -- 4 unconstrained children)
#
# Top constraint: AtMost-`c_top` on the 2 top vars (c_top in {0,1,2}).
# Effective bound at leaves: K = c_top * 2^r.
#
# This is the simplest member of the [Nishimura2023] h x w family (h=2, w=2).
# --------------------------------------------------------------------------
def at_most_k_approximate(
    cnf: CNF,
    xs: list[int],
    k: int,
    *,
    c_top: int | None = None,
) -> None:
    n = len(xs)
    if k < 0:
        cnf.add([]); return
    if k >= n:
        return
    if k == 0:
        for x in xs: cnf.add([-x])
        return
    if n < 4 or (n & (n - 1)) != 0:
        raise ValueError(
            f"approximate 2x2 requires n a power of 2 and n >= 4; got n={n}"
        )

    r = (n.bit_length() - 1) - 1  # n = 2^(r+1)  ->  r = log2(n) - 1
    denom = 1 << r                # 2^r
    if c_top is None:
        if k % denom != 0:
            raise ValueError(
                f"k={k} is not c*2^r for r={r}; representable bounds are "
                f"{denom} (c=1) and {2 * denom} (c=2)"
            )
        c_top = k // denom
    if c_top not in (0, 1, 2):
        raise ValueError(f"c_top must be 0, 1, or 2; got {c_top}")
    # k must equal the effective bound -- otherwise the encoding would either
    # under- or over-constrain. We let the caller pre-pick (n, k) matching the
    # cascade shape; the unified generator (M2) will handle padding/fixing.
    if c_top * denom != k:
        raise ValueError(
            f"k={k} does not match c_top*2^r = {c_top}*{denom} = {c_top * denom}"
        )

    levels: list[list[int]] = [list(xs)]
    for i in range(1, r + 1):
        size = 1 << (r - i + 1)
        levels.append([cnf.pool.new_aux() for _ in range(size)])

    # Order encoding inside each column at every aux level
    for i in range(1, r + 1):
        for col_start in range(0, len(levels[i]), 2):
            v_top = levels[i][col_start]
            v_bot = levels[i][col_start + 1]
            cnf.add([-v_bot, v_top])

    # Top constraint AtMost-c_top on the 2 top vars
    p_top = levels[r][0]
    p_bot = levels[r][1]
    if c_top == 0:
        cnf.add([-p_top]); cnf.add([-p_bot])
    elif c_top == 1:
        cnf.add([-p_top, -p_bot])
    # c_top == 2: no constraint -- both can be true

    # 2x2 block propagation: each column at level i constrains 4 children at i-1
    for i in range(r, 0, -1):
        n_cols = len(levels[i]) // 2
        for c_idx in range(n_cols):
            v_top = levels[i][2 * c_idx]
            v_bot = levels[i][2 * c_idx + 1]
            children = levels[i - 1][4 * c_idx : 4 * c_idx + 4]
            # j = 0 case: v_top false -> children all false
            for ch in children:
                cnf.add([-ch, v_top])
            # j = 1 case: v_bot false -> AtMost-2 on the 4 children
            for sub in combinations(children, 3):
                cnf.add([v_bot, -sub[0], -sub[1], -sub[2]])


# --------------------------------------------------------------------------
# Family encodings 1b/1c: the unified generator E(T, k_top, β⃗) on general
# h x w trees (spec §2), at its two endpoints:
#
#   β⃗ = 0⃗  ->  at_most_k_approximate_hw  = [Nishimura2023]'s h x w model
#               (E1 + E4|β=0 + E7; no tuning vars; sound but incomplete)
#   β⃗ = l⃗−1⃗ -> at_most_k_fractional_hw  = exact Fractional generalized to
#               arbitrary admissible trees (E1-E4 + E6 + E7; spec Prop 5.2),
#               subsuming [Yonekura2023] (2/4-base) and the
#               uniform (m_T, l) case; complete (spec Thm 4.3, P2)
#
# Both are presets of `at_most_k_hw`, the public generator with the per-edge
# tuning-range vector β⃗ exposed (`beta: list[int]`, P3); all three are thin
# wrappers over the shared walk _at_most_k_hw. Leaf padding per spec §6
# (c_T true-fixes for k-alignment, c_F false-fixes for n-alignment) is
# shared by every β⃗.
# --------------------------------------------------------------------------
@dataclass
class Tree:
    """Admissible tree T = [(h1,w1), ..., (hd,wd); m] (spec §1, Definition 1).

    ``levels[i-1] = (h_i, w_i)`` is the shape of every level-i node (level 1
    is the top); ``m`` is the leaf parameter. The divisibility condition
    h_{i+1}*w_{i+1} ≡ 0 (mod h_i) must hold on every internal edge.
    """

    levels: tuple[tuple[int, int], ...]
    m: int

    def __post_init__(self) -> None:
        self.levels = tuple((int(h), int(w)) for h, w in self.levels)
        if not self.levels:
            raise ValueError("tree needs at least one internal level")
        if self.m < 1 or any(h < 1 or w < 1 for h, w in self.levels):
            raise ValueError("h_i, w_i, m must all be positive integers")
        for i in range(1, self.d):  # edge i joins level i to level i+1
            h_par = self.levels[i - 1][0]
            h_chi, w_chi = self.levels[i]
            if (h_chi * w_chi) % h_par != 0:
                raise ValueError(
                    f"divisibility fails at edge {i}: "
                    f"h_{i + 1}*w_{i + 1} = {h_chi * w_chi} "
                    f"is not a multiple of h_{i} = {h_par}"
                )

    @classmethod
    def parse(cls, levels_spec: str, m: int) -> "Tree":
        """Build from a CLI-style spec, e.g. ``Tree.parse("2x3,2x3", 2)``."""
        levels = []
        for part in levels_spec.split(","):
            hw = part.lower().split("x")
            if len(hw) != 2:
                raise ValueError(f"bad level spec {part!r}; expected HxW")
            levels.append((int(hw[0]), int(hw[1])))
        return cls(tuple(levels), m)

    @property
    def d(self) -> int:
        """Number of internal levels = number of edges (edge d = leaf edge)."""
        return len(self.levels)

    def l(self, i: int) -> int:
        """Edge ratio l_i (1-indexed): h_{i+1}w_{i+1}/h_i, and l_d = m."""
        if i == self.d:
            return self.m
        h_par = self.levels[i - 1][0]
        h_chi, w_chi = self.levels[i]
        return (h_chi * w_chi) // h_par

    def N(self, i: int) -> int:
        """Number of columns at level i = w_1 * ... * w_i."""
        return prod(w for _, w in self.levels[:i])

    @property
    def L(self) -> int:
        """Total expansion factor: product of all edge ratios."""
        return prod(self.l(i) for i in range(1, self.d + 1))

    @property
    def n_g(self) -> int:
        """Number of leaf variables the tree generates: h1*w1*L."""
        h1, w1 = self.levels[0]
        return h1 * w1 * self.L


def hw_alignment(tree: Tree, n: int, k: int) -> tuple[int, int, int]:
    """F-axis alignment of At-Most-k/n onto T (spec §6): (k_top, c_T, c_F).

    k_top = ⌈k/L⌉ is the top bound, c_T = k_top·L − k the true-fixed leaf
    dummies (k-alignment), c_F = (n_g − n) − c_T the false-fixed ones
    (n-alignment). Independent of β⃗. Raises ValueError when the requested
    (k, n) is not realizable on this tree. Shared by the generator walk and
    by the solver-free coverage judge in metrics.py.
    """
    n_g, L = tree.n_g, tree.L
    if n > n_g:
        raise ValueError(f"tree generates only n_g={n_g} leaves but n={n}")
    k_top = -(-k // L)  # ceil(k/L): smallest feasible top bound
    k_g = k_top * L
    c_t = k_g - k  # true-fixes (k-alignment; both k and n move)
    c_f = (n_g - n) - c_t  # false-fixes (n-alignment; only n moves)
    if c_f < 0:
        raise ValueError(
            f"cannot realize At-Most-{k}/{n} on this tree: k_g={k_g} needs "
            f"c_T={c_t} true-fixed dummies but only {n_g - n} leaf slots exist"
        )
    return k_top, c_t, c_f


def _conditional_pairwise_at_most(
    cnf: CNF, antecedent: list[int], block: list[int], c: int
) -> None:
    """(antecedent literals) ⇒ At-Most-c over `block`, by conditional pairwise.

    Spec §2.1: one clause (antecedent ∨ ¬x_1 ∨ ... ∨ ¬x_{c+1}) per
    (c+1)-subset of the block. c >= |block| is vacuous (nothing emitted).

    A `CountingCNF` sink takes the arithmetic shortcut (C(|block|, c+1)
    clauses of length |antecedent|+c+1) instead of looping over subsets, so
    spec-default counts stay measurable where materialization would not fit
    in memory (pairwise E6 on wide edges); equality is pinned in pytest.
    """
    if c >= len(block):
        return
    if getattr(cnf, "count_only", False):
        cnf.add_pairwise_at_most(len(antecedent), len(block), c)
        return
    for sub in combinations(block, c + 1):
        cnf.add(antecedent + [-x for x in sub])


def _conditional_counter_at_most(
    cnf: CNF, antecedent: list[int], block: list[int], c: int
) -> None:
    """(antecedent literals) ⇒ At-Most-c over `block`, by a guarded counter.

    The sequential-counter schema of `at_most_k_sequential` [Sinz2005] with
    every clause prefixed by the antecedent literals: when the antecedent
    fails, all clauses are satisfied and the register variables are
    unconstrained; when it holds, the schema is the standard counter. Used
    by the `sub_encoder="counter"` variant of the generator (the U axis of
    spec §4.3 / paper §4.3): same solution set over the targets as the
    pairwise form, polynomial size.
    """
    n = len(block)
    if c >= n:
        return
    if c == 0:
        for x in block:
            cnf.add(antecedent + [-x])
        return
    r = [[cnf.pool.new_aux() for _ in range(c)] for _ in range(n)]
    for i in range(n):
        cnf.add(antecedent + [-block[i], r[i][0]])
    for j in range(1, c):
        cnf.add(antecedent + [-r[0][j]])
    for i in range(1, n):
        for j in range(c):
            cnf.add(antecedent + [-r[i - 1][j], r[i][j]])
        for j in range(1, c):
            cnf.add(antecedent + [-block[i], -r[i - 1][j - 1], r[i][j]])
        cnf.add(antecedent + [-block[i], -r[i - 1][c - 1]])


# Registered sub-encoders: value = (E4-grid encoder, E6/E7 encoder). The
# "hybrid" point keeps the small conditional E4 consequents pairwise (their
# blocks are constant-size on the family's native shapes) and swaps only the
# unconditional wide constraints E6/E7 to the counter — the exact "cheap
# exact sub-encoders for E6" lever named in paper §6.2(c).
_SUB_ENCODERS = {
    "pairwise": (_conditional_pairwise_at_most, _conditional_pairwise_at_most),
    "counter": (_conditional_counter_at_most, _conditional_counter_at_most),
    "hybrid": (_conditional_pairwise_at_most, _conditional_counter_at_most),
}


def _at_most_k_hw(
    cnf: CNF,
    xs: list[int],
    k: int,
    tree: Tree,
    betas: list[int],
    *,
    ceiling_clamp: bool = False,
    sub_encoder: str = "pairwise",
) -> dict | None:
    """Shared walk for E(T, k_top, β⃗) -- spec-beta-spectrum.md §2, all of E1-E7.

    ``betas[i-1] = βᵢ ∈ {0, …, lᵢ−1}`` is the tuning range of edge i (the
    largest offset |δ| a child block may take; zero-based since 2026-12-31,
    matching the paper); every child on edge i gets an order-encoded set
    S(C) of 2βᵢ tuning vars (βᵢ = 0: none -- the Approximate endpoint). k attaches at the top as
    At-Most-k_top over the h1*w1 top-node variables with k_top = ⌈k/L⌉, and
    the (k, n) requested by the caller is reached by fixing c_T = k_top*L − k
    leaf dummies true and c_F = (n_g − n) − c_T leaf dummies false (spec §6;
    raises ValueError when infeasible, e.g. At-Most-25-of-30 on the
    (2,4),(2,2),m=2 model).

    Emitted per edge i, per parent column v / child block C (h = hᵢ, l = lᵢ,
    β = βᵢ, |C| = l·h):
      E1  column order      v_{j+1} ⇒ v_j
      E2  tuning order      s_{j+1} ⇒ s_j
      E3  floor clamp       ¬v₁ ⇒ s_β                         (β ≥ 1)
      E4  bound family      count(v) ≤ a ∧ σ(C) ≤ b ⇒ At-Most-(l·a+b−β)/C
                            for the whole (a, b) grid with 0 ≤ bound < l·h
      E5  ceiling clamp     v_h ⇒ ¬s_{β+1}    (β ≥ 1; OPTIONAL, default OFF)
    and per edge i with βᵢ ≥ 1:
      E6  balance           At-Most-(Nᵢ·βᵢ) over ⋃_C S(C)       (pairwise)
    and at the top:
      E7  exact At-Most-k_top over the top node (pairwise).

    E5 is [Yonekura2023] eq (22)'s direction (ban δ > 0 at full parent) --
    harmless for completeness (spec §8 item 5). The MIRRORED clamp
    (¬v_h ⇒ s_β, banning δ < 0 at full parent) breaks completeness even
    at β⃗ = l⃗−1⃗ and MUST NEVER be emitted -- no flag for it exists on purpose
    (spec §8 item 5's counterexample; pinned in pytest).

    Aux variables are allocated bottom-up: leaf dummies (false-fixes first),
    then per level i = d..1 in reading order per
    column its h column vars followed by its child's 2βᵢ tuning vars, then
    the top node.

    Returns a structure dict (None on the trivial k < 0 / k = 0 / k >= n
    shortcuts): {k_top, k_g, c_T, c_F, leaves, columns, tunings, blocks,
    top}: `columns` maps level i -> list of columns in reading order, each a
    list of h_i var ids top-to-bottom; `tunings` maps level i -> the tuning
    set S(C) of column j's child (empty lists at βᵢ = 0); `blocks` maps
    level i -> the child block of column j (leaf sets at i = d, flattened
    child nodes otherwise); `leaves` is xs plus the appended dummies.
    """
    n = len(xs)
    if k < 0:
        cnf.add([])
        return None
    if k >= n:
        return None
    if k == 0:
        for x in xs:
            cnf.add([-x])
        return None

    d = tree.d
    if len(betas) != d:
        raise ValueError(f"betas has {len(betas)} entries for {d} edges")
    for i in range(1, d + 1):
        if not 0 <= betas[i - 1] <= max(tree.l(i) - 1, 0):
            raise ValueError(
                f"β_{i} = {betas[i - 1]} out of range 0..l_{i}-1 = "
                f"{max(tree.l(i) - 1, 0)}"
            )
    if sub_encoder not in _SUB_ENCODERS:
        raise ValueError(f"unknown sub_encoder {sub_encoder!r}")
    cond_am_e4, cond_am_wide = _SUB_ENCODERS[sub_encoder]
    k_top, c_t, c_f = hw_alignment(tree, n, k)
    k_g = k_top * tree.L
    h1, w1 = tree.levels[0]
    assert k_top <= h1 * w1  # guaranteed by k < n <= n_g

    # Leaf padding (spec §6), false-fixes first.
    leaves = list(xs)
    for _ in range(c_f):
        v = cnf.pool.new_aux()
        cnf.add([-v])
        leaves.append(v)
    for _ in range(c_t):
        v = cnf.pool.new_aux()
        cnf.add([v])
        leaves.append(v)

    # Bottom-up over edges d..1: level-i columns constrain their child block
    # (a level-(i+1) node for i < d, a leaf set for i = d).
    blk = tree.levels[-1][0] * tree.m  # leaf-set size h_d*m
    blocks = [leaves[b * blk : (b + 1) * blk] for b in range(tree.N(d))]
    columns_by_level: dict[int, list[list[int]]] = {}
    tunings_by_level: dict[int, list[list[int]]] = {}
    blocks_by_level: dict[int, list[list[int]]] = {}
    for i in range(d, 0, -1):
        h, w = tree.levels[i - 1]
        l = tree.l(i)
        beta = betas[i - 1]
        n_s = 2 * beta  # |S(C)| per child on this edge
        cols, tuns = [], []
        for _ in range(tree.N(i)):  # interleaved: column vars, then S(C)
            cols.append([cnf.pool.new_aux() for _ in range(h)])
            tuns.append([cnf.pool.new_aux() for _ in range(n_s)])
        columns_by_level[i] = cols
        tunings_by_level[i] = tuns
        blocks_by_level[i] = blocks
        for col, s, block in zip(cols, tuns, blocks, strict=True):
            for j in range(h - 1):  # E1: v_{j+1} -> v_j
                cnf.add([-col[j + 1], col[j]])
            for j in range(n_s - 1):  # E2: s_{j+1} -> s_j
                cnf.add([-s[j + 1], s[j]])
            if beta >= 1:
                cnf.add([col[0], s[beta - 1]])  # E3: ¬v_1 -> s_β
                if ceiling_clamp:  # E5: v_h -> ¬s_{β+1}  (Yonekura's direction)
                    cnf.add([-col[h - 1], -s[beta]])
            # E4 grid: count(v) <= a & σ <= b  =>  At-Most-(l*a + b - β).
            # The ¬v_{a+1} literal is omitted at a = h, ¬s_{b+1} at b = 2β;
            # bounds < 0 (E3 territory) and >= l*h (vacuous) are skipped.
            for a in range(h + 1):
                for b in range(n_s + 1):
                    c = l * a + b - beta
                    if c < 0 or c >= l * h:
                        continue
                    antecedent = []
                    if a < h:
                        antecedent.append(col[a])
                    if b < n_s:
                        antecedent.append(s[b])
                    cond_am_e4(cnf, antecedent, block, c)
        if beta >= 1:  # E6: At-Most-(N_i*β) over the pooled edge tunings
            pooled = [v for s in tuns for v in s]
            cond_am_wide(cnf, [], pooled, tree.N(i) * beta)
        # Regroup columns into their parent nodes: node j at level i is the
        # child block of column j at level i-1 (w columns, flattened).
        blocks = [
            [v for col in cols[j * w : (j + 1) * w] for v in col]
            for j in range(tree.N(i) // w)
        ]

    (top,) = blocks  # the h1*w1 top-node variables
    cond_am_wide(cnf, [], top, k_top)  # E7

    return {
        "k_top": k_top,
        "k_g": k_g,
        "c_T": c_t,
        "c_F": c_f,
        "leaves": leaves,
        "columns": columns_by_level,
        "tunings": tunings_by_level,
        "blocks": blocks_by_level,
        "top": top,
    }


def at_most_k_hw(
    cnf: CNF,
    xs: list[int],
    k: int,
    tree: Tree,
    beta: list[int],
    *,
    ceiling_clamp: bool = False,
    sub_encoder: str = "pairwise",
) -> dict | None:
    """The unified generator E(T, k_top, β⃗) with the tuning dial public (P3).

    ``beta[i-1] = βᵢ ∈ {0, …, lᵢ−1}`` sets the tuning range of edge i (spec §3
    primary form; the normalized β̂/rounding convention is a P4 plotting
    concern, not part of this API). The endpoints reproduce the presets
    CNF-identically -- clause multiset AND variable numbering (pytest pins
    it): β⃗ = 0⃗ ≡ `at_most_k_approximate_hw`, β⃗ = l⃗−1⃗ ≡
    `at_most_k_fractional_hw`. Intermediate points are sound for every β⃗
    (spec Thm 4.2) and their coverage is monotone along the β⃗ lattice
    (spec Prop 3.1, machine-checked in pytest); interior lattice points
    exist iff some lᵢ > 2.

    ``sub_encoder`` fixes how the E4/E6/E7 cardinality consequents are
    encoded (spec §2.1): "pairwise" (default) is the conditional-pairwise
    scheme every prior implementation uses and the one all published counts
    assume; "counter" is the guarded sequential counter [Sinz2005]
    (`_conditional_counter_at_most`), polynomial where wide-edge pairwise
    E6 explodes combinatorially. The parameter is a U-axis (unit
    propagation / size) design choice and never changes the solution set
    over the targets (paper §4.3; pinned in pytest by projected-model-set
    and profile-coverage equality across the P6 matrix).

    See `_at_most_k_hw` for the clause schema, allocation order, and the
    returned structure dict; `ceiling_clamp` adds E5 per tuned block
    (harmless, default OFF -- spec §8 item 5).
    """
    return _at_most_k_hw(cnf, xs, k, tree, list(beta),
                         ceiling_clamp=ceiling_clamp,
                         sub_encoder=sub_encoder)


def at_most_k_approximate_hw(
    cnf: CNF, xs: list[int], k: int, tree: Tree
) -> dict | None:
    """Approximate At-Most-k on an arbitrary admissible h x w tree.

    E(T, k_top, 0⃗): the [Nishimura2023] h x w model, clause-for-clause
    (spec Prop 5.1, verified in P1 against the published sizes). Sound for every admissible tree
    (spec Thm 4.2); incomplete in general -- that is the "approximate"
    trade. See _at_most_k_hw for the mechanics and the structure dict.
    """
    return _at_most_k_hw(cnf, xs, k, tree, [0] * tree.d)


def at_most_k_fractional_hw(
    cnf: CNF, xs: list[int], k: int, tree: Tree, *, ceiling_clamp: bool = False
) -> dict | None:
    """Exact Fractional At-Most-k on an arbitrary admissible h x w tree (P2).

    E(T, k_top, l⃗−1⃗): full-range tuning βᵢ = lᵢ−1 on every edge. Sound (spec
    Thm 4.2) and COMPLETE (spec Thm 4.3): its models project onto exactly
    the target assignments with <= k trues, i.e. coverage = 1.0 -- enforced
    by enumeration over the P2 test matrix. On uniform trees this realizes
    the generalized fine-tuning of [TanakaD03] (spec §7); at (hᵢ,wᵢ) = (2,2), m = 2 with the U-axis
    substitutions of spec §8 with [Yonekura2023]; per block it emits exactly
    `fractional_block_4`'s 25 clauses at (h,l,β) = (2,2,1) (pytest pins the
    identity, including variable numbering).

    ceiling_clamp=True adds E5 (v_h ⇒ ¬s_{β+1}, [Yonekura2023] eq (22)): one
    clause per tuned block, harmless for soundness AND completeness -- it
    only prunes redundant tuning witnesses (spec §8 item 5). Default OFF. The mirrored variant
    (¬v_h ⇒ s_β) would BREAK completeness and is deliberately not
    available; see _at_most_k_hw.
    """
    betas = [max(tree.l(i) - 1, 0) for i in range(1, tree.d + 1)]
    return _at_most_k_hw(cnf, xs, k, tree, betas, ceiling_clamp=ceiling_clamp)


# --------------------------------------------------------------------------
# Family encoding 2: Fractional 4-var block (exact via fine-tuning vars)
# [Yonekura2023].
#
# A single block constrains 4 target/child variables via:
#   - 2 'prop' parent vars  p0, p1   (order-encoded: p1 -> p0)
#   - 2 'adjr' adjuster vars a0, a1  (order-encoded: a1 -> a0)
# The propagation realizes "j parents true + adjr offset -> AtMost-(2j + offset)"
# on the 4 children, with the following achievable bounds:
#
#   (j, a0, a1)   -> tightest bound on children
#   (0, T, F)     ->  0   (a0 is forced when p0=F: clause "p0 V a0")
#   (0, T, T)     ->  1
#   (1, F, F)     ->  1
#   (1, T, F)     ->  2
#   (1, T, T)     ->  3
#   (2, F, F)     ->  3
#   (2, T, *)     ->  4   (unconstrained)
#
# So bounds {0,1,2,3,4} are all expressible -- the block is complete on 4
# variables. This is the "Local-Propagation unit" that makes Fractional exact.
#
# Counts (no fixing): 4 aux + 1 (prop OE) + 1 (adjr OE) + 1 (force a0)
#   + 4 (AM0 per child) + 6 (AM1 from p0) + 6 (AM1 from p1+a0)
#   + 4 (AM2 from p1+a1) + 1 (AM3 from p1) + 1 (AM3 from a0)
#   = 25 clauses, 4 aux. (Single block; cascades multiply.)
#
# Session-10 re-reading: these 25 clauses are EXACTLY spec E1+E2+E3+E4 at
# (h, l, β) = (2, 2, 1) — so this block doubles as the per-block reference
# CNF for at_most_k_fractional_hw (pytest pins the identity).
# --------------------------------------------------------------------------
def fractional_block_4(
    cnf: CNF,
    children: list[int],
    *,
    parent: tuple[int, int] | None = None,
    adjuster: tuple[int, int] | None = None,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Add a single 4-variable Fractional Encoding block on `children`.

    Returns (parent_pair, adjuster_pair) so callers can connect this block
    into a cascade (the parent_pair from a child block becomes the leaves
    of its parent block). If `parent`/`adjuster` are None, fresh aux vars
    are allocated.
    """
    if len(children) != 4:
        raise ValueError(f"fractional_block_4 needs exactly 4 children, got {len(children)}")

    if parent is None:
        p0 = cnf.pool.new_aux(); p1 = cnf.pool.new_aux()
    else:
        p0, p1 = parent
    if adjuster is None:
        a0 = cnf.pool.new_aux(); a1 = cnf.pool.new_aux()
    else:
        a0, a1 = adjuster

    # Order encodings
    cnf.add([-p1, p0])  # p1 -> p0
    cnf.add([-a1, a0])  # a1 -> a0
    # Forced: ¬p0 -> a0  (a0 must be true when no parent is true)
    cnf.add([p0, a0])

    # ¬p0 & ¬a1 -> AM0/children: per-child  (p0 V a1 V ¬c)
    for c in children:
        cnf.add([p0, a1, -c])
    # ¬p0 -> AM1/children: per 2-subset
    for pair in combinations(children, 2):
        cnf.add([p0, -pair[0], -pair[1]])
    # ¬p1 & ¬a0 -> AM1/children: per 2-subset
    for pair in combinations(children, 2):
        cnf.add([p1, a0, -pair[0], -pair[1]])
    # ¬p1 & ¬a1 -> AM2/children: per 3-subset
    for trip in combinations(children, 3):
        cnf.add([p1, a1, -trip[0], -trip[1], -trip[2]])
    # ¬p1 -> AM3/children
    cnf.add([p1, -children[0], -children[1], -children[2], -children[3]])
    # ¬a0 -> AM3/children
    cnf.add([a0, -children[0], -children[1], -children[2], -children[3]])

    return (p0, p1), (a0, a1)


# Lookup table: (p0, p1, a0, a1) state achieving each AtMost-k on 4 children.
# Values are {-1, +1}, ready to be appended as unit clauses (negate to forbid,
# positive to assert). Picked from the achievable-bounds table above; for k=4
# the prop is fixed but the adjusters are left free.
_FRACTIONAL_4_FIX = {
    0: (-1, -1, +1, -1),   # j=0, a0=T, a1=F
    1: (-1, -1, +1, +1),   # j=0, a0=T, a1=T
    2: (+1, -1, +1, -1),   # j=1, a0=T, a1=F
    3: (+1, -1, +1, +1),   # j=1, a0=T, a1=T
    4: (+1, +1,  0,  0),   # j=2, adjr free  (0 means "no unit clause")
}


def at_most_k_fractional(cnf: CNF, xs: list[int], k: int) -> None:
    """Encode AtMost-k on n=4 target variables via one Fractional block.

    Adds the Fractional propagation block on the 4 targets, then fixes
    (prop, adjr) to the state that yields the desired bound k. The block
    is *exact* on n=4 -- coverage = 1.0 for any k in {0,...,4}.

    This is the building block for the cascade (next-session work); on its
    own it is not competitive with the baselines for n=4, but it validates
    the construction.
    """
    n = len(xs)
    if k < 0:
        cnf.add([]); return
    if k >= n:
        return
    if n != 4:
        raise NotImplementedError(
            "at_most_k_fractional currently only supports n=4 "
            "(the 4-var Fractional block). Cascade for n>4 is next-session work."
        )

    (p0, p1), (a0, a1) = fractional_block_4(cnf, xs)
    fix = _FRACTIONAL_4_FIX[k]
    for var, sign in zip((p0, p1, a0, a1), fix):
        if sign != 0:
            cnf.add([sign * var])


# --------------------------------------------------------------------------
# Registry so the CLI / sweeps can refer to encoders by name.
# --------------------------------------------------------------------------
ENCODERS = {
    "pairwise": at_most_k_pairwise,
    "sequential": at_most_k_sequential,
    "approximate": at_most_k_approximate,
    "approximate_hw": at_most_k_approximate_hw,
    "fractional": at_most_k_fractional,
    "fractional_hw": at_most_k_fractional_hw,
    "hw": at_most_k_hw,  # the dial: needs tree= and beta= (CLI --tree/--m/--beta)
}


def encode(name: str, n: int, k: int, **kwargs) -> tuple[CNF, list[int]]:
    """Build a fresh CNF with n targets and apply named encoder for At-Most-k."""
    if name not in ENCODERS:
        raise KeyError(f"unknown encoder {name!r}; have {sorted(ENCODERS)}")
    cnf, xs = new_target_cnf(n)
    ENCODERS[name](cnf, xs, k, **kwargs)
    return cnf, xs


# --------------------------------------------------------------------------
# TODO (development plan):
#   - P4: measurement campaign — (literals, coverage) Pareto fronts over the
#         β⃗ lattice (E1: the l>2 dividend), opening-order paths (E2),
#         published-numbers regression table (E3). Use `at_most_k_hw` +
#         metrics.coverage_sampling_{approx,solver} for n beyond enumeration.
#   (α / free splitting are parked; see plan §"Final goal".)
# --------------------------------------------------------------------------
