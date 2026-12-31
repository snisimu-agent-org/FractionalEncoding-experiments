"""External CNF oracle: [Nishimura2023]'s own generator, ported line-faithful.

`approxOrderWith` (ref/ApproximateAtMostK-PoS2023/src/Encoding.hs, commit
2886eb6a -- see PROVENANCE.md) is the paper's Approximate encoder with the
binomial sub-encoder, i.e. spec E1 + E4|β=1 + E7. The port below mirrors the
Haskell clause-by-clause AND clause-ORDER-by-clause-order:

    cnfTop ++ (cnfOrder ++ cnfAtMost) ++ cnfX

with `labeling`'s lexicographic column paths, `binomial`'s (k+1)-subset
enumeration, and `strDIMACSwithTrue`'s variable numbering (targets X i -> i,
aux P(is,j) -> n + first-occurrence index + 1, scanning clauses left to
right). Mixed-l⃗ trees have no other second implementation
pinning their β⃗ = 0⃗ CNF.

The identity is checked as a clause MULTISET under the variable bijection
induced by the structure dict (his numbering is top-down first-occurrence,
ours is bottom-up allocation -- the multisets must coincide after mapping
P(is,j) to our columns[len(is)][lex-rank(is)][j-1]). His generator has no
§6 padding, so instances here are unpadded (c_T = c_F = 0); padded CNFs are
pinned by the alignment tests.
"""
from __future__ import annotations

from itertools import combinations
from math import prod

from amk.encodings import Tree, at_most_k_approximate_hw, new_target_cnf


# --- the port -----------------------------------------------------------------

def _binomial(lits, k):
    """Conventional/Binomial.hs: At-Most-k over positive literal list `lits`
    = one all-negated clause per (k+1)-subset, in `combinations` order.
    (The Haskell `length xs - 1 == k` special case emits the same single
    clause `combinations` would.)"""
    neg = [(not s, v) for s, v in lits]
    return [list(c) for c in combinations(neg, k + 1)]


def _labeling(hws):
    """Lib.hs `labeling`: all column paths with their heights, level by
    level, lexicographic within a level: [([i1..ii], h_i)]."""
    levels = [[((), 0)]]
    for h, w in hws:
        levels.append([(is_ + (i,), h)
                       for is_, _ in levels[-1] for i in range(1, w + 1)])
    return [x for lvl in levels[1:] for x in lvl]


def approx_order_with(hws, m, k_top):
    """Verbatim-order port of Encoding.hs `approxOrderWith atMost=binomial`.

    Returns the symbolic clause list; vars are ('X', i) targets and
    ('P', is_path, j) column vars. Requires the tree to be admissible
    (his `div` silently floors non-divisible shapes; ours are exact).
    """
    def p(is_, j):
        return (True, ('P', tuple(is_), j))

    h1, w1 = hws[0]
    cnf = _binomial([p([i], j) for i in range(1, w1 + 1)
                     for j in range(1, h1 + 1)], k_top)          # cnfTop
    labels = _labeling(hws)
    for is_, h in labels:                                        # cnfOrder
        for j in range(2, h + 1):
            cnf.append([(False, ('P', is_, j)), (True, ('P', is_, j - 1))])
    for is_, h in labels:                                        # cnfAtMost
        children = [(is2, h2) for is2, h2 in labels if is2[:-1] == is_]
        ps = [p(is2, j) for is2, h2 in children for j in range(1, h2 + 1)]
        hp = children[0][1] if children else 1
        wp = len(children)
        for j in range(1, h + 1):
            for cl in _binomial(ps, (hp * wp * (j - 1)) // h):
                cnf.append([p(is_, j)] + cl)
    h_leaf = hws[-1][0]                                          # cnfX
    w_all = prod(w for _, w in hws)
    blk = h_leaf * m
    leaf_paths = [is_ for is_, _ in labels if len(is_) == len(hws)]
    for b, is_ in enumerate(leaf_paths):
        xs = [(True, ('X', i)) for i in range(b * blk + 1, (b + 1) * blk + 1)]
        for j in range(1, h_leaf + 1):
            for cl in _binomial(xs, ((j - 1) * blk) // h_leaf):
                cnf.append([p(is_, j)] + cl)
    return cnf


def str_dimacs_numbering(cnf_sym, n):
    """Lib.hs `strDIMACSwithTrue`: X i -> i; aux -> n + 1 + index in order
    of first occurrence over the clause list (clauses left to right)."""
    order = {}
    for cl in cnf_sym:
        for _, v in cl:
            if v[0] != 'X' and v not in order:
                order[v] = n + 1 + len(order)
    return [[(1 if s else -1) * (v[1] if v[0] == 'X' else order[v])
             for s, v in cl] for cl in cnf_sym], order


# --- the identity harness -----------------------------------------------------

def _lex_rank(is_path, hws):
    r = 0
    for depth, idx in enumerate(is_path):
        r = r * hws[depth][1] + (idx - 1)
    return r


def _canon(clauses):
    return sorted(tuple(sorted(c)) for c in clauses)


# Unpadded instances: n = n_g, k = k_top * L. Deep uniform (the published
# §3.1 model), both mixed l⃗ orientations, uniform (3,3) shape, wide top, unary
# columns -- the mixed ones are the point of this oracle.
ORACLE_MATRIX = [
    (((2, 2), (2, 2)), 2, 2),   # n=16, k=8; published sizes 12/58/168
    (((2, 1), (2, 3)), 2, 1),   # n=12, k=6; l⃗ = (3,2)
    (((2, 1), (2, 2)), 3, 1),   # n=12, k=6; l⃗ = (2,3)
    (((3, 3),), 3, 2),          # n=27, k=6; uniform (3,3)
    (((2, 3),), 2, 3),          # n=12, k=6; wide top
    (((1, 2), (1, 3)), 2, 1),   # n=12, k=6; unary columns
]


def test_oracle_reproduces_published_sizes():
    # Self-check of the port before it is trusted as an oracle: the §3.1
    # instance's sizes, straight from the ported generator.
    cnf_sym = approx_order_with(((2, 2), (2, 2)), 2, 2)
    numbered, order = str_dimacs_numbering(cnf_sym, 16)
    assert len(order) == 12
    assert len(numbered) == 58
    assert sum(len(c) for c in numbered) == 168


def test_oracle_matches_generator_on_matrix():
    for hws, m, k_top in ORACLE_MATRIX:
        tree = Tree(hws, m)
        n, k = tree.n_g, k_top * tree.L
        cnf, xs = new_target_cnf(n)
        info = at_most_k_approximate_hw(cnf, xs, k, tree)
        assert (info["k_top"], info["c_T"], info["c_F"]) == (k_top, 0, 0)

        cnf_sym = approx_order_with(hws, m, k_top)
        # bijection: X i -> i, P(is,j) -> our column var at the same spot
        mapped = []
        seen = {}
        for cl in cnf_sym:
            out = []
            for s, v in cl:
                if v[0] == 'X':
                    ours = v[1]
                else:
                    _, is_, j = v
                    ours = info["columns"][len(is_)][_lex_rank(is_, hws)][j - 1]
                    seen[v] = ours
                out.append(ours if s else -ours)
            mapped.append(out)
        # the bijection is total and injective onto our aux pool
        assert sorted(seen.values()) == sorted(cnf.pool.aux), (hws, m)
        assert len(set(seen.values())) == len(seen)
        # THE identity: clause multisets coincide under the bijection
        assert _canon(mapped) == _canon(cnf.clauses), (hws, m, k_top)


def test_oracle_numbering_is_first_occurrence():
    # strDIMACSwithTrue numbers aux top-down (cnfTop first): on the deep
    # 16 model the first four aux are the top node's columns in
    # column-major order p[1]1, p[1]2, p[2]1, p[2]2 -> 17..20.
    cnf_sym = approx_order_with(((2, 2), (2, 2)), 2, 2)
    _, order = str_dimacs_numbering(cnf_sym, 16)
    assert order[('P', (1,), 1)] == 17
    assert order[('P', (1,), 2)] == 18
    assert order[('P', (2,), 1)] == 19
    assert order[('P', (2,), 2)] == 20
    assert sorted(order.values()) == list(range(17, 29))
