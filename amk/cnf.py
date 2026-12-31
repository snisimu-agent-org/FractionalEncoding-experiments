"""Minimal CNF container and variable pool.

A clause is a list[int] of DIMACS literals (positive var, negative ¬var).
Variables are 1-indexed. Target variables are allocated first (1..n) so that
projecting a solver model onto the targets is just the first n entries.
"""
from __future__ import annotations

from dataclasses import dataclass, field


class VarPool:
    """Hands out fresh variable ids, tracking which are targets vs auxiliary."""

    def __init__(self) -> None:
        self._next = 1
        self.targets: list[int] = []
        self.aux: list[int] = []

    def new_target(self) -> int:
        v = self._next
        self._next += 1
        self.targets.append(v)
        return v

    def new_aux(self) -> int:
        v = self._next
        self._next += 1
        self.aux.append(v)
        return v

    @property
    def n_vars(self) -> int:
        return self._next - 1


@dataclass
class CNF:
    """A CNF formula plus the variable pool that produced it."""

    pool: VarPool = field(default_factory=VarPool)
    clauses: list[list[int]] = field(default_factory=list)

    def add(self, clause: list[int]) -> None:
        self.clauses.append(list(clause))

    # --- size metrics -----------------------------------------------------
    @property
    def n_clauses(self) -> int:
        return len(self.clauses)

    @property
    def n_vars(self) -> int:
        return self.pool.n_vars

    @property
    def n_aux(self) -> int:
        return len(self.pool.aux)

    @property
    def n_literals(self) -> int:
        return sum(len(c) for c in self.clauses)

    def metrics(self) -> dict[str, int]:
        return {
            "vars": self.n_vars,
            "aux": self.n_aux,
            "clauses": self.n_clauses,
            "literals": self.n_literals,
        }

    # --- export -----------------------------------------------------------
    def to_dimacs(self) -> str:
        lines = [f"p cnf {self.n_vars} {self.n_clauses}"]
        lines += [" ".join(map(str, c)) + " 0" for c in self.clauses]
        return "\n".join(lines) + "\n"


class CountingCNF(CNF):
    """A CNF sink that records size metrics without materializing clauses.

    Runs the SAME generator code as `CNF` (variable allocation included) but
    stores nothing, so spec-default pairwise counts can be taken on
    instances whose clause sets are far too large to build (e.g. pairwise
    E6 at C(28,15) ≈ 37M clauses). The only generator-side cooperation is
    `_conditional_pairwise_at_most`'s arithmetic shortcut, which calls
    `add_pairwise_at_most` instead of looping over subsets; equality with
    materialized counts is pinned in pytest.
    """

    count_only = True

    def __init__(self, pool: VarPool | None = None) -> None:
        super().__init__(pool=pool if pool is not None else VarPool())
        self._n_clauses = 0
        self._n_literals = 0

    def add(self, clause: list[int]) -> None:
        self._n_clauses += 1
        self._n_literals += len(clause)

    def add_pairwise_at_most(self, n_antecedent: int, n_block: int,
                             c: int) -> None:
        """Count the C(n_block, c+1) clauses of a symmetric At-Most-c."""
        from math import comb

        if c >= n_block:
            return
        n_cl = comb(n_block, c + 1)
        self._n_clauses += n_cl
        self._n_literals += n_cl * (n_antecedent + c + 1)

    @property
    def n_clauses(self) -> int:
        return self._n_clauses

    @property
    def n_literals(self) -> int:
        return self._n_literals

    def to_dimacs(self) -> str:  # pragma: no cover - guard
        raise TypeError("CountingCNF stores no clauses")
