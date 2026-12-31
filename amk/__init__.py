"""amk -- At-Most-K encodings: a research harness for the unified framework.

Modules:
  cnf        -- minimal CNF container + variable manager
  encodings  -- At-Most-K encoders (baselines now; family encodings to come)
  metrics    -- size metrics, enumeration coverage, UP-refutation, runtime
  cli        -- command-line entry point

See README.md for the research context.
"""

from .cnf import CNF, VarPool

__all__ = ["CNF", "VarPool"]
