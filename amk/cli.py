"""Command-line entry point for the amk harness.

Examples:
  python -m amk.cli list
  python -m amk.cli measure --encoder sequential --n 16 --k 8
  python -m amk.cli measure --encoder pairwise --n 12 --k 6 --no-coverage
  python -m amk.cli measure --encoder approximate_hw --n 10 --k 5 --tree 2x3 --m 2
  python -m amk.cli measure --encoder hw --n 12 --k 6 --tree 2x1,2x3 --m 2 --beta 1,0
  python -m amk.cli measure --encoder hw --n 16 --k 8 --tree 2x2,2x2 --m 2 \
      --beta 0,0 --coverage-sampling direct --samples 10000 --seed 0
  python -m amk.cli dimacs  --encoder sequential --n 8 --k 3
"""
from __future__ import annotations

import argparse
import json

from .encodings import ENCODERS, Tree, encode
from .metrics import report

_TREE_ENCODERS = ("approximate_hw", "fractional_hw", "hw")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="amk", description="At-Most-K encoding harness")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="list available encoders")

    m = sub.add_parser("measure", help="encode and print metrics (+coverage)")
    m.add_argument("--encoder", required=True, choices=sorted(ENCODERS))
    m.add_argument("--n", type=int, required=True, help="number of target variables")
    m.add_argument("--k", type=int, required=True, help="at-most bound K")
    m.add_argument("--no-coverage", action="store_true",
                   help="skip enumeration coverage (no solver / large n)")
    m.add_argument("--coverage-sampling", choices=("direct", "solver"),
                   help="Monte-Carlo coverage instead of enumeration: 'direct' "
                        "= solver-free judge (β⃗=0⃗ tree encodings only), "
                        "'solver' = one solver call per sample (any encoder)")
    m.add_argument("--samples", type=int, default=10000,
                   help="sample count for --coverage-sampling (default 10000)")
    m.add_argument("--seed", type=int, default=0,
                   help="RNG seed for --coverage-sampling (default 0)")

    d = sub.add_parser("dimacs", help="print DIMACS CNF")
    d.add_argument("--encoder", required=True, choices=sorted(ENCODERS))
    d.add_argument("--n", type=int, required=True)
    d.add_argument("--k", type=int, required=True)

    for sp in (m, d):
        sp.add_argument("--tree", help="h x w tree levels for the *_hw/hw "
                                       "encoders, e.g. 2x3,2x2 (top level first)")
        sp.add_argument("--m", type=int, help="leaf parameter m for --tree")
        sp.add_argument("--beta", help="per-edge tuning ranges β⃗ for the hw "
                                       "encoder, e.g. 1,0 (edge 1 first; "
                                       "0 <= β_i <= l_i - 1; 0 = no fine-tuning)")

    args = p.parse_args(argv)

    if args.cmd == "list":
        print("\n".join(sorted(ENCODERS)))
        return 0

    kwargs = {}
    betas = None
    if args.tree is not None:
        if args.m is None:
            p.error("--tree requires --m")
        kwargs["tree"] = Tree.parse(args.tree, args.m)
    elif args.encoder in _TREE_ENCODERS:
        p.error(f"{args.encoder} requires --tree and --m")
    if args.beta is not None:
        if args.encoder != "hw":
            p.error("--beta only applies to the hw encoder (approximate_hw "
                    "and fractional_hw fix β⃗ themselves)")
        betas = [int(b) for b in args.beta.split(",")]
        kwargs["beta"] = betas
    elif args.encoder == "hw":
        p.error("hw requires --beta (e.g. --beta 1,0; use 0,... for the "
                "Approximate endpoint, l_1-1,...,l_d-1 for the Fractional one)")

    cnf, _xs = encode(args.encoder, args.n, args.k, **kwargs)

    if args.cmd == "measure":
        sampling = args.coverage_sampling
        if sampling == "direct" and not (
            args.encoder == "approximate_hw"
            or (args.encoder == "hw" and betas is not None and set(betas) == {0})
        ):
            p.error("--coverage-sampling direct judges the β⃗=0⃗ encoding only; "
                    "use it with approximate_hw or hw --beta 0,...,0 "
                    "(anything else needs --coverage-sampling solver)")
        out = {"encoder": args.encoder,
               **report(cnf, args.n, args.k,
                        with_coverage=not args.no_coverage,
                        sample_method=sampling,
                        samples=args.samples,
                        seed=args.seed,
                        tree=kwargs.get("tree"))}
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "dimacs":
        print(cnf.to_dimacs(), end="")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
