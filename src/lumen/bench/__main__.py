"""``python -m lumen.bench``: run the benchmark, write results, apply the threshold gate."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from lumen.bench.run import BenchOptions, gate, run


def parse(argv: list[str]) -> tuple[BenchOptions, bool]:
    parser = argparse.ArgumentParser(prog="python -m lumen.bench", description=__doc__)
    parser.add_argument(
        "--quick", action="store_true", help="tiny smoke run; writes to --out (default benchmarks/quick)"
    )
    parser.add_argument("--out", type=Path, default=None, help="directory for results.json and RESULTS.md")
    parser.add_argument("--bundle", type=Path, default=None, help="where to write the model bundle")
    parser.add_argument("--holdout", default="crack", help="defect type held out of the CNN's training data")
    parser.add_argument(
        "--offline", action="store_true", help="never download weights (random-init fallback if absent)"
    )
    parser.add_argument("--check-only", action="store_true", help="apply the gate to existing results")
    args = parser.parse_args(argv)
    out = args.out or (Path("benchmarks/quick") if args.quick else Path("benchmarks"))
    bundle = args.bundle or (out / "bundle" if args.quick else Path("artifacts/models"))
    return BenchOptions(
        out_dir=out,
        bundle_dir=bundle,
        readme=None if args.quick or args.out else Path("README.md"),
        holdout=args.holdout,
        quick=args.quick,
        allow_download=not args.offline,
    ), args.check_only


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    options, check_only = parse(sys.argv[1:] if argv is None else argv)
    if not check_only:
        results = run(options)
        print(f"wrote {options.out_dir / 'results.json'} in {results['meta']['total_seconds']:.1f} s")
    if options.quick:
        return 0
    return 0 if gate(options) else 1


if __name__ == "__main__":
    sys.exit(main())
