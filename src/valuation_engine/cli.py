"""CLI entry point for the Illiquid Asset Valuation & Uncertainty Calibration engine."""

from __future__ import annotations

import argparse
import json

from src.valuation_engine.pipeline import run_end_to_end


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yubi-valuate",
        description="Illiquid Fixed-Income Valuation & Mondrian Conformal Uncertainty Calibration",
    )
    parser.add_argument("--n-bonds", type=int, default=1500, help="Total synthetic bonds to simulate")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for reports and CSVs")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run extended latency benchmark iterations (15 passes)",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    iters = 15 if args.benchmark else 5
    summary = run_end_to_end(
        n_bonds=args.n_bonds,
        seed=args.seed,
        output_dir=args.output_dir,
        benchmark_iters=iters,
    )
    print(json.dumps(summary, indent=2))
    if not summary["test_metrics"]["invariants"]["all_passed"]:
        raise SystemExit(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
