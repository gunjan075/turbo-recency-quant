#!/usr/bin/env python3
"""
Runner script for Needle-in-a-Haystack (NIAH) benchmark.

Usage:
    uv run python benchmarks/needle_haystack/run_niah.py --method turboquant
    uv run python benchmarks/needle_haystack/run_niah.py --all --output experiments/results/needle_haystack
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from benchmarks.needle_haystack.evaluate import (
    NIAH_METHOD_PROFILES,
    NIAHConfig,
    run_full_niah_comparison,
    run_niah_evaluation,
)


def main():
    parser = argparse.ArgumentParser(description="Run Needle-in-a-Haystack evaluation")
    parser.add_argument("--method", type=str, default="TurboQuant")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--output", type=str, default="experiments/results/needle_haystack")
    parser.add_argument("--max-context", type=int, default=131072,
                        help="Maximum context length")
    args = parser.parse_args()

    config = NIAHConfig()
    config.context_lengths = [l for l in config.context_lengths if l <= args.max_context]

    if args.all:
        print("=" * 80)
        print("Needle-in-a-Haystack Full Comparison")
        print("=" * 80)
        df = run_full_niah_comparison(config=config, output_dir=args.output)
        print(f"\n{'Method':<25} {'Overall':>8} {'Min':>6} {'Max':>6}")
        print("-" * 50)
        for _, row in df.iterrows():
            print(f"{row['Method']:<25} {row['Overall Acc.']:>7.1f}% {row['Min Acc.']:>5.1f}% {row['Max Acc.']:>5.1f}%")
        print(f"\nResults saved to: {args.output}/")
    else:
        result = run_niah_evaluation(args.method, config)
        print(f"\n{'=' * 60}")
        print(f"NIAH Results: {result['method']}")
        print(f"{'=' * 60}")
        print(f"Overall accuracy: {result['overall_accuracy']:.1f}%")
        print(f"Range: {result['min_accuracy']:.1f}% - {result['max_accuracy']:.1f}%")
        print(f"\nPer-length averages:")
        for ctx_len, avg in result["length_averages"].items():
            print(f"  {ctx_len // 1024:>4}K tokens: {avg:.1f}%")


if __name__ == "__main__":
    main()
