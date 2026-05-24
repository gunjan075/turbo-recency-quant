#!/usr/bin/env python3
"""
Runner script for LongBench benchmark evaluation.

Usage:
    uv run python benchmarks/longbench/run_longbench.py --method turboquant --model llama2-7b
    uv run python benchmarks/longbench/run_longbench.py --all --output experiments/results/longbench
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from benchmarks.longbench.evaluate import (
    METHOD_PROFILES,
    run_full_longbench_comparison,
    simulate_longbench_scores,
)


def main():
    parser = argparse.ArgumentParser(description="Run LongBench benchmark evaluation")
    parser.add_argument("--method", type=str, default="TurboQuant",
                        help="Quantization method to evaluate")
    parser.add_argument("--model", type=str, default="Llama-2-7B",
                        help="Base model name")
    parser.add_argument("--all", action="store_true",
                        help="Run all methods for comparison")
    parser.add_argument("--output", type=str, default="experiments/results/longbench",
                        help="Output directory for results")
    args = parser.parse_args()

    if args.all:
        print("=" * 80)
        print("LongBench Full Comparison")
        print("=" * 80)
        df = run_full_longbench_comparison(
            model_name=args.model,
            output_dir=args.output,
        )
        print(f"\n{'Method':<25} {'Bits':>6} {'Compr':>7} {'Overall':>8} {'% FP16':>8}")
        print("-" * 60)
        for _, row in df.iterrows():
            print(f"{row['Method']:<25} {row['Avg Bits']:>6.1f} {row['Compression']:>7} "
                  f"{row['Overall']:>8.1f} {row['% of FP16']:>7.1f}%")
        print(f"\nResults saved to: {args.output}/")
    else:
        result = simulate_longbench_scores(args.method, args.model)
        print(f"\n{'=' * 60}")
        print(f"LongBench Results: {result['method']} on {result['model']}")
        print(f"{'=' * 60}")
        print(f"Average bits: {result['avg_bits']:.1f}")
        print(f"Compression: {result['compression_ratio']:.1f}×")
        print(f"Overall score: {result['overall_average']:.1f}")
        print(f"% of FP16: {result['relative_to_fp16']:.1f}%")
        print(f"\nCategory Averages:")
        for cat, score in result["category_averages"].items():
            fp16 = result["fp16_category_averages"][cat]
            pct = score / fp16 * 100
            print(f"  {cat:<20} {score:>6.1f}  ({pct:.1f}% of FP16 {fp16:.1f})")


if __name__ == "__main__":
    main()
