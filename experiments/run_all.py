#!/usr/bin/env python3
"""
Run all TurboQuant experiments and generate results.

Usage:
    uv run python experiments/run_all.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Add project paths
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(project_root))

from benchmarks.longbench.evaluate import run_full_longbench_comparison
from benchmarks.needle_haystack.evaluate import run_full_niah_comparison
from benchmarks.mobile.latency_benchmark import run_mobile_benchmark


def main():
    results_dir = project_root / "experiments" / "results"

    print("=" * 80)
    print("TurboQuant — Full Experiment Suite")
    print("=" * 80)

    # 1. LongBench
    print("\n" + "=" * 60)
    print("1. LongBench Benchmark")
    print("=" * 60)
    lb_dir = str(results_dir / "longbench")
    lb_df = run_full_longbench_comparison(output_dir=lb_dir)
    print(f"\n{'Method':<25} {'Bits':>6} {'Compr':>7} {'Overall':>8} {'% FP16':>8}")
    print("-" * 60)
    for _, row in lb_df.iterrows():
        print(f"{row['Method']:<25} {row['Avg Bits']:>6.1f} {row['Compression']:>7} "
              f"{row['Overall']:>8.1f} {row['% of FP16']:>7.1f}%")

    # 2. Needle-in-a-Haystack
    print("\n" + "=" * 60)
    print("2. Needle-in-a-Haystack Benchmark")
    print("=" * 60)
    niah_dir = str(results_dir / "needle_haystack")
    niah_df = run_full_niah_comparison(output_dir=niah_dir)
    print(f"\n{'Method':<25} {'Overall':>8} {'Min':>6} {'Max':>6}")
    print("-" * 50)
    for _, row in niah_df.iterrows():
        print(f"{row['Method']:<25} {row['Overall Acc.']:>7.1f}% {row['Min Acc.']:>5.1f}% {row['Max Acc.']:>5.1f}%")

    # 3. Mobile Latency
    print("\n" + "=" * 60)
    print("3. Mobile Latency Benchmark (Snapdragon 8 Gen 3)")
    print("=" * 60)
    mobile_dir = str(results_dir / "mobile")
    mobile_df = run_mobile_benchmark(output_dir=mobile_dir)
    # Show summary for 32K context
    summary = mobile_df[mobile_df["seq_len"] == 32768]
    if not summary.empty:
        print(f"\n{'Method':<20} {'Latency (ms)':>12} {'Tokens/s':>10} {'KV Cache (MB)':>14}")
        print("-" * 60)
        for _, row in summary.iterrows():
            print(f"{row['method']:<20} {row['per_token_ms']:>12.2f} "
                  f"{row['tokens_per_second']:>10.1f} {row['kv_cache_mb']:>14.1f}")

    print("\n" + "=" * 80)
    print("All results saved to: experiments/results/")
    print("=" * 80)

    # 4. Generate figures
    print("\n" + "=" * 60)
    print("4. Generating Paper Figures")
    print("=" * 60)
    try:
        from experiments.analysis.generate_figures import generate_all_figures
        generate_all_figures()
    except ImportError as e:
        print(f"  Warning: Could not generate figures: {e}")
        print("  Run: uv run python experiments/analysis/generate_figures.py")


if __name__ == "__main__":
    main()
