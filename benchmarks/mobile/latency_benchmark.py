#!/usr/bin/env python3
"""
Mobile latency benchmark for TurboQuant.

Estimates inference latency on mobile hardware targets for different
quantization methods, modeling:
- KV cache dequantization overhead
- Memory bandwidth utilization
- End-to-end attention computation time
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from turboquant.mobile_kernels import HARDWARE_PROFILES, MobileKernelSimulator, MobileTarget
from turboquant.quantizer import BitWidth


def estimate_mobile_latency(
    method: str,
    target: MobileTarget,
    seq_len: int = 4096,
    head_dim: int = 128,
    n_heads: int = 32,
    n_layers: int = 32,
    batch_size: int = 1,
) -> dict:
    """
    Estimate per-token generation latency on a mobile target.

    Models the full decode step: all layers' attention + dequantization.
    """
    sim = MobileKernelSimulator(target)

    # Define element distribution per method
    method_configs = {
        "FP16": {BitWidth.FP16: seq_len * head_dim * n_heads * 2},
        "Uniform-INT8": {BitWidth.BIT8: seq_len * head_dim * n_heads * 2},
        "Uniform-INT4": {BitWidth.BIT4: seq_len * head_dim * n_heads * 2},
        "Uniform-INT2": {BitWidth.BIT2: seq_len * head_dim * n_heads * 2},
        "KIVI-2bit": {
            BitWidth.BIT2: int(seq_len * 0.9) * head_dim * n_heads * 2,
            BitWidth.FP16: int(seq_len * 0.1) * head_dim * n_heads * 2,
        },
        "KVQuant-4bit": {BitWidth.BIT4: seq_len * head_dim * n_heads * 2},
        "KVQuant-3bit": {BitWidth.BIT4: seq_len * head_dim * n_heads * 2},  # Approximation
        "TurboQuant": {
            BitWidth.FP16: 132 * head_dim * n_heads * 2,   # HOT (128) + SINK (4)
            BitWidth.BIT8: 256 * head_dim * n_heads * 2,   # WARM
            BitWidth.BIT4: 512 * head_dim * n_heads * 2,   # COOL
            BitWidth.BIT2: max(0, seq_len - 900) * head_dim * n_heads * 2,  # COLD
        },
    }

    elements = method_configs.get(method, method_configs["FP16"])
    mixed_result = sim.estimate_mixed_precision_latency_us(elements)

    # Per-layer attention latency
    attn_result = sim.estimate_attention_latency_us(seq_len, head_dim, n_heads, batch_size)

    # Total per-token latency (all layers)
    total_per_token_ms = (mixed_result["total_us"] + attn_result["total_us"]) * n_layers / 1000.0

    # Memory footprint
    total_elements = sum(elements.values())
    memory_bytes = sum(n * int(bw) / 8 for bw, n in elements.items())
    memory_mb = memory_bytes * n_layers / (1024 * 1024)

    return {
        "method": method,
        "target": HARDWARE_PROFILES[target].name,
        "seq_len": seq_len,
        "per_token_ms": round(total_per_token_ms, 2),
        "tokens_per_second": round(1000.0 / max(total_per_token_ms, 0.01), 1),
        "kv_cache_mb": round(memory_mb, 1),
        "dequant_us_per_layer": round(mixed_result["total_us"], 2),
        "attention_us_per_layer": round(attn_result["total_us"], 2),
    }


def run_mobile_benchmark(
    target_name: str = "qualcomm_npu",
    output_dir: str | None = None,
) -> pd.DataFrame:
    """Run full mobile latency benchmark across methods and sequence lengths."""
    target_map = {t.value: t for t in MobileTarget}
    target = target_map.get(target_name, MobileTarget.QUALCOMM_NPU)

    methods = ["FP16", "Uniform-INT8", "Uniform-INT4", "KIVI-2bit", "KVQuant-4bit", "TurboQuant"]
    seq_lengths = [1024, 4096, 16384, 32768, 65536]

    results = []
    for method in methods:
        for seq_len in seq_lengths:
            result = estimate_mobile_latency(method, target, seq_len=seq_len)
            results.append(result)

    df = pd.DataFrame(results)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        df.to_csv(os.path.join(output_dir, "mobile_latency.csv"), index=False)

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mobile latency benchmark")
    parser.add_argument("--device", type=str, default="qualcomm_npu")
    parser.add_argument("--output", type=str, default="experiments/results/mobile")
    args = parser.parse_args()

    df = run_mobile_benchmark(target_name=args.device, output_dir=args.output)
    print("\n=== Mobile Latency Results ===\n")
    print(df.to_string(index=False))
