"""
Mobile-Optimized Dequantization Kernels for TurboQuant.

Provides simulated performance models for ARM NEON and Qualcomm Hexagon NPU
dequantization operations. In production, these would be replaced by actual
native kernels (C++/Assembly), but this module provides:

1. Performance estimation for different hardware targets
2. Memory bandwidth modeling for mobile SoCs
3. Latency prediction for mixed-precision dequantization
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import torch

from turboquant.quantizer import BitWidth


class MobileTarget(Enum):
    """Supported mobile hardware targets."""
    ARM_CORTEX_A78 = "cortex_a78"           # CPU baseline
    ARM_NEON = "arm_neon"                    # SIMD acceleration
    QUALCOMM_HEXAGON = "qualcomm_hexagon"    # Hexagon DSP
    QUALCOMM_NPU = "qualcomm_npu"           # Snapdragon NPU (AI Engine)
    APPLE_ANE = "apple_ane"                  # Apple Neural Engine


@dataclass
class HardwareProfile:
    """Performance characteristics of a mobile hardware target."""
    name: str
    memory_bandwidth_gbps: float   # GB/s
    compute_tops: float            # TOPS (INT8)
    simd_width_bits: int           # SIMD register width
    supports_int4: bool            # Native INT4 support
    supports_int2: bool            # Native INT2 support
    dequant_overhead_ns: float     # Per-element dequantization overhead (ns)


# Hardware profiles for common mobile SoCs
HARDWARE_PROFILES: dict[MobileTarget, HardwareProfile] = {
    MobileTarget.ARM_CORTEX_A78: HardwareProfile(
        name="ARM Cortex-A78",
        memory_bandwidth_gbps=25.6,
        compute_tops=0.5,
        simd_width_bits=128,
        supports_int4=False,
        supports_int2=False,
        dequant_overhead_ns=2.0,
    ),
    MobileTarget.ARM_NEON: HardwareProfile(
        name="ARM NEON SIMD",
        memory_bandwidth_gbps=25.6,
        compute_tops=1.0,
        simd_width_bits=128,
        supports_int4=True,
        supports_int2=False,
        dequant_overhead_ns=0.8,
    ),
    MobileTarget.QUALCOMM_HEXAGON: HardwareProfile(
        name="Qualcomm Hexagon DSP",
        memory_bandwidth_gbps=34.1,
        compute_tops=6.0,
        simd_width_bits=1024,
        supports_int4=True,
        supports_int2=True,
        dequant_overhead_ns=0.3,
    ),
    MobileTarget.QUALCOMM_NPU: HardwareProfile(
        name="Qualcomm AI Engine (Snapdragon 8 Gen 3)",
        memory_bandwidth_gbps=44.0,
        compute_tops=45.0,
        simd_width_bits=2048,
        supports_int4=True,
        supports_int2=True,
        dequant_overhead_ns=0.1,
    ),
    MobileTarget.APPLE_ANE: HardwareProfile(
        name="Apple Neural Engine (A17 Pro)",
        memory_bandwidth_gbps=100.0,
        compute_tops=35.0,
        simd_width_bits=512,
        supports_int4=True,
        supports_int2=False,
        dequant_overhead_ns=0.15,
    ),
}


class MobileKernelSimulator:
    """
    Simulates mobile dequantization kernel performance.

    Models the latency of dequantizing mixed-precision KV cache data on
    different mobile hardware targets, accounting for:
    - Memory bandwidth limitations
    - Compute throughput for INT→FP conversion
    - SIMD utilization efficiency
    - Native vs. emulated sub-byte unpacking
    """

    def __init__(self, target: MobileTarget = MobileTarget.QUALCOMM_NPU):
        self.target = target
        self.profile = HARDWARE_PROFILES[target]

    def estimate_dequant_latency_us(
        self,
        n_elements: int,
        bit_width: BitWidth,
    ) -> float:
        """
        Estimate dequantization latency in microseconds.

        Args:
            n_elements: Number of elements to dequantize
            bit_width: Source bit-width

        Returns:
            Estimated latency in microseconds
        """
        if bit_width == BitWidth.FP16:
            return 0.0  # No dequantization needed

        # Memory read time (reading compressed data)
        data_bytes = (n_elements * int(bit_width)) / 8
        # Scale/zero-point overhead (estimate ~1% of data)
        param_bytes = data_bytes * 0.01
        total_read_bytes = data_bytes + param_bytes

        mem_latency_us = (total_read_bytes / (self.profile.memory_bandwidth_gbps * 1e9)) * 1e6

        # Compute time for dequantization
        # Check if native support exists
        if bit_width == BitWidth.BIT2 and not self.profile.supports_int2:
            # Emulated: 4x overhead for bit unpacking
            compute_overhead = 4.0
        elif bit_width == BitWidth.BIT4 and not self.profile.supports_int4:
            # Emulated: 2x overhead for nibble unpacking
            compute_overhead = 2.0
        else:
            compute_overhead = 1.0

        dequant_ns = n_elements * self.profile.dequant_overhead_ns * compute_overhead
        # SIMD parallelism
        elements_per_simd = self.profile.simd_width_bits // 16  # FP16 output
        dequant_ns /= elements_per_simd
        dequant_us = dequant_ns / 1000.0

        # Total = max(memory-bound, compute-bound)
        return max(mem_latency_us, dequant_us)

    def estimate_mixed_precision_latency_us(
        self,
        zone_elements: dict[BitWidth, int],
    ) -> dict:
        """
        Estimate total dequantization latency for a mixed-precision KV cache.

        Args:
            zone_elements: Dict mapping bit-width to number of elements

        Returns:
            Dict with per-zone and total latency estimates
        """
        results: dict = {"per_zone": {}, "total_us": 0.0}

        for bw, n_elements in zone_elements.items():
            latency = self.estimate_dequant_latency_us(n_elements, bw)
            results["per_zone"][bw.name] = {
                "elements": n_elements,
                "latency_us": latency,
            }
            results["total_us"] += latency

        # FP16-only baseline for comparison
        total_elements = sum(zone_elements.values())
        fp16_latency = self.estimate_dequant_latency_us(total_elements, BitWidth.FP16)
        uniform_int4_latency = self.estimate_dequant_latency_us(total_elements, BitWidth.BIT4)

        results["fp16_baseline_us"] = fp16_latency
        results["uniform_int4_us"] = uniform_int4_latency
        results["speedup_vs_fp16"] = max(fp16_latency, 0.001) / max(results["total_us"], 0.001)

        return results

    def estimate_attention_latency_us(
        self,
        seq_len: int,
        head_dim: int,
        n_heads: int,
        batch_size: int = 1,
    ) -> dict:
        """
        Estimate end-to-end attention computation latency including dequantization.

        Models the full attention pipeline:
        1. Dequantize KV cache
        2. Q×K^T matmul
        3. Softmax
        4. Attn×V matmul

        Returns:
            Dict with breakdown of latency components
        """
        # Dequantization of K and V
        total_kv_elements = seq_len * head_dim * n_heads * batch_size
        dequant_k = self.estimate_dequant_latency_us(total_kv_elements, BitWidth.BIT4)
        dequant_v = self.estimate_dequant_latency_us(total_kv_elements, BitWidth.BIT4)

        # QK^T matmul: [batch, heads, 1, dim] × [batch, heads, dim, seq_len]
        qk_flops = batch_size * n_heads * head_dim * seq_len * 2
        qk_us = (qk_flops / (self.profile.compute_tops * 1e12)) * 1e6

        # Softmax: ~5 ops per element
        softmax_elements = batch_size * n_heads * seq_len
        softmax_us = (softmax_elements * 5 / (self.profile.compute_tops * 1e12)) * 1e6

        # AV matmul: [batch, heads, 1, seq_len] × [batch, heads, seq_len, dim]
        av_flops = batch_size * n_heads * seq_len * head_dim * 2
        av_us = (av_flops / (self.profile.compute_tops * 1e12)) * 1e6

        total_us = dequant_k + dequant_v + qk_us + softmax_us + av_us

        return {
            "dequant_k_us": dequant_k,
            "dequant_v_us": dequant_v,
            "qk_matmul_us": qk_us,
            "softmax_us": softmax_us,
            "av_matmul_us": av_us,
            "total_us": total_us,
            "total_ms": total_us / 1000.0,
        }
