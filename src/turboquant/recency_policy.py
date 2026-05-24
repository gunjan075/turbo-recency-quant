"""
Recency-Aware Precision Scheduling (RAPS) for TurboQuant.

Implements the core innovation: dynamically assigning quantization bit-widths
based on token recency. Recent tokens receive higher precision (FP16) while
older tokens are progressively quantized to lower bit-widths (8→4→2 bit).

The precision zones are:
  - HOT zone:  Most recent tokens → FP16 (no quantization)
  - WARM zone: Moderately recent  → INT8
  - COOL zone: Older tokens       → INT4
  - COLD zone: Oldest tokens      → INT2

Zone boundaries are configurable and can be tuned per-model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import torch

from turboquant.quantizer import BitWidth, QuantConfig, QuantizedTensor, TurboQuantizer


class PrecisionZone(Enum):
    """Precision zones ordered by recency (most recent first)."""
    HOT = "hot"    # FP16 — most recent tokens
    WARM = "warm"  # INT8 — moderately recent
    COOL = "cool"  # INT4 — older tokens
    COLD = "cold"  # INT2 — oldest tokens


# Map zones to bit-widths
ZONE_BIT_WIDTH: dict[PrecisionZone, BitWidth] = {
    PrecisionZone.HOT: BitWidth.FP16,
    PrecisionZone.WARM: BitWidth.BIT8,
    PrecisionZone.COOL: BitWidth.BIT4,
    PrecisionZone.COLD: BitWidth.BIT2,
}


@dataclass
class ZoneBoundary:
    """
    Defines the token-count boundaries for each precision zone.

    Tokens are indexed from the most recent (position 0) backwards.
    For a sequence of length L and current generation position t:
      - HOT:  tokens in [t - hot_size, t]
      - WARM: tokens in [t - hot_size - warm_size, t - hot_size)
      - COOL: tokens in [t - hot_size - warm_size - cool_size, t - hot_size - warm_size)
      - COLD: everything older
    """
    hot_size: int = 128     # Number of FP16 recent tokens
    warm_size: int = 256    # Number of INT8 tokens
    cool_size: int = 512    # Number of INT4 tokens
    # Everything beyond cool is COLD (INT2)

    def total_high_precision(self) -> int:
        """Total tokens at ≥ INT8 precision."""
        return self.hot_size + self.warm_size


@dataclass
class RecencyScheduleConfig:
    """Full configuration for recency-aware precision scheduling."""
    boundaries: ZoneBoundary = field(default_factory=ZoneBoundary)
    enable_smooth_transition: bool = True
    transition_window: int = 16  # Tokens over which to blend precision at boundaries
    sink_token_count: int = 4    # Number of initial tokens always kept at FP16
    quant_config: QuantConfig = field(default_factory=QuantConfig)


class RecencyAwarePrecisionScheduler:
    """
    Assigns quantization precision to KV cache tokens based on their recency.

    This is the core scheduling algorithm of TurboQuant. It divides the token
    sequence into zones and applies different quantization levels:

    Token Position (most recent → oldest):
    ┌──────────┬──────────┬──────────┬──────────────────┐
    │   HOT    │   WARM   │   COOL   │      COLD        │
    │  (FP16)  │  (INT8)  │  (INT4)  │     (INT2)       │
    │ 128 tok  │ 256 tok  │ 512 tok  │   remaining      │
    └──────────┴──────────┴──────────┴──────────────────┘
    ← most recent                           oldest →

    The initial "attention sink" tokens are always preserved at FP16
    regardless of their age (handled by AttentionSinkGuard).
    """

    def __init__(self, config: Optional[RecencyScheduleConfig] = None):
        self.config = config or RecencyScheduleConfig()
        self.quantizer = TurboQuantizer(self.config.quant_config)

    def get_zone_for_position(self, token_pos: int, seq_len: int) -> PrecisionZone:
        """
        Determine which precision zone a token belongs to.

        Args:
            token_pos: Absolute position of the token (0-indexed from start)
            seq_len: Current total sequence length

        Returns:
            PrecisionZone indicating the required precision level
        """
        # Check if this is a sink token (always HOT)
        if token_pos < self.config.sink_token_count:
            return PrecisionZone.HOT

        # Compute age (distance from most recent token)
        age = seq_len - 1 - token_pos
        bounds = self.config.boundaries

        if age < bounds.hot_size:
            return PrecisionZone.HOT
        elif age < bounds.hot_size + bounds.warm_size:
            return PrecisionZone.WARM
        elif age < bounds.hot_size + bounds.warm_size + bounds.cool_size:
            return PrecisionZone.COOL
        else:
            return PrecisionZone.COLD

    def get_zone_assignment(self, seq_len: int) -> dict[PrecisionZone, tuple[int, int]]:
        """
        Compute the index ranges for each precision zone.

        Args:
            seq_len: Current sequence length

        Returns:
            Dict mapping each zone to (start_idx, end_idx) inclusive ranges.
            Zones with no tokens are omitted.
        """
        bounds = self.config.boundaries
        sink_count = self.config.sink_token_count
        zones: dict[PrecisionZone, tuple[int, int]] = {}

        # Sink tokens always at HOT (positions 0..sink_count-1)
        # We'll handle them separately; for zone ranges, work from the end

        # HOT zone: last hot_size tokens
        hot_start = max(sink_count, seq_len - bounds.hot_size)
        hot_end = seq_len - 1
        if hot_start <= hot_end:
            zones[PrecisionZone.HOT] = (hot_start, hot_end)

        # WARM zone
        warm_end = hot_start - 1
        warm_start = max(sink_count, seq_len - bounds.hot_size - bounds.warm_size)
        if warm_start <= warm_end:
            zones[PrecisionZone.WARM] = (warm_start, warm_end)

        # COOL zone
        cool_end = warm_start - 1
        cool_start = max(sink_count, seq_len - bounds.hot_size - bounds.warm_size - bounds.cool_size)
        if cool_start <= cool_end:
            zones[PrecisionZone.COOL] = (cool_start, cool_end)

        # COLD zone: everything else (excluding sinks)
        cold_end = cool_start - 1
        cold_start = sink_count
        if cold_start <= cold_end:
            zones[PrecisionZone.COLD] = (cold_start, cold_end)

        return zones

    def quantize_by_zones(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        seq_len: int,
        sink_mask: Optional[torch.Tensor] = None,
    ) -> dict[PrecisionZone, tuple[QuantizedTensor, QuantizedTensor]]:
        """
        Quantize key-value tensors applying per-zone precision levels.

        Args:
            keys: Key tensor [batch, heads, seq_len, head_dim]
            values: Value tensor [batch, heads, seq_len, head_dim]
            seq_len: Current sequence length
            sink_mask: Boolean mask indicating attention sink tokens (always FP16)

        Returns:
            Dict mapping each zone to (quantized_keys, quantized_values) tuples
        """
        zones = self.get_zone_assignment(seq_len)
        result: dict[PrecisionZone, tuple[QuantizedTensor, QuantizedTensor]] = {}

        for zone, (start, end) in zones.items():
            bw = ZONE_BIT_WIDTH[zone]
            k_slice = keys[:, :, start:end + 1, :]
            v_slice = values[:, :, start:end + 1, :]

            # If sink_mask provided, override precision for sink tokens
            if sink_mask is not None and zone != PrecisionZone.HOT:
                sink_in_range = sink_mask[start:end + 1]
                if sink_in_range.any():
                    # Sink tokens get FP16 regardless of zone
                    bw = BitWidth.FP16

            qk = self.quantizer.quantize_keys(k_slice, bit_width=bw)
            qv = self.quantizer.quantize_values(v_slice, bit_width=bw)
            result[zone] = (qk, qv)

        return result

    def compute_memory_savings(self, seq_len: int, head_dim: int, n_heads: int) -> dict:
        """
        Estimate memory savings compared to uniform FP16 and uniform INT4.

        Args:
            seq_len: Sequence length
            head_dim: Head dimension
            n_heads: Number of attention heads

        Returns:
            Dict with memory estimates and compression ratios
        """
        zones = self.get_zone_assignment(seq_len)
        sink_count = min(self.config.sink_token_count, seq_len)

        # FP16 baseline: everything at 16 bits
        fp16_bytes = seq_len * head_dim * n_heads * 2 * 2  # keys + values, 2 bytes each

        # Uniform INT4 baseline
        int4_bytes = seq_len * head_dim * n_heads * 2 * 0.5  # 4 bits = 0.5 bytes

        # TurboQuant mixed precision
        turbo_bytes = 0
        # Sink tokens at FP16
        turbo_bytes += sink_count * head_dim * n_heads * 2 * 2

        for zone, (start, end) in zones.items():
            n_tokens = end - start + 1
            bw = ZONE_BIT_WIDTH[zone]
            bytes_per_element = bw / 8
            turbo_bytes += n_tokens * head_dim * n_heads * 2 * bytes_per_element

        return {
            "fp16_bytes": fp16_bytes,
            "int4_uniform_bytes": int4_bytes,
            "turboquant_bytes": turbo_bytes,
            "compression_vs_fp16": fp16_bytes / max(turbo_bytes, 1),
            "compression_vs_int4": int4_bytes / max(turbo_bytes, 1),
            "zone_breakdown": {
                zone.value: {
                    "tokens": end - start + 1,
                    "bit_width": ZONE_BIT_WIDTH[zone],
                }
                for zone, (start, end) in zones.items()
            },
        }

    def get_effective_avg_bits(self, seq_len: int) -> float:
        """Compute the effective average bits per element across all zones."""
        zones = self.get_zone_assignment(seq_len)
        sink_count = min(self.config.sink_token_count, seq_len)

        total_tokens = sink_count  # Sink tokens at FP16
        total_bits = sink_count * 16

        for zone, (start, end) in zones.items():
            n_tokens = end - start + 1
            bw = ZONE_BIT_WIDTH[zone]
            total_tokens += n_tokens
            total_bits += n_tokens * bw

        return total_bits / max(total_tokens, 1)
