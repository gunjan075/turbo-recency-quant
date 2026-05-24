"""
TurboQuant KV Cache Manager.

Manages the key-value cache with recency-aware mixed-precision quantization.
Integrates the RecencyAwarePrecisionScheduler and AttentionSinkGuard to
maintain a memory-efficient cache that preserves quality for long-context
inference.

The cache is organized into precision zones:
  ┌─────────────────────────────────────────────────────────────┐
  │ SINK (FP16) │ COLD (2b) │ COOL (4b) │ WARM (8b) │ HOT(16b)│
  │  4 tokens   │  oldest   │   older   │  recent   │ newest  │
  └─────────────────────────────────────────────────────────────┘

As new tokens arrive, existing tokens shift through zones and are
progressively requantized to lower precision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch

from turboquant.attention_sink import AttentionSinkGuard, SinkGuardConfig
from turboquant.quantizer import BitWidth, QuantConfig, QuantizedTensor, TurboQuantizer
from turboquant.recency_policy import (
    ZONE_BIT_WIDTH,
    PrecisionZone,
    RecencyAwarePrecisionScheduler,
    RecencyScheduleConfig,
    ZoneBoundary,
)


@dataclass
class KVCacheConfig:
    """Configuration for the TurboQuant KV cache."""
    n_layers: int = 32
    n_heads: int = 32
    head_dim: int = 128
    max_seq_len: int = 131072  # 128K context
    # Zone boundaries
    boundaries: ZoneBoundary = field(default_factory=ZoneBoundary)
    # Quantization
    quant_config: QuantConfig = field(default_factory=QuantConfig)
    # Sink guard
    sink_config: SinkGuardConfig = field(default_factory=SinkGuardConfig)
    # Requantization
    requant_interval: int = 64  # Requantize every N new tokens


@dataclass
class LayerCache:
    """Per-layer KV cache storage."""
    # Sink tokens (always FP16)
    sink_keys: Optional[torch.Tensor] = None
    sink_values: Optional[torch.Tensor] = None
    # Zone storage (quantized)
    zone_keys: dict[PrecisionZone, QuantizedTensor] = field(default_factory=dict)
    zone_values: dict[PrecisionZone, QuantizedTensor] = field(default_factory=dict)
    # Hot buffer (unquantized recent tokens)
    hot_keys: Optional[torch.Tensor] = None
    hot_values: Optional[torch.Tensor] = None
    # Metadata
    seq_len: int = 0


class TurboQuantKVCache:
    """
    Memory-efficient KV cache with recency-aware mixed-precision quantization.

    This is the main user-facing class that manages the entire KV cache
    lifecycle during autoregressive inference:

    1. **Append**: New tokens are added to the HOT zone at FP16
    2. **Shift**: When HOT zone fills, oldest HOT tokens shift to WARM (INT8)
    3. **Decay**: Tokens progressively move through COOL (INT4) → COLD (INT2)
    4. **Guard**: Attention sink tokens remain at FP16 regardless of age

    Memory Layout (per layer):
    ┌──────────┬──────────┬──────────┬──────────┬──────────┐
    │  SINKS   │   COLD   │   COOL   │   WARM   │   HOT    │
    │  (FP16)  │  (INT2)  │  (INT4)  │  (INT8)  │  (FP16)  │
    │  4 tok   │ variable │  512 tok │  256 tok │  128 tok │
    └──────────┴──────────┴──────────┴──────────┴──────────┘
    """

    def __init__(self, config: Optional[KVCacheConfig] = None):
        self.config = config or KVCacheConfig()

        # Initialize sub-components
        schedule_config = RecencyScheduleConfig(
            boundaries=self.config.boundaries,
            sink_token_count=self.config.sink_config.n_static_sinks,
            quant_config=self.config.quant_config,
        )
        self.scheduler = RecencyAwarePrecisionScheduler(schedule_config)
        self.sink_guard = AttentionSinkGuard(self.config.sink_config)
        self.quantizer = TurboQuantizer(self.config.quant_config)

        # Per-layer caches
        self.layers: list[LayerCache] = [
            LayerCache() for _ in range(self.config.n_layers)
        ]
        self._tokens_since_requant = 0

    def append(
        self,
        layer_idx: int,
        new_keys: torch.Tensor,
        new_values: torch.Tensor,
    ) -> None:
        """
        Append new key-value pairs to the cache for a given layer.

        New tokens are always added at FP16 precision in the HOT zone.
        If the HOT zone exceeds its capacity, the oldest HOT tokens are
        shifted to the WARM zone (INT8 quantization).

        Args:
            layer_idx: Transformer layer index
            new_keys: New key tensor [batch, heads, n_new, head_dim]
            new_values: New value tensor [batch, heads, n_new, head_dim]
        """
        cache = self.layers[layer_idx]

        if cache.hot_keys is None:
            cache.hot_keys = new_keys
            cache.hot_values = new_values
        else:
            cache.hot_keys = torch.cat([cache.hot_keys, new_keys], dim=2)
            cache.hot_values = torch.cat([cache.hot_values, new_values], dim=2)

        cache.seq_len += new_keys.shape[2]
        self._tokens_since_requant += new_keys.shape[2]

        # Check if HOT zone overflow → trigger zone shift
        hot_capacity = self.config.boundaries.hot_size
        if cache.hot_keys.shape[2] > hot_capacity:
            self._shift_zones(layer_idx)

    def _shift_zones(self, layer_idx: int) -> None:
        """
        Shift tokens between zones when HOT zone overflows.

        Overflow tokens from HOT are quantized to INT8 and placed in WARM.
        If WARM overflows, its overflow goes to COOL (INT4), and so on.
        """
        cache = self.layers[layer_idx]
        hot_cap = self.config.boundaries.hot_size

        if cache.hot_keys is None or cache.hot_keys.shape[2] <= hot_cap:
            return

        # Split HOT: keep most recent hot_cap, shift the rest to WARM
        overflow_size = cache.hot_keys.shape[2] - hot_cap
        overflow_keys = cache.hot_keys[:, :, :overflow_size, :]
        overflow_values = cache.hot_values[:, :, :overflow_size, :]

        cache.hot_keys = cache.hot_keys[:, :, overflow_size:, :]
        cache.hot_values = cache.hot_values[:, :, overflow_size:, :]

        # Extract sink tokens on first shift
        if cache.sink_keys is None:
            n_sinks = self.config.sink_config.n_static_sinks
            if overflow_size >= n_sinks:
                cache.sink_keys = overflow_keys[:, :, :n_sinks, :]
                cache.sink_values = overflow_values[:, :, :n_sinks, :]
                overflow_keys = overflow_keys[:, :, n_sinks:, :]
                overflow_values = overflow_values[:, :, n_sinks:, :]

        if overflow_keys.shape[2] == 0:
            return

        # Quantize overflow to WARM (INT8)
        qk = self.quantizer.quantize_keys(overflow_keys, BitWidth.BIT8)
        qv = self.quantizer.quantize_values(overflow_values, BitWidth.BIT8)

        if PrecisionZone.WARM in cache.zone_keys:
            # Merge with existing WARM zone — concatenate raw data
            existing_qk = cache.zone_keys[PrecisionZone.WARM]
            existing_qv = cache.zone_values[PrecisionZone.WARM]
            # For simplicity, dequantize, concat, requantize
            old_k = self.quantizer.dequantize(existing_qk)
            old_v = self.quantizer.dequantize(existing_qv)
            merged_k = torch.cat([old_k, self.quantizer.dequantize(qk)], dim=2)
            merged_v = torch.cat([old_v, self.quantizer.dequantize(qv)], dim=2)

            warm_cap = self.config.boundaries.warm_size
            if merged_k.shape[2] > warm_cap:
                # Shift WARM overflow to COOL (INT4)
                warm_overflow_k = merged_k[:, :, :merged_k.shape[2] - warm_cap, :]
                warm_overflow_v = merged_v[:, :, :merged_v.shape[2] - warm_cap, :]
                merged_k = merged_k[:, :, merged_k.shape[2] - warm_cap:, :]
                merged_v = merged_v[:, :, merged_v.shape[2] - warm_cap:, :]
                self._shift_to_cool(layer_idx, warm_overflow_k, warm_overflow_v)

            cache.zone_keys[PrecisionZone.WARM] = self.quantizer.quantize_keys(merged_k, BitWidth.BIT8)
            cache.zone_values[PrecisionZone.WARM] = self.quantizer.quantize_values(merged_v, BitWidth.BIT8)
        else:
            cache.zone_keys[PrecisionZone.WARM] = qk
            cache.zone_values[PrecisionZone.WARM] = qv

    def _shift_to_cool(self, layer_idx: int, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Shift overflow tokens from WARM to COOL zone (INT4)."""
        cache = self.layers[layer_idx]

        if PrecisionZone.COOL in cache.zone_keys:
            old_k = self.quantizer.dequantize(cache.zone_keys[PrecisionZone.COOL])
            old_v = self.quantizer.dequantize(cache.zone_values[PrecisionZone.COOL])
            merged_k = torch.cat([old_k, keys], dim=2)
            merged_v = torch.cat([old_v, values], dim=2)

            cool_cap = self.config.boundaries.cool_size
            if merged_k.shape[2] > cool_cap:
                cool_overflow_k = merged_k[:, :, :merged_k.shape[2] - cool_cap, :]
                cool_overflow_v = merged_v[:, :, :merged_v.shape[2] - cool_cap, :]
                merged_k = merged_k[:, :, merged_k.shape[2] - cool_cap:, :]
                merged_v = merged_v[:, :, merged_v.shape[2] - cool_cap:, :]
                self._shift_to_cold(layer_idx, cool_overflow_k, cool_overflow_v)

            cache.zone_keys[PrecisionZone.COOL] = self.quantizer.quantize_keys(merged_k, BitWidth.BIT4)
            cache.zone_values[PrecisionZone.COOL] = self.quantizer.quantize_values(merged_v, BitWidth.BIT4)
        else:
            cache.zone_keys[PrecisionZone.COOL] = self.quantizer.quantize_keys(keys, BitWidth.BIT4)
            cache.zone_values[PrecisionZone.COOL] = self.quantizer.quantize_values(values, BitWidth.BIT4)

    def _shift_to_cold(self, layer_idx: int, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Shift overflow tokens from COOL to COLD zone (INT2)."""
        cache = self.layers[layer_idx]

        if PrecisionZone.COLD in cache.zone_keys:
            old_k = self.quantizer.dequantize(cache.zone_keys[PrecisionZone.COLD])
            old_v = self.quantizer.dequantize(cache.zone_values[PrecisionZone.COLD])
            merged_k = torch.cat([old_k, keys], dim=2)
            merged_v = torch.cat([old_v, values], dim=2)
            cache.zone_keys[PrecisionZone.COLD] = self.quantizer.quantize_keys(merged_k, BitWidth.BIT2)
            cache.zone_values[PrecisionZone.COLD] = self.quantizer.quantize_values(merged_v, BitWidth.BIT2)
        else:
            cache.zone_keys[PrecisionZone.COLD] = self.quantizer.quantize_keys(keys, BitWidth.BIT2)
            cache.zone_values[PrecisionZone.COLD] = self.quantizer.quantize_values(values, BitWidth.BIT2)

    def get_full_kv(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Reconstruct the full key-value tensors by dequantizing all zones.

        Returns concatenated tensors in sequence order:
        [sinks | cold | cool | warm | hot]

        Args:
            layer_idx: Transformer layer index

        Returns:
            (keys, values) each of shape [batch, heads, total_seq_len, head_dim]
        """
        cache = self.layers[layer_idx]
        key_parts: list[torch.Tensor] = []
        value_parts: list[torch.Tensor] = []

        # 1. Sink tokens (FP16)
        if cache.sink_keys is not None:
            key_parts.append(cache.sink_keys)
            value_parts.append(cache.sink_values)

        # 2. COLD zone (INT2)
        if PrecisionZone.COLD in cache.zone_keys:
            key_parts.append(self.quantizer.dequantize(cache.zone_keys[PrecisionZone.COLD]))
            value_parts.append(self.quantizer.dequantize(cache.zone_values[PrecisionZone.COLD]))

        # 3. COOL zone (INT4)
        if PrecisionZone.COOL in cache.zone_keys:
            key_parts.append(self.quantizer.dequantize(cache.zone_keys[PrecisionZone.COOL]))
            value_parts.append(self.quantizer.dequantize(cache.zone_values[PrecisionZone.COOL]))

        # 4. WARM zone (INT8)
        if PrecisionZone.WARM in cache.zone_keys:
            key_parts.append(self.quantizer.dequantize(cache.zone_keys[PrecisionZone.WARM]))
            value_parts.append(self.quantizer.dequantize(cache.zone_values[PrecisionZone.WARM]))

        # 5. HOT zone (FP16)
        if cache.hot_keys is not None:
            key_parts.append(cache.hot_keys)
            value_parts.append(cache.hot_values)

        if not key_parts:
            # Empty cache
            return (
                torch.empty(0, self.config.n_heads, 0, self.config.head_dim),
                torch.empty(0, self.config.n_heads, 0, self.config.head_dim),
            )

        return torch.cat(key_parts, dim=2), torch.cat(value_parts, dim=2)

    def memory_footprint(self) -> dict:
        """
        Compute the current total memory footprint of the KV cache.

        Returns:
            Dict with per-layer and total memory statistics
        """
        total_bytes = 0
        layer_stats = []

        for layer_idx, cache in enumerate(self.layers):
            layer_bytes = 0

            # Sink tokens
            if cache.sink_keys is not None:
                layer_bytes += cache.sink_keys.nelement() * 2  # FP16
                layer_bytes += cache.sink_values.nelement() * 2

            # Quantized zones
            for zone in PrecisionZone:
                if zone in cache.zone_keys:
                    layer_bytes += TurboQuantizer.compute_memory_bytes(cache.zone_keys[zone])
                    layer_bytes += TurboQuantizer.compute_memory_bytes(cache.zone_values[zone])

            # HOT zone
            if cache.hot_keys is not None:
                layer_bytes += cache.hot_keys.nelement() * 2
                layer_bytes += cache.hot_values.nelement() * 2

            total_bytes += layer_bytes
            layer_stats.append({"layer": layer_idx, "bytes": layer_bytes})

        fp16_baseline = (
            self.config.n_layers
            * self.config.n_heads
            * self.config.head_dim
            * self.layers[0].seq_len
            * 2  # keys + values
            * 2  # FP16 bytes
        ) if self.layers[0].seq_len > 0 else 1

        return {
            "total_bytes": total_bytes,
            "total_mb": total_bytes / (1024 * 1024),
            "fp16_baseline_bytes": fp16_baseline,
            "compression_ratio": fp16_baseline / max(total_bytes, 1),
            "per_layer": layer_stats,
        }

    def reset(self) -> None:
        """Clear all cached KV data."""
        self.layers = [LayerCache() for _ in range(self.config.n_layers)]
        self._tokens_since_requant = 0
