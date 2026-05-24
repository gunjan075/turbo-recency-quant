"""
KVQuant baseline: Per-channel quantization with dense-and-sparse decomposition.

Reimplements the core KVQuant approach (Hooper et al., 2024):
- Per-channel key quantization
- Dense-and-sparse outlier handling
- Pre-RoPE key quantization
- Non-uniform quantization support

Reference: arXiv:2401.18079
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from turboquant.quantizer import BitWidth, QuantConfig, QuantizedTensor, TurboQuantizer


@dataclass
class KVQuantConfig:
    """Configuration for KVQuant baseline."""
    key_bit_width: BitWidth = BitWidth.BIT4
    value_bit_width: BitWidth = BitWidth.BIT4
    outlier_threshold: float = 6.0
    sparse_ratio: float = 0.01
    use_dense_sparse: bool = True
    per_channel_keys: bool = True


class KVQuantQuantizer:
    """
    KVQuant baseline quantizer.

    Applies per-channel quantization with dense-and-sparse decomposition.
    Outlier values are stored in FP16 while the dense component is
    aggressively quantized.
    """

    def __init__(self, config: Optional[KVQuantConfig] = None):
        self.config = config or KVQuantConfig()
        qconfig = QuantConfig(
            bit_width=self.config.key_bit_width,
            per_channel_keys=self.config.per_channel_keys,
            per_token_values=True,
            outlier_threshold=self.config.outlier_threshold,
            sparse_ratio=self.config.sparse_ratio,
            use_dense_sparse=self.config.use_dense_sparse,
        )
        self.quantizer = TurboQuantizer(qconfig)

    def quantize_kv(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[QuantizedTensor, QuantizedTensor]:
        """Quantize KV cache KVQuant-style (uniform precision + outlier handling)."""
        qk = self.quantizer.quantize_keys(keys, self.config.key_bit_width)
        qv = self.quantizer.quantize_values(values, self.config.value_bit_width)
        return qk, qv

    def dequantize_kv(
        self,
        qkeys: QuantizedTensor,
        qvalues: QuantizedTensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantize keys and values."""
        return self.quantizer.dequantize(qkeys), self.quantizer.dequantize(qvalues)

    def compute_memory_bytes(
        self,
        seq_len: int,
        head_dim: int,
        n_heads: int,
    ) -> dict:
        """Compute memory footprint."""
        # Dense quantized data
        bits_per_element = int(self.config.key_bit_width)
        dense_bytes = seq_len * head_dim * n_heads * 2 * (bits_per_element / 8)

        # Sparse outlier storage
        n_outliers = int(seq_len * head_dim * n_heads * 2 * self.config.sparse_ratio)
        sparse_bytes = n_outliers * (4 + 2)  # int32 index + FP16 value

        # Scale/zero-point
        param_bytes = seq_len * n_heads * 2 * 4  # per-token/channel scale + zp

        total = dense_bytes + sparse_bytes + param_bytes
        fp16_total = seq_len * head_dim * n_heads * 2 * 2

        return {
            "total_bytes": total,
            "dense_bytes": dense_bytes,
            "sparse_bytes": sparse_bytes,
            "param_bytes": param_bytes,
            "compression_ratio": fp16_total / max(total, 1),
        }
