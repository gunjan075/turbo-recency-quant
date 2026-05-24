"""
KIVI baseline: Asymmetric 2-bit KV cache quantization.

Reimplements the core KIVI approach (Liu et al., 2024):
- Keys: per-channel quantization (to handle channel-wise outliers)
- Values: per-token quantization
- Residual buffer for most recent tokens at FP16

Reference: arXiv:2402.02750
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from turboquant.quantizer import BitWidth, QuantConfig, QuantizedTensor, TurboQuantizer


@dataclass
class KIVIConfig:
    """Configuration for KIVI baseline."""
    key_bit_width: BitWidth = BitWidth.BIT2
    value_bit_width: BitWidth = BitWidth.BIT2
    residual_length: int = 128    # Recent tokens kept at FP16
    group_size: int = 32          # Quantization group size for keys


class KIVIQuantizer:
    """
    KIVI baseline quantizer.

    Uses asymmetric quantization with:
    - Per-channel key quantization (groups tokens into blocks)
    - Per-token value quantization
    - A residual buffer of recent FP16 tokens
    """

    def __init__(self, config: Optional[KIVIConfig] = None):
        self.config = config or KIVIConfig()
        qconfig = QuantConfig(
            bit_width=self.config.key_bit_width,
            group_size=self.config.group_size,
            per_channel_keys=True,
            per_token_values=True,
        )
        self.quantizer = TurboQuantizer(qconfig)

    def quantize_kv(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[QuantizedTensor, torch.Tensor, QuantizedTensor, torch.Tensor]:
        """
        Quantize KV cache KIVI-style.

        The most recent `residual_length` tokens are kept at FP16.
        The rest are quantized to 2-bit precision.

        Returns:
            (quantized_keys, residual_keys, quantized_values, residual_values)
        """
        seq_len = keys.shape[2]
        residual_len = min(self.config.residual_length, seq_len)
        quant_len = seq_len - residual_len

        if quant_len > 0:
            # Quantize older tokens
            old_keys = keys[:, :, :quant_len, :]
            old_values = values[:, :, :quant_len, :]
            qk = self.quantizer.quantize_keys(old_keys, self.config.key_bit_width)
            qv = self.quantizer.quantize_values(old_values, self.config.value_bit_width)
        else:
            # All tokens fit in residual
            qk = self.quantizer.quantize_keys(
                keys[:, :, :0, :], BitWidth.FP16
            )
            qv = self.quantizer.quantize_values(
                values[:, :, :0, :], BitWidth.FP16
            )

        # Residual (recent tokens at FP16)
        res_keys = keys[:, :, -residual_len:, :]
        res_values = values[:, :, -residual_len:, :]

        return qk, res_keys, qv, res_values

    def compute_memory_bytes(
        self,
        seq_len: int,
        head_dim: int,
        n_heads: int,
    ) -> dict:
        """Compute memory footprint of KIVI-quantized KV cache."""
        residual_len = min(self.config.residual_length, seq_len)
        quant_len = seq_len - residual_len

        # Residual: FP16
        residual_bytes = residual_len * head_dim * n_heads * 2 * 2  # K+V, FP16

        # Quantized: 2-bit
        quant_bytes = quant_len * head_dim * n_heads * 2 * (int(self.config.key_bit_width) / 8)

        # Scale/zero-point overhead
        n_groups = max(quant_len // self.config.group_size, 1)
        param_bytes = n_groups * head_dim * n_heads * 2 * 4  # FP16 scale + zp

        total = residual_bytes + quant_bytes + param_bytes
        fp16_total = seq_len * head_dim * n_heads * 2 * 2

        return {
            "total_bytes": total,
            "residual_bytes": residual_bytes,
            "quantized_bytes": quant_bytes,
            "param_bytes": param_bytes,
            "compression_ratio": fp16_total / max(total, 1),
        }
