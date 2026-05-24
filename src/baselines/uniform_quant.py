"""
Uniform quantization baseline for KV cache.

Applies a single bit-width uniformly across all tokens in the KV cache.
This is the simplest quantization approach and serves as the primary
baseline for TurboQuant comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from turboquant.quantizer import BitWidth, QuantConfig, QuantizedTensor, TurboQuantizer


@dataclass
class UniformQuantConfig:
    """Configuration for uniform KV cache quantization."""
    key_bit_width: BitWidth = BitWidth.BIT4
    value_bit_width: BitWidth = BitWidth.BIT4
    per_channel_keys: bool = True
    per_token_values: bool = True
    group_size: int = 128


class UniformKVQuantizer:
    """
    Baseline: uniform-precision KV cache quantization.

    Applies the same bit-width to all tokens regardless of position or
    importance. This is comparable to standard GPTQ/AWQ applied to
    the KV cache.
    """

    def __init__(self, config: Optional[UniformQuantConfig] = None):
        self.config = config or UniformQuantConfig()
        qconfig = QuantConfig(
            bit_width=self.config.key_bit_width,
            group_size=self.config.group_size,
            per_channel_keys=self.config.per_channel_keys,
            per_token_values=self.config.per_token_values,
        )
        self.quantizer = TurboQuantizer(qconfig)

    def quantize_kv(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[QuantizedTensor, QuantizedTensor]:
        """
        Quantize keys and values uniformly.

        Args:
            keys: [batch, heads, seq_len, head_dim]
            values: [batch, heads, seq_len, head_dim]

        Returns:
            (quantized_keys, quantized_values)
        """
        qk = self.quantizer.quantize_keys(keys, bit_width=self.config.key_bit_width)
        qv = self.quantizer.quantize_values(values, bit_width=self.config.value_bit_width)
        return qk, qv

    def dequantize_kv(
        self,
        qkeys: QuantizedTensor,
        qvalues: QuantizedTensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantize keys and values."""
        return self.quantizer.dequantize(qkeys), self.quantizer.dequantize(qvalues)

    def compute_error(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> dict:
        """Compute quantization error metrics."""
        qk, qv = self.quantize_kv(keys, values)
        dk, dv = self.dequantize_kv(qk, qv)

        key_mse = ((keys - dk) ** 2).mean().item()
        val_mse = ((values - dv) ** 2).mean().item()
        key_snr = 10 * torch.log10(keys.pow(2).mean() / max(key_mse, 1e-10)).item()
        val_snr = 10 * torch.log10(values.pow(2).mean() / max(val_mse, 1e-10)).item()

        return {
            "key_mse": key_mse,
            "value_mse": val_mse,
            "key_snr_db": key_snr,
            "value_snr_db": val_snr,
            "key_bits": int(self.config.key_bit_width),
            "value_bits": int(self.config.value_bit_width),
        }
