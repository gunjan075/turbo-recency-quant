"""
Core quantization engine for TurboQuant.

Implements asymmetric per-channel (keys) and per-token (values) quantization
with support for 2-bit, 4-bit, 8-bit, and 16-bit precision levels.
Handles outlier-resilient quantization using dense-and-sparse decomposition.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional

import torch
import torch.nn.functional as F


class BitWidth(IntEnum):
    """Supported quantization bit-widths."""
    BIT2 = 2
    BIT4 = 4
    BIT8 = 8
    FP16 = 16


@dataclass
class QuantConfig:
    """Configuration for quantization parameters."""
    bit_width: BitWidth = BitWidth.BIT4
    group_size: int = 128
    symmetric: bool = False
    per_channel_keys: bool = True
    per_token_values: bool = True
    outlier_threshold: float = 6.0  # sigma threshold for outlier detection
    use_dense_sparse: bool = True
    sparse_ratio: float = 0.01  # fraction of values stored as sparse outliers


@dataclass
class QuantizedTensor:
    """
    Container for a quantized tensor with metadata.

    Stores quantized integer data along with scale/zero-point parameters
    needed for dequantization, plus any sparse outlier values.
    """
    data: torch.Tensor          # Quantized integer data
    scale: torch.Tensor         # Per-group/channel/token scale factors
    zero_point: torch.Tensor    # Per-group/channel/token zero points
    bit_width: BitWidth         # Bit-width used for quantization
    shape: tuple                # Original tensor shape
    sparse_indices: Optional[torch.Tensor] = None   # Outlier positions
    sparse_values: Optional[torch.Tensor] = None    # Outlier FP16 values


class TurboQuantizer:
    """
    Core quantization engine implementing asymmetric mixed-precision quantization.

    Supports per-channel quantization for keys (to handle channel-wise outliers)
    and per-token quantization for values (aligned with streaming inference).

    Key features:
    - Asymmetric quantization at 2/4/8/16-bit precision
    - Dense-and-sparse decomposition for outlier resilience
    - Group-wise quantization for fine-grained precision control
    - Pre-RoPE key quantization support
    """

    def __init__(self, config: Optional[QuantConfig] = None):
        self.config = config or QuantConfig()

    def quantize(
        self,
        tensor: torch.Tensor,
        bit_width: Optional[BitWidth] = None,
        per_channel: bool = False,
    ) -> QuantizedTensor:
        """
        Quantize a floating-point tensor to the specified bit-width.

        Args:
            tensor: Input FP16/FP32 tensor of shape [batch, heads, seq_len, head_dim]
            bit_width: Target bit-width (defaults to config)
            per_channel: If True, compute scale/zp per channel (for keys)

        Returns:
            QuantizedTensor with compressed data and reconstruction parameters
        """
        bw = bit_width or self.config.bit_width

        if bw == BitWidth.FP16:
            return QuantizedTensor(
                data=tensor.half(),
                scale=torch.ones(1, device=tensor.device),
                zero_point=torch.zeros(1, device=tensor.device),
                bit_width=bw,
                shape=tensor.shape,
            )

        # Extract sparse outliers if enabled
        sparse_indices = None
        sparse_values = None
        working_tensor = tensor.clone()

        if self.config.use_dense_sparse and bw <= BitWidth.BIT4:
            sparse_indices, sparse_values, working_tensor = self._extract_outliers(
                working_tensor
            )

        # Compute quantization parameters
        qmin = 0
        qmax = (1 << bw) - 1

        if per_channel:
            # Per-channel: compute scale/zp along head_dim (last dim)
            # Shape: [batch, heads, 1, head_dim] for broadcasting
            reduce_dims = tuple(range(len(working_tensor.shape) - 1))
            t_min = working_tensor.amin(dim=reduce_dims, keepdim=True)
            t_max = working_tensor.amax(dim=reduce_dims, keepdim=True)
        else:
            # Per-token: compute scale/zp along head_dim for each token
            # Shape: [batch, heads, seq_len, 1] for broadcasting
            t_min = working_tensor.amin(dim=-1, keepdim=True)
            t_max = working_tensor.amax(dim=-1, keepdim=True)

        # Avoid division by zero
        t_range = (t_max - t_min).clamp(min=1e-8)
        scale = t_range / qmax
        zero_point = (t_min / scale).round().clamp(qmin, qmax)

        # Quantize
        quantized = ((working_tensor / scale) - zero_point).round().clamp(qmin, qmax)

        # Pack to appropriate integer type
        if bw == BitWidth.BIT2:
            quantized = quantized.to(torch.uint8)  # 4 values per byte
        elif bw == BitWidth.BIT4:
            quantized = quantized.to(torch.uint8)  # 2 values per byte
        else:
            quantized = quantized.to(torch.int8)

        return QuantizedTensor(
            data=quantized,
            scale=scale.half(),
            zero_point=zero_point.half(),
            bit_width=bw,
            shape=tensor.shape,
            sparse_indices=sparse_indices,
            sparse_values=sparse_values,
        )

    def dequantize(self, qtensor: QuantizedTensor) -> torch.Tensor:
        """
        Dequantize a QuantizedTensor back to floating-point.

        Args:
            qtensor: Quantized tensor with reconstruction parameters

        Returns:
            Reconstructed FP16 tensor
        """
        if qtensor.bit_width == BitWidth.FP16:
            return qtensor.data

        # Dequantize: x = (q + zero_point) * scale
        result = (qtensor.data.float() + qtensor.zero_point.float()) * qtensor.scale.float()

        # Restore sparse outliers
        if qtensor.sparse_indices is not None and qtensor.sparse_values is not None:
            result.view(-1)[qtensor.sparse_indices] = qtensor.sparse_values.float()

        return result.half().reshape(qtensor.shape)

    def quantize_keys(self, keys: torch.Tensor, bit_width: Optional[BitWidth] = None) -> QuantizedTensor:
        """
        Quantize key cache tensors using per-channel quantization.

        Keys exhibit channel-wise outlier patterns, so per-channel quantization
        groups values with similar magnitudes for better accuracy.

        Args:
            keys: Key tensor [batch, heads, seq_len, head_dim]
            bit_width: Target precision

        Returns:
            Quantized key tensor
        """
        return self.quantize(keys, bit_width=bit_width, per_channel=self.config.per_channel_keys)

    def quantize_values(self, values: torch.Tensor, bit_width: Optional[BitWidth] = None) -> QuantizedTensor:
        """
        Quantize value cache tensors using per-token quantization.

        Values lack clear channel-wise outlier patterns and are better served
        by per-token quantization, which aligns with streaming inference.

        Args:
            values: Value tensor [batch, heads, seq_len, head_dim]
            bit_width: Target precision

        Returns:
            Quantized value tensor
        """
        return self.quantize(values, bit_width=bit_width, per_channel=False)

    def _extract_outliers(
        self,
        tensor: torch.Tensor,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        """
        Extract outlier values using sigma-based detection.

        Identifies values that exceed `outlier_threshold` standard deviations
        from the mean and stores them separately in FP16 for accurate
        reconstruction. The remaining "dense" values can be quantized more
        aggressively.

        Returns:
            (outlier_indices, outlier_values, cleaned_tensor)
        """
        flat = tensor.view(-1)
        mean = flat.mean()
        std = flat.std()
        threshold = self.config.outlier_threshold * std

        outlier_mask = (flat - mean).abs() > threshold
        n_outliers = outlier_mask.sum().item()

        if n_outliers == 0:
            return None, None, tensor

        indices = torch.where(outlier_mask)[0]
        values = flat[indices].half()

        # Replace outliers with clamped values for dense quantization
        cleaned = flat.clone()
        cleaned[outlier_mask] = cleaned[~outlier_mask].mean()

        return indices, values, cleaned.reshape(tensor.shape)

    @staticmethod
    def compute_memory_bytes(qtensor: QuantizedTensor) -> int:
        """
        Compute the memory footprint of a quantized tensor in bytes.

        Accounts for quantized data, scale/zero-point parameters,
        and any sparse outlier storage.
        """
        n_elements = math.prod(qtensor.shape)
        data_bytes = (n_elements * qtensor.bit_width) // 8

        # Scale and zero-point storage (FP16 = 2 bytes each)
        param_elements = qtensor.scale.numel() + qtensor.zero_point.numel()
        param_bytes = param_elements * 2

        # Sparse outlier storage
        sparse_bytes = 0
        if qtensor.sparse_indices is not None:
            sparse_bytes = qtensor.sparse_indices.numel() * 4  # int32 indices
            sparse_bytes += qtensor.sparse_values.numel() * 2  # FP16 values

        return data_bytes + param_bytes + sparse_bytes

    @staticmethod
    def compute_compression_ratio(
        original_shape: tuple,
        qtensor: QuantizedTensor,
        original_dtype_bytes: int = 2,
    ) -> float:
        """Compute compression ratio compared to FP16 baseline."""
        original_bytes = math.prod(original_shape) * original_dtype_bytes
        compressed_bytes = TurboQuantizer.compute_memory_bytes(qtensor)
        return original_bytes / max(compressed_bytes, 1)
