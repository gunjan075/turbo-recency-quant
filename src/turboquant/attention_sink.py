"""
Attention Sink Guard (ASG) for TurboQuant.

Detects and preserves "attention sink" tokens at full FP16 precision
regardless of their age in the sequence. Attention sinks are the initial
tokens that receive disproportionately high attention scores due to the
Softmax normalization constraint — they act as "dump" targets for excess
attention mass and are critical for model stability.

Reference: Xiao et al., "Efficient Streaming Language Models with Attention Sinks" (ICLR 2024)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class SinkGuardConfig:
    """Configuration for attention sink detection and preservation."""
    # Static sink detection
    n_static_sinks: int = 4          # Number of initial tokens always treated as sinks
    # Dynamic sink detection
    enable_dynamic_detection: bool = True
    attention_threshold: float = 0.05  # Min avg attention share to qualify as sink
    min_layer_agreement: float = 0.5   # Fraction of layers that must agree on sink status
    # Memory
    max_sink_tokens: int = 16          # Maximum number of sink tokens to preserve


class AttentionSinkGuard:
    """
    Detects and protects attention sink tokens from aggressive quantization.

    Attention sinks are tokens (typically the first few in a sequence) that
    receive outsized attention scores across layers and heads. Quantizing
    these tokens aggressively causes model instability — perplexity spikes
    and generation quality collapse.

    TurboQuant's ASG module provides two detection strategies:

    1. **Static detection**: The first N tokens are always preserved at FP16.
       This is simple, fast, and sufficient for most models.

    2. **Dynamic detection**: Analyzes attention score distributions across
       layers to identify tokens that consistently attract high attention,
       even if they aren't at the sequence start (e.g., special tokens,
       high-entropy anchors).
    """

    def __init__(self, config: Optional[SinkGuardConfig] = None):
        self.config = config or SinkGuardConfig()
        self._cached_sink_mask: Optional[torch.Tensor] = None
        self._cached_seq_len: int = 0

    def get_static_sink_mask(self, seq_len: int, device: torch.device = torch.device("cpu")) -> torch.Tensor:
        """
        Create a boolean mask for statically-identified sink tokens.

        The first `n_static_sinks` positions are marked True (preserve at FP16).

        Args:
            seq_len: Current sequence length
            device: Target device for the mask tensor

        Returns:
            Boolean tensor of shape [seq_len] where True = sink token
        """
        mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
        n_sinks = min(self.config.n_static_sinks, seq_len)
        mask[:n_sinks] = True
        return mask

    def detect_dynamic_sinks(
        self,
        attention_scores: torch.Tensor,
        seq_len: int,
    ) -> torch.Tensor:
        """
        Dynamically detect attention sink tokens from attention score distributions.

        Analyzes attention patterns across layers and heads to find tokens that
        consistently attract high attention mass — these are the "heavy hitters"
        that must be preserved at full precision.

        Args:
            attention_scores: Attention weights [n_layers, batch, heads, seq_len, seq_len]
                              or list of per-layer tensors
            seq_len: Current sequence length

        Returns:
            Boolean tensor of shape [seq_len] marking detected sink tokens
        """
        device = attention_scores.device if isinstance(attention_scores, torch.Tensor) else torch.device("cpu")

        if isinstance(attention_scores, (list, tuple)):
            attention_scores = torch.stack(attention_scores)

        n_layers = attention_scores.shape[0]

        # Average attention received by each token across all queries, heads, layers
        # attention_scores shape: [n_layers, batch, heads, q_len, kv_len]
        # We want the average attention each KV position receives
        avg_attn_per_token = attention_scores.mean(dim=(1, 2, 3))  # [n_layers, kv_len]

        # For each layer, identify tokens exceeding the threshold
        is_sink_per_layer = avg_attn_per_token > self.config.attention_threshold  # [n_layers, kv_len]

        # Require agreement across minimum fraction of layers
        layer_agreement = is_sink_per_layer.float().mean(dim=0)  # [kv_len]
        dynamic_mask = layer_agreement >= self.config.min_layer_agreement

        # Limit total number of sink tokens
        if dynamic_mask.sum() > self.config.max_sink_tokens:
            # Keep top-k by average attention score
            avg_scores = avg_attn_per_token.mean(dim=0)
            _, top_indices = avg_scores.topk(self.config.max_sink_tokens)
            limited_mask = torch.zeros_like(dynamic_mask)
            limited_mask[top_indices] = True
            dynamic_mask = limited_mask

        return dynamic_mask

    def get_sink_mask(
        self,
        seq_len: int,
        attention_scores: Optional[torch.Tensor] = None,
        device: torch.device = torch.device("cpu"),
    ) -> torch.Tensor:
        """
        Get the combined sink mask (static + optional dynamic detection).

        Args:
            seq_len: Current sequence length
            attention_scores: Optional attention weights for dynamic detection
            device: Target device

        Returns:
            Boolean mask [seq_len] where True = preserve at FP16
        """
        # Static sinks
        mask = self.get_static_sink_mask(seq_len, device=device)

        # Dynamic sinks (if enabled and attention scores available)
        if self.config.enable_dynamic_detection and attention_scores is not None:
            dynamic_mask = self.detect_dynamic_sinks(attention_scores, seq_len)
            mask = mask | dynamic_mask.to(device)

        # Cache for reuse
        self._cached_sink_mask = mask
        self._cached_seq_len = seq_len

        return mask

    def get_sink_indices(self, seq_len: int, device: torch.device = torch.device("cpu")) -> torch.Tensor:
        """Get indices of sink tokens (for selective FP16 storage)."""
        mask = self.get_static_sink_mask(seq_len, device=device)
        return torch.where(mask)[0]

    def n_sink_tokens(self, seq_len: int) -> int:
        """Number of tokens that will be preserved at FP16."""
        if self._cached_sink_mask is not None and self._cached_seq_len == seq_len:
            return self._cached_sink_mask.sum().item()
        return min(self.config.n_static_sinks, seq_len)
