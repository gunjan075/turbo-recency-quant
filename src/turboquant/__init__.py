# TurboQuant: Recency-Aware Mixed-Precision KV Cache Quantization
"""
Core package for TurboQuant quantization framework.

TurboQuant combines recency-aware precision scheduling with attention-sink
preservation for efficient long-context LLM inference on mobile devices.
"""

__version__ = "0.1.0"

from turboquant.quantizer import TurboQuantizer
from turboquant.recency_policy import RecencyAwarePrecisionScheduler, PrecisionZone
from turboquant.attention_sink import AttentionSinkGuard
from turboquant.kv_cache import TurboQuantKVCache

__all__ = [
    "TurboQuantizer",
    "RecencyAwarePrecisionScheduler",
    "PrecisionZone",
    "AttentionSinkGuard",
    "TurboQuantKVCache",
]
