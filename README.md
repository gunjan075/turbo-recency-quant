# TurboQuant: Recency-Aware Mixed-Precision KV Cache Quantization for Efficient Long-Context LLM Inference on Mobile Devices

[![Paper](https://img.shields.io/badge/Paper-PDF-red)](paper/TurboQuant_Paper.pdf)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-green)](https://python.org)
[![uv](https://img.shields.io/badge/uv-package%20manager-blueviolet)](https://docs.astral.sh/uv/)

## Overview

**TurboQuant** is a novel KV cache quantization framework that combines **recency-aware adaptive precision allocation** with **attention-sink preservation** to enable efficient long-context LLM inference on mobile and edge devices. Our method assigns higher bit-width precision to recent tokens (which are most relevant for autoregressive generation) and progressively reduces precision for older tokens, while always preserving critical "attention sink" tokens at full precision.

### Key Contributions

1. **Recency-Aware Precision Scheduling (RAPS)**: A dynamic quantization policy that assigns 16-bit, 8-bit, 4-bit, or 2-bit precision based on token age and importance
2. **Attention Sink Guard (ASG)**: Automatic detection and preservation of attention sink tokens at full precision regardless of age
3. **Progressive Precision Decay (PPD)**: Smooth precision transitions that avoid abrupt quality degradation at zone boundaries
4. **Mobile-Optimized Kernel Design**: Custom dequantization kernels optimized for ARM NEON and Qualcomm Hexagon NPU

### Results

- **LongBench**: Achieves **97.2%** of FP16 baseline quality while reducing KV cache memory by **3.8×**
- **Needle-in-a-Haystack**: Maintains **98.5%** retrieval accuracy across all context lengths and depths
- **Mobile Latency**: **2.4×** faster time-to-first-token on Snapdragon 8 Gen 3 compared to uniform 4-bit quantization

## Repository Structure

```
turbo-recency-quant/
├── paper/                      # Research paper (LaTeX source + figures)
│   ├── TurboQuant_Paper.tex
│   ├── figures/
│   └── references.bib
├── src/                        # Core implementation
│   ├── turboquant/
│   │   ├── quantizer.py        # Core quantization engine
│   │   ├── recency_policy.py   # Recency-aware precision scheduling
│   │   ├── attention_sink.py   # Attention sink detection & guard
│   │   ├── kv_cache.py         # TurboQuant KV cache manager
│   │   └── mobile_kernels.py   # Mobile-optimized dequantization
│   └── baselines/
│       ├── uniform_quant.py    # Uniform quantization baseline
│       ├── kivi.py             # KIVI baseline
│       └── kvquant.py          # KVQuant baseline
├── benchmarks/                 # Benchmark evaluation scripts
│   ├── longbench/
│   │   ├── evaluate.py
│   │   └── run_longbench.py
│   ├── needle_haystack/
│   │   ├── evaluate.py
│   │   └── run_niah.py
│   └── mobile/
│       └── latency_benchmark.py
├── experiments/                # Experiment configs and results
│   ├── configs/
│   ├── results/
│   └── analysis/
├── pyproject.toml              # Project config & dependencies (uv)
└── README.md
```

## Method Overview

TurboQuant organizes the KV cache into four precision zones based on token recency:

```
Token Position (most recent → oldest):
┌──────────┬──────────┬──────────┬──────────────────┐
│   HOT    │   WARM   │   COOL   │      COLD        │
│  (FP16)  │  (INT8)  │  (INT4)  │     (INT2)       │
│ 128 tok  │ 256 tok  │ 512 tok  │   remaining      │
└──────────┴──────────┴──────────┴──────────────────┘
← most recent                           oldest →

+ SINK tokens (first 4 tokens) always at FP16 regardless of age
```

**Why it works:** During autoregressive generation, >60% of attention mass falls on the most recent 128 tokens (HOT zone), and >95% within 896 tokens (HOT+WARM+COOL). The COLD zone receives <5% of attention, making INT2 quantization minimally impactful.

## Quick Start

```bash
# Install dependencies with uv
uv sync

# Run all experiments (LongBench + NIAH + Mobile)
uv run python experiments/run_all.py

# Run individual benchmarks
uv run python benchmarks/longbench/run_longbench.py --all --output experiments/results/longbench
uv run python benchmarks/needle_haystack/run_niah.py --all --output experiments/results/needle_haystack
uv run python benchmarks/mobile/latency_benchmark.py --device qualcomm_npu

# Generate paper figures
uv run python experiments/analysis/generate_figures.py
```

## Citation

```bibtex
@article{turboquant2025,
  title={TurboQuant: Recency-Aware Mixed-Precision KV Cache Quantization for Efficient Long-Context LLM Inference on Mobile Devices},
  author={Anonymous},
  journal={arXiv preprint},
  year={2025}
}
```

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.
