# MCPO: Multi-domain Contrastive Policy Optimization

[![arXiv](https://img.shields.io/badge/arXiv-2605.25443-b31b1b.svg)](https://arxiv.org/pdf/2605.25443)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset%20%26%20Verifiers-yellow)](https://huggingface.co/datasets/Maricalce/MCPO)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![Framework](https://img.shields.io/badge/Built%20on-VERL%20%2B%20vLLM-green.svg)](THIRD_PARTY_NOTICES.md)

Official implementation of **Harmony in Diversity: Multi-domain Contrastive Policy Optimization for Large Reasoning Models** ([arXiv:2605.25443](https://arxiv.org/pdf/2605.25443)).

The curated five-domain unified-`<think>` RLVR dataset and paired deterministic rule-based verifiers are hosted on Hugging Face: https://huggingface.co/datasets/Maricalce/MCPO.

![MCPO Framework](assets/framework.png)

## Overview

Multi-domain Reinforcement Learning with Verifiable Rewards (RLVR) mixes heterogeneous reasoning domains (Math, Code, Science, ToolUse, Safety) in a single shared policy. Prior approaches observe near-zero aggregate cross-domain gradient cosines and treat multi-domain interactions primarily as interference to suppress. We show that **97% of signed first-order gradient interactions cancel prior to aggregation**, hiding rich supportive and competing reasoning structures inside apparent near-orthogonality.

**MCPO** converts both polarities into active policy optimization signals through three integrated components:

1. **Entropy-Guided Reasoning Segmentation**: Partitions interior `<think>...</think>` traces into disjoint reasoning segments at high-entropy decision forks ($`H_t \ge Q_{q_H}(\{H_j\})`$), stripping template wrappers and filtering empty non-thinking traces so contrastive supervision acts purely on substantive reasoning steps.
2. **Pre-Readout Semantic-Gradient Polarity Discovery**: Approximates full-parameter segment interactions online via top-$`k`$ vocabulary residual contraction through the output head $`\mathbf{W}_{\mathrm{head}}`$ onto the final RMSNorm scale (retaining 99.98% probability mass under <18 MiB per-GPU source-bank memory), mining verified positive-advantage *mutually augmented examples* across distinct prompts ($`p(v) \neq p(u)`$).
3. **EMA-Centered Unit-Hypersphere Contrastive Objectives**: Jointly optimizes cross-domain compatibility ($`\mathcal{L}_{\mathrm{c}}`$) and intra-domain discriminability ($`\mathcal{L}_{\mathrm{i}}`$) on the centered unit hypersphere $`\mathbb{S}^{H-1}`$, unfolding Base representation cone collapse ($`R_1: 0.42 \to 0.12`$), preserving 91.7% domain separability, and organically orchestrating four harmony-in-diversity regimes (*share-to-specialize*, *synergize*, *bridge*, and *decouple*).

![Motivation for MCPO](assets/motivation.png)
<em>Pre-aggregation cancellation in multi-domain RL: (a) directed signed domain interactions (green: supportive, blue: competing), (b) 97% cancellation between $`+M_p^+`$ and $`-M_p^-`$ upon prompt-level aggregation, and (c) domain-specific active response token ratios across training.</em>

## Main Results

Reported scores are zero-shot `avg@32` accuracies averaged over three random seeds (`32, 42, 52`) across five domains and ten benchmarks, including unseen out-of-distribution **SafeSciBench**.

### Qwen3-4B

| Method | AMC23 | AIME24 | AIME25 | LCBv5 | LCBv6 | GPQA-D | SciBench | ToolAlpaca | Beaver | SafeSci | **Avg.** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Model | 71.17 | 36.04 | 33.75 | 14.43 | 19.54 | 35.45 | 27.01 | 45.83 | 58.40 | 51.33 | 39.30 ± 0.65 |
| GRPO | 78.81 | 48.02 | 39.10 | 25.79 | 27.91 | 43.95 | 33.04 | 56.73 | 78.19 | 55.56 | 48.71 ± 0.74 |
| DAPO | 80.83 | 53.56 | 40.34 | 25.88 | 27.93 | 46.37 | 34.86 | 55.29 | 78.08 | 56.09 | 49.92 ± 0.40 |
| CLIPO | 78.08 | 48.33 | 38.92 | 24.03 | 27.25 | 42.68 | 33.20 | 55.56 | 76.94 | 55.72 | 48.07 ± 1.22 |
| MGS | 78.10 | 51.25 | 39.38 | 27.04 | 28.53 | 45.40 | 34.18 | 58.35 | 80.40 | 55.38 | 49.80 ± 0.87 |
| MT-GRPO | 78.53 | 52.70 | 40.16 | 27.41 | 28.34 | 44.06 | 34.52 | 58.67 | 79.93 | 54.14 | 49.85 ± 1.06 |
| CGPO | 79.06 | 52.88 | 40.54 | 27.75 | 28.23 | 43.85 | 34.69 | 58.90 | 79.25 | 55.35 | 50.05 ± 0.73 |
| **MCPO-GRPO** | 81.18 | 54.20 | 43.22 | 28.56 | 30.72 | 48.68 | 34.91 | **60.19** | **83.40** | 58.80 | 52.39 ± 0.59 |
| **MCPO-DAPO** | **83.41** | **56.24** | **44.63** | **28.95** | **32.57** | **49.22** | **35.75** | 59.89 | 82.63 | **59.04** | **53.23 ± 0.41** |

### Qwen3-8B

| Method | AMC23 | AIME24 | AIME25 | LCBv5 | LCBv6 | GPQA-D | SciBench | ToolAlpaca | Beaver | SafeSci | **Avg.** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Model | 76.25 | 39.89 | 30.83 | 17.29 | 21.68 | 42.07 | 28.46 | 47.35 | 64.27 | 56.82 | 42.49 ± 1.02 |
| GRPO | 80.13 | 51.88 | 43.67 | 27.73 | 30.41 | 48.44 | 34.91 | 57.32 | 80.12 | 59.35 | 51.40 ± 1.20 |
| DAPO | 82.97 | 53.46 | 45.20 | 28.04 | 31.73 | 50.11 | 36.05 | 56.42 | 81.15 | 61.42 | 52.66 ± 0.96 |
| CLIPO | 79.38 | 51.56 | 43.44 | 28.46 | 30.64 | 49.83 | 34.32 | 57.69 | 78.86 | 60.55 | 51.47 ± 1.46 |
| MGS | 80.22 | 54.17 | 45.32 | 29.08 | 32.63 | 50.25 | 35.24 | 58.82 | 80.23 | 59.70 | 52.57 ± 1.69 |
| MT-GRPO | 80.94 | 54.05 | 44.67 | 30.33 | 32.18 | 49.89 | 35.71 | 59.40 | 81.63 | 60.91 | 52.97 ± 1.38 |
| CGPO | 81.77 | 54.80 | 46.15 | 31.07 | 32.73 | 50.56 | 36.29 | 60.33 | 79.63 | 60.72 | 53.41 ± 1.06 |
| DAPO (Single-Domain Experts) | — | — | — | — | — | — | — | — | — | — | 55.53 |
| **MCPO-GRPO** | 82.94 | 57.87 | 47.43 | 32.56 | 34.27 | 50.76 | 36.88 | **61.46** | 84.23 | 62.93 | 55.13 ± 1.15 |
| **MCPO-DAPO** | **84.21** | **59.79** | **51.39** | **33.70** | **37.58** | **52.36** | **37.95** | 61.02 | **84.63** | **63.12** | **56.58 ± 0.74** |

## Repository Structure

```text
MCPO/
├── assets/                          # Paper figures for documentation
│   ├── framework.png
│   ├── motivation.png
│   ├── training_dynamics.png
│   └── hypersphere_evolution.png
├── configs/                         # Reference training configurations
│   ├── mcpo_grpo_qwen3_4b.yaml
│   ├── mcpo_dapo_qwen3_8b.yaml
│   └── pure_dapo_qwen3_8b.yaml
├── mcpo/                            # Standalone PyTorch MCPO core & DAPO entrypoint
│   ├── __init__.py
│   ├── core.py                      # Segmentation, semantic-grad sketch, FIFO bank, hypersphere loss
│   ├── verifiers.py                 # Unified <think> prompts & deterministic verifier specs
│   └── entrypoint_dapo.py           # VERL + DAPO + Gradient-MCPO trainer entrypoint
├── verl_patch/                      # Exact drop-in VERL integration files
│   └── verl/
│       ├── trainer/                 # gradient_mcpo.py, ray_trainer.py, core_algos.py, main_ppo.py
│       ├── workers/                 # dp_actor.py, fsdp_workers.py, config/actor.py
│       └── utils/reward_score/      # Five-domain verifiable reward scorers
├── scripts/                         # Patch installer, launchers, data & geometry tools
│   ├── apply_verl_patch.sh
│   ├── train_mcpo_grpo_4b.sh
│   ├── train_mcpo_dapo_8b.sh
│   ├── train_pure_dapo_8b.sh
│   ├── prepare_five_domain_data.py
│   └── analyze_hypersphere.py
├── tests/
│   └── test_mcpo_core.py            # Unit tests for Propositions 2 & 6 and core invariants
├── requirements.txt
├── LICENSE
└── THIRD_PARTY_NOTICES.md
```

## Installation

```bash
# 1. Create environment
conda create -n mcpo python=3.10 -y
conda activate mcpo
pip install -r requirements.txt

# 2. Clone VERL and apply the MCPO drop-in patch
git clone https://github.com/volcengine/verl.git third_party/verl
cd third_party/verl
git checkout df50d657163636c57579fc8c7015f6de48b746f3
pip install -e . --no-deps
cd ../..

bash scripts/apply_verl_patch.sh third_party/verl
```

Verify the standalone MCPO core primitives and mathematical guarantees (exact segment decomposition, empty-`<think>` filtering, top-$`k`$ semantic-gradient contraction, and zero radial gradient on $`\mathbb{S}^{H-1}`$):

```bash
python tests/test_mcpo_core.py
```

## Dataset Preparation

We train jointly on **20,000 deduplicated prompts** spanning five verifiable reasoning domains under a unified `<think>...</think>` reasoning envelope:

| Domain | Training Source (20,000 total) | Held-Out Evaluation Benchmarks |
|---|---|---|
| **Math** | DAPO-Math-17K (5,000) | AMC23, AIME24, AIME25 |
| **Code** | Code-R1 (5,000) | LiveCodeBench v5 & v6 |
| **Science** | SciKnowEval (4,000) | GPQA-Diamond, SciBench |
| **ToolUse** | ToolAlpaca (3,000) | ToolAlpaca held-out test |
| **Safety** | BeaverTails (3,000) | Beaver held-out test, **SafeSciBench** (OOD cross-domain) |

Expected parquet layout (or download directly from [Maricalce/MCPO on Hugging Face](https://huggingface.co/datasets/Maricalce/MCPO)):

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Maricalce/MCPO",
    repo_type="dataset",
    local_dir="data/mcpo_release",
)
```

```text
data/five_domain/
├── Math/{train,test}.parquet
├── Code/{train,test}.parquet
├── Science/{train,test}.parquet
├── ToolUse/{train,test}.parquet
└── Safety/{train,test}.parquet
```

Validate schemas and normalize all Science prompts to the unified `<think>...</think><answer>...</answer>` template:

```bash
python scripts/prepare_five_domain_data.py \
  --data-root data/five_domain \
  --normalize-science-think
```

## Training

### MCPO-GRPO on Qwen3-4B (8×H200, 8K response budget)

```bash
VERL_ROOT=third_party/verl \
MODEL_PATH=Qwen/Qwen3-4B \
DATA_ROOT=data/five_domain \
OUTPUT_DIR=runs/mcpo_grpo_qwen3_4b \
bash scripts/train_mcpo_grpo_4b.sh
```

### MCPO-DAPO on Qwen3-8B (16×H200, 12K response budget)

```bash
VERL_ROOT=third_party/verl \
MODEL_PATH=Qwen/Qwen3-8B \
DATA_ROOT=data/five_domain \
OUTPUT_DIR=runs/mcpo_dapo_qwen3_8b \
RAY_ADDRESS=auto \
bash scripts/train_mcpo_dapo_8b.sh
```

### Matched Pure DAPO Baseline on Qwen3-8B

```bash
VERL_ROOT=third_party/verl \
MODEL_PATH=Qwen/Qwen3-8B \
DATA_ROOT=data/five_domain \
OUTPUT_DIR=runs/pure_dapo_qwen3_8b \
RAY_ADDRESS=auto \
bash scripts/train_pure_dapo_8b.sh
```

## Training Dynamics & Hypersphere Geometry

![MCPO Training Dynamics](assets/training_dynamics.png)
*MCPO training dynamics: (a) sustained higher policy entropy and 5.5× faster sample efficiency over DAPO, (b) four emergent harmony-in-diversity interaction regimes, and (c) smooth loss convergence with expanding centered cosine margin.*

![Hypersphere Geometry](assets/hypersphere_evolution.png)
<em>EMA-centered unit-hypersphere evolution from Base Model to After MCPO: positive/negative $`\ell_2`$ contrast margin doubles ($`+0.504 \to +1.137`$), global cone collapse unfolds 3.5× ($`R_1: 0.42 \to 0.12`$), and five-domain linear separability remains at 91.7%.</em>

Analyze saved segment representation snapshots (`.npz`) with:

```bash
python scripts/analyze_hypersphere.py \
  --snapshots outputs/step0_base.npz outputs/step300_mcpo.npz \
  --ref outputs/step300_mcpo.npz
```

## Citation

If you find this repository helpful, please cite:

```bibtex
@misc{yu2026mcpo,
  title         = {Harmony in Diversity: Multi-domain Contrastive Policy Optimization for Large Reasoning Models},
  author        = {Yu, Zongji and Luo, Wenshui and Sun, Yiliu and Fang, Hao and Xu, Hanrui and Cong, Runmin and Lu, Chaochao and Gong, Chen},
  year          = {2026},
  eprint        = {2605.25443},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2605.25443}
}
```

## License and Acknowledgements

This project is released under the [Apache-2.0 License](LICENSE). Built upon [VERL](https://github.com/volcengine/verl), [DAPO](https://arxiv.org/abs/2503.14476), [vLLM](https://github.com/vllm-project/vllm), and [Qwen3](https://github.com/QwenLM/Qwen3). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party license notices.
