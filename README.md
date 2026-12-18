<h1 align="center">[ICLR 2027] DiT-Reward:<br>Generative Representations for Text-to-Image Reward Modeling</h1>

<p align="center">
  <a href="https://www.tsinghua.edu.cn/en/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/tsinghua-logo-dark.png">
      <img src="assets/tsinghua-logo.png" alt="Tsinghua University" height="46">
    </picture>
  </a>
  &emsp;&emsp;&emsp;
  <a href="https://www.jd.com/">
    <img src="assets/jd-logo.png" alt="JD.com — 京东" height="46">
  </a>
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=p8xNqw3W5Y"><img src="https://img.shields.io/badge/ICLR%202027-Accepted-brightgreen" alt="ICLR 2027 — Accepted"></a>
  <a href="https://arxiv.org/abs/2606.23626"><img src="https://img.shields.io/badge/arXiv-2606.23626-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/TraitorYomi"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Models-DiT--Reward-yellow" alt="Hugging Face models"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code%20License-MIT-blue.svg" alt="Code license: MIT"></a>
</p>

---

## Overview

Pretrained text-to-image Diffusion Transformers (DiT / MMDiT) already learn rich, text-conditioned visual representations of composition, fine-grained detail, and prompt alignment during generative pretraining. **DiT-Reward** repurposes these pretrained generative backbones directly as human-preference reward models.

Given an image–prompt pair $(x, p)$, DiT-Reward encodes the image into a near-clean latent $z_\tau = (1 - \tau) z_0 + \tau \epsilon$, runs a single forward pass through the DiT backbone with frozen text encoders and VAE, pools and concatenates image-token features from selected middle-to-late transformer blocks, and maps them to a scalar preference score $r(x, p)$ via a lightweight MLP head.

<p align="center">
  <img src="assets/architecture.png" alt="DiT-Reward architecture" width="92%">
</p>

This repository provides:
- **Portable inference** for SD3.5-Medium, SD3.5-Large, and Qwen-Image reward models.
- **Preference training** code for full-backbone fine-tuning with frozen VAE and text encoders.
- **Reproducible evaluation** scripts for resumable pair scoring and validation-calibrated Pick-a-Pic evaluation.

---

## Key Findings & Results

### 1. Preference Signals in Pretrained DiTs

Do preference-relevant features already exist before reward-model fine-tuning? With the pretrained **SD3.5-Large backbone frozen**, training only a lightweight reward head (~10M parameters) achieves **72.3% HPDv3 accuracy**. This isolates information inherited from generative pretraining from information learned through backbone adaptation.

Depth probing further reveals where this information is concentrated and how different stages complement one another:

| Frozen-backbone representation probe | HPDv3 accuracy |
|---|---:|
| Single layer: 0 | 58.71% |
| Single layer: 24 | 71.98% |
| Within-block pair: B1 + B1 | 69.55% |
| Within-block pair: B2 + B2 | 71.65% |
| Cross-block pair: B1 + B2 | **72.65%** |

<sub>B1 covers layers 12–17; B2 covers layers 20–25. These are frozen-representation probes, not the full-backbone single- vs. multi-layer training ablation.</sub>

Together, these results show that pretrained DiT features already support preference prediction, with the strongest single-layer signal in the middle-to-late layers and complementary information across distinct stages. This motivates DiT-Reward's multi-layer readout.

### 2. Human Preference Benchmarks

Evaluated across four standard text-to-image human preference benchmarks (pairwise accuracy, %):

| Model | ImageReward | PickScore | HPDv2 | HPDv3 |
|---|---:|---:|---:|---:|
| *Vision-encoder / VLM baselines* | | | | |
| CLIP ViT-H/14 | 57.1 | 60.8 | 65.1 | 48.6 |
| Aesthetic Score Predictor | 57.4 | 56.8 | 76.8 | 59.9 |
| ImageReward | 65.1 | 61.1 | 74.0 | 58.6 |
| PickScore | 61.6 | **70.5** | 79.8 | 65.6 |
| HPS | 61.2 | 66.7 | 77.6 | 63.8 |
| HPSv2 | 65.7 | 63.8 | 83.3 | 65.3 |
| MPS | **67.5** | 63.1 | 83.5 | 64.3 |
| HPSv3 | 66.8 | 65.1* | 85.4 | 76.9 |
| *Diffusion-based baselines* | | | | |
| LRM-SD1.5 | 59.2 | 67.2 | 72.4 | 54.1 |
| LRM-SDXL | 60.4 | 69.3 | 71.2 | 53.8 |
| DiNa-LRM | 60.3 | 59.9 | 82.1 | 75.0 |
| **DiT-Reward (SD3.5-Large)** | <u>67.0</u> | 66.7 | <u>85.6</u> | <u>77.6</u> |
| **DiT-Reward (Qwen-Image)** | <u>67.0</u> | <u>69.8</u> | **85.9** | **79.1** |

<sub>* Evaluated under our unified Pick-a-Pic protocol (see [data and evaluation](docs/data_and_evaluation.md)). Raw evaluation artifacts are hosted at [TraitorYomi/data](https://huggingface.co/datasets/TraitorYomi/data).</sub>

### 3. Policy Optimization (Flow-GRPO)

When used as the reward signal to optimize Stable Diffusion 3.5 Large with Flow-GRPO, DiT-Reward consistently outperforms HPSv3 along the RL trajectory under both GPT and Gemini judges prior to the reward-hacking threshold. In human evaluation at step 900, the policy trained with DiT-Reward achieves a **75.1%** overall win rate over HPSv3 (vs. 21.6% loss, 3.3% tie), with substantial improvements in visual quality (**73.1%**), detail richness (**76.6%**), and realism (**58.0%**).

<p align="center">
  <img src="assets/rl-evaluation.png" alt="Flow-GRPO training curves and human preference evaluation" width="85%">
</p>

<sub>Note: The end-to-end Flow-GRPO RL training pipeline is not bundled in this release; see [release scope](docs/reproduction.md).</sub>

---

## Model Zoo

| Model | Backbone | Hugging Face | Weight License |
|---|---|---|---|
| **DiT-Reward-SD35-Medium** | SD3.5-Medium | [`TraitorYomi/DiT-Reward-SD35-Medium`](https://huggingface.co/TraitorYomi/DiT-Reward-SD35-Medium) | Stability AI Community License |
| **DiT-Reward-SD35-Large** | SD3.5-Large | [`TraitorYomi/DiT-Reward-SD35-Large`](https://huggingface.co/TraitorYomi/DiT-Reward-SD35-Large) | Stability AI Community License |
| **DiT-Reward-Qwen-Image** | Qwen-Image | [`TraitorYomi/DiT-Reward-Qwen-Image`](https://huggingface.co/TraitorYomi/DiT-Reward-Qwen-Image) | Apache-2.0 |

For exact feature-block indices, checkpoint provenance, and verification details, see [docs/reproduction.md](docs/reproduction.md).

The original anonymous repositories remain available to preserve links in the paper and review discussion. The official releases above contain the same model weights and inference code, with updated model cards.

---

## Quick Start

### Installation

Requires Python 3.10+ and a CUDA-compatible PyTorch / torchvision installation.

```bash
git clone https://github.com/yomi1117/DiT-Reward.git
cd DiT-Reward
python -m pip install -e .

# Optional: install training dependencies
python -m pip install -e '.[train]'
```

### Python API

> For SD3.5 models, ensure you have accepted the base model's access terms on Hugging Face and logged in (`huggingface-cli login`). You can also pass `backbone_path="pretrained/sd35-large"` to load frozen text encoders from a local copy.

```python
import torch
from dit_reward.inference import DiTReward

torch.manual_seed(0)
model = DiTReward.from_pretrained(
    "TraitorYomi/DiT-Reward-SD35-Large",
    device="cuda",
    verify_hashes=True,
)

scores = model.score(
    ["example.png"],
    ["A red bicycle beside a tree."],
    batch_size=1,
)
print(scores)
```

### Command-Line Scoring

```bash
python scripts/score_images.py \
  --model large \
  --image example.png \
  --prompt "A red bicycle beside a tree." \
  --batch-size 1 \
  --output results/example.json
```

---

## Training & Evaluation

### Preference Training

Download the base model, prepare your preference pairs following the JSON schema in [docs/data_and_evaluation.md](docs/data_and_evaluation.md), update the paths in `configs/*.yaml`, and launch distributed training:

```bash
python scripts/download_base.py --model medium --output pretrained/sd35-medium

torchrun --standalone --nnodes=1 --nproc_per_node=8 \
  -m dit_reward.training.train --config configs/medium.yaml --tag medium-fullft
```

### Pairwise Evaluation (Pick-a-Pic)

```bash
# Score validation and test splits (resumable, requires pinned HF commit revision)
python scripts/score_pairs.py \
  --repo TraitorYomi/DiT-Reward-SD35-Large \
  --revision <40-char-hf-commit> \
  --input data/pickapic/validation.json \
  --output-dir results/pickapic-validation \
  --batch-pairs 1

# Calibrate tie threshold on validation and evaluate on test
python scripts/evaluate_pickapic.py \
  --validation results/pickapic-validation/scores.jsonl \
  --test results/pickapic-test/scores.jsonl \
  --grid-spacing 0.05 \
  --output results/pickapic-metrics.json
```

---

## Documentation

- [Reproduction & Release Scope](docs/reproduction.md) — checkpoint provenance, training budgets, and environment notes.
- [Data & Evaluation Protocol](docs/data_and_evaluation.md) — pair dataset format and Pick-a-Pic threshold calibration.
- [Layer Ablation](docs/layer_ablation.md) — matched SD3.5-Medium full-finetuning single- vs. multi-layer ablation.
- [Limitations & Prior Work](docs/limitations.md) — scope boundaries and discussion of related diffusion reward methods.

---

## Acknowledgements & License

We thank [HPSv3](https://github.com/MizzenAI/HPSv3) for the upstream code and data conventions, LRM for prior diffusion-native / MMDiT reward exploration, and [Flow-GRPO](https://github.com/yifan123/flow_grpo) for the policy-optimization framework.

- **Code**: Released under the [MIT License](LICENSE) (see [NOTICE](NOTICE) for upstream attributions).
- **Model Weights & Datasets**: Subject to their respective upstream licenses (Stability AI Community License for SD3.5 derivatives, Apache-2.0 for Qwen-Image derivatives).

## Citation

If you find DiT-Reward useful in your research, please cite:

```bibtex
@inproceedings{yang2027ditreward,
  title     = {DiT-Reward: Generative Representations for Text-to-Image Reward Modeling},
  author    = {Yang, Yuanming and Ma, Guo-Qing and Wang, Bo and Zhang, Yuan and Tang, Wei-Yu and Li, Chen-Yi and Huang, Hao-Yang and Duan, Nan},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=p8xNqw3W5Y}
}
```
