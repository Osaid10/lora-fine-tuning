# LoRA Fine-Tuning from Scratch

> A from-scratch implementation of **LoRA (Low-Rank Adaptation)** for parameter-efficient fine-tuning of LLMs — applied to GPT-2, with a full evaluation across ranks.

LoRA freezes the pretrained weights `W` and learns a low-rank update `ΔW = B·A` (where `A ∈ R^{r×d_in}`, `B ∈ R^{d_out×r}`, rank `r ≪ min(d_in, d_out)`), so only a tiny fraction of parameters are trained. This repo implements the LoRA layer by hand (no PEFT library), wires it into GPT-2, trains it, and benchmarks the accuracy/efficiency trade-off.

Based on *Hu et al., 2022 — "LoRA: Low-Rank Adaptation of Large Language Models."*

---

## Headline Results

**Training just 0.33% of parameters cuts perplexity by ~20×:**

| Model | Perplexity |
|---|---|
| GPT-2 Baseline | 8358.04 |
| GPT-2 + LoRA (r=4) | **422.11** |

**Parameter efficiency across ranks** (GPT-2, 124M params):

| Rank (r) | Trainable Params | Trainable % |
|---|---|---|
| 1 | 101,376 | 0.08% |
| 2 | 202,752 | 0.16% |
| 4 | 405,504 | 0.33% |
| 8 | 811,008 | 0.65% |
| 16 | 1,622,016 | 1.30% |
| 32 | 3,244,032 | 2.61% |
| Full Fine-Tune | 124,439,808 | 100% |

![Parameter efficiency](results/parameter_efficiency.png)
![Training loss](results/training_loss.png)

## What's Implemented

- **`lora/lora_layer.py`** — the core LoRA layer (low-rank `A`/`B` matrices, `alpha/rank` scaling), supporting both `nn.Linear` and GPT-2's `Conv1D` weights
- **`lora/apply_lora.py`** — recursively swaps target layers in a pretrained model for LoRA-wrapped versions and freezes the base weights
- **`train.py`** — training loop (rank=4, α=32) with loss logging
- **`evaluate.py`** — perplexity evaluation (baseline vs. LoRA)
- **`experiments.py`** — parameter-count / efficiency sweep across ranks
- **`results/`** — generated metrics (CSV) and plots (perplexity, training loss, parameter efficiency)

## Configuration

| Setting | Value |
|---|---|
| Base model | GPT-2 (124M) |
| LoRA rank (r) | 4 |
| LoRA alpha (α) | 32 (effective scale = α/r) |
| Framework | PyTorch + Hugging Face Transformers |

## Getting Started

```bash
# Install dependencies
pip install -r requirements.txt

# Train the LoRA adapter
python train.py

# Evaluate perplexity (baseline vs LoRA)
python evaluate.py

# Reproduce the parameter-efficiency sweep
python experiments.py
```

The interactive walkthrough is in [`LoRA_Implementation.ipynb`](LoRA_Implementation.ipynb).

## Documentation

- [`proposal.pdf`](proposal.pdf) — project proposal
- [`report.pdf`](report.pdf) — full write-up with methodology and analysis

---

*An educational, from-scratch reimplementation built to understand parameter-efficient fine-tuning end to end.*
