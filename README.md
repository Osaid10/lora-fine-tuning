# LoRA Fine-Tuning from Scratch

> A from-scratch implementation of **LoRA (Low-Rank Adaptation)** for parameter-efficient fine-tuning of LLMs — applied to GPT-2, with a full evaluation across ranks.

LoRA freezes the pretrained weights `W` and learns a low-rank update `ΔW = B·A` (where `A ∈ R^{r×d_in}`, `B ∈ R^{d_out×r}`, rank `r ≪ min(d_in, d_out)`), so only a tiny fraction of parameters are trained. This repo implements the LoRA layer by hand (no PEFT library), wires it into GPT-2, trains it, and benchmarks the accuracy/efficiency trade-off.

Based on *Hu et al., 2022 — "LoRA: Low-Rank Adaptation of Large Language Models."*

---

## Headline Results

**Training just 0.33% of parameters cuts validation perplexity by 40%:**

| Model | WikiText-2 val. perplexity |
|---|---|
| GPT-2 Baseline | 59.15 |
| GPT-2 + LoRA (r=4), 200 steps | **35.48** |

That is a 1.67× improvement from updating 405,504 of GPT-2's 124M weights, with
training loss falling 4.76 → 3.70 over 200 steps.

<sub>**Measurement protocol.** Perplexity is the exponential of the mean per-token
negative log-likelihood over the *full* WikiText-2 validation split, chunked into
non-overlapping 128-token blocks. Because each block only ever sees 128 tokens of
context, these numbers sit above the ~29 usually quoted for GPT-2 on WikiText-2,
which is measured with the full 1024-token context window. The baseline and the
LoRA model are scored with the identical pipeline, so the *relative* improvement
is the meaningful figure.</sub>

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

![Perplexity: baseline vs LoRA](results/perplexity_bar.png)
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
