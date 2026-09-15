# LoRA Fine-Tuning from Scratch

[![tests](https://github.com/Osaid10/lora-fine-tuning/actions/workflows/ci.yml/badge.svg)](https://github.com/Osaid10/lora-fine-tuning/actions/workflows/ci.yml)

> A from-scratch implementation of **LoRA (Low-Rank Adaptation)** for parameter-efficient fine-tuning of LLMs — applied to GPT-2, with a full evaluation across ranks.

LoRA freezes the pretrained weights `W` and learns a low-rank update `ΔW = B·A` (where `A ∈ R^{r×d_in}`, `B ∈ R^{d_out×r}`, rank `r ≪ min(d_in, d_out)`), so only a tiny fraction of parameters are trained. This repo implements the LoRA layer by hand (no PEFT library), wires it into GPT-2, trains it, and benchmarks the accuracy/efficiency trade-off.

Based on *Hu et al., 2022 — "LoRA: Low-Rank Adaptation of Large Language Models."*

---

## Headline Results

**Training just 0.33% of parameters cuts validation perplexity by 40%:**

| Model | WikiText-2 val. perplexity |
|---|---|
| GPT-2 Baseline | 59.15 |
| GPT-2 + LoRA (r=4), 200 steps | **36.04** |

That is a 1.64× improvement from updating 405,504 of GPT-2's 124M weights.
Every number here comes from a seeded run, so `python train.py` reproduces it.

**Measurement protocol.** Perplexity is the exponential of the mean per-token
negative log-likelihood over the *full* WikiText-2 validation split, chunked into
non-overlapping 128-token blocks. Both models are scored with the identical
pipeline, so the relative improvement is the meaningful figure.

These absolute values sit above the ~29.4 usually quoted for GPT-2 on WikiText-2
because that figure uses the model's full context. Rather than assert that,
`context_check.py` measures it — scoring the untouched baseline at increasing
block sizes:

| Eval context | Blocks | Baseline perplexity |
|---|---|---|
| 128 tokens | 1,931 | 59.15 |
| 256 tokens | 965 | 44.43 |
| 512 tokens | 482 | 35.83 |
| 1024 tokens (GPT-2's full window) | 241 | **30.58** |

Perplexity falls monotonically with context and lands at 30.58, within 1.18 of the
published reference — non-overlapping blocks are slightly harsher than the strided
evaluation normally used, so landing just above it is expected. The 128-token
figure also reproduces `evaluate.py`'s baseline to the digit, via an independently
constructed loader. So the 128-token numbers are a consistent but pessimistic
measurement, not a broken one.

<sub>Worth noting honestly: the baseline at 512-token context (35.83) scores about the same
as our LoRA model at 128-token context (36.04). Context length and adaptation are
orthogonal axes — the LoRA comparison is apples-to-apples at fixed context — but it is a
useful reminder that a 39% perplexity drop on a narrow corpus is not a general
capability gain.</sub>

**Accuracy vs. rank — the curve is flat.** Each rank trains its own adapter under
an identical budget and is scored on the full validation split:

| Rank (r) | Trainable Params | Trainable % | Perplexity | vs. baseline |
|---|---|---|---|---|
| — (baseline) | 0 | 0% | 59.15 | — |
| 1 | 101,376 | 0.08% | 36.44 | −38.4% |
| 2 | 202,752 | 0.16% | **35.87** | −39.4% |
| 4 | 405,504 | 0.33% | 35.93 | −39.3% |
| 8 | 811,008 | 0.65% | 35.77 | −39.5% |
| 16 | 1,622,016 | 1.30% | 35.65 | −39.7% |
| 32 | 3,244,032 | 2.61% | 35.71 | −39.6% |
| Full Fine-Tune | 124,439,808 | 100% | not run | — |

From r=2 to r=32, perplexity moves by 0.28 while trainable parameters grow **16×**.
Re-running a single configuration shifts perplexity by ~0.45, so that entire range
is inside the noise floor — the sweep says *how small a rank suffices* (r=2), not
which rank is best. Only r=1 sits clearly apart, and even it captures most of the
available gain from 0.08% of the model. That is the low-intrinsic-rank hypothesis
in practical form: past a very low rank, capacity is not the binding constraint.

<sub>Caveat: the DataLoader is shared across ranks and its shuffle generator advances
between them, so each rank trains on a different 200-batch slice of the same seeded
stream. Rank differences therefore include batch-order noise — another reason to read
the shape of the curve rather than the ordering of rows.</sub>

![Rank sweep](results/rank_sweep.png)
![Perplexity: baseline vs LoRA](results/perplexity_bar.png)
![Parameter efficiency](results/parameter_efficiency.png)
![Training loss](results/training_loss.png)

**Merging costs nothing in quality.** Folding `W₀ + (α/r)·B·A` into the base weights
removes all 36 adapter layers and changes the logits by at most `1.5e-04` on values
spanning ±111 — float32 noise. The forward-pass timings (501.7 / 540.9 / 538.6 ms for
base / unmerged / merged) do *not* show a clean return to baseline cost: our merged
layers are `nn.Linear` where stock GPT-2 uses `Conv1D`, and these are CPU timings on a
throttled 4-core machine. Merging provably removes the extra matmul; demonstrating the
latency parity needs better conditions than we had.

## What's Implemented

**Core implementation**

- **`lora/lora_layer.py`** — the LoRA layer (low-rank `A`/`B` matrices, `alpha/rank` scaling), supporting both `nn.Linear` and GPT-2's `Conv1D` weights
- **`lora/apply_lora.py`** — recursively swaps target layers in a pretrained model for LoRA-wrapped versions and freezes the base weights
- **`lora/merge.py`** — folds `W₀ + (α/r)·B·A` back into the base weights, removing the adapter branch entirely

**Experiments**

- **`train.py`** — training loop (rank=4, α=32, seeded) with loss logging
- **`evaluate.py`** — perplexity evaluation (baseline vs. LoRA) and sample generations
- **`experiments.py`** — parameter counts across ranks (no training required)
- **`rank_sweep.py`** — trains an adapter at every rank and measures perplexity: the actual accuracy/efficiency trade-off
- **`merge_check.py`** — verifies merging is output-preserving and measures inference overhead
- **`context_check.py`** — baseline perplexity vs. evaluation context length, as a sanity check against published numbers

**Support**

- **`test_lora.py`** — unit tests for the layer maths, injection, and merging (~1s, no model download)
- **`make_report.py`** — regenerates `report.pdf`, reading every figure from `results/*.csv`
- **`results/`** — generated metrics (CSV) and plots

## Configuration

| Setting | Value |
|---|---|
| Base model | GPT-2 (124M) |
| LoRA rank (r) | 4 |
| LoRA alpha (α) | 32 (effective scale = α/r) |
| Target layers | `c_attn` + `c_proj`, all 12 blocks (36 layers) |
| Optimizer / lr | AdamW / 3e-4 |
| Steps / batch / block | 200 / 4 / 128 tokens |
| Seed | 0 |
| Framework | PyTorch + Hugging Face Transformers |

Every run is seeded, so `python train.py` reproduces the reported numbers rather than something close to them.

## Getting Started

```bash
# Install dependencies
pip install -r requirements.txt

# Fast sanity check — no model download needed
python test_lora.py

# Train the LoRA adapter
python train.py

# Evaluate perplexity (baseline vs LoRA) + sample generations
python evaluate.py

# Parameter counts per rank (seconds — no training)
python experiments.py

# Perplexity per rank (hours on CPU; resumable if interrupted)
python rank_sweep.py

# Verify merging is output-preserving, and time the overhead
python merge_check.py

# Rebuild report.pdf from whatever is in results/
python make_report.py
```

The interactive walkthrough is in [`LoRA_Implementation.ipynb`](LoRA_Implementation.ipynb).

## Documentation

- [`proposal.pdf`](proposal.pdf) — project proposal
- [`report.pdf`](report.pdf) — full write-up with methodology and analysis

---

*An educational, from-scratch reimplementation built to understand parameter-efficient fine-tuning end to end.*
