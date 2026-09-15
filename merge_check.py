"""
Experiment 3: adapter merging and inference overhead.

Checks the paper's zero-inference-latency claim on our own implementation:

  1. Equivalence - merging W_0 + (alpha/r) * B @ A must not change the model's
     output. We compare logits against the unmerged adapted model and report
     the maximum absolute difference, which should sit at float32 noise.
  2. Cost - the unmerged adapter adds a low-rank matmul to all 36 wrapped
     layers. After merging that branch is gone, so forward-pass time should
     return to the unadapted model's.

Produces:
  - results/merge_check.csv
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from lora import apply_lora, count_lora_layers, merge_lora
from train import ALPHA, BLOCK_SIZE, RANK, SAVE_DIR, SEED, set_seed

WARMUP = 2
TIMED_RUNS = 8
BATCH = 2
CSV_PATH = "results/merge_check.csv"


def load_adapted(device):
    """GPT-2 with LoRA injected and the trained adapter loaded."""
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    apply_lora(model, rank=RANK, alpha=ALPHA)
    adapter_path = os.path.join(SAVE_DIR, "adapter.pt")
    if not os.path.exists(adapter_path):
        raise SystemExit(f"No adapter at {adapter_path}. Run train.py first.")
    state = torch.load(adapter_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise SystemExit(f"Unexpected keys in adapter: {unexpected[:5]}")
    return model.to(device).eval()


def time_forward(model, batch, runs=TIMED_RUNS, warmup=WARMUP):
    """Mean seconds per forward pass, after warm-up."""
    with torch.no_grad():
        for _ in range(warmup):
            model(input_ids=batch)
        started = time.perf_counter()
        for _ in range(runs):
            model(input_ids=batch)
        elapsed = time.perf_counter() - started
    return elapsed / runs


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    set_seed(SEED)

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    batch = torch.randint(
        0, tokenizer.vocab_size, (BATCH, BLOCK_SIZE), generator=torch.Generator().manual_seed(SEED)
    ).to(device)

    print("\nLoading adapted model (unmerged)...")
    adapted = load_adapted(device)
    print(f"  LoRALinear layers present: {count_lora_layers(adapted)}")
    with torch.no_grad():
        logits_unmerged = adapted(input_ids=batch).logits.clone()
    t_unmerged = time_forward(adapted, batch)
    print(f"  Forward pass: {t_unmerged * 1000:.1f} ms")

    print("\nMerging adapter into base weights...")
    merge_lora(adapted)
    print(f"  LoRALinear layers remaining: {count_lora_layers(adapted)}")
    with torch.no_grad():
        logits_merged = adapted(input_ids=batch).logits.clone()
    t_merged = time_forward(adapted, batch)
    print(f"  Forward pass: {t_merged * 1000:.1f} ms")

    max_abs_diff = (logits_unmerged - logits_merged).abs().max().item()
    logit_scale = logits_unmerged.abs().max().item()
    print(f"\nMax |logit difference| after merging: {max_abs_diff:.3e} "
          f"(logits span +-{logit_scale:.1f})")

    print("\nTiming an unadapted GPT-2 for reference...")
    base = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
    t_base = time_forward(base, batch)
    print(f"  Forward pass: {t_base * 1000:.1f} ms")

    rows = [
        {
            "Model": "GPT-2 (no adapter)",
            "LoRA layers": 0,
            "Forward pass (ms)": round(t_base * 1000, 1),
            "Overhead vs. base (%)": 0.0,
        },
        {
            "Model": f"GPT-2 + LoRA r={RANK} (unmerged)",
            "LoRA layers": 36,
            "Forward pass (ms)": round(t_unmerged * 1000, 1),
            "Overhead vs. base (%)": round(100.0 * (t_unmerged - t_base) / t_base, 1),
        },
        {
            "Model": f"GPT-2 + LoRA r={RANK} (merged)",
            "LoRA layers": 0,
            "Forward pass (ms)": round(t_merged * 1000, 1),
            "Overhead vs. base (%)": round(100.0 * (t_merged - t_base) / t_base, 1),
        },
    ]
    df = pd.DataFrame(rows)
    print("\n=== Inference Overhead ===")
    print(df.to_string(index=False))

    os.makedirs("results", exist_ok=True)
    df.to_csv(CSV_PATH, index=False)
    print(f"Saved: {CSV_PATH}")

    # Equivalence is the claim under test, so fail loudly if it does not hold.
    tolerance = 2e-3
    if max_abs_diff > tolerance:
        raise SystemExit(
            f"FAIL: merged model diverges from unmerged by {max_abs_diff:.3e} "
            f"(> {tolerance:.0e})"
        )
    print(
        f"\nPASS: merged and unmerged logits agree to {max_abs_diff:.3e} "
        f"- merging is output-preserving."
    )
    return df


if __name__ == "__main__":
    main()
