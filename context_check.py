"""
Validity check: does our perplexity pipeline agree with the literature?

Our headline numbers use non-overlapping 128-token blocks, which makes them
look high next to the ~29 usually quoted for GPT-2 on WikiText-2. That figure
is measured with the model's full 1024-token context, and perplexity falls as
context grows simply because early tokens in a short block have almost nothing
to condition on.

This script measures the untouched baseline at several block sizes. If the
pipeline is sound, perplexity should decrease monotonically toward the
published value as the block size approaches 1024 - which both explains our
absolute numbers and confirms we are not measuring something subtly wrong.

Produces:
  - results/context_length.csv
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from evaluate import compute_perplexity
from train import SEED, TextBlockDataset, set_seed

BLOCK_SIZES = [128, 256, 512, 1024]
REFERENCE_PPL = 29.4      # commonly cited GPT-2 (124M) WikiText-2 perplexity
CSV_PATH = "results/context_length.csv"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    set_seed(SEED)

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    # Tokenise once, then re-block at each context length.
    print("Tokenising validation split...")
    raw = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    token_ids = tokenizer.encode("".join(raw["text"]))
    print(f"  {len(token_ids):,} tokens")

    model = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()

    rows = []
    for block_size in BLOCK_SIZES:
        # Keep tokens-per-batch roughly constant so wall time stays comparable.
        batch_size = max(1, 1024 // block_size)
        dataset = TextBlockDataset(token_ids, block_size)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        started = time.time()
        ppl = compute_perplexity(model, loader, device)
        elapsed = time.time() - started

        rows.append({
            "Block size (tokens)": block_size,
            "Blocks": len(dataset),
            "Batch size": batch_size,
            "Perplexity": round(ppl, 2),
            "Wall time (s)": round(elapsed, 1),
        })
        print(f"  block={block_size:5d} -> perplexity {ppl:6.2f} "
              f"({elapsed / 60:.1f} min)")

        os.makedirs("results", exist_ok=True)
        pd.DataFrame(rows).to_csv(CSV_PATH, index=False)

    df = pd.DataFrame(rows)
    print("\n=== Perplexity vs. evaluation context length ===")
    print(df.to_string(index=False))

    final = df["Perplexity"].iloc[-1]
    print(f"\nAt block={BLOCK_SIZES[-1]} (GPT-2's full context): {final:.2f}")
    print(f"Commonly cited reference for GPT-2 124M on WikiText-2: ~{REFERENCE_PPL}")
    print(f"Difference: {final - REFERENCE_PPL:+.2f}")
    print(
        "\nNon-overlapping blocks are a slightly harsher protocol than the "
        "strided\nevaluation usually used for the published figure, so landing "
        "a little\nabove it is expected."
    )
    print(f"Saved: {CSV_PATH}")
    return df


if __name__ == "__main__":
    main()
