"""
Evaluate GPT-2 before and after LoRA fine-tuning.

Produces:
  - results/perplexity.csv          Perplexity table (baseline vs LoRA)
  - results/perplexity_bar.png      Bar chart
  - results/generations.txt         Sample text generations
"""

import sys
import os
import math
import json

sys.path.insert(0, os.path.dirname(__file__))

import torch
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from lora import apply_lora
from train import TextBlockDataset, build_dataset, BLOCK_SIZE, BATCH_SIZE, RANK, ALPHA, SAVE_DIR


PROMPTS = [
    "The history of artificial intelligence began",
    "Large language models are trained on",
    "The most important breakthrough in machine learning was",
    "Natural language processing allows computers to",
]


def compute_perplexity(model, loader, device):
    """
    Token-level perplexity: exp of the mean negative log-likelihood per
    *predicted* token.

    GPT-2 shifts internally, so a block of N input tokens yields N-1
    predictions. Weighting each batch by the number of predictions it
    actually contributed (rather than by labels.numel()) keeps the average
    correct even when blocks are ragged.
    """
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    with torch.no_grad():
        for input_ids, labels in loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            outputs = model(input_ids=input_ids, labels=labels)
            n_predicted = labels.shape[0] * (labels.shape[1] - 1)
            total_nll += outputs.loss.item() * n_predicted
            total_tokens += n_predicted
    avg_nll = total_nll / total_tokens
    return math.exp(avg_nll)


def generate_samples(model, tokenizer, prompts, device, max_new_tokens=60):
    model.eval()
    results = []
    with torch.no_grad():
        for prompt in prompts:
            ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
            out = model.generate(
                ids,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )
            generated = tokenizer.decode(out[0], skip_special_tokens=True)
            results.append({"prompt": prompt, "generation": generated})
    return results


def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    val_ds = build_dataset("validation", tokenizer, BLOCK_SIZE)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # ── Baseline (no fine-tuning) ─────────────────────────────────────────
    print("Evaluating baseline GPT-2...")
    baseline = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    baseline_ppl = compute_perplexity(baseline, val_loader, device)
    print(f"  Baseline perplexity: {baseline_ppl:.2f}")

    baseline_gens = generate_samples(baseline, tokenizer, PROMPTS, device)

    # ── LoRA fine-tuned model ─────────────────────────────────────────────
    adapter_path = os.path.join(SAVE_DIR, "adapter.pt")
    if not os.path.exists(adapter_path):
        print(f"Adapter not found at {adapter_path}. Run train.py first.")
        return None

    print("Loading LoRA fine-tuned model...")
    lora_model = GPT2LMHeadModel.from_pretrained("gpt2")
    apply_lora(lora_model, rank=RANK, alpha=ALPHA)
    adapter_state = torch.load(adapter_path, map_location=device)
    missing, unexpected = lora_model.load_state_dict(adapter_state, strict=False)
    lora_model = lora_model.to(device)

    lora_ppl = compute_perplexity(lora_model, val_loader, device)
    print(f"  LoRA fine-tuned perplexity: {lora_ppl:.2f}")

    lora_gens = generate_samples(lora_model, tokenizer, PROMPTS, device)

    # ── Save results ──────────────────────────────────────────────────────
    os.makedirs("results", exist_ok=True)

    ppl_df = pd.DataFrame([
        {"Model": "GPT-2 Baseline", "Perplexity": round(baseline_ppl, 2)},
        {"Model": f"GPT-2 + LoRA (r={RANK})", "Perplexity": round(lora_ppl, 2)},
    ])
    ppl_df.to_csv("results/perplexity.csv", index=False)
    print("\n=== Perplexity Results ===")
    print(ppl_df.to_string(index=False))

    # Bar chart
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#94A3B8", "#2563EB"]
    bars = ax.bar(ppl_df["Model"], ppl_df["Perplexity"], color=colors, width=0.5)
    for bar, val in zip(bars, ppl_df["Perplexity"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=11)
    ax.set_ylabel("Perplexity (lower is better)", fontsize=12)
    ax.set_title("WikiText-2 Validation Perplexity\nBaseline vs. LoRA Fine-Tuned GPT-2", fontsize=13)
    ax.set_ylim(0, max(ppl_df["Perplexity"]) * 1.2)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig("results/perplexity_bar.png", dpi=150)
    print("Saved: results/perplexity_bar.png")
    plt.close(fig)

    # Text generations
    with open("results/generations.txt", "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("TEXT GENERATION COMPARISON\n")
        f.write("GPT-2 Baseline vs. LoRA Fine-Tuned (WikiText-2)\n")
        f.write("=" * 70 + "\n\n")
        for b, l in zip(baseline_gens, lora_gens):
            f.write(f"PROMPT: {b['prompt']}\n")
            f.write("-" * 40 + "\n")
            f.write(f"BASELINE:\n{b['generation']}\n\n")
            f.write(f"LORA FT:\n{l['generation']}\n")
            f.write("=" * 70 + "\n\n")
    print("Saved: results/generations.txt")

    return ppl_df


if __name__ == "__main__":
    evaluate()
