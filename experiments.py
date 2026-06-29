"""
Experiment 1: Parameter Efficiency Analysis

Measures trainable parameter counts for GPT-2 under LoRA at different ranks,
compared to full fine-tuning. No training required — just model surgery.
"""

import copy
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from transformers import GPT2LMHeadModel

from lora import apply_lora, count_parameters


def run_experiment():
    print("Loading GPT-2 base model...")
    base_model = GPT2LMHeadModel.from_pretrained("gpt2")

    base_counts = count_parameters(base_model)
    total_params = base_counts["total"]
    print(f"GPT-2 total parameters: {total_params:,}")

    ranks = [1, 2, 4, 8, 16, 32]
    rows = []

    for rank in ranks:
        model = copy.deepcopy(base_model)
        apply_lora(model, rank=rank, alpha=32.0)
        counts = count_parameters(model)
        trainable = counts["trainable"]
        rows.append({
            "Rank (r)": rank,
            "Trainable Params": trainable,
            "Trainable (%)": round(100.0 * trainable / total_params, 4),
            "Frozen Params": total_params - trainable,
        })
        del model

    # Full fine-tuning row
    rows.append({
        "Rank (r)": "Full FT",
        "Trainable Params": total_params,
        "Trainable (%)": 100.0,
        "Frozen Params": 0,
    })

    df = pd.DataFrame(rows)
    print("\n=== Parameter Efficiency Results ===")
    print(df.to_string(index=False))

    os.makedirs("results", exist_ok=True)
    df.to_csv("results/parameter_counts.csv", index=False)

    # Plot
    numeric_rows = [r for r in rows if isinstance(r["Rank (r)"], int)]
    x = [r["Rank (r)"] for r in numeric_rows]
    y = [r["Trainable (%)"] for r in numeric_rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, y, marker="o", linewidth=2, color="#2563EB", markersize=8)
    ax.axhline(100.0, linestyle="--", color="#DC2626", linewidth=1.5, label="Full Fine-Tuning (100%)")

    for xi, yi in zip(x, y):
        ax.annotate(f"{yi:.3f}%", (xi, yi), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=9)

    ax.set_xlabel("LoRA Rank (r)", fontsize=12)
    ax.set_ylabel("Trainable Parameters (%)", fontsize=12)
    ax.set_title("LoRA Parameter Efficiency vs. Full Fine-Tuning\n(GPT-2, 124M parameters)", fontsize=13)
    ax.set_xticks(x)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 110)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("results/parameter_efficiency.png", dpi=150)
    print("Saved: results/parameter_efficiency.png")
    plt.close(fig)

    return df


if __name__ == "__main__":
    run_experiment()
