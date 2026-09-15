"""
Experiment 2: Accuracy vs. rank.

experiments.py answers "how many parameters does each rank train?" - a pure
counting exercise that needs no training. This script answers the question that
actually matters for choosing a rank: "how much does perplexity improve?" It
fine-tunes a separate adapter at each rank under an identical budget and scores
every one on the full WikiText-2 validation split.

Every rank gets the same seed, the same corpus and the same number of steps.

One caveat worth stating plainly: the DataLoader is built once and shared, and
its generator state advances between ranks, so each rank consumes a *different*
200-batch slice of the same seeded stream. Rank differences therefore carry
batch-order noise as well as any real effect of r. That noise is not small
relative to what we are measuring - re-running r=4 alone moves perplexity by
about 0.45 - so the sweep supports "perplexity is flat in rank beyond r=2"
and does not support ranking individual rows against each other.

Giving every rank a freshly re-seeded loader would remove the confound; see
"Future Extensions" in report.pdf.

Produces:
  - results/rank_sweep.csv    Perplexity + trainable params per rank
  - results/rank_sweep.png    Perplexity vs. rank, and vs. trainable params

The CSV is rewritten after every rank, so an interrupted run still leaves
usable partial results.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import matplotlib.pyplot as plt
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from evaluate import compute_perplexity
from lora import apply_lora, count_parameters
from train import (
    ALPHA,
    BATCH_SIZE,
    BLOCK_SIZE,
    LR,
    MAX_STEPS,
    SEED,
    build_loader,
    set_seed,
    train,
)

RANKS = [1, 2, 4, 8, 16, 32]
EVAL_BATCH_SIZE = 8
CSV_PATH = "results/rank_sweep.csv"
PNG_PATH = "results/rank_sweep.png"
PPL_CSV = "results/perplexity.csv"


def baseline_perplexity(val_loader, device):
    """
    Perplexity of untouched GPT-2, the reference every rank is measured against.

    evaluate.py already scores the baseline under this exact protocol (full
    validation split, non-overlapping 128-token blocks), and perplexity is
    invariant to batch size here because every block is the same length. So we
    reuse that number when it is available rather than spending another full
    pass over the split on it.
    """
    if os.path.exists(PPL_CSV):
        existing = pd.read_csv(PPL_CSV)
        match = existing.loc[existing["Model"].str.contains("Baseline", case=False)]
        if not match.empty:
            ppl = float(match["Perplexity"].iloc[0])
            print(f"  Reusing baseline from {PPL_CSV}: {ppl:.2f}")
            return ppl

    model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    ppl = compute_perplexity(model, val_loader, device)
    del model
    return ppl


def load_completed(csv_path=CSV_PATH):
    """
    Read back an interrupted sweep so it can be resumed.

    Returns (rows, baseline_ppl). A full sweep is hours of CPU, so losing it to
    an interruption partway through is not acceptable.
    """
    if not os.path.exists(csv_path):
        return [], None
    df = pd.read_csv(csv_path)
    if df.empty:
        return [], None
    baseline = None
    if "Baseline Perplexity" in df.columns:
        baseline = float(df["Baseline Perplexity"].iloc[0])
        df = df.drop(columns=["Baseline Perplexity"])
    rows = df.to_dict("records")
    print(f"Resuming: {len(rows)} rank(s) already done "
          f"({', '.join('r=' + str(r['Rank (r)']) for r in rows)})")
    return rows, baseline


def total_base_params():
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    total = count_parameters(model)["total"]
    del model
    return total


def run_sweep(ranks=RANKS):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    set_seed(SEED)

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    # Tokenise once and reuse for every rank. Note that sharing the loader also
    # means its shuffle generator advances between ranks - see the module
    # docstring for why that matters when reading the results.
    print("Building datasets (tokenised once, shared across ranks)...")
    train_loader = build_loader(
        tokenizer, "train", BLOCK_SIZE, BATCH_SIZE, shuffle=True, seed=SEED
    )
    val_loader = build_loader(
        tokenizer, "validation", BLOCK_SIZE, EVAL_BATCH_SIZE, shuffle=False
    )

    base_total = total_base_params()

    rows, base_ppl = load_completed()
    if base_ppl is None:
        print("Scoring baseline GPT-2...")
        base_ppl = baseline_perplexity(val_loader, device)
    print(f"  Baseline perplexity: {base_ppl:.2f}")

    done = {int(r["Rank (r)"]) for r in rows}
    for rank in ranks:
        if rank in done:
            print(f"\nSkipping r={rank} (already measured)")
            continue
        started = time.time()
        print(f"\n{'=' * 60}\nRank r={rank}\n{'=' * 60}")

        loss_df, model = train(
            rank=rank,
            alpha=ALPHA,
            max_steps=MAX_STEPS,
            seed=SEED,
            loader=train_loader,
            tokenizer=tokenizer,
            write_artifacts=False,
        )
        trainable = count_parameters(model)["trainable"]
        ppl = compute_perplexity(model, val_loader, device)
        elapsed = time.time() - started

        rows.append({
            "Rank (r)": rank,
            "Trainable Params": trainable,
            "Trainable (%)": round(100.0 * trainable / base_total, 4),
            "Perplexity": round(ppl, 2),
            "Improvement vs. Baseline (%)": round(
                100.0 * (base_ppl - ppl) / base_ppl, 2
            ),
            "Final Train Loss": round(float(loss_df["loss"].iloc[-1]), 4),
            "Wall Time (s)": round(elapsed, 1),
        })
        print(f"  r={rank}: perplexity {ppl:.2f} "
              f"({100.0 * (base_ppl - ppl) / base_ppl:+.2f}% vs baseline) "
              f"in {elapsed / 60:.1f} min")

        del model

        # Rewrite after every rank so an interrupted sweep is still usable.
        os.makedirs("results", exist_ok=True)
        partial = pd.DataFrame(rows)
        partial.insert(0, "Baseline Perplexity", round(base_ppl, 2))
        partial.to_csv(CSV_PATH, index=False)

    # Resumed rows may be out of order relative to newly measured ones.
    df = pd.DataFrame(rows).sort_values("Rank (r)").reset_index(drop=True)
    print("\n=== Rank Sweep Results ===")
    print(f"Baseline perplexity: {base_ppl:.2f}")
    print(df.to_string(index=False))

    plot_sweep(df, base_ppl)
    return df, base_ppl


def plot_sweep(df, base_ppl, out_path: str = PNG_PATH):
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5))

    for ax in (left, right):
        ax.axhline(base_ppl, linestyle="--", color="#DC2626", linewidth=1.5,
                   label=f"GPT-2 baseline ({base_ppl:.2f})")
        ax.set_ylabel("Validation Perplexity (lower is better)", fontsize=11)
        ax.grid(True, alpha=0.3)

    left.plot(df["Rank (r)"], df["Perplexity"], marker="o", color="#2563EB",
              linewidth=2, markersize=8, label="LoRA")
    left.set_xscale("log", base=2)
    left.set_xticks(df["Rank (r)"])
    left.set_xticklabels(df["Rank (r)"])
    left.set_xlabel("LoRA Rank (r)", fontsize=11)
    left.set_title("Perplexity vs. rank", fontsize=12)
    left.legend(fontsize=9)

    right.plot(df["Trainable Params"], df["Perplexity"], marker="o",
               color="#2563EB", linewidth=2, markersize=8, label="LoRA")
    right.set_xscale("log")
    right.set_xlabel("Trainable Parameters (log scale)", fontsize=11)
    right.set_title("Perplexity vs. trainable parameters", fontsize=12)
    right.legend(fontsize=9)
    for _, row in df.iterrows():
        right.annotate(f"r={int(row['Rank (r)'])}",
                       (row["Trainable Params"], row["Perplexity"]),
                       textcoords="offset points", xytext=(0, 9),
                       ha="center", fontsize=8.5)

    fig.suptitle(
        f"LoRA accuracy/efficiency trade-off on WikiText-2\n"
        f"GPT-2 | α={ALPHA} | lr={LR} | {MAX_STEPS} steps | batch={BATCH_SIZE} "
        f"| block={BLOCK_SIZE} | seed={SEED}",
        fontsize=12,
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    run_sweep()
