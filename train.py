"""
Train GPT-2 with LoRA on WikiText-2 (language modeling objective).

Saves:
  - results/lora_model/          LoRA adapter state dict
  - results/training_loss.csv    Per-step loss log
  - results/training_loss.png    Loss curve plot
"""

import sys
import os
import json
import random
import time

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Dataset
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from datasets import load_dataset
from tqdm import tqdm

from lora import apply_lora

# ── Config ──────────────────────────────────────────────────────────────────
RANK = 4
ALPHA = 32.0
LR = 3e-4
BLOCK_SIZE = 128
BATCH_SIZE = 4
MAX_STEPS = 200
SAVE_DIR = "results/lora_model"
LOG_INTERVAL = 10
SEED = 0


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy and Torch so a run can be reproduced exactly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TextBlockDataset(Dataset):
    def __init__(self, token_ids: list[int], block_size: int):
        self.blocks = [
            token_ids[i : i + block_size + 1]
            for i in range(0, len(token_ids) - block_size, block_size)
        ]

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, idx):
        block = torch.tensor(self.blocks[idx], dtype=torch.long)
        x = block[:-1]
        return x, x   # pass same tensor as labels; GPT-2 shifts internally


def build_dataset(split: str, tokenizer, block_size: int):
    raw = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    # WikiText rows already carry their own trailing newlines and blank-line
    # separators, so concatenate them verbatim. Joining on a blank line would
    # inject separators that are not part of the corpus.
    text = "".join(raw["text"])
    token_ids = tokenizer.encode(text)
    return TextBlockDataset(token_ids, block_size)


def build_loader(
    tokenizer,
    split: str = "train",
    block_size: int = BLOCK_SIZE,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = True,
    seed: int = SEED,
):
    """
    DataLoader over `split`. When shuffling, the permutation is driven by an
    explicitly seeded generator so that repeated runs - and every rank in a
    sweep - see batches in the same order.
    """
    dataset = build_dataset(split, tokenizer, block_size)
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, generator=generator
    )


def train(
    rank: int = RANK,
    alpha: float = ALPHA,
    lr: float = LR,
    max_steps: int = MAX_STEPS,
    save_dir: str | None = SAVE_DIR,
    seed: int = SEED,
    loader=None,
    tokenizer=None,
    write_artifacts: bool = True,
):
    """
    Fine-tune GPT-2 with a LoRA adapter and return (loss_log, model).

    Every default comes from the module-level config, so `python train.py`
    reproduces the headline run. Callers that sweep over ranks pass their own
    `loader` (to tokenise the corpus once) and set `write_artifacts=False` to
    keep the canonical results/ files untouched.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Seed before constructing the model: lora_A is Kaiming-initialised, so the
    # adapter's starting point is part of what has to be reproducible.
    set_seed(seed)

    if tokenizer is None:
        print("Loading tokenizer...")
        tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
        tokenizer.pad_token = tokenizer.eos_token

    model = GPT2LMHeadModel.from_pretrained("gpt2")
    apply_lora(model, rank=rank, alpha=alpha)
    model = model.to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.4f}%)")

    if loader is None:
        print("Building datasets...")
        loader = build_loader(tokenizer, "train", BLOCK_SIZE, BATCH_SIZE, seed=seed)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )

    logs = []
    step = 0
    model.train()

    # Loss before any optimizer step. Because lora_B is zero-initialised, this is
    # exactly the pretrained model's loss - a direct check that LoRA injection is
    # a no-op at initialisation.
    with torch.no_grad():
        x0, y0 = next(iter(loader))
        init_loss = model(input_ids=x0.to(device), labels=y0.to(device)).loss.item()
    print(f"Step 0 loss (pretrained, pre-update): {init_loss:.4f}")

    start = time.time()
    logs.append({"step": 0, "loss": init_loss, "elapsed_s": 0.0})

    print(f"\nTraining for {max_steps} steps...")
    pbar = tqdm(total=max_steps)

    for epoch in range(999):
        for input_ids, labels in loader:
            if step >= max_steps:
                break
            input_ids = input_ids.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            step += 1
            pbar.update(1)

            if step % LOG_INTERVAL == 0:
                elapsed = time.time() - start
                logs.append({"step": step, "loss": loss.item(), "elapsed_s": elapsed})
                pbar.set_postfix(loss=f"{loss.item():.4f}")

        if step >= max_steps:
            break

    pbar.close()
    print(f"\nTraining complete. Final loss: {loss.item():.4f}")

    df = pd.DataFrame(logs)

    if not write_artifacts:
        return df, model

    # Save adapter weights (only LoRA params)
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        adapter_state = {
            k: v for k, v in model.state_dict().items()
            if "lora_A" in k or "lora_B" in k
        }
        torch.save(adapter_state, os.path.join(save_dir, "adapter.pt"))
        with open(os.path.join(save_dir, "config.json"), "w") as f:
            json.dump(
                {"rank": rank, "alpha": alpha, "steps": max_steps, "lr": lr,
                 "seed": seed},
                f,
            )
        print(f"Saved adapter to {save_dir}/")

    os.makedirs("results", exist_ok=True)
    df.to_csv("results/training_loss.csv", index=False)

    plot_loss(df)
    return df, model


def plot_loss(df, out_path: str = "results/training_loss.png"):
    """
    Plot the logged loss.

    The logged value is a single mini-batch's loss, so it is inherently noisy;
    the raw trace is drawn faintly and a rolling mean carries the trend, rather
    than presenting the raw curve as if it were smooth.
    """
    trend = df["loss"].rolling(window=5, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(df["step"], df["loss"], color="#93B4F5", linewidth=1.4,
            label="Per-batch loss")
    ax.plot(df["step"], trend, color="#2563EB", linewidth=2.4,
            label="Rolling mean (5 logs)")
    ax.axhline(df["loss"].iloc[0], linestyle="--", color="#94A3B8", linewidth=1.2,
               label=f"Pretrained, step 0 ({df['loss'].iloc[0]:.2f})")
    ax.set_xlabel("Training Step", fontsize=12)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=12)
    ax.set_title(
        f"LoRA Fine-Tuning Loss on WikiText-2\n"
        f"GPT-2 | rank={RANK} | α={ALPHA} | lr={LR} | batch={BATCH_SIZE}",
        fontsize=13,
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    train()
