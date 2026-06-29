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
import time

sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn as nn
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
    text = "\n\n".join(raw["text"])
    token_ids = tokenizer.encode(text)
    return TextBlockDataset(token_ids, block_size)


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading tokenizer and model...")
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    model = GPT2LMHeadModel.from_pretrained("gpt2")
    apply_lora(model, rank=RANK, alpha=ALPHA)
    model = model.to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.4f}%)")

    print("Building datasets...")
    train_ds = build_dataset("train", tokenizer, BLOCK_SIZE)
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=LR
    )
    loss_fn = nn.CrossEntropyLoss()

    logs = []
    step = 0
    model.train()
    start = time.time()

    print(f"\nTraining for {MAX_STEPS} steps...")
    pbar = tqdm(total=MAX_STEPS)

    for epoch in range(999):
        for input_ids, labels in loader:
            if step >= MAX_STEPS:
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

        if step >= MAX_STEPS:
            break

    pbar.close()
    print(f"\nTraining complete. Final loss: {loss.item():.4f}")

    # Save adapter weights (only LoRA params)
    os.makedirs(SAVE_DIR, exist_ok=True)
    adapter_state = {
        k: v for k, v in model.state_dict().items()
        if "lora_A" in k or "lora_B" in k
    }
    torch.save(adapter_state, os.path.join(SAVE_DIR, "adapter.pt"))
    with open(os.path.join(SAVE_DIR, "config.json"), "w") as f:
        json.dump({"rank": RANK, "alpha": ALPHA, "steps": MAX_STEPS, "lr": LR}, f)
    print(f"Saved adapter to {SAVE_DIR}/")

    # Save logs
    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame(logs)
    df.to_csv("results/training_loss.csv", index=False)

    # Plot
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(df["step"], df["loss"], color="#2563EB", linewidth=2, label=f"LoRA (r={RANK})")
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
    fig.savefig("results/training_loss.png", dpi=150)
    print("Saved: results/training_loss.png")
    plt.close(fig)

    return df


if __name__ == "__main__":
    train()
