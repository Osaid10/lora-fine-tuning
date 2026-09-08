from __future__ import annotations

import torch.nn as nn
from transformers.pytorch_utils import Conv1D

from .lora_layer import LoRALinear, from_conv1d, from_linear

# GPT-2 projections we target.
#
# NOTE: GPT-2 fuses Q, K and V into a single `c_attn` matrix, so wrapping it
# adapts all three at once - we cannot isolate Q and V the way the paper does
# without slicing the fused weight. `c_proj` matches both the attention output
# projection and the MLP output projection, so all 36 of those layers are
# adapted too. This is a superset of the paper's W_q/W_v configuration.
DEFAULT_TARGET_MODULES = {"c_attn", "c_proj"}


def apply_lora(
    model: nn.Module,
    rank: int = 4,
    alpha: float = 32.0,
    target_modules: set[str] | None = None,
) -> nn.Module:
    """
    Walk the model tree and replace target Conv1D / nn.Linear layers with
    LoRALinear equivalents. All replaced layers have their base weights frozen;
    only lora_A and lora_B are trainable.

    Args:
        model: A HuggingFace GPT-2 (or similar) model.
        rank: LoRA rank r.
        alpha: Scaling factor; effective scale = alpha / rank.
        target_modules: Set of module name substrings to replace.
                        Defaults to {"c_attn", "c_proj"} for GPT-2.

    Returns:
        The modified model (same object, modified in place).
    """
    if target_modules is None:
        target_modules = DEFAULT_TARGET_MODULES

    replaced = 0
    for name, module in list(model.named_modules()):
        short_name = name.split(".")[-1]
        if short_name not in target_modules:
            continue

        parent, attr = _get_parent(model, name)

        if isinstance(module, Conv1D):
            lora_layer = from_conv1d(module, rank=rank, alpha=alpha)
            setattr(parent, attr, lora_layer)
            replaced += 1
        elif isinstance(module, nn.Linear):
            lora_layer = from_linear(module, rank=rank, alpha=alpha)
            setattr(parent, attr, lora_layer)
            replaced += 1

    freeze_non_lora(model)
    print(f"[LoRA] Replaced {replaced} layers | rank={rank} | alpha={alpha}")
    return model


def freeze_non_lora(model: nn.Module) -> None:
    """Freeze every parameter that is NOT part of a LoRA adapter."""
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False


def count_parameters(model: nn.Module) -> dict:
    """Return total, trainable, and frozen parameter counts plus the ratio."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
        "trainable_pct": 100.0 * trainable / total,
    }


def _get_parent(model: nn.Module, dotted_name: str):
    """Return (parent_module, attribute_name) for a dotted module path."""
    parts = dotted_name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]
