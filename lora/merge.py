"""
Merging LoRA adapters back into the base weights.

The paper's zero-inference-latency claim rests on the fact that the adapter is a
*parallel* branch: once training is done, B.A can be folded into W, giving

    W_merged = W_0 + (alpha / r) * B @ A

after which the model is architecturally identical to the original - no extra
matmul, no extra memory, nothing to special-case at serving time. That is the
property this module implements and that merge_check.py verifies numerically.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .apply_lora import _get_parent
from .lora_layer import LoRALinear


def merged_weight(layer: LoRALinear) -> torch.Tensor:
    """W_0 + (alpha / r) * B @ A, in nn.Linear's (out, in) convention."""
    delta = layer.lora_B @ layer.lora_A          # (out, r) @ (r, in) -> (out, in)
    return layer.weight + layer.scaling * delta


def merge_lora(model: nn.Module) -> nn.Module:
    """
    Replace every LoRALinear with a plain nn.Linear holding the merged weight.

    The result computes the same function as the adapted model (up to floating
    point) but with the low-rank branch gone entirely, so inference costs
    exactly what the unadapted model costs. Modifies the model in place.
    """
    merged = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, LoRALinear):
            continue

        linear = nn.Linear(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
        )
        with torch.no_grad():
            linear.weight.copy_(merged_weight(module))
            if module.bias is not None:
                linear.bias.copy_(module.bias)
        linear.requires_grad_(False)
        linear.to(module.weight.device, dtype=module.weight.dtype)

        parent, attr = _get_parent(model, name)
        setattr(parent, attr, linear)
        merged += 1

    print(f"[LoRA] Merged {merged} adapters into base weights")
    return model


def count_lora_layers(model: nn.Module) -> int:
    """Number of LoRALinear layers still present (0 after a full merge)."""
    return sum(1 for m in model.modules() if isinstance(m, LoRALinear))
