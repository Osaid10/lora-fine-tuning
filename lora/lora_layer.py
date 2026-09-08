import math
import torch
import torch.nn as nn
from transformers.pytorch_utils import Conv1D


class LoRALinear(nn.Module):
    """
    Low-Rank Adaptation layer (Hu et al., 2022).

    Wraps a pretrained weight matrix W (frozen) and learns a low-rank
    update ΔW = B·A, where A ∈ R^{r×d_in}, B ∈ R^{d_out×r}, rank r << min(d_in, d_out).

    Forward pass: output = W·x + (B·A·x) * (alpha / rank)

    Initialization:
      - A: Kaiming uniform (standard for random projection)
      - B: zeros  →  ΔW = 0 at the start, so the fine-tuned model
            behaves identically to the pretrained model at step 0.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        rank: int = 4,
        alpha: float = 32.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.scaling = alpha / rank

        # Frozen pretrained weight. Kept as an nn.Parameter with requires_grad=False
        # (not a buffer) so that model.parameters() still sees it: otherwise every
        # wrapped weight silently disappears from parameter counts.
        self.weight = nn.Parameter(weight.clone(), requires_grad=False)
        if bias is not None:
            self.bias = nn.Parameter(bias.clone(), requires_grad=False)
        else:
            self.bias = None

        # Trainable LoRA matrices
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Standard linear with frozen weights
        base = nn.functional.linear(x, self.weight, self.bias)
        # Low-rank update: x → A·x → B·(A·x)
        lora_update = (x @ self.lora_A.T) @ self.lora_B.T
        return base + lora_update * self.scaling

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"rank={self.rank}, scaling={self.scaling:.2f}"
        )


def from_linear(linear: nn.Linear, rank: int = 4, alpha: float = 32.0) -> "LoRALinear":
    """Create a LoRALinear from an existing nn.Linear."""
    return LoRALinear(
        in_features=linear.in_features,
        out_features=linear.out_features,
        weight=linear.weight.data,
        bias=linear.bias.data if linear.bias is not None else None,
        rank=rank,
        alpha=alpha,
    )


def from_conv1d(conv: Conv1D, rank: int = 4, alpha: float = 32.0) -> "LoRALinear":
    """
    Create a LoRALinear from a HuggingFace Conv1D layer.

    Conv1D stores weights transposed relative to nn.Linear:
      Conv1D.weight shape: (in_features, out_features)
      nn.Linear.weight shape: (out_features, in_features)
    """
    in_features, out_features = conv.weight.shape
    return LoRALinear(
        in_features=in_features,
        out_features=out_features,
        weight=conv.weight.data.T.contiguous(),   # transpose to (out, in) convention
        bias=conv.bias.data if conv.bias is not None else None,
        rank=rank,
        alpha=alpha,
    )
