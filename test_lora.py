"""
Fast unit tests for the LoRA implementation.

These run in about a second and need no model download - they exercise the
layer maths directly. Run with pytest, or standalone:

    pytest test_lora.py -v
    python test_lora.py

Several of these are regression tests for bugs that silently corrupted this
repo's published results. They are marked REGRESSION below.
"""

import math

import torch
import torch.nn as nn
from transformers.pytorch_utils import Conv1D

from lora import apply_lora, count_parameters, merge_lora, merged_weight
from lora.lora_layer import LoRALinear, from_conv1d, from_linear

torch.manual_seed(0)

IN, OUT, RANK, ALPHA = 16, 24, 4, 32.0


def _layer(rank=RANK, alpha=ALPHA):
    weight = torch.randn(OUT, IN)
    bias = torch.randn(OUT)
    return LoRALinear(IN, OUT, weight, bias, rank=rank, alpha=alpha), weight, bias


def test_scaling_is_alpha_over_rank():
    layer, _, _ = _layer(rank=4, alpha=32.0)
    assert layer.scaling == 8.0


def test_b_is_zero_initialised():
    layer, _, _ = _layer()
    assert torch.count_nonzero(layer.lora_B) == 0
    assert torch.count_nonzero(layer.lora_A) > 0, "A should not be all zeros"


def test_init_is_exact_noop():
    """
    With B = 0 the adapter contributes nothing, so the wrapped layer must
    reproduce the frozen linear layer *bit for bit*. This is the property the
    whole method rests on: fine-tuning starts from the pretrained function.
    """
    layer, weight, bias = _layer()
    x = torch.randn(5, IN)
    expected = nn.functional.linear(x, weight, bias)
    assert torch.equal(layer(x), expected)


def test_only_lora_params_are_trainable():
    layer, _, _ = _layer()
    trainable = {n for n, p in layer.named_parameters() if p.requires_grad}
    assert trainable == {"lora_A", "lora_B"}


def test_frozen_weight_stays_visible_to_parameters():
    """
    REGRESSION: the frozen weight was originally stored with register_buffer(),
    which removed it from .parameters() and hid 56,263,680 of GPT-2's weights
    from every parameter count. It must be a Parameter, just a non-trainable one.
    """
    layer, _, _ = _layer()
    names = {n for n, _ in layer.named_parameters()}
    assert "weight" in names and "bias" in names
    assert layer.weight.requires_grad is False
    assert layer.bias.requires_grad is False

    total = sum(p.numel() for p in layer.parameters())
    assert total == OUT * IN + OUT + RANK * IN + OUT * RANK


def test_forward_matches_explicit_formula():
    layer, weight, bias = _layer()
    with torch.no_grad():
        layer.lora_B.normal_()
    x = torch.randn(7, IN)
    delta = layer.lora_B @ layer.lora_A
    expected = nn.functional.linear(x, weight, bias) + (x @ delta.T) * layer.scaling
    assert torch.allclose(layer(x), expected, atol=1e-5)


def test_from_linear_preserves_function():
    linear = nn.Linear(IN, OUT)
    wrapped = from_linear(linear, rank=RANK, alpha=ALPHA)
    x = torch.randn(3, IN)
    assert torch.allclose(wrapped(x), linear(x), atol=1e-6)


def test_from_conv1d_handles_transpose():
    """
    REGRESSION-ADJACENT: GPT-2's Conv1D stores weights as (in, out), the
    transpose of nn.Linear. Getting this wrong scrambles the pretrained model
    while still producing plausible-looking loss curves.
    """
    conv = Conv1D(OUT, IN)              # Conv1D(nf=out, nx=in)
    with torch.no_grad():
        conv.weight.normal_()
        conv.bias.normal_()
    wrapped = from_conv1d(conv, rank=RANK, alpha=ALPHA)

    assert wrapped.in_features == IN
    assert wrapped.out_features == OUT

    x = torch.randn(2, 5, IN)
    assert torch.allclose(wrapped(x), conv(x), atol=1e-6)


def test_merge_preserves_output():
    """Merging W_0 + (alpha/r).BA must not change what the layer computes."""
    layer, _, _ = _layer()
    with torch.no_grad():
        layer.lora_B.normal_()
    x = torch.randn(4, IN)
    before = layer(x)
    merged = nn.functional.linear(x, merged_weight(layer), layer.bias)
    assert torch.allclose(before, merged, atol=1e-5)


class _ToyBlock(nn.Module):
    """Minimal stand-in for a GPT-2 block: a Conv1D named c_attn plus an MLP."""

    def __init__(self):
        super().__init__()
        self.c_attn = Conv1D(OUT, IN)
        self.other = nn.Linear(IN, IN)


class _ToyModel(nn.Module):
    def __init__(self, blocks=3):
        super().__init__()
        self.h = nn.ModuleList(_ToyBlock() for _ in range(blocks))


def test_apply_lora_replaces_targets_and_keeps_totals():
    """
    REGRESSION: total parameter count must be unchanged by injection except
    for the adapters themselves.
    """
    model = _ToyModel(blocks=3)
    before = sum(p.numel() for p in model.parameters())

    apply_lora(model, rank=RANK, alpha=ALPHA, target_modules={"c_attn"})

    assert all(isinstance(b.c_attn, LoRALinear) for b in model.h)
    assert all(isinstance(b.other, nn.Linear) for b in model.h)

    counts = count_parameters(model)
    adapter_params = 3 * (RANK * IN + OUT * RANK)
    assert counts["trainable"] == adapter_params
    assert counts["total"] == before + adapter_params
    assert counts["frozen"] == before


def test_apply_lora_is_output_preserving_then_merge_is_too():
    model = _ToyModel(blocks=2)
    x = torch.randn(2, 6, IN)
    reference = [b.c_attn(x) for b in model.h]

    apply_lora(model, rank=RANK, alpha=ALPHA, target_modules={"c_attn"})
    for block, expected in zip(model.h, reference):
        assert torch.allclose(block.c_attn(x), expected, atol=1e-6)

    with torch.no_grad():
        for block in model.h:
            block.c_attn.lora_B.normal_()
    adapted = [b.c_attn(x) for b in model.h]

    merge_lora(model)
    assert all(isinstance(b.c_attn, nn.Linear) for b in model.h)
    for block, expected in zip(model.h, adapted):
        assert torch.allclose(block.c_attn(x), expected, atol=1e-5)


def test_kaiming_init_scale_is_sane():
    """A should be initialised on the order of the Kaiming bound, not huge."""
    layer, _, _ = _layer()
    bound = 1.0 / math.sqrt(IN)
    assert layer.lora_A.abs().max() < 10 * bound


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"  FAIL  {test.__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
