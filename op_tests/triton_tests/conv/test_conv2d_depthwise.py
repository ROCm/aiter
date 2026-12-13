# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch
import torch.nn.functional as F

from aiter.ops.triton.conv.conv2d_depthwise import conv2d_depthwise
from aiter.ops.triton.utils.conv_config_utils import has_conv_config

_ACT = {"silu": F.silu, "gelu": F.gelu}
_MODES = ("none", "silu", "gelu", "glu_silu")

# (N, C, H, W, R, S, stride, padding, dilation). Each shape has a different
# kernel size, stride, dilation or padding.
_SHAPES = [
    (2, 64, 32, 32, 3, 3, 1, 1, 1),
    (1, 48, 30, 30, 5, 5, 1, 2, 1),
    (1, 32, 40, 40, 7, 7, 1, 3, 1),
    (2, 40, 37, 29, 3, 3, 2, 1, 1),
    (1, 24, 31, 31, 3, 3, 1, 2, 2),
    (1, 16, 9, 64, 3, 5, 1, (1, 2), 1),
    (1, 8, 5, 5, 3, 3, 1, 0, 1),
]

# (shape, dtype, has_bias, mode)
_CASES = (
    # The conv paths: each shape, with one dtype and one epilogue.
    [(shape, torch.float32, True, "none") for shape in _SHAPES]
    # The epilogues on one shape, and one case with no bias. GLU with a bias
    # reads the bias of the gate half.
    + [(_SHAPES[0], torch.bfloat16, True, m) for m in _MODES]
    + [(_SHAPES[0], torch.bfloat16, False, "none")]
    # The other dtypes on one shape. fp32 checks each activation at 1e-4.
    + [(_SHAPES[0], torch.float32, True, m) for m in _MODES[1:]]
    + [(_SHAPES[0], torch.float16, True, m) for m in ("none", "glu_silu")]
)


def torch_conv2d_depthwise_ref(
    x, weight, bias, stride, padding, dilation, activation=None, glu_activation=None
):
    """Reference: the conv in fp32 rounded once to the input dtype (with bf16 /
    fp16 input, MIOpen rounds the conv and then adds the bias, a second
    rounding), then the eager activation or GLU."""
    b = bias.float() if bias is not None else None
    y = F.conv2d(
        x.float(), weight.float(), b, stride, padding, dilation, groups=x.shape[1]
    ).to(x.dtype)
    return _apply_epilogue(y, activation, glu_activation)


def _apply_epilogue(y, activation, glu_activation):
    if glu_activation:
        a, gate = torch.chunk(y, 2, dim=1)
        return a * _ACT[glu_activation](gate)
    if activation:
        return _ACT[activation](y)
    return y


def generate_conv2d_depthwise_inputs(N, C, H, W, R, S, dtype, has_bias):
    """(x, weight, bias). Shared with the benchmark."""
    torch.manual_seed(0)
    x = torch.randn((N, C, H, W), dtype=dtype, device="cuda")
    weight = torch.randn((C, 1, R, S), dtype=dtype, device="cuda") / (R * S) ** 0.5
    bias = torch.randn((C,), dtype=dtype, device="cuda") if has_bias else None
    return x, weight, bias


@pytest.mark.parametrize("shape, dtype, has_bias, mode", _CASES)
def test_conv2d_depthwise(shape, dtype, has_bias, mode):
    if not has_conv_config("CONV2D-DEPTHWISE"):
        pytest.skip("no CONV2D-DEPTHWISE config for this arch")
    N, C, H, W, R, S, stride, padding, dilation = shape
    activation = mode if mode in _ACT else None
    glu = "silu" if mode == "glu_silu" else None
    x, weight, bias = generate_conv2d_depthwise_inputs(
        N, C, H, W, R, S, dtype, has_bias
    )
    ref = torch_conv2d_depthwise_ref(
        x, weight, bias, stride, padding, dilation, activation, glu
    )
    out = conv2d_depthwise(x, weight, bias, stride, padding, dilation, activation, glu)
    assert out.shape == ref.shape and out.dtype == ref.dtype and out.is_contiguous()
    if dtype == torch.float32:
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    else:
        # The fp32 tap order differs from the eager conv, so a conv output can
        # round one step apart before the activation.
        torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
