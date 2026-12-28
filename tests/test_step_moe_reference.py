# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU tests for the Step checkpoint scale contract."""

import math

import pytest
import torch

from aiter import ActivationType, QuantType
from aiter.moev2.reference.torch_moe import torch_moe_stage1, torch_moe_stage2


def _weights(inter):
    fp8 = torch.float8_e4m3fnuz
    w1 = torch.ones(1, 2 * inter, 256).to(fp8)
    w2 = torch.ones(1, 256, inter).to(fp8)
    return w1, w2, torch.ones(1, 1), torch.zeros(1, 1, dtype=torch.int32)


@pytest.mark.parametrize("stage", [1, 2])
@pytest.mark.parametrize("invalid", ["transposed", "flat", "bf16", "missing"])
def test_step_rejects_invalid_checkpoint_grid(stage, invalid):
    args = _weights(384)
    scale = torch.ones((1, 6, 2) if stage == 1 else (1, 2, 3))
    scale = {
        "transposed": scale.transpose(1, 2),
        "flat": scale.flatten(),
        "bf16": scale.bfloat16(),
        "missing": None,
    }[invalid]
    with pytest.raises(ValueError, match=rf"w{stage}_scale.*FP32 checkpoint"):
        if stage == 1:
            torch_moe_stage1(
                torch.ones(1, 256),
                *args,
                activation=ActivationType.SwigluStep,
                quant_type=QuantType.per_1x128,
                w1_scale=scale,
                swiglu_limit=7.0,
            )
        else:
            torch_moe_stage2(
                torch.ones(1, 1, 384),
                *args,
                quant_type=QuantType.per_1x128,
                w2_scale=scale,
                strict_checkpoint=True,
            )


def test_step_gate_up_restart_the_checkpoint_grid():
    args = _weights(192)
    x = torch.zeros(1, 256)
    x[0, 0] = 1
    scale = torch.tensor([[[1, 0], [2, 0], [3, 0], [4, 0]]], dtype=torch.float32)
    result = torch_moe_stage1(
        x,
        *args,
        activation=ActivationType.SwigluStep,
        quant_type=QuantType.per_1x128,
        dtype=torch.float32,
        w1_scale=scale,
        swiglu_limit=7.0,
    )
    expected = torch.nn.functional.silu(torch.tensor([1.0, 2.0])) * torch.tensor([3, 4])
    torch.testing.assert_close(result.flatten()[:128], expected[0].expand(128))
    torch.testing.assert_close(result.flatten()[128:], expected[1].expand(64))


@pytest.mark.parametrize("inter", [192, 384])
@pytest.mark.parametrize("block", [64, 128])
def test_step_down_respects_checkpoint_columns(inter, block):
    args = _weights(inter)
    x = torch.ones(1, 1, inter).to(torch.float8_e4m3fnuz)
    group = math.gcd(inter, block)
    a = torch.arange(1, 1 + inter // group, dtype=torch.float32)
    n, k = 256 // block, math.ceil(inter / block)
    w = torch.arange(1, 1 + n * k, dtype=torch.float32).reshape(1, n, k)
    kwargs = {"dtype": torch.float32, "quant_type": QuantType.per_1x128, "a2_scale": a}
    result = torch_moe_stage2(x, *args, w2_scale=w, strict_checkpoint=True, **kwargs)
    expected = (
        w.repeat_interleave(block, 1).repeat_interleave(block, 2)[:, :, :inter]
        * a.repeat_interleave(group)
    ).sum(-1)
    torch.testing.assert_close(result, expected)
    if block == 128:
        legacy = torch_moe_stage2(x, *args, w2_scale=w.flatten(), **kwargs)
        torch.testing.assert_close(legacy, expected)
