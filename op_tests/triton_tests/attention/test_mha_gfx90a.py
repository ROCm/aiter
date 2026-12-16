# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.attention.mha import flash_attn_func
from aiter.ops.triton.utils._triton.arch_info import get_arch


@pytest.fixture(autouse=True)
def gfx90a():
    if not torch.cuda.is_available() or get_arch() != "gfx90a":
        pytest.skip("Requires gfx90a")


@pytest.mark.parametrize(
    "batch,heads,length",
    [
        (1, 8, 63),
        (1, 12, 376),
        (1, 12, 750),
        (1, 12, 1023),
        (1, 12, 1025),
        (1, 16, 1023),
        (12, 16, 256),
        # Equal batch times heads. Only the second shape has an override.
        (1, 8, 1023),
        (8, 1, 1023),
        (1, 12, 1500),
        (4, 12, 1500),
    ],
)
def test_mha_gfx90a_fp16_forward(batch, heads, length):
    generator = torch.Generator(device="cuda").manual_seed(12)
    shape = (batch, length, heads, 64)
    q, k, v = [
        torch.randn(shape, device="cuda", dtype=torch.float16, generator=generator)
        for _ in range(3)
    ]
    actual = flash_attn_func(q, k, v, backend="triton")
    q_ref, k_ref, v_ref = [x.transpose(1, 2).float() for x in (q, k, v)]
    scores = (q_ref @ k_ref.transpose(-1, -2)) * 0.125
    expected = (scores.softmax(dim=-1) @ v_ref).transpose(1, 2)
    torch.testing.assert_close(actual.float(), expected, atol=0.002, rtol=0.002)


@pytest.mark.parametrize(
    "dtype,causal,dropout_p",
    [
        (torch.float16, True, 0.0),
        (torch.float16, False, 0.1),
        (torch.bfloat16, False, 0.0),
        (torch.bfloat16, False, 0.1),
        (torch.float32, False, 0.0),
        (torch.float32, False, 0.1),
    ],
)
def test_mha_gfx90a_unsupported_config(dtype, causal, dropout_p):
    tensor = torch.zeros((1, 64, 12, 64), device="cuda", dtype=dtype)
    with pytest.raises(NotImplementedError, match="dense FP16 non-causal inference"):
        flash_attn_func(
            tensor, tensor, tensor, causal=causal, dropout_p=dropout_p, backend="triton"
        )


def test_mha_gfx90a_specialized_tail_with_lse():
    # Use a strided input to cover both the specialized and regular launch.
    generator = torch.Generator(device="cuda").manual_seed(17)
    q, k, v = [
        torch.randn(
            (1, 514, 26, 64), device="cuda", dtype=torch.float16, generator=generator
        )[:, 1:, ::2]
        for _ in range(3)
    ]
    actual = flash_attn_func(q, k, v, backend="triton")
    with_lse, lse = flash_attn_func(q, k, v, return_lse=True, backend="triton")
    q_ref, k_ref, v_ref = [x.transpose(1, 2).float() for x in (q, k, v)]
    scores = (q_ref @ k_ref.transpose(-1, -2)) * 0.125
    expected = (scores.softmax(dim=-1) @ v_ref).transpose(1, 2)
    for output in (actual, with_lse):
        torch.testing.assert_close(output.float(), expected, atol=0.002, rtol=0.002)
    torch.testing.assert_close(lse, scores.logsumexp(-1), atol=0.006, rtol=0.002)
