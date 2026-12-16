# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.attention.mha import flash_attn_func
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir


def test_dense_inference_with_and_without_lse():
    """A strided input and a tail tile must give the same attention output."""
    directory = resolve_config_dir("attention", "MHA", backend="triton")
    if load_config_json(f"{directory}/DEFAULT.json", required=False) is None:
        pytest.skip("No Triton MHA config on this device")

    generator = torch.Generator(device="cuda").manual_seed(32)
    q, k, v = [
        torch.randn(
            (1, 128, 16, 64), dtype=torch.float16, device="cuda", generator=generator
        )[:, 1:, ::2]
        for _ in range(3)
    ]
    output = flash_attn_func(q, k, v, backend="triton")
    with_lse, lse = flash_attn_func(q, k, v, return_lse=True, backend="triton")

    q_ref, k_ref, v_ref = [t.transpose(1, 2).float() for t in (q, k, v)]
    scores = (q_ref @ k_ref.transpose(-1, -2)) * 0.125
    expected = (scores.softmax(dim=-1) @ v_ref).transpose(1, 2)
    for actual in (output, with_lse):
        torch.testing.assert_close(actual.float(), expected, atol=0.002, rtol=0.002)
    torch.testing.assert_close(lse, scores.logsumexp(-1), atol=0.006, rtol=0.002)
