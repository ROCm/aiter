# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.attention.mha import flash_attn_func
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir


@pytest.fixture(params=["omit_lse", "omit_lse_int32"])
def inference_config(request):
    directory = resolve_config_dir("attention", "MHA", backend="triton")
    config = load_config_json(f"{directory}/DEFAULT.json", required=False)
    if config is None:
        pytest.skip("No Triton MHA config on this device")
    fwd = config["fwd"]
    return dict(fwd.get("small_head", fwd["default"]), INFERENCE_MODE=request.param)


def test_dense_inference_with_and_without_lse(inference_config):
    """Compare strided attention and optional LSE on a partial sequence tile."""
    generator = torch.Generator(device="cuda").manual_seed(32)
    q, k, v = [
        torch.randn(
            (1, 128, 16, 64), dtype=torch.float16, device="cuda", generator=generator
        )[:, 1:, ::2]
        for _ in range(3)
    ]
    output = flash_attn_func(q, k, v, backend="triton", config=inference_config)
    with_lse, lse = flash_attn_func(
        q, k, v, return_lse=True, backend="triton", config=inference_config
    )

    q_ref, k_ref, v_ref = [t.transpose(1, 2).float() for t in (q, k, v)]
    scores = (q_ref @ k_ref.transpose(-1, -2)) * 0.125
    expected = (scores.softmax(dim=-1) @ v_ref).transpose(1, 2)
    for actual in (output, with_lse):
        torch.testing.assert_close(actual.float(), expected, atol=0.002, rtol=0.002)
    torch.testing.assert_close(lse, scores.logsumexp(-1), atol=0.006, rtol=0.002)


def test_padded_head_backward(inference_config):
    """Padding D63 to D64 must not enable LSE omission when gradients are needed."""
    generator = torch.Generator(device="cuda").manual_seed(32)
    q, k, v = [
        torch.randn(
            (1, 127, 8, 63),
            dtype=torch.float16,
            device="cuda",
            generator=generator,
            requires_grad=True,
        )
        for _ in range(3)
    ]
    output = flash_attn_func(q, k, v, backend="triton", config=inference_config)
    grad = torch.randn(
        output.shape, dtype=output.dtype, device="cuda", generator=generator
    )
    actual = torch.autograd.grad(output, (q, k, v), grad)

    q_ref, k_ref, v_ref = [t.detach().float().requires_grad_() for t in (q, k, v)]
    reference = torch.nn.functional.scaled_dot_product_attention(
        q_ref.transpose(1, 2), k_ref.transpose(1, 2), v_ref.transpose(1, 2)
    ).transpose(1, 2)
    expected = torch.autograd.grad(reference, (q_ref, k_ref, v_ref), grad.float())
    for result, ref in zip(actual, expected):
        torch.testing.assert_close(result.float(), ref, atol=0.002, rtol=0.002)
