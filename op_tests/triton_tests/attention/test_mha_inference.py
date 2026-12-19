# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from unittest.mock import patch

import pytest
import torch

from aiter.ops.triton.attention import mha
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir


@pytest.fixture(params=["omit_lse", "omit_lse_int32"])
def inference_mode(request, monkeypatch):
    directory = resolve_config_dir("attention", "MHA", backend="triton")
    if load_config_json(f"{directory}/DEFAULT.json", required=False) is None:
        pytest.skip("No Triton MHA config on this device")

    get_config = mha._get_config

    def select_mode(*args, **kwargs):
        return dict(get_config(*args, **kwargs), INFERENCE_MODE=request.param)

    monkeypatch.setattr(mha, "_get_config", select_mode)
    monkeypatch.setattr(mha, "_USE_INT64_STRIDES", True)
    return request.param


def test_dense_inference_with_and_without_lse(inference_mode):
    """Check the LSE pointer and offset width for a strided input with a tail tile."""
    generator = torch.Generator(device="cuda").manual_seed(32)
    q, k, v = [
        torch.randn(
            (1, 128, 16, 64), dtype=torch.float16, device="cuda", generator=generator
        )[:, 1:, ::2]
        for _ in range(3)
    ]
    kernel = mha._attn_fwd
    lse_arg = kernel.arg_names.index("softmax_lse_ptr")
    with patch.object(kernel, "run", wraps=kernel.run) as launch:
        output = mha.flash_attn_func(q, k, v, backend="triton")
        assert launch.call_args.args[lse_arg] is None
        assert launch.call_args.kwargs["USE_INT64_STRIDES"] == (
            inference_mode == "omit_lse"
        )

        with_lse, lse = mha.flash_attn_func(q, k, v, return_lse=True, backend="triton")
        assert launch.call_args.args[lse_arg] is lse
        assert launch.call_args.kwargs["USE_INT64_STRIDES"]

    q_ref, k_ref, v_ref = [t.transpose(1, 2).float() for t in (q, k, v)]
    scores = (q_ref @ k_ref.transpose(-1, -2)) * 0.125
    expected = (scores.softmax(dim=-1) @ v_ref).transpose(1, 2)
    for actual in (output, with_lse):
        torch.testing.assert_close(actual.float(), expected, atol=0.002, rtol=0.002)
    torch.testing.assert_close(lse, scores.logsumexp(-1), atol=0.006, rtol=0.002)


def test_padded_head_saves_lse_for_backward(inference_mode):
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
    output = mha.flash_attn_func(q, k, v, backend="triton")
    assert output.shape == q.shape
    _, _, _, _, lse, _ = output.grad_fn.saved_tensors
    assert lse is not None
    q_ref, k_ref = [t.detach().transpose(1, 2).float() for t in (q, k)]
    scores = q_ref @ k_ref.transpose(-1, -2)
    expected = (scores * (63**-0.5)).logsumexp(-1)
    torch.testing.assert_close(lse, expected, atol=0.006, rtol=0.002)
