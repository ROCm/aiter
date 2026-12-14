# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.fusions.fused_nhwc_to_nchw_add import fused_nhwc_to_nchw_add
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir


def _has_config() -> bool:
    """Return whether the running architecture ships a FUSED_NHWC_TO_NCHW_ADD config."""
    cfg_dir = resolve_config_dir("fusions", "FUSED_NHWC_TO_NCHW_ADD")
    return load_config_json(f"{cfg_dir}/DEFAULT.json", required=False) is not None


def torch_nhwc_to_nchw_add(x, residual, height, width):
    """diffusers Transformer2DModel exit: reshape, permute, contiguous, add."""
    B, C = x.shape[0], x.shape[-1]
    out = x.reshape(B, height, width, C).permute(0, 3, 1, 2).contiguous()
    return out if residual is None else out + residual


def generate_nhwc_to_nchw_add_inputs(
    B, C, H, W, dtype, has_residual, x_layout="tokens"
):
    """(x, residual (B, C, H, W) or None). Shared with the benchmark.

    x_layout: "tokens" is a contiguous (B, H * W, C); "strided_rows" is a view
    whose rows have a stride of C + 5; "nhwc_strided_rows" is that view as
    (B, H, W, C).
    """
    torch.manual_seed(0)
    row_pad = 5 if x_layout in ("strided_rows", "nhwc_strided_rows") else 0
    x = torch.randn((B, H * W, C + row_pad), dtype=dtype, device="cuda")[..., :C]
    if x_layout == "nhwc_strided_rows":
        x = x.view(B, H, W, C)
    residual = None
    if has_residual:
        residual = torch.randn((B, C, H, W), dtype=dtype, device="cuda")
    return x, residual


@pytest.mark.parametrize(
    "B, C, H, W, dtype, x_layout",
    [
        # Every shape with one dtype.
        (2, 320, 64, 64, torch.bfloat16, "tokens"),
        (2, 1280, 16, 16, torch.bfloat16, "tokens"),
        (1, 640, 33, 47, torch.bfloat16, "tokens"),
        (3, 77, 9, 13, torch.bfloat16, "tokens"),
        (1, 3, 1, 1, torch.bfloat16, "tokens"),
        (1, 8, 0, 4, torch.bfloat16, "tokens"),
        # One shape for each other dtype.
        (3, 77, 9, 13, torch.float32, "tokens"),
        (3, 77, 9, 13, torch.float16, "tokens"),
        # Strided inputs.
        (1, 640, 33, 47, torch.bfloat16, "strided_rows"),
        (3, 77, 9, 13, torch.bfloat16, "strided_rows"),
        (3, 77, 9, 13, torch.bfloat16, "nhwc_strided_rows"),
    ],
)
@pytest.mark.parametrize("has_residual", [True, False])
def test_fused_nhwc_to_nchw_add(B, C, H, W, dtype, x_layout, has_residual):
    if not _has_config():
        pytest.skip(f"no FUSED_NHWC_TO_NCHW_ADD config for {get_arch()}")
    x, residual = generate_nhwc_to_nchw_add_inputs(
        B, C, H, W, dtype, has_residual, x_layout
    )
    ref = torch_nhwc_to_nchw_add(x, residual, H, W)
    out = fused_nhwc_to_nchw_add(x, residual, H, W)
    assert out.shape == ref.shape and out.dtype == ref.dtype and out.is_contiguous()
    # Eager also adds in fp32 and rounds once, so the result is bit-identical.
    assert torch.equal(out, ref)


def test_fused_nhwc_to_nchw_add_no_copy():
    """A (B, H, W, C) view with an H * W plane that view cannot flatten is rejected."""
    x = torch.randn((1, 4, 6, 8), dtype=torch.bfloat16, device="cuda")[:, :, :5]
    with pytest.raises(RuntimeError):
        fused_nhwc_to_nchw_add(x, None, 4, 5)


def test_fused_nhwc_to_nchw_add_strided_channels():
    """An x with a channel stride other than 1 is rejected."""
    x = torch.randn((1, 20, 16), dtype=torch.bfloat16, device="cuda")[..., ::2]
    with pytest.raises(AssertionError):
        fused_nhwc_to_nchw_add(x, None, 4, 5)
