# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton._triton_kernels.kimi_delta_attn.utils.l2norm import l2norm_fwd

EPS = 1e-6


def make_input(layout: str, D: int, dtype: torch.dtype) -> torch.Tensor:
    """Make an input whose 2D flatten has a row stride that is not D."""
    if layout == "contiguous":
        x = torch.randn(48, D, dtype=dtype, device="cuda")
        assert x.is_contiguous()
    elif layout == "column_slice":
        x = torch.randn(48, 2 * D, dtype=dtype, device="cuda")[:, :D]
    elif layout == "expand":
        x = torch.randn(D, dtype=dtype, device="cuda").expand(48, D)
    else:
        x = torch.randn(2, 8, 3, 2 * D, dtype=dtype, device="cuda")[..., :D]
    assert x.stride(-1) == 1
    return x


LAYOUTS = ["contiguous", "column_slice", "expand", "slice_4d"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("D", [64, 600])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_l2norm_fwd(layout: str, D: int, dtype: torch.dtype):
    torch.manual_seed(0)
    x = make_input(layout, D, dtype)
    y, rstd = l2norm_fwd(x, EPS, need_rstd=True)

    assert y.shape == x.shape and y.is_contiguous()
    xf = x.float()
    expected_rstd = torch.rsqrt((xf * xf).sum(-1) + EPS)
    torch.testing.assert_close(rstd, expected_rstd, atol=1e-5, rtol=1e-5)
    tol = 1e-5 if dtype == torch.float32 else 1e-2
    expected = xf / torch.sqrt((xf * xf).sum(-1, keepdim=True) + EPS)
    torch.testing.assert_close(y.float(), expected, atol=tol, rtol=tol)
