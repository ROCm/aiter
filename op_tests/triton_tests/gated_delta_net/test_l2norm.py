# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton._triton_kernels.gated_delta_net.utils.l2norm import (
    l2norm_bwd,
    l2norm_fwd,
)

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


def ref_l2norm(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + EPS)


LAYOUTS = ["contiguous", "column_slice", "expand", "slice_4d"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("D", [64, 600])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_l2norm_fwd(layout: str, D: int, dtype: torch.dtype):
    torch.manual_seed(0)
    x = make_input(layout, D, dtype)
    y, rstd = l2norm_fwd(x, EPS, need_rstd=True)

    assert y.shape == x.shape and y.is_contiguous()
    expected_rstd = torch.rsqrt((x.float() ** 2).sum(-1) + EPS)
    torch.testing.assert_close(rstd, expected_rstd, atol=1e-5, rtol=1e-5)
    tol = 1e-5 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(y.float(), ref_l2norm(x), atol=tol, rtol=tol)


@pytest.mark.parametrize("D", [64, 600])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_l2norm_bwd(layout: str, D: int):
    torch.manual_seed(0)
    x = make_input(layout, D, torch.float32)
    dy = make_input(layout, D, torch.float32)
    y, rstd = l2norm_fwd(x, EPS, need_rstd=True)
    # Pass a strided y as well: the kernel must use its row stride.
    y_wide = torch.empty(*y.shape[:-1], 2 * D, dtype=torch.float32, device="cuda")
    y_strided = y_wide[..., :D].copy_(y)

    dx = l2norm_bwd(y_strided, rstd, dy, EPS)

    x_ref = x.detach().clone().requires_grad_(True)
    ref_l2norm(x_ref).backward(dy)
    assert dx.shape == x.shape
    torch.testing.assert_close(dx, x_ref.grad, atol=1e-5, rtol=1e-5)
