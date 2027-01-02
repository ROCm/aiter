# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton._triton_kernels.kimi_delta_attn.utils.l2norm import l2norm_fwd
from op_tests.triton_tests.gated_delta_net.test_l2norm import (
    EPS,
    LAYOUTS,
    make_input,
)
from op_tests.triton_tests.utils.kda_ref import l2norm_ref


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
    torch.testing.assert_close(y.float(), l2norm_ref(x, EPS), atol=tol, rtol=tol)
