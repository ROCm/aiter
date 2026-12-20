# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_grouped_gemv_repr = make_kernel_repr(
    "_grouped_gemv_kernel", ["GROUPS", "N", "K", "BLOCK_SIZE_N", "SPLITK_BLOCK_SIZE"]
)


@triton.jit(repr=_grouped_gemv_repr)
def _grouped_gemv_kernel(
    X,
    W,
    Partial,
    GROUPS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    SPLITK_BLOCK_SIZE: tl.constexpr,
):
    group = tl.program_id(1)
    split = tl.program_id(2)
    col = tl.program_id(0) * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    k = split * SPLITK_BLOCK_SIZE + tl.arange(0, SPLITK_BLOCK_SIZE)
    x = tl.load(X + group * K + k).to(tl.float32)
    w = tl.load(W + (group * N + col[:, None]) * K + k[None, :]).to(tl.float32)
    result = tl.sum(w * x[None, :], axis=1)
    tl.store(Partial + (split * GROUPS + group) * N + col, result)
