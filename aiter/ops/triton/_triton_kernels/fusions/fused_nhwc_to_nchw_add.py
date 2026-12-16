# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.quant.fast_transpose import _transpose_tile
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.config_utils import (
    load_config_json,
    resolve_config_dir,
    select_leq_config,
)

_fused_nhwc_to_nchw_add_repr = make_kernel_repr(
    "_fused_nhwc_to_nchw_add_kernel",
    ["BLOCK_P", "BLOCK_C", "HAS_RESIDUAL", "num_warps"],
)


def _get_config(C: int, P: int) -> dict:
    """Launch config for C channels and P spatial positions per image."""
    config_dir = resolve_config_dir("fusions", "FUSED_NHWC_TO_NCHW_ADD")
    configs = load_config_json(f"{config_dir}/DEFAULT.json", required=True)
    return select_leq_config(configs, axes=("C", "P"), C=C, P=P)


@triton.jit(repr=_fused_nhwc_to_nchw_add_repr)
def _fused_nhwc_to_nchw_add_kernel(
    x_ptr,
    res_ptr,
    out_ptr,
    P,
    C,
    stride_xb,
    stride_xp,
    stride_rb,
    stride_rc,
    stride_ob,
    stride_oc,
    BLOCK_P: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    """out[b, c, p] = x[b, p, c] (+ res[b, c, p]) for a BLOCK_P x BLOCK_C tile.

    Grid axis 1 is the batch. The tile is the one of ``fast_transpose_2d``.
    The last dim of x, res and out has stride 1 (the wrapper checks x and res).
    Offsets inside one batch are int32 (the wrapper checks that they fit).
    """
    b = tl.cast(tl.program_id(1), tl.int64)
    x_ptr += b * stride_xb
    out_ptr += b * stride_ob
    if HAS_RESIDUAL:
        res_ptr += b * stride_rb
    _transpose_tile(
        x_ptr,
        out_ptr,
        res_ptr,
        P,
        C,
        stride_xp,
        1,
        stride_oc,
        1,
        stride_rc,
        1,
        BLOCK_P,
        BLOCK_C,
        HAS_RESIDUAL,
        False,
    )
