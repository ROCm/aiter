# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the A6W6 host op tests share; not a test itself."""

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime


def is_gfx950():
    try:
        return torch.cuda.is_available() and get_gfx_runtime() == "gfx950"
    except (KeyError, RuntimeError):
        return False


def a_masks(rows, cols):
    """The bytes of an MXFP6 A of ``[rows, cols]``, codes and scales, that hold its rows: an
    A6W6 GEMM reads nothing else into an output (guard tiles and padding rows hold
    anything). Taken from ``quant_mxfp6_gemm``'s own packing, not from a second copy of its
    layout: on an input whose every 32-column group packs to codes with every bit set, into
    zeroed buffers."""
    from aiter.ops.gemm_op_a6w6 import mxfp6_gemm_pack_size, quant_mxfp6_gemm_hip_out

    # The 32-wide Hadamard takes [v, 0, ..., 0] to v / sqrt(32) in every column: here about
    # -7.5, which takes the E8M0 scale 2**0 (byte 127) and the E2M3 code 0b111111.
    x = torch.zeros(rows, cols, dtype=torch.bfloat16, device="cuda")
    x[:, ::32] = -7.5 * 32**0.5
    sizes = mxfp6_gemm_pack_size(rows, cols)
    codes = torch.zeros(sizes[0], dtype=torch.uint8, device="cuda")
    scales = torch.zeros(sizes[1], dtype=torch.uint8, device="cuda")
    quant_mxfp6_gemm_hip_out(x, codes, scales)
    codes, scales = codes != 0, scales != 0
    assert int(codes.sum()) == rows * cols * 3 // 4, "a code byte of the rows is zero"
    assert int(scales.sum()) == rows * cols // 32, "a scale byte of the rows is zero"
    return codes, scales
