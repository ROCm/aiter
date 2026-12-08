# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the gfx1250 MiniMax-M3 index kernels over the NVFP4 index cache share
(the decode and the prefill scorer, and their block selections)."""

import flydsl.expr as fx
import numpy as np
from flydsl._mlir import ir
from flydsl.expr import rocdl

from .minimax_m3_index_score import LOG2E

WAVE = 32
# The forced blocks of a row's selection (ATOM's ``_score_tile_keys``): the
# first ``init_blocks`` blocks, then the row's last ``local_blocks`` over them.
INIT_PIN = 1e30
LOCAL_PIN = 1e29
E8M0_ONE = 0x7F7F7F7F7F7F7F7F  # eight E8M0 scale bytes of 2^0


def sm_scale_log2e(sm_scale: float) -> float:
    """The kernels' score scale: ``sm_scale * LOG2E`` multiplied in FP32, as
    ATOM's Triton index scorers compute it."""
    return float(np.float32(sm_scale) * np.float32(LOG2E))


def wmma_scale16(a, b, c, scale_a, scale_b, row_a=0, row_b=0):
    """D = A(e2m1, E4M3 scales, scale row ``row_a``) x B(e4m3, E8M0 scales,
    scale row ``row_b``) + C: ``v_wmma_scale16_f32_16x16x128_f8f6f4``, one
    scale per 16 contraction values.

    Raw ROCDL: FlyDSL's ``WMMAScale(block_size=16)`` atom hard-codes E8M0 scale
    formats and scale row 0; NVFP4 keys carry E4M3 scales, and a wave's second
    key / query tile reads its scales from row 1."""

    def attr(text):
        return ir.Attribute.parse(text)

    return fx.Vector(
        rocdl.wmma_scale16_f32_16x16x128_f8f6f4(
            fx.Vector.make_type(8, fx.Float32),
            fx.as_ir_value(a),
            fx.as_ir_value(b),
            fx.as_ir_value(c),
            fx.as_ir_value(scale_a),
            fx.as_ir_value(scale_b),
            fmtA=attr("#rocdl.matrix_format<fp4_e2m1>"),
            fmtB=attr("#rocdl.matrix_format<fp8_e4m3>"),
            modC=attr("#rocdl.wmma_c_modifier<none>"),
            scaleAType=attr(f"#rocdl.wmma_matrix_scale<row{row_a}>"),
            fmtScaleA=attr("#rocdl.wmma_matrix_scale_format<e4m3>"),
            scaleBType=attr(f"#rocdl.wmma_matrix_scale<row{row_b}>"),
            fmtScaleB=attr("#rocdl.wmma_matrix_scale_format<e8>"),
            reuseA=False,
            reuseB=False,
        ).result
    )


def e8m0_scales(scale_bytes: int, varying):
    """``scale_bytes`` (eight E8M0 bytes) as a WMMA scale operand.

    The operand must sit in VGPRs: a wave-uniform i64 reaches the instruction
    as an immediate or an SGPR pair, and its scales then read wrong (MI455X,
    both scorers). ``varying`` is any lane-varying non-negative i32: its sign
    bits are OR-ed in, a zero the compiler cannot fold."""
    return fx.Int64(scale_bytes) | fx.Int64(varying >> 31)
