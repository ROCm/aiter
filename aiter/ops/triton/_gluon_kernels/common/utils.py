# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import math

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.extra.hip import libdevice

from aiter.ops.triton._triton_kernels.rope.rope import _get_gptj_rotated_x

# Triton main renamed shared_memory_descriptor._reinterpret to reinterpret
# (triton-lang/triton#11131); older Tritons, such as the ROCm 3.8 wheel, have
# only _reinterpret. Kernels call reinterpret; give older Tritons that name too.
if not hasattr(gl.shared_memory_descriptor, "reinterpret"):
    gl.shared_memory_descriptor.reinterpret = gl.shared_memory_descriptor._reinterpret


@gluon.jit
def exp_scaled(scale, x):
    return gl.exp2((scale * math.log2(math.e)) * x)


@gluon.jit
def softplus(x):
    return gl.where(x < 20.0, gl.log(1.0 + gl.exp(x)), x)


@gluon.jit
def sigmoid(x):
    return 0.5 + 0.5 * libdevice.tanh(0.5 * x)


@gluon.jit
def sigmoid_log2(z):
    """sigmoid(x) given ``z = -x * log2(e)``."""
    return gl.extra.libdevice.fast_dividef(1.0, 1.0 + gl.exp2(z))


@gluon.jit
def fast_sigmoid(x):
    return sigmoid_log2(x.to(gl.float32) * -math.log2(math.e))


@gluon.jit
def sum_combine(a, b):
    return a + b


@gluon.jit
def l2norm(x):
    f = x.to(gl.float32)
    return f * gl.rsqrt(gl.sum(f * f, axis=1) + 1e-6)[:, None]


@gluon.jit
def mx_e8m0_scale(amax, EXP_OFFSET: gl.constexpr):
    """Biased e8m0 scale byte from fp32 block amax; EXP_OFFSET is 2 for e2m1, 8 for e4m3."""
    amax = amax.to(gl.int32, bitcast=True)
    amax = (amax + 0x200000).to(gl.uint32, bitcast=True) & 0xFF800000
    amax = amax.to(gl.float32, bitcast=True)
    scale_unbiased = gl.log2(amax).floor() - EXP_OFFSET
    scale_unbiased = gl.maximum(-127, gl.minimum(scale_unbiased, 127))
    return (scale_unbiased.to(gl.int32) + 127).to(gl.uint8)


@gluon.jit
def mx32_e4m3_groups(y):
    """1x32 MXFP8 of bf16-valued fp32 ``y`` [groups, 32], one group a row, as the
    standalone 1x32 quant (per_group_quant_hip, scale_type e8m0, group 32): amax from
    the 1e-10 floor (capped at 448 * 2^119), e = RoundUp ceil_pow2(amax / 448) as the
    e8m0 byte, the value y * 2^(127 - e) clamped to +-448. Returns (the clamped fp32
    values, which convert to e4m3 by RNE, and the e8m0 bytes as int32 [groups])."""
    amax = gl.max(gl.abs(y), 1)
    amax = gl.minimum(gl.maximum(amax, 1.0e-10), 448.0 * 6.646139978924579e35)
    bits = (amax * (1.0 / 448.0)).to(gl.uint32, bitcast=True)
    expo = ((bits >> 23) & 0xFF).to(gl.int32)
    expo = expo + (((bits & 0x7FFFFF) != 0) & (expo < 0xFF)).to(gl.int32)
    inv = ((254 - gl.minimum(expo, 253)).to(gl.uint32) << 23).to(
        gl.float32, bitcast=True
    )
    return gl.minimum(gl.maximum(y * inv[:, None], -448.0), 448.0), expo


@gluon.jit
def e4m3_bits(v):
    """fp32 ``v``, |v| <= 448, to its e4m3fn byte by RNE (uint8), in integer and fp32
    arithmetic: the bits of the hardware conversion. A kernel without an fp8 conversion
    does not set the MODE register at entry, so its uniform loads stay scalar."""
    bits = v.to(gl.uint32, bitcast=True)
    sign = (bits >> 24) & 0x80
    mag = bits & 0x7FFFFFFF
    # normal (|v| >= 2^-6): round the mantissa to 3 bits (RNE), rebias 127 -> 7
    nrm = ((mag + 0x7FFFF + ((mag >> 20) & 1)) >> 20) - (120 << 3)
    # subnormal: |v| / 2^-9 rounded to an integer (RNE by the 2^23 trick)
    a = mag.to(gl.float32, bitcast=True)
    sub = ((a * 512.0 + 8388608.0) - 8388608.0).to(gl.uint32)
    return (gl.where(mag < 0x3C800000, sub, nrm) | sign).to(gl.uint8)


@gluon.jit
def mx32_scale_offsets(row, group, KG: gl.constexpr, N32K4: gl.constexpr):
    """Byte offset of the e8m0 scale of (row, 32-column group) in the 1x32 GEMM's
    x-scale buffer, KG groups a row: n32k4 (rows padded to 32) or row-major."""
    if N32K4:
        return (row // 32) * (KG * 32) + (group // 4) * 128 + (row % 32) * 4 + group % 4
    else:
        return row * KG + group


@gluon.jit
def load_interleaved_cos_sin(
    cos_ptr,
    sin_ptr,
    pos,
    NUM_COLS: gl.constexpr,
    ROPE_DIM: gl.constexpr,
    layout: gl.constexpr,
):
    """cos and sin of interleaved RoPE for a [1, NUM_COLS] row. RoPE is on the last
    ROPE_DIM columns. Each adjacent column pair shares one table value. Other columns
    get 0."""
    gl.static_assert(NUM_COLS % ROPE_DIM == 0)
    col = gl.arange(0, NUM_COLS, layout=gl.SliceLayout(0, layout))[None, :]
    is_rope = col >= NUM_COLS - ROPE_DIM
    # The RoPE part starts at a multiple of ROPE_DIM, so col % ROPE_DIM is the column
    # in the RoPE part. Columns 2i and 2i + 1 use table entry i.
    offsets = pos * (ROPE_DIM // 2) + (col % ROPE_DIM) // 2
    cos = gl.amd.gfx1250.buffer_load(cos_ptr, offsets, is_rope, 0.0).to(gl.float32)
    sin = gl.amd.gfx1250.buffer_load(sin_ptr, offsets, is_rope, 0.0).to(gl.float32)
    return cos, sin


@gluon.jit
def interleaved_rope(x, cos, sin):
    """Interleaved RoPE on a 2D tile: each adjacent pair (x[2i], x[2i+1]) rotates by
    one angle. cos and sin have one value for each column."""
    NUM_ROWS: gl.constexpr = x.shape[0]
    NUM_COLS: gl.constexpr = x.shape[1]
    col = gl.arange(0, NUM_COLS, layout=gl.SliceLayout(0, x.type.layout))[None, :]
    is_even = col % 2 == 0
    # rotated[2i] = -x[2i + 1] and rotated[2i + 1] = x[2i].
    rotated = _get_gptj_rotated_x(x, is_even, NUM_ROWS, NUM_COLS, NUM_COLS // 2)
    # The helper reshapes x. convert_layout gives rotated the layout of x again.
    return x * cos + gl.convert_layout(rotated, x.type.layout) * sin
