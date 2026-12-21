# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Gluon kernels of the small-M MXFP4 routed-expert MoE with MXFP8 activations
(gfx950): one schedule for 1 token and one for 2 tokens."""

import math

import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.common.utils import sigmoid_log2
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

# Rows per tile of the bf16 path that replaces a tile with out-of-range scales.
_M1_GATE_FALLBACK_N = gl.constexpr(16)
_M1_DOWN_FALLBACK_N = gl.constexpr(4)
_M2_GATE_FALLBACK_N = gl.constexpr(4)
_M2_DOWN_FALLBACK_N = gl.constexpr(8)


@gluon.constexpr_function
def _route_rows(top_k, bn):
    """Routes per output column of a route-stacked down tile: top_k rounded up to a
    power of two (at least 2), and enough for one 16-row MFMA tile."""
    return max(triton.next_power_of_2(top_k), 16 // bn, 2)


@gluon.constexpr_function
def _log2(n):
    return n.bit_length() - 1


@gluon.constexpr_function
def _split_position(column, width):
    """Index of column `column` among the single columns that halving a [N, width]
    tile with gl.split gives: the bit-reversed column index."""
    bits = _log2(width)
    return int(format(column, f"0{bits}b")[::-1], 2)


@gluon.jit
def _xcd_spread(pid, TOTAL: gl.constexpr, NUM_XCDS: gl.constexpr):
    """Work item of program pid: each XCD gets one contiguous run of the items."""
    if TOTAL % NUM_XCDS != 0:
        return pid
    return pid % NUM_XCDS * (TOTAL // NUM_XCDS) + pid // NUM_XCDS


@gluon.jit
def _bit_or(a, b):
    return a | b


@gluon.jit
def _mxfp8_exponent(value, AXIS: gl.constexpr):
    """Biased e8m0 exponent of each group along AXIS: the smallest scale that is not
    below amax / 448. Inf and NaN give 255, the E8M0 NaN."""
    amax = gl.maximum(gl.max(gl.abs(value), AXIS), 1e-10)
    bits = (amax * (1.0 / 448.0)).to(gl.uint32, bitcast=True)
    return gl.minimum((bits >> 23) + (bits & 8388607 != 0).to(gl.uint32), 255)


@gluon.jit
def _e8m0_to_f32(exponent):
    """fp32 scale of the E8M0 byte in the low 8 bits, decoded as
    aiter.utility.fp4_utils.e8m0_to_f32 does: 0 is 2^-127 and 255 is NaN."""
    e = exponent.to(gl.uint32) & 255
    bits = gl.where(e == 0, 4194304, e << 23)
    bits = gl.where(e == 255, 2139095041, bits)
    return bits.to(gl.float32, bitcast=True)


@gluon.jit
def _mxfp8_quantize(value, exponent, AXIS: gl.constexpr, NORMAL: gl.constexpr = False):
    """e4m3 value / scale. NORMAL builds 1 / scale from the exponent bits, which is
    exact only when that reciprocal is a normal fp32."""
    if NORMAL:
        inverse = (254 - exponent << 23).to(gl.float32, bitcast=True)
    else:
        inverse = gl.div_rn(1.0, (exponent << 23).to(gl.float32, bitcast=True))
    if len(value.shape) > 1:
        inverse = gl.expand_dims(inverse, AXIS)
    return (value * inverse).to(gl.float8e4nv, fp_downcast_rounding="rtne")


@gluon.jit
def _mxfp8_dequantize(quantized, exponent):
    """bf16 [G, 32] of e4m3 values and one exponent per group."""
    scale = _e8m0_to_f32(exponent)
    return (quantized.to(gl.float32) * scale[:, None]).to(gl.bfloat16)


@gluon.jit
def _fp4_value(nibble):
    """fp32 value of an E2M1 code."""
    magnitude = nibble & 7
    value = gl.where(
        magnitude < 4,
        magnitude * 0.5,
        gl.where(magnitude < 6, magnitude - 2.0, (magnitude - 4.0) * 2.0),
    )
    return gl.where(nibble & 8 != 0, -value, value)


@gluon.jit
def _mxfp4_dequantize(value, exponent):
    """bf16 value * the E8M0 scale of exponent."""
    return (value * _e8m0_to_f32(exponent)).to(gl.bfloat16)


@gluon.jit
def _swiglu(gate, up, limit):
    """SiLU(gate) * up, with gate clamped from above and up clamped to +-limit."""
    gate = gl.minimum(gate, limit)
    up = gl.minimum(gl.maximum(up, -limit), limit)
    return gate * sigmoid_log2(gate * -math.log2(math.e)) * up


@gluon.jit
def _m1_wave_any(x):
    """1 when a lane of the wave holds a nonzero value. One warp only."""
    gl.static_assert(gl.num_warps() == 1)
    if len(x.shape) == 2:
        N: gl.constexpr = x.shape[0]
        K: gl.constexpr = x.shape[1]
        v = (
            x.reshape((N // 16, 16, K // 4, 4))
            .permute((1, 3, 0, 2))
            .reshape((64, N // 16 * (K // 4)))
        )
        v = gl.max(v.to(gl.int32), 1)
    else:
        v = x.to(gl.int32)
    vote = gl.inline_asm_elementwise(
        "v_cmp_ne_u32_e64 $0, 0, $1",
        constraints="=s,v",
        args=[v],
        dtype=gl.uint64,
        is_pure=True,
        pack=1,
    )
    scalar = gl.sum(gl.gather(vote, gl.full((1,), 0, gl.int32, vote.type.layout), 0), 0)
    return (scalar != 0).to(gl.int32)


@gluon.jit
def _m1_unsafe_scale(exponent, FP4: gl.constexpr):
    """True for an E8M0 exponent near the ends of its range, which the scaled MFMA
    path does not take."""
    if FP4:
        return (exponent < 2) | (exponent >= 253)
    return (exponent < 10) | (exponent >= 247)


@gluon.jit
def _m1_dequantize_weight(byte, exponent):
    """bf16 weights of packed E2M1 bytes; exponent has the shape of the result."""
    value = gl.join(_fp4_value(byte & 15), _fp4_value(byte >> 4))
    value = gl.convert_layout(value.reshape(exponent.shape), exponent.type.layout)
    return _mxfp4_dequantize(value, exponent)


@gluon.jit
def _m1_load_packed_weight(
    w, expert, n, k_tile, byte_k, N: gl.constexpr, K: gl.constexpr
):
    """Packed E2M1 bytes of rows n of one expert, from the 16-row shuffled layout."""
    block = expert.to(gl.uint32) * (N // 16) + n.to(gl.uint32) // 16
    offset = (block * (K // 128) + k_tile) * 1024
    offset += byte_k // 16 * 256 + n.to(gl.uint32) % 16 * 16 + byte_k % 16
    offset = gl.max_contiguous(gl.multiple_of(offset, (1, 16)), (1, 16))
    return gl.amd.cdna4.buffer_load(w, offset)


@gluon.jit
def _m1_scale_word_offset(expert, n, k_tile, k_group, N: gl.constexpr, K: gl.constexpr):
    """Index of the 32-bit word with the E8M0 scales of row n in the shuffled layout."""
    n = n.to(gl.uint32)
    block = expert.to(gl.uint32) * (N // 32) + n // 32
    return (block * ((K + 255) // 256) + k_tile // 2) * 64 + k_group * 16 + n % 16


@gluon.jit
def _m1_load_exponent(ws, expert, n, k_tile, k, N: gl.constexpr, K: gl.constexpr):
    """E8M0 exponent of weight (n, k)."""
    offset = _m1_scale_word_offset(expert, n, k_tile, k // 32, N, K)
    word = gl.amd.cdna4.buffer_load(ws.to(gl.pointer_type(gl.uint32)), offset)
    shift = (k_tile % 2 * 2 + n.to(gl.uint32) // 16 % 2) * 8
    return (word >> shift & 255).to(gl.uint8)


@gluon.jit
def _m1_load_gate_scales(
    ws,
    tile,
    split,
    BN: gl.constexpr,
    SPLIT_K: gl.constexpr,
    AL: gl.constexpr,
    HIDDEN: gl.constexpr,
    INTER: gl.constexpr,
):
    """Weight scales of one gate and up tile in the MFMA scale layout, and whether one
    of them is out of range."""
    sl: gl.constexpr = gl.BlockedLayout(
        [1, 1], [16, 4], AL.parent.warps_per_cta, [0, 1]
    )
    pair = gl.arange(0, BN // 2, layout=gl.SliceLayout(1, sl))
    kg = gl.arange(0, SPLIT_K // 64, layout=gl.SliceLayout(0, sl))
    n = tile * BN + pair // 16 * 32 + pair % 16
    off = _m1_scale_word_offset(
        gl.cast(0, gl.uint32),
        n[:, None],
        split * (SPLIT_K // 128) + kg[None, :] // 4 * 2,
        kg[None, :] % 4,
        2 * INTER,
        HIDDEN,
    )
    word = gl.amd.cdna4.buffer_load(
        ws.to(gl.pointer_type(gl.uint32)), off.to(gl.uint32)
    )
    low = word - 33686018 & ~word
    high = ~word - 50529027 & word
    bad_word = (low | high) & 2155905152 != 0
    bad = _m1_wave_any(bad_word)
    s0 = (word & 255).to(gl.uint8)
    s1 = (word >> 8 & 255).to(gl.uint8)
    s2 = (word >> 16 & 255).to(gl.uint8)
    s3 = (word >> 24).to(gl.uint8)
    both = gl.join(gl.join(s0, s1), gl.join(s2, s3))
    both = (
        both.reshape((BN // 32, 16, SPLIT_K // 256, 4, 2, 2))
        .permute((0, 4, 1, 2, 5, 3))
        .reshape((BN, SPLIT_K // 32))
    )
    return (
        gl.convert_layout(
            both, gl.amd.cdna4.get_mfma_scale_layout(AL, [BN, SPLIT_K // 32])
        ),
        bad,
    )


@gluon.jit
def _m1_bf16_projection(
    x,
    xs,
    w,
    ws,
    ids,
    nbase,
    split,
    BN: gl.constexpr,
    NW: gl.constexpr,
    FIRST: gl.constexpr,
    HIDDEN: gl.constexpr,
    INTER: gl.constexpr,
    EXPERTS: gl.constexpr,
    TOP_K: gl.constexpr,
    SPLIT_K: gl.constexpr = 0,
):
    """A tile computed again with bf16 MFMAs from dequantized operands: gate and up
    (FIRST) or down."""
    RN: gl.constexpr = BN if FIRST else _route_rows(TOP_K, BN) * BN
    N: gl.constexpr = 2 * INTER if FIRST else HIDDEN
    K: gl.constexpr = HIDDEN if FIRST else INTER
    TILES: gl.constexpr = SPLIT_K // 128 if FIRST else INTER // 128
    pl: gl.constexpr = gl.BlockedLayout([1, 16], [16, 4], [NW, 1], [0, 1])
    fl: gl.constexpr = gl.BlockedLayout([1, 32], [16, 4], [NW, 1], [0, 1])
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[NW, 1]
    )
    ni = gl.arange(0, RN, layout=gl.SliceLayout(1, pl))
    pk = gl.arange(0, 64, layout=gl.SliceLayout(0, pl))
    n = nbase + ni % BN
    if FIRST:
        expert = gl.full((RN,), 0, gl.int32, gl.SliceLayout(1, pl))
    else:
        expert = gl.load(ids + ni // BN, ni // BN < TOP_K, other=-1)
        expert = gl.where((expert >= 0) & (expert < EXPERTS), expert, 0)
    fn = gl.convert_layout(n, gl.SliceLayout(1, fl))
    fe = gl.convert_layout(expert, gl.SliceLayout(1, fl))
    fk = gl.arange(0, 128, layout=gl.SliceLayout(0, fl))
    if FIRST:
        ql: gl.constexpr = gl.BlockedLayout([2], [64], [NW], [0])
        qk = gl.arange(0, 128, layout=ql)
    else:
        r = gl.arange(0, 16, layout=gl.SliceLayout(1, fl))
    acc = gl.zeros((RN, 16), gl.float32, mma)
    for it in gl.static_range(TILES):
        kt = split * (SPLIT_K // 128) + it if FIRST else it
        byte = _m1_load_packed_weight(
            w, expert[:, None], n[:, None], kt, pk[None, :], N, K
        )
        exponent = _m1_load_exponent(
            ws, fe[:, None], fn[:, None], kt, fk[None, :], N, K
        )
        weight = _m1_dequantize_weight(byte, exponent)
        if FIRST:
            value = (
                gl.amd.cdna4.buffer_load(x, (kt * 128 + qk).to(gl.uint32))
                .to(gl.float32)
                .reshape((4, 32))
            )
            exponent = _mxfp8_exponent(value, 1)
            q = _mxfp8_quantize(value, exponent, 1)
            activation = _mxfp8_dequantize(q, exponent).reshape((128,))
            activation = gl.convert_layout(activation, gl.SliceLayout(0, fl))
            activation, _ = gl.broadcast(
                activation[None, :], gl.full((16, 128), 0, gl.bfloat16, fl)
            )
        else:
            q = gl.amd.cdna4.buffer_load(
                x,
                r[:, None] * INTER + it * 128 + fk[None, :],
                r[:, None] < TOP_K,
                other=0.0,
            )
            exponent = gl.amd.cdna4.buffer_load(
                xs,
                r[:, None] * (INTER // 32) + it * 4 + fk[None, :] // 32,
                r[:, None] < TOP_K,
                other=127,
            )
            activation = (q.to(gl.float32) * _e8m0_to_f32(exponent)).to(gl.bfloat16)
        acc = gl.amd.cdna4.mfma(
            gl.convert_layout(weight, gl.DotOperandLayout(0, mma, 32)),
            gl.convert_layout(activation.T, gl.DotOperandLayout(1, mma, 32)),
            acc,
        )
    return acc


@gluon.jit
def _m1_partial_base(
    route,
    group,
    split,
    SPLIT_K: gl.constexpr,
    HIDDEN: gl.constexpr,
    INTER: gl.constexpr,
):
    """Offset of the 64 partial sums of (route, 64-row group, K split)."""
    return ((route * (INTER // 32) + group) * (HIDDEN // SPLIT_K) + split) * 64


@gluon.jit
def _m1_store_gate(
    acc,
    partial,
    route,
    split,
    nbase,
    BN: gl.constexpr,
    SPLIT_K: gl.constexpr,
    HIDDEN: gl.constexpr,
    INTER: gl.constexpr,
):
    """Stores column 0 of acc in the partial sums, gate and up of one index side by
    side."""
    mma: gl.constexpr = acc.type.layout
    on = gl.arange(0, BN, layout=gl.SliceLayout(1, mma))
    om = gl.arange(0, acc.shape[1], layout=gl.SliceLayout(0, mma))
    physical_n = nbase + on
    col = physical_n % 64 // 32 * 32 + physical_n % 16 * 2 + physical_n // 16 % 2
    addr = (
        _m1_partial_base(
            route, physical_n[:, None] // 64, split, SPLIT_K, HIDDEN, INTER
        )
        + col[:, None]
    )
    gl.store(partial + addr + om[None, :] * 0, acc, om[None, :] == 0)


_m1_gate_up_repr = make_kernel_repr(
    "_moe_mxfp4_a8w4_m1_gate_up_gluon_kernel", ["BLOCK_N", "SPLIT_K", "NUM_XCDS"]
)


@gluon.jit(repr=_m1_gate_up_repr)
def _moe_mxfp4_a8w4_m1_gate_up_gluon_kernel(
    x,
    w,
    ws,
    ids,
    partial,
    HIDDEN: gl.constexpr,
    INTER: gl.constexpr,
    EXPERTS: gl.constexpr,
    TOP_K: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SPLIT_K: gl.constexpr,
    NUM_XCDS: gl.constexpr,
):
    """One token: fp32 gate and up partial sums of one (route, N tile, K split), from
    the MXFP8-quantized input and the MXFP4 weights."""
    W: gl.constexpr = gl.num_warps()
    gl.static_assert(HIDDEN % SPLIT_K == 0 and SPLIT_K % 256 == 0)
    gl.static_assert(BLOCK_N % 32 == 0 and 2 * INTER % BLOCK_N == 0)
    gl.static_assert(BLOCK_N % _M1_GATE_FALLBACK_N == 0)
    TOTAL: gl.constexpr = HIDDEN // SPLIT_K * (2 * INTER // BLOCK_N) * TOP_K
    pid = gl.program_id(0).to(gl.uint32)
    linear = _xcd_spread(pid, TOTAL, NUM_XCDS)
    split = linear % (HIDDEN // SPLIT_K)
    tile = linear // (HIDDEN // SPLIT_K) % (2 * INTER // BLOCK_N)
    route = linear // (HIDDEN // SPLIT_K * (2 * INTER // BLOCK_N))
    tile, route, split = (tile.to(gl.uint32), route.to(gl.uint32), split.to(gl.uint32))
    expert = gl.load(ids + route)
    play: gl.constexpr = gl.BlockedLayout([1, 16], [16, 4], [W, 1], [0, 1])
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 128], transposed=True, warps_per_cta=[W, 1]
    )
    al: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    bl: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    bls: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(bl, [1, SPLIT_K // 32])
    ns = tile * BLOCK_N + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, play))
    ks = gl.arange(0, SPLIT_K // 2, layout=gl.SliceLayout(0, play))
    if (expert >= 0) & (expert < EXPERTS):
        wb = w + expert * (2 * INTER * HIDDEN // 2)
        sb = ws + expert * (2 * INTER * HIDDEN // 32)
        byte = _m1_load_packed_weight(
            wb,
            gl.cast(0, gl.int32),
            ns[:, None],
            split * (SPLIT_K // 128) + ks[None, :] // 64,
            ks[None, :] % 64,
            2 * INTER,
            HIDDEN,
        )
        wscale, bad_weight = _m1_load_gate_scales(
            sb, tile, split, BLOCK_N, SPLIT_K, al, HIDDEN, INTER
        )
        ql: gl.constexpr = gl.BlockedLayout([8], [64], [W], [0])
        qk = gl.arange(0, SPLIT_K, layout=ql)
        value = (
            gl.amd.cdna4.buffer_load(x, (split * SPLIT_K + qk).to(gl.uint32))
            .to(gl.float32)
            .reshape((SPLIT_K // 32, 32))
        )
        exponent = _mxfp8_exponent(value, 1)
        q = _mxfp8_quantize(value, exponent, 1, NORMAL=True).reshape((SPLIT_K,))
        q = gl.convert_layout(q, gl.SliceLayout(0, play))
        q, _ = gl.broadcast(q[None, :], gl.full((1, SPLIT_K), 0, gl.uint8, play))
        q = gl.convert_layout(q.T, bl)
        qscale = gl.convert_layout(exponent.to(gl.uint8), gl.SliceLayout(0, bls))
        qscale, _ = gl.broadcast(
            qscale[None, :], gl.full((1, SPLIT_K // 32), 0, gl.uint8, bls)
        )
        bad_input = _m1_wave_any(_m1_unsafe_scale(exponent, False))
        acc = gl.amd.cdna4.mfma_scaled(
            gl.convert_layout(byte, al),
            wscale,
            "e2m1",
            q,
            qscale,
            "e4m3",
            gl.zeros((BLOCK_N, 1), gl.float32, mma),
        )
        bad = bad_weight | bad_input
        _m1_store_gate(
            acc, partial, route, split, tile * BLOCK_N, BLOCK_N, SPLIT_K, HIDDEN, INTER
        )
        if bad != 0:
            gl.barrier()
            for sub in range(BLOCK_N // _M1_GATE_FALLBACK_N):
                base = tile * BLOCK_N + sub * _M1_GATE_FALLBACK_N
                fallback = _m1_bf16_projection(
                    x,
                    None,
                    wb,
                    sb,
                    ids,
                    base,
                    split,
                    _M1_GATE_FALLBACK_N,
                    W,
                    True,
                    HIDDEN,
                    INTER,
                    EXPERTS,
                    TOP_K,
                    SPLIT_K=SPLIT_K,
                )
                _m1_store_gate(
                    fallback,
                    partial,
                    route,
                    split,
                    base,
                    _M1_GATE_FALLBACK_N,
                    SPLIT_K,
                    HIDDEN,
                    INTER,
                )
    else:
        _m1_store_gate(
            gl.zeros((BLOCK_N, 1), gl.float32, mma),
            partial,
            route,
            split,
            tile * BLOCK_N,
            BLOCK_N,
            SPLIT_K,
            HIDDEN,
            INTER,
        )


_m1_activate_repr = make_kernel_repr(
    "_moe_mxfp4_a8w4_m1_activate_gluon_kernel", ["SPLIT_K", "NUM_XCDS"]
)


@gluon.jit(repr=_m1_activate_repr)
def _moe_mxfp4_a8w4_m1_activate_gluon_kernel(
    partial,
    qout,
    sout,
    limit,
    HIDDEN: gl.constexpr,
    INTER: gl.constexpr,
    TOP_K: gl.constexpr,
    SPLIT_K: gl.constexpr,
    NUM_XCDS: gl.constexpr,
):
    """Sums the K splits of one 32-wide group of a route, applies SwiGLU and writes
    the MXFP8 result. Bit 31 of the exponent marks a scale the down MFMA cannot use."""
    BP: gl.constexpr = triton.next_power_of_2(HIDDEN // SPLIT_K)
    pid = gl.program_id(0)
    linear = _xcd_spread(pid, TOP_K * (INTER // 32), NUM_XCDS)
    route, group = (linear // (INTER // 32), linear % (INTER // 32))
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [1, 1], [1, 0])
    col = gl.arange(0, 64, layout=gl.SliceLayout(0, layout))
    p = gl.arange(0, BP, layout=gl.SliceLayout(1, layout))
    offset = (
        _m1_partial_base(route, group, p[:, None], SPLIT_K, HIDDEN, INTER)
        + col[None, :]
    )
    both = gl.sum(
        gl.load(partial + offset, p[:, None] < HIDDEN // SPLIT_K, 0),
        0,
    )
    both = gl.convert_layout(both, gl.BlockedLayout([2], [64], [1], [0]))
    gate, up = gl.split(both.reshape((32, 2)))
    n = group * 32 + gl.arange(0, 32, layout=gate.type.layout)
    value = _swiglu(gate, up, limit)
    exponent = _mxfp8_exponent(value, 0)
    q = _mxfp8_quantize(value, exponent, 0)
    gl.store(qout + route * INTER + n, q)
    gl.store(
        sout + route * (INTER // 32) + group,
        exponent | _m1_unsafe_scale(exponent, False).to(gl.uint32) << 31,
    )


@gluon.jit
def _m1_sum_routes(combined, TOP_K: gl.constexpr):
    """Sum of columns 0 to TOP_K - 1 of an [N, R] tile, R a power of two, in column
    order."""
    N: gl.constexpr = combined.shape[0]
    R: gl.constexpr = combined.shape[1]
    columns = (combined,)
    for level in gl.static_range(_log2(R)):
        halves = ()
        for i in gl.static_range(len(columns)):
            column = columns[i]
            if R >> level > 2:
                column = column.reshape((N, (R >> level) // 2, 2))
            even, odd = gl.split(column)
            halves += (even, odd)
        columns = halves
    total = columns[0]
    for r in gl.static_range(1, TOP_K):
        total += columns[_split_position(r, R)]
    return total


@gluon.jit
def _m1_store_down(
    acc,
    ids,
    rw,
    out,
    pn,
    BN: gl.constexpr,
    NW: gl.constexpr,
    EXPERTS: gl.constexpr,
    TOP_K: gl.constexpr,
):
    """Weights the route results in acc, sums the routes and stores BN output columns."""
    RP: gl.constexpr = _route_rows(TOP_K, BN)
    mma: gl.constexpr = acc.type.layout
    an = gl.arange(0, RP * BN, layout=gl.SliceLayout(1, mma))
    projected = gl.convert_layout(
        gl.gather(acc, (an // BN)[:, None], 1).reshape((RP * BN,)), an.type.layout
    )
    re = gl.load(ids + an // BN, an // BN < TOP_K, other=-1)
    weight = gl.load(rw + an // BN, an // BN < TOP_K, other=0)
    weighted = (projected * weight).to(gl.bfloat16)
    value = gl.where((re >= 0) & (re < EXPERTS), weighted, 0).to(gl.float32)
    cl: gl.constexpr = gl.BlockedLayout([1, RP], [64, 1], [NW, 1], [0, 1])
    combined = gl.convert_layout(value.reshape((RP, BN)).T, cl)
    total = gl.convert_layout(_m1_sum_routes(combined, TOP_K), gl.SliceLayout(1, cl))
    on = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(1, cl))
    gl.store(out + on, total.to(gl.bfloat16))


@gluon.jit
def _m1_load_down_scales(
    ws,
    qs,
    ids,
    pn,
    BN: gl.constexpr,
    al: gl.constexpr,
    bl: gl.constexpr,
    HIDDEN: gl.constexpr,
    INTER: gl.constexpr,
    EXPERTS: gl.constexpr,
    TOP_K: gl.constexpr,
):
    """Weight and activation scales of a down tile per K chunk of 128, and whether one
    of them is out of range."""
    RP: gl.constexpr = _route_rows(TOP_K, BN)
    als: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(al, [RP * BN, 4])
    bls: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(bl, [16, 4])
    ns = gl.arange(0, RP * BN, layout=gl.SliceLayout(1, als))
    ks = gl.arange(0, 4, layout=gl.SliceLayout(0, als))
    se = gl.load(ids + ns // BN, ns // BN < TOP_K, other=-1)
    se = gl.where((se >= 0) & (se < EXPERTS), se, 0)
    sr = gl.arange(0, 16, layout=gl.SliceLayout(1, bls))
    sk = gl.arange(0, 4, layout=gl.SliceLayout(0, bls))
    sn = (pn * BN + ns % BN)[:, None].to(gl.uint32)
    off = _m1_scale_word_offset(se[:, None], sn, 0, ks[None, :], HIDDEN, INTER)
    shift = sn // 16 % 2 * 8
    # One 32-bit word holds the scales of two K chunks.
    words = ()
    for t in gl.static_range(0, INTER // 128, 2):
        word = gl.amd.cdna4.buffer_load(
            ws.to(gl.pointer_type(gl.uint32)),
            off + t // 2 * 64,
            ns[:, None] // BN < TOP_K,
            other=0,
        )
        words += (word >> shift,)
    weight_scales = ()
    for t in gl.static_range(INTER // 128):
        weight_scales += ((words[t // 2] >> t % 2 * 16 & 255).to(gl.uint8),)
    input_scales = ()
    for t in gl.static_range(INTER // 128):
        input_scales += (
            gl.amd.cdna4.buffer_load(
                qs,
                sr[:, None] * (INTER // 32) + t * 4 + sk[None, :],
                sr[:, None] < TOP_K,
                other=0,
            ),
        )
    unsafe = _m1_unsafe_scale(weight_scales[0], True)
    stale = input_scales[0]
    for t in gl.static_range(1, INTER // 128):
        unsafe = unsafe | _m1_unsafe_scale(weight_scales[t], True)
        stale = stale | input_scales[t]
    bad_weight = _m1_wave_any(unsafe & (ns[:, None] // BN < TOP_K))
    bad_input = _m1_wave_any(stale >> 31 != 0)
    return (weight_scales, input_scales, bad_weight | bad_input)


_m1_down_repr = make_kernel_repr(
    "_moe_mxfp4_a8w4_m1_down_gluon_kernel", ["BLOCK_N", "NUM_XCDS"]
)


@gluon.jit(repr=_m1_down_repr)
def _moe_mxfp4_a8w4_m1_down_gluon_kernel(
    q,
    qs,
    w,
    ws,
    ids,
    rw,
    out,
    HIDDEN: gl.constexpr,
    INTER: gl.constexpr,
    EXPERTS: gl.constexpr,
    TOP_K: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_XCDS: gl.constexpr,
):
    """One token: BLOCK_N output columns of the down projection of its routes,
    weighted and summed in route order."""
    NW: gl.constexpr = gl.num_warps()
    RP: gl.constexpr = _route_rows(TOP_K, BLOCK_N)
    gl.static_assert(BLOCK_N % _M1_DOWN_FALLBACK_N == 0)
    gl.static_assert(TOP_K <= 16 and INTER % 128 == 0 and HIDDEN % BLOCK_N == 0)
    pid = gl.program_id(0).to(gl.uint32)
    pn = _xcd_spread(pid, HIDDEN // BLOCK_N, NUM_XCDS)
    play: gl.constexpr = gl.BlockedLayout([1, 16], [16, 4], [NW, 1], [0, 1])
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 128], transposed=True, warps_per_cta=[NW, 1]
    )
    al: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    bl: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    ni = gl.arange(0, RP * BLOCK_N, layout=gl.SliceLayout(1, play))
    pk = gl.arange(0, 64, layout=gl.SliceLayout(0, play))
    n = pn * BLOCK_N + ni % BLOCK_N
    e = gl.load(ids + ni // BLOCK_N, ni // BLOCK_N < TOP_K, other=-1)
    safe_e = gl.where((e >= 0) & (e < EXPERTS), e, 0)
    qr = gl.arange(0, 16, layout=gl.SliceLayout(1, play))
    qk = gl.arange(0, 128, layout=gl.SliceLayout(0, play))
    weight_scales, input_scales, bad = _m1_load_down_scales(
        ws, qs, ids, pn, BLOCK_N, al, bl, HIDDEN, INTER, EXPERTS, TOP_K
    )
    acc = gl.zeros((RP * BLOCK_N, 16), gl.float32, mma)
    weights = ()
    inputs = ()
    for it in gl.static_range(INTER // 128):
        byte = _m1_load_packed_weight(
            w,
            safe_e[:, None],
            n[:, None],
            it,
            pk[None, :],
            HIDDEN,
            INTER,
        )
        qv = gl.amd.cdna4.buffer_load(
            q,
            qr[:, None] * INTER + it * 128 + qk[None, :],
            qr[:, None] < TOP_K,
            other=0.0,
        )
        weights += (gl.convert_layout(byte, al),)
        inputs += (gl.convert_layout(qv.T, bl),)
    for it in gl.static_range(INTER // 128):
        acc = gl.amd.cdna4.mfma_scaled(
            weights[it],
            weight_scales[it],
            "e2m1",
            inputs[it],
            input_scales[it].to(gl.uint8),
            "e4m3",
            acc,
        )
    _m1_store_down(acc, ids, rw, out, pn, BLOCK_N, NW, EXPERTS, TOP_K)
    if bad != 0:
        gl.barrier()
        for sub in range(BLOCK_N // _M1_DOWN_FALLBACK_N):
            tile = pn * (BLOCK_N // _M1_DOWN_FALLBACK_N) + sub
            fallback = _m1_bf16_projection(
                q,
                qs,
                w,
                ws,
                ids,
                tile * _M1_DOWN_FALLBACK_N,
                0,
                _M1_DOWN_FALLBACK_N,
                NW,
                False,
                HIDDEN,
                INTER,
                EXPERTS,
                TOP_K,
            )
            _m1_store_down(
                fallback, ids, rw, out, tile, _M1_DOWN_FALLBACK_N, NW, EXPERTS, TOP_K
            )


@gluon.jit
def _m2_weight_offset(n, packed, K: gl.constexpr):
    """Byte offset of packed weight (n, packed) of one expert in the shuffled layout."""
    offset = (
        ((n // 16 * (K // 128) + packed // 64) * 4 + packed % 64 // 16) * 16 + n % 16
    ) * 16 + packed % 16
    return gl.max_contiguous(gl.multiple_of(offset, [1, 16]), [1, 16])


@gluon.jit
def _m2_scale_word_offset(n, group, K: gl.constexpr):
    """Index of the 32-bit word with the scales of row n and K group `group`."""
    padded_groups: gl.constexpr = triton.cdiv(K // 32, 8) * 8
    return ((n // 32 * (padded_groups // 8) + group // 8) * 4 + group % 4) * 16 + n % 16


@gluon.jit
def _m2_load_scales(
    S, expert, n, group, N: gl.constexpr, K: gl.constexpr, EXPERTS: gl.constexpr
):
    """E8M0 scales of rows n and K groups of each row's expert; 127 for an expert id
    out of range."""
    padded_groups: gl.constexpr = triton.cdiv(K // 32, 8) * 8
    offset = expert * (N * padded_groups // 4) + _m2_scale_word_offset(n, group, K)
    word = gl.amd.cdna4.buffer_load(
        S.to(gl.pointer_type(gl.uint32)),
        offset,
        (expert >= 0) & (expert < EXPERTS),
        other=2139062143,
    )
    shift = (group % 8 // 4 * 2 + n // 16 % 2) * 8
    return (word >> shift).to(gl.uint8)


@gluon.jit
def _m2_weights_exact(W, S, expert, n, packed, N: gl.constexpr, K: gl.constexpr):
    """bf16 weights of one expert at rows n and packed bytes, dequantized."""
    padded_ks: gl.constexpr = triton.cdiv(K // 32, 8) * 8
    W = W + expert * (N * K // 2)
    S = S + expert * (N * padded_ks)
    offset = _m2_weight_offset(n, packed, K)
    ks = packed // 16
    scale_offset = _m2_scale_word_offset(n, ks, K) * 2 + ks % 8 // 4
    scale_offset = gl.max_constancy(scale_offset, [1, 16])
    byte = gl.amd.cdna4.buffer_load(W, offset)
    scales = gl.amd.cdna4.buffer_load(S.to(gl.pointer_type(gl.uint16)), scale_offset)
    scale = (scales >> n // 16 % 2 * 8).to(gl.uint8)
    shape: gl.constexpr = (byte.shape[0], byte.shape[1] * 2)
    exponent = gl.reshape(gl.join(scale, scale), shape)
    nibble = gl.reshape(gl.join(byte & 15, byte >> 4), shape)
    return _mxfp4_dequantize(_fp4_value(nibble), exponent)


@gluon.jit
def _m2_gemv_exact(
    X,
    W,
    S,
    expert,
    pn,
    start,
    N: gl.constexpr,
    K: gl.constexpr,
    BK: gl.constexpr,
    BN: gl.constexpr,
    NW: gl.constexpr,
    QUANTIZE_INPUT: gl.constexpr,
    XS=None,
):
    """FP32 dot products of BN weight rows with BK inputs, from dequantized bf16
    values."""
    pl: gl.constexpr = gl.BlockedLayout([1, 4], [4, 16], [NW, 1], [1, 0])
    vl: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [NW, 1], [1, 0])
    n = pn * BN + gl.arange(0, BN, gl.SliceLayout(1, pl))
    packed = gl.arange(0, 16, gl.SliceLayout(0, pl))
    result = gl.full((BN,), 0, gl.float32, gl.SliceLayout(1, vl))
    for chunk in range(BK // 32):
        kk = start + chunk * 32
        if QUANTIZE_INPUT:
            ql: gl.constexpr = gl.BlockedLayout([1, 2], [4, 16], [NW, 1], [1, 0])
            group = gl.arange(0, 1, gl.SliceLayout(1, ql))
            lane = gl.arange(0, 32, gl.SliceLayout(0, ql))
            raw = gl.load(X + kk + group[:, None] * 32 + lane[None, :]).to(gl.float32)
            exponent = _mxfp8_exponent(raw, 1)
            x = _mxfp8_dequantize(_mxfp8_quantize(raw, exponent, 1), exponent)
            x = gl.convert_layout(gl.reshape(x, (32,)), gl.SliceLayout(0, vl))
        else:
            k = gl.arange(0, 32, gl.SliceLayout(0, vl))
            x = gl.load(X + kk + k)
            if XS is not None:
                scale = _e8m0_to_f32(gl.load(XS + kk // 32))
                x = (x.to(gl.float32) * scale).to(gl.bfloat16)
        w = _m2_weights_exact(
            W, S, expert, n[:, None], (kk // 2 + packed)[None, :], N, K
        )
        result += gl.sum(w.to(gl.float32) * x[None, :].to(gl.float32), 1)
    return result


@gluon.jit
def _m2_packed_gate_scales(
    S,
    expert,
    pn,
    pk,
    BK: gl.constexpr,
    NW: gl.constexpr,
    ASL: gl.constexpr,
    HIDDEN: gl.constexpr,
    INTER: gl.constexpr,
):
    """Weight scales of a gate and up tile in the MFMA scale layout, and their
    out-of-range bits."""
    wl: gl.constexpr = gl.BlockedLayout([1, 1], [16, 4], [NW, 1], [0, 1])
    ns = gl.arange(0, 16, gl.SliceLayout(1, wl))
    gs = gl.arange(0, BK // 64, gl.SliceLayout(0, wl))
    offset = (
        expert * (2 * INTER * (HIDDEN // 32) // 4)
        + (((pn * (HIDDEN // 256) + pk * (BK // 256) + gs // 4) * 4 + gs % 4) * 16)[
            None, :
        ]
        + ns[:, None]
    )
    word = gl.amd.cdna4.buffer_load(S.to(gl.pointer_type(gl.uint32)), offset)
    bad = (word ^ 1616928864) & 3772834016
    word = gl.reshape(word, (16, BK // 256, 4))
    pairs = gl.join(word.to(gl.uint16), (word >> 16).to(gl.uint16))
    pairs = gl.reshape(gl.permute(pairs, (0, 1, 3, 2)), (16, BK // 32))
    scales = gl.join(pairs.to(gl.uint8), (pairs >> 8).to(gl.uint8))
    scales = gl.reshape(gl.permute(scales, (2, 0, 1)), (32, BK // 32))
    return (gl.convert_layout(scales, ASL), bad)


@gluon.jit
def _m2_gate_chunk_mfma(
    W,
    expert,
    pn,
    pk,
    half,
    b,
    sa,
    sb,
    acc,
    BK: gl.constexpr,
    BN: gl.constexpr,
    NW: gl.constexpr,
    C: gl.constexpr,
    HIDDEN: gl.constexpr,
    INTER: gl.constexpr,
):
    """Adds one half of the K block of a gate and up tile to acc."""
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 128], transposed=True, warps_per_cta=[NW, 1]
    )
    al: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    bl: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    asl: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(al, [BN, BK // 64])
    bsl: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(bl, [C, BK // 64])
    pl: gl.constexpr = gl.BlockedLayout([1, 16], [16, 4], [NW, 1], [0, 1])
    n = pn * BN + gl.arange(0, BN, gl.SliceLayout(1, pl))
    packed = (
        pk * (BK // 2) + half * (BK // 4) + gl.arange(0, BK // 4, gl.SliceLayout(0, pl))
    )
    off = _m2_weight_offset(n[:, None], packed[None, :], HIDDEN)
    a = gl.amd.cdna4.buffer_load(W + expert * (INTER * HIDDEN), off)
    return gl.amd.cdna4.mfma_scaled(
        gl.convert_layout(a, al),
        gl.convert_layout(sa, asl),
        "e2m1",
        gl.convert_layout(b, bl),
        gl.convert_layout(sb, bsl),
        "e4m3",
        acc,
    )


@gluon.jit
def _m2_halve_matrix(value, DIM: gl.constexpr):
    """The two halves of value along DIM."""
    M: gl.constexpr = value.shape[0]
    N: gl.constexpr = value.shape[1]
    if DIM == 0:
        temp = gl.reshape(value, (2, M // 2, N))
        return gl.split(gl.permute(temp, (1, 2, 0)))
    else:
        temp = gl.reshape(value, (M, 2, N // 2))
        return gl.split(gl.permute(temp, (0, 2, 1)))


@gluon.jit
def _m2_gate_chunked_dot(
    W,
    expert,
    pn,
    pk,
    b,
    sa,
    sb,
    BK: gl.constexpr,
    BN: gl.constexpr,
    NW: gl.constexpr,
    C: gl.constexpr,
    HIDDEN: gl.constexpr,
    INTER: gl.constexpr,
):
    """Gate and up tile over one K block, in two MFMA halves."""
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 128], transposed=True, warps_per_cta=[NW, 1]
    )
    b0, b1 = _m2_halve_matrix(b, 0)
    sa0, sa1 = _m2_halve_matrix(sa, 1)
    sb0, sb1 = _m2_halve_matrix(sb, 1)
    acc = gl.full((BN, C), 0, gl.float32, mma)
    for half in range(2):
        bh = gl.where(half == 0, b0, b1)
        sah = gl.where(half == 0, sa0, sa1)
        sbh = gl.where(half == 0, sb0, sb1)
        acc = _m2_gate_chunk_mfma(
            W, expert, pn, pk, half, bh, sah, sbh, acc, BK, BN, NW, C, HIDDEN, INTER
        )
    return acc


_m2_gate_up_repr = make_kernel_repr(
    "_moe_mxfp4_a8w4_m2_gate_up_gluon_kernel", ["BLOCK_N", "BLOCK_K"]
)


@gluon.jit(repr=_m2_gate_up_repr)
def _moe_mxfp4_a8w4_m2_gate_up_gluon_kernel(
    X,
    W,
    S,
    IDS,
    P,
    HIDDEN: gl.constexpr,
    INTER: gl.constexpr,
    EXPERTS: gl.constexpr,
    TOP_K: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
):
    """fp32 gate and up partial sums of one (N tile, K split, route), from the
    MXFP8-quantized input and the MXFP4 weights."""
    NW: gl.constexpr = gl.num_warps()
    gl.static_assert(BLOCK_N == 32 and BLOCK_K % 256 == 0)
    gl.static_assert(HIDDEN % BLOCK_K == 0 and 2 * INTER % BLOCK_N == 0)
    pn, pk, route = (
        gl.program_id(0).to(gl.uint32),
        gl.program_id(1).to(gl.uint32),
        gl.program_id(2).to(gl.uint32),
    )
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 128], transposed=True, warps_per_cta=[NW, 1]
    )
    al: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    asl: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(al, [BLOCK_N, BLOCK_K // 32])
    acc = gl.full((BLOCK_N, 1), 0, gl.float32, mma)
    expert = gl.load(IDS + route)
    if (expert >= 0) & (expert < EXPERTS):
        sa, packed_bad = _m2_packed_gate_scales(
            S, expert, pn, pk, BLOCK_K, NW, asl, HIDDEN, INTER
        )
        ql: gl.constexpr = gl.BlockedLayout([1, 8], [16, 4], [NW, 1], [1, 0])
        group = gl.arange(0, BLOCK_K // 32, gl.SliceLayout(1, ql))
        lane = gl.arange(0, 32, gl.SliceLayout(0, ql))
        raw = gl.load(
            X
            + route // TOP_K * HIDDEN
            + pk * BLOCK_K
            + group[:, None] * 32
            + lane[None, :]
        ).to(gl.float32)
        exp = _mxfp8_exponent(raw, 1)
        xhigh = gl.max(exp, 0)
        bad_w = gl.reduce(gl.reduce(packed_bad, 1, _bit_or), 0, _bit_or)
        regular = (bad_w == 0) & (xhigh < 180)
        if regular:
            quant = _mxfp8_quantize(raw, exp, 1, NORMAL=True)
            b = gl.reshape(quant, (BLOCK_K, 1))
            sb = gl.reshape(exp.to(gl.uint8), (1, BLOCK_K // 32))
            acc = _m2_gate_chunked_dot(
                W, expert, pn, pk, b, sa, sb, BLOCK_K, BLOCK_N, NW, 1, HIDDEN, INTER
            )
        else:
            FB_N: gl.constexpr = _M2_GATE_FALLBACK_N
            fl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [1, NW], [1, 0])
            fragments = gl.full((BLOCK_N // FB_N, FB_N), 0, gl.float32, fl)
            fi = gl.arange(0, BLOCK_N // FB_N, gl.SliceLayout(1, fl))
            for sub in range(BLOCK_N // FB_N):
                fv = _m2_gemv_exact(
                    X + route // TOP_K * HIDDEN,
                    W,
                    S,
                    expert,
                    pn * (BLOCK_N // FB_N) + sub,
                    pk * BLOCK_K,
                    2 * INTER,
                    HIDDEN,
                    BLOCK_K,
                    FB_N,
                    NW,
                    True,
                )
                fv = gl.convert_layout(fv, gl.SliceLayout(0, fl))
                fragments = gl.where(fi[:, None] == sub, fv[None, :], fragments)
            value = gl.convert_layout(
                gl.reshape(fragments, (BLOCK_N,)), gl.SliceLayout(1, mma)
            )
            acc = gl.broadcast(value[:, None], acc)[0]
    n = pn * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(1, mma))
    c = gl.arange(0, 1, gl.SliceLayout(0, mma))
    gl.store(
        P
        + (route * (HIDDEN // BLOCK_K) + pk) * (2 * INTER)
        + n[:, None]
        + c[None, :] * 0,
        acc,
        c[None, :] == 0,
    )


_m2_activate_repr = make_kernel_repr(
    "_moe_mxfp4_a8w4_m2_activate_gluon_kernel", ["BLOCK_K"]
)


@gluon.jit(repr=_m2_activate_repr)
def _moe_mxfp4_a8w4_m2_activate_gluon_kernel(
    P,
    Q8,
    QS,
    limit,
    HIDDEN: gl.constexpr,
    INTER: gl.constexpr,
    BLOCK_K: gl.constexpr,
):
    """Sums the K splits of one 32-wide group of a route, applies SwiGLU and writes
    the MXFP8 result."""
    SPLITS: gl.constexpr = HIDDEN // BLOCK_K
    route, group = (gl.program_id(0), gl.program_id(1))
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [1, 1], [1, 0])
    sp = gl.arange(0, triton.next_power_of_2(SPLITS), gl.SliceLayout(1, layout))
    n = group * 32 + gl.arange(0, 32, gl.SliceLayout(0, layout))
    physical_n = n // 16 * 32 + n % 16
    offset = (route * SPLITS + sp[:, None]) * (2 * INTER) + physical_n[None, :]
    gate = gl.sum(
        gl.load(P + offset, sp[:, None] < SPLITS, other=0, cache_modifier=".cg"), 0
    )
    up = gl.sum(
        gl.load(P + offset + 16, sp[:, None] < SPLITS, other=0, cache_modifier=".cg"), 0
    )
    value = _swiglu(gate, up, limit)
    qlayout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [1, 1], [1, 0])
    value = gl.convert_layout(value, gl.SliceLayout(0, qlayout))[None, :]
    exponent = _mxfp8_exponent(value, 1)
    quant = _mxfp8_quantize(value, exponent, 1)
    lane = gl.arange(0, 32, gl.SliceLayout(0, qlayout))
    offset = route * INTER + group * 32 + lane[None, :]
    gl.store(Q8 + offset, quant)
    gl.store(QS + route * (INTER // 32) + group, gl.sum(exponent, 0))


@gluon.jit
def _m2_pair_scales(
    XS,
    S,
    e0,
    e1,
    r0,
    pn,
    VALID: gl.constexpr,
    BN: gl.constexpr,
    NW: gl.constexpr,
    HIDDEN: gl.constexpr,
    INTER: gl.constexpr,
    EXPERTS: gl.constexpr,
):
    """Weight and activation scales of two routes of a down tile per K chunk of 128,
    and their out-of-range bits. Only the first VALID routes are read."""
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 128], transposed=True, warps_per_cta=[NW, 1]
    )
    al: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    bl: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    asl: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(al, [2 * BN, 4])
    bsl: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(bl, [2, 4])
    nl = gl.arange(0, 2 * BN, gl.SliceLayout(1, asl))
    ns = pn * BN + nl % BN
    ks = gl.arange(0, 4, gl.SliceLayout(0, asl))
    en = gl.where(nl < BN, e0, e1)
    sr = gl.arange(0, 2, gl.SliceLayout(1, bsl))
    sk = gl.arange(0, 4, gl.SliceLayout(0, bsl))
    sa = ()
    sb = ()
    for c in gl.static_range(INTER // 128):
        weight = _m2_load_scales(
            S, en[:, None], ns[:, None], c * 4 + ks[None, :], HIDDEN, INTER, EXPERTS
        )
        offset = (r0 + sr[:, None]) * (INTER // 32) + c * 4 + sk[None, :]
        if VALID == 2:
            act = gl.load(XS + offset)
        else:
            act = gl.load(XS + offset, sr[:, None] < VALID, other=127)
        if c == 0:
            bad_w = weight ^ 96
            bad_x = act ^ 64
        else:
            bad_w = bad_w | weight ^ 96
            bad_x = bad_x | act ^ 64
        sa += (weight,)
        sb += (act,)
    return (sa, sb, bad_w & 224, bad_x & -64)


@gluon.jit
def _m2_pair_operands(
    X8,
    W,
    e0,
    e1,
    r0,
    pn,
    VALID: gl.constexpr,
    BN: gl.constexpr,
    NW: gl.constexpr,
    HIDDEN: gl.constexpr,
    INTER: gl.constexpr,
    EXPERTS: gl.constexpr,
):
    """Packed weights and MXFP8 activations of two routes of a down tile, per K chunk
    of 128. Only the first VALID routes are read."""
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 128], transposed=True, warps_per_cta=[NW, 1]
    )
    al: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    bl: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    pl: gl.constexpr = gl.BlockedLayout([1, 16], [16, 4], [NW, 1], [0, 1])
    np = gl.arange(0, 2 * BN, gl.SliceLayout(1, pl))
    ng = pn * BN + np % BN
    pk = gl.arange(0, 64, gl.SliceLayout(0, pl))
    ep = gl.where(np < BN, e0, e1)
    xl: gl.constexpr = gl.BlockedLayout([2, 1], [64, 1], [NW, 1], [0, 1])
    kx = gl.arange(0, 128, gl.SliceLayout(1, xl))
    cx = gl.arange(0, 2, gl.SliceLayout(0, xl))
    a = ()
    b = ()
    for c in gl.static_range(INTER // 128):
        off = _m2_weight_offset(ng[:, None], c * 64 + pk[None, :], INTER)
        weight = gl.amd.cdna4.buffer_load(
            W,
            ep[:, None] * (HIDDEN * INTER // 2) + off,
            (ep[:, None] >= 0) & (ep[:, None] < EXPERTS),
            other=0,
            cache=".cg",
        )
        offset = (r0 + cx[None, :]) * INTER + c * 128 + kx[:, None]
        if VALID == 2:
            act = gl.load(X8 + offset)
        else:
            act = gl.load(X8 + offset, cx[None, :] < VALID, other=0.0)
        a += (gl.convert_layout(weight, al),)
        b += (gl.convert_layout(act, bl),)
    return (a, b)


@gluon.jit
def _m2_project_pair(
    a,
    b,
    sa,
    sb,
    RW,
    e0,
    e1,
    r0,
    VALID: gl.constexpr,
    BN: gl.constexpr,
    NW: gl.constexpr,
    EXPERTS: gl.constexpr,
):
    """Down projection of two routes in one accumulator; returns their weighted
    results, each rounded to bf16. Only the first VALID routes are read."""
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 128], transposed=True, warps_per_cta=[NW, 1]
    )
    al: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    bl: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    asl: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(al, [2 * BN, 4])
    bsl: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(bl, [2, 4])
    acc = gl.full((2 * BN, 2), 0, gl.float32, mma)
    for c in gl.static_range(len(a)):
        acc = gl.amd.cdna4.mfma_scaled(
            a[c],
            gl.convert_layout(sa[c], asl),
            "e2m1",
            b[c],
            gl.convert_layout(sb[c].to(gl.uint8), bsl),
            "e4m3",
            acc,
        )
    nm = gl.arange(0, 2 * BN, gl.SliceLayout(1, mma))
    cm = gl.arange(0, 2, gl.SliceLayout(0, mma))
    v = gl.sum(gl.where(nm[:, None] // BN == cm[None, :], acc, 0), 1)
    w0 = gl.load(RW + r0, (e0 >= 0) & (e0 < EXPERTS), other=0.0)
    if VALID == 2:
        w1 = gl.load(RW + r0 + 1, (e1 >= 0) & (e1 < EXPERTS), other=0.0)
    else:
        w1 = 0.0
    v = (v * gl.where(nm < BN, w0, w1)).to(gl.bfloat16).to(gl.float32)
    vl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [1, NW], [1, 0])
    vv = gl.convert_layout(gl.reshape(v, (2, BN)), vl)
    v0, v1 = gl.split(gl.permute(vv, (1, 0)))
    ol: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    return (gl.convert_layout(v0, ol), gl.convert_layout(v1, ol))


_m2_down_repr = make_kernel_repr(
    "_moe_mxfp4_a8w4_m2_down_gluon_kernel", ["BLOCK_N", "NUM_XCDS"]
)


@gluon.jit(repr=_m2_down_repr)
def _moe_mxfp4_a8w4_m2_down_gluon_kernel(
    X8,
    XS,
    W,
    S,
    IDS,
    RW,
    OUT,
    HIDDEN: gl.constexpr,
    INTER: gl.constexpr,
    EXPERTS: gl.constexpr,
    TOP_K: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_XCDS: gl.constexpr,
):
    """BLOCK_N output columns of one token: the down projection of its routes, two
    routes per MFMA, weighted and summed in route order."""
    NW: gl.constexpr = gl.num_warps()
    gl.static_assert(INTER % 128 == 0 and HIDDEN % BLOCK_N == 0)
    gl.static_assert(BLOCK_N % _M2_DOWN_FALLBACK_N == 0)
    pid, row = (gl.program_id(0), gl.program_id(1))
    pn = _xcd_spread(pid, HIDDEN // BLOCK_N, NUM_XCDS)
    r = row * TOP_K
    first = ()
    second = ()
    weight_scales = ()
    input_scales = ()
    for p in gl.static_range((TOP_K + 1) // 2):
        valid = 2 if 2 * p + 1 < TOP_K else 1
        e0 = gl.load(IDS + r + 2 * p)
        e1 = e0
        if valid == 2:
            e1 = gl.load(IDS + r + 2 * p + 1)
        sa, sb, bw, bx = _m2_pair_scales(
            XS, S, e0, e1, r + 2 * p, pn, valid, BLOCK_N, NW, HIDDEN, INTER, EXPERTS
        )
        if p == 0:
            bad_w = bw
            bad_x = bx
        else:
            bad_w = bad_w | bw
            bad_x = bad_x | bx
        first += (e0,)
        second += (e1,)
        weight_scales += (sa,)
        input_scales += (sb,)
    a0, b0 = _m2_pair_operands(
        X8,
        W,
        first[0],
        second[0],
        r,
        pn,
        2 if TOP_K > 1 else 1,
        BLOCK_N,
        NW,
        HIDDEN,
        INTER,
        EXPERTS,
    )
    bad = gl.reduce(gl.reduce(bad_w.to(gl.int32), 1, _bit_or), 0, _bit_or) | gl.reduce(
        gl.reduce(bad_x.to(gl.int32), 1, _bit_or), 0, _bit_or
    )
    ol: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    total = gl.full((BLOCK_N,), 0, gl.float32, ol)
    if bad == 0:
        a, b = a0, b0
        for p in gl.static_range((TOP_K + 1) // 2):
            valid = 2 if 2 * p + 1 < TOP_K else 1
            if 2 * p + 2 < TOP_K:
                next_a, next_b = _m2_pair_operands(
                    X8,
                    W,
                    first[p + 1],
                    second[p + 1],
                    r + 2 * p + 2,
                    pn,
                    2 if 2 * p + 3 < TOP_K else 1,
                    BLOCK_N,
                    NW,
                    HIDDEN,
                    INTER,
                    EXPERTS,
                )
            v0, v1 = _m2_project_pair(
                a,
                b,
                weight_scales[p],
                input_scales[p],
                RW,
                first[p],
                second[p],
                r + 2 * p,
                valid,
                BLOCK_N,
                NW,
                EXPERTS,
            )
            total += v0
            if valid == 2:
                total += v1
            if 2 * p + 2 < TOP_K:
                a, b = next_a, next_b
    else:
        for slot in range(TOP_K):
            route = r + slot
            expert = gl.load(IDS + route)
            if (expert >= 0) & (expert < EXPERTS):
                FB: gl.constexpr = _M2_DOWN_FALLBACK_N
                fl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [1, NW], [1, 0])
                fi = gl.arange(0, BLOCK_N // FB, gl.SliceLayout(1, fl))
                fragments = gl.full((BLOCK_N // FB, FB), 0, gl.float32, fl)
                for sub in range(BLOCK_N // FB):
                    v = _m2_gemv_exact(
                        X8 + route * INTER,
                        W,
                        S,
                        expert,
                        pn * (BLOCK_N // FB) + sub,
                        0,
                        HIDDEN,
                        INTER,
                        INTER,
                        FB,
                        NW,
                        False,
                        XS + route * (INTER // 32),
                    )
                    v = (v * gl.load(RW + route)).to(gl.bfloat16).to(gl.float32)
                    v = gl.convert_layout(v, gl.SliceLayout(0, fl))
                    fragments = gl.where(fi[:, None] == sub, v[None, :], fragments)
                total += gl.convert_layout(gl.reshape(fragments, (BLOCK_N,)), ol)
    n = pn * BLOCK_N + gl.arange(0, BLOCK_N, ol)
    gl.store(OUT + row * HIDDEN + n, total)
