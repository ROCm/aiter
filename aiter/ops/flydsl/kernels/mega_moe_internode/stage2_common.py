# SPDX-License-Identifier: MIT
"""Stage2 token-ready layout, integer helpers and FP8 rail encoding."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import Float32, T

from ..mxfp4_gemm_common import _fabs_f32 as fabs_f32
from ..mxfp4_gemm_common import (
    _inline_dpp_quad_amax,
)
from . import communication as comm


def tr_layout(max_tok: int, topk: int) -> dict:
    """Token-ready rail words, byte offsets into a rank's plane_slot_arrived
    plane (per parity), packed at its end; inv and the SDMA chunk counters sit
    at its start.

    cnt[tok]  i32: the rail rank adds -E (rows of tok its node peers compute),
              every peer +1 per finished row; it reaches 0 exactly once.
    q[pos]    i64: non-SDMA ready queue, gen32 << 32 | tok.
              SDMA uses q[tok] as the full compute-ready generation.
              Fixed owners keep their consumed bitmap/cursor in CTA LDS.
    tail/head i32: enqueue / claim counters (separate lines).
    posted[8], rung[8] i32: per QP batches posted / covered by a doorbell.
    req[8]    i64: per QP last flush request.  bdone[b] i32: tokens reduced.
    prog[8]   i64: SDMA landed-row prefix per source rank (gen32 << 32 | end).
    """
    plane = 2 * int(max_tok) * int(topk) * 8
    out, off = {}, 0
    words = (
        ("cnt", max_tok * 4),
        ("q", max_tok * 8),
        ("tail", 4),
        ("head", 4),
        ("scan", 4),
        ("state", max_tok * 4),
        ("posted", 32),
        ("rung", 32),
        ("req", 64),
        ("bdone", (max_tok // 4 + 1) * 4),
        ("issued", (max_tok // 4 + 1) * 4),
        ("prog", 64),
    )
    if comm.ATOMIC_FLAGS:
        # Atomic rail flags: the last value added into each batch ready word.
        words += (("rshadow", (max_tok // 4 + 1) * 8),)
    for name, nbytes in words:
        off = (off + 127) // 128 * 128
        out[name] = off
        off += nbytes
    base = (plane - off) // 256 * 256
    if base < 256 + 2 * int(max_tok) * int(topk) * 4:
        raise ValueError("token-ready words do not fit the arrival plane")
    out = {k: base + v for k, v in out.items()}
    out["base"] = base
    return out


def _ceil_div(a, b):
    return (a + b - 1) // b


def _ceil_div_rt(a, b):
    """Compute runtime ceiling division, supporting tail chunks without divisibility."""
    return (a + b - fx.Int32(1)) // b


def _min_rt(a, b):
    return (a < b).select(a, b)


def _max_rt(a, b):
    return (a > b).select(a, b)


@flyc.jit
def _fp8_scale_for_leader(is_leader, local_max):
    e8m0 = fx.Int32(0)
    if is_leader:
        max_bits = local_max.bitcast(fx.Int32)
        working_bits = (local_max * fx.Int32(0x3B124925).bitcast(fx.Float32)).bitcast(
            fx.Int32
        )
        mantissa = working_bits & fx.Int32(0x7FFFFF)
        biased_exp = (working_bits >> fx.Int32(23)) & fx.Int32(0xFF)
        e8m0 = (mantissa != fx.Int32(0)).select(biased_exp + fx.Int32(1), biased_exp)
        e8m0 = (e8m0 > fx.Int32(0xFF)).select(fx.Int32(0xFF), e8m0)
        e8m0 = (max_bits == fx.Int32(0)).select(fx.Int32(0), e8m0)
    return e8m0


def _pack_fp8_words(vals, block_scale, count):
    pk_ty = T.vec(2, T.i16)
    words = []
    for word in range_constexpr(count // 4):
        packed_word = fx.Vector.filled(2, 0, fx.Int16).ir_value()
        for pair in range_constexpr(2):
            v = word * 4 + pair * 2
            packed_word = rocdl.cvt_scalef32_pk_fp8_f32(
                pk_ty,
                packed_word,
                vals[v].ir_value(),
                vals[v + 1].ir_value(),
                block_scale.ir_value(),
                pair,
            )
        words.append(fx.Vector(packed_word).bitcast(fx.Int32)[0])
    return words


def _fp8_encode8(vals, lane, *, VEC):
    """Convert VEC f32 values to packed i32 words, E8M0 scale, and block-leader flag.

    Match kernel1's p2p_scatter_epilog push path. For VEC=8, each 32-element scale
    block spans four lanes, so reduce maxima across lane^1 and lane^2.
    """
    group_lanes = 32 // VEC
    local_max = fabs_f32(vals[0])
    for q in range_constexpr(1, VEC):
        local_max = local_max.maximumf(fabs_f32(vals[q]))
    max_bits = local_max.bitcast(fx.Int32)
    for xor_lane in (1, 2):
        if xor_lane < group_lanes:
            remote_bits = rocdl.ds_bpermute(
                T.i32, (lane ^ fx.Int32(xor_lane)) * fx.Int32(4), max_bits
            )
            local_max = local_max.maximumf(fx.Int32(remote_bits).bitcast(Float32))
            max_bits = local_max.bitcast(fx.Int32)
    leader_lane = lane & fx.Int32(~(group_lanes - 1))
    is_leader = (lane & fx.Int32(group_lanes - 1)) == fx.Int32(0)
    leader_e8m0 = _fp8_scale_for_leader(is_leader, local_max)
    e8m0 = fx.Int32(rocdl.ds_bpermute(T.i32, leader_lane * fx.Int32(4), leader_e8m0))
    block_scale = (e8m0 << fx.Int32(23)).bitcast(Float32)
    return _pack_fp8_words(vals, block_scale, VEC), e8m0, is_leader


def _fp8_encode8_quad(vals):
    """_fp8_encode8 for a block held by one lane quad, without LDS shuffles.

    The 4 lanes of a 32-column block are a DPP quad: two quad_perm max steps
    (xor 1, xor 2) give every lane the block max in registers, and every lane
    derives the same E8M0 itself (the formula of _fp8_scale_for_leader), so
    nothing is broadcast.  Bit-identical output; 0 ds_bpermute instead of 3.

    Short form (MegaMoEV2 quad_umax_f32 / _fp8_scale_e8m0_tight): the block max
    is a max of |x| (sign bit 0), so the quad steps are unsigned maxes of its
    bits with the DPP moves folded in, and with w = bits(max * (1/448)) (sign 0)
    E8M0 = min((w + 0x7FFFFF) >> 23, 0xFF): the carry out of a nonzero mantissa
    is the round-up +1, max == 0 gives w == 0 -> 0, Inf/NaN give 0xFF / 0x100 ->
    0xFF -- the long form's exponent/mantissa/select chain, bit for bit.
    """
    local_max = fabs_f32(vals[0])
    for q in range_constexpr(1, len(vals)):
        local_max = local_max.maximumf(fabs_f32(vals[q]))
    local_max = fx.Int32(_inline_dpp_quad_amax(local_max.bitcast(fx.Int32))).bitcast(
        fx.Float32
    )
    working_bits = (local_max * fx.Int32(0x3B124925).bitcast(fx.Float32)).bitcast(
        fx.Int32
    )
    e8m0 = (working_bits + fx.Int32(0x7FFFFF)).shrui(fx.Int32(23))
    e8m0 = (e8m0 > fx.Int32(0xFF)).select(fx.Int32(0xFF), e8m0)
    block_scale = (e8m0 << fx.Int32(23)).bitcast(Float32)
    return _pack_fp8_words(vals, block_scale, len(vals)), e8m0
