# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Complete MXFP8/nopost HIP split3 candidate for the captured H5120 calls.

The body preserves native 16-row/8-wave/KC64 ragged column ownership,
per-wave projection/square order and the complete five-output dataflow.
R0 uses a wave-local global-load ring and a three-WG cluster publication
instead of the native two-stage TDM ring and distributed handoff counters.
Neither source equivalence nor CPU compilation is GPU acceptance.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm, rocdl
from flydsl.expr import range_constexpr
from flydsl.expr.rocdl import cluster
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.mhc_pre_hip_split3_abi import MAIN_FIELDS, MAIN_FIELD_KINDS, _pack_main_record, _raw_view
from aiter.ops.flydsl.kernels.mhc_pre_decode import _packed_mxfp8

HIDDEN = 5120
TILE = 16
ROWS = 1280
BM = 16
WAVES = 8
THREADS = 256
KC = 64
SPLITS = 3
XP = 1800
RING_BF16 = WAVES * 4 * BM * 72
COLLAPSE_BF16 = BM * XP
RED_OFFSET = (RING_BF16 + COLLAPSE_BF16) * 2
TOTAL_OFFSET = RED_OFFSET + WAVES * BM * 32 * 4
LDS_BYTES = TOTAL_OFFSET + BM * 32 * 4


def _join_wave():
    llvm.inline_asm(None, [], "s_wait_dscnt 0", "~{memory}", has_side_effects=True)


def _join_cluster():
    fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Release)
    cluster.cluster_barrier()
    fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Acquire)


def _rcp(value):
    return fx.Float32(llvm.call_intrinsic(
        T.f32, "llvm.amdgcn.rcp.f32", [value.ir_value()], [], []))


def _exp(value):
    return fx.exp2(value * fx.Float32(1.4426950408889634))


def _fragment16(pointer, address, second):
    low = fx.add_offset(pointer, address).load(T.vec(8, T.bf16))
    high = fx.add_offset(pointer, address + second).load(T.vec(8, T.bf16))
    return low.shuffle(high, list(range(16)))


@cache
def build_main_split3(device=0, peak_from_fp32=False):
    """One full math kernel; native HIP30 record plus a separate host Stream."""

    @fx.struct
    class Staging:
        arena: fx.Array[fx.Uint8, LDS_BYTES, 256]

    @flyc.jit
    def gates(total: fx.Tensor, scale: fx.Tensor, base: fx.Tensor,
              post: fx.Tensor, combination: fx.Tensor, next_pre: fx.Tensor,
              row: fx.Int32, local_row: fx.Int32, pre_eps: fx.Float32,
              sink_eps: fx.Float32, multiplier: fx.Float32):
        lane = fx.thread_idx.x % 32
        logical = lane ^ (((lane >> 2) & 1) * 3) ^ ((lane >> 1) & 4)
        field = (lane < 16).select(logical + 8, (lane < 24).select(lane - 16, lane))
        value = total[local_row, field]
        inverse_bits = llvm.call_intrinsic(
            T.i32, "llvm.amdgcn.readlane",
            [value.bitcast(fx.Int32).ir_value(), fx.Int32(24).ir_value()], [], [])
        inverse = fx.Int32(inverse_bits).bitcast(fx.Float32)
        scale_index = (lane < 16).select(fx.Int32(2),
                                       (lane < 20).select(fx.Int32(0), fx.Int32(1)))
        logit = (value * inverse) * scale[scale_index] + base[fx.min(field, fx.Int32(23))]
        sigmoid = _rcp(_exp(-logit) + fx.Float32(1.0))
        if (lane >= 16) & (lane < 20):
            fx.add_offset(fx.get_iter(next_pre), row * 4 + lane - 16).store(sigmoid + pre_eps)
        if (lane >= 20) & (lane < 24):
            fx.add_offset(fx.get_iter(post), row * 4 + lane - 20).store(sigmoid * multiplier)
        peak = fx.maxnumf(logit, logit.shuffle_xor(1, 32))
        peak = fx.maxnumf(peak, peak.shuffle_xor(2, 32))
        value = _exp(logit - peak)
        divisor = value + value.shuffle_xor(1, 32)
        divisor = divisor + divisor.shuffle_xor(2, 32)
        value = value * _rcp(divisor) + sink_eps
        divisor = value + value.shuffle_xor(7, 32)
        divisor = divisor + divisor.shuffle_xor(15, 32)
        value = value * _rcp(divisor + sink_eps)
        result = [value.ir_value()]
        for iteration, state in range(fx.Int32(1), fx.Int32(20), fx.Int32(1),
                                      init=result, unroll=1):
            value = fx.Float32(state[0])
            divisor = value + value.shuffle_xor(1, 32)
            divisor = divisor + divisor.shuffle_xor(2, 32)
            value = value * _rcp(divisor + sink_eps)
            divisor = value + value.shuffle_xor(7, 32)
            divisor = divisor + divisor.shuffle_xor(15, 32)
            value = value * _rcp(divisor + sink_eps)
            result = yield [value.ir_value()]
        if lane < 16:
            fx.add_offset(fx.get_iter(combination), row * 16 + logical).store(fx.Float32(result))

    @flyc.kernel(known_block_size=(THREADS, 1, 1))
    def mhc_hip_split3_gpu30(residual: fx.Pointer, sublayer: fx.Pointer, post_mix: fx.Pointer,
               comb_mix: fx.Pointer, pre_mix: fx.Pointer, fn_packed: fx.Pointer,
               tokens: fx.Int32, split_arg: fx.Int32, residual_out: fx.Pointer,
               post_out: fx.Pointer, comb_out: fx.Pointer, layer_input: fx.Pointer,
               next_pre: fx.Pointer, hc_scale: fx.Pointer, hc_base: fx.Pointer,
               norm_weight: fx.Pointer, partials: fx.Pointer, counters: fx.Pointer,
               hidden_arg: fx.Int32, rms_eps: fx.Float32, pre_eps: fx.Float32,
               sinkhorn_eps: fx.Float32, post_mult: fx.Float32, norm_eps: fx.Float32,
               sinkhorn_repeat: fx.Int32, tail_token0: fx.Int32,
               quant_out: fx.Pointer, quant_scale: fx.Pointer,
               scale_row_major: fx.Boolean, map_xcds: fx.Int32):
        packed_args = _pack_main_record((
            residual, sublayer, post_mix, comb_mix, pre_mix, fn_packed,
            tokens, split_arg, residual_out, post_out, comb_out, layer_input,
            next_pre, hc_scale, hc_base, norm_weight, partials, counters,
            hidden_arg, rms_eps, pre_eps, sinkhorn_eps, post_mult, norm_eps,
            sinkhorn_repeat, tail_token0, quant_out, quant_scale, scale_row_major.select(fx.Uint8(1), fx.Uint8(0)), map_xcds))
        residual_address = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("residual")).res)
        packed_address = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("fn_packed")).res)
        pre_address = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("pre_mix")).res)
        post_address = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("post_out")).res)
        comb_address = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("comb_out")).res)
        norm_address = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("layer_input")).res)
        next_address = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("next_pre")).res)
        scale_address = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("hc_scale")).res)
        base_address = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("hc_base")).res)
        weight_address = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("norm_weight")).res)
        partial_address = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("partials")).res)
        quant_address = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("quant_out")).res)
        qscale_address = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("quant_scale")).res)
        tokens = fx.Int32(packed_args.field("tokens"))
        rms_eps = fx.Float32(packed_args.field("rms_eps"))
        pre_eps = fx.Float32(packed_args.field("pre_eps"))
        sink_eps = fx.Float32(packed_args.field("sinkhorn_eps"))
        multiplier = fx.Float32(packed_args.field("post_mult"))
        norm_eps = fx.Float32(packed_args.field("norm_eps"))
        residual = _raw_view(residual_address, fx.BFloat16, (ROWS, 4, HIDDEN), (4 * HIDDEN, HIDDEN, 1))
        packed = _raw_view(packed_address, fx.BFloat16, (983040,), (1,))
        previous_pre = _raw_view(pre_address, fx.Float32, (ROWS, 4), (4, 1))
        post = _raw_view(post_address, fx.Float32, (ROWS, 4), (4, 1))
        combination = _raw_view(comb_address, fx.Float32, (ROWS, 4, 4), (16, 4, 1))
        output = _raw_view(norm_address, fx.BFloat16, (ROWS, HIDDEN), (HIDDEN, 1))
        next_pre = _raw_view(next_address, fx.Float32, (ROWS, 4), (4, 1))
        scale = _raw_view(scale_address, fx.Float32, (3,), (1,))
        base = _raw_view(base_address, fx.Float32, (24,), (1,))
        weight = _raw_view(weight_address, fx.BFloat16, (HIDDEN,), (1,))
        partials = _raw_view(partial_address, fx.Float32, (ROWS * SPLITS * 32,), (1,))
        quant = _raw_view(quant_address, fx.Float8E4M3FN, (ROWS, HIDDEN), (HIDDEN, 1))
        qscale = _raw_view(qscale_address, fx.Uint8, (ROWS, HIDDEN // 32), (HIDDEN // 32, 1))

        tid = fx.thread_idx.x
        lane = tid % 32
        wave = fx.Int32(fx.rocdl.wave_id())
        split = fx.Int32(fx.rocdl.cluster_workgroup_id_x())
        token0 = (fx.block_idx.x // SPLITS) * BM
        # Forty 128-column units are dealt 14,13,13 to the three splits.
        begin = split * 1664 + (split > 0).select(fx.Int32(128), fx.Int32(0))
        hp = (split == 0).select(fx.Int32(1792), fx.Int32(1664))
        nstage = hp // KC
        my_stages = (nstage - wave + WAVES - 1) // WAVES
        arow, acol = lane // 8, (lane % 8) * 8
        tok, kq = lane % 16, (lane // 16) * 8
        storage = fx.SharedAllocator().allocate(Staging)
        arena = storage.arena.peek().view(fx.make_layout(LDS_BYTES, 1))
        bf16 = fx.recast_iter(fx.BFloat16, fx.get_iter(arena))
        f32 = fx.recast_iter(fx.Float32, fx.get_iter(arena))
        total = fx.add_offset(f32, TOTAL_OFFSET // 4).view(fx.make_layout((BM, 32), (32, 1)))
        pre_values = [fx.add_offset(fx.get_iter(previous_pre), (token0 + arow + p * 4) * 4)
                      .load(T.vec(4, T.f32)) for p in range_constexpr(4)]
        initial = [fx.Vector.filled(8, 0.0, fx.Float32).ir_value(),
                   fx.Vector.filled(8, 0.0, fx.Float32).ir_value(),
                   fx.Vector.filled(4, 0.0, fx.Float32).ir_value(),
                   fx.Vector.filled(4, 0.0, fx.Float32).ir_value()]
        for iteration, state in range(fx.Int32(0), my_stages, fx.Int32(1), init=initial, unroll=1):
            acc0, acc1 = fx.Vector(state[0]), fx.Vector(state[1])
            sq_r, sq_x = fx.Vector(state[2]), fx.Vector(state[3])
            own_col = (wave + iteration * WAVES) * KC
            col0 = begin + own_col
            ring0 = wave * 4 * BM * 72
            next_r, next_x = [], []
            for p in range_constexpr(4):
                row = arow + p * 4
                originals = [fx.add_offset(fx.get_iter(residual),
                    ((token0 + row) * 4 + j) * HIDDEN + col0 + acol).load(T.vec(8, T.bf16))
                    for j in range_constexpr(4)]
                for j in range_constexpr(4):
                    fx.add_offset(bf16, ring0 + (j * BM + row) * 72 + acol).store(originals[j])
                raw_square, collapsed_square = sq_r[p], sq_x[p]
                collapsed_values = []
                for e in range_constexpr(8):
                    folded = fx.Float32(0.0)
                    for j in range_constexpr(4):
                        raw = originals[j][e].to(fx.Float32)
                        raw_square = fx.fma(raw, raw, raw_square)
                        folded = fx.fma(raw, pre_values[p][j], folded)
                    rounded = folded.to(fx.BFloat16, rounding_mode=fx.arith.RoundingMode.to_nearest_even)
                    collapsed_values.append(rounded)
                    raw = rounded.to(fx.Float32)
                    collapsed_square = fx.fma(raw, raw, collapsed_square)
                collapsed = fx.Vector.from_elements(collapsed_values, fx.BFloat16)
                fx.add_offset(bf16, RING_BF16 + row * XP + own_col + acol).store(collapsed)
                next_r.append(raw_square)
                next_x.append(collapsed_square)
            _join_wave()
            for c in range_constexpr(2):
                for j in range_constexpr(4):
                    activation = _fragment16(bf16, ring0 + (j * BM + tok) * 72 + c * 32 + kq, 16)
                    off = ((((col0 // 32 + c) * 4 + j) * 3) * 64 + lane) * 8
                    fa0 = _fragment16(fx.get_iter(packed), off, 256)
                    fa1 = _fragment16(fx.get_iter(packed), off + 512, 256)
                    fa2 = _fragment16(fx.get_iter(packed), off + 1024, 256)
                    acc0 = fx.Vector(rocdl.wmma_f32_16x16x32_bf16_(
                        T.vec(8, T.f32), fa0.ir_value(), activation.ir_value(), acc0.ir_value()))
                    acc0 = fx.Vector(rocdl.wmma_f32_16x16x32_bf16_(
                        T.vec(8, T.f32), fa1.ir_value(), activation.ir_value(), acc0.ir_value()))
                    acc1 = fx.Vector(rocdl.wmma_f32_16x16x32_bf16_(
                        T.vec(8, T.f32), fa2.ir_value(), activation.ir_value(), acc1.ir_value()))
            _join_wave()
            initial = yield [acc0.ir_value(), acc1.ir_value(),
                             fx.Vector.from_elements(next_r, fx.Float32).ir_value(),
                             fx.Vector.from_elements(next_x, fx.Float32).ir_value()]
        acc0, acc1 = fx.Vector(initial[0]), fx.Vector(initial[1])
        sq_r, sq_x = fx.Vector(initial[2]), fx.Vector(initial[3])
        for e in range_constexpr(8):
            fx.add_offset(f32, RED_OFFSET // 4 + (wave * BM + tok) * 32 + kq + e).store(acc0[e])
            tail = acc1[e] + acc1[e].shuffle_xor(16, 32)
            if lane < 16:
                fx.add_offset(f32, RED_OFFSET // 4 + (wave * BM + tok) * 32 + 16 + e).store(tail)
        for p in range_constexpr(4):
            raw, folded = sq_r[p], sq_x[p]
            for shift in range_constexpr(3):
                raw = raw + raw.shuffle_xor(1 << shift, 32)
                folded = folded + folded.shuffle_xor(1 << shift, 32)
            if lane % 8 == 0:
                address = RED_OFFSET // 4 + (wave * BM + arow + p * 4) * 32
                fx.add_offset(f32, address + 24).store(raw)
                fx.add_offset(f32, address + 25).store(folded)
        _join_wave()
        fx.gpu.barrier()
        for part in range_constexpr(2):
            linear = tid + part * THREADS
            local_row, field = linear // 32, linear % 32
            value = fx.Float32(0.0)
            if field < 26:
                for w in range_constexpr(WAVES):
                    value = value + fx.add_offset(f32,
                        RED_OFFSET // 4 + (w * BM + local_row) * 32 + field).load(T.f32)
            fx.add_offset(fx.get_iter(partials), (split * tokens + token0 + local_row) * 32 + field).store(value)
        _join_cluster()
        for part in range_constexpr(2):
            linear = tid + part * THREADS
            local_row, field = linear // 32, linear % 32
            value = fx.Float32(0.0)
            for s in range_constexpr(SPLITS):
                value = value + fx.add_offset(fx.get_iter(partials),
                    (s * tokens + token0 + local_row) * 32 + field).load(T.f32)
            if field == 24:
                value = fx.rsqrt(fx.fma(value, fx.Float32(1.0 / (4 * HIDDEN)), rms_eps))
            if field == 25:
                value = fx.rsqrt(fx.fma(value, fx.Float32(1.0 / HIDDEN), norm_eps))
            total[local_row, field] = value
        _join_wave()
        fx.gpu.barrier()
        gate_row = wave * SPLITS + split
        if gate_row < BM:
            gates(total, scale, base, post, combination, next_pre,
                  token0 + gate_row, gate_row, pre_eps, sink_eps, multiplier)

        # Native U4 normalization: one immutable weight vector per four rows.
        vecs = hp // 8
        first = (tid >= vecs).select(fx.Int32(1), fx.Int32(0))
        c0 = tid - first * vecs
        carry = [c0.ir_value(), first.ir_value()]
        for iteration, state in range(fx.Int32(0), fx.Int32(4), fx.Int32(1), init=carry, unroll=1):
            column, group = fx.Int32(state[0]), fx.Int32(state[1])
            if group < 4:
                weights = fx.add_offset(fx.get_iter(weight), begin + column * 8).load(T.vec(8, T.bf16)).to(fx.Float32)
                for u in range_constexpr(4):
                    local_row = group * 4 + u
                    offset = (token0 + local_row) * HIDDEN + begin + column * 8
                    x = fx.add_offset(bf16, RING_BF16 + local_row * XP + column * 8).load(T.vec(8, T.bf16)).to(fx.Float32)
                    normalized = (x * total[local_row, 25]) * weights
                    rounded = normalized.to(fx.BFloat16, rounding_mode=fx.arith.RoundingMode.to_nearest_even)
                    fx.add_offset(fx.get_iter(output), offset).store(rounded)
                    values = normalized if peak_from_fp32 else rounded.to(fx.Float32)
                    peak = fx.Float32(0.0)
                    for e in range_constexpr(8):
                        peak = fx.maxnumf(peak, fx.absf(values[e]))
                    peak = fx.maxnumf(peak, peak.shuffle_xor(1, 32))
                    peak = fx.maxnumf(peak, peak.shuffle_xor(2, 32))
                    bits = (fx.maxnumf(peak, fx.Float32(1e-10)) * fx.Float32(1.0 / 448.0)).bitcast(fx.Int32)
                    exponent = fx.min(fx.max((bits + 0x7FFFFF) >> 23, fx.Int32(1)), fx.Int32(254))
                    fx.add_offset(fx.get_iter(quant), offset).store(_packed_mxfp8(rounded, exponent))
                    if column % 4 == 0:
                        qscale[token0 + local_row, (begin + column * 8) // 32] = exponent.to(fx.Uint8)
            column = column + THREADS
            step = (column >= vecs).select(fx.Int32(1), fx.Int32(0))
            column, group = column - step * vecs, group + step
            step = (column >= vecs).select(fx.Int32(1), fx.Int32(0))
            column, group = column - step * vecs, group + step
            carry = yield [column.ir_value(), group.ir_value()]

    @flyc.jit
    def launch(residual: fx.Pointer, sublayer: fx.Pointer, post_mix: fx.Pointer,
               comb_mix: fx.Pointer, pre_mix: fx.Pointer, fn_packed: fx.Pointer,
               tokens: fx.Int32, split_arg: fx.Int32, residual_out: fx.Pointer,
               post_out: fx.Pointer, comb_out: fx.Pointer, layer_input: fx.Pointer,
               next_pre: fx.Pointer, hc_scale: fx.Pointer, hc_base: fx.Pointer,
               norm_weight: fx.Pointer, partials: fx.Pointer, counters: fx.Pointer,
               hidden_arg: fx.Int32, rms_eps: fx.Float32, pre_eps: fx.Float32,
               sinkhorn_eps: fx.Float32, post_mult: fx.Float32, norm_eps: fx.Float32,
               sinkhorn_repeat: fx.Int32, tail_token0: fx.Int32,
               quant_out: fx.Pointer, quant_scale: fx.Pointer,
               scale_row_major: fx.Uint8, map_xcds: fx.Int32, stream: fx.Stream):
        mhc_hip_split3_gpu30(
            residual, sublayer, post_mix, comb_mix, pre_mix, fn_packed,
            tokens, split_arg, residual_out, post_out, comb_out, layer_input,
            next_pre, hc_scale, hc_base, norm_weight, partials, counters,
            hidden_arg, rms_eps, pre_eps, sinkhorn_eps, post_mult, norm_eps,
            sinkhorn_repeat, tail_token0, quant_out, quant_scale, scale_row_major != fx.Uint8(0), map_xcds).launch(
            grid=(tokens // BM * SPLITS, 1, 1), block=(THREADS, 1, 1),
            cluster=(SPLITS, 1, 1), stream=stream)

    launch.expected_main_kernarg_bytes = 192
    launch.main_logical_fields = 30
    launch.explicit_kernel_arguments = 30
    launch.native_lds_bytes = LDS_BYTES
    launch.native_geometry = "tile16/block256/ragged3/cluster3/full-output"
    launch.compact_slot_words = BM * 32 * SPLITS
    launch.uses_native_counter_protocol = False
    launch.peak_from_fp32 = peak_from_fp32
    return launch


@cache
def build_main_full_packed192(device, width=HIDDEN, repeats=20,
                              quantize=True, has_post=False, identity_pre=False,
                              native_hip=True, max_clusters=1):
    """Full-caller adapter entry; only the two declared HIP split3 cases."""
    assert width == HIDDEN and repeats == 20 and quantize and not has_post
    assert native_hip and not identity_pre and max_clusters == 1
    return build_main_split3(device)
