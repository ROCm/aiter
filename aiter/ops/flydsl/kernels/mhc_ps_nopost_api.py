# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Full PS nopost mHC: explicit main ASM29 interface, FlyDSL TDM/WMMA math.

Four wave32, tile64, sixteen K-split workgroups and persistent tile scheduling.
The main global-token projection/SQC workspace and BF16-rounded norm are kept.
No native kernel is invoked and no assembly body is embedded.
"""
from functools import cache
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.rocdl import tdm_ops as tdm
from flydsl.expr.typing import T
from aiter.ops.flydsl.kernels.tensor_shim import buf_base_i64
from aiter.ops.flydsl.kernels.mhc_ps_nopost_api_ops import (
    PS_LDS_BYTES, RES_OFFSET_BF16, RES_STREAM_BF16, RES_ROW_BF16,
    TOTALS_BYTE_OFFSET, issue_actual_ps_fn, prepare_persistent_ps_residual,
    native_publication_join, _fragment16, load_native_ps_b_main,
    load_native_ps_b_tail,
    native_ps_tail_merge, native_ps_three_wmma, store_native_ps_projection,
    store_native_ps_reserved, load_published_ps_partial,
    store_ps_workspace_vector, store_ps_workspace_scalar,
    store_ps_layer_output,
)
HIDDEN = 5120
MAX_CAPTURED_ROWS = 3072
SPLITS = 16
TILE = 64
SPLIT_K = 320
FIELDS = 32

MAIN_FIELDS = ('residual', 'sublayer', 'post_mix', 'comb_mix', 'pre_mix', 'fn_packed', 'tokens', 'split_arg', 'residual_out', 'post_out', 'comb_out', 'layer_input', 'next_pre', 'hc_scale', 'hc_base', 'norm_weight', 'partials', 'counters', 'hidden_arg', 'rms_eps', 'pre_eps', 'sinkhorn_eps', 'post_mult', 'norm_eps', 'sinkhorn_repeat', 'tail_token0', 'quant_out', 'quant_scale', 'scale_row_major')

def _lds_only_workgroup_join():
    # fx.gpu.barrier() lowers to WG release/acquire over all memory and
    # waits for unrelated global output stores in the r111 ISA. These
    # three call sites protect only the residual/FN LDS arena. CDNA5 ISA
    # 5.6 retains the -1 join, while 5.7's DSCNT wait completes LDS reads
    # and writes. The TDM tensor_wait remains before consumption (10.11.1).
    # Compiler fences retain ordering; cluster workspace release/acquire
    # and its full workgroup join are deliberately unchanged.
    fx.memory_fence(syncscope='singlethread', ordering=fx.AtomicOrdering.AcqRel)
    fx.rocdl.s_wait_dscnt(0)
    fx.rocdl.s_barrier_signal(-1)
    fx.rocdl.s_barrier_wait(-1)
    fx.memory_fence(syncscope='singlethread', ordering=fx.AtomicOrdering.AcqRel)


def _rcp(value):
    return fx.Float32(fx.rocdl.rcp(T.f32, value.ir_value()))

def _exp(value):
    return fx.exp2(value * fx.Float32(1.4426950408889634))

def _sum16_projection(values):
    """Native 0x1088c--0x108d4: add8, add4, add2, final even/odd add."""
    first = [values[i] + values[i + 8] for i in range_constexpr(8)]
    second = [first[i] + first[i + 4] for i in range_constexpr(4)]
    return second[0] + second[2] + (second[1] + second[3])

def _sum8_sqc(values):
    """One native SQC half at 0x10ab4--0x10ad0."""
    first = [values[i] + values[i + 4] for i in range_constexpr(4)]
    return first[0] + first[2] + (first[1] + first[3])

def _sqc_offset(rows, token, split):
    """Native SQC layout: [4][T/64][16][16], wave/tile/split/lane16."""
    return token // 16 % 4 * (rows * 4) + token // 64 * 256 + split * 16 + token % 16

def _raw_view(pointer, element, shape, stride):
    """Construct a fixed local view without a tensor-descriptor kernel arg."""
    pointer_type = fx.PointerType.get(element.ir_type, address_space=fx.AddressSpace.Global, alignment=16)
    view = fx.make_view(fx.inttoptr(pointer_type, buf_base_i64(pointer)), fx.make_layout(shape, stride))
    return fx.Tensor(view)

def _buffer_view(pointer, element, shape, stride):
    # TDM retains raw VA views; workspace/epilogue use buffer descriptors.
    raw = _raw_view(pointer, element, shape, stride)
    return fx.Tensor(fx.rocdl.make_buffer_tensor(raw, max_size=True))

def _bf16_rne_pairs(values):
    # Ordinary arith.truncf on an explicit pair, followed immediately by
    # a word bitcast, exposes the packed BF16 result without raw assembly.
    # CDNA5 ISA 7.6 specifies RNE for the packed BF16 conversion.
    words = [fx.Vector.from_elements(
        [values[2 * pair], values[2 * pair + 1]], fx.Float32)
        .to(fx.BFloat16).bitcast(fx.Int32)[0]
        for pair in range_constexpr(values.shape[0] // 2)]
    return fx.Vector.from_elements(words, fx.Int32).bitcast(fx.BFloat16)

def _packed_mxfp8(values, exponent):
    # FlyDSL 0.5.5 has no scaled BF16 -> packed-eight E4M3 API. This one
    # intrinsic preserves CDNA5 ISA 15.14's E8M0 divisor and rounding rule;
    # it is a conversion primitive, not an assembly implementation.
    result = llvm.call_intrinsic(
        T.vec(2, T.i32), "llvm.amdgcn.cvt.scalef32.pk8.fp8.bf16",
        [values.to(fx.BFloat16).ir_value(),
         (exponent << 23).bitcast(fx.Float32).ir_value()], [], [])
    return fx.Vector(result).bitcast(fx.Float8E4M3FN)

@cache
def build_mhc_ps_nopost_api(device, width=HIDDEN, repeats=20, max_clusters=16, specialized_rows=0):
    assert width == HIDDEN and repeats == 20
    assert 1 <= max_clusters <= 16
    assert specialized_rows == 0 or (0 < specialized_rows <= MAX_CAPTURED_ROWS
                                     and specialized_rows % TILE == 0)

    @fx.struct
    class Staging:
        arena: fx.Array[fx.Uint8, PS_LDS_BYTES, 256]

    @flyc.jit
    def sinkhorn_fixed(value: fx.Float32, sink_eps: fx.Float32):
        # Preserve the admitted twenty-step arithmetic without a backedge.
        for iteration in range_constexpr(1, repeats):
            total = value + value.shuffle_xor(1, 32)
            total = total + total.shuffle_xor(2, 32)
            value = value * _rcp(total + sink_eps)
            total = value + value.shuffle_xor(7, 32)
            total = total + total.shuffle_xor(15, 32)
            value = value * _rcp(total + sink_eps)
        return value

    @flyc.jit
    def sinkhorn_runtime(value: fx.Float32, sink_eps: fx.Float32, repeat_arg: fx.Int32):
        result = [value.ir_value()]
        for iteration, state in range(fx.Int32(1), repeat_arg, fx.Int32(1), init=result, unroll=2):
            value = fx.Float32(state[0])
            total = value + value.shuffle_xor(1, 32)
            total = total + total.shuffle_xor(2, 32)
            value = value * _rcp(total + sink_eps)
            total = value + value.shuffle_xor(7, 32)
            total = total + total.shuffle_xor(15, 32)
            value = value * _rcp(total + sink_eps)
            result = (yield [value.ir_value()])
        return fx.Float32(result)

    @flyc.jit
    def gates(projection: fx.Float32, scale_value: fx.Float32, base_value: fx.Float32, post: fx.Tensor, combination: fx.Tensor, next_pre: fx.Tensor, row: fx.Int32, scratch_row: fx.Int32, scratch_rows: fx.Int32, rms_eps: fx.Float32, pre_eps: fx.Float32, sink_eps: fx.Float32, multiplier: fx.Float32, repeat_arg: fx.Int32):
        lane = fx.thread_idx.x % 32
        logical = lane ^ (lane >> 2 & 1) * 3 ^ lane >> 1 & 4
        value = projection
        square = fx.gpu.shuffle_idx(value, 24, 32)
        inverse = fx.rsqrt(square * fx.Float32(1.0 / (4 * width)) + rms_eps)
        logit = value * inverse * scale_value + base_value
        sigmoid = _rcp(_exp(-logit) + fx.Float32(1.0))
        peak = fx.maxnumf(logit, logit.shuffle_xor(1, 32))
        peak = fx.maxnumf(peak, peak.shuffle_xor(2, 32))
        value = _exp(logit - peak)
        total = value + value.shuffle_xor(1, 32)
        total = total + total.shuffle_xor(2, 32)
        value = value * _rcp(total) + sink_eps
        total = value + value.shuffle_xor(7, 32)
        total = total + total.shuffle_xor(15, 32)
        value = value * _rcp(total + sink_eps)
        # Row specialization is selected only after the normal public
        # wrapper has validated repeat==20. The generic builder keeps
        # the runtime argument contract and its ordered fallback.
        sinkhorn_result = value
        if const_expr(specialized_rows > 0):
            sinkhorn_result = sinkhorn_fixed(value, sink_eps)
        else:
            if repeat_arg == repeats:
                sinkhorn_result = sinkhorn_fixed(value, sink_eps)
            else:
                sinkhorn_result = sinkhorn_runtime(value, sink_eps, repeat_arg)
        # Match main: complete Sinkhorn before publishing pre/post gates.
        if (lane >= 16) & (lane < 20):
            fx.add_offset(fx.get_iter(next_pre), row * 4 + lane - 16).store(sigmoid + pre_eps)
        if (lane >= 20) & (lane < 24):
            fx.add_offset(fx.get_iter(post), row * 4 + lane - 20).store(sigmoid * multiplier)
        if lane < 16:
            fx.add_offset(fx.get_iter(combination), row * 16 + logical).store(sinkhorn_result)

    @flyc.kernel(known_block_size=(128, 1, 1))
    def mhc_ps_nopost_mxfp8_api(residual: fx.Pointer, sublayer: fx.Pointer, post_mix: fx.Pointer, comb_mix: fx.Pointer, pre_mix: fx.Pointer, fn_packed: fx.Pointer, tokens: fx.Int32, split_arg: fx.Int32, residual_out: fx.Pointer, post_out: fx.Pointer, comb_out: fx.Pointer, layer_input: fx.Pointer, next_pre: fx.Pointer, hc_scale: fx.Pointer, hc_base: fx.Pointer, norm_weight: fx.Pointer, partials: fx.Pointer, counters: fx.Pointer, hidden_arg: fx.Int32, rms_eps: fx.Float32, pre_eps: fx.Float32, sinkhorn_eps: fx.Float32, post_mult: fx.Float32, norm_eps: fx.Float32, sinkhorn_repeat: fx.Int32, tail_token0: fx.Int32, quant_out: fx.Pointer, quant_scale: fx.Pointer, scale_row_major: fx.Uint8):
        # CDNA5 ISA 5.7.2.1: allow back-to-back independent WMMA
        # issue while retaining the normal data-dependency checks.
        fx.rocdl.disable_xdl_arb_stall()
        rows = tokens
        # Normal dispatch binds this extent to residual.shape[0].
        # Keep the explicit tokens field and generic builder fallback.
        if const_expr(specialized_rows > 0):
            rows = fx.Int32(specialized_rows)
        sink_eps = sinkhorn_eps
        multiplier = post_mult
        residual = _raw_view(residual, fx.BFloat16, (MAX_CAPTURED_ROWS, 4, HIDDEN), (4 * HIDDEN, HIDDEN, 1))
        packed = _raw_view(fn_packed, fx.Int32, (491520,), (1,))
        tail_packed = _buffer_view(fn_packed, fx.Int32, (491520,), (1,))
        previous_pre = _buffer_view(pre_mix, fx.Float32, (MAX_CAPTURED_ROWS, 4), (4, 1))
        scale = _buffer_view(hc_scale, fx.Float32, (3,), (1,))
        base = _buffer_view(hc_base, fx.Float32, (24,), (1,))
        post = _buffer_view(post_out, fx.Float32, (MAX_CAPTURED_ROWS, 4), (4, 1))
        combination = _buffer_view(comb_out, fx.Float32, (MAX_CAPTURED_ROWS, 4, 4), (16, 4, 1))
        next_pre = _buffer_view(next_pre, fx.Float32, (MAX_CAPTURED_ROWS, 4), (4, 1))
        weight = _buffer_view(norm_weight, fx.Uint32, (HIDDEN // 2,), (1,))
        output = _buffer_view(layer_input, fx.Uint32, (MAX_CAPTURED_ROWS, HIDDEN // 2), (HIDDEN // 2, 1))
        quant = _buffer_view(quant_out, fx.Uint32, (MAX_CAPTURED_ROWS, HIDDEN // 4), (HIDDEN // 4, 1))
        scales = _buffer_view(quant_scale, fx.Uint8, (MAX_CAPTURED_ROWS, HIDDEN // 32), (HIDDEN // 32, 1))
        if const_expr(specialized_rows in (1024, 3072)):
            # A separate view avoids indexed-store SSA capture in the loop.
            # CDNA5 ISA 9.4.1 drops non-owner stores at the first invalid byte.
            if const_expr(specialized_rows == 1024):
                # A pair starts at an even scale byte in the same row.
                scale_view = _raw_view(quant_scale, fx.Uint16,
                    (MAX_CAPTURED_ROWS, HIDDEN // 64), (HIDDEN // 64, 1))
            else:
                scale_view = _raw_view(quant_scale, fx.Uint8,
                    (MAX_CAPTURED_ROWS, HIDDEN // 32), (HIDDEN // 32, 1))
            bounded_scales = fx.Tensor(fx.rocdl.make_buffer_tensor(scale_view,
                num_records_bytes=MAX_CAPTURED_ROWS * (HIDDEN // 32)))
        partials = _buffer_view(partials, fx.Float32, (SPLITS * MAX_CAPTURED_ROWS * 33,), (1,))
        scratch_rows = rows
        thread = fx.thread_idx.x
        lane = thread % 32
        # This coordinate is uniform in every verified wave32.
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, thread // 32))
        parity = wave & 1
        source_order = [parity, parity + 2, fx.Int32(1) - parity, fx.Int32(3) - parity]
        split = fx.Int32(fx.rocdl.cluster_workgroup_id_x())
        cluster_id = fx.block_idx.x // SPLITS
        local = wave * 16 + lane % 16
        half = lane // 16
        storage = fx.SharedAllocator().allocate(Staging)
        arena = storage.arena.peek().view(fx.make_layout(PS_LDS_BYTES, 1))
        bf16 = fx.recast_iter(fx.BFloat16, fx.get_iter(arena))
        f32 = fx.recast_iter(fx.Float32, fx.get_iter(arena))
        totals = fx.add_offset(f32, TOTALS_BYTE_OFFSET // 4).view(fx.make_layout((TILE, FIELDS), (FIELDS, 1)))
        issue_actual_ps_fn(packed, arena, split, wave)
        residual_atom, residual_local, residual_tiles = (
            prepare_persistent_ps_residual(residual, arena, split, wave))
        # Five contiguous phases cover four complete rows. The
        # column and phase row are invariant across persistent tiles.
        epilogue_columns = [(lane * 8 + phase * 32 * 8) % SPLIT_K
                            for phase in range_constexpr(5)]
        epilogue_row_offsets = [(lane * 8 + phase * 32 * 8) // SPLIT_K
                                for phase in range_constexpr(5)]
        norm_weight_cache = [fx.add_offset(fx.get_iter(weight),
            (split * SPLIT_K + epilogue_columns[phase]) // 2)
            .load(T.vec(4, T.i32)).bitcast(fx.BFloat16)
            for phase in range_constexpr(5)]
        # These readonly lane coefficients are identical in every tile.
        # Prefetch them before the residual/FN transfer completion;
        # retain only two F32 values across the persistent loop.
        coefficient_logical = lane ^ (lane >> 2 & 1) * 3 ^ lane >> 1 & 4
        coefficient_field = (lane < 16).select(coefficient_logical + 8,
            (lane < 24).select(lane - 16, lane))
        coefficient_index = (lane < 16).select(fx.Int32(2),
            (lane < 20).select(fx.Int32(0), fx.Int32(1)))
        gate_scale_value = scale[coefficient_index]
        gate_base_value = base[fx.min(coefficient_field, fx.Int32(23))]
        # Only the immutable third FN tile stays live across tokens.
        # Its 320 words/lane bound the cache below the two-principal
        # variant; residual and totals never overwrite this region.
        # Publish the first residual tile and immutable FN together.
        # Both transfers use disjoint LDS regions; the same wait/barrier
        # makes every source stream visible to all four wave32.
        initial_token0 = cluster_id * TILE
        fx.copy(residual_atom, residual_tiles[None, initial_token0 // TILE],
                residual_local[None, 0])
        # The immutable tail bypasses LDS. These global readonly loads do
        # not consume the principal or residual LDS written by pending TDM.
        if const_expr(specialized_rows == 1024):
            # A one-tile launch consumes each immutable FN fragment once.
            # Bound the readonly live cache; keep the initial transfer
            # and all original operand coordinates unchanged.
            initial_short_fn = [[load_native_ps_b_tail(
                tail_packed, split, source_order[g], lane, fragment)
                for g in range_constexpr(4)]
                for fragment in range_constexpr(3)]
            # Unused placeholders preserve the separate tracing scopes.
            fn_tail_cache = [[fx.Vector.filled(16, 0.0, fx.BFloat16)
                for g in range_constexpr(4)] for fragment in range_constexpr(10)]
        else:
            initial_short_fn = [[fx.Vector.filled(16, 0.0, fx.BFloat16)
                for g in range_constexpr(4)] for fragment in range_constexpr(3)]
            fn_tail_cache = [[load_native_ps_b_tail(tail_packed, split, source_order[g],
                lane, fragment) for g in range_constexpr(4)]
                for fragment in range_constexpr(10)]
        tdm.tensor_wait(0)
        if const_expr(specialized_rows > 0 and specialized_rows <= max_clusters * TILE):
            # One tile per workgroup keeps the original full-memory join.
            fx.gpu.barrier()
        else:
            _lds_only_workgroup_join()
        scratch_token0 = fx.Int32(0)
        # Each launched short-workload cluster owns one complete tile.
        # Expose that exact trip count without duplicating the body.
        if const_expr(0 < specialized_rows <= max_clusters * TILE):
            loop_stop = cluster_id * TILE + 1
        else:
            loop_stop = rows
        for token_index in range(cluster_id * TILE, loop_stop, fx.Int32(max_clusters * TILE), unroll=1):
            token0 = fx.Int32(token_index)
            scratch_token0 = token0
            # All admitted PS_ROWS are complete 64-token tiles.
            valid_rows = fx.Int32(TILE)
            safe_row = token0 + local
            pre_values = fx.add_offset(fx.get_iter(previous_pre), safe_row * 4).load(T.vec(4, T.f32))
            # The full-view descriptor is invariant. Advance only the
            # logical tile coordinate; every admitted row is in bounds.
            if token0 != initial_token0:
                # The preceding tile issued this transfer after its
                # final LDS read and before its register-only gates.
                tdm.tensor_wait(0)
                if const_expr(specialized_rows > 0 and specialized_rows <= max_clusters * TILE):
                    # One tile per workgroup keeps the original full-memory join.
                    fx.gpu.barrier()
                else:
                    _lds_only_workgroup_join()
            if const_expr(specialized_rows == 1024):
                # The dynamic token loop is a separate tracing scope.
                # Initialize its mutable queue from the outer values.
                short_fn_queue = initial_short_fn
            # Prefetch only one adjacent K fragment. Residual writes
            # use disjoint K addresses; the next inputs remain untouched.
            residual_lookahead = [_fragment16(bf16,
                RES_OFFSET_BF16 + source_order[g] * RES_STREAM_BF16
                + local * RES_ROW_BF16 + half * 8, 16)
                for g in range_constexpr(4)]
            c_main = fx.Vector.filled(8, 0.0, fx.Float32)
            c_tail = fx.Vector.filled(8, 0.0, fx.Float32)
            raw_square = fx.Float32(0.0)
            folded_square = fx.Float32(0.0)
            for k in range_constexpr(10):
                address = local * RES_ROW_BF16 + k * 32 + k // 2 * 8 + half * 8
                # Four independent source groups share no writes.
                # Stage their typed LDS fragments before computation
                # while preserving the original group order below.
                residual_fragments = residual_lookahead
                b_main_fragments = [load_native_ps_b_main(arena,
                    source_order[g], lane, k) for g in range_constexpr(4)]
                if const_expr(k < 9):
                    next_k = k + 1
                    residual_lookahead = [_fragment16(bf16,
                        RES_OFFSET_BF16 + source_order[g] * RES_STREAM_BF16
                        + local * RES_ROW_BF16 + next_k * 32
                        + next_k // 2 * 8 + half * 8, 16)
                        for g in range_constexpr(4)]
                if const_expr(specialized_rows == 1024):
                    short_fn_current = short_fn_queue[0]
                    if const_expr(k + 3 < 10):
                        # Issue the next readonly group before current
                        # WMMA/RMS work, preserving every full operand.
                        short_fn_next = [load_native_ps_b_tail(
                            tail_packed, split, source_order[g], lane, k + 3)
                            for g in range_constexpr(4)]
                    else:
                        # An unused register value adds no tail read.
                        short_fn_next = short_fn_current
                    short_fn_queue = [short_fn_queue[1], short_fn_queue[2], short_fn_next]
                folded = fx.Vector.filled(16, 0.0, fx.Float32)
                raw_stripes = fx.Vector.filled(4, 0.0, fx.Float32)
                for group in range_constexpr(4):
                    destination = source_order[group]
                    b_hi, b_lo = b_main_fragments[group]
                    if const_expr(specialized_rows == 1024):
                        b_tail = short_fn_current[group]
                    else:
                        b_tail = fn_tail_cache[k][group]
                    # Nopost inputs are already BF16. Select the LDS address,
                    # rather than loading four streams and selecting all 16
                    # converted elements separately for every group.
                    rounded = residual_fragments[group]
                    # Consume the three B fragments before materializing all
                    # F32 RMS/collapse temporaries to shorten their live range.
                    c_main, c_tail = native_ps_three_wmma(
                        rounded, b_hi, b_lo, b_tail, c_main, c_tail)
                    raw = [rounded[e].to(fx.Float32)
                           for e in range_constexpr(16)]
                    first, second = ((0, 1), (2, 3), (1, 0), (3, 2))[group]
                    coefficient = (parity == 0).select(pre_values[first], pre_values[second])
                    # Four independent native RMS chains. Keep explicit
                    # F32 vectors so raw RMS remains packed with SLP off.
                    rms_vectors = [fx.Vector.from_elements(
                        [raw[chunk * 4 + e] for e in range_constexpr(4)],
                        fx.Float32) for chunk in range_constexpr(4)]
                    if const_expr(group == 0):
                        raw_stripes = rms_vectors[0] * rms_vectors[0]
                        for chunk in range_constexpr(1, 4):
                            raw_stripes = fx.fma(rms_vectors[chunk], rms_vectors[chunk], raw_stripes)
                    else:
                        for chunk in range_constexpr(4):
                            raw_stripes = fx.fma(rms_vectors[chunk], rms_vectors[chunk], raw_stripes)
                    # Expose scalar BF16 extension at each FMA. Keep the
                    # original accumulation order and F32 accumulator.
                    folded = fx.Vector.from_elements([
                        fx.fma(rounded[e].to(fx.Float32), coefficient, folded[e])
                        for e in range_constexpr(16)], fx.Float32)
                raw_square = raw_square + (raw_stripes[0] + raw_stripes[1] + (raw_stripes[2] + raw_stripes[3]))
                collapsed = _bf16_rne_pairs(folded)
                collapse_f32 = [collapsed[e].to(fx.Float32)
                                for e in range_constexpr(16)]
                x_stripes = [fx.fma(collapse_f32[e], collapse_f32[e], fx.Float32(0.0)) for e in range_constexpr(4)]
                for e in range_constexpr(4, 16):
                    x_stripes[e % 4] = fx.fma(collapse_f32[e], collapse_f32[e], x_stripes[e % 4])
                folded_square = folded_square + (x_stripes[0] + x_stripes[1] + (x_stripes[2] + x_stripes[3]))
                for fragment in range_constexpr(2):
                    lds_offset = RES_OFFSET_BF16 + address + fragment * 16
                    fx.add_offset(bf16, lds_offset).store(collapsed.shuffle(collapsed, list(range(fragment * 8, fragment * 8 + 8))))
            raw_square = raw_square + raw_square.shuffle_xor(16, 32)
            folded_square = folded_square + folded_square.shuffle_xor(16, 32)
            c_tail = native_ps_tail_merge(c_tail)
            store_native_ps_projection(arena, c_main, c_tail, wave, lane)
            store_native_ps_reserved(arena, raw_square, folded_square, wave, lane)
            # Projection producers and consumers own the same wave's 16 rows.
            # Order their LDS writes/reads locally; native_publication_join
            # still synchronizes all workgroup waves before cluster signaling.
            fx.memory_fence(syncscope='wavefront', ordering=fx.AtomicOrdering.AcqRel)
            for segment in range_constexpr(4):
                linear = wave * 16 * FIELDS + lane * 4 + segment * 128
                row_local, column = (linear // FIELDS, linear % FIELDS)
                value = fx.add_offset(f32, TOTALS_BYTE_OFFSET // 4 + linear).load(T.vec(4, T.f32))
                store_ps_workspace_vector(partials, (split * scratch_rows + scratch_token0 + row_local) * FIELDS + column, value)
            if lane < 16:
                store_ps_workspace_scalar(partials, SPLITS * scratch_rows * FIELDS + _sqc_offset(scratch_rows, scratch_token0 + local, split), folded_square)
            native_publication_join()
            # The main workspace is published; norm/quant writes disjoint
            # outputs. Retain one reduced gate value across that work.
            gate_local = wave * 16 + split
            gate_logical = lane ^ (lane >> 2 & 1) * 3 ^ lane >> 1 & 4
            gate_field = (lane < 16).select(gate_logical + 8,
                (lane < 24).select(lane - 16, lane))
            gate_parts = [load_published_ps_partial(partials,
                (other * scratch_rows + scratch_token0 + gate_local) * FIELDS
                + gate_field) for other in range_constexpr(SPLITS)]
            gate_projection = _sum16_projection(gate_parts)
            sqc = [load_published_ps_partial(partials, SPLITS * scratch_rows * FIELDS + _sqc_offset(scratch_rows, scratch_token0 + local, half * 8 + other)) for other in range_constexpr(8)]
            square = _sum8_sqc(sqc)
            square = square + square.shuffle_xor(16, 32)
            inverse = fx.rsqrt(square * fx.Float32(1.0 / width) + norm_eps)
            # inverse belongs to wave*16 + lane%16. The epilogue
            # below stays within those sixteen rows, so a typed
            # wave shuffle replaces LDS exchange and its barrier.
            # This specialization admits hidden=5120: four chunks
            # of five phases. Expose the complete epilogue to
            # scheduling, as in the native main implementation.
            for chunk in range_constexpr(4):
                scale_results = []
                for phase in range_constexpr(5):
                    wave_row = chunk * 4 + epilogue_row_offsets[phase]
                    row_local, column = (wave * 16 + wave_row, epilogue_columns[phase])
                    offset = (token0 + row_local) * width + split * SPLIT_K + column
                    lds_offset = RES_OFFSET_BF16 + row_local * RES_ROW_BF16 + column + column // 64 * 8
                    folded = fx.add_offset(bf16, lds_offset).load(T.vec(8, T.bf16)).to(fx.Float32)
                    weights = norm_weight_cache[phase % 5].to(fx.Float32)
                    row_inverse = fx.gpu.shuffle_idx(inverse, wave_row, 32)
                    normalized = folded * row_inverse * weights
                    rounded = _bf16_rne_pairs(normalized)
                    store_ps_layer_output(output, offset // 2, rounded.bitcast(fx.Uint32))
                    # Main Mxfp8Out::exponent rounds the unrounded maximum
                    # once. Nonnegative BF16 RNE is monotone (CDNA5 ISA
                    # 7.6), preserving the maximum of rounded magnitudes.
                    # maxnumf and the final floor retain all-NaN behavior.
                    if const_expr(specialized_rows == 1024):
                        # BF16 RNE preserves the nonnegative maximum. Typed
                        # packed maxnumf keeps the native numeric-over-NaN rule.
                        magnitudes = fx.absf(rounded)
                        # Independent pair reductions shorten the dependency
                        # tree without changing numeric-over-NaN selection.
                        peak_pairs = [fx.Vector.from_elements(
                            [magnitudes[pair * 2], magnitudes[pair * 2 + 1]],
                            fx.BFloat16) for pair in range_constexpr(4)]
                        peak_pair = fx.maxnumf(
                            fx.maxnumf(peak_pairs[0], peak_pairs[1]),
                            fx.maxnumf(peak_pairs[2], peak_pairs[3]))
                        rounded_peak = fx.maxnumf(peak_pair[0], peak_pair[1])
                        peak_bits = rounded_peak.bitcast(fx.Uint16).to(fx.Int32)
                        peak_bits = (peak_bits <= fx.Int32(0x7f80)).select(peak_bits, fx.Int32(0))
                        peak_bits = fx.max(peak_bits, peak_bits.shuffle_xor(1, 32))
                        peak_bits = fx.max(peak_bits, peak_bits.shuffle_xor(2, 32))
                        # The carry expression is equivalent to main's F32
                        # amax/448 exponent, including floor 85 and infinity.
                        finite_exponent = ((peak_bits + fx.Int32(31)) >> 7) - fx.Int32(8)
                        exponent = (peak_bits == fx.Int32(0x7f80)).select(
                            fx.Int32(254), fx.max(finite_exponent, fx.Int32(85)))
                    else:
                        magnitudes = [fx.absf(normalized[e]) for e in range_constexpr(8)]
                        peak0 = fx.maxnumf(fx.maxnumf(magnitudes[0], magnitudes[1]), magnitudes[2])
                        peak1 = fx.maxnumf(fx.maxnumf(magnitudes[3], magnitudes[4]), magnitudes[5])
                        peak2 = fx.maxnumf(magnitudes[6], magnitudes[7])
                        peak = fx.maxnumf(fx.maxnumf(peak0, peak1), peak2)
                        peak = peak.to(fx.BFloat16).to(fx.Float32)
                        peak = fx.maxnumf(peak, peak.shuffle_xor(1, 32))
                        peak = fx.maxnumf(peak, peak.shuffle_xor(2, 32))
                        peak = fx.maxnumf(peak, fx.Float32(1e-10))
                        bits = (peak * fx.Float32(1.0 / 448.0)).bitcast(fx.Int32)
                        exponent = fx.min(fx.max(bits + 8388607 >> 23, fx.Int32(1)), fx.Int32(254))
                    fx.add_offset(fx.get_iter(quant), offset // 4).store(_packed_mxfp8(rounded, exponent).bitcast(fx.Uint32))
                    scale_results.append((row_local, column, exponent))
                if const_expr(specialized_rows in (1024, 3072)):
                    # Publish scales after each complete quant chunk, as main.
                    for phase in range_constexpr(5):
                        scale_row, scale_column, scale_exponent = scale_results[phase]
                        scale_offset = (token0 + scale_row) * (HIDDEN // 32) + (split * SPLIT_K + scale_column) // 32
                        if const_expr(specialized_rows == 1024):
                            # Reconverged owner lane l gathers lane l+4; each
                            # bounded two-byte payload preserves both scales.
                            scale_pair = scale_exponent | (scale_exponent.shuffle_xor(4, 32) << 8)
                            scale_offset = (thread % 8 == 0).select(scale_offset // 2,
                                fx.Int32(MAX_CAPTURED_ROWS * (HIDDEN // 64)))
                            fx.add_offset(fx.get_iter(bounded_scales), scale_offset).store(scale_pair.to(fx.Uint16))
                        else:
                            scale_offset = (thread % 4 == 0).select(scale_offset,
                                fx.Int32(MAX_CAPTURED_ROWS * (HIDDEN // 32)))
                            fx.add_offset(fx.get_iter(bounded_scales), scale_offset).store(scale_exponent.to(fx.Uint8))
                else:
                    if thread % 4 == 0:
                        for phase in range_constexpr(5):
                            scale_row, scale_column, scale_exponent = scale_results[phase]
                            scales[token0 + scale_row, (split * SPLIT_K + scale_column) // 32] = scale_exponent.to(fx.Uint8)
                if const_expr(specialized_rows in (1024, 3072)):
                    # LLVM sched.barrier(mask=0) prevents instruction motion
                    # across this chunk. R163 N1024 uses 749 VGPR vs R131's
                    # 630, without spill. Keep the full five-scale group live
                    # only until publication; this hint adds no hardware wait.
                    fx.rocdl.sched_barrier(0)
            # Every wave has completed norm/quant's residual LDS reads.
            # Join before any TDM can reuse that same arena (CDNA5
            # ISA 10.11.1). Gates use registers and disjoint outputs.
            if token0 + max_clusters * TILE < rows:
                if const_expr(specialized_rows > 0 and specialized_rows <= max_clusters * TILE):
                    # One tile per workgroup keeps the original full-memory join.
                    fx.gpu.barrier()
                else:
                    _lds_only_workgroup_join()
                fx.copy(residual_atom,
                        residual_tiles[None, token0 // TILE + max_clusters],
                        residual_local[None, 0])
            # Overlap the next transfer with current register-only
            # gates; next iteration still waits before reading LDS.
            gates(gate_projection, gate_scale_value, gate_base_value, post, combination, next_pre, token0 + gate_local, scratch_token0 + gate_local, scratch_rows, rms_eps, pre_eps, sink_eps, multiplier, sinkhorn_repeat)

    @flyc.jit
    def launch(residual: fx.Pointer, sublayer: fx.Pointer, post_mix: fx.Pointer, comb_mix: fx.Pointer, pre_mix: fx.Pointer, fn_packed: fx.Pointer, tokens: fx.Int32, split_arg: fx.Int32, residual_out: fx.Pointer, post_out: fx.Pointer, comb_out: fx.Pointer, layer_input: fx.Pointer, next_pre: fx.Pointer, hc_scale: fx.Pointer, hc_base: fx.Pointer, norm_weight: fx.Pointer, partials: fx.Pointer, counters: fx.Pointer, hidden_arg: fx.Int32, rms_eps: fx.Float32, pre_eps: fx.Float32, sinkhorn_eps: fx.Float32, post_mult: fx.Float32, norm_eps: fx.Float32, sinkhorn_repeat: fx.Int32, tail_token0: fx.Int32, quant_out: fx.Pointer, quant_scale: fx.Pointer, scale_row_major: fx.Uint8, stream: fx.Stream):
        clusters = fx.min((tokens + TILE - 1) // TILE, fx.Int32(max_clusters))
        # Main descriptor uses flush-input/output denorm mode for both
        # FP32 and FP16/64 (CDNA5 ISA 7.2.4). The typed LLVM
        # denormal_fpenv selects that same preserve-sign behavior
        # without unsafe reassociation or code-object changes.
        mhc_ps_nopost_mxfp8_api(residual, sublayer, post_mix, comb_mix, pre_mix, fn_packed, tokens, split_arg, residual_out, post_out, comb_out, layer_input, next_pre, hc_scale, hc_base, norm_weight, partials, counters, hidden_arg, rms_eps, pre_eps, sinkhorn_eps, post_mult, norm_eps, sinkhorn_repeat, tail_token0, quant_out, quant_scale, scale_row_major, value_attrs={"llvm.denormal_fpenv": ir.Attribute.parse("#llvm.denormal_fpenv<default_output_mode = preservesign, default_input_mode = preservesign, float_output_mode = preservesign, float_input_mode = preservesign>")}).launch(grid=(clusters * SPLITS, 1, 1), block=(128, 1, 1), cluster=(SPLITS, 1, 1), stream=stream)
    launch.explicit_kernel_arguments = 29
    launch.expected_main_kernarg_bytes = 192
    launch.max_clusters = max_clusters
    # Preserve scalar BF16-extension/FMA instruction selection. Explicit
    # vector operations for WMMA, loads, stores and quant remain intact.
    return flyc.compile[{"llvm_options": {"vectorize-slp": False,
        "amdgpu-sched-strategy": "max-ilp"}}](launch)
