# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete fused baseline for the captured main ASM and HIP interfaces.

The mathematical body is derived from the GPU-correct weight5 PS port. This
revision reuses bounded compact scratch slots and selects raw/rounded RMS by
the actual native family. It has not yet been compiled or GPU-validated.
Internal tile64 scheduling is independent of main's PS/NS/HIP scheduling.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.compiler.protocol import extract_to_ir_values
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.rocdl import tdm_ops as tdm
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels._rank1_fullscope_primitives import (
    PS_LDS_BYTES,
    _memory_join,
    _wave_offset,
    issue_actual_ps_fn,
    issue_actual_ps_residual,
    native_option2_setup,
    native_publication_join,
)
from aiter.ops.flydsl.kernels._rank1_fullscope_projection import (
    _fragment16,
    _place,
    _wait_lds,
    load_native_ps_ab,
    native_ps_tail_merge,
    native_ps_three_wmma,
    store_native_ps_projection,
    store_native_ps_reserved,
)
from aiter.ops.flydsl.kernels.mhc_pre_decode import _packed_mxfp8
from aiter.ops.flydsl.kernels.tensor_shim import buf_base_i64


HIDDEN = 5120
SPLITS = 16
TILE = 64
SPLIT_K = 320
FIELDS = 32
TOTALS_BYTE_OFFSET = 0x32C00


def _rcp(value):
    return fx.Float32(llvm.call_intrinsic(
        T.f32, "llvm.amdgcn.rcp.f32", [value.ir_value()], [], []))


def _exp(value):
    # Native 0x3fb8aa3b is the FP32 log2(e) multiplier before v_exp_f32.
    return fx.exp2(value * fx.Float32(1.4426950408889634))


def _coefficient(values, source):
    value = values[0]
    for other in range_constexpr(1, 4):
        value = (source == other).select(values[other], value)
    return value


def _source_vector(values, source):
    elements = []
    for e in range_constexpr(16):
        value = values[0][e]
        for other in range_constexpr(1, 4):
            value = (source == other).select(values[other][e], value)
        elements.append(value)
    return fx.Vector.from_elements(elements, fx.Float32)


def _sum16_projection(values):
    """Native 0x1088c--0x108d4: add8, add4, add2, final even/odd add."""
    first = [values[i] + values[i + 8] for i in range_constexpr(8)]
    second = [first[i] + first[i + 4] for i in range_constexpr(4)]
    return (second[0] + second[2]) + (second[1] + second[3])


def _sum8_sqc(values):
    """One native SQC half at 0x10ab4--0x10ad0."""
    first = [values[i] + values[i + 4] for i in range_constexpr(4)]
    return (first[0] + first[2]) + (first[1] + first[3])


def _sum16_sqc(values):
    # The native permlanex16 joins independently reduced eight-split halves.
    return _sum8_sqc(values[:8]) + _sum8_sqc(values[8:])


def _raw_view(pointer, element, shape, stride):
    """Construct a fixed local view without a tensor-descriptor kernel arg."""
    pointer_type = fx.PointerType.get(
        element.ir_type, address_space=fx.AddressSpace.Global,
        alignment=max(element.width // 8, 1),
    )
    view = fx.make_view(fx.inttoptr(pointer_type, buf_base_i64(pointer)),
                        fx.make_layout(shape, stride))
    return fx.Tensor(view)


MAX_CAPTURED_ROWS = 16384


MAIN_FIELDS = ('residual', 'sublayer', 'post_mix', 'comb_mix', 'pre_mix', 'fn_packed', 'tokens', 'split_arg', 'residual_out', 'post_out', 'comb_out', 'layer_input', 'next_pre', 'hc_scale', 'hc_base', 'norm_weight', 'partials', 'counters', 'hidden_arg', 'rms_eps', 'pre_eps', 'sinkhorn_eps', 'post_mult', 'norm_eps', 'sinkhorn_repeat', 'tail_token0', 'quant_out', 'quant_scale', 'scale_row_major')
MAIN_FIELD_KINDS = ('pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'int32_t', 'int32_t', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'int32_t', 'float', 'float', 'float', 'float', 'float', 'int32_t', 'int32_t', 'pointer', 'pointer', 'uint8_t')


def _main_field_types():
    types = {
        "pointer": ir.Type.parse("!llvm.ptr<1>"),
        "int32_t": ir.IntegerType.get_signless(32),
        "float": ir.F32Type.get(),
        "uint8_t": ir.IntegerType.get_signless(8),
    }
    return [types[kind] for kind in MAIN_FIELD_KINDS]


def _main_record_type(hip=False):
    # The record is naturally aligned, not an explicitly packed LLVM struct.
    # Its final i8 stays one byte; the record's pointer alignment creates tail
    # padding without another logical or explicit dummy field.
    types = _main_field_types() + ([ir.IntegerType.get_signless(32)] if hip else [])
    return ir.Type.parse("!llvm.struct<(" + ", ".join(map(str, types)) + ")>")


class PackedMainMhc:
    """One native-layout record at the device launch boundary."""

    def __init__(self, value):
        self.value = value

    def __get_ir_types__(self):
        return [self.value.type]

    def __extract_to_ir_values__(self):
        return [self.value]

    @classmethod
    def __construct_from_ir_values__(cls, values, exemplar=None):
        if len(values) != 1:
            raise ValueError("Expected the one main MHC record")
        return cls(values[0])

    def __c_abi_spec__(self):
        raise TypeError("Device-only record: construct in the traced host launcher")

    def __cache_signature__(self):
        return (type(self), str(self.value.type))

    def field(self, name):
        position = 29 if name == "map_xcds" else MAIN_FIELDS.index(name)
        types = _main_field_types() + [ir.IntegerType.get_signless(32)]
        return llvm.ExtractValueOp(types[position], self.value, [position]).res


def _pack_main_record(values):
    if len(values) not in (29, 30):
        raise ValueError("Expected main ASM29 or HIP30 logical fields")
    hip = len(values) == 30
    kinds = MAIN_FIELD_KINDS + (("int32_t",) if hip else ())
    types = _main_field_types() + ([ir.IntegerType.get_signless(32)] if hip else [])
    value = llvm.UndefOp(_main_record_type(hip)).res
    for position, (kind, field) in enumerate(zip(kinds, values)):
        if kind == "pointer":
            address = extract_to_ir_values(fx.Int64(fx.ptrtoint(field)))[0]
            raw = llvm.IntToPtrOp(types[position], address).res
        else:
            raw = extract_to_ir_values(field)[0]
        value = llvm.InsertValueOp(value, raw, [position]).res
    return PackedMainMhc(value)


@cache
def build_main_full_packed192(device, width=HIDDEN, repeats=20,
                              quantize=False, has_post=True, identity_pre=False,
                              native_hip=False, max_clusters=16):
    """One full fused kernel, with the selected native 29/30-field ABI."""
    assert width == HIDDEN and repeats == 20 and not identity_pre
    assert 1 <= max_clusters <= 16

    @fx.struct
    class Staging:
        arena: fx.Array[fx.Uint8, PS_LDS_BYTES, 256]

    @flyc.jit
    def gates(partials: fx.Tensor, scale: fx.Tensor, base: fx.Tensor,
              post: fx.Tensor, combination: fx.Tensor, next_pre: fx.Tensor,
              row: fx.Int32, scratch_row: fx.Int32, scratch_rows: fx.Int32, rms_eps: fx.Float32,
              pre_eps: fx.Float32, sink_eps: fx.Float32, multiplier: fx.Float32):
        lane = fx.thread_idx.x % 32
        # Native 0x43e0--0x441c maps first16 lanes to matrix fields8..23.
        logical = lane ^ (((lane >> 2) & 1) * 3) ^ ((lane >> 1) & 4)
        field = (lane < 16).select(logical + 8, (lane < 24).select(lane - 16, lane))
        parts = [fx.add_offset(fx.get_iter(partials),
                               (other * scratch_rows + scratch_row) * FIELDS + field).load(T.f32)
                 for other in range_constexpr(SPLITS)]
        value = _sum16_projection(parts)
        # The complete wave is active for this wave-uniform row. Lane24 owns
        # field24; native readlane copies its sum to the scalar RMS path.
        square_bits = llvm.call_intrinsic(
            T.i32, "llvm.amdgcn.readlane",
            [value.bitcast(fx.Int32).ir_value(), fx.Int32(24).ir_value()], [], [])
        square = fx.Int32(square_bits).bitcast(fx.Float32)
        inverse = fx.rsqrt(square * fx.Float32(1.0 / (4 * width)) + rms_eps)
        scale_index = (lane < 16).select(fx.Int32(2),
                                        (lane < 20).select(fx.Int32(0), fx.Int32(1)))
        # Preserve native MUL, MUL, ADD. Reserved lanes never read base OOB.
        logit = (value * inverse) * scale[scale_index] + base[fx.min(field, fx.Int32(23))]
        sigmoid = _rcp(_exp(-logit) + fx.Float32(1.0))
        if (lane >= 16) & (lane < 20):
            fx.add_offset(fx.get_iter(next_pre), row * 4 + lane - 16).store(sigmoid + pre_eps)
        if (lane >= 20) & (lane < 24):
            fx.add_offset(fx.get_iter(post), row * 4 + lane - 20).store(sigmoid * multiplier)
        peak = fx.maxnumf(logit, logit.shuffle_xor(1, 32))
        peak = fx.maxnumf(peak, peak.shuffle_xor(2, 32))
        value = _exp(logit - peak)
        total = value + value.shuffle_xor(1, 32)
        total = total + total.shuffle_xor(2, 32)
        value = value * _rcp(total) + sink_eps
        total = value + value.shuffle_xor(7, 32)
        total = total + total.shuffle_xor(15, 32)
        value = value * _rcp(total + sink_eps)
        result = [value.ir_value()]
        for iteration, state in range(fx.Int32(1), fx.Int32(repeats), fx.Int32(1),
                                      init=result, unroll=1):
            value = fx.Float32(state[0])
            total = value + value.shuffle_xor(1, 32)
            total = total + total.shuffle_xor(2, 32)
            value = value * _rcp(total + sink_eps)
            total = value + value.shuffle_xor(7, 32)
            total = total + total.shuffle_xor(15, 32)
            value = value * _rcp(total + sink_eps)
            result = yield [value.ir_value()]
        if lane < 16:
            fx.add_offset(fx.get_iter(combination), row * 16 + logical).store(fx.Float32(result))

    @flyc.kernel(known_block_size=(128, 1, 1))
    def mhc_full_main_packed192(packed_args: PackedMainMhc):
        residual = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("residual")).res)
        sublayer = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("sublayer")).res)
        post_mix = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("post_mix")).res)
        comb_mix = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("comb_mix")).res)
        pre_mix = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("pre_mix")).res)
        fn_packed = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("fn_packed")).res)
        tokens = fx.Int32(packed_args.field("tokens"))
        split_arg = fx.Int32(packed_args.field("split_arg"))
        residual_out = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("residual_out")).res)
        post_out = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("post_out")).res)
        comb_out = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("comb_out")).res)
        layer_input = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("layer_input")).res)
        next_pre = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("next_pre")).res)
        hc_scale = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("hc_scale")).res)
        hc_base = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("hc_base")).res)
        norm_weight = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("norm_weight")).res)
        partials = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("partials")).res)
        counters = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("counters")).res)
        hidden_arg = fx.Int32(packed_args.field("hidden_arg"))
        rms_eps = fx.Float32(packed_args.field("rms_eps"))
        pre_eps = fx.Float32(packed_args.field("pre_eps"))
        sinkhorn_eps = fx.Float32(packed_args.field("sinkhorn_eps"))
        post_mult = fx.Float32(packed_args.field("post_mult"))
        norm_eps = fx.Float32(packed_args.field("norm_eps"))
        sinkhorn_repeat = fx.Int32(packed_args.field("sinkhorn_repeat"))
        tail_token0 = fx.Int32(packed_args.field("tail_token0"))
        quant_out = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("quant_out")).res)
        quant_scale = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("quant_scale")).res)
        scale_row_major = fx.Uint8(packed_args.field("scale_row_major"))
        rows = tokens
        sink_eps = sinkhorn_eps
        multiplier = post_mult
        # Fixed local layouts cover the observed rows. Every payload access is
        # still guarded by the original runtime tokens/tail control flow.
        residual = _raw_view(residual, fx.BFloat16,
                             (MAX_CAPTURED_ROWS, 4, HIDDEN), (4 * HIDDEN, HIDDEN, 1))
        packed = _raw_view(fn_packed, fx.Int32, (491520,), (1,))
        previous_pre = _raw_view(pre_mix, fx.Float32, (MAX_CAPTURED_ROWS, 4), (4, 1))
        hidden = _raw_view(sublayer, fx.BFloat16, (MAX_CAPTURED_ROWS, HIDDEN), (HIDDEN, 1))
        previous_post = _raw_view(post_mix, fx.Float32, (MAX_CAPTURED_ROWS, 4), (4, 1))
        previous_comb = _raw_view(comb_mix, fx.Float32, (MAX_CAPTURED_ROWS, 4, 4), (16, 4, 1))
        residual_out = _raw_view(residual_out, fx.BFloat16,
                                 (MAX_CAPTURED_ROWS, 4, HIDDEN), (4 * HIDDEN, HIDDEN, 1))
        scale = _raw_view(hc_scale, fx.Float32, (3,), (1,))
        base = _raw_view(hc_base, fx.Float32, (24,), (1,))
        post = _raw_view(post_out, fx.Float32, (MAX_CAPTURED_ROWS, 4), (4, 1))
        combination = _raw_view(comb_out, fx.Float32, (MAX_CAPTURED_ROWS, 4, 4), (16, 4, 1))
        next_pre = _raw_view(next_pre, fx.Float32, (MAX_CAPTURED_ROWS, 4), (4, 1))
        weight = _raw_view(norm_weight, fx.BFloat16, (HIDDEN,), (1,))
        output = _raw_view(layer_input, fx.BFloat16, (MAX_CAPTURED_ROWS, HIDDEN), (HIDDEN, 1))
        quant = _raw_view(quant_out, fx.Float8E4M3FN, (MAX_CAPTURED_ROWS, HIDDEN), (HIDDEN, 1))
        scales = _raw_view(quant_scale, fx.Uint8, (MAX_CAPTURED_ROWS, HIDDEN // 32), (HIDDEN // 32, 1))
        partials = _raw_view(partials + (fx.block_idx.x // SPLITS) * (SPLITS * TILE * 33 * 4),
                             fx.Float32, (SPLITS * TILE * 33,), (1,))
        scratch_rows = fx.Int32(TILE)
        thread = fx.thread_idx.x
        lane = thread % 32
        wave = fx.Int32(fx.rocdl.wave_id())
        parity = wave & 1
        if const_expr(native_hip):
            source_order = [fx.Int32(i) for i in range_constexpr(4)]
        else:
            source_order = [parity, parity + 2, fx.Int32(1) - parity, fx.Int32(3) - parity]
        split = fx.Int32(fx.rocdl.cluster_workgroup_id_x())
        cluster_id = fx.block_idx.x // SPLITS
        local = wave * 16 + lane % 16
        half = lane // 16
        storage = fx.SharedAllocator().allocate(Staging)
        arena = storage.arena.peek().view(fx.make_layout(PS_LDS_BYTES, 1))
        bf16 = fx.recast_iter(fx.BFloat16, fx.get_iter(arena))
        f32 = fx.recast_iter(fx.Float32, fx.get_iter(arena))
        totals = fx.add_offset(f32, TOTALS_BYTE_OFFSET // 4).view(
            fx.make_layout((TILE, FIELDS), (FIELDS, 1)))
        native_option2_setup()
        issue_actual_ps_fn(packed, arena, split, wave)

        # Native PS preloads immutable BF16 weights before persistent tiles.
        # Twenty normalization segments repeat five vector addresses.
        norm_weight_cache = [
            fx.add_offset(
                fx.get_iter(weight),
                split * SPLIT_K + (thread * 8 + phase * 128 * 8) % SPLIT_K,
            ).load(T.vec(8, T.bf16))
            for phase in range_constexpr(5)
        ]

        # Each cluster owns 16*64*33 FP32 words. Its tile is fully
        # published and consumed before the final cluster join reuses it.
        scratch_token0 = fx.Int32(0)
        for token_index in range(cluster_id * TILE, rows, fx.Int32(max_clusters * TILE), unroll=1):
            token0 = fx.Int32(token_index)
            valid_rows = fx.min(rows - token0, fx.Int32(TILE))
            # Clamp only coefficient/global-hidden reads for invalid tail rows.
            # The final stores still use the actual local row and validity.
            safe_row = token0 + fx.min(local, valid_rows - 1)
            if const_expr(identity_pre):
                pre_values = fx.Vector.filled(4, 1.0, fx.Float32)
            else:
                pre_values = fx.add_offset(fx.get_iter(previous_pre), safe_row * 4).load(T.vec(4, T.f32))
            if const_expr(has_post):
                post_values = fx.add_offset(fx.get_iter(previous_post), safe_row * 4).load(T.vec(4, T.f32))
                comb_values = [fx.add_offset(fx.get_iter(previous_comb), safe_row * 16 + source * 4)
                               .load(T.vec(4, T.f32)) for source in range_constexpr(4)]
            issue_actual_ps_residual(residual, arena, split, wave, token0, valid_rows)
            tdm.tensor_wait(0)
            _memory_join()
            fx.gpu.barrier()

            state_out = [fx.Vector.filled(8, 0.0, fx.Float32).ir_value(),
                         fx.Vector.filled(8, 0.0, fx.Float32).ir_value(),
                         fx.Float32(0.0).ir_value(), fx.Float32(0.0).ir_value()]
            for k_index, state in range(fx.Int32(0), fx.Int32(10), fx.Int32(1),
                                  init=state_out, unroll=1):
                k = fx.Int32(k_index)
                c_main = _place(fx.Vector(state[0]), 456)
                c_tail = _place(fx.Vector(state[1]), 464)
                raw_square, folded_square = fx.Float32(state[2]), fx.Float32(state[3])
                address = local * 328 + k * 32 + half * 8
                originals = [_fragment16(bf16, _wave_offset(fx.Int32(source), (0x1E000, 0x39500, 0x28500, 0x43A00)) // 2
                                         + address, 16).to(fx.Float32)
                             for source in range_constexpr(4)]
                if const_expr(has_post):
                    hidden_values = _fragment16(fx.get_iter(hidden),
                                                safe_row * width + split * SPLIT_K + k * 32 + half * 8,
                                                16).to(fx.Float32)
                folded = fx.Vector.filled(16, 0.0, fx.Float32)
                raw_stripes = [fx.Float32(0.0) for _ in range_constexpr(4)]
                for group in range_constexpr(4):
                    destination = source_order[group]
                    if const_expr(has_post):
                        raw = fx.fma(hidden_values, fx.Vector.filled(16, _coefficient(post_values, destination), fx.Float32),
                                     fx.Vector.filled(16, 0.0, fx.Float32))
                        for source in range_constexpr(4):
                            raw = fx.fma(originals[source],
                                         fx.Vector.filled(16, _coefficient(comb_values[source], destination), fx.Float32), raw)
                    else:
                        raw = _source_vector(originals, destination)
                    rounded = raw.to(fx.BFloat16, rounding_mode=fx.arith.RoundingMode.to_nearest_even)
                    if const_expr(native_hip):
                        # HIP accumulates squared BF16-rounded updated residuals.
                        rms_values = rounded.to(fx.Float32)
                    else:
                        # Native ASM/cs2 accumulates unrounded post squares.
                        rms_values = raw
                    if const_expr(group == 0):
                        raw_stripes = [rms_values[e] * rms_values[e] for e in range_constexpr(4)]
                        for e in range_constexpr(4, 16):
                            raw_stripes[e % 4] = fx.fma(rms_values[e], rms_values[e], raw_stripes[e % 4])
                    else:
                        for e in range_constexpr(16):
                            raw_stripes[e % 4] = fx.fma(rms_values[e], rms_values[e], raw_stripes[e % 4])
                    folded = fx.fma(rounded.to(fx.Float32),
                                    fx.Vector.filled(16, _coefficient(pre_values, destination), fx.Float32), folded)
                    if const_expr(has_post):
                        lds = (_wave_offset(destination, (0x1E000, 0x39500, 0x28500, 0x43A00)) // 2
                               + address)
                        for fragment in range_constexpr(2):
                            part = rounded.shuffle(rounded, list(range(fragment * 8, fragment * 8 + 8)))
                            fx.add_offset(bf16, lds + fragment * 16).store(part)
                            if local < valid_rows:
                                offset = (((token0 + local) * 4 + destination) * width
                                          + split * SPLIT_K + k * 32 + half * 8 + fragment * 16)
                                fx.add_offset(fx.get_iter(residual_out), offset).store(part)
                raw_square = raw_square + ((raw_stripes[0] + raw_stripes[1])
                                           + (raw_stripes[2] + raw_stripes[3]))
                collapsed = folded.to(fx.BFloat16, rounding_mode=fx.arith.RoundingMode.to_nearest_even)
                collapse_f32 = collapsed.to(fx.Float32)
                x_stripes = [fx.fma(collapse_f32[e], collapse_f32[e], fx.Float32(0.0))
                             for e in range_constexpr(4)]
                for e in range_constexpr(4, 16):
                    x_stripes[e % 4] = fx.fma(collapse_f32[e], collapse_f32[e], x_stripes[e % 4])
                folded_square = folded_square + ((x_stripes[0] + x_stripes[1])
                                                 + (x_stripes[2] + x_stripes[3]))
                for fragment in range_constexpr(2):
                    if local < valid_rows:
                        offset = ((token0 + local) * width + split * SPLIT_K
                                  + k * 32 + half * 8 + fragment * 16)
                        fx.add_offset(fx.get_iter(output), offset).store(
                            collapsed.shuffle(collapsed, list(range(fragment * 8, fragment * 8 + 8))))
                _wait_lds()
                _memory_join()
                for group in range_constexpr(4):
                    a, b_hi, b_lo, b_tail = load_native_ps_ab(
                        arena, source_order[group], wave, lane, k, group)
                    c_main, c_tail = native_ps_three_wmma(a, b_hi, b_lo, b_tail, c_main, c_tail)
                    _memory_join()
                state_out = yield [c_main.ir_value(), c_tail.ir_value(),
                                   raw_square.ir_value(), folded_square.ir_value()]

            c_main, c_tail = fx.Vector(state_out[0]), fx.Vector(state_out[1])
            raw_square, folded_square = fx.Float32(state_out[2]), fx.Float32(state_out[3])
            raw_square = raw_square + raw_square.shuffle_xor(16, 32)
            folded_square = folded_square + folded_square.shuffle_xor(16, 32)
            # The r5 old=undef DPP must be re-audited in this complete CFG.
            c_tail = native_ps_tail_merge(c_tail)
            store_native_ps_projection(arena, c_main, c_tail, wave, lane)
            store_native_ps_reserved(arena, raw_square, folded_square, wave, lane)
            _wait_lds()
            _memory_join()
            fx.gpu.barrier()
            for segment in range_constexpr(4):
                linear = wave * 16 * FIELDS + lane * 4 + segment * 128
                row_local, column = linear // FIELDS, linear % FIELDS
                if row_local < valid_rows:
                    value = fx.add_offset(f32, TOTALS_BYTE_OFFSET // 4 + linear).load(T.vec(4, T.f32))
                    fx.add_offset(fx.get_iter(partials),
                                  (split * scratch_rows + scratch_token0 + row_local) * FIELDS + column).store(value)
            if lane < 16:
                if local < valid_rows:
                    fx.add_offset(fx.get_iter(partials),
                                  SPLITS * scratch_rows * FIELDS + split * scratch_rows + scratch_token0 + local).store(folded_square)
            native_publication_join()

            if local < valid_rows:
                sqc = [fx.add_offset(fx.get_iter(partials),
                                     SPLITS * scratch_rows * FIELDS + (half * 8 + other) * scratch_rows + scratch_token0 + local)
                       .load(T.f32) for other in range_constexpr(8)]
                square = _sum8_sqc(sqc)
                square = square + square.shuffle_xor(16, 32)
                inverse = fx.rsqrt(square * fx.Float32(1.0 / width) + norm_eps)
                if lane < 16:
                    totals[local, 25] = inverse
            _wait_lds()
            _memory_join()
            fx.gpu.barrier()
            # Native s101=wave*16+split: one wave owns one gate token. This
            # partitions all64 tokens once across the16 WGs and four waves.
            gate_local = wave * 16 + split
            if gate_local < valid_rows:
                gates(partials, scale, base, post, combination, next_pre,
                      token0 + gate_local, scratch_token0 + gate_local, scratch_rows,
                      rms_eps, pre_eps, sink_eps, multiplier)

            for segment in range_constexpr(TILE * SPLIT_K // (128 * 8)):
                linear = thread * 8 + segment * 128 * 8
                row_local, column = linear // SPLIT_K, linear % SPLIT_K
                if row_local < valid_rows:
                    offset = (token0 + row_local) * width + split * SPLIT_K + column
                    folded = fx.add_offset(fx.get_iter(output), offset).load(T.vec(8, T.bf16)).to(fx.Float32)
                    weights = norm_weight_cache[segment % 5].to(fx.Float32)
                    normalized = (folded * totals[row_local, 25]) * weights
                    rounded = normalized.to(fx.BFloat16, rounding_mode=fx.arith.RoundingMode.to_nearest_even)
                    fx.add_offset(fx.get_iter(output), offset).store(rounded)
                    if const_expr(quantize):
                        peak = fx.Float32(0.0)
                        rounded_f32 = rounded.to(fx.Float32)
                        for e in range_constexpr(8):
                            peak = fx.maxnumf(peak, fx.absf(rounded_f32[e]))
                        peak = fx.maxnumf(peak, peak.shuffle_xor(1, 32))
                        peak = fx.maxnumf(peak, peak.shuffle_xor(2, 32))
                        peak = fx.maxnumf(peak, fx.Float32(1e-10))
                        bits = (peak * fx.Float32(1.0 / 448.0)).bitcast(fx.Int32)
                        exponent = fx.min(fx.max((bits + 0x7FFFFF) >> 23, fx.Int32(1)), fx.Int32(254))
                        fx.add_offset(fx.get_iter(quant), offset).store(_packed_mxfp8(rounded, exponent))
                        if column % 32 == 0:
                            scales[token0 + row_local, (split * SPLIT_K + column) // 32] = exponent.to(fx.Uint8)
            # Keep all WGs at the same persistent phase before reusing R scratch.
            native_publication_join()


    @flyc.jit
    def launch_asm(
        residual: fx.Pointer,
        sublayer: fx.Pointer,
        post_mix: fx.Pointer,
        comb_mix: fx.Pointer,
        pre_mix: fx.Pointer,
        fn_packed: fx.Pointer,
        tokens: fx.Int32,
        split_arg: fx.Int32,
        residual_out: fx.Pointer,
        post_out: fx.Pointer,
        comb_out: fx.Pointer,
        layer_input: fx.Pointer,
        next_pre: fx.Pointer,
        hc_scale: fx.Pointer,
        hc_base: fx.Pointer,
        norm_weight: fx.Pointer,
        partials: fx.Pointer,
        counters: fx.Pointer,
        hidden_arg: fx.Int32,
        rms_eps: fx.Float32,
        pre_eps: fx.Float32,
        sinkhorn_eps: fx.Float32,
        post_mult: fx.Float32,
        norm_eps: fx.Float32,
        sinkhorn_repeat: fx.Int32,
        tail_token0: fx.Int32,
        quant_out: fx.Pointer,
        quant_scale: fx.Pointer,
        scale_row_major: fx.Uint8,
        stream: fx.Stream,
    ):
        clusters = fx.min((tokens + TILE - 1) // TILE, fx.Int32(max_clusters))
        packed_args = _pack_main_record((
            residual, sublayer, post_mix, comb_mix, pre_mix,
            fn_packed, tokens, split_arg, residual_out, post_out,
            comb_out, layer_input, next_pre, hc_scale, hc_base,
            norm_weight, partials, counters, hidden_arg, rms_eps,
            pre_eps, sinkhorn_eps, post_mult, norm_eps, sinkhorn_repeat,
            tail_token0, quant_out, quant_scale, scale_row_major,
        ))
        mhc_full_main_packed192(packed_args).launch(
            grid=(clusters * SPLITS, 1, 1), block=(128, 1, 1),
            cluster=(SPLITS, 1, 1), stream=stream)

    @flyc.jit
    def launch_hip(
        residual: fx.Pointer,
        sublayer: fx.Pointer,
        post_mix: fx.Pointer,
        comb_mix: fx.Pointer,
        pre_mix: fx.Pointer,
        fn_packed: fx.Pointer,
        tokens: fx.Int32,
        split_arg: fx.Int32,
        residual_out: fx.Pointer,
        post_out: fx.Pointer,
        comb_out: fx.Pointer,
        layer_input: fx.Pointer,
        next_pre: fx.Pointer,
        hc_scale: fx.Pointer,
        hc_base: fx.Pointer,
        norm_weight: fx.Pointer,
        partials: fx.Pointer,
        counters: fx.Pointer,
        hidden_arg: fx.Int32,
        rms_eps: fx.Float32,
        pre_eps: fx.Float32,
        sinkhorn_eps: fx.Float32,
        post_mult: fx.Float32,
        norm_eps: fx.Float32,
        sinkhorn_repeat: fx.Int32,
        tail_token0: fx.Int32,
        quant_out: fx.Pointer,
        quant_scale: fx.Pointer,
        scale_row_major: fx.Uint8,
        map_xcds: fx.Int32,
        stream: fx.Stream,
    ):
        clusters = fx.min((tokens + TILE - 1) // TILE, fx.Int32(max_clusters))
        packed_args = _pack_main_record((
            residual, sublayer, post_mix, comb_mix, pre_mix,
            fn_packed, tokens, split_arg, residual_out, post_out,
            comb_out, layer_input, next_pre, hc_scale, hc_base,
            norm_weight, partials, counters, hidden_arg, rms_eps,
            pre_eps, sinkhorn_eps, post_mult, norm_eps, sinkhorn_repeat,
            tail_token0, quant_out, quant_scale, scale_row_major, map_xcds,
        ))
        mhc_full_main_packed192(packed_args).launch(
            grid=(clusters * SPLITS, 1, 1), block=(128, 1, 1),
            cluster=(SPLITS, 1, 1), stream=stream)

    launch = launch_hip if native_hip else launch_asm
    launch.native_lds_bytes = PS_LDS_BYTES
    launch.native_geometry = "candidate/tile64/block128/cluster16/compact-persistent"
    launch.compact_slot_words = SPLITS * TILE * 33
    launch.max_clusters = max_clusters
    launch.uses_native_counter_protocol = False
    launch.rms_uses_rounded_post = native_hip
    launch.full_output_draft = True
    launch.native_overlap_implemented = False
    launch.expected_main_kernarg_bytes = 192
    launch.main_logical_fields = 30 if native_hip else 29
    launch.explicit_kernel_arguments = 1
    launch.native_abi_192 = False
    launch.actual_co_metadata_verified = False
    launch.gpu_validated = False
    return launch
