# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete HIP_split3 post with a natural 30-argument GPU interface.

The GPU entry declares 18 pointers and 12 scalars, including C++ bool as i1.
The host U8 layout flag becomes Boolean at launch; the GPU converts it to
the frozen internal U8 record field before reusing the body.
Its 192-byte record is constructed inside the GPU function to reuse the frozen
R6 mathematical body. The JIT launcher passes the 30 fields directly; Stream
is a host-only argument. Scratch, atomics, tile geometry and the raw31 default
scope are unchanged. Actual CO/LLVM and fresh GPU gates remain pending D6.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, rocdl
from flydsl.compiler.protocol import extract_to_ir_values
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.rocdl import tdm_ops as tdm
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from aiter.ops.flydsl.kernels.tensor_shim import buf_base_i64


HIDDEN = 5120
BM = 16
SPLITS = 3
WAVES = 8
THREADS = 256
KC = 64
STAGES = 2
HP = 1792
XP = HP + 8
ROW_PITCH = KC + 8
RES_ELEMS = 4 * BM * ROW_PITCH
SLOT_ELEMS = 5 * BM * ROW_PITCH
RING_BYTES = WAVES * STAGES * SLOT_ELEMS * 2
RED_BYTES = WAVES * BM * 32 * 4
TOTAL_OFFSET = RING_BYTES + BM * XP * 2
FLAGS_OFFSET = TOTAL_OFFSET + BM * 32 * 4
LDS_BYTES = FLAGS_OFFSET + 16
MAX_CAPTURED_ROWS = 16384
DEV = 2 << 3
NATIVE_SOURCE_SHA256 = "4dcab1e866ef091bce56ae7724a7cc4a4048d6e7165c70f9b9e84b1241516031"

MAIN_FIELDS = (
    "residual", "sublayer", "post_mix", "comb_mix", "pre_mix", "fn_packed",
    "tokens", "split_arg", "residual_out", "post_out", "comb_out",
    "layer_input", "next_pre", "hc_scale", "hc_base", "norm_weight",
    "partials", "counters", "hidden_arg", "rms_eps", "pre_eps",
    "sinkhorn_eps", "post_mult", "norm_eps", "sinkhorn_repeat",
    "tail_token0", "quant_out", "quant_scale", "scale_row_major",
)
MAIN_FIELD_KINDS = (
    "pointer", "pointer", "pointer", "pointer", "pointer", "pointer",
    "int32_t", "int32_t", "pointer", "pointer", "pointer", "pointer",
    "pointer", "pointer", "pointer", "pointer", "pointer", "pointer",
    "int32_t", "float", "float", "float", "float", "float", "int32_t",
    "int32_t", "pointer", "pointer", "uint8_t",
)


def _main_field_types():
    # Internal GPU record fields retain the frozen body's raw AS1 types.
    types = {
        "pointer": ir.Type.parse("!llvm.ptr<1>"),
        "int32_t": T.i32,
        "float": T.f32,
        "uint8_t": T.i8,
    }
    return [types[kind] for kind in MAIN_FIELD_KINDS]


def _main_record_type(hip=True):
    assert hip
    types = _main_field_types() + [T.i32]
    # This aggregate is internal to the GPU body, not a physical argument.
    return ir.Type.parse("!llvm.struct<(" + ", ".join(map(str, types)) + ")>")


class PackedMainMhc:
    def __init__(self, value):
        self.value = value

    def __get_ir_types__(self):
        return [self.value.type]

    def __extract_to_ir_values__(self):
        return [self.value]

    @classmethod
    def __construct_from_ir_values__(cls, values, exemplar=None):
        if len(values) != 1:
            raise ValueError("Expected one HIP_split3 record")
        return cls(values[0])

    def __c_abi_spec__(self):
        raise TypeError("The internal device record is not a physical launch argument")

    def __cache_signature__(self):
        return (type(self), str(self.value.type))

    def field(self, name):
        index = 29 if name == "map_xcds" else MAIN_FIELDS.index(name)
        # Read the original raw fields from the internal GPU record.
        return llvm.ExtractValueOp(
            (_main_field_types() + [T.i32])[index], self.value, [index]).res


def _pack_main_record(values):
    if len(values) != 30:
        raise ValueError("Expected the original HIP30 device fields")
    types = _main_field_types() + [T.i32]
    # The GPU function rebuilds its internal 29+map_xcds record here.
    value = llvm.UndefOp(_main_record_type()).res
    for index, (kind, field) in enumerate(zip(MAIN_FIELD_KINDS + ("int32_t",), values)):
        raw = extract_to_ir_values(field)[0]
        if kind == "pointer":
            address = extract_to_ir_values(fx.Int64(fx.ptrtoint(field)))[0]
            # fx.to_llvm_ptr exists; here the destination is the exact AS1 type
            # of the original raw record, rather than a new typed pointer ABI.
            raw = llvm.IntToPtrOp(types[index], address).res
        # Raw aggregate insertion follows the physical record field types.
        value = llvm.InsertValueOp(value, raw, [index]).res
    return PackedMainMhc(value)


def _raw_view(pointer, element, shape, stride):
    pointer_type = fx.PointerType.get(
        element.ir_type, address_space=fx.AddressSpace.Global,
        alignment=max(element.width // 8, 1))
    return fx.Tensor(fx.make_view(
        fx.inttoptr(pointer_type, buf_base_i64(pointer)), fx.make_layout(shape, stride)))


def _memory_join():
    # fx.memory_fence is a runtime fence, not this compiler-only ~{memory} join.
    # Keep the empty side-effect asm boundary used by the accepted R6 schedule.
    llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)


def _wait_lds():
    # fx.rocdl.s_wait_dscnt exists in 0.5.5 but has no memory-clobber parameter.
    # Preserve R6's combined wait + compiler memory boundary, not a missing ISA.
    llvm.inline_asm(None, [], "s_wait_dscnt 0", "~{memory}", has_side_effects=True)


def _rcp(value):
    # 0.5.5 has raw fx.rocdl.rcp(type, value), but no typed fx.rcp operation.
    # This exact approximate intrinsic preserves the native FP32 gate rounding.
    return fx.Float32(llvm.call_intrinsic(
        T.f32, "llvm.amdgcn.rcp.f32", [value.ir_value()], [], []))


def _exp(value):
    return fx.exp2(value * fx.Float32(1.4426950408889634))


def _fragment16(pointer, offset, second):
    first = fx.add_offset(pointer, offset).load(T.vec(8, T.bf16))
    last = fx.add_offset(pointer, offset + second).load(T.vec(8, T.bf16))
    return first.shuffle(last, list(range(16)))


def _wmma(a, b, accumulator):
    # fx.rocdl.WMMA exists; fx.gemm takes tensor fragments. 0.5.5 does not expose
    # fx.mma_atom_call_ssa for this v16 BF16 / v8 FP32 SSA-returning dependency.
    return fx.Vector(rocdl.wmma_f32_16x16x32_bf16_(
        T.vec(8, T.f32), a.ir_value(), b.ir_value(), accumulator.ir_value()))


def _global_pointer(address):
    # The original counter endpoint is a raw AS1 LLVM pointer. fx.to_llvm_ptr
    # exists, but semantic-pointer migration is outside this record relocation.
    return llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), address.ir_value()).res


def _atomic_add(address, value):
    # fx.atomic_add accepts raw LLVM pointers but exposes no alignment override;
    # that form emits alignment=None. Keep this endpoint's explicit alignment4.
    return fx.Uint32(llvm.atomicrmw(
        llvm.AtomicBinOp.add, _global_pointer(address), value.ir_value(),
        llvm.AtomicOrdering.monotonic, syncscope="agent", alignment=4))


def _atomic_load32(address):
    # No typed atomic_load with explicit agent/monotonic/alignment4 in 0.5.5.
    return fx.Uint32(llvm.load(
        T.i32, _global_pointer(address), ordering=llvm.AtomicOrdering.monotonic,
        syncscope="agent", alignment=4))


def _atomic_load64(address):
    # No typed atomic_load with explicit agent/monotonic/alignment8 in 0.5.5.
    return fx.Uint64(llvm.load(
        T.i64, _global_pointer(address), ordering=llvm.AtomicOrdering.monotonic,
        syncscope="agent", alignment=8))


def _atomic_exchange64(address, value):
    # fx.atomic_xchg exists, but cannot override alignment on this raw LLVM ptr.
    # Preserve the original 64-bit generation/handoff state and alignment8.
    return fx.Uint64(llvm.atomicrmw(
        llvm.AtomicBinOp.xchg, _global_pointer(address), value.ir_value(),
        llvm.AtomicOrdering.monotonic, syncscope="agent", alignment=8))


def _atomic_cas64(address, expected, desired):
    # fx.atomic_cas returns old/success, but has no raw-pointer alignment override.
    # Keep the exact alignment8 endpoint; both SSA results feed the handoff loop.
    result = llvm.cmpxchg(
        _global_pointer(address), expected.ir_value(), desired.ir_value(),
        llvm.AtomicOrdering.monotonic, llvm.AtomicOrdering.monotonic,
        syncscope="agent", alignment=8)
    # Extract the two results of the retained raw compare-exchange contract.
    old = fx.Uint64(llvm.ExtractValueOp(T.i64, result, [0]).res)
    success = fx.Boolean(llvm.ExtractValueOp(ir.IntegerType.get_signless(1), result, [1]).res)
    return old, success


def _partial_scalar(resource, index):
    # fx.copy needs a tensor/partition; this original finite V# resource + runtime
    # dword index has no such operand here. Retain DEV and element-offset units.
    return fx.Float32(buffer_load(resource, index, vec_width=1, dtype=T.f32,
                                  cache_modifier=DEV))


def _partial_vector(resource, index):
    # Same original finite V# endpoint, now four FP32 elements; see scalar load.
    return fx.Vector(buffer_load(resource, index, vec_width=4, dtype=T.f32,
                                 cache_modifier=DEV))


def _packed_mxfp8(values, exponent):
    # Vector.to has no runtime E8M0 scale for a BF16x8->packed-FP8 conversion.
    # fx.rocdl.cvt_scalef32_pk8_fp8_bf16 exists as a raw type/value intrinsic;
    # preserve the accepted R6 intrinsic and packet layout at this boundary.
    result = llvm.call_intrinsic(
        T.vec(2, T.i32), "llvm.amdgcn.cvt.scalef32.pk8.fp8.bf16",
        [values.ir_value(), (exponent << 23).bitcast(fx.Float32).ir_value()], [], [])
    return fx.Vector(result).bitcast(fx.Float8E4M3FN)


def _split_columns(split):
    # Forty complete 128-column units: the first split has fourteen.
    begin = (split * 13 + fx.min(split, fx.Int32(1))) * 128
    width = (split == 0).select(fx.Int32(1792), fx.Int32(1664))
    return begin, width


@cache
def build_main_full_physical30(device, width=HIDDEN, repeats=20,
                              quantize=False, has_post=True, identity_pre=False,
                              native_hip=False, max_clusters=3):
    assert width == HIDDEN and repeats == 20
    assert quantize and has_post and not identity_pre and native_hip
    assert max_clusters >= 1

    @fx.struct
    class Staging:
        arena: fx.Array[fx.Uint8, LDS_BYTES, 256]

    @flyc.jit
    def issue_stage(residual: fx.Tensor, sublayer: fx.Tensor, arena: fx.Tensor,
                    token0: fx.Int32, tokens: fx.Int32, begin: fx.Int32,
                    hp: fx.Int32, wave: fx.Int32, stage: fx.Int32):
        column = begin + (wave + stage * WAVES) * KC
        slot = (wave * STAGES + stage % STAGES) * SLOT_ELEMS * 2
        # This public descriptor helper consumes raw MLIR index offsets.
        # fx.Index exists; the original T.index casts below are intentionally
        # retained with the R6 descriptor ABI, not claimed to be missing APIs.
        descriptor = tdm.make_tensor_descriptor_2d(
            residual, arena,
            global_offset=(fx.arith.index_cast(T.index, (token0 * 4).ir_value()),
                           fx.arith.index_cast(T.index, column.ir_value())),
            tensor_shape=(MAX_CAPTURED_ROWS * 4, HIDDEN), strides=(HIDDEN, 1),
            tile_shape=(BM * 4, KC), elem_bytes=2,
            pad_interval=KC, pad_amount=8, num_warps=1,
            lds_byte_offset=fx.arith.index_cast(T.index, slot.ir_value()),
            oob_outer_bound=(tokens * 4).ir_value(),
            oob_inner_bound=(begin + hp).ir_value())
        tdm.tensor_load_2d(descriptor, cache_policy=1)
        # Preserve the same raw index contract for the sublayer descriptor.
        descriptor = tdm.make_tensor_descriptor_2d(
            sublayer, arena,
            global_offset=(fx.arith.index_cast(T.index, token0.ir_value()),
                           fx.arith.index_cast(T.index, column.ir_value())),
            tensor_shape=(MAX_CAPTURED_ROWS, HIDDEN), strides=(HIDDEN, 1),
            tile_shape=(BM, KC), elem_bytes=2,
            pad_interval=KC, pad_amount=8, num_warps=1,
            lds_byte_offset=fx.arith.index_cast(T.index, (slot + RES_ELEMS * 2).ir_value()),
            oob_outer_bound=tokens.ir_value(), oob_inner_bound=(begin + hp).ir_value())
        tdm.tensor_load_2d(descriptor, cache_policy=1)

    @flyc.jit
    def reduce_own(resource, totals: fx.Tensor, token0: fx.Int32,
                   tokens: fx.Int32, split: fx.Int32, tile_rows: fx.Int32):
        thread = fx.thread_idx.x
        gate_rows = (split < tile_rows).select((tile_rows - split + 2) // 3, fx.Int32(0))
        if thread < tile_rows:
            square = fx.Float32(0.0)
            for other in range_constexpr(SPLITS):
                square = square + _partial_scalar(resource, (other * tokens + token0 + thread) * 32 + 25)
            totals[thread, 25] = square
        if (thread >= 32) & (thread - 32 < gate_rows * 7):
            gate = (thread - 32) // 7
            column = (thread - 32) % 7
            row = split + gate * SPLITS
            value = fx.Vector.filled(4, 0.0, fx.Float32)
            for other in range_constexpr(SPLITS):
                value = value + _partial_vector(resource, (other * tokens + token0 + row) * 32 + column * 4)
            if column < 6:
                fx.add_offset(fx.get_iter(totals), row * 32 + column * 4).store(value)
            else:
                totals[row, 24] = value[0]
        _wait_lds()
        _memory_join()
        fx.gpu.barrier()

    @flyc.jit
    def reduce_all(resource, totals: fx.Tensor, token0: fx.Int32,
                   tokens: fx.Int32, tile_rows: fx.Int32):
        thread = fx.thread_idx.x
        for i in range(thread, tile_rows * 7, fx.Int32(THREADS), unroll=1):
            i = fx.Int32(i)
            row, column = i // 7, i % 7
            value = fx.Vector.filled(4, 0.0, fx.Float32)
            for other in range_constexpr(SPLITS):
                value = value + _partial_vector(resource, (other * tokens + token0 + row) * 32 + column * 4)
            fx.add_offset(fx.get_iter(totals), row * 32 + column * 4).store(value)
        _wait_lds()
        _memory_join()
        fx.gpu.barrier()

    @flyc.jit
    def finish_scales(totals: fx.Tensor, tile_rows: fx.Int32,
                      rms_eps: fx.Float32, norm_eps: fx.Float32):
        thread = fx.thread_idx.x
        if thread < tile_rows:
            totals[thread, 24] = fx.rsqrt(totals[thread, 24] * fx.Float32(1.0 / (4 * HIDDEN)) + rms_eps)
            totals[thread, 25] = fx.rsqrt(totals[thread, 25] * fx.Float32(1.0 / HIDDEN) + norm_eps)
        _wait_lds()
        _memory_join()
        fx.gpu.barrier()

    @flyc.jit
    def gates(totals: fx.Tensor, scale: fx.Tensor, base: fx.Tensor,
              next_pre: fx.Tensor, post_out: fx.Tensor, comb_out: fx.Tensor,
              token0: fx.Int32, tile_rows: fx.Int32, first: fx.Int32,
              stride: fx.Int32, pre_eps: fx.Float32, sink_eps: fx.Float32,
              post_mult: fx.Float32):
        thread = fx.thread_idx.x
        for row in range(first + thread * stride, tile_rows,
                         fx.Int32(THREADS) * stride, unroll=1):
            row = fx.Int32(row)
            inverse = totals[row, 24]
            pre_values = []
            post_values = []
            for j in range_constexpr(4):
                p = (totals[row, j] * inverse) * scale[0] + base[j]
                q = (totals[row, 4 + j] * inverse) * scale[1] + base[4 + j]
                pre_values.append(_rcp(fx.Float32(1.0) + _exp(-p)) + pre_eps)
                post_values.append(post_mult * _rcp(fx.Float32(1.0) + _exp(-q)))
            fx.add_offset(fx.get_iter(next_pre), (token0 + row) * 4).store(
                fx.Vector.from_elements(pre_values, fx.Float32))
            fx.add_offset(fx.get_iter(post_out), (token0 + row) * 4).store(
                fx.Vector.from_elements(post_values, fx.Float32))
            matrix = [[(totals[row, 8 + h * 4 + j] * inverse) * scale[2] + base[8 + h * 4 + j]
                       for j in range_constexpr(4)] for h in range_constexpr(4)]
            for h in range_constexpr(4):
                peak = fx.maxnumf(fx.maxnumf(matrix[h][0], matrix[h][1]),
                                  fx.maxnumf(matrix[h][2], matrix[h][3]))
                values = [_exp(matrix[h][j] - peak) for j in range_constexpr(4)]
                denominator = (values[0] + values[1]) + (values[2] + values[3])
                inverse_row = _rcp(denominator)
                matrix[h] = [values[j] * inverse_row + sink_eps for j in range_constexpr(4)]
            for j in range_constexpr(4):
                denominator = (matrix[0][j] + matrix[1][j]) + (matrix[2][j] + matrix[3][j])
                inverse_col = _rcp(denominator + sink_eps)
                for h in range_constexpr(4):
                    matrix[h][j] = matrix[h][j] * inverse_col
            state_out = [matrix[h][j].ir_value() for h in range_constexpr(4) for j in range_constexpr(4)]
            for iteration, state in range(fx.Int32(1), fx.Int32(repeats), fx.Int32(1),
                                          init=state_out, unroll=1):
                matrix = [[fx.Float32(state[h * 4 + j]) for j in range_constexpr(4)]
                          for h in range_constexpr(4)]
                for h in range_constexpr(4):
                    denominator = (matrix[h][0] + matrix[h][1]) + (matrix[h][2] + matrix[h][3])
                    inverse_row = _rcp(denominator + sink_eps)
                    for j in range_constexpr(4):
                        matrix[h][j] = matrix[h][j] * inverse_row
                for j in range_constexpr(4):
                    denominator = (matrix[0][j] + matrix[1][j]) + (matrix[2][j] + matrix[3][j])
                    inverse_col = _rcp(denominator + sink_eps)
                    for h in range_constexpr(4):
                        matrix[h][j] = matrix[h][j] * inverse_col
                state_out = yield [matrix[h][j].ir_value() for h in range_constexpr(4) for j in range_constexpr(4)]
            for h in range_constexpr(4):
                fx.add_offset(fx.get_iter(comb_out), (token0 + row) * 16 + h * 4).store(
                    fx.Vector.from_elements([fx.Float32(state_out[h * 4 + j])
                                             for j in range_constexpr(4)], fx.Float32))

    @flyc.jit
    def normalize(staged: fx.Tensor, staged_weight: fx.Tensor, totals: fx.Tensor,
                  output: fx.Tensor, weight: fx.Tensor, quant: fx.Tensor,
                  scales: fx.Tensor, token0: fx.Int32, tile_rows: fx.Int32,
                  begin: fx.Int32, hp: fx.Int32, thread0: fx.Int32,
                  scale_row_major: fx.Uint8, from_global: bool = False):
        thread = fx.thread_idx.x
        vectors = hp // 8
        if thread >= thread0:
            for unit in range(thread - thread0, ((tile_rows + 3) // 4) * vectors,
                              fx.Int32(THREADS) - thread0, unroll=1):
                unit = fx.Int32(unit)
                group, column = unit // vectors, unit % vectors * 8
                if const_expr(from_global):
                    weights = fx.add_offset(fx.get_iter(weight), begin + column).load(T.vec(8, T.bf16)).to(fx.Float32)
                else:
                    weights = fx.add_offset(fx.get_iter(staged_weight), column).load(T.vec(8, T.bf16)).to(fx.Float32)
                source_values = []
                for u in range_constexpr(4):
                    row = group * 4 + u
                    if const_expr(from_global):
                        folded = fx.add_offset(fx.get_iter(output), (token0 + row) * HIDDEN + begin + column).load(T.vec(8, T.bf16))
                    else:
                        folded = fx.add_offset(fx.get_iter(staged), row * XP + column).load(T.vec(8, T.bf16))
                    source_values.append(folded.to(fx.Float32))
                rounded_values = []
                code_values = []
                exponents = []
                for u in range_constexpr(4):
                    row = group * 4 + u
                    normalized = (source_values[u] * totals[fx.min(row, fx.Int32(BM - 1)), 25]) * weights
                    rounded = normalized.to(fx.BFloat16, rounding_mode=fx.arith.RoundingMode.to_nearest_even)
                    peak = fx.Float32(0.0)
                    for e in range_constexpr(8):
                        peak = fx.maxnumf(peak, fx.absf(normalized[e]))
                    peak = peak.to(fx.BFloat16, rounding_mode=fx.arith.RoundingMode.to_nearest_even).to(fx.Float32)
                    peak = fx.maxnumf(peak, fx.Float32(1e-10))
                    peak = fx.maxnumf(peak, peak.shuffle_xor(1, 32))
                    peak = fx.maxnumf(peak, peak.shuffle_xor(2, 32))
                    bits = (peak * fx.Float32(1.0 / 448.0)).bitcast(fx.Int32)
                    exponent = fx.min(fx.max((bits + 0x7fffff) >> 23, fx.Int32(1)), fx.Int32(254))
                    rounded_values.append(rounded)
                    code_values.append(_packed_mxfp8(rounded, exponent))
                    exponents.append(exponent)
                for u in range_constexpr(4):
                    row = group * 4 + u
                    if row < tile_rows:
                        offset = (token0 + row) * HIDDEN + begin + column
                        fx.add_offset(fx.get_iter(output), offset).store(rounded_values[u])
                        fx.add_offset(fx.get_iter(quant), offset).store(code_values[u])
                        if column % 32 == 0:
                            scale_group = (begin + column) // 32
                            global_row = token0 + row
                            scale_offset = (scale_row_major != 0).select(
                                global_row * (HIDDEN // 32) + scale_group,
                                (global_row // 32) * HIDDEN + (scale_group // 4) * 128
                                + (global_row % 32) * 4 + scale_group % 4)
                            fx.add_offset(fx.get_iter(scales), scale_offset).store(exponents[u].to(fx.Uint8))

    @flyc.kernel(known_block_size=(THREADS, 1, 1))
    def mhc_full_hip_split3_physical30(
        residual: fx.Pointer, sublayer: fx.Pointer, post_mix: fx.Pointer,
        comb_mix: fx.Pointer, pre_mix: fx.Pointer, fn_packed: fx.Pointer,
        tokens: fx.Int32, split_arg: fx.Int32, residual_out: fx.Pointer,
        post_out: fx.Pointer, comb_out: fx.Pointer, layer_input: fx.Pointer,
        next_pre: fx.Pointer, hc_scale: fx.Pointer, hc_base: fx.Pointer,
        norm_weight: fx.Pointer, partials: fx.Pointer, counters: fx.Pointer,
        hidden_arg: fx.Int32, rms_eps: fx.Float32, pre_eps: fx.Float32,
        sinkhorn_eps: fx.Float32, post_mult: fx.Float32, norm_eps: fx.Float32,
        sinkhorn_repeat: fx.Int32, tail_token0: fx.Int32, quant_out: fx.Pointer,
        quant_scale: fx.Pointer, scale_row_major: fx.Boolean, map_xcds: fx.Int32,
    ):
        # The physical Boolean becomes the body's original U8 record field.
        # Construct only an internal GPU record, after the 30 typed arguments.
        packed_args = _pack_main_record((
            residual, sublayer, post_mix,
            comb_mix, pre_mix, fn_packed,
            tokens, split_arg, residual_out,
            post_out, comb_out, layer_input,
            next_pre, hc_scale, hc_base,
            norm_weight, partials, counters,
            hidden_arg, rms_eps, pre_eps,
            sinkhorn_eps, post_mult, norm_eps,
            sinkhorn_repeat, tail_token0, quant_out,
            quant_scale, scale_row_major.select(fx.Uint8(1), fx.Uint8(0)), map_xcds,
        ))
        residual_addr = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("residual")).res)
        sublayer_addr = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("sublayer")).res)
        post_mix_addr = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("post_mix")).res)
        comb_mix_addr = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("comb_mix")).res)
        pre_mix_addr = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("pre_mix")).res)
        fn_addr = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("fn_packed")).res)
        tokens = fx.Int32(packed_args.field("tokens"))
        residual_out_addr = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("residual_out")).res)
        post_out_addr = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("post_out")).res)
        comb_out_addr = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("comb_out")).res)
        output_addr = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("layer_input")).res)
        next_pre_addr = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("next_pre")).res)
        scale_addr = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("hc_scale")).res)
        base_addr = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("hc_base")).res)
        weight_addr = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("norm_weight")).res)
        partials_addr = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("partials")).res)
        counters_addr = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("counters")).res)
        rms_eps = fx.Float32(packed_args.field("rms_eps"))
        pre_eps = fx.Float32(packed_args.field("pre_eps"))
        sink_eps = fx.Float32(packed_args.field("sinkhorn_eps"))
        post_mult = fx.Float32(packed_args.field("post_mult"))
        norm_eps = fx.Float32(packed_args.field("norm_eps"))
        quant_addr = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("quant_out")).res)
        scales_addr = fx.Int64(llvm.PtrToIntOp(T.i64, packed_args.field("quant_scale")).res)
        scale_row_major = fx.Uint8(packed_args.field("scale_row_major"))
        map_xcds = fx.Int32(packed_args.field("map_xcds"))
        residual = _raw_view(residual_addr, fx.BFloat16, (MAX_CAPTURED_ROWS * 4, HIDDEN), (HIDDEN, 1))
        sublayer = _raw_view(sublayer_addr, fx.BFloat16, (MAX_CAPTURED_ROWS, HIDDEN), (HIDDEN, 1))
        post_mix = _raw_view(post_mix_addr, fx.Float32, (MAX_CAPTURED_ROWS, 4), (4, 1))
        comb_mix = _raw_view(comb_mix_addr, fx.Float32, (MAX_CAPTURED_ROWS, 4, 4), (16, 4, 1))
        pre_mix = _raw_view(pre_mix_addr, fx.Float32, (MAX_CAPTURED_ROWS, 4), (4, 1))
        packed = _raw_view(fn_addr, fx.BFloat16, (983040,), (1,))
        residual_out = _raw_view(residual_out_addr, fx.BFloat16, (MAX_CAPTURED_ROWS, 4, HIDDEN), (4 * HIDDEN, HIDDEN, 1))
        output = _raw_view(output_addr, fx.BFloat16, (MAX_CAPTURED_ROWS, HIDDEN), (HIDDEN, 1))
        post_out = _raw_view(post_out_addr, fx.Float32, (MAX_CAPTURED_ROWS, 4), (4, 1))
        comb_out = _raw_view(comb_out_addr, fx.Float32, (MAX_CAPTURED_ROWS, 4, 4), (16, 4, 1))
        next_pre = _raw_view(next_pre_addr, fx.Float32, (MAX_CAPTURED_ROWS, 4), (4, 1))
        scale = _raw_view(scale_addr, fx.Float32, (3,), (1,))
        base = _raw_view(base_addr, fx.Float32, (24,), (1,))
        weight = _raw_view(weight_addr, fx.BFloat16, (HIDDEN,), (1,))
        quant = _raw_view(quant_addr, fx.Float8E4M3FN, (MAX_CAPTURED_ROWS, HIDDEN), (HIDDEN, 1))
        scales = _raw_view(scales_addr, fx.Uint8, (MAX_CAPTURED_ROWS * (HIDDEN // 32),), (1,))
        # Preserve the finite V# resource used by the raw partial endpoint;
        # make_buffer_tensor/fx.copy migration would restructure its operands.
        resource = create_buffer_resource_from_addr(partials_addr, num_records_bytes=(tokens * SPLITS * 32 * 4).ir_value())
        block = fx.block_idx.x
        mapped = block
        if map_xcds > 0:
            actual_grid = ((tokens + BM - 1) // BM) * SPLITS
            padded = (actual_grid + map_xcds * SPLITS - 1) // (map_xcds * SPLITS) * (map_xcds * SPLITS)
            if padded <= 256:
                actual_grid = padded
            else:
                even = (actual_grid + map_xcds - 1) // map_xcds * map_xcds
                if even <= 256:
                    actual_grid = even
            mapped = block % map_xcds * (actual_grid // map_xcds) + block // map_xcds
        token_block, split = mapped // SPLITS, mapped % SPLITS
        token0 = token_block * BM
        thread = fx.thread_idx.x
        lane = thread % 32
        wave = fx.Int32(fx.rocdl.wave_id())
        tok, kq = lane % 16, lane // 16 * 8
        arow, acol = lane // 8, lane % 8 * 8
        begin, hp = _split_columns(split)
        nstage = hp // KC
        my_stages = (nstage > wave).select((nstage - wave + WAVES - 1) // WAVES, fx.Int32(0))
        tile_rows = fx.min(fx.Int32(BM), tokens - token0)
        storage = fx.SharedAllocator().allocate(Staging)
        arena = storage.arena.peek().view(fx.make_layout(LDS_BYTES, 1))
        bf16 = fx.recast_iter(fx.BFloat16, fx.get_iter(arena))
        f32 = fx.recast_iter(fx.Float32, fx.get_iter(arena))
        u32 = fx.recast_iter(fx.Uint32, fx.get_iter(arena))
        red = fx.add_offset(f32, 0).view(fx.make_layout((WAVES, BM, 32), (BM * 32, 32, 1)))
        staged = fx.add_offset(bf16, RING_BYTES // 2).view(fx.make_layout((BM, XP), (XP, 1)))
        staged_weight = fx.add_offset(bf16, RED_BYTES // 2).view(fx.make_layout((HP,), (1,)))
        totals = fx.add_offset(f32, TOTAL_OFFSET // 4).view(fx.make_layout((BM, 32), (32, 1)))
        flags = fx.add_offset(u32, FLAGS_OFFSET // 4).view(fx.make_layout((4,), (1,)))

        if token0 < tokens:
            for prefetch in range_constexpr(STAGES):
                if prefetch < my_stages:
                    issue_stage(residual, sublayer, arena, token0, tokens, begin, hp, wave, fx.Int32(prefetch))
            state_out = [fx.Vector.filled(8, 0.0, fx.Float32).ir_value(),
                         fx.Vector.filled(8, 0.0, fx.Float32).ir_value()]
            state_out += [fx.Float32(0.0).ir_value() for p in range_constexpr(8)]
            for i, state in range(fx.Int32(0), my_stages, fx.Int32(1), init=state_out, unroll=1):
                i = fx.Int32(i)
                col0 = begin + (wave + i * WAVES) * KC
                own_col = col0 - begin
                slot = (wave * STAGES + i % STAGES) * SLOT_ELEMS
                acc0, acc1 = fx.Vector(state[0]), fx.Vector(state[1])
                square_r = [fx.Float32(state[2 + p]) for p in range_constexpr(4)]
                square_x = [fx.Float32(state[6 + p]) for p in range_constexpr(4)]
                if i + STAGES <= my_stages:
                    tdm.tensor_wait(2)
                else:
                    tdm.tensor_wait(0)
                _memory_join()
                for p in range_constexpr(4):
                    row = arow + p * 4
                    # Keep only this pass's coefficients live across the post math.
                    previous_pre = fx.add_offset(fx.get_iter(pre_mix), (token0 + row) * 4).load(T.vec(4, T.f32))
                    previous_post = fx.add_offset(fx.get_iter(post_mix), (token0 + row) * 4).load(T.vec(4, T.f32))
                    previous_comb = [fx.add_offset(fx.get_iter(comb_mix), (token0 + row) * 16 + h * 4).load(T.vec(4, T.f32))
                                     for h in range_constexpr(4)]
                    originals = [fx.add_offset(bf16, slot + (row * 4 + h) * ROW_PITCH + acol).load(T.vec(8, T.bf16)).to(fx.Float32)
                                 for h in range_constexpr(4)]
                    hidden = fx.add_offset(bf16, slot + RES_ELEMS + row * ROW_PITCH + acol).load(T.vec(8, T.bf16)).to(fx.Float32)
                    mixed = []
                    for j in range_constexpr(4):
                        raw = hidden * fx.Vector.filled(8, previous_post[j], fx.Float32)
                        for h in range_constexpr(4):
                            raw = fx.fma(originals[h], fx.Vector.filled(8, previous_comb[h][j], fx.Float32), raw)
                        rounded = raw.to(fx.BFloat16, rounding_mode=fx.arith.RoundingMode.to_nearest_even)
                        mixed.append(rounded)
                        fx.add_offset(bf16, slot + (row * 4 + j) * ROW_PITCH + acol).store(rounded)
                        if row < tile_rows:
                            offset = ((token0 + row) * 4 + j) * HIDDEN + col0 + acol
                            fx.add_offset(fx.get_iter(residual_out), offset).store(rounded)
                    collapsed_elements = []
                    for e in range_constexpr(8):
                        folded = fx.Float32(0.0)
                        for j in range_constexpr(4):
                            value = mixed[j][e].to(fx.Float32)
                            square_r[p] = fx.fma(value, value, square_r[p])
                            folded = fx.fma(value, previous_pre[j], folded)
                        folded = folded.to(fx.BFloat16, rounding_mode=fx.arith.RoundingMode.to_nearest_even)
                        square_x[p] = fx.fma(folded.to(fx.Float32), folded.to(fx.Float32), square_x[p])
                        collapsed_elements.append(folded)
                    collapsed = fx.Vector.from_elements(collapsed_elements, fx.BFloat16)
                    fx.add_offset(fx.get_iter(staged), row * XP + own_col + acol).store(collapsed)
                _wait_lds()
                _memory_join()
                for c in range_constexpr(2):
                    for h in range_constexpr(4):
                        b = _fragment16(bf16, slot + (tok * 4 + h) * ROW_PITCH + c * 32 + kq, 16)
                        base_fn = ((((col0 // 32 + c) * 4 + h) * 3) * 64 + lane) * 8
                        fn_hi = _fragment16(fx.get_iter(packed), base_fn, 256)
                        acc0 = _wmma(fn_hi, b, acc0)
                        fn_lo = _fragment16(fx.get_iter(packed), base_fn + 512, 256)
                        acc0 = _wmma(fn_lo, b, acc0)
                        fn_tail = _fragment16(fx.get_iter(packed), base_fn + 1024, 256)
                        acc1 = _wmma(fn_tail, b, acc1)
                _wait_lds()
                _memory_join()
                if i + STAGES < my_stages:
                    issue_stage(residual, sublayer, arena, token0, tokens, begin, hp, wave, i + STAGES)
                state_out = yield [acc0.ir_value(), acc1.ir_value()] + [v.ir_value() for v in square_r] + [v.ir_value() for v in square_x]
            tdm.tensor_wait(0)
            fx.gpu.barrier()
            if thread * 8 < hp:
                weight_regs = fx.add_offset(fx.get_iter(weight), begin + thread * 8).load(T.vec(8, T.bf16))
                fx.add_offset(fx.get_iter(staged_weight), thread * 8).store(weight_regs)
            acc0, acc1 = fx.Vector(state_out[0]), fx.Vector(state_out[1])
            acc1 = acc1 + acc1.shuffle_xor(16, 32)
            for e in range_constexpr(8):
                red[wave, tok, kq + e] = acc0[e]
                if lane < 16:
                    red[wave, tok, 16 + e] = acc1[e]
            for p in range_constexpr(4):
                square_r, square_x = fx.Float32(state_out[2 + p]), fx.Float32(state_out[6 + p])
                for offset in range_constexpr(3):
                    square_r = square_r + square_r.shuffle_xor(1 << offset, 32)
                    square_x = square_x + square_x.shuffle_xor(1 << offset, 32)
                if lane % 8 == 0:
                    red[wave, arow + p * 4, 24] = square_r
                    red[wave, arow + p * 4, 25] = square_x
            _wait_lds()
            _memory_join()
            fx.gpu.barrier()
            for i in range(thread, fx.Int32(BM * 32), fx.Int32(THREADS), unroll=1):
                i = fx.Int32(i)
                row, column = i // 32, i % 32
                value = fx.Float32(0.0)
                if column < 26:
                    for w in range_constexpr(WAVES):
                        value = value + red[w, row, column]
                totals[row, column] = value
                if row < tile_rows:
                    # Same finite V# / DEV / element-offset contract as loads.
                    buffer_store(value, resource, (split * tokens + token0 + row) * 32 + column,
                                 cache_modifier=DEV)
            fx.memory_fence(syncscope="workgroup", ordering=fx.AtomicOrdering.Release)
            fx.gpu.barrier()
            counter = counters_addr + token_block * 32 * 4
            if thread == 0:
                arrival = _atomic_add(counter, fx.Uint32(1))
                flags[0] = arrival
                flags[1] = fx.Uint32(0)
                flags[2] = fx.Uint32(0)
                flags[3] = fx.Uint32(0)
                if (arrival & 255) == SPLITS - 1:
                    _atomic_add(counter, fx.Uint32(256 - SPLITS))
                    generation = ((arrival >> 8) + 1) & 0xffffff
                    handed = _atomic_exchange64(counter + 8, generation.to(fx.Uint64) << 32)
                    flags[2] = handed.to(fx.Uint32)
            _wait_lds()
            _memory_join()
            fx.gpu.barrier()
            arrival = flags[0]
            if (arrival & 255) != SPLITS - 1:
                if thread == 0:
                    value = _atomic_load32(counter)
                    spin = fx.Int32(0)
                    while (spin < 4096) & ((value >> 8) == (arrival >> 8)) & ((value & 255) != SPLITS):
                        value = _atomic_load32(counter)
                        spin = spin + 1
                        # fx.rocdl.s_sleep exists but exposes no ~{memory} clobber;
                        # retain the accepted bounded-spin compiler boundary.
                        llvm.inline_asm(None, [], "s_sleep 1", "~{memory}", has_side_effects=True)
                    ready = ((value >> 8) != (arrival >> 8)) | ((value & 255) == SPLITS)
                    flags[1] = ready.to(fx.Uint32)
                _wait_lds()
                _memory_join()
                fx.gpu.barrier()
                if flags[1] == 0:
                    for i in range(thread * 8, tile_rows * hp, fx.Int32(THREADS * 8), unroll=1):
                        i = fx.Int32(i)
                        row, column = i // hp, i % hp
                        folded = fx.add_offset(fx.get_iter(staged), row * XP + column).load(T.vec(8, T.bf16))
                        fx.add_offset(fx.get_iter(output), (token0 + row) * HIDDEN + begin + column).store(folded)
                    fx.memory_fence(syncscope="agent", ordering=fx.AtomicOrdering.Release)
                    fx.gpu.barrier()
                    if thread == 0:
                        value = _atomic_load64(counter + 8)
                        handed_off = fx.Uint32(0)
                        while ((value >> 32).to(fx.Uint32) == (arrival >> 8)) & (handed_off == 0):
                            previous, success = _atomic_cas64(counter + 8, value, value | (fx.Uint64(1) << split))
                            value = previous
                            if success:
                                handed_off = fx.Uint32(1)
                                _atomic_add(counter + 4, fx.Uint32(1))
                        flags[3] = handed_off
                    _wait_lds()
                    _memory_join()
                    fx.gpu.barrier()
            if flags[3] == 0:
                fx.memory_fence(syncscope="workgroup", ordering=fx.AtomicOrdering.Acquire)
                reduce_own(resource, totals, token0, tokens, split, tile_rows)
                finish_scales(totals, tile_rows, rms_eps, norm_eps)
                if thread < 32:
                    gates(totals, scale, base, next_pre, post_out, comb_out, token0,
                          tile_rows, split, fx.Int32(SPLITS), pre_eps, sink_eps, post_mult)
                normalize(staged, staged_weight, totals, output, weight, quant, scales,
                          token0, tile_rows, begin, hp, fx.Int32(32), scale_row_major)
                fx.gpu.barrier()
                if flags[2] != 0:
                    fx.memory_fence(syncscope="agent", ordering=fx.AtomicOrdering.Acquire)
                    reduce_all(resource, totals, token0, tokens, tile_rows)
                    finish_scales(totals, tile_rows, rms_eps, norm_eps)
                    for s in range_constexpr(SPLITS):
                        if (flags[2] & (1 << s)) != 0:
                            handed_begin, handed_hp = _split_columns(fx.Int32(s))
                            gates(totals, scale, base, next_pre, post_out, comb_out,
                                  token0, tile_rows, fx.Int32(s), fx.Int32(SPLITS),
                                  pre_eps, sink_eps, post_mult)
                            normalize(staged, staged_weight, totals, output, weight, quant,
                                      scales, token0, tile_rows, handed_begin, handed_hp,
                                      fx.Int32(0), scale_row_major, True)

    @flyc.jit
    def launch_hip(
        residual: fx.Pointer, sublayer: fx.Pointer, post_mix: fx.Pointer,
        comb_mix: fx.Pointer, pre_mix: fx.Pointer, fn_packed: fx.Pointer,
        tokens: fx.Int32, split_arg: fx.Int32, residual_out: fx.Pointer,
        post_out: fx.Pointer, comb_out: fx.Pointer, layer_input: fx.Pointer,
        next_pre: fx.Pointer, hc_scale: fx.Pointer, hc_base: fx.Pointer,
        norm_weight: fx.Pointer, partials: fx.Pointer, counters: fx.Pointer,
        hidden_arg: fx.Int32, rms_eps: fx.Float32, pre_eps: fx.Float32,
        sinkhorn_eps: fx.Float32, post_mult: fx.Float32, norm_eps: fx.Float32,
        sinkhorn_repeat: fx.Int32, tail_token0: fx.Int32,
        quant_out: fx.Pointer, quant_scale: fx.Pointer,
        scale_row_major: fx.Uint8, map_xcds: fx.Int32, stream: fx.Stream,
    ):
        grid = ((tokens + BM - 1) // BM) * SPLITS
        if map_xcds > 0:
            padded = (grid + map_xcds * SPLITS - 1) // (map_xcds * SPLITS) * (map_xcds * SPLITS)
            if padded <= 256:
                grid = padded
            else:
                even = (grid + map_xcds - 1) // map_xcds * map_xcds
                if even <= 256:
                    grid = even
        mhc_full_hip_split3_physical30(
            residual, sublayer, post_mix,
            comb_mix, pre_mix, fn_packed,
            tokens, split_arg, residual_out,
            post_out, comb_out, layer_input,
            next_pre, hc_scale, hc_base,
            norm_weight, partials, counters,
            hidden_arg, rms_eps, pre_eps,
            sinkhorn_eps, post_mult, norm_eps,
            sinkhorn_repeat, tail_token0, quant_out,
            quant_scale, scale_row_major != 0, map_xcds,
        ).launch(
            grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream)

    launch_hip.native_lds_bytes = LDS_BYTES
    launch_hip.native_geometry = "HIP_split3/BM16/block256/KC64/stages2/CLUSTER1"
    launch_hip.compact_slot_words = SPLITS * BM * 32
    launch_hip.max_clusters = max_clusters
    launch_hip.logical_partial_words_per_row = SPLITS * 32
    launch_hip.uses_native_counter_protocol = True
    launch_hip.rms_uses_rounded_post = True
    launch_hip.full_output_draft = False
    launch_hip.native_overlap_implemented = True
    launch_hip.expected_main_kernarg_bytes = 192
    launch_hip.main_logical_fields = 30
    launch_hip.explicit_kernel_arguments = 30
    launch_hip.native_abi_192 = True
    launch_hip.actual_co_metadata_verified = False
    launch_hip.gpu_validated = False
    launch_hip.gpu_validation_scope = ()
    launch_hip.intended_default_scope = (1152, 1280, 5120, 256, 8, "eager")
    launch_hip.physical30_contract_verified = False
    launch_hip.production_route_gpu_revalidated = False
    return launch_hip


# Compatibility factory name; both names construct the same physical30 entry.
build_main_full_packed192 = build_main_full_physical30
