# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Full HIP30 MHC port for the three captured MXFP8/no-post eager callers.

The tile16/8-wave/KC64 body follows mega_mhc_gfx1250.cu's plain
GenericLarge ONE_SPLIT implementation, including its projection operand order,
BF16 collapse, ordered cross-wave sums and one-lane-per-row Sinkhorn. The
192-byte record preserves the native HIP30 ABI. The tail2 specialization uses
the existing partials with a two-workgroup cluster, while the tail0
specialization compiles out that protocol. Neither uses generation counters.
The public dispatch is restricted to the three validated callers on a
256-CU gfx1250 device; all other contracts retain their existing implementation.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.protocol import extract_to_ir_values
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.rocdl import cluster
from flydsl.expr.rocdl import tdm_ops as tdm
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.mhc_pre_decode import _packed_mxfp8
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_base_i64,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)

HIDDEN = 5120
TILE = 16
WAVES = 8
THREADS = 256
KC = 64
PAD = 8
STAGES = 2
SLOT = 4 * TILE * (KC + PAD)
POOL_BYTES = WAVES * STAGES * SLOT * 2
COLLAPSE_BYTES = TILE * (HIDDEN + PAD) * 2
TOTAL_OFFSET = POOL_BYTES + COLLAPSE_BYTES
LDS_BYTES = TOTAL_OFFSET + TILE * 32 * 4
CASES = (9728, 11008, 13568)

MAIN_FIELDS = (
    "residual",
    "sublayer",
    "post_mix",
    "comb_mix",
    "pre_mix",
    "fn_packed",
    "tokens",
    "split_arg",
    "residual_out",
    "post_out",
    "comb_out",
    "layer_input",
    "next_pre",
    "hc_scale",
    "hc_base",
    "norm_weight",
    "partials",
    "counters",
    "hidden_arg",
    "rms_eps",
    "pre_eps",
    "sinkhorn_eps",
    "post_mult",
    "norm_eps",
    "sinkhorn_repeat",
    "tail_token0",
    "quant_out",
    "quant_scale",
    "scale_row_major",
    "map_xcds",
)
MAIN_FIELD_KINDS = (
    "pointer",
    "pointer",
    "pointer",
    "pointer",
    "pointer",
    "pointer",
    "int32_t",
    "int32_t",
    "pointer",
    "pointer",
    "pointer",
    "pointer",
    "pointer",
    "pointer",
    "pointer",
    "pointer",
    "pointer",
    "pointer",
    "int32_t",
    "float",
    "float",
    "float",
    "float",
    "float",
    "int32_t",
    "int32_t",
    "pointer",
    "pointer",
    "uint8_t",
    "int32_t",
)


def _field_types():
    types = {
        "pointer": ir.Type.parse("!llvm.ptr<1>"),
        "int32_t": T.i32,
        "float": T.f32,
        "uint8_t": ir.IntegerType.get_signless(8),
    }
    return [types[k] for k in MAIN_FIELD_KINDS]


def _record_type():
    # FlyDSL 0.5.5 has no native HIP30 aggregate builder. An explicit LLVM
    # record preserves natural pointer/i8 alignment and one 192-byte by-value
    # kernarg, rather than expanding tensor layout descriptors at this boundary.
    return ir.Type.parse("!llvm.struct<(" + ", ".join(map(str, _field_types())) + ")>")


class PackedMainMhc:
    """One naturally aligned native-layout device record, not a descriptor."""

    def __init__(self, value):
        self.value = value

    def __get_ir_types__(self):
        return [self.value.type]

    def __extract_to_ir_values__(self):
        return [self.value]

    @classmethod
    def __construct_from_ir_values__(cls, values, exemplar=None):
        assert len(values) == 1
        return cls(values[0])

    def __c_abi_spec__(self):
        raise TypeError("Device-only HIP30 record")

    def __cache_signature__(self):
        return (type(self), str(self.value.type))

    def field(self, name):
        # Native HIP record fields need an LLVM aggregate accessor, which the
        # public tensor/layout API does not provide in FlyDSL 0.5.5.
        position = MAIN_FIELDS.index(name)
        return llvm.ExtractValueOp(_field_types()[position], self.value, [position]).res


def _pack(values):
    assert len(values) == 30
    value = llvm.UndefOp(_record_type()).res
    for i, (kind, field) in enumerate(zip(MAIN_FIELD_KINDS, values)):
        if kind == "pointer":
            raw = fx.to_llvm_ptr(field)
        else:
            raw = extract_to_ir_values(field)[0]
        value = llvm.InsertValueOp(value, raw, [i]).res
    return PackedMainMhc(value)


def _address(record, field):
    # The native aggregate accessor returns !llvm.ptr; fx.ptrtoint requires a
    # typed FlyDSL pointer. Convert this raw ABI field before tensor views.
    return fx.Int64(llvm.PtrToIntOp(T.i64, record.field(field)).res)


def _raw_view(address, elem, shape, strides):
    pointer = fx.PointerType.get(
        elem.ir_type, address_space=fx.AddressSpace.Global, alignment=16
    )
    return fx.Tensor(
        fx.make_view(
            fx.inttoptr(pointer, buf_base_i64(address)), fx.make_layout(shape, strides)
        )
    )


@flyc.jit
def _wait_wave_lds():
    # FlyDSL 0.5.5 has no typed gfx1250 s_wait_dscnt. CDNA5 ISA 10.11
    # requires completed LDS users before this wave's TDM ring is reused.
    llvm.inline_asm(None, [], "s_wait_dscnt 0", "~{memory}", has_side_effects=True)


def _rcp(value):
    # Float32 division adds quotient correction. The native GPU kernel calls
    # the uncorrected AMD reciprocal; use the installed ROCDL reciprocal API.
    return fx.Float32(fx.rocdl.rcp(T.f32, value.ir_value()))


def _exp(value):
    return fx.exp2(value * fx.Float32(1.4426950408889634))


def _pair_sum(values):
    return (values[0] + values[1]) + (values[2] + values[3])


@cache
def build_native_three(
    device,
    width=HIDDEN,
    repeats=20,
    quantize=True,
    has_post=False,
    identity_pre=False,
    native_hip=True,
    max_clusters=16,
    native_tail=True,
):
    """Cache by device and the full mathematical/layout specialization."""
    assert width == HIDDEN and repeats == 20 and quantize and native_hip
    assert not has_post and not identity_pre

    @fx.struct
    class Staging:
        arena: fx.Array[fx.Uint8, LDS_BYTES, 256]

    @flyc.jit
    def gates(
        total: fx.Tensor,
        scale: fx.Tensor,
        base: fx.Tensor,
        post: fx.Tensor,
        combination: fx.Tensor,
        next_pre: fx.Tensor,
        token0: fx.Int32,
        pre_eps: fx.Float32,
        sink_eps: fx.Float32,
        multiplier: fx.Float32,
        row: fx.Int32,
    ):
        inv = total[row, 24]
        pre_values, post_values, matrix = [], [], []
        for j in range_constexpr(4):
            p = total[row, j] * inv * scale[0] + base[j]
            q = total[row, 4 + j] * inv * scale[1] + base[4 + j]
            pre_values.append(_rcp(fx.Float32(1.0) + _exp(-p)) + pre_eps)
            post_values.append(multiplier * _rcp(fx.Float32(1.0) + _exp(-q)))
        buf_copy_store(
            next_pre,
            token0 + row,
            fx.Vector.from_elements(pre_values, fx.Float32),
            fx.Float32,
            4,
        )
        buf_copy_store(
            post,
            token0 + row,
            fx.Vector.from_elements(post_values, fx.Float32),
            fx.Float32,
            4,
        )
        for h in range_constexpr(4):
            values = [
                total[row, 8 + h * 4 + j] * inv * scale[2] + base[8 + h * 4 + j]
                for j in range_constexpr(4)
            ]
            peak = fx.maxnumf(
                fx.maxnumf(values[0], values[1]), fx.maxnumf(values[2], values[3])
            )
            values = [_exp(v - peak) for v in values]
            inverse = _rcp(_pair_sum(values))
            matrix.append([v * inverse + sink_eps for v in values])
        for j in range_constexpr(4):
            inverse = _rcp(
                _pair_sum([matrix[h][j] for h in range_constexpr(4)]) + sink_eps
            )
            for h in range_constexpr(4):
                matrix[h][j] = matrix[h][j] * inverse
        # Runtime loop, as in main: it avoids expanding nineteen Sinkhorn
        # iterations into a very large code body.
        initial = [
            fx.Vector.from_elements(matrix[h], fx.Float32).ir_value()
            for h in range_constexpr(4)
        ]
        for it, state in range(
            fx.Int32(1), fx.Int32(repeats), fx.Int32(1), init=initial
        ):
            rows = [fx.Vector(state[h]) for h in range_constexpr(4)]
            values = []
            for h in range_constexpr(4):
                inverse = _rcp(_pair_sum(rows[h]) + sink_eps)
                values.append([rows[h][j] * inverse for j in range_constexpr(4)])
            for j in range_constexpr(4):
                inverse = _rcp(
                    _pair_sum([values[h][j] for h in range_constexpr(4)]) + sink_eps
                )
                for h in range_constexpr(4):
                    values[h][j] = values[h][j] * inverse
            initial = yield [
                fx.Vector.from_elements(values[h], fx.Float32).ir_value()
                for h in range_constexpr(4)
            ]
        for h in range_constexpr(4):
            buf_copy_store(
                combination,
                (token0 + row) * 4 + h,
                fx.Vector(initial[h]),
                fx.Float32,
                4,
            )

    @flyc.kernel(known_block_size=(THREADS, 1, 1))
    def mhc_native_three_packed192(record: PackedMainMhc):
        thread = fx.thread_idx.x
        wave, lane = thread // 32, thread % 32
        if const_expr(native_tail):
            tail0 = fx.Int32(record.field("tail_token0"))
            body_blocks = tail0 // TILE
            is_tail = fx.block_idx.x >= body_blocks
            split = is_tail.select((fx.block_idx.x - body_blocks) % 2, fx.Int32(0))
            token0 = is_tail.select(
                tail0 + ((fx.block_idx.x - body_blocks) // 2) * TILE,
                fx.block_idx.x * TILE,
            )
            begin = split * (HIDDEN // 2)
            my_stages = is_tail.select(
                fx.Int32(HIDDEN // (2 * KC * WAVES)), fx.Int32(HIDDEN // (KC * WAVES))
            )
            vecs = is_tail.select(fx.Int32(HIDDEN // 16), fx.Int32(HIDDEN // 8))
        else:
            tail0 = fx.Int32(record.field("tokens"))
            is_tail = fx.Int32(0) != fx.Int32(0)
            split = fx.Int32(0)
            token0 = fx.block_idx.x * TILE
            begin = fx.Int32(0)
            my_stages = fx.Int32(HIDDEN // (KC * WAVES))
            vecs = fx.Int32(HIDDEN // 8)
        tok, half = lane % 16, lane // 16
        tokens = fx.Int32(record.field("tokens"))
        tail_tokens = tokens - tail0
        rms_eps = fx.Float32(record.field("rms_eps"))
        norm_eps = fx.Float32(record.field("norm_eps"))
        pre_eps = fx.Float32(record.field("pre_eps"))
        sink_eps = fx.Float32(record.field("sinkhorn_eps"))
        multiplier = fx.Float32(record.field("post_mult"))

        storage = fx.SharedAllocator().allocate(Staging)
        arena = storage.arena.peek().view(fx.make_layout(LDS_BYTES, 1))
        bf16 = fx.recast_iter(fx.BFloat16, fx.get_iter(arena))
        f32 = fx.recast_iter(fx.Float32, fx.get_iter(arena))
        collapsed = fx.Tensor(
            fx.make_view(
                fx.add_offset(bf16, POOL_BYTES // 2),
                fx.make_layout((TILE, HIDDEN), (HIDDEN + PAD, 1)),
            )
        )
        total = fx.Tensor(
            fx.make_view(
                fx.add_offset(f32, TOTAL_OFFSET // 4),
                fx.make_layout((TILE, 32), (32, 1)),
            )
        )
        residual = _raw_view(
            _address(record, "residual") + token0 * (4 * HIDDEN * 2),
            fx.BFloat16,
            (4, TILE, HIDDEN),
            (HIDDEN, 4 * HIDDEN, 1),
        )
        fn = ptr_buf_tensor(_address(record, "fn_packed"), fx.BFloat16, unit_elems=8)
        previous = ptr_buf_tensor(_address(record, "pre_mix"), fx.Float32)
        weight = ptr_buf_tensor(
            _address(record, "norm_weight"),
            fx.BFloat16,
            unit_elems=8,
            num_records_bytes=HIDDEN * 2,
        )
        output = ptr_buf_tensor(
            _address(record, "layer_input"),
            fx.BFloat16,
            unit_elems=8,
            num_records_bytes=tokens * HIDDEN * 2,
        )
        quant = ptr_buf_tensor(
            _address(record, "quant_out"),
            fx.Uint8,
            unit_elems=16,
            num_records_bytes=tokens * HIDDEN,
        )
        scales = ptr_buf_tensor(
            _address(record, "quant_scale"),
            fx.Uint8,
            unit_elems=4,
            num_records_bytes=tokens * (HIDDEN // 32),
        )
        scale = ptr_buf_tensor(_address(record, "hc_scale"), fx.Float32)
        base = ptr_buf_tensor(_address(record, "hc_base"), fx.Float32)
        post = ptr_buf_tensor(_address(record, "post_out"), fx.Float32, unit_elems=4)
        combination = ptr_buf_tensor(
            _address(record, "comb_out"), fx.Float32, unit_elems=4
        )
        next_pre = ptr_buf_tensor(
            _address(record, "next_pre"), fx.Float32, unit_elems=4
        )
        partials = ptr_buf_tensor(
            _address(record, "partials"), fx.Float32, num_records_bytes=tokens * 32 * 4
        )

        # One full [stream4, token16, KC64] transfer per wave. The typed tiled
        # API derives the native global pitches and the 8-BF16 LDS row pad.
        tile = (4, TILE, KC)
        atom, coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
            fx.rocdl.TensorLoad(cache_modifier=1),
            residual,
            fx.make_layout(tile, (TILE * (KC + PAD), KC + PAD, 1)),
            tile,
            num_warps=1,
        )
        coordinates = fx.zipped_divide(coordinates, tile)[None, (0, 0, None)]
        ring = fx.Tensor(
            fx.make_view(
                fx.add_offset(bf16, wave * STAGES * SLOT),
                fx.make_layout(
                    (tile, STAGES), ((TILE * (KC + PAD), KC + PAD, 1), SLOT)
                ),
            )
        )
        ring_tile, global_tile = fx.rocdl.cdna5.tdm_partition(
            atom, fx.Int32(0), fx.make_layout(1, 1), ring, coordinates
        )
        for stage in range_constexpr(STAGES):
            fx.copy(
                atom,
                global_tile[None, begin // KC + wave + stage * WAVES],
                ring_tile[None, stage],
            )
        pre = [
            [previous[(token0 + lane // 8 + p * 4) * 4 + h] for h in range_constexpr(4)]
            for p in range_constexpr(4)
        ]
        weight_regs = [
            buf_copy_load(weight, begin // 8 + thread + u * THREADS, fx.BFloat16, 8)
            for u in range_constexpr(3)
        ]

        mma = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        initial = [
            fx.Vector.filled(8, 0.0, fx.Float32).ir_value(),
            fx.Vector.filled(8, 0.0, fx.Float32).ir_value(),
            fx.Vector.filled(4, 0.0, fx.Float32).ir_value(),
            fx.Vector.filled(4, 0.0, fx.Float32).ir_value(),
        ]
        for i, state in range(fx.Int32(0), my_stages, fx.Int32(1), init=initial):
            own_col = (wave + fx.Int32(i) * WAVES) * KC
            accumulators = [
                fx.make_rmem_tensor(8, fx.Float32) for h in range_constexpr(2)
            ]
            for h in range_constexpr(2):
                accumulators[h].store(fx.Vector(state[h]))
            sq_r = [fx.Vector(state[2])[p] for p in range_constexpr(4)]
            sq_x = [fx.Vector(state[3])[p] for p in range_constexpr(4)]
            prefetched = []
            for c in range_constexpr(2):
                for h in range_constexpr(4):
                    for op in range_constexpr(3):
                        off = (
                            (((begin + own_col) // 32 + c) * 4 + h) * 3 + op
                        ) * 64 + lane
                        first = buf_copy_load(fn, off, fx.BFloat16, 8)
                        second = buf_copy_load(fn, off + 32, fx.BFloat16, 8)
                        fragment = fx.make_rmem_tensor(16, fx.BFloat16)
                        fragment.store(first.shuffle(second, list(range(16))))
                        prefetched.append(fragment)
            if fx.Int32(i) + STAGES <= my_stages:
                tdm.tensor_wait(STAGES - 1)
            else:
                tdm.tensor_wait(0)
            for p in range_constexpr(4):
                row, col = lane // 8 + p * 4, (lane % 8) * 8
                values = [
                    fx.add_offset(
                        bf16,
                        (wave * STAGES + fx.Int32(i) % STAGES) * SLOT
                        + (h * TILE + row) * (KC + PAD)
                        + col,
                    )
                    .load(T.vec(8, T.bf16))
                    .to(fx.Float32)
                    for h in range_constexpr(4)
                ]
                fold = fx.Vector.filled(8, 0.0, fx.Float32)
                for h in range_constexpr(4):
                    fold = fx.fma(
                        values[h], fx.Vector.filled(8, pre[p][h], fx.Float32), fold
                    )
                rounded = fold.to(
                    fx.BFloat16, rounding_mode=fx.arith.RoundingMode.to_nearest_even
                )
                folded_f32 = rounded.to(fx.Float32)
                # Preserve main's e-then-stream FMA accumulation order.
                for e in range_constexpr(8):
                    for h in range_constexpr(4):
                        sq_r[p] = fx.fma(values[h][e], values[h][e], sq_r[p])
                    sq_x[p] = fx.fma(folded_f32[e], folded_f32[e], sq_x[p])
                fx.add_offset(
                    fx.get_iter(collapsed), row * (HIDDEN + PAD) + own_col + col
                ).store(rounded)
            for c in range_constexpr(2):
                for h in range_constexpr(4):
                    off = (
                        (wave * STAGES + fx.Int32(i) % STAGES) * SLOT
                        + (h * TILE + tok) * (KC + PAD)
                        + c * 32
                        + half * 8
                    )
                    first = fx.add_offset(bf16, off).load(T.vec(8, T.bf16))
                    second = fx.add_offset(bf16, off + 16).load(T.vec(8, T.bf16))
                    activation = fx.make_rmem_tensor(16, fx.BFloat16)
                    activation.store(first.shuffle(second, list(range(16))))
                    for op in range_constexpr(3):
                        target = accumulators[op // 2]
                        fx.gemm(
                            mma,
                            target,
                            prefetched[(c * 4 + h) * 3 + op],
                            activation,
                            target,
                        )
            _wait_wave_lds()
            if fx.Int32(i) + STAGES < my_stages:
                fx.copy(
                    atom,
                    global_tile[
                        None, begin // KC + wave + (fx.Int32(i) + STAGES) * WAVES
                    ],
                    ring_tile[None, fx.Int32(i) % STAGES],
                )
            initial = yield [
                accumulators[0].load().ir_value(),
                accumulators[1].load().ir_value(),
                fx.Vector.from_elements(sq_r, fx.Float32).ir_value(),
                fx.Vector.from_elements(sq_x, fx.Float32).ir_value(),
            ]
        tdm.tensor_wait(0)
        fx.gpu.barrier()
        for u in range_constexpr(3):
            if thread + u * THREADS < vecs:
                fx.add_offset(
                    bf16, (WAVES * TILE * 32 * 4) // 2 + thread * 8 + u * THREADS * 8
                ).store(weight_regs[u])
        c0, c1 = fx.Vector(initial[0]), fx.Vector(initial[1])
        tail = fx.Vector.from_elements(
            [c1[e] + c1[e].shuffle_xor(16, 32) for e in range_constexpr(8)], fx.Float32
        )
        red = (wave * TILE + tok) * 32
        fx.add_offset(f32, red + half * 8).store(c0)
        if lane < 16:
            fx.add_offset(f32, red + 16).store(tail)
        for p in range_constexpr(4):
            raw, folded = fx.Vector(initial[2])[p], fx.Vector(initial[3])[p]
            for shift in (1, 2, 4):
                raw = raw + raw.shuffle_xor(shift, 32)
                folded = folded + folded.shuffle_xor(shift, 32)
            if lane % 8 == 0:
                red = (wave * TILE + lane // 8 + p * 4) * 32
                fx.add_offset(f32, red + 24).store(raw)
                fx.add_offset(f32, red + 25).store(folded)
        fx.gpu.barrier()
        for u in range_constexpr(2):
            index = thread + u * THREADS
            row, col = index // 32, index % 32
            value = fx.Float32(0.0)
            if col < 26:
                for w in range_constexpr(WAVES):
                    value = value + fx.add_offset(
                        f32, (w * TILE + row) * 32 + col
                    ).load(T.f32)
            total[row, col] = value
            if const_expr(native_tail):  # noqa: SIM102
                if is_tail:
                    buf_copy_store(
                        partials,
                        (split * tail_tokens + token0 - tail0 + row) * 32 + col,
                        value,
                        fx.Float32,
                        1,
                        cache_modifier=16,
                    )
        fx.gpu.barrier()
        if const_expr(native_tail):  # noqa: SIM102
            if is_tail:
                # Both halves of a tail tile are resident in one two-WG cluster.
                # Device-coherent buffers and the typed cluster fence/barrier
                # replace main's generation/spin/handoff protocol; no global
                # counter reset or additional workspace is required.
                fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Release)
                cluster.cluster_barrier()
                fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Acquire)
                for u in range_constexpr(2):
                    index = thread + u * THREADS
                    row, col = index // 32, index % 32
                    value = fx.Float32(0.0)
                    for part in range_constexpr(2):
                        value = value + buf_copy_load(
                            partials,
                            (part * tail_tokens + token0 - tail0 + row) * 32 + col,
                            fx.Float32,
                            1,
                            cache_modifier=16,
                        )
                    total[row, col] = value
                fx.gpu.barrier()
        if thread < TILE:
            total[thread, 24] = fx.rsqrt(
                total[thread, 24] * fx.Float32(1.0 / (4 * HIDDEN)) + rms_eps
            )
            total[thread, 25] = fx.rsqrt(
                total[thread, 25] * fx.Float32(1.0 / HIDDEN) + norm_eps
            )
        fx.gpu.barrier()
        if thread < is_tail.select(fx.Int32(TILE // 2), fx.Int32(TILE)):
            gate_row = is_tail.select(split + thread * 2, thread)
            gates(
                total,
                scale,
                base,
                post,
                combination,
                next_pre,
                token0,
                pre_eps,
                sink_eps,
                multiplier,
                gate_row,
            )
        elif thread >= 32:
            row, col, index = fx.Int32(0), fx.Int32(0), fx.Int32(0)
            for linear in range(
                fx.Int32(thread - 32), (TILE // 4) * vecs, fx.Int32(THREADS - 32)
            ):
                group = is_tail.select(
                    fx.Int32(linear) // (HIDDEN // 16),
                    fx.Int32(linear) // (HIDDEN // 8),
                )
                c = is_tail.select(
                    fx.Int32(linear) % (HIDDEN // 16), fx.Int32(linear) % (HIDDEN // 8)
                )
                col = c * 8
                w = (
                    fx.add_offset(bf16, (WAVES * TILE * 32 * 4) // 2 + col)
                    .load(T.vec(8, T.bf16))
                    .to(fx.Float32)
                )
                outputs, codes, exponents = [], [], []
                for u in range_constexpr(4):
                    row = group * 4 + u
                    x = fx.add_offset(
                        fx.get_iter(collapsed), row * (HIDDEN + PAD) + col
                    ).load(T.vec(8, T.bf16))
                    normalized = (x.to(fx.Float32) * total[row, 25]) * w
                    rounded = normalized.to(
                        fx.BFloat16, rounding_mode=fx.arith.RoundingMode.to_nearest_even
                    )
                    peak = fx.Float32(0.0)
                    for e in range_constexpr(8):
                        peak = fx.maxnumf(peak, fx.absf(normalized[e]))
                    peak = fx.maxnumf(
                        peak.to(
                            fx.BFloat16,
                            rounding_mode=fx.arith.RoundingMode.to_nearest_even,
                        ).to(fx.Float32),
                        fx.Float32(1e-10),
                    )
                    for shift in (1, 2):
                        peak = fx.maxnumf(peak, peak.shuffle_xor(shift, 32))
                    bits = (peak * fx.Float32(1.0 / 448.0)).bitcast(fx.Int32)
                    exponent = fx.min(
                        fx.max((bits + 0x7FFFFF) >> 23, fx.Int32(1)), fx.Int32(254)
                    )
                    outputs.append(rounded)
                    codes.append(_packed_mxfp8(rounded, exponent).bitcast(fx.Int32))
                    exponents.append(exponent)
                for u in range_constexpr(4):
                    buf_copy_store(
                        output,
                        (token0 + group * 4 + u) * (HIDDEN // 8) + begin // 8 + c,
                        outputs[u],
                        fx.BFloat16,
                        8,
                    )
                odd = c % 2
                for u in (0, 2):
                    send = [
                        (odd != 0).select(codes[u][d], codes[u + 1][d])
                        for d in range_constexpr(2)
                    ]
                    recv = [v.shuffle_xor(1, 32) for v in send]
                    pair = fx.Vector.from_elements(
                        [
                            (odd != 0).select(recv[0], codes[u][0]),
                            (odd != 0).select(recv[1], codes[u][1]),
                            (odd != 0).select(codes[u + 1][0], recv[0]),
                            (odd != 0).select(codes[u + 1][1], recv[1]),
                        ],
                        fx.Int32,
                    ).bitcast(fx.Uint8)
                    index = (
                        (token0 + group * 4 + u + odd) * HIDDEN + begin + col - odd * 8
                    ) // 16
                    buf_copy_store(quant, index, pair, fx.Uint8, 16)
                for u in range_constexpr(4):
                    exponent = exponents[u]
                    word = exponent
                    for s in (4, 8, 12):
                        word = word | (exponent.shuffle_xor(s, 32) << ((s // 4) * 8))
                    if c % 16 == 0:
                        buf_copy_store(
                            scales,
                            (
                                (token0 + group * 4 + u) * (HIDDEN // 32)
                                + (begin + col) // 32
                            )
                            // 4,
                            fx.Vector.from_elements([word], fx.Int32).bitcast(fx.Uint8),
                            fx.Uint8,
                            4,
                        )

    @flyc.jit
    def launch(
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
        record = _pack(
            (
                residual,
                sublayer,
                post_mix,
                comb_mix,
                pre_mix,
                fn_packed,
                tokens,
                split_arg,
                residual_out,
                post_out,
                comb_out,
                layer_input,
                next_pre,
                hc_scale,
                hc_base,
                norm_weight,
                partials,
                counters,
                hidden_arg,
                rms_eps,
                pre_eps,
                sinkhorn_eps,
                post_mult,
                norm_eps,
                sinkhorn_repeat,
                tail_token0,
                quant_out,
                quant_scale,
                scale_row_major,
                map_xcds,
            )
        )
        if const_expr(native_tail):
            grid = tail_token0 // TILE + 2 * ((tokens - tail_token0 + TILE - 1) // TILE)
        else:
            grid = (tokens + TILE - 1) // TILE
        mhc_native_three_packed192(record).launch(
            grid=(grid, 1, 1),
            block=(THREADS, 1, 1),
            cluster=(2 if native_tail else 1, 1, 1),
            stream=stream,
        )

    launch.main_logical_fields = 30
    launch.expected_main_kernarg_bytes = 192
    launch.native_tail = native_tail
    return launch
