# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete NS32 mHC expressed with FlyDSL APIs and explicit GPU29 arguments.

Each cluster contains the sixteen feature splits. Four wave32 groups cover
two sets of sixteen tokens and two projection source pairs. The caller's
projection workspace is split-major; SQC uses [token-block16, split, token16].
This task-B implementation is selected only in its frozen N512 scope after
independent correctness, complete-call performance and default-path checks.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.rocdl import cluster, tdm_ops as tdm
from flydsl.expr.typing import T
from flydsl._mlir import ir

HIDDEN = 5120
SPLITS = 16
SPLIT_K = 320
POST_PITCH = 328
TILE = 32
PART_FIELDS = 32
LOCAL_PROJECTION_FIELDS = 24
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
)
MAIN_OFFSETS = (
    0,
    8,
    16,
    24,
    32,
    40,
    48,
    52,
    56,
    64,
    72,
    80,
    88,
    96,
    104,
    112,
    120,
    128,
    136,
    140,
    144,
    148,
    152,
    156,
    160,
    164,
    168,
    176,
    184,
)


def _raw_view(pointer, element, count):
    # The native Tensor-call contract guarantees sixteen-byte alignment.
    pointer_type = fx.PointerType.get(
        element.ir_type, address_space=fx.AddressSpace.Global, alignment=16
    )
    typed = fx.inttoptr(pointer_type, fx.Int64(fx.ptrtoint(pointer)))
    view = fx.Tensor(fx.make_view(typed, fx.make_layout(count, 1)))
    return view


def _view(pointer, element, count):
    return fx.rocdl.make_buffer_tensor(
        _raw_view(pointer, element, count),
        num_records_bytes=count * (element.width // 8),
    )


def _vload(tensor, offset, count, element):
    return fx.add_offset(fx.get_iter(tensor), offset).load(
        T.vec(count, element.ir_type)
    )


def _vstore(tensor, offset, value):
    fx.add_offset(fx.get_iter(tensor), offset).store(value)


def _qstore(tensor, offset, value):
    # Store packed FP8 as two i32 words. This preserves the exact output bytes
    # and avoids an unsupported LLVM raw-buffer f8 vector-store legalization.
    words = fx.recast_iter(fx.Uint32, fx.get_iter(tensor))
    fx.add_offset(words, offset // 4).store(value.bitcast(fx.Uint32))


def _part_load(tensor, offset):
    # SE is the coherence domain used by the native clustered partials.
    resource = fx.rocdl.get_buffer_rsrc(fx.get_iter(tensor))
    byte_offset = fx.Int32(offset) * 4
    return fx.Float32(
        fx.rocdl.raw_ptr_buffer_load(
            T.f32, resource, byte_offset, fx.Int32(0), aux=ir.IntegerAttr.get(T.i32, 8)
        )
    )


def _part_store(tensor, offset, value):
    resource = fx.rocdl.get_buffer_rsrc(fx.get_iter(tensor))
    byte_offset = fx.Int32(offset) * 4
    fx.rocdl.raw_ptr_buffer_store(
        value.ir_value(),
        resource,
        byte_offset.ir_value(),
        fx.Int32(0).ir_value(),
        aux=ir.IntegerAttr.get(T.i32, 8),
    )


def _fragment16(tensor, offset, second_stride):
    a = _vload(tensor, offset, 8, fx.BFloat16)
    b = _vload(tensor, offset + second_stride, 8, fx.BFloat16)
    return a.shuffle(b, list(range(16)))


def _select4(vector, index):
    value = vector[0]
    for i in range_constexpr(1, 4):
        value = (index == i).select(vector[i], value)
    return value


def _select_vector4(vectors, index):
    return fx.Vector.from_elements(
        [
            _select4([vectors[i][e] for i in range_constexpr(4)], index)
            for e in range_constexpr(16)
        ],
        fx.Float32,
    )


def _select_pair4(vector, group, parity):
    # Each parity wave uses one of two fixed source orders. Select only the
    # corresponding adjacent pair, preserving native accumulation order.
    first = (0, 2, 1, 3)[group]
    second = (1, 3, 0, 2)[group]
    return (parity == 0).select(vector[first], vector[second])


def _select_pair_vector4(vectors, group, parity, element=fx.Float32):
    return fx.Vector.from_elements(
        [
            _select_pair4([vectors[i][e] for i in range_constexpr(4)], group, parity)
            for e in range_constexpr(16)
        ],
        element,
    )


def _round_bf16(values):
    # Keep the natural typed RNE conversion. Materialize its packed i32 words
    # before any consumer extracts BF16 halves, avoiding per-consumer repacking.
    rounded = values.to(
        fx.BFloat16, rounding_mode=fx.arith.RoundingMode.to_nearest_even
    )
    words = rounded.bitcast(fx.Uint32)
    words = fx.Vector(fx.rocdl.experimental.sched_vgpr(words, soft=True))
    return words.bitcast(fx.BFloat16)


def _round_bf16_input_main(values):
    # Main converts the real nopost input before fold and WMMA consumers.
    # Use the installed FlyDSL conversion API; keep its packed result live.
    words = fx.Vector.from_elements(
        [
            fx.Uint32(fx.rocdl.cvt_pk_bf16_f32(values[e * 2], values[e * 2 + 1]))
            for e in range_constexpr(8)
        ],
        fx.Uint32,
    )
    words = fx.Vector(fx.rocdl.experimental.sched_vgpr(words, soft=True))
    return words.bitcast(fx.BFloat16)


def _bf16_fma(values, coefficient, accumulator):
    # Keep the packed BF16 operand until each scalar FMA consumes it. This
    # exposes the native mixed-FMA opportunity without creating explicit
    # vector FP32 conversions or changing the FP32 accumulation order.
    return fx.Vector.from_elements(
        [
            fx.fma(values[e].to(fx.Float32), coefficient, accumulator[e])
            for e in range_constexpr(16)
        ],
        fx.Float32,
    )



def _stripe_square(values, initial=None):
    # Full-precision post values use four independent vector accumulators.
    if initial is None:
        quad = values.shuffle(values, list(range(4)))
        sums = quad * quad
        start = 1
    else:
        sums = fx.Vector.from_elements(
            [initial[i] for i in range_constexpr(4)], fx.Float32
        )
        start = 0
    for group in range_constexpr(start, 4):
        quad = values.shuffle(values, list(range(group * 4, group * 4 + 4)))
        sums = fx.fma(quad, quad, sums)
    return sums


def _stripe_square_bf16(values, initial=None):
    # Collapsed and nopost residual values are already rounded BF16. Keep
    # that representation until the scalar mixed-FMA consumer, avoiding a
    # separately materialized vector of FP32 conversions.
    if initial is None:
        sums = [
            fx.fma(values[e].to(fx.Float32), values[e].to(fx.Float32), fx.Float32(0.0))
            for e in range_constexpr(4)
        ]
        start = 4
    else:
        sums = [initial[e] for e in range_constexpr(4)]
        start = 0
    for e in range_constexpr(start, 16):
        sums[e % 4] = fx.fma(
            values[e].to(fx.Float32), values[e].to(fx.Float32), sums[e % 4]
        )
    return sums


def _sum_stripes(values):
    return (values[0] + values[1]) + (values[2] + values[3])


def _sum8(values):
    first = [values[i] + values[i + 4] for i in range_constexpr(4)]
    return (first[0] + first[2]) + (first[1] + first[3])


def _sum16(values):
    first = [values[i] + values[i + 8] for i in range_constexpr(8)]
    second = [first[i] + first[i + 4] for i in range_constexpr(4)]
    return (second[0] + second[2]) + (second[1] + second[3])


def _rcp(value):
    return fx.Float32(fx.rocdl.rcp(T.f32, value.ir_value()))


def _exp(value):
    # Native uses V_EXP_F32 directly; conventional fx.exp2 adds an
    # ldexp correction that is absent in the frozen main ISA.
    scaled = value * fx.Float32(1.4426950408889634)
    return fx.Float32(fx.rocdl.exp2(T.f32, scaled.ir_value()))


def _rsq(value):
    # Match main's V_RSQ_F32 approximation without conventional
    # math.rsqrt's denormal input/output correction sequence.
    return fx.Float32(fx.rocdl.rsq(T.f32, value.ir_value()))



def _r07_gate_exp_main(logit, peak, lane):
    # Main scales the sigmoid logit with a negative coefficient. Applying
    # fneg to a NaN logit would change its sign before EXP2. Keep that
    # operand unchanged and select the finite coefficient for each lane.
    input_value = (lane < 16).select(logit - peak, logit)
    coefficient = (lane < 16).select(
        fx.Float32(1.4426950408889634), fx.Float32(-1.4426950408889634)
    )
    scaled = input_value * coefficient
    return fx.Float32(fx.rocdl.exp2(T.f32, scaled.ir_value()))


def _mma(atom, accumulator, activation, packed):
    a = fx.make_rmem_tensor(16, fx.BFloat16)
    b = fx.make_rmem_tensor(16, fx.BFloat16)
    c = fx.make_rmem_tensor(8, fx.Float32)
    a.store(activation)
    b.store(packed)
    c.store(accumulator)
    # Activation rows are logical M; packed projection rows are logical N.
    # Keep that orientation in the atom and in the published M/N fragment.
    fx.gemm(atom, c, a, b, c)
    return c.load()


def _packed_mxfp8(values, exponent):
    result = fx.rocdl.cvt_scalef32_pk8_fp8_bf16(
        T.vec(2, T.i32),
        values.ir_value(),
        (exponent << 23).bitcast(fx.Float32).ir_value(),
    )
    return fx.Vector(result).bitcast(fx.Float8E4M3FN)


@cache
def build_ns32_api(device, quantize=False, has_post=True):
    """Return a raw29 launcher specialized only by device and output scope."""

    # The post-only input tile has a single row-end pad; nopost is unchanged.
    input_pitch = POST_PITCH if has_post else 360

    @fx.struct
    class Staging:
        inputs: fx.Array[fx.BFloat16, TILE * 4 * input_pitch, 16]
        parts: fx.Array[fx.Float32, 2 * TILE * LOCAL_PROJECTION_FIELDS, 16]
        inverse: fx.Array[fx.Float32, 4 * TILE, 16]
        projection: fx.Array[fx.BFloat16, 40 * 1536, 16]
        post_residual: fx.Array[fx.BFloat16, TILE * 4 * POST_PITCH, 16]

    @flyc.jit
    def gates(
        parts: fx.Tensor,
        scale_value: fx.Float32,
        base_value: fx.Float32,
        post: fx.Tensor,
        combination: fx.Tensor,
        next_pre: fx.Tensor,
        row: fx.Int32,
        rows: fx.Int32,
        split: fx.Int32,
        rms_eps: fx.Float32,
        pre_eps: fx.Float32,
        sink_eps: fx.Float32,
        multiplier: fx.Float32,
    ):
        lane = fx.thread_idx.x % 32
        logical = lane ^ (((lane >> 2) & 1) * 3) ^ ((lane >> 1) & 4)
        field = (lane < 16).select(logical + 8, (lane < 24).select(lane - 16, lane))
        values = [
            _part_load(parts, (((split + i) % 16) * rows + row) * 32 + field)
            for i in range_constexpr(16)
        ]
        value = _sum16(values)
        square = fx.Int32(
            fx.rocdl.readlane(
                T.i32,
                value.bitcast(fx.Int32).ir_value(),
                fx.Int32(24).ir_value(),
            )
        ).bitcast(fx.Float32)
        inverse = _rsq(square * fx.Float32(1.0 / (4 * HIDDEN)) + rms_eps)
        value = value * inverse
        value = value * scale_value
        logit = value + base_value
        peak = fx.maxnumf(logit, logit.shuffle_xor(1, 32))
        peak = fx.maxnumf(peak, peak.shuffle_xor(2, 32))
        # Only lanes 0..15 consume the combination exponential; pre/post
        # lanes consume the sigmoid exponential. Their shuffle sets are
        # disjoint, so select the original input before one EXP2 operation.
        if const_expr(has_post):
            exponential = _r07_gate_exp_main(logit, peak, lane)
        else:
            exponential = _r07_gate_exp_main(logit, peak, lane)
        sigmoid = _rcp(exponential + fx.Float32(1.0))
        value = exponential
        total = value + value.shuffle_xor(1, 32)
        total = total + total.shuffle_xor(2, 32)
        value = value * _rcp(total) + sink_eps
        total = value + value.shuffle_xor(7, 32)
        total = total + total.shuffle_xor(15, 32)
        value = value * _rcp(total + sink_eps)
        # Initial pair + nine ordered two-pair iterations + one tail = 20.
        # Disable LLVM unrolling; verify the actual backward branch block.
        for iteration in range(9, unroll=1):
            total = value + value.shuffle_xor(1, 32)
            total = total + total.shuffle_xor(2, 32)
            value = value * _rcp(total + sink_eps)
            total = value + value.shuffle_xor(7, 32)
            total = total + total.shuffle_xor(15, 32)
            value = value * _rcp(total + sink_eps)
            total = value + value.shuffle_xor(1, 32)
            total = total + total.shuffle_xor(2, 32)
            value = value * _rcp(total + sink_eps)
            total = value + value.shuffle_xor(7, 32)
            total = total + total.shuffle_xor(15, 32)
            value = value * _rcp(total + sink_eps)
        total = value + value.shuffle_xor(1, 32)
        total = total + total.shuffle_xor(2, 32)
        value = value * _rcp(total + sink_eps)
        total = value + value.shuffle_xor(7, 32)
        total = total + total.shuffle_xor(15, 32)
        value = value * _rcp(total + sink_eps)
        # Native gates publish after the complete Sinkhorn calculation.
        # These three outputs are disjoint and have no reader until
        # the complete kernel finishes; keep their waits off the loop.
        if (lane >= 16) & (lane < 20):
            next_pre[row * 4 + lane - 16] = sigmoid + pre_eps
        if (lane >= 20) & (lane < 24):
            post[row * 4 + lane - 20] = sigmoid * multiplier
        if lane < 16:
            combination[row * 16 + logical] = value

    @flyc.jit
    def gates_initial(
        parts: fx.Tensor,
        scale_value: fx.Float32,
        base_value: fx.Float32,
        row: fx.Int32,
        rows: fx.Int32,
        split: fx.Int32,
        rms_eps: fx.Float32,
        sink_eps: fx.Float32,
    ):
        lane = fx.thread_idx.x % 32
        logical = lane ^ (((lane >> 2) & 1) * 3) ^ ((lane >> 1) & 4)
        field = (lane < 16).select(logical + 8, (lane < 24).select(lane - 16, lane))
        values = [
            _part_load(parts, (((split + i) % 16) * rows + row) * 32 + field)
            for i in range_constexpr(16)
        ]
        value = _sum16(values)
        square = fx.Int32(
            fx.rocdl.readlane(
                T.i32,
                value.bitcast(fx.Int32).ir_value(),
                fx.Int32(24).ir_value(),
            )
        ).bitcast(fx.Float32)
        inverse = _rsq(square * fx.Float32(1.0 / (4 * HIDDEN)) + rms_eps)
        value = value * inverse
        value = value * scale_value
        logit = value + base_value
        peak = fx.maxnumf(logit, logit.shuffle_xor(1, 32))
        peak = fx.maxnumf(peak, peak.shuffle_xor(2, 32))
        # Only lanes 0..15 consume the combination exponential; pre/post
        # lanes consume the sigmoid exponential. Their shuffle sets are
        # disjoint, so select the original input before one EXP2 operation.
        if const_expr(has_post):
            exponential = _r07_gate_exp_main(logit, peak, lane)
        else:
            exponential = _r07_gate_exp_main(logit, peak, lane)
        sigmoid = _rcp(exponential + fx.Float32(1.0))
        value = exponential
        total = value + value.shuffle_xor(1, 32)
        total = total + total.shuffle_xor(2, 32)
        value = value * _rcp(total) + sink_eps
        total = value + value.shuffle_xor(7, 32)
        total = total + total.shuffle_xor(15, 32)
        value = value * _rcp(total + sink_eps)
        return fx.Vector.from_elements([value, sigmoid], fx.Float32)

    @flyc.jit
    def gates_remaining(
        state,
        post: fx.Tensor,
        combination: fx.Tensor,
        next_pre: fx.Tensor,
        row: fx.Int32,
        pre_eps: fx.Float32,
        sink_eps: fx.Float32,
        multiplier: fx.Float32,
    ):
        lane = fx.thread_idx.x % 32
        logical = lane ^ (((lane >> 2) & 1) * 3) ^ ((lane >> 1) & 4)
        value = state[0]
        sigmoid = state[1]
        # Initial pair + nine ordered two-pair iterations + one tail = 20.
        # Disable LLVM unrolling; verify the actual backward branch block.
        for iteration in range(9, unroll=1):
            total = value + value.shuffle_xor(1, 32)
            total = total + total.shuffle_xor(2, 32)
            value = value * _rcp(total + sink_eps)
            total = value + value.shuffle_xor(7, 32)
            total = total + total.shuffle_xor(15, 32)
            value = value * _rcp(total + sink_eps)
            total = value + value.shuffle_xor(1, 32)
            total = total + total.shuffle_xor(2, 32)
            value = value * _rcp(total + sink_eps)
            total = value + value.shuffle_xor(7, 32)
            total = total + total.shuffle_xor(15, 32)
            value = value * _rcp(total + sink_eps)
        total = value + value.shuffle_xor(1, 32)
        total = total + total.shuffle_xor(2, 32)
        value = value * _rcp(total + sink_eps)
        total = value + value.shuffle_xor(7, 32)
        total = total + total.shuffle_xor(15, 32)
        value = value * _rcp(total + sink_eps)
        # Native gates publish after the complete Sinkhorn calculation.
        # These three outputs are disjoint and have no reader until
        # the complete kernel finishes; keep their waits off the loop.
        if (lane >= 16) & (lane < 20):
            next_pre[row * 4 + lane - 16] = sigmoid + pre_eps
        if (lane >= 20) & (lane < 24):
            post[row * 4 + lane - 20] = sigmoid * multiplier
        if lane < 16:
            combination[row * 16 + logical] = value

    @flyc.kernel(
        known_block_size=(128, 1, 1),
        name=f"mhc_ns32_api_b_q{int(quantize)}_hp{int(has_post)}",
    )
    def kernel(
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
    ):
        # TDM descriptors require raw global VA views rather than resources.
        residual_raw = _raw_view(residual, fx.BFloat16, 512 * 4 * HIDDEN)
        sublayer_raw = _raw_view(sublayer, fx.BFloat16, 512 * HIDDEN)
        residual_out_raw = _raw_view(residual_out, fx.BFloat16, 512 * 4 * HIDDEN)
        residual = _view(residual, fx.BFloat16, 512 * 4 * HIDDEN)
        sublayer = _view(sublayer, fx.BFloat16, 512 * HIDDEN)
        post_mix = _view(post_mix, fx.Float32, 512 * 4)
        comb_mix = _view(comb_mix, fx.Float32, 512 * 16)
        pre_mix = _view(pre_mix, fx.Float32, 512 * 4)
        packed_raw = _raw_view(fn_packed, fx.BFloat16, HIDDEN * 4 * 24 * 2)
        residual_out = _view(residual_out, fx.BFloat16, 512 * 4 * HIDDEN)
        post_out = _view(post_out, fx.Float32, 512 * 4)
        comb_out = _view(comb_out, fx.Float32, 512 * 16)
        layer_input_raw = _raw_view(layer_input, fx.BFloat16, 512 * HIDDEN)
        layer_input = _view(layer_input, fx.BFloat16, 512 * HIDDEN)
        next_pre = _view(next_pre, fx.Float32, 512 * 4)
        scale = _view(hc_scale, fx.Float32, 3)
        base = _view(hc_base, fx.Float32, 24)
        weight = _view(norm_weight, fx.BFloat16, HIDDEN)
        global_parts = _view(partials, fx.Float32, 16 * 512 * 33)
        quant_raw = _raw_view(quant_out, fx.Uint8, 512 * HIDDEN)
        quant = _view(quant_out, fx.Float8E4M3FN, 512 * HIDDEN)
        scales = _view(quant_scale, fx.Uint8, 512 * (HIDDEN // 32))
        scale_words = _view(quant_scale, fx.Uint16, 512 * (HIDDEN // 32) // 2)
        thread = fx.thread_idx.x
        lane = thread % 32
        # The fixed block has four wave32 groups in X order.
        wave = fx.Int32(fx.rocdl.wave_id())
        parity = wave & 1
        local = (wave // 2) * 16 + lane % 16
        half = lane // 16
        split = fx.Int32(fx.rocdl.cluster_workgroup_id_x())
        token0 = (fx.block_idx.x // 16) * TILE
        row = token0 + local
        storage = fx.SharedAllocator().allocate(Staging).peek()
        parts = storage.parts.view(
            fx.make_layout(2 * TILE * LOCAL_PROJECTION_FIELDS, 1)
        )
        square_pairs = storage.inverse.view(fx.make_layout(4 * TILE, 1))
        # Stage the complete input feature tile with four wave-scoped API
        # copies. Padded LDS rows retain sixteen-byte fragment alignment.
        input_shared = storage.inputs.view(fx.make_layout(TILE * 4 * input_pitch, 1))
        # Every collapsed slot replaces only its already-consumed source-zero input.
        collapsed_shared = input_shared
        # BF16 rotates only fully consumed input rows; MXFP8 retains R93.
        if const_expr(has_post):
            collapsed_row = local
            if const_expr(not quantize):
                collapsed_row = collapsed_row + ((local >> 2) & 3) * TILE
        else:
            collapsed_row = local
        projection_shared = storage.projection.view(fx.make_layout(40 * 1536, 1))
        # These epilogue views are consumed only after every projection WMMA.
        # Their disjoint ranges replace dedicated norm/quant LDS allocations.
        hidden_shared = fx.Tensor(
            fx.make_view(
                fx.get_iter(projection_shared), fx.make_layout(TILE * SPLIT_K, 1)
            )
        )
        quant_start = fx.add_offset(
            fx.recast_iter(fx.Uint8, fx.get_iter(projection_shared)), TILE * SPLIT_K * 2
        )
        quant_shared = fx.Tensor(
            fx.make_view(quant_start, fx.make_layout(TILE * SPLIT_K, 1))
        )
        post_shared = storage.post_residual.view(
            fx.make_layout(TILE * 4 * POST_PITCH, 1)
        )
        if const_expr(has_post):
            # Each wave owns one complete residual source. The feature bound
            # remains 320 while the dense LDS row has eight OOB zero columns.
            residual_full = fx.Tensor(
                fx.make_view(
                    fx.add_offset(
                        fx.get_iter(residual_raw), wave * HIDDEN + split * SPLIT_K
                    ),
                    fx.make_layout((512, SPLIT_K), (4 * HIDDEN, 1)),
                )
            )
            input_layout = fx.make_layout((TILE, POST_PITCH), (input_pitch, 1))
            input_atom, input_coords = fx.rocdl.cdna5.make_tiled_tdm_atom(
                fx.rocdl.TensorLoad(),
                residual_full,
                input_layout,
                (TILE, POST_PITCH),
                num_warps=1,
            )
            input_coords = fx.zipped_divide(input_coords, (TILE, POST_PITCH))[
                None, (token0 // TILE, None)
            ]
            input_box = fx.Tensor(
                fx.make_view(
                    fx.add_offset(fx.get_iter(input_shared), wave * TILE * input_pitch),
                    fx.make_layout(
                        ((TILE, POST_PITCH), 1), ((input_pitch, 1), TILE * input_pitch)
                    ),
                )
            )
            input_dst, input_src = fx.rocdl.cdna5.tdm_partition(
                input_atom, fx.Int32(0), fx.make_layout(1, 1), input_box, input_coords
            )
            fx.copy(input_atom, input_src[None, 0], input_dst[None, 0])
        else:
            # Each wave stages one original residual source for all thirty-two
            # tokens. Source-major LDS rows keep adjacent tokens one row apart.
            residual_full = fx.Tensor(
                fx.make_view(
                    fx.add_offset(fx.get_iter(residual_raw), wave * HIDDEN),
                    fx.make_layout((512, HIDDEN), (4 * HIDDEN, 1)),
                )
            )
            input_layout = fx.make_layout((TILE, (64, 5)), (360, (1, 72)))
            input_atom, input_coords = fx.rocdl.cdna5.make_tiled_tdm_atom(
                fx.rocdl.TensorLoad(),
                residual_full,
                input_layout,
                (TILE, SPLIT_K),
                num_warps=1,
            )
            input_coords = fx.zipped_divide(input_coords, (TILE, SPLIT_K))[
                None, (token0 // TILE, None)
            ]
            input_box = fx.Tensor(
                fx.make_view(
                    fx.add_offset(fx.get_iter(input_shared), wave * TILE * 360),
                    fx.make_layout(((TILE, (64, 5)), 1), ((360, (1, 72)), TILE * 360)),
                )
            )
            input_dst, input_src = fx.rocdl.cdna5.tdm_partition(
                input_atom, fx.Int32(0), fx.make_layout(1, 1), input_box, input_coords
            )
            fx.copy(input_atom, input_src[None, split], input_dst[None, 0])
        # Native staging loads the common packed projection tile with TDM.
        # The sublayer is independently streamed by buffer loads below.
        packed_full = fx.Tensor(
            fx.make_view(
                fx.get_iter(packed_raw), fx.make_layout((SPLITS * 40, 1536), (1536, 1))
            )
        )
        packed_layout = fx.make_layout((40, 1536), (1536, 1))
        packed_atom, packed_coords = fx.rocdl.cdna5.make_tiled_tdm_atom(
            fx.rocdl.TensorLoad(), packed_full, packed_layout, (40, 1536), num_warps=4
        )
        packed_coords = fx.zipped_divide(packed_coords, (40, 1536))[None, (split, None)]
        packed_box = fx.Tensor(
            fx.make_view(
                fx.get_iter(projection_shared),
                fx.make_layout(((40, 1536), 1), ((1536, 1), 40 * 1536)),
            )
        )
        packed_dst, packed_src = fx.rocdl.cdna5.tdm_partition(
            packed_atom, wave, fx.make_layout(4, 1), packed_box, packed_coords
        )
        fx.copy(packed_atom, packed_src[None, 0], packed_dst[None, 0])
        pre = _vload(pre_mix, row * 4, 4, fx.Float32)
        if const_expr(has_post):
            post = _vload(post_mix, row * 4, 4, fx.Float32)
            combination = [
                _vload(comb_mix, row * 16 + i * 4, 4, fx.Float32)
                for i in range_constexpr(4)
            ]
        # Preserve the original readonly overlap for other specializations.
        # R07 reads these same weights before its final producer batch and outputs.
        prefetched_norm_weights = []
        norm_segments = (SPLIT_K // 64) if has_post and not quantize else (SPLIT_K // 32)
        if const_expr(not has_post):
            for norm_segment in range_constexpr(norm_segments):
                norm_column = norm_segment * 32 + half * 8
                if const_expr(has_post and not quantize):
                    norm_column = norm_column + parity * (SPLIT_K // 2)
                prefetched_norm_weights.append(
                    [
                        _vload(
                            weight,
                            split * SPLIT_K + norm_column + part * 16,
                            8,
                            fx.BFloat16,
                        )
                        for part in range_constexpr(2)
                    ]
                )
        gate_logical = lane ^ (((lane >> 2) & 1) * 3) ^ ((lane >> 1) & 4)
        gate_field = (lane < 16).select(
            gate_logical + 8, (lane < 24).select(lane - 16, lane)
        )
        gate_scale_index = (lane < 16).select(
            fx.Int32(2), (lane < 20).select(fx.Int32(0), fx.Int32(1))
        )
        gate_scale_value = scale[gate_scale_index]
        gate_base_value = base[fx.min(gate_field, fx.Int32(23))]
        fx.rocdl.sched_barrier(0)
        # Independent readonly prefetches overlap input TDM.
        # Complete all wave transfers before the first LDS read.
        tdm.tensor_wait(0)
        fx.gpu.barrier()
        atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        source_order = [parity, parity + 2, fx.Int32(1) - parity, fx.Int32(3) - parity]
        c_main = fx.Vector.filled(8, 0.0, fx.Float32)
        c_tail = fx.Vector.filled(8, 0.0, fx.Float32)
        raw_square, folded_square = fx.Float32(0.0), fx.Float32(0.0)
        # Preserve each post wave's five already-rounded K32 fragments.
        retained_norm_folded = []
        # Prefetch K chunks 0 through 1 before their stores.
        # Keep inputs packed as BF16 until consumption; the large register tile
        # overlaps independent memory requests without changing operation order.
        prefetched_inputs, prefetched_hidden, prefetched_weights = [], [], []
        for pref_index in range_constexpr(2):
            pref_k = fx.Int32(pref_index + 0) + parity * 5
            pref_column = (
                (pref_k * 32) if has_post else (pref_k // 2) * 72 + (pref_k % 2) * 32
            ) + half * 8
            if const_expr(has_post):
                prefetched_inputs.append(
                    [
                        _fragment16(
                            input_shared,
                            (i * TILE + local) * input_pitch + pref_column,
                            16,
                        )
                        for i in range_constexpr(4)
                    ]
                )
            else:
                # Apply the native parity order to addresses rather than to
                # sixteen independently selected BF16 elements per group.
                prefetched_inputs.append(
                    [
                        _fragment16(
                            input_shared,
                            (source_order[i] * TILE + local) * 360 + pref_column,
                            16,
                        )
                        for i in range_constexpr(4)
                    ]
                )
            if const_expr(has_post):
                prefetched_hidden.append(
                    _fragment16(
                        sublayer,
                        row * HIDDEN + split * SPLIT_K + pref_k * 32 + half * 8,
                        16,
                    )
                )
            group_weights = []
            for pref_group in range_constexpr(4):
                pref_source = source_order[pref_group]
                pref_address = (pref_k * 4 + pref_source) * 1536 + lane * 8
                group_weights.append(
                    [
                        _fragment16(projection_shared, pref_address, 256),
                        _fragment16(projection_shared, pref_address + 512, 256),
                        _fragment16(projection_shared, pref_address + 1024, 256),
                    ]
                )
            prefetched_weights.append(group_weights)
        # Compiler scheduling boundary keeps the complete LDS/buffer
        # prefetch batch before its dependent arithmetic.
        fx.rocdl.sched_barrier(0)
        for k_index in range_constexpr(2):
            # Native parity waves partition K, then both compute all four
            # residual streams in the same source order.
            k = fx.Int32(k_index + 0) + parity * 5
            column = split * SPLIT_K + k * 32 + half * 8
            original = [prefetched_inputs[k_index][i] for i in range_constexpr(4)]
            if const_expr(has_post):
                hidden = prefetched_hidden[k_index]
            folded = fx.Vector.filled(16, 0.0, fx.Float32)
            raw_stripes = [fx.Float32(0.0) for _ in range_constexpr(4)]
            if const_expr(has_post and quantize):
                post_values = [
                    _bf16_fma(
                        hidden,
                        _select_pair4(post, destination, parity),
                        fx.Vector.filled(16, 0.0, fx.Float32),
                    )
                    for destination in range_constexpr(4)
                ]
                for source in range_constexpr(4):
                    post_values = [
                        _bf16_fma(
                            original[source],
                            _select_pair4(combination[source], destination, parity),
                            post_values[destination],
                        )
                        for destination in range_constexpr(4)
                    ]
            for group in range_constexpr(4):
                destination = source_order[group]
                if const_expr(has_post and not quantize):
                    # R07 only: the four destination recurrences are independent.
                    # Keep each hidden/source0..3 FP32 FMA and RNE in its original
                    # order, but consume this destination in the unchanged
                    # post-store/fold/high-tail-low WMMA path before the next one.
                    # Inputs were prefetched before any collapsed input overwrite;
                    # post_shared is separate LDS and is not published until the
                    # original producer WG join. No cross-wave wait is removed.
                    value = _bf16_fma(
                        hidden,
                        _select_pair4(post, group, parity),
                        fx.Vector.filled(16, 0.0, fx.Float32),
                    )
                    for source in range_constexpr(4):
                        value = _bf16_fma(
                            original[source],
                            _select_pair4(combination[source], group, parity),
                            value,
                        )
                    rounded = _round_bf16(value)
                elif const_expr(has_post):
                    value = post_values[group]
                    rounded = _round_bf16(value)
                else:
                    value = original[group].to(fx.Float32)
                    rounded = _round_bf16_input_main(value)
                if const_expr(has_post):
                    raw_stripes = _stripe_square(
                        value, None if group == 0 else raw_stripes
                    )
                else:
                    raw_stripes = _stripe_square(
                        value, None if group == 0 else raw_stripes
                    )
                if const_expr(has_post):
                    for fragment in range_constexpr(2):
                        _vstore(
                            post_shared,
                            (local * 4 + destination) * POST_PITCH
                            + k * 32
                            + half * 8
                            + fragment * 16,
                            rounded.shuffle(
                                rounded, list(range(fragment * 8, fragment * 8 + 8))
                            ),
                        )
                folded = _bf16_fma(rounded, _select_pair4(pre, group, parity), folded)
                # This fragment is no longer needed by later source groups.
                # Consume it now; the high/tail/low WMMA order is unchanged.
                hi, lo, tail = prefetched_weights[k_index][group]
                c_main = _mma(atom, c_main, rounded, hi)
                c_tail = _mma(atom, c_tail, rounded, tail)
                c_main = _mma(atom, c_main, rounded, lo)
            raw_square = raw_square + _sum_stripes(raw_stripes)
            collapsed = _round_bf16(folded)
            if const_expr(has_post):
                retained_norm_folded.append(collapsed)
            folded_square = folded_square + _sum_stripes(_stripe_square_bf16(collapsed))
            for fragment in range_constexpr(2):
                _vstore(
                    collapsed_shared,
                    collapsed_row * input_pitch
                    + ((k * 32) if has_post else (k // 2) * 72 + (k % 2) * 32)
                    + half * 8
                    + fragment * 16,
                    collapsed.shuffle(
                        collapsed, list(range(fragment * 8, fragment * 8 + 8))
                    ),
                )
        # Prefetch K chunks 2 through 3 before their stores.
        # Keep inputs packed as BF16 until consumption; the large register tile
        # overlaps independent memory requests without changing operation order.
        prefetched_inputs, prefetched_hidden, prefetched_weights = [], [], []
        for pref_index in range_constexpr(2):
            pref_k = fx.Int32(pref_index + 2) + parity * 5
            pref_column = (
                (pref_k * 32) if has_post else (pref_k // 2) * 72 + (pref_k % 2) * 32
            ) + half * 8
            if const_expr(has_post):
                prefetched_inputs.append(
                    [
                        _fragment16(
                            input_shared,
                            (i * TILE + local) * input_pitch + pref_column,
                            16,
                        )
                        for i in range_constexpr(4)
                    ]
                )
            else:
                # Apply the native parity order to addresses rather than to
                # sixteen independently selected BF16 elements per group.
                prefetched_inputs.append(
                    [
                        _fragment16(
                            input_shared,
                            (source_order[i] * TILE + local) * 360 + pref_column,
                            16,
                        )
                        for i in range_constexpr(4)
                    ]
                )
            if const_expr(has_post):
                prefetched_hidden.append(
                    _fragment16(
                        sublayer,
                        row * HIDDEN + split * SPLIT_K + pref_k * 32 + half * 8,
                        16,
                    )
                )
            group_weights = []
            for pref_group in range_constexpr(4):
                pref_source = source_order[pref_group]
                pref_address = (pref_k * 4 + pref_source) * 1536 + lane * 8
                group_weights.append(
                    [
                        _fragment16(projection_shared, pref_address, 256),
                        _fragment16(projection_shared, pref_address + 512, 256),
                        _fragment16(projection_shared, pref_address + 1024, 256),
                    ]
                )
            prefetched_weights.append(group_weights)
        # Compiler scheduling boundary keeps the complete LDS/buffer
        # prefetch batch before its dependent arithmetic.
        fx.rocdl.sched_barrier(0)
        for k_index in range_constexpr(2):
            # Native parity waves partition K, then both compute all four
            # residual streams in the same source order.
            k = fx.Int32(k_index + 2) + parity * 5
            column = split * SPLIT_K + k * 32 + half * 8
            original = [prefetched_inputs[k_index][i] for i in range_constexpr(4)]
            if const_expr(has_post):
                hidden = prefetched_hidden[k_index]
            folded = fx.Vector.filled(16, 0.0, fx.Float32)
            raw_stripes = [fx.Float32(0.0) for _ in range_constexpr(4)]
            if const_expr(has_post and quantize):
                post_values = [
                    _bf16_fma(
                        hidden,
                        _select_pair4(post, destination, parity),
                        fx.Vector.filled(16, 0.0, fx.Float32),
                    )
                    for destination in range_constexpr(4)
                ]
                for source in range_constexpr(4):
                    post_values = [
                        _bf16_fma(
                            original[source],
                            _select_pair4(combination[source], destination, parity),
                            post_values[destination],
                        )
                        for destination in range_constexpr(4)
                    ]
            for group in range_constexpr(4):
                destination = source_order[group]
                if const_expr(has_post and not quantize):
                    # R07 only: the four destination recurrences are independent.
                    # Keep each hidden/source0..3 FP32 FMA and RNE in its original
                    # order, but consume this destination in the unchanged
                    # post-store/fold/high-tail-low WMMA path before the next one.
                    # Inputs were prefetched before any collapsed input overwrite;
                    # post_shared is separate LDS and is not published until the
                    # original producer WG join. No cross-wave wait is removed.
                    value = _bf16_fma(
                        hidden,
                        _select_pair4(post, group, parity),
                        fx.Vector.filled(16, 0.0, fx.Float32),
                    )
                    for source in range_constexpr(4):
                        value = _bf16_fma(
                            original[source],
                            _select_pair4(combination[source], group, parity),
                            value,
                        )
                    rounded = _round_bf16(value)
                elif const_expr(has_post):
                    value = post_values[group]
                    rounded = _round_bf16(value)
                else:
                    value = original[group].to(fx.Float32)
                    rounded = _round_bf16_input_main(value)
                if const_expr(has_post):
                    raw_stripes = _stripe_square(
                        value, None if group == 0 else raw_stripes
                    )
                else:
                    raw_stripes = _stripe_square(
                        value, None if group == 0 else raw_stripes
                    )
                if const_expr(has_post):
                    for fragment in range_constexpr(2):
                        _vstore(
                            post_shared,
                            (local * 4 + destination) * POST_PITCH
                            + k * 32
                            + half * 8
                            + fragment * 16,
                            rounded.shuffle(
                                rounded, list(range(fragment * 8, fragment * 8 + 8))
                            ),
                        )
                folded = _bf16_fma(rounded, _select_pair4(pre, group, parity), folded)
                # This fragment is no longer needed by later source groups.
                # Consume it now; the high/tail/low WMMA order is unchanged.
                hi, lo, tail = prefetched_weights[k_index][group]
                c_main = _mma(atom, c_main, rounded, hi)
                c_tail = _mma(atom, c_tail, rounded, tail)
                c_main = _mma(atom, c_main, rounded, lo)
            raw_square = raw_square + _sum_stripes(raw_stripes)
            collapsed = _round_bf16(folded)
            if const_expr(has_post):
                retained_norm_folded.append(collapsed)
            folded_square = folded_square + _sum_stripes(_stripe_square_bf16(collapsed))
            for fragment in range_constexpr(2):
                _vstore(
                    collapsed_shared,
                    collapsed_row * input_pitch
                    + ((k * 32) if has_post else (k // 2) * 72 + (k % 2) * 32)
                    + half * 8
                    + fragment * 16,
                    collapsed.shuffle(
                        collapsed, list(range(fragment * 8, fragment * 8 + 8))
                    ),
                )
        if const_expr(has_post):
            # Same vec8 reads before the final K32 batch and original join.
            # Add producer issue lead without carrying weights through all K chunks.
            for norm_segment in range_constexpr(norm_segments):
                norm_column = norm_segment * 32 + half * 8
                if const_expr(has_post and not quantize):
                    norm_column = norm_column + parity * (SPLIT_K // 2)
                prefetched_norm_weights.append(
                    [
                        _vload(
                            weight,
                            split * SPLIT_K + norm_column + part * 16,
                            8,
                            fx.BFloat16,
                        )
                        for part in range_constexpr(2)
                    ]
                )
        # Prefetch K chunks 4 through 4 before their stores.
        # Keep inputs packed as BF16 until consumption; the large register tile
        # overlaps independent memory requests without changing operation order.
        prefetched_inputs, prefetched_hidden, prefetched_weights = [], [], []
        for pref_index in range_constexpr(1):
            pref_k = fx.Int32(pref_index + 4) + parity * 5
            pref_column = (
                (pref_k * 32) if has_post else (pref_k // 2) * 72 + (pref_k % 2) * 32
            ) + half * 8
            if const_expr(has_post):
                prefetched_inputs.append(
                    [
                        _fragment16(
                            input_shared,
                            (i * TILE + local) * input_pitch + pref_column,
                            16,
                        )
                        for i in range_constexpr(4)
                    ]
                )
            else:
                # Apply the native parity order to addresses rather than to
                # sixteen independently selected BF16 elements per group.
                prefetched_inputs.append(
                    [
                        _fragment16(
                            input_shared,
                            (source_order[i] * TILE + local) * 360 + pref_column,
                            16,
                        )
                        for i in range_constexpr(4)
                    ]
                )
            if const_expr(has_post):
                prefetched_hidden.append(
                    _fragment16(
                        sublayer,
                        row * HIDDEN + split * SPLIT_K + pref_k * 32 + half * 8,
                        16,
                    )
                )
            group_weights = []
            for pref_group in range_constexpr(4):
                pref_source = source_order[pref_group]
                pref_address = (pref_k * 4 + pref_source) * 1536 + lane * 8
                group_weights.append(
                    [
                        _fragment16(projection_shared, pref_address, 256),
                        _fragment16(projection_shared, pref_address + 512, 256),
                        _fragment16(projection_shared, pref_address + 1024, 256),
                    ]
                )
            prefetched_weights.append(group_weights)
        # Compiler scheduling boundary keeps the complete LDS/buffer
        # prefetch batch before its dependent arithmetic.
        fx.rocdl.sched_barrier(0)
        for k_index in range_constexpr(1):
            # Native parity waves partition K, then both compute all four
            # residual streams in the same source order.
            k = fx.Int32(k_index + 4) + parity * 5
            column = split * SPLIT_K + k * 32 + half * 8
            original = [prefetched_inputs[k_index][i] for i in range_constexpr(4)]
            if const_expr(has_post):
                hidden = prefetched_hidden[k_index]
            folded = fx.Vector.filled(16, 0.0, fx.Float32)
            raw_stripes = [fx.Float32(0.0) for _ in range_constexpr(4)]
            if const_expr(has_post and quantize):
                post_values = [
                    _bf16_fma(
                        hidden,
                        _select_pair4(post, destination, parity),
                        fx.Vector.filled(16, 0.0, fx.Float32),
                    )
                    for destination in range_constexpr(4)
                ]
                for source in range_constexpr(4):
                    post_values = [
                        _bf16_fma(
                            original[source],
                            _select_pair4(combination[source], destination, parity),
                            post_values[destination],
                        )
                        for destination in range_constexpr(4)
                    ]
            for group in range_constexpr(4):
                destination = source_order[group]
                if const_expr(has_post and not quantize):
                    # R07 only: the four destination recurrences are independent.
                    # Keep each hidden/source0..3 FP32 FMA and RNE in its original
                    # order, but consume this destination in the unchanged
                    # post-store/fold/high-tail-low WMMA path before the next one.
                    # Inputs were prefetched before any collapsed input overwrite;
                    # post_shared is separate LDS and is not published until the
                    # original producer WG join. No cross-wave wait is removed.
                    value = _bf16_fma(
                        hidden,
                        _select_pair4(post, group, parity),
                        fx.Vector.filled(16, 0.0, fx.Float32),
                    )
                    for source in range_constexpr(4):
                        value = _bf16_fma(
                            original[source],
                            _select_pair4(combination[source], group, parity),
                            value,
                        )
                    rounded = _round_bf16(value)
                elif const_expr(has_post):
                    value = post_values[group]
                    rounded = _round_bf16(value)
                else:
                    value = original[group].to(fx.Float32)
                    rounded = _round_bf16_input_main(value)
                if const_expr(has_post):
                    raw_stripes = _stripe_square(
                        value, None if group == 0 else raw_stripes
                    )
                else:
                    raw_stripes = _stripe_square(
                        value, None if group == 0 else raw_stripes
                    )
                if const_expr(has_post):
                    for fragment in range_constexpr(2):
                        _vstore(
                            post_shared,
                            (local * 4 + destination) * POST_PITCH
                            + k * 32
                            + half * 8
                            + fragment * 16,
                            rounded.shuffle(
                                rounded, list(range(fragment * 8, fragment * 8 + 8))
                            ),
                        )
                folded = _bf16_fma(rounded, _select_pair4(pre, group, parity), folded)
                # This fragment is no longer needed by later source groups.
                # Consume it now; the high/tail/low WMMA order is unchanged.
                hi, lo, tail = prefetched_weights[k_index][group]
                c_main = _mma(atom, c_main, rounded, hi)
                c_tail = _mma(atom, c_tail, rounded, tail)
                c_main = _mma(atom, c_main, rounded, lo)
            raw_square = raw_square + _sum_stripes(raw_stripes)
            collapsed = _round_bf16(folded)
            if const_expr(has_post):
                retained_norm_folded.append(collapsed)
            folded_square = folded_square + _sum_stripes(_stripe_square_bf16(collapsed))
            for fragment in range_constexpr(2):
                _vstore(
                    collapsed_shared,
                    collapsed_row * input_pitch
                    + ((k * 32) if has_post else (k // 2) * 72 + (k % 2) * 32)
                    + half * 8
                    + fragment * 16,
                    collapsed.shuffle(
                        collapsed, list(range(fragment * 8, fragment * 8 + 8))
                    ),
                )
        c_tail = fx.Vector.from_elements(
            [c_tail[e] + c_tail[e].shuffle_xor(8, 32) for e in range_constexpr(8)],
            fx.Float32,
        )
        raw_square = raw_square + raw_square.shuffle_xor(16, 32)
        folded_square = folded_square + folded_square.shuffle_xor(16, 32)
        first_row = (wave // 2) * 16 + half * 8
        for e in range_constexpr(8):
            parts[
                (parity * TILE + first_row + e) * LOCAL_PROJECTION_FIELDS + lane % 16
            ] = c_main[e]
            if (lane & 8) == 0:
                parts[
                    (parity * TILE + first_row + e) * LOCAL_PROJECTION_FIELDS
                    + lane % 16
                    + 16
                ] = c_tail[e]
        if lane < 16:
            # Contiguous pairs avoid the row-strided scalar square stores.
            _vstore(
                square_pairs,
                (parity * TILE + local) * 2,
                fx.Vector.from_elements([raw_square, folded_square], fx.Float32),
            )
        fx.gpu.barrier()
        if const_expr(has_post):
            # Publish 24 live projection fields, without loading local padding.
            for segment in range_constexpr(2):
                dense_publication_vector = thread + segment * 128
                if dense_publication_vector < TILE * 6:
                    dense_publication_row = dense_publication_vector // 6
                    dense_publication_field = (dense_publication_vector % 6) * 4
                    dense_publication_value4 = _vload(
                        parts,
                        dense_publication_row * LOCAL_PROJECTION_FIELDS
                        + dense_publication_field,
                        4,
                        fx.Float32,
                    ) + _vload(
                        parts,
                        (TILE + dense_publication_row) * LOCAL_PROJECTION_FIELDS
                        + dense_publication_field,
                        4,
                        fx.Float32,
                    )
                    _part_store(
                        global_parts,
                        (split * tokens + token0 + dense_publication_row) * 32
                        + dense_publication_field,
                        dense_publication_value4,
                    )
            if thread < TILE:
                # A single wave owns all square pairs and both reserved-zero vectors.
                dense_publication_squares2 = _vload(
                    square_pairs, thread * 2, 2, fx.Float32
                ) + _vload(square_pairs, (TILE + thread) * 2, 2, fx.Float32)
                dense_publication_square4 = fx.Vector.from_elements(
                    [
                        dense_publication_squares2[0],
                        dense_publication_squares2[1],
                        fx.Float32(0.0),
                        fx.Float32(0.0),
                    ],
                    fx.Float32,
                )
                _part_store(
                    global_parts,
                    (split * tokens + token0 + thread) * 32 + 24,
                    dense_publication_square4,
                )
                _part_store(
                    global_parts,
                    (split * tokens + token0 + thread) * 32 + 28,
                    fx.Vector.filled(4, 0.0, fx.Float32),
                )
                dense_publication_sqc = (
                    ((token0 + thread) // 16) * 256 + split * 16 + thread % 16
                )
                _part_store(
                    global_parts,
                    16 * tokens * 32 + dense_publication_sqc,
                    dense_publication_squares2[1],
                )
        if const_expr(has_post):
            post_full = fx.Tensor(
                fx.make_view(
                    fx.add_offset(fx.get_iter(residual_out_raw), split * SPLIT_K),
                    fx.make_layout((512 * 4, SPLIT_K), (HIDDEN, 1)),
                )
            )
            post_layout = fx.make_layout((TILE * 4, POST_PITCH), (POST_PITCH, 1))
            post_atom, post_coords = fx.rocdl.cdna5.make_tiled_tdm_atom(
                fx.rocdl.TensorStore(),
                post_full,
                post_layout,
                (TILE * 4, POST_PITCH),
                num_warps=4,
            )
            post_coords = fx.zipped_divide(post_coords, (TILE * 4, POST_PITCH))[
                None, (token0 // TILE, None)
            ]
            post_box = fx.Tensor(
                fx.make_view(
                    fx.get_iter(post_shared),
                    fx.make_layout(
                        ((TILE * 4, POST_PITCH), 1),
                        ((POST_PITCH, 1), TILE * 4 * POST_PITCH),
                    ),
                )
            )
            post_src, post_dst = fx.rocdl.cdna5.tdm_partition(
                post_atom, wave, fx.make_layout(4, 1), post_box, post_coords
            )
            fx.copy(post_atom, post_src[None, 0], post_dst[None, 0])

        if const_expr(not has_post):
            # Publish 24 live projection fields, without loading local padding.
            for segment in range_constexpr(2):
                dense_publication_vector = thread + segment * 128
                if dense_publication_vector < TILE * 6:
                    dense_publication_row = dense_publication_vector // 6
                    dense_publication_field = (dense_publication_vector % 6) * 4
                    dense_publication_value4 = _vload(
                        parts,
                        dense_publication_row * LOCAL_PROJECTION_FIELDS
                        + dense_publication_field,
                        4,
                        fx.Float32,
                    ) + _vload(
                        parts,
                        (TILE + dense_publication_row) * LOCAL_PROJECTION_FIELDS
                        + dense_publication_field,
                        4,
                        fx.Float32,
                    )
                    _part_store(
                        global_parts,
                        (split * tokens + token0 + dense_publication_row) * 32
                        + dense_publication_field,
                        dense_publication_value4,
                    )
            if thread < TILE:
                # A single wave owns all square pairs and both reserved-zero vectors.
                dense_publication_squares2 = _vload(
                    square_pairs, thread * 2, 2, fx.Float32
                ) + _vload(square_pairs, (TILE + thread) * 2, 2, fx.Float32)
                dense_publication_square4 = fx.Vector.from_elements(
                    [
                        dense_publication_squares2[0],
                        dense_publication_squares2[1],
                        fx.Float32(0.0),
                        fx.Float32(0.0),
                    ],
                    fx.Float32,
                )
                _part_store(
                    global_parts,
                    (split * tokens + token0 + thread) * 32 + 24,
                    dense_publication_square4,
                )
                _part_store(
                    global_parts,
                    (split * tokens + token0 + thread) * 32 + 28,
                    fx.Vector.filled(4, 0.0, fx.Float32),
                )
                dense_publication_sqc = (
                    ((token0 + thread) // 16) * 256 + split * 16 + thread % 16
                )
                _part_store(
                    global_parts,
                    16 * tokens * 32 + dense_publication_sqc,
                    dense_publication_squares2[1],
                )
        fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Release)
        cluster.cluster_barrier()
        # SE stores have completed before the cluster signal; SE loads are
        # coherent at that same cache. Retain a compiler ordering fence.
        fx.memory_fence(syncscope="singlethread", ordering=fx.AtomicOrdering.Acquire)
        if const_expr(has_post and not quantize):
            # R07: all four waves normalize only the K160 interval they produced.
            # The rounded input identity and every multiplication/RNE stay intact.
            # This reuses retained fragments instead of reloading the other half.
            # Match the native even-wave initial gate phase. The gate
            # state is only two FP32 values and has no norm/TDM dependency.
            # Odd waves perform no gate loads or arithmetic. Both branches
            # retain the same complete cluster publication and final waits.
            # Issue independent normalization-square reads before the even-wave
            # gate phase. Keep the original reductions, products and all waits.
            bf16_norm_sqc = [
                _part_load(
                    global_parts,
                    16 * tokens * 32
                    + (row // 16) * 256
                    + ((split + half + i * 2) % 16) * 16
                    + row % 16,
                )
                for i in range_constexpr(8)
            ]
            r07_gate_local = (wave // 2) * 16 + split
            r07_gate_state = fx.Vector.filled(2, 0.0, fx.Float32)
            if parity == 0:
                r07_gate_state = gates_initial(
                    global_parts,
                    gate_scale_value,
                    gate_base_value,
                    token0 + r07_gate_local,
                    tokens,
                    split,
                    rms_eps,
                    sinkhorn_eps,
                )
            bf16_norm_square = _sum8(bf16_norm_sqc)
            bf16_norm_square = bf16_norm_square + bf16_norm_square.shuffle_xor(16, 32)
            bf16_norm_inverse = _rsq(bf16_norm_square * fx.Float32(1.0 / HIDDEN) + norm_eps)
            for segment in range_constexpr(SPLIT_K // 64):
                first_column = parity * (SPLIT_K // 2) + segment * 32 + half * 8
                norm_retained = retained_norm_folded[segment]
                for fragment in range_constexpr(2):
                    column = first_column + fragment * 16
                    folded = norm_retained.shuffle(
                        norm_retained, list(range(fragment * 8, fragment * 8 + 8))
                    ).to(fx.Float32)
                    weights = prefetched_norm_weights[segment][fragment].to(fx.Float32)
                    normalized = folded * bf16_norm_inverse
                    normalized = normalized * weights
                    rounded = _round_bf16(normalized)
                    dense_norm_offset = (
                        wave * (16 * (SPLIT_K // 2))
                        + (lane % 16) * (SPLIT_K // 2)
                        + segment * 32 + half * 8 + fragment * 16
                    )
                    _vstore(hidden_shared, dense_norm_offset, rounded)
            # Pack each 16x160 output box into a private dense LDS region.
            # TDM stores walk packed LDS without de-padding (FlyDSL check).
            # Each wave owns every LDS element of its 16x160 output box.
            # No TDM request reads another wave's K interval. Complete this
            # wave's LDS stores before submitting its independent tensor store.
            # CDNA5 ISA 5.7.1.4 and 10.11.1 require distinct DS/TENSOR waits;
            # the unchanged final tensor_wait completes all output transfers.
            fx.rocdl.s_wait_dscnt(0)
            r07_normalized_full = fx.Tensor(
                fx.make_view(
                    fx.get_iter(layer_input_raw),
                    fx.make_layout((512, HIDDEN), (HIDDEN, 1)),
                )
            )
            r07_normalized_layout = fx.make_layout(
                (16, SPLIT_K // 2), (SPLIT_K // 2, 1)
            )
            r07_normalized_atom, r07_normalized_coords = fx.rocdl.cdna5.make_tiled_tdm_atom(
                fx.rocdl.TensorStore(),
                r07_normalized_full,
                r07_normalized_layout,
                (16, SPLIT_K // 2),
                num_warps=1,
            )
            r07_normalized_coords = fx.zipped_divide(r07_normalized_coords, (16, SPLIT_K // 2))[
                None, (token0 // 16 + wave // 2, None)
            ]
            r07_normalized_box = fx.Tensor(
                fx.make_view(
                    fx.add_offset(
                        fx.get_iter(hidden_shared),
                        wave * (16 * (SPLIT_K // 2)),
                    ),
                    fx.make_layout(
                        ((16, SPLIT_K // 2), 1),
                        ((SPLIT_K // 2, 1), 16 * (SPLIT_K // 2)),
                    ),
                )
            )
            r07_normalized_src, r07_normalized_dst = fx.rocdl.cdna5.tdm_partition(
                r07_normalized_atom,
                fx.Int32(0),
                fx.make_layout(1, 1),
                r07_normalized_box,
                r07_normalized_coords,
            )
            fx.copy(
                r07_normalized_atom,
                r07_normalized_src[None, 0],
                r07_normalized_dst[None, split * 2 + parity],
            )
            if parity == 0:
                gates_remaining(
                    r07_gate_state,
                    post_out,
                    comb_out,
                    next_pre,
                    token0 + r07_gate_local,
                    pre_eps,
                    sinkhorn_eps,
                    post_mult,
                )
        else:
            # Complete gate and norm epilogues run on complementary waves.
            # The original WG barrier joins every norm writer before TDM.
            gate_local = (wave // 2) * 16 + split
            if parity == 0:
                gates(
                    global_parts,
                    gate_scale_value,
                    gate_base_value,
                    post_out,
                    comb_out,
                    next_pre,
                    token0 + gate_local,
                    tokens,
                    split,
                    rms_eps,
                    pre_eps,
                    sinkhorn_eps,
                    post_mult,
                )
            else:
                sqc = [
                    _part_load(
                        global_parts,
                        16 * tokens * 32
                        + (row // 16) * 256
                        + ((split + half + i * 2) % 16) * 16
                        + row % 16,
                    )
                    for i in range_constexpr(8)
                ]
                square = _sum8(sqc)
                square = square + square.shuffle_xor(16, 32)
                inverse = _rsq(square * fx.Float32(1.0 / HIDDEN) + norm_eps)
                # Two parity waves cover complementary 160-feature intervals of
                # each token. Lane pairs (xor16) supply each contiguous 32-value MXFP8
                # group, preserving BF16 rounding before peak and quantization.
                scale_exponents = []
                for segment in range_constexpr(SPLIT_K // 32):
                    first_column = segment * 32 + half * 8
                    rounded_groups = []
                    peak = fx.Float32(0.0)
                    for fragment in range_constexpr(2):
                        column = first_column + fragment * 16
                        if const_expr(has_post and segment >= SPLIT_K // 64):
                            # Odd norm waves produced K chunks 5..9 in this lane.
                            norm_retained = retained_norm_folded[segment - SPLIT_K // 64]
                            folded = norm_retained.shuffle(
                                norm_retained,
                                list(range(fragment * 8, fragment * 8 + 8)),
                            ).to(fx.Float32)
                        else:
                            folded = _vload(
                                collapsed_shared,
                                collapsed_row * input_pitch
                                + (
                                    column
                                    if has_post
                                    else (column // 64) * 72 + column % 64
                                ),
                                8,
                                fx.BFloat16,
                            ).to(fx.Float32)
                        weights = prefetched_norm_weights[segment][fragment].to(fx.Float32)
                        normalized = folded * inverse
                        normalized = normalized * weights
                        if const_expr(quantize and has_post):
                            for e in range_constexpr(8):
                                peak = fx.maxnumf(peak, fx.absf(normalized[e]))
                        rounded = _round_bf16(normalized)
                        rounded_groups.append(rounded)
                        offset = row * HIDDEN + split * SPLIT_K + column
                        _vstore(hidden_shared, local * SPLIT_K + column, rounded)
                    if const_expr(quantize):
                        if const_expr(has_post):
                            # Consume each normalized fragment at production;
                            # both lanes still form the same 32-value MXFP8 group.
                            peak = fx.maxnumf(peak, peak.shuffle_xor(16, 32))
                        else:
                            peak = fx.Float32(0.0)
                            for fragment in range_constexpr(2):
                                rounded_f32 = rounded_groups[fragment].to(fx.Float32)
                                for e in range_constexpr(8):
                                    peak = fx.maxnumf(peak, fx.absf(rounded_f32[e]))
                            peak = fx.maxnumf(peak, peak.shuffle_xor(16, 32))
                        if const_expr(has_post):
                            # BF16 RNE crosses mantissa 0x60 only above the FP32
                            # midpoint 0x608000; the even tie stays in this bin.
                            bits = peak.bitcast(fx.Int32)
                            exponent = fx.max(((bits + 0x1F7FFF) >> 23) - 8, fx.Int32(85))
                            # Largest finite FP32 values can round to BF16 infinity.
                            exponent = (bits >= fx.Int32(0x7F7F8000)).select(
                                fx.Int32(254), exponent
                            )
                        else:
                            peak = fx.maxnumf(peak, fx.Float32(1e-10))
                            bits = (peak * fx.Float32(1.0 / 448.0)).bitcast(fx.Int32)
                            exponent = fx.min(
                                fx.max((bits + 0x7FFFFF) >> 23, fx.Int32(1)), fx.Int32(254)
                            )
                        for fragment in range_constexpr(2):
                            column = first_column + fragment * 16
                            offset = row * HIDDEN + split * SPLIT_K + column
                            _qstore(
                                quant_shared,
                                local * SPLIT_K + column,
                                _packed_mxfp8(rounded_groups[fragment], exponent),
                            )
                        scale_exponents.append(exponent)
                if const_expr(quantize):
                    if half == 0:
                        packed_scales = [
                            (
                                scale_exponents[2 * pair]
                                | (scale_exponents[2 * pair + 1] << 8)
                            ).to(fx.Uint16)
                            for pair in range_constexpr(5)
                        ]
                        scale_offset = (row * (HIDDEN // 32) + split * (SPLIT_K // 32)) // 2
                        _vstore(
                            scale_words,
                            scale_offset,
                            fx.Vector.from_elements(packed_scales[:4], fx.Uint16),
                        )
                        scale_words[scale_offset + 4] = packed_scales[4]
                # Each odd wave owns all columns of a disjoint sixteen-row
                # output tile. Finish only its writes, then overlap its
                # one-wave TDM submission with the complementary gates.
                fx.rocdl.s_wait_dscnt(0)
                normalized_full = fx.Tensor(
                    fx.make_view(
                        fx.get_iter(layer_input_raw),
                        fx.make_layout((512, HIDDEN), (HIDDEN, 1)),
                    )
                )
                normalized_layout = fx.make_layout((16, SPLIT_K), (SPLIT_K, 1))
                normalized_atom, normalized_coords = fx.rocdl.cdna5.make_tiled_tdm_atom(
                    fx.rocdl.TensorStore(),
                    normalized_full,
                    normalized_layout,
                    (16, SPLIT_K),
                    num_warps=1,
                )
                normalized_coords = fx.zipped_divide(normalized_coords, (16, SPLIT_K))[
                    None, (token0 // 16 + wave // 2, None)
                ]
                normalized_box = fx.Tensor(
                    fx.make_view(
                        fx.add_offset(
                            fx.get_iter(hidden_shared), (wave // 2) * 16 * SPLIT_K
                        ),
                        fx.make_layout(((16, SPLIT_K), 1), ((SPLIT_K, 1), 16 * SPLIT_K)),
                    )
                )
                normalized_src, normalized_dst = fx.rocdl.cdna5.tdm_partition(
                    normalized_atom,
                    fx.Int32(0),
                    fx.make_layout(1, 1),
                    normalized_box,
                    normalized_coords,
                )
                fx.copy(
                    normalized_atom, normalized_src[None, 0], normalized_dst[None, split]
                )
                if const_expr(quantize):
                    quant_full = fx.Tensor(
                        fx.make_view(
                            fx.get_iter(quant_raw),
                            fx.make_layout((512, HIDDEN), (HIDDEN, 1)),
                        )
                    )
                    quant_layout = fx.make_layout((16, SPLIT_K), (SPLIT_K, 1))
                    quant_atom, quant_coords = fx.rocdl.cdna5.make_tiled_tdm_atom(
                        fx.rocdl.TensorStore(),
                        quant_full,
                        quant_layout,
                        (16, SPLIT_K),
                        num_warps=1,
                    )
                    quant_coords = fx.zipped_divide(quant_coords, (16, SPLIT_K))[
                        None, (token0 // 16 + wave // 2, None)
                    ]
                    quant_box = fx.Tensor(
                        fx.make_view(
                            fx.add_offset(
                                fx.get_iter(quant_shared), (wave // 2) * 16 * SPLIT_K
                            ),
                            fx.make_layout(
                                ((16, SPLIT_K), 1), ((SPLIT_K, 1), 16 * SPLIT_K)
                            ),
                        )
                    )
                    quant_src, quant_dst = fx.rocdl.cdna5.tdm_partition(
                        quant_atom,
                        fx.Int32(0),
                        fx.make_layout(1, 1),
                        quant_box,
                        quant_coords,
                    )
                    fx.copy(quant_atom, quant_src[None, 0], quant_dst[None, split])
        tdm.tensor_wait(0)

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
        stream: fx.Stream,
    ):
        if const_expr(has_post):
            kernel(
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
                value_attrs={
                    "llvm.denormal_fpenv": ir.Attribute.parse(
                        "#llvm.denormal_fpenv<"
                        "default_output_mode = preservesign, "
                        "default_input_mode = preservesign, "
                        "float_output_mode = preservesign, "
                        "float_input_mode = preservesign>"
                    ),
                },
            ).launch(
                grid=(((tokens + 31) // 32) * 16, 1, 1),
                block=(128, 1, 1),
                cluster=(16, 1, 1),
                stream=stream,
            )
        else:
            kernel(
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
                value_attrs={
                    "llvm.denormal_fpenv": ir.Attribute.parse(
                        "#llvm.denormal_fpenv<"
                        "default_output_mode = preservesign, "
                        "default_input_mode = preservesign, "
                        "float_output_mode = preservesign, "
                        "float_input_mode = preservesign>"
                    ),
                },
            ).launch(
                grid=(((tokens + 31) // 32) * 16, 1, 1),
                block=(128, 1, 1),
                cluster=(16, 1, 1),
                stream=stream,
            )

    # Prefer scalar coefficient broadcasts over SLP-created pairs, preserving
    # all operation order and rounding while reducing duplicated live values.
    launch.compile_hints = {
        "llvm_options": {
            "slp-threshold": 100000,
            "amdgpu-kernarg-preload": True,
            "amdgpu-kernarg-preload-count": 16,
        }
    }
    if has_post:
        # Native post kernels use dependency mode 2. Ask the backend to
        # own both the relaxed mode and its software hazard protection.
        # Preserve all source arithmetic, memory waits and publication joins.
        # R03 keeps its original compilation options and launch object.
        launch.compile_hints["llvm_options"]["amdgpu-expert-scheduling-mode"] = True
    launch.gpu_argument_count = 29
    launch.source_implementation = "FlyDSL API"
    return launch
