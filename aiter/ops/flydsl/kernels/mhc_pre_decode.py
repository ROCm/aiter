# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Wave32 delayed mHC projection, Sinkhorn gates and normalized pre-mix."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.rocdl import cluster
from flydsl.expr.rocdl import tdm_ops as tdm
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)


def _fragment(tensor, offset, spacing):
    pointer = fx.get_iter(tensor)
    first = fx.add_offset(pointer, offset).load(T.vec(8, T.bf16))
    second = fx.add_offset(pointer, offset + spacing).load(T.vec(8, T.bf16))
    registers = fx.make_rmem_tensor(16, fx.BFloat16)
    registers.store(first.shuffle(second, list(range(16))))
    return registers


def _normalize_gate(value, denominator):
    # Typed Float32 division emits full division fixups in the scope ISA.
    # Use the existing ROCDL reciprocal for finite positive gate denominators.
    reciprocal = fx.Float32(fx.rocdl.rcp(T.f32, denominator.ir_value()))
    return value * reciprocal


def _rounded(value):
    bits = value.bitcast(fx.Int32)
    even = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return even.bitcast(fx.Float32)


@flyc.jit
def _block_sum(total, thread, partials):
    for offset in (16, 8, 4, 2, 1):
        total = total + total.shuffle_xor(offset, 32)
    if thread % 32 == 0:
        partials[thread // 32] = total
    fx.gpu.barrier()
    total = partials[0]
    for index in range_constexpr(1, 8):
        total = total + partials[index]
    return total


@flyc.jit
def _wait_wave_lds():
    # FlyDSL 0.5.5 exposes legacy s_waitcnt but no gfx1250 s_wait_dscnt.
    # The slot belongs to this wave; CDNA5 ISA 10.11 requires completion of
    # LDS reads before TDM overwrites it. The memory clobber prevents compiler
    # motion of LDS accesses across the wait without a workgroup barrier.
    llvm.inline_asm(None, [], "s_wait_dscnt 0", "~{memory}", has_side_effects=True)


def _packed_mxfp8(values, exponent):
    # Vector.to(Float8E4M3FN) expands the eight conversions. FlyDSL 0.5.5 has
    # no typed pk8 conversion; CDNA5 ISA 15.14 and IntrinsicsAMDGPU.td define
    # this single-instruction BF16 -> FP8 conversion with the E8M0 divisor.
    result = llvm.call_intrinsic(
        T.vec(2, T.i32),
        "llvm.amdgcn.cvt.scalef32.pk8.fp8.bf16",
        [
            values.to(fx.BFloat16).ir_value(),
            (exponent << 23).bitcast(fx.Float32).ir_value(),
        ],
        [],
        [],
    )
    return fx.Vector(result).bitcast(fx.Float8E4M3FN)


@cache
def _build_matrix16(
    device,
    width,
    repeats,
    quantize,
    fuse_post,
    splits,
    prefill=False,
    scope="full",
    large=False,
):

    @fx.struct
    class Staging:
        inputs: fx.Array[fx.BFloat16, 28800, 16]
        collapsed: fx.Array[fx.BFloat16, 6144, 16]
        partials: fx.Array[fx.Float32, 2720, 16]
        norms: fx.Array[fx.Float32, 32, 16]
        gate_totals: fx.Array[fx.Float32, 576, 16]
        cached_scale: fx.Array[fx.Float32, 3, 16]
        cached_base: fx.Array[fx.Float32, 24, 16]

    @flyc.jit
    def mhc_lane_gates(
        g_parts: fx.Tensor,
        g_scale: fx.Tensor,
        g_base: fx.Tensor,
        g_post: fx.Tensor,
        g_comb: fx.Tensor,
        g_pre: fx.Tensor,
        g_epsilon: fx.Float32,
        g_pre_eps: fx.Float32,
        g_sink_eps: fx.Float32,
        g_multiplier: fx.Float32,
        g_local: fx.Int32,
        g_token: fx.Int32,
    ):
        # Sixteen lanes represent one 4x4 matrix. XOR 1/2 reduces
        # columns within a row; XOR 4/8 reduces rows within a column.
        g_lane = fx.thread_idx.x % 16
        g_row = g_lane // 4
        g_column = g_lane % 4
        g_square = g_parts[g_local, 32]
        g_rms = fx.rsqrt(g_square * fx.Float32(1.0 / (4 * width)) + g_epsilon)
        if g_row == 0:
            g_before = (
                g_parts[g_local, g_column] * g_rms * g_scale[0] + g_base[g_column]
            )
            g_after = (
                g_parts[g_local, 4 + g_column] * g_rms * g_scale[1]
                + g_base[4 + g_column]
            )
            g_pre[g_token, g_column] = (
                _normalize_gate(fx.Float32(1.0), fx.exp(-g_before) + 1.0) + g_pre_eps
            )
            g_post[g_token, g_column] = _normalize_gate(
                g_multiplier, fx.exp(-g_after) + 1.0
            )
        g_projection = g_parts[g_local, 8 + g_lane]
        if g_row >= 2:
            g_projection = g_projection + g_parts[g_local, 16 + g_lane]
        g_logit = g_projection * g_rms * g_scale[2] + g_base[8 + g_lane]
        g_peak = fx.maxnumf(g_logit, g_logit.shuffle_xor(1, 32))
        g_peak = fx.maxnumf(g_peak, g_peak.shuffle_xor(2, 32))
        g_value = fx.exp(g_logit - g_peak)
        g_total = g_value + g_value.shuffle_xor(1, 32)
        g_total = g_total + g_total.shuffle_xor(2, 32)
        g_value = _normalize_gate(g_value, g_total) + g_sink_eps
        g_total = g_value + g_value.shuffle_xor(4, 32)
        g_total = g_total + g_total.shuffle_xor(8, 32)
        g_value = _normalize_gate(g_value, g_total + g_sink_eps)
        for g_iteration in range_constexpr(repeats - 1):
            g_total = g_value + g_value.shuffle_xor(1, 32)
            g_total = g_total + g_total.shuffle_xor(2, 32)
            g_value = _normalize_gate(g_value, g_total + g_sink_eps)
            g_total = g_value + g_value.shuffle_xor(4, 32)
            g_total = g_total + g_total.shuffle_xor(8, 32)
            g_value = _normalize_gate(g_value, g_total + g_sink_eps)
        g_comb[g_token, g_lane] = g_value

    @flyc.kernel(known_block_size=(160, 1, 1))
    def mhc_wmma_tdm_wave(
        residual: fx.Tensor,
        packed: fx.Tensor,
        global_parts: fx.Tensor,
        previous: fx.Tensor,
        collapsed: fx.Tensor,
        rows: fx.Int32,
        original: fx.Tensor,
        hidden: fx.Tensor,
        previous_post: fx.Tensor,
        previous_comb: fx.Tensor,
        sums: fx.Tensor,
        scale: fx.Tensor,
        base: fx.Tensor,
        post: fx.Tensor,
        comb: fx.Tensor,
        pre: fx.Tensor,
        weight: fx.Tensor,
        output: fx.Tensor,
        quant: fx.Tensor,
        scales: fx.Tensor,
        epsilon: fx.Float32,
        pre_eps: fx.Float32,
        sink_eps: fx.Float32,
        multiplier: fx.Float32,
        norm_eps: fx.Float32,
    ):
        thread = fx.thread_idx.x
        lane = thread % 32
        wave = fx.Int32(fx.rocdl.wave_id())
        half = lane // 16
        split = fx.block_idx.x
        base_row = fx.block_idx.y * 16
        storage = fx.SharedAllocator().allocate(Staging)
        raw_inputs = storage.inputs.peek().view(fx.make_layout(28800, 1))
        folded_shared = storage.collapsed.peek().view(fx.make_layout(6144, 1))
        partials = storage.partials.peek().view(
            fx.make_layout((16, 5, 34), (170, 34, 1))
        )
        norms = storage.norms.peek().view(fx.make_layout((2, 16, 1), (16, 1, 1)))
        gate_totals = storage.gate_totals.peek().view(fx.make_layout((16, 36), (36, 1)))
        cached_scale = storage.cached_scale.peek().view(fx.make_layout(3, 1))
        cached_base = storage.cached_base.peek().view(fx.make_layout(24, 1))
        # Existing workgroup and cluster joins precede the gate consumers.
        if thread < 3:
            cached_scale[thread] = scale[thread]
        if thread < 24:
            cached_base[thread] = base[thread]
        residual_buffer = ptr_buf_tensor(residual, fx.BFloat16, unit_elems=8)
        packed_buffer = ptr_buf_tensor(packed, fx.BFloat16, unit_elems=8)

        # A single 2D request treats residual as [token*4, H]. For KC32,
        # pad every four physical rows (256 bytes), retaining vector alignment.
        descriptor = tdm.make_tensor_descriptor_2d(
            original if const_expr(fuse_post) else residual,
            raw_inputs,
            global_offset=(
                fx.arith.index_cast(T.index, (base_row * 4).ir_value()),
                fx.arith.index_cast(T.index, (split * 320 + wave * 64).ir_value()),
            ),
            tensor_shape=(64, width),
            strides=(width, 1),
            tile_shape=(64, 64),
            elem_bytes=2,
            pad_interval=64,
            pad_amount=8,
            num_warps=1,
            lds_byte_offset=fx.arith.index_cast(T.index, (wave * 11520).ir_value()),
            oob_outer_bound=(rows * 4).ir_value(),
        )
        tdm.tensor_load_2d(descriptor, cache_policy=1)
        if const_expr(fuse_post):
            descriptor = tdm.make_tensor_descriptor_2d(
                hidden,
                raw_inputs,
                global_offset=(
                    fx.arith.index_cast(T.index, base_row.ir_value()),
                    fx.arith.index_cast(T.index, (split * 320 + wave * 64).ir_value()),
                ),
                tensor_shape=(16, width),
                strides=(width, 1),
                tile_shape=(16, 64),
                elem_bytes=2,
                pad_interval=64,
                pad_amount=8,
                num_warps=1,
                lds_byte_offset=fx.arith.index_cast(
                    T.index, (wave * 11520 + 9216).ir_value()
                ),
                oob_outer_bound=rows.ir_value(),
            )
            tdm.tensor_load_2d(descriptor, cache_policy=1)
        # Overlap packed-weight loads with the independent TDM requests.
        prefetched = []
        for column_part in range_constexpr(2):
            for source in range_constexpr(4):
                for operand in range_constexpr(3):
                    offset = (
                        ((split * 10 + wave * 2 + column_part) * 4 + source) * 1536
                        + half * 128
                        + lane % 16 * 8
                        + operand * 512
                    )
                    first = buf_copy_load(packed_buffer, offset // 8, fx.BFloat16, 8)
                    second = buf_copy_load(
                        packed_buffer, (offset + 256) // 8, fx.BFloat16, 8
                    )
                    value = fx.make_rmem_tensor(16, fx.BFloat16)
                    value.store(first.shuffle(second, list(range(16))))
                    prefetched.append(value)
        tdm.tensor_wait(0)
        rnorm, xnorm = [], []
        for part in range_constexpr(4):
            local = lane // 8 + part * 4
            row = base_row + local
            valid = row < rows
            safe = valid.select(row, fx.Int32(0))
            local_column = lane % 8 * 8
            column = wave * 64 + local_column
            address = wave * 5760 + local * 288 + local_column
            total, folded_total = fx.Float32(0.0), fx.Float32(0.0)
            if valid:
                inputs = []
                for source in range_constexpr(4):
                    inputs.append(
                        fx.add_offset(fx.get_iter(raw_inputs), address + source * 72)
                        .load(T.vec(8, T.bf16))
                        .to(fx.Float32)
                    )
                if const_expr(fuse_post):
                    hidden_values = (
                        fx.add_offset(
                            fx.get_iter(raw_inputs),
                            wave * 5760
                            + 4608
                            + local * 64
                            + local // 1 * 8
                            + local_column,
                        )
                        .load(T.vec(8, T.bf16))
                        .to(fx.Float32)
                    )
                fold = fx.Vector.filled(8, 0.0, fx.Float32)
                squares = fx.Vector.filled(8, 0.0, fx.Float32)
                for source in range_constexpr(4):
                    if const_expr(fuse_post):
                        mixed = fx.fma(
                            hidden_values,
                            fx.Vector.filled(
                                8, previous_post[safe, source], fx.Float32
                            ),
                            inputs[0] * previous_comb[safe, 0, source],
                        )
                        for origin in range_constexpr(1, 4):
                            mixed = fx.fma(
                                inputs[origin],
                                fx.Vector.filled(
                                    8, previous_comb[safe, origin, source], fx.Float32
                                ),
                                mixed,
                            )
                        rounded = mixed.to(fx.BFloat16)
                        fx.add_offset(
                            fx.get_iter(raw_inputs), address + source * 72
                        ).store(rounded)
                        if valid:
                            buf_copy_store(
                                residual_buffer,
                                ((row * 4 + source) * width + split * 320 + column)
                                // 8,
                                rounded,
                                fx.BFloat16,
                                8,
                                cache_modifier=1,
                            )
                    else:
                        rounded = inputs[source].to(fx.BFloat16)
                    values = rounded.to(fx.Float32)
                    squares = fx.fma(values, values, squares)
                    fold = fold + values * previous[safe, source]
                fold = fold.to(fx.BFloat16).to(fx.Float32)
                folded_address = local * 384 + (column ^ ((local % 16) * 8))
                fx.add_offset(fx.get_iter(folded_shared), folded_address).store(
                    fold.to(fx.BFloat16)
                )
                for item in range_constexpr(8):
                    total = total + squares[item]
                    folded_total = fx.fma(fold[item], fold[item], folded_total)
            for shift in (4, 2, 1):
                total = total + total.shuffle_xor(shift, 32)
                folded_total = folded_total + folded_total.shuffle_xor(shift, 32)
            rnorm.append(total)
            xnorm.append(folded_total)
        # The DMA slot is wave-private; only its LDS users must finish.
        _wait_wave_lds()
        local_row = lane % 16
        row = base_row + local_row
        atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        accumulators = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(2)]
        for target in range_constexpr(2):
            accumulators[target].store(fx.Vector.filled(8, 0.0, fx.Float32))
        for column_part in range_constexpr(2):
            for source in range_constexpr(4):
                address = (
                    wave * 5760
                    + local_row * 288
                    + source * 72
                    + column_part * 32
                    + half * 8
                )
                first = fx.add_offset(fx.get_iter(raw_inputs), address).load(
                    T.vec(8, T.bf16)
                )
                second = fx.add_offset(fx.get_iter(raw_inputs), address + 16).load(
                    T.vec(8, T.bf16)
                )
                activation = fx.make_rmem_tensor(16, fx.BFloat16)
                activation.store(first.shuffle(second, list(range(16))))
                for operand in range_constexpr(3):
                    weights = prefetched[(column_part * 4 + source) * 3 + operand]
                    fx.gemm(
                        atom,
                        accumulators[operand // 2],
                        weights,
                        activation,
                        accumulators[operand // 2],
                    )
        for item in range_constexpr(8):
            partials[local_row, wave, half * 8 + item] = accumulators[0].load()[item]
            partials[local_row, wave, 16 + half * 8 + item] = accumulators[1].load()[
                item
            ]
        for part in range_constexpr(4):
            if lane % 8 == 0:
                local = lane // 8 + part * 4
                partials[local, wave, 32] = rnorm[part]
                partials[local, wave, 33] = xnorm[part]
        fx.gpu.barrier()
        # Adjacent threads publish adjacent float4 vectors after the LDS
        # transpose. This avoids one scattered projection store per token lane.
        publish_row = thread // 9
        publish_column = thread % 9 * 4
        if (publish_row < 16) & (base_row + publish_row < rows):
            published = []
            for item in range_constexpr(4):
                value = fx.Float32(0.0)
                for other in range_constexpr(5):
                    if publish_column < 32:
                        value = (
                            value + partials[publish_row, other, publish_column + item]
                        )
                    else:
                        if const_expr(item < 2):
                            value = value + partials[publish_row, other, 32 + item]
                published.append(value)
            address = ((base_row + publish_row) * 16 + split) * 36 + publish_column
            fx.add_offset(fx.get_iter(global_parts), address).store(
                fx.Vector.from_elements(published, fx.Float32)
            )

        # Publish the disjoint projection and normalize_norm partials before the cluster join.
        fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Release)
        cluster.cluster_barrier()
        fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Acquire)
        base_row = fx.block_idx.y * 16
        if thread < 64:
            parallel_norm_local = thread // 4
            parallel_norm_token = base_row + parallel_norm_local
            if parallel_norm_token < rows:
                parallel_norm_square = fx.Float32(0.0)
                for parallel_norm_step in range_constexpr(4):
                    parallel_norm_split = thread % 4 + parallel_norm_step * 4
                    parallel_norm_square = (
                        parallel_norm_square
                        + global_parts[parallel_norm_token, parallel_norm_split, 33]
                    )
                parallel_norm_square = (
                    parallel_norm_square + parallel_norm_square.shuffle_xor(1, 32)
                )
                parallel_norm_square = (
                    parallel_norm_square + parallel_norm_square.shuffle_xor(2, 32)
                )
                if thread % 4 == 0:
                    norms[0, parallel_norm_local, 0] = fx.rsqrt(
                        parallel_norm_square * fx.Float32(1.0 / width) + norm_eps
                    )
        for parallel_gate_offset in range_constexpr(1):
            parallel_gate_local = split + parallel_gate_offset * 16
            parallel_gate_token = base_row + parallel_gate_local
            if (
                (thread < 144)
                & (parallel_gate_local < 16)
                & (parallel_gate_token < rows)
            ):
                parallel_gate_column = thread // 4
                parallel_gate_value = fx.Float32(0.0)
                for parallel_gate_step in range_constexpr(4):
                    parallel_gate_split = thread % 4 + parallel_gate_step * 4
                    parallel_gate_value = (
                        parallel_gate_value
                        + global_parts[
                            parallel_gate_token,
                            parallel_gate_split,
                            parallel_gate_column,
                        ]
                    )
                parallel_gate_value = (
                    parallel_gate_value + parallel_gate_value.shuffle_xor(1, 32)
                )
                parallel_gate_value = (
                    parallel_gate_value + parallel_gate_value.shuffle_xor(2, 32)
                )
                if thread % 4 == 0:
                    gate_totals[parallel_gate_local, parallel_gate_column] = (
                        parallel_gate_value
                    )
        fx.gpu.barrier()
        if thread < 32:
            lane_gate_local = split + (thread // 16) * 16
            lane_gate_token = base_row + lane_gate_local
            if (lane_gate_local < 16) & (lane_gate_token < rows):
                mhc_lane_gates(
                    gate_totals,
                    cached_scale,
                    cached_base,
                    post,
                    comb,
                    pre,
                    epsilon,
                    pre_eps,
                    sink_eps,
                    multiplier,
                    lane_gate_local,
                    lane_gate_token,
                )
        else:
            weight_buffer = ptr_buf_tensor(weight, fx.BFloat16, unit_elems=8)
            output_buffer = ptr_buf_tensor(output, fx.BFloat16, unit_elems=8)
            if const_expr(quantize):
                quant_buffer = ptr_buf_tensor(quant, fx.Float8E4M3FN, unit_elems=8)
            for normalize_chunk in range(
                fx.Int32(0), fx.Int32(5), fx.Int32(1), unroll=1
            ):
                normalize_linear = (thread - 32) * 8 + fx.Int32(normalize_chunk) * 1024
                normalize_local_row = normalize_linear // 320
                normalize_column = normalize_linear % 320
                normalize_row = base_row + normalize_local_row
                if (normalize_local_row < 16) & (normalize_row < rows):
                    normalize_address = normalize_local_row * 384 + (
                        normalize_column ^ ((normalize_local_row % 16) * 8)
                    )
                    normalize_values = (
                        fx.add_offset(fx.get_iter(folded_shared), normalize_address)
                        .load(T.vec(8, T.bf16))
                        .to(fx.Float32)
                    )
                    normalize_global_column = split * 320 + normalize_column
                    normalize_weights = buf_copy_load(
                        weight_buffer, normalize_global_column // 8, fx.BFloat16, 8
                    ).to(fx.Float32)
                    normalize_norm = norms[0, normalize_local_row, 0]
                    normalize_rounded = (
                        ((normalize_values * normalize_norm) * normalize_weights)
                        .to(fx.BFloat16)
                        .to(fx.Float32)
                    )
                    buf_copy_store(
                        output_buffer,
                        (normalize_row * width + normalize_global_column) // 8,
                        normalize_rounded.to(fx.BFloat16),
                        fx.BFloat16,
                        8,
                    )
                    if const_expr(quantize):
                        normalize_peak = fx.Float32(1e-10)
                        for normalize_item in range_constexpr(8):
                            normalize_peak = fx.maxnumf(
                                normalize_peak,
                                fx.absf(normalize_rounded[normalize_item]),
                            )
                        for normalize_shift in (2, 1):
                            normalize_peak = fx.maxnumf(
                                normalize_peak,
                                normalize_peak.shuffle_xor(normalize_shift, 32),
                            )
                        normalize_exponent = (
                            (normalize_peak.bitcast(fx.Int32) + 0x1FFFFF) >> 23
                        ) - 8
                        normalize_codes = _packed_mxfp8(
                            normalize_rounded, normalize_exponent
                        )
                        buf_copy_store(
                            quant_buffer,
                            (normalize_row * width + normalize_global_column) // 8,
                            normalize_codes,
                            fx.Float8E4M3FN,
                            8,
                        )
                        if thread % 4 == 0:
                            scales[normalize_row, normalize_global_column // 32] = (
                                normalize_exponent.to(fx.Uint8)
                            )

    @flyc.jit
    def launch(
        residual: fx.Tensor,
        packed: fx.Tensor,
        sums: fx.Tensor,
        scale: fx.Tensor,
        base: fx.Tensor,
        post: fx.Tensor,
        comb: fx.Tensor,
        pre: fx.Tensor,
        previous: fx.Tensor,
        weight: fx.Tensor,
        output: fx.Tensor,
        quant: fx.Tensor,
        scales: fx.Tensor,
        epsilon: fx.Float32,
        pre_eps: fx.Float32,
        sink_eps: fx.Float32,
        multiplier: fx.Float32,
        norm_eps: fx.Float32,
        parts: fx.Tensor,
        rows: fx.Int32,
        original: fx.Tensor,
        hidden: fx.Tensor,
        previous_post: fx.Tensor,
        previous_comb: fx.Tensor,
        collapsed: fx.Tensor,
        stream: fx.Stream,
    ):
        if const_expr(scope in ("full", "fused")):
            mhc_wmma_tdm_wave(
                residual,
                packed,
                parts,
                previous,
                collapsed,
                rows,
                original,
                hidden,
                previous_post,
                previous_comb,
                sums,
                scale,
                base,
                post,
                comb,
                pre,
                weight,
                output,
                quant,
                scales,
                epsilon,
                pre_eps,
                sink_eps,
                multiplier,
                norm_eps,
                value_attrs={"rocdl.cluster_dims": "16,1,1"},
            ).launch(grid=(16, (rows + 15) // 16, 1), block=(160, 1, 1), stream=stream)

    return launch


@cache
def _build_post2(
    device,
    width,
    repeats,
    quantize,
    fuse_post,
    splits,
    prefill=False,
    scope="full",
    large=False,
):

    @fx.struct
    class Staging:
        inputs: fx.Array[fx.BFloat16, 3600, 16]
        collapsed: fx.Array[fx.BFloat16, 768, 16]
        partials: fx.Array[fx.Float32, 340, 16]
        norms: fx.Array[fx.Float32, 4, 16]
        gate_totals: fx.Array[fx.Float32, 72, 16]
        cached_scale: fx.Array[fx.Float32, 3, 16]
        cached_base: fx.Array[fx.Float32, 24, 16]

    @flyc.jit
    def mhc_lane_gates(
        g_parts: fx.Tensor,
        g_scale: fx.Tensor,
        g_base: fx.Tensor,
        g_post: fx.Tensor,
        g_comb: fx.Tensor,
        g_pre: fx.Tensor,
        g_epsilon: fx.Float32,
        g_pre_eps: fx.Float32,
        g_sink_eps: fx.Float32,
        g_multiplier: fx.Float32,
        g_local: fx.Int32,
        g_token: fx.Int32,
    ):
        # Sixteen lanes represent one 4x4 matrix. XOR 1/2 reduces
        # columns within a row; XOR 4/8 reduces rows within a column.
        g_lane = fx.thread_idx.x % 16
        g_row = g_lane // 4
        g_column = g_lane % 4
        g_square = g_parts[g_local, 32]
        g_rms = fx.rsqrt(g_square * fx.Float32(1.0 / (4 * width)) + g_epsilon)
        if g_row == 0:
            g_before = (
                g_parts[g_local, g_column] * g_rms * g_scale[0] + g_base[g_column]
            )
            g_after = (
                g_parts[g_local, 4 + g_column] * g_rms * g_scale[1]
                + g_base[4 + g_column]
            )
            g_pre[g_token, g_column] = (
                _normalize_gate(fx.Float32(1.0), fx.exp(-g_before) + 1.0) + g_pre_eps
            )
            g_post[g_token, g_column] = _normalize_gate(
                g_multiplier, fx.exp(-g_after) + 1.0
            )
        g_projection = g_parts[g_local, 8 + g_lane]
        if g_row >= 2:
            g_projection = g_projection + g_parts[g_local, 16 + g_lane]
        g_logit = g_projection * g_rms * g_scale[2] + g_base[8 + g_lane]
        g_peak = fx.maxnumf(g_logit, g_logit.shuffle_xor(1, 32))
        g_peak = fx.maxnumf(g_peak, g_peak.shuffle_xor(2, 32))
        g_value = fx.exp(g_logit - g_peak)
        g_total = g_value + g_value.shuffle_xor(1, 32)
        g_total = g_total + g_total.shuffle_xor(2, 32)
        g_value = _normalize_gate(g_value, g_total) + g_sink_eps
        g_total = g_value + g_value.shuffle_xor(4, 32)
        g_total = g_total + g_total.shuffle_xor(8, 32)
        g_value = _normalize_gate(g_value, g_total + g_sink_eps)
        for g_iteration in range_constexpr(repeats - 1):
            g_total = g_value + g_value.shuffle_xor(1, 32)
            g_total = g_total + g_total.shuffle_xor(2, 32)
            g_value = _normalize_gate(g_value, g_total + g_sink_eps)
            g_total = g_value + g_value.shuffle_xor(4, 32)
            g_total = g_total + g_total.shuffle_xor(8, 32)
            g_value = _normalize_gate(g_value, g_total + g_sink_eps)
        g_comb[g_token, g_lane] = g_value

    @flyc.kernel(known_block_size=(160, 1, 1))
    def mhc_wmma_tdm_wave(
        residual: fx.Tensor,
        packed: fx.Tensor,
        global_parts: fx.Tensor,
        previous: fx.Tensor,
        collapsed: fx.Tensor,
        rows: fx.Int32,
        original: fx.Tensor,
        hidden: fx.Tensor,
        previous_post: fx.Tensor,
        previous_comb: fx.Tensor,
        sums: fx.Tensor,
        scale: fx.Tensor,
        base: fx.Tensor,
        post: fx.Tensor,
        comb: fx.Tensor,
        pre: fx.Tensor,
        weight: fx.Tensor,
        output: fx.Tensor,
        quant: fx.Tensor,
        scales: fx.Tensor,
        epsilon: fx.Float32,
        pre_eps: fx.Float32,
        sink_eps: fx.Float32,
        multiplier: fx.Float32,
        norm_eps: fx.Float32,
    ):
        thread = fx.thread_idx.x
        lane = thread % 32
        wave = fx.Int32(fx.rocdl.wave_id())
        half = lane // 16
        split = fx.block_idx.x
        base_row = fx.block_idx.y * 2
        storage = fx.SharedAllocator().allocate(Staging)
        raw_inputs = storage.inputs.peek().view(fx.make_layout(3600, 1))
        folded_shared = storage.collapsed.peek().view(fx.make_layout(768, 1))
        partials = storage.partials.peek().view(
            fx.make_layout((2, 5, 34), (170, 34, 1))
        )
        norms = storage.norms.peek().view(fx.make_layout((2, 2, 1), (2, 1, 1)))
        gate_totals = storage.gate_totals.peek().view(fx.make_layout((2, 36), (36, 1)))
        cached_scale = storage.cached_scale.peek().view(fx.make_layout(3, 1))
        cached_base = storage.cached_base.peek().view(fx.make_layout(24, 1))
        # Existing workgroup and cluster joins precede the gate consumers.
        if thread < 3:
            cached_scale[thread] = scale[thread]
        if thread < 24:
            cached_base[thread] = base[thread]
        residual_buffer = ptr_buf_tensor(residual, fx.BFloat16, unit_elems=8)
        packed_buffer = ptr_buf_tensor(packed, fx.BFloat16, unit_elems=8)

        # A single 2D request treats residual as [token*4, H]. For KC32,
        # pad every four physical rows (256 bytes), retaining vector alignment.
        descriptor = tdm.make_tensor_descriptor_2d(
            original if const_expr(fuse_post) else residual,
            raw_inputs,
            global_offset=(
                fx.arith.index_cast(T.index, (base_row * 4).ir_value()),
                fx.arith.index_cast(T.index, (split * 320 + wave * 64).ir_value()),
            ),
            tensor_shape=(8, width),
            strides=(width, 1),
            tile_shape=(8, 64),
            elem_bytes=2,
            pad_interval=64,
            pad_amount=8,
            num_warps=1,
            lds_byte_offset=fx.arith.index_cast(T.index, (wave * 1440).ir_value()),
            oob_outer_bound=(rows * 4).ir_value(),
        )
        tdm.tensor_load_2d(descriptor, cache_policy=1)
        if const_expr(fuse_post):
            descriptor = tdm.make_tensor_descriptor_2d(
                hidden,
                raw_inputs,
                global_offset=(
                    fx.arith.index_cast(T.index, base_row.ir_value()),
                    fx.arith.index_cast(T.index, (split * 320 + wave * 64).ir_value()),
                ),
                tensor_shape=(2, width),
                strides=(width, 1),
                tile_shape=(2, 64),
                elem_bytes=2,
                pad_interval=64,
                pad_amount=8,
                num_warps=1,
                lds_byte_offset=fx.arith.index_cast(
                    T.index, (wave * 1440 + 1152).ir_value()
                ),
                oob_outer_bound=rows.ir_value(),
            )
            tdm.tensor_load_2d(descriptor, cache_policy=1)
        # Overlap packed-weight loads with the independent TDM requests.
        prefetched = []
        for column_part in range_constexpr(2):
            for source in range_constexpr(4):
                for operand in range_constexpr(3):
                    offset = (
                        ((split * 10 + wave * 2 + column_part) * 4 + source) * 1536
                        + half * 128
                        + lane % 16 * 8
                        + operand * 512
                    )
                    first = buf_copy_load(packed_buffer, offset // 8, fx.BFloat16, 8)
                    second = buf_copy_load(
                        packed_buffer, (offset + 256) // 8, fx.BFloat16, 8
                    )
                    value = fx.make_rmem_tensor(16, fx.BFloat16)
                    value.store(first.shuffle(second, list(range(16))))
                    prefetched.append(value)
        tdm.tensor_wait(0)
        rnorm, xnorm = [], []
        for part in range_constexpr(1):
            local = lane // 8 + part * 4
            row = base_row + local
            valid = (row < rows) & (local < 2)
            safe = valid.select(row, fx.Int32(0))
            local_column = lane % 8 * 8
            column = wave * 64 + local_column
            address = wave * 720 + local * 288 + local_column
            total, folded_total = fx.Float32(0.0), fx.Float32(0.0)
            if valid:
                pre_coefficients = fx.add_offset(fx.get_iter(previous), safe * 4).load(
                    T.vec(4, T.f32)
                )
                if const_expr(fuse_post):
                    post_coefficients = fx.add_offset(
                        fx.get_iter(previous_post), safe * 4
                    ).load(T.vec(4, T.f32))
                    combination_coefficients = [
                        fx.add_offset(
                            fx.get_iter(previous_comb), safe * 16 + i * 4
                        ).load(T.vec(4, T.f32))
                        for i in range_constexpr(4)
                    ]
                inputs = []
                for source in range_constexpr(4):
                    inputs.append(
                        fx.add_offset(fx.get_iter(raw_inputs), address + source * 72)
                        .load(T.vec(8, T.bf16))
                        .to(fx.Float32)
                    )
                if const_expr(fuse_post):
                    hidden_values = (
                        fx.add_offset(
                            fx.get_iter(raw_inputs),
                            wave * 720
                            + 576
                            + local * 64
                            + local // 1 * 8
                            + local_column,
                        )
                        .load(T.vec(8, T.bf16))
                        .to(fx.Float32)
                    )
                fold = fx.Vector.filled(8, 0.0, fx.Float32)
                squares = fx.Vector.filled(8, 0.0, fx.Float32)
                for source in range_constexpr(4):
                    if const_expr(fuse_post):
                        mixed = fx.fma(
                            hidden_values,
                            fx.Vector.filled(8, post_coefficients[source], fx.Float32),
                            inputs[0] * combination_coefficients[0][source],
                        )
                        for origin in range_constexpr(1, 4):
                            mixed = fx.fma(
                                inputs[origin],
                                fx.Vector.filled(
                                    8,
                                    combination_coefficients[origin][source],
                                    fx.Float32,
                                ),
                                mixed,
                            )
                        rounded = mixed.to(fx.BFloat16)
                        fx.add_offset(
                            fx.get_iter(raw_inputs), address + source * 72
                        ).store(rounded)
                        if valid:
                            buf_copy_store(
                                residual_buffer,
                                ((row * 4 + source) * width + split * 320 + column)
                                // 8,
                                rounded,
                                fx.BFloat16,
                                8,
                                cache_modifier=1,
                            )
                    else:
                        rounded = inputs[source].to(fx.BFloat16)
                    values = rounded.to(fx.Float32)
                    squares = fx.fma(values, values, squares)
                    fold = fold + values * pre_coefficients[source]
                fold = fold.to(fx.BFloat16).to(fx.Float32)
                folded_address = local * 384 + (column ^ ((local % 16) * 8))
                fx.add_offset(fx.get_iter(folded_shared), folded_address).store(
                    fold.to(fx.BFloat16)
                )
                for item in range_constexpr(8):
                    total = total + squares[item]
                    folded_total = fx.fma(fold[item], fold[item], folded_total)
            for shift in (4, 2, 1):
                total = total + total.shuffle_xor(shift, 32)
                folded_total = folded_total + folded_total.shuffle_xor(shift, 32)
            rnorm.append(total)
            xnorm.append(folded_total)
        # The DMA slot is wave-private; only its LDS users must finish.
        _wait_wave_lds()
        local_row = lane % 16
        row = base_row + local_row
        atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        accumulators = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(2)]
        for target in range_constexpr(2):
            accumulators[target].store(fx.Vector.filled(8, 0.0, fx.Float32))
        for column_part in range_constexpr(2):
            for source in range_constexpr(4):
                address = (
                    wave * 720
                    + local_row * 288
                    + source * 72
                    + column_part * 32
                    + half * 8
                )
                first = fx.Vector.filled(8, 0.0, fx.BFloat16)
                second = fx.Vector.filled(8, 0.0, fx.BFloat16)
                if local_row < 2:
                    first = fx.add_offset(fx.get_iter(raw_inputs), address).load(
                        T.vec(8, T.bf16)
                    )
                    second = fx.add_offset(fx.get_iter(raw_inputs), address + 16).load(
                        T.vec(8, T.bf16)
                    )
                activation = fx.make_rmem_tensor(16, fx.BFloat16)
                activation.store(first.shuffle(second, list(range(16))))
                for operand in range_constexpr(3):
                    weights = prefetched[(column_part * 4 + source) * 3 + operand]
                    fx.gemm(
                        atom,
                        accumulators[operand // 2],
                        weights,
                        activation,
                        accumulators[operand // 2],
                    )
        if local_row < 2:
            for item in range_constexpr(8):
                partials[local_row, wave, half * 8 + item] = accumulators[0].load()[
                    item
                ]
                partials[local_row, wave, 16 + half * 8 + item] = accumulators[
                    1
                ].load()[item]
        for part in range_constexpr(1):
            local = lane // 8 + part * 4
            if (lane % 8 == 0) & (local < 2):
                partials[local, wave, 32] = rnorm[part]
                partials[local, wave, 33] = xnorm[part]
        fx.gpu.barrier()
        # Adjacent threads publish adjacent float4 vectors after the LDS
        # transpose. This avoids one scattered projection store per token lane.
        publish_row = thread // 9
        publish_column = thread % 9 * 4
        if (publish_row < 2) & (base_row + publish_row < rows):
            published = []
            for item in range_constexpr(4):
                value = fx.Float32(0.0)
                for other in range_constexpr(5):
                    if publish_column < 32:
                        value = (
                            value + partials[publish_row, other, publish_column + item]
                        )
                    else:
                        if const_expr(item < 2):
                            value = value + partials[publish_row, other, 32 + item]
                published.append(value)
            address = ((base_row + publish_row) * 16 + split) * 36 + publish_column
            fx.add_offset(fx.get_iter(global_parts), address).store(
                fx.Vector.from_elements(published, fx.Float32)
            )

        # Publish the disjoint projection and normalize_norm partials before the cluster join.
        fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Release)
        cluster.cluster_barrier()
        fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Acquire)
        base_row = fx.block_idx.y * 2
        if thread < 8:
            parallel_norm_local = thread // 4
            parallel_norm_token = base_row + parallel_norm_local
            if parallel_norm_token < rows:
                parallel_norm_square = fx.Float32(0.0)
                for parallel_norm_step in range_constexpr(4):
                    parallel_norm_split = thread % 4 + parallel_norm_step * 4
                    parallel_norm_square = (
                        parallel_norm_square
                        + global_parts[parallel_norm_token, parallel_norm_split, 33]
                    )
                parallel_norm_square = (
                    parallel_norm_square + parallel_norm_square.shuffle_xor(1, 32)
                )
                parallel_norm_square = (
                    parallel_norm_square + parallel_norm_square.shuffle_xor(2, 32)
                )
                if thread % 4 == 0:
                    norms[0, parallel_norm_local, 0] = fx.rsqrt(
                        parallel_norm_square * fx.Float32(1.0 / width) + norm_eps
                    )
        for parallel_gate_offset in range_constexpr(1):
            parallel_gate_local = split + parallel_gate_offset * 16
            parallel_gate_token = base_row + parallel_gate_local
            if (
                (thread < 144)
                & (parallel_gate_local < 2)
                & (parallel_gate_token < rows)
            ):
                parallel_gate_column = thread // 4
                parallel_gate_value = fx.Float32(0.0)
                for parallel_gate_step in range_constexpr(4):
                    parallel_gate_split = thread % 4 + parallel_gate_step * 4
                    parallel_gate_value = (
                        parallel_gate_value
                        + global_parts[
                            parallel_gate_token,
                            parallel_gate_split,
                            parallel_gate_column,
                        ]
                    )
                parallel_gate_value = (
                    parallel_gate_value + parallel_gate_value.shuffle_xor(1, 32)
                )
                parallel_gate_value = (
                    parallel_gate_value + parallel_gate_value.shuffle_xor(2, 32)
                )
                if thread % 4 == 0:
                    gate_totals[parallel_gate_local, parallel_gate_column] = (
                        parallel_gate_value
                    )
        fx.gpu.barrier()
        if thread < 32:
            quad_gate_local = split + (thread // 16) * 16
            quad_gate_token = base_row + quad_gate_local
            if (quad_gate_local < 2) & (quad_gate_token < rows):
                mhc_lane_gates(
                    gate_totals,
                    cached_scale,
                    cached_base,
                    post,
                    comb,
                    pre,
                    epsilon,
                    pre_eps,
                    sink_eps,
                    multiplier,
                    quad_gate_local,
                    quad_gate_token,
                )
        else:
            weight_buffer = ptr_buf_tensor(weight, fx.BFloat16, unit_elems=8)
            output_buffer = ptr_buf_tensor(output, fx.BFloat16, unit_elems=8)
            if const_expr(quantize):
                quant_buffer = ptr_buf_tensor(quant, fx.Float8E4M3FN, unit_elems=8)
            for normalize_chunk in range(
                fx.Int32(0), fx.Int32(1), fx.Int32(1), unroll=1
            ):
                normalize_linear = (thread - 32) * 8 + fx.Int32(normalize_chunk) * 1024
                normalize_local_row = normalize_linear // 320
                normalize_column = normalize_linear % 320
                normalize_row = base_row + normalize_local_row
                if (normalize_local_row < 2) & (normalize_row < rows):
                    normalize_address = normalize_local_row * 384 + (
                        normalize_column ^ ((normalize_local_row % 16) * 8)
                    )
                    normalize_values = (
                        fx.add_offset(fx.get_iter(folded_shared), normalize_address)
                        .load(T.vec(8, T.bf16))
                        .to(fx.Float32)
                    )
                    normalize_global_column = split * 320 + normalize_column
                    normalize_weights = buf_copy_load(
                        weight_buffer, normalize_global_column // 8, fx.BFloat16, 8
                    ).to(fx.Float32)
                    normalize_norm = norms[0, normalize_local_row, 0]
                    normalize_rounded = (
                        ((normalize_values * normalize_norm) * normalize_weights)
                        .to(fx.BFloat16)
                        .to(fx.Float32)
                    )
                    buf_copy_store(
                        output_buffer,
                        (normalize_row * width + normalize_global_column) // 8,
                        normalize_rounded.to(fx.BFloat16),
                        fx.BFloat16,
                        8,
                    )
                    if const_expr(quantize):
                        normalize_peak = fx.Float32(1e-10)
                        for normalize_item in range_constexpr(8):
                            normalize_peak = fx.maxnumf(
                                normalize_peak,
                                fx.absf(normalize_rounded[normalize_item]),
                            )
                        for normalize_shift in (2, 1):
                            normalize_peak = fx.maxnumf(
                                normalize_peak,
                                normalize_peak.shuffle_xor(normalize_shift, 32),
                            )
                        normalize_exponent = (
                            (normalize_peak.bitcast(fx.Int32) + 0x1FFFFF) >> 23
                        ) - 8
                        normalize_codes = _packed_mxfp8(
                            normalize_rounded, normalize_exponent
                        )
                        buf_copy_store(
                            quant_buffer,
                            (normalize_row * width + normalize_global_column) // 8,
                            normalize_codes,
                            fx.Float8E4M3FN,
                            8,
                        )
                        if thread % 4 == 0:
                            scales[normalize_row, normalize_global_column // 32] = (
                                normalize_exponent.to(fx.Uint8)
                            )

    @flyc.jit
    def launch(
        residual: fx.Tensor,
        packed: fx.Tensor,
        sums: fx.Tensor,
        scale: fx.Tensor,
        base: fx.Tensor,
        post: fx.Tensor,
        comb: fx.Tensor,
        pre: fx.Tensor,
        previous: fx.Tensor,
        weight: fx.Tensor,
        output: fx.Tensor,
        quant: fx.Tensor,
        scales: fx.Tensor,
        epsilon: fx.Float32,
        pre_eps: fx.Float32,
        sink_eps: fx.Float32,
        multiplier: fx.Float32,
        norm_eps: fx.Float32,
        parts: fx.Tensor,
        rows: fx.Int32,
        original: fx.Tensor,
        hidden: fx.Tensor,
        previous_post: fx.Tensor,
        previous_comb: fx.Tensor,
        collapsed: fx.Tensor,
        stream: fx.Stream,
    ):
        if const_expr(scope in ("full", "fused")):
            mhc_wmma_tdm_wave(
                residual,
                packed,
                parts,
                previous,
                collapsed,
                rows,
                original,
                hidden,
                previous_post,
                previous_comb,
                sums,
                scale,
                base,
                post,
                comb,
                pre,
                weight,
                output,
                quant,
                scales,
                epsilon,
                pre_eps,
                sink_eps,
                multiplier,
                norm_eps,
                value_attrs={"rocdl.cluster_dims": "16,1,1"},
            ).launch(grid=(16, (rows + 1) // 2, 1), block=(160, 1, 1), stream=stream)

    return launch


@cache
def _build_matrix4(
    device,
    width,
    repeats,
    quantize,
    fuse_post,
    splits,
    prefill=False,
    scope="full",
    large=False,
):

    @fx.struct
    class Staging:
        inputs: fx.Array[fx.BFloat16, 7200, 16]
        collapsed: fx.Array[fx.BFloat16, 1536, 16]
        partials: fx.Array[fx.Float32, 680, 16]
        norms: fx.Array[fx.Float32, 8, 16]
        gate_totals: fx.Array[fx.Float32, 144, 16]
        cached_scale: fx.Array[fx.Float32, 3, 16]
        cached_base: fx.Array[fx.Float32, 24, 16]

    @flyc.jit
    def mhc_lane_gates(
        g_parts: fx.Tensor,
        g_scale: fx.Tensor,
        g_base: fx.Tensor,
        g_post: fx.Tensor,
        g_comb: fx.Tensor,
        g_pre: fx.Tensor,
        g_epsilon: fx.Float32,
        g_pre_eps: fx.Float32,
        g_sink_eps: fx.Float32,
        g_multiplier: fx.Float32,
        g_local: fx.Int32,
        g_token: fx.Int32,
    ):
        # Sixteen lanes represent one 4x4 matrix. XOR 1/2 reduces
        # columns within a row; XOR 4/8 reduces rows within a column.
        g_lane = fx.thread_idx.x % 16
        g_row = g_lane // 4
        g_column = g_lane % 4
        g_square = g_parts[g_local, 32]
        g_rms = fx.rsqrt(g_square * fx.Float32(1.0 / (4 * width)) + g_epsilon)
        if g_row == 0:
            g_before = (
                g_parts[g_local, g_column] * g_rms * g_scale[0] + g_base[g_column]
            )
            g_after = (
                g_parts[g_local, 4 + g_column] * g_rms * g_scale[1]
                + g_base[4 + g_column]
            )
            g_pre[g_token, g_column] = (
                _normalize_gate(fx.Float32(1.0), fx.exp(-g_before) + 1.0) + g_pre_eps
            )
            g_post[g_token, g_column] = _normalize_gate(
                g_multiplier, fx.exp(-g_after) + 1.0
            )
        g_projection = g_parts[g_local, 8 + g_lane]
        if g_row >= 2:
            g_projection = g_projection + g_parts[g_local, 16 + g_lane]
        g_logit = g_projection * g_rms * g_scale[2] + g_base[8 + g_lane]
        g_peak = fx.maxnumf(g_logit, g_logit.shuffle_xor(1, 32))
        g_peak = fx.maxnumf(g_peak, g_peak.shuffle_xor(2, 32))
        g_value = fx.exp(g_logit - g_peak)
        g_total = g_value + g_value.shuffle_xor(1, 32)
        g_total = g_total + g_total.shuffle_xor(2, 32)
        g_value = _normalize_gate(g_value, g_total) + g_sink_eps
        g_total = g_value + g_value.shuffle_xor(4, 32)
        g_total = g_total + g_total.shuffle_xor(8, 32)
        g_value = _normalize_gate(g_value, g_total + g_sink_eps)
        g_carried = [g_value.ir_value()]
        for g_iteration, g_state in range(
            fx.Int32(1), fx.Int32(repeats), fx.Int32(1), init=g_carried, unroll=4
        ):
            g_value = fx.Float32(g_state[0])
            g_total = g_value + g_value.shuffle_xor(1, 32)
            g_total = g_total + g_total.shuffle_xor(2, 32)
            g_value = _normalize_gate(g_value, g_total + g_sink_eps)
            g_total = g_value + g_value.shuffle_xor(4, 32)
            g_total = g_total + g_total.shuffle_xor(8, 32)
            g_value = _normalize_gate(g_value, g_total + g_sink_eps)
            g_carried = yield [g_value.ir_value()]
        g_value = fx.Float32(g_carried)
        g_comb[g_token, g_lane] = g_value

    @flyc.kernel(known_block_size=(160, 1, 1))
    def mhc_wmma_tdm_wave(
        residual: fx.Tensor,
        packed: fx.Tensor,
        global_parts: fx.Tensor,
        previous: fx.Tensor,
        collapsed: fx.Tensor,
        rows: fx.Int32,
        original: fx.Tensor,
        hidden: fx.Tensor,
        previous_post: fx.Tensor,
        previous_comb: fx.Tensor,
        sums: fx.Tensor,
        scale: fx.Tensor,
        base: fx.Tensor,
        post: fx.Tensor,
        comb: fx.Tensor,
        pre: fx.Tensor,
        weight: fx.Tensor,
        output: fx.Tensor,
        quant: fx.Tensor,
        scales: fx.Tensor,
        epsilon: fx.Float32,
        pre_eps: fx.Float32,
        sink_eps: fx.Float32,
        multiplier: fx.Float32,
        norm_eps: fx.Float32,
    ):
        thread = fx.thread_idx.x
        lane = thread % 32
        wave = fx.Int32(fx.rocdl.wave_id())
        half = lane // 16
        split = fx.block_idx.x
        base_row = fx.block_idx.y * 4
        storage = fx.SharedAllocator().allocate(Staging)
        raw_inputs = storage.inputs.peek().view(fx.make_layout(7200, 1))
        folded_shared = storage.collapsed.peek().view(fx.make_layout(1536, 1))
        partials = storage.partials.peek().view(
            fx.make_layout((4, 5, 34), (170, 34, 1))
        )
        norms = storage.norms.peek().view(fx.make_layout((2, 4, 1), (4, 1, 1)))
        gate_totals = storage.gate_totals.peek().view(fx.make_layout((4, 36), (36, 1)))
        cached_scale = storage.cached_scale.peek().view(fx.make_layout(3, 1))
        cached_base = storage.cached_base.peek().view(fx.make_layout(24, 1))
        # Existing workgroup and cluster joins precede the gate consumers.
        if thread < 3:
            cached_scale[thread] = scale[thread]
        if thread < 24:
            cached_base[thread] = base[thread]
        residual_buffer = ptr_buf_tensor(residual, fx.BFloat16, unit_elems=8)
        packed_buffer = ptr_buf_tensor(packed, fx.BFloat16, unit_elems=8)

        # A single 2D request treats residual as [token*4, H]. For KC32,
        # pad every four physical rows (256 bytes), retaining vector alignment.
        descriptor = tdm.make_tensor_descriptor_2d(
            original if const_expr(fuse_post) else residual,
            raw_inputs,
            global_offset=(
                fx.arith.index_cast(T.index, (base_row * 4).ir_value()),
                fx.arith.index_cast(T.index, (split * 320 + wave * 64).ir_value()),
            ),
            tensor_shape=(16, width),
            strides=(width, 1),
            tile_shape=(16, 64),
            elem_bytes=2,
            pad_interval=64,
            pad_amount=8,
            num_warps=1,
            lds_byte_offset=fx.arith.index_cast(T.index, (wave * 2880).ir_value()),
            oob_outer_bound=(rows * 4).ir_value(),
        )
        tdm.tensor_load_2d(descriptor, cache_policy=1)
        if const_expr(fuse_post):
            descriptor = tdm.make_tensor_descriptor_2d(
                hidden,
                raw_inputs,
                global_offset=(
                    fx.arith.index_cast(T.index, base_row.ir_value()),
                    fx.arith.index_cast(T.index, (split * 320 + wave * 64).ir_value()),
                ),
                tensor_shape=(4, width),
                strides=(width, 1),
                tile_shape=(4, 64),
                elem_bytes=2,
                pad_interval=64,
                pad_amount=8,
                num_warps=1,
                lds_byte_offset=fx.arith.index_cast(
                    T.index, (wave * 2880 + 2304).ir_value()
                ),
                oob_outer_bound=rows.ir_value(),
            )
            tdm.tensor_load_2d(descriptor, cache_policy=1)
        # Overlap packed-weight loads with the independent TDM requests.
        prefetched = []
        for column_part in range_constexpr(2):
            for source in range_constexpr(4):
                for operand in range_constexpr(3):
                    offset = (
                        ((split * 10 + wave * 2 + column_part) * 4 + source) * 1536
                        + half * 128
                        + lane % 16 * 8
                        + operand * 512
                    )
                    first = buf_copy_load(packed_buffer, offset // 8, fx.BFloat16, 8)
                    second = buf_copy_load(
                        packed_buffer, (offset + 256) // 8, fx.BFloat16, 8
                    )
                    value = fx.make_rmem_tensor(16, fx.BFloat16)
                    value.store(first.shuffle(second, list(range(16))))
                    prefetched.append(value)
        tdm.tensor_wait(0)
        rnorm, xnorm = [], []
        for part in range_constexpr(1):
            local = lane // 8 + part * 4
            row = base_row + local
            valid = (row < rows) & (local < 4)
            safe = valid.select(row, fx.Int32(0))
            local_column = lane % 8 * 8
            column = wave * 64 + local_column
            address = wave * 1440 + local * 288 + local_column
            total, folded_total = fx.Float32(0.0), fx.Float32(0.0)
            if valid:
                inputs = []
                for source in range_constexpr(4):
                    inputs.append(
                        fx.add_offset(fx.get_iter(raw_inputs), address + source * 72)
                        .load(T.vec(8, T.bf16))
                        .to(fx.Float32)
                    )
                if const_expr(fuse_post):
                    hidden_values = (
                        fx.add_offset(
                            fx.get_iter(raw_inputs),
                            wave * 1440
                            + 1152
                            + local * 64
                            + local // 1 * 8
                            + local_column,
                        )
                        .load(T.vec(8, T.bf16))
                        .to(fx.Float32)
                    )
                fold = fx.Vector.filled(8, 0.0, fx.Float32)
                squares = fx.Vector.filled(8, 0.0, fx.Float32)
                for source in range_constexpr(4):
                    if const_expr(fuse_post):
                        mixed = fx.fma(
                            hidden_values,
                            fx.Vector.filled(
                                8, previous_post[safe, source], fx.Float32
                            ),
                            inputs[0] * previous_comb[safe, 0, source],
                        )
                        for origin in range_constexpr(1, 4):
                            mixed = fx.fma(
                                inputs[origin],
                                fx.Vector.filled(
                                    8, previous_comb[safe, origin, source], fx.Float32
                                ),
                                mixed,
                            )
                        rounded = mixed.to(fx.BFloat16)
                        fx.add_offset(
                            fx.get_iter(raw_inputs), address + source * 72
                        ).store(rounded)
                        if valid:
                            buf_copy_store(
                                residual_buffer,
                                ((row * 4 + source) * width + split * 320 + column)
                                // 8,
                                rounded,
                                fx.BFloat16,
                                8,
                                cache_modifier=1,
                            )
                    else:
                        rounded = inputs[source].to(fx.BFloat16)
                    values = rounded.to(fx.Float32)
                    squares = fx.fma(values, values, squares)
                    fold = fold + values * previous[safe, source]
                fold = fold.to(fx.BFloat16).to(fx.Float32)
                folded_address = local * 384 + (column ^ ((local % 16) * 8))
                fx.add_offset(fx.get_iter(folded_shared), folded_address).store(
                    fold.to(fx.BFloat16)
                )
                for item in range_constexpr(8):
                    total = total + squares[item]
                    folded_total = fx.fma(fold[item], fold[item], folded_total)
            for shift in (4, 2, 1):
                total = total + total.shuffle_xor(shift, 32)
                folded_total = folded_total + folded_total.shuffle_xor(shift, 32)
            rnorm.append(total)
            xnorm.append(folded_total)
        # The DMA slot is wave-private; only its LDS users must finish.
        _wait_wave_lds()
        local_row = lane % 16
        row = base_row + local_row
        atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        accumulators = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(2)]
        for target in range_constexpr(2):
            accumulators[target].store(fx.Vector.filled(8, 0.0, fx.Float32))
        for column_part in range_constexpr(2):
            for source in range_constexpr(4):
                address = (
                    wave * 1440
                    + local_row * 288
                    + source * 72
                    + column_part * 32
                    + half * 8
                )
                first = fx.Vector.filled(8, 0.0, fx.BFloat16)
                second = fx.Vector.filled(8, 0.0, fx.BFloat16)
                if local_row < 4:
                    first = fx.add_offset(fx.get_iter(raw_inputs), address).load(
                        T.vec(8, T.bf16)
                    )
                    second = fx.add_offset(fx.get_iter(raw_inputs), address + 16).load(
                        T.vec(8, T.bf16)
                    )
                activation = fx.make_rmem_tensor(16, fx.BFloat16)
                activation.store(first.shuffle(second, list(range(16))))
                for operand in range_constexpr(3):
                    weights = prefetched[(column_part * 4 + source) * 3 + operand]
                    fx.gemm(
                        atom,
                        accumulators[operand // 2],
                        weights,
                        activation,
                        accumulators[operand // 2],
                    )
        if local_row < 4:
            for item in range_constexpr(8):
                partials[local_row, wave, half * 8 + item] = accumulators[0].load()[
                    item
                ]
                partials[local_row, wave, 16 + half * 8 + item] = accumulators[
                    1
                ].load()[item]
        for part in range_constexpr(1):
            local = lane // 8 + part * 4
            if (lane % 8 == 0) & (local < 4):
                partials[local, wave, 32] = rnorm[part]
                partials[local, wave, 33] = xnorm[part]
        fx.gpu.barrier()
        # Adjacent threads publish adjacent float4 vectors after the LDS
        # transpose. This avoids one scattered projection store per token lane.
        publish_row = thread // 9
        publish_column = thread % 9 * 4
        if (publish_row < 4) & (base_row + publish_row < rows):
            published = []
            for item in range_constexpr(4):
                value = fx.Float32(0.0)
                for other in range_constexpr(5):
                    if publish_column < 32:
                        value = (
                            value + partials[publish_row, other, publish_column + item]
                        )
                    else:
                        if const_expr(item < 2):
                            value = value + partials[publish_row, other, 32 + item]
                published.append(value)
            address = ((base_row + publish_row) * 16 + split) * 36 + publish_column
            fx.add_offset(fx.get_iter(global_parts), address).store(
                fx.Vector.from_elements(published, fx.Float32)
            )

        # Publish the disjoint projection and normalize_norm partials before the cluster join.
        fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Release)
        cluster.cluster_barrier()
        fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Acquire)
        base_row = fx.block_idx.y * 4
        if thread < 16:
            parallel_norm_local = thread // 4
            parallel_norm_token = base_row + parallel_norm_local
            if parallel_norm_token < rows:
                parallel_norm_square = fx.Float32(0.0)
                for parallel_norm_step in range_constexpr(4):
                    parallel_norm_split = thread % 4 + parallel_norm_step * 4
                    parallel_norm_square = (
                        parallel_norm_square
                        + global_parts[parallel_norm_token, parallel_norm_split, 33]
                    )
                parallel_norm_square = (
                    parallel_norm_square + parallel_norm_square.shuffle_xor(1, 32)
                )
                parallel_norm_square = (
                    parallel_norm_square + parallel_norm_square.shuffle_xor(2, 32)
                )
                if thread % 4 == 0:
                    norms[0, parallel_norm_local, 0] = fx.rsqrt(
                        parallel_norm_square * fx.Float32(1.0 / width) + norm_eps
                    )
        for parallel_gate_offset in range_constexpr(1):
            parallel_gate_local = split + parallel_gate_offset * 16
            parallel_gate_token = base_row + parallel_gate_local
            if (
                (thread < 144)
                & (parallel_gate_local < 4)
                & (parallel_gate_token < rows)
            ):
                parallel_gate_column = thread // 4
                parallel_gate_value = fx.Float32(0.0)
                for parallel_gate_step in range_constexpr(4):
                    parallel_gate_split = thread % 4 + parallel_gate_step * 4
                    parallel_gate_value = (
                        parallel_gate_value
                        + global_parts[
                            parallel_gate_token,
                            parallel_gate_split,
                            parallel_gate_column,
                        ]
                    )
                parallel_gate_value = (
                    parallel_gate_value + parallel_gate_value.shuffle_xor(1, 32)
                )
                parallel_gate_value = (
                    parallel_gate_value + parallel_gate_value.shuffle_xor(2, 32)
                )
                if thread % 4 == 0:
                    gate_totals[parallel_gate_local, parallel_gate_column] = (
                        parallel_gate_value
                    )
        fx.gpu.barrier()
        if thread < 32:
            quad_gate_local = split + (thread // 16) * 16
            quad_gate_token = base_row + quad_gate_local
            if (quad_gate_local < 4) & (quad_gate_token < rows):
                mhc_lane_gates(
                    gate_totals,
                    cached_scale,
                    cached_base,
                    post,
                    comb,
                    pre,
                    epsilon,
                    pre_eps,
                    sink_eps,
                    multiplier,
                    quad_gate_local,
                    quad_gate_token,
                )
        else:
            weight_buffer = ptr_buf_tensor(weight, fx.BFloat16, unit_elems=8)
            output_buffer = ptr_buf_tensor(output, fx.BFloat16, unit_elems=8)
            if const_expr(quantize):
                quant_buffer = ptr_buf_tensor(quant, fx.Float8E4M3FN, unit_elems=8)
            for normalize_chunk in range(
                fx.Int32(0), fx.Int32(2), fx.Int32(1), unroll=1
            ):
                normalize_linear = (thread - 32) * 8 + fx.Int32(normalize_chunk) * 1024
                normalize_local_row = normalize_linear // 320
                normalize_column = normalize_linear % 320
                normalize_row = base_row + normalize_local_row
                if (normalize_local_row < 4) & (normalize_row < rows):
                    normalize_address = normalize_local_row * 384 + (
                        normalize_column ^ ((normalize_local_row % 16) * 8)
                    )
                    normalize_values = (
                        fx.add_offset(fx.get_iter(folded_shared), normalize_address)
                        .load(T.vec(8, T.bf16))
                        .to(fx.Float32)
                    )
                    normalize_global_column = split * 320 + normalize_column
                    normalize_weights = buf_copy_load(
                        weight_buffer, normalize_global_column // 8, fx.BFloat16, 8
                    ).to(fx.Float32)
                    normalize_norm = norms[0, normalize_local_row, 0]
                    normalize_rounded = (
                        ((normalize_values * normalize_norm) * normalize_weights)
                        .to(fx.BFloat16)
                        .to(fx.Float32)
                    )
                    buf_copy_store(
                        output_buffer,
                        (normalize_row * width + normalize_global_column) // 8,
                        normalize_rounded.to(fx.BFloat16),
                        fx.BFloat16,
                        8,
                    )
                    if const_expr(quantize):
                        normalize_peak = fx.Float32(1e-10)
                        for normalize_item in range_constexpr(8):
                            normalize_peak = fx.maxnumf(
                                normalize_peak,
                                fx.absf(normalize_rounded[normalize_item]),
                            )
                        for normalize_shift in (2, 1):
                            normalize_peak = fx.maxnumf(
                                normalize_peak,
                                normalize_peak.shuffle_xor(normalize_shift, 32),
                            )
                        normalize_exponent = (
                            (normalize_peak.bitcast(fx.Int32) + 0x1FFFFF) >> 23
                        ) - 8
                        normalize_codes = _packed_mxfp8(
                            normalize_rounded, normalize_exponent
                        )
                        buf_copy_store(
                            quant_buffer,
                            (normalize_row * width + normalize_global_column) // 8,
                            normalize_codes,
                            fx.Float8E4M3FN,
                            8,
                        )
                        if thread % 4 == 0:
                            scales[normalize_row, normalize_global_column // 32] = (
                                normalize_exponent.to(fx.Uint8)
                            )

    @flyc.jit
    def launch(
        residual: fx.Tensor,
        packed: fx.Tensor,
        sums: fx.Tensor,
        scale: fx.Tensor,
        base: fx.Tensor,
        post: fx.Tensor,
        comb: fx.Tensor,
        pre: fx.Tensor,
        previous: fx.Tensor,
        weight: fx.Tensor,
        output: fx.Tensor,
        quant: fx.Tensor,
        scales: fx.Tensor,
        epsilon: fx.Float32,
        pre_eps: fx.Float32,
        sink_eps: fx.Float32,
        multiplier: fx.Float32,
        norm_eps: fx.Float32,
        parts: fx.Tensor,
        rows: fx.Int32,
        original: fx.Tensor,
        hidden: fx.Tensor,
        previous_post: fx.Tensor,
        previous_comb: fx.Tensor,
        collapsed: fx.Tensor,
        stream: fx.Stream,
    ):
        if const_expr(scope in ("full", "fused")):
            mhc_wmma_tdm_wave(
                residual,
                packed,
                parts,
                previous,
                collapsed,
                rows,
                original,
                hidden,
                previous_post,
                previous_comb,
                sums,
                scale,
                base,
                post,
                comb,
                pre,
                weight,
                output,
                quant,
                scales,
                epsilon,
                pre_eps,
                sink_eps,
                multiplier,
                norm_eps,
                value_attrs={"rocdl.cluster_dims": "16,1,1"},
            ).launch(grid=(16, (rows + 3) // 4, 1), block=(160, 1, 1), stream=stream)

    return launch


@cache
def _build_one(
    device,
    width,
    repeats,
    quantize,
    fuse_post,
    splits,
    prefill=False,
    scope="full",
    large=False,
    shape_rows=0,
):

    @fx.struct
    class Staging:
        inputs: fx.Array[fx.BFloat16, 1800, 16]
        collapsed: fx.Array[fx.BFloat16, 384, 16]
        partials: fx.Array[fx.Float32, 180, 16]
        norms: fx.Array[fx.Float32, 2, 16]
        gate_totals: fx.Array[fx.Float32, 36, 16]
        cached_scale: fx.Array[fx.Float32, 3, 16]
        cached_base: fx.Array[fx.Float32, 24, 16]

    @flyc.jit
    def mhc_lane_gates(
        g_parts: fx.Tensor,
        g_scale: fx.Tensor,
        g_base: fx.Tensor,
        g_post: fx.Tensor,
        g_comb: fx.Tensor,
        g_pre: fx.Tensor,
        g_epsilon: fx.Float32,
        g_pre_eps: fx.Float32,
        g_sink_eps: fx.Float32,
        g_multiplier: fx.Float32,
        g_local: fx.Int32,
        g_token: fx.Int32,
    ):
        # Sixteen lanes represent one 4x4 matrix. XOR 1/2 reduces
        # columns within a row; XOR 4/8 reduces rows within a column.
        g_lane = fx.thread_idx.x % 16
        g_row = g_lane // 4
        g_column = g_lane % 4
        g_square = g_parts[g_local, 32]
        g_rms = fx.rsqrt(g_square * fx.Float32(1.0 / (4 * width)) + g_epsilon)
        if g_row == 0:
            g_before = (
                g_parts[g_local, g_column] * g_rms * g_scale[0] + g_base[g_column]
            )
            g_after = (
                g_parts[g_local, 4 + g_column] * g_rms * g_scale[1]
                + g_base[4 + g_column]
            )
            g_pre[g_token, g_column] = (
                _normalize_gate(fx.Float32(1.0), fx.exp(-g_before) + 1.0) + g_pre_eps
            )
            g_post[g_token, g_column] = _normalize_gate(
                g_multiplier, fx.exp(-g_after) + 1.0
            )
        g_projection = g_parts[g_local, 8 + g_lane]
        if g_row >= 2:
            g_projection = g_projection + g_parts[g_local, 16 + g_lane]
        g_logit = g_projection * g_rms * g_scale[2] + g_base[8 + g_lane]
        g_peak = fx.maxnumf(g_logit, g_logit.shuffle_xor(1, 32))
        g_peak = fx.maxnumf(g_peak, g_peak.shuffle_xor(2, 32))
        g_value = fx.exp(g_logit - g_peak)
        g_total = g_value + g_value.shuffle_xor(1, 32)
        g_total = g_total + g_total.shuffle_xor(2, 32)
        g_value = _normalize_gate(g_value, g_total) + g_sink_eps
        g_total = g_value + g_value.shuffle_xor(4, 32)
        g_total = g_total + g_total.shuffle_xor(8, 32)
        g_value = _normalize_gate(g_value, g_total + g_sink_eps)
        g_carried = [g_value.ir_value()]
        for g_iteration, g_state in range(
            fx.Int32(1), fx.Int32(repeats), fx.Int32(1), init=g_carried, unroll=2
        ):
            g_value = fx.Float32(g_state[0])
            g_total = g_value + g_value.shuffle_xor(1, 32)
            g_total = g_total + g_total.shuffle_xor(2, 32)
            g_value = _normalize_gate(g_value, g_total + g_sink_eps)
            g_total = g_value + g_value.shuffle_xor(4, 32)
            g_total = g_total + g_total.shuffle_xor(8, 32)
            g_value = _normalize_gate(g_value, g_total + g_sink_eps)
            g_carried = yield [g_value.ir_value()]
        g_value = fx.Float32(g_carried)
        g_comb[g_token, g_lane] = g_value

    @flyc.kernel(known_block_size=(160, 1, 1))
    def mhc_wmma_tdm_wave(
        residual: fx.Tensor,
        packed: fx.Tensor,
        global_parts: fx.Tensor,
        previous: fx.Tensor,
        collapsed: fx.Tensor,
        rows: fx.Int32,
        original: fx.Tensor,
        hidden: fx.Tensor,
        previous_post: fx.Tensor,
        previous_comb: fx.Tensor,
        sums: fx.Tensor,
        scale: fx.Tensor,
        base: fx.Tensor,
        post: fx.Tensor,
        comb: fx.Tensor,
        pre: fx.Tensor,
        weight: fx.Tensor,
        output: fx.Tensor,
        quant: fx.Tensor,
        scales: fx.Tensor,
        epsilon: fx.Float32,
        pre_eps: fx.Float32,
        sink_eps: fx.Float32,
        multiplier: fx.Float32,
        norm_eps: fx.Float32,
    ):
        thread = fx.thread_idx.x
        lane = thread % 32
        wave = fx.Int32(fx.rocdl.wave_id())
        half = lane // 16
        split = fx.block_idx.x
        base_row = fx.Int32(0) if const_expr(shape_rows == 1) else fx.block_idx.y * 1
        storage = fx.SharedAllocator().allocate(Staging)
        raw_inputs = storage.inputs.peek().view(fx.make_layout(1800, 1))
        folded_shared = storage.collapsed.peek().view(fx.make_layout(384, 1))
        partials = storage.partials.peek().view(
            fx.make_layout((1, 5, 36), (180, 36, 1))
        )
        norms = storage.norms.peek().view(fx.make_layout((2, 1, 1), (1, 1, 1)))
        gate_totals = storage.gate_totals.peek().view(fx.make_layout((1, 36), (36, 1)))
        cached_scale = storage.cached_scale.peek().view(fx.make_layout(3, 1))
        cached_base = storage.cached_base.peek().view(fx.make_layout(24, 1))
        # Existing workgroup and cluster joins precede the gate consumers.
        if thread < 3:
            cached_scale[thread] = scale[thread]
        if thread < 24:
            cached_base[thread] = base[thread]
        residual_buffer = ptr_buf_tensor(residual, fx.BFloat16, unit_elems=8)
        packed_buffer = ptr_buf_tensor(packed, fx.BFloat16, unit_elems=8)

        # A single 2D request treats residual as [token*4, H]. For KC32,
        # pad every four physical rows (256 bytes), retaining vector alignment.
        descriptor = tdm.make_tensor_descriptor_2d(
            original if const_expr(fuse_post) else residual,
            raw_inputs,
            global_offset=(
                fx.arith.index_cast(T.index, (base_row * 4).ir_value()),
                fx.arith.index_cast(T.index, (split * 320 + wave * 64).ir_value()),
            ),
            tensor_shape=(4, width),
            strides=(width, 1),
            tile_shape=(4, 64),
            elem_bytes=2,
            pad_interval=64,
            pad_amount=8,
            num_warps=1,
            lds_byte_offset=fx.arith.index_cast(T.index, (wave * 720).ir_value()),
            oob_outer_bound=(rows * 4).ir_value(),
        )
        tdm.tensor_load_2d(descriptor, cache_policy=1)
        if const_expr(fuse_post):
            descriptor = tdm.make_tensor_descriptor_2d(
                hidden,
                raw_inputs,
                global_offset=(
                    fx.arith.index_cast(T.index, base_row.ir_value()),
                    fx.arith.index_cast(T.index, (split * 320 + wave * 64).ir_value()),
                ),
                tensor_shape=(1, width),
                strides=(width, 1),
                tile_shape=(1, 64),
                elem_bytes=2,
                pad_interval=64,
                pad_amount=8,
                num_warps=1,
                lds_byte_offset=fx.arith.index_cast(
                    T.index, (wave * 720 + 576).ir_value()
                ),
                oob_outer_bound=rows.ir_value(),
            )
            tdm.tensor_load_2d(descriptor, cache_policy=1)
        # Overlap packed-weight loads with the independent TDM requests.
        prefetched = []
        for column_part in range_constexpr(2):
            for source in range_constexpr(4):
                for operand in range_constexpr(3):
                    offset = (
                        ((split * 10 + wave * 2 + column_part) * 4 + source) * 1536
                        + half * 128
                        + lane % 16 * 8
                        + operand * 512
                    )
                    first = buf_copy_load(packed_buffer, offset // 8, fx.BFloat16, 8)
                    second = buf_copy_load(
                        packed_buffer, (offset + 256) // 8, fx.BFloat16, 8
                    )
                    value = fx.make_rmem_tensor(16, fx.BFloat16)
                    value.store(first.shuffle(second, list(range(16))))
                    prefetched.append(value)
        tdm.tensor_wait(0)
        rnorm, xnorm = [], []
        for part in range_constexpr(1):
            local = lane // 8 + part * 4
            row = base_row + local
            valid = (row < rows) & (local < 1)
            safe = valid.select(row, fx.Int32(0))
            local_column = lane % 8 * 8
            column = wave * 64 + local_column
            address = wave * 360 + local * 288 + local_column
            total, folded_total = fx.Float32(0.0), fx.Float32(0.0)
            if valid:
                pre_coefficients = fx.add_offset(fx.get_iter(previous), safe * 4).load(
                    T.vec(4, T.f32)
                )
                if const_expr(fuse_post):
                    post_coefficients = fx.add_offset(
                        fx.get_iter(previous_post), safe * 4
                    ).load(T.vec(4, T.f32))
                    combination_coefficients = [
                        fx.add_offset(
                            fx.get_iter(previous_comb), safe * 16 + i * 4
                        ).load(T.vec(4, T.f32))
                        for i in range_constexpr(4)
                    ]
                inputs = []
                for source in range_constexpr(4):
                    inputs.append(
                        fx.add_offset(fx.get_iter(raw_inputs), address + source * 72)
                        .load(T.vec(8, T.bf16))
                        .to(fx.Float32)
                    )
                if const_expr(fuse_post):
                    hidden_values = (
                        fx.add_offset(
                            fx.get_iter(raw_inputs),
                            wave * 360
                            + 288
                            + local * 64
                            + local // 1 * 8
                            + local_column,
                        )
                        .load(T.vec(8, T.bf16))
                        .to(fx.Float32)
                    )
                fold = fx.Vector.filled(8, 0.0, fx.Float32)
                squares = fx.Vector.filled(8, 0.0, fx.Float32)
                for source in range_constexpr(4):
                    if const_expr(fuse_post):
                        mixed = fx.fma(
                            hidden_values,
                            fx.Vector.filled(8, post_coefficients[source], fx.Float32),
                            inputs[0] * combination_coefficients[0][source],
                        )
                        for origin in range_constexpr(1, 4):
                            mixed = fx.fma(
                                inputs[origin],
                                fx.Vector.filled(
                                    8,
                                    combination_coefficients[origin][source],
                                    fx.Float32,
                                ),
                                mixed,
                            )
                        rounded = mixed.to(fx.BFloat16)
                        fx.add_offset(
                            fx.get_iter(raw_inputs), address + source * 72
                        ).store(rounded)
                        if valid:
                            buf_copy_store(
                                residual_buffer,
                                ((row * 4 + source) * width + split * 320 + column)
                                // 8,
                                rounded,
                                fx.BFloat16,
                                8,
                                cache_modifier=1,
                            )
                    else:
                        rounded = inputs[source].to(fx.BFloat16)
                    values = rounded.to(fx.Float32)
                    squares = fx.fma(values, values, squares)
                    fold = fold + values * pre_coefficients[source]
                fold = fold.to(fx.BFloat16).to(fx.Float32)
                folded_address = local * 384 + (column ^ ((local % 16) * 8))
                fx.add_offset(fx.get_iter(folded_shared), folded_address).store(
                    fold.to(fx.BFloat16)
                )
                for item in range_constexpr(8):
                    total = total + squares[item]
                    folded_total = fx.fma(fold[item], fold[item], folded_total)
            for shift in (4, 2, 1):
                total = total + total.shuffle_xor(shift, 32)
                folded_total = folded_total + folded_total.shuffle_xor(shift, 32)
            rnorm.append(total)
            xnorm.append(folded_total)
        # The DMA slot is wave-private; only its LDS users must finish.
        _wait_wave_lds()
        local_row = lane % 16
        row = base_row + local_row
        atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        accumulators = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(2)]
        for target in range_constexpr(2):
            accumulators[target].store(fx.Vector.filled(8, 0.0, fx.Float32))
        for column_part in range_constexpr(2):
            for source in range_constexpr(4):
                address = (
                    wave * 360
                    + local_row * 288
                    + source * 72
                    + column_part * 32
                    + half * 8
                )
                first = fx.Vector.filled(8, 0.0, fx.BFloat16)
                second = fx.Vector.filled(8, 0.0, fx.BFloat16)
                if local_row < 1:
                    first = fx.add_offset(fx.get_iter(raw_inputs), address).load(
                        T.vec(8, T.bf16)
                    )
                    second = fx.add_offset(fx.get_iter(raw_inputs), address + 16).load(
                        T.vec(8, T.bf16)
                    )
                activation = fx.make_rmem_tensor(16, fx.BFloat16)
                activation.store(first.shuffle(second, list(range(16))))
                for operand in range_constexpr(3):
                    weights = prefetched[(column_part * 4 + source) * 3 + operand]
                    fx.gemm(
                        atom,
                        accumulators[operand // 2],
                        weights,
                        activation,
                        accumulators[operand // 2],
                    )
        if local_row < 1:
            for item in range_constexpr(8):
                partials[local_row, wave, half * 8 + item] = accumulators[0].load()[
                    item
                ]
                partials[local_row, wave, 16 + half * 8 + item] = accumulators[
                    1
                ].load()[item]
        for part in range_constexpr(1):
            local = lane // 8 + part * 4
            if (lane % 8 == 0) & (local < 1):
                norm_partial = fx.Vector.from_elements(
                    [rnorm[part], xnorm[part], fx.Float32(0.0), fx.Float32(0.0)],
                    fx.Float32,
                )
                fx.add_offset(
                    fx.get_iter(partials), (local * 5 + wave) * 36 + 32
                ).store(norm_partial)
        fx.gpu.barrier()
        # Adjacent threads publish adjacent float4 vectors after the LDS
        # transpose. This avoids one scattered projection store per token lane.
        publish_row = thread // 9
        publish_column = thread % 9 * 4
        if (publish_row < 1) & (base_row + publish_row < rows):
            published = fx.Vector.filled(4, 0.0, fx.Float32)
            for other in range_constexpr(5):
                local_partial_offset = (publish_row * 5 + other) * 36 + publish_column
                local_partial = fx.add_offset(
                    fx.get_iter(partials), local_partial_offset
                ).load(T.vec(4, T.f32))
                published = published + local_partial
            address = ((base_row + publish_row) * 16 + split) * 36 + publish_column
            fx.add_offset(fx.get_iter(global_parts), address).store(published)

        # Publish the disjoint projection and normalize_norm partials before the cluster join.
        fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Release)
        cluster.cluster_barrier()
        fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Acquire)
        base_row = fx.Int32(0) if const_expr(shape_rows == 1) else fx.block_idx.y * 1
        # Sixteen adjacent lanes read the split norms in one load issue.
        # Each lane group owns one complete token and meets before its LDS store.
        if thread < 16:
            parallel_norm_local = thread // 16
            parallel_norm_token = base_row + parallel_norm_local
            if parallel_norm_token < rows:
                parallel_norm_square = global_parts[
                    parallel_norm_token, thread % 16, 33
                ]
                for parallel_norm_shift in (8, 4, 2, 1):
                    parallel_norm_square = (
                        parallel_norm_square
                        + parallel_norm_square.shuffle_xor(parallel_norm_shift, 32)
                    )
                if thread % 16 == 0:
                    norms[0, parallel_norm_local, 0] = fx.rsqrt(
                        parallel_norm_square * fx.Float32(1.0 / width) + norm_eps
                    )
        for parallel_gate_offset in range_constexpr(1):
            parallel_gate_local = split + parallel_gate_offset * 16
            parallel_gate_token = base_row + parallel_gate_local
            if (
                (thread < 144)
                & (parallel_gate_local < 1)
                & (parallel_gate_token < rows)
            ):
                parallel_gate_column = thread // 16 * 4
                parallel_gate_vector = fx.Vector.filled(4, 0.0, fx.Float32)
                for parallel_gate_step in range_constexpr(1):
                    parallel_gate_split = thread % 16 + parallel_gate_step * 16
                    parallel_gate_address = (
                        parallel_gate_token * 16 + parallel_gate_split
                    ) * 36 + parallel_gate_column
                    parallel_gate_part = fx.add_offset(
                        fx.get_iter(global_parts), parallel_gate_address
                    ).load(T.vec(4, T.f32))
                    parallel_gate_vector = parallel_gate_vector + parallel_gate_part
                parallel_gate_components = []
                for parallel_gate_component in range_constexpr(4):
                    parallel_gate_value = parallel_gate_vector[parallel_gate_component]
                    for parallel_gate_shift in (8, 4, 2, 1):
                        parallel_gate_value = (
                            parallel_gate_value
                            + parallel_gate_value.shuffle_xor(parallel_gate_shift, 32)
                        )
                    parallel_gate_components.append(parallel_gate_value)
                if thread % 16 == 0:
                    parallel_gate_result = fx.Vector.from_elements(
                        parallel_gate_components, fx.Float32
                    )
                    fx.add_offset(
                        fx.get_iter(gate_totals),
                        parallel_gate_local * 36 + parallel_gate_column,
                    ).store(parallel_gate_result)
        fx.gpu.barrier()
        if thread < 32:
            quad_gate_local = split + (thread // 16) * 16
            quad_gate_token = base_row + quad_gate_local
            if (quad_gate_local < 1) & (quad_gate_token < rows):
                mhc_lane_gates(
                    gate_totals,
                    cached_scale,
                    cached_base,
                    post,
                    comb,
                    pre,
                    epsilon,
                    pre_eps,
                    sink_eps,
                    multiplier,
                    quad_gate_local,
                    quad_gate_token,
                )
        else:
            weight_buffer = ptr_buf_tensor(weight, fx.BFloat16, unit_elems=8)
            output_buffer = ptr_buf_tensor(output, fx.BFloat16, unit_elems=8)
            if const_expr(quantize):
                quant_buffer = ptr_buf_tensor(quant, fx.Float8E4M3FN, unit_elems=8)
            for normalize_chunk in range(
                fx.Int32(0), fx.Int32(1), fx.Int32(1), unroll=1
            ):
                normalize_linear = (thread - 32) * 8 + fx.Int32(normalize_chunk) * 1024
                normalize_local_row = normalize_linear // 320
                normalize_column = normalize_linear % 320
                normalize_row = base_row + normalize_local_row
                if (normalize_local_row < 1) & (normalize_row < rows):
                    normalize_address = normalize_local_row * 384 + (
                        normalize_column ^ ((normalize_local_row % 16) * 8)
                    )
                    normalize_values = (
                        fx.add_offset(fx.get_iter(folded_shared), normalize_address)
                        .load(T.vec(8, T.bf16))
                        .to(fx.Float32)
                    )
                    normalize_global_column = split * 320 + normalize_column
                    normalize_weights = buf_copy_load(
                        weight_buffer, normalize_global_column // 8, fx.BFloat16, 8
                    ).to(fx.Float32)
                    normalize_norm = norms[0, normalize_local_row, 0]
                    normalize_rounded = (
                        ((normalize_values * normalize_norm) * normalize_weights)
                        .to(fx.BFloat16)
                        .to(fx.Float32)
                    )
                    buf_copy_store(
                        output_buffer,
                        (normalize_row * width + normalize_global_column) // 8,
                        normalize_rounded.to(fx.BFloat16),
                        fx.BFloat16,
                        8,
                    )
                    if const_expr(quantize):
                        normalize_peak = fx.Float32(1e-10)
                        for normalize_item in range_constexpr(8):
                            normalize_peak = fx.maxnumf(
                                normalize_peak,
                                fx.absf(normalize_rounded[normalize_item]),
                            )
                        for normalize_shift in (2, 1):
                            normalize_peak = fx.maxnumf(
                                normalize_peak,
                                normalize_peak.shuffle_xor(normalize_shift, 32),
                            )
                        normalize_exponent = (
                            (normalize_peak.bitcast(fx.Int32) + 0x1FFFFF) >> 23
                        ) - 8
                        normalize_codes = _packed_mxfp8(
                            normalize_rounded, normalize_exponent
                        )
                        buf_copy_store(
                            quant_buffer,
                            (normalize_row * width + normalize_global_column) // 8,
                            normalize_codes,
                            fx.Float8E4M3FN,
                            8,
                        )
                        if thread % 4 == 0:
                            scales[normalize_row, normalize_global_column // 32] = (
                                normalize_exponent.to(fx.Uint8)
                            )

    @flyc.jit
    def launch(
        residual: fx.Tensor,
        packed: fx.Tensor,
        sums: fx.Tensor,
        scale: fx.Tensor,
        base: fx.Tensor,
        post: fx.Tensor,
        comb: fx.Tensor,
        pre: fx.Tensor,
        previous: fx.Tensor,
        weight: fx.Tensor,
        output: fx.Tensor,
        quant: fx.Tensor,
        scales: fx.Tensor,
        epsilon: fx.Float32,
        pre_eps: fx.Float32,
        sink_eps: fx.Float32,
        multiplier: fx.Float32,
        norm_eps: fx.Float32,
        parts: fx.Tensor,
        rows: fx.Int32,
        original: fx.Tensor,
        hidden: fx.Tensor,
        previous_post: fx.Tensor,
        previous_comb: fx.Tensor,
        collapsed: fx.Tensor,
        stream: fx.Stream,
    ):
        if const_expr(scope in ("full", "fused")):
            mhc_wmma_tdm_wave(
                residual,
                packed,
                parts,
                previous,
                collapsed,
                rows,
                original,
                hidden,
                previous_post,
                previous_comb,
                sums,
                scale,
                base,
                post,
                comb,
                pre,
                weight,
                output,
                quant,
                scales,
                epsilon,
                pre_eps,
                sink_eps,
                multiplier,
                norm_eps,
                value_attrs={"rocdl.cluster_dims": "16,1,1"},
            ).launch(grid=(16, (rows + 0) // 1, 1), block=(160, 1, 1), stream=stream)

    return launch


@cache
def _build_two(
    device,
    width,
    repeats,
    quantize,
    fuse_post,
    splits,
    prefill=False,
    scope="full",
    large=False,
    shape_rows=0,
):

    @fx.struct
    class Staging:
        inputs: fx.Array[fx.BFloat16, 3600, 16]
        collapsed: fx.Array[fx.BFloat16, 768, 16]
        partials: fx.Array[fx.Float32, 340, 16]
        norms: fx.Array[fx.Float32, 4, 16]
        gate_totals: fx.Array[fx.Float32, 72, 16]
        cached_scale: fx.Array[fx.Float32, 3, 16]
        cached_base: fx.Array[fx.Float32, 24, 16]

    @flyc.jit
    def mhc_lane_gates(
        g_parts: fx.Tensor,
        g_scale: fx.Tensor,
        g_base: fx.Tensor,
        g_post: fx.Tensor,
        g_comb: fx.Tensor,
        g_pre: fx.Tensor,
        g_epsilon: fx.Float32,
        g_pre_eps: fx.Float32,
        g_sink_eps: fx.Float32,
        g_multiplier: fx.Float32,
        g_local: fx.Int32,
        g_token: fx.Int32,
    ):
        # Sixteen lanes represent one 4x4 matrix. XOR 1/2 reduces
        # columns within a row; XOR 4/8 reduces rows within a column.
        g_lane = fx.thread_idx.x % 16
        g_row = g_lane // 4
        g_column = g_lane % 4
        g_square = g_parts[g_local, 32]
        g_rms = fx.rsqrt(g_square * fx.Float32(1.0 / (4 * width)) + g_epsilon)
        if g_row == 0:
            g_before = (
                g_parts[g_local, g_column] * g_rms * g_scale[0] + g_base[g_column]
            )
            g_after = (
                g_parts[g_local, 4 + g_column] * g_rms * g_scale[1]
                + g_base[4 + g_column]
            )
            g_pre[g_token, g_column] = (
                _normalize_gate(fx.Float32(1.0), fx.exp(-g_before) + 1.0) + g_pre_eps
            )
            g_post[g_token, g_column] = _normalize_gate(
                g_multiplier, fx.exp(-g_after) + 1.0
            )
        g_projection = g_parts[g_local, 8 + g_lane]
        if g_row >= 2:
            g_projection = g_projection + g_parts[g_local, 16 + g_lane]
        g_logit = g_projection * g_rms * g_scale[2] + g_base[8 + g_lane]
        g_peak = fx.maxnumf(g_logit, g_logit.shuffle_xor(1, 32))
        g_peak = fx.maxnumf(g_peak, g_peak.shuffle_xor(2, 32))
        g_value = fx.exp(g_logit - g_peak)
        g_total = g_value + g_value.shuffle_xor(1, 32)
        g_total = g_total + g_total.shuffle_xor(2, 32)
        g_value = _normalize_gate(g_value, g_total) + g_sink_eps
        g_total = g_value + g_value.shuffle_xor(4, 32)
        g_total = g_total + g_total.shuffle_xor(8, 32)
        g_value = _normalize_gate(g_value, g_total + g_sink_eps)
        g_carried = [g_value.ir_value()]
        for g_iteration, g_state in range(
            fx.Int32(1), fx.Int32(repeats), fx.Int32(1), init=g_carried, unroll=2
        ):
            g_value = fx.Float32(g_state[0])
            g_total = g_value + g_value.shuffle_xor(1, 32)
            g_total = g_total + g_total.shuffle_xor(2, 32)
            g_value = _normalize_gate(g_value, g_total + g_sink_eps)
            g_total = g_value + g_value.shuffle_xor(4, 32)
            g_total = g_total + g_total.shuffle_xor(8, 32)
            g_value = _normalize_gate(g_value, g_total + g_sink_eps)
            g_carried = yield [g_value.ir_value()]
        g_value = fx.Float32(g_carried)
        g_comb[g_token, g_lane] = g_value

    @flyc.kernel(known_block_size=(160, 1, 1))
    def mhc_wmma_tdm_wave(
        residual: fx.Tensor,
        packed: fx.Tensor,
        global_parts: fx.Tensor,
        previous: fx.Tensor,
        collapsed: fx.Tensor,
        rows: fx.Int32,
        original: fx.Tensor,
        hidden: fx.Tensor,
        previous_post: fx.Tensor,
        previous_comb: fx.Tensor,
        sums: fx.Tensor,
        scale: fx.Tensor,
        base: fx.Tensor,
        post: fx.Tensor,
        comb: fx.Tensor,
        pre: fx.Tensor,
        weight: fx.Tensor,
        output: fx.Tensor,
        quant: fx.Tensor,
        scales: fx.Tensor,
        epsilon: fx.Float32,
        pre_eps: fx.Float32,
        sink_eps: fx.Float32,
        multiplier: fx.Float32,
        norm_eps: fx.Float32,
    ):
        thread = fx.thread_idx.x
        lane = thread % 32
        wave = fx.Int32(fx.rocdl.wave_id())
        half = lane // 16
        split = fx.block_idx.x
        base_row = (
            fx.Int32(0) if const_expr(0 < shape_rows <= 2) else fx.block_idx.y * 2
        )
        storage = fx.SharedAllocator().allocate(Staging)
        raw_inputs = storage.inputs.peek().view(fx.make_layout(3600, 1))
        folded_shared = storage.collapsed.peek().view(fx.make_layout(768, 1))
        partials = storage.partials.peek().view(
            fx.make_layout((2, 5, 34), (170, 34, 1))
        )
        norms = storage.norms.peek().view(fx.make_layout((2, 2, 1), (2, 1, 1)))
        gate_totals = storage.gate_totals.peek().view(fx.make_layout((2, 36), (36, 1)))
        cached_scale = storage.cached_scale.peek().view(fx.make_layout(3, 1))
        cached_base = storage.cached_base.peek().view(fx.make_layout(24, 1))
        # Existing workgroup and cluster joins precede the gate consumers.
        if thread < 3:
            cached_scale[thread] = scale[thread]
        if thread < 24:
            cached_base[thread] = base[thread]
        residual_buffer = ptr_buf_tensor(residual, fx.BFloat16, unit_elems=8)
        packed_buffer = ptr_buf_tensor(packed, fx.BFloat16, unit_elems=8)

        # A single 2D request treats residual as [token*4, H]. For KC32,
        # pad every four physical rows (256 bytes), retaining vector alignment.
        descriptor = tdm.make_tensor_descriptor_2d(
            original if const_expr(fuse_post) else residual,
            raw_inputs,
            global_offset=(
                fx.arith.index_cast(T.index, (base_row * 4).ir_value()),
                fx.arith.index_cast(T.index, (split * 320 + wave * 64).ir_value()),
            ),
            tensor_shape=(8, width),
            strides=(width, 1),
            tile_shape=(8, 64),
            elem_bytes=2,
            pad_interval=64,
            pad_amount=8,
            num_warps=1,
            lds_byte_offset=fx.arith.index_cast(T.index, (wave * 1440).ir_value()),
            oob_outer_bound=(rows * 4).ir_value(),
        )
        tdm.tensor_load_2d(descriptor, cache_policy=1)
        if const_expr(fuse_post):
            descriptor = tdm.make_tensor_descriptor_2d(
                hidden,
                raw_inputs,
                global_offset=(
                    fx.arith.index_cast(T.index, base_row.ir_value()),
                    fx.arith.index_cast(T.index, (split * 320 + wave * 64).ir_value()),
                ),
                tensor_shape=(2, width),
                strides=(width, 1),
                tile_shape=(2, 64),
                elem_bytes=2,
                pad_interval=64,
                pad_amount=8,
                num_warps=1,
                lds_byte_offset=fx.arith.index_cast(
                    T.index, (wave * 1440 + 1152).ir_value()
                ),
                oob_outer_bound=rows.ir_value(),
            )
            tdm.tensor_load_2d(descriptor, cache_policy=1)
        # Overlap packed-weight loads with the independent TDM requests.
        prefetched = []
        for column_part in range_constexpr(2):
            for source in range_constexpr(4):
                for operand in range_constexpr(3):
                    offset = (
                        ((split * 10 + wave * 2 + column_part) * 4 + source) * 1536
                        + half * 128
                        + lane % 16 * 8
                        + operand * 512
                    )
                    first = buf_copy_load(packed_buffer, offset // 8, fx.BFloat16, 8)
                    second = buf_copy_load(
                        packed_buffer, (offset + 256) // 8, fx.BFloat16, 8
                    )
                    value = fx.make_rmem_tensor(16, fx.BFloat16)
                    value.store(first.shuffle(second, list(range(16))))
                    prefetched.append(value)
        tdm.tensor_wait(0)
        rnorm, xnorm = [], []
        for part in range_constexpr(1):
            local = lane // 8 + part * 4
            row = base_row + local
            valid = (row < rows) & (local < 2)
            safe = valid.select(row, fx.Int32(0))
            local_column = lane % 8 * 8
            column = wave * 64 + local_column
            address = wave * 720 + local * 288 + local_column
            total, folded_total = fx.Float32(0.0), fx.Float32(0.0)
            if valid:
                pre_coefficients = fx.add_offset(fx.get_iter(previous), safe * 4).load(
                    T.vec(4, T.f32)
                )
                if const_expr(fuse_post):
                    post_coefficients = fx.add_offset(
                        fx.get_iter(previous_post), safe * 4
                    ).load(T.vec(4, T.f32))
                    combination_coefficients = [
                        fx.add_offset(
                            fx.get_iter(previous_comb), safe * 16 + i * 4
                        ).load(T.vec(4, T.f32))
                        for i in range_constexpr(4)
                    ]
                inputs = []
                for source in range_constexpr(4):
                    inputs.append(
                        fx.add_offset(fx.get_iter(raw_inputs), address + source * 72)
                        .load(T.vec(8, T.bf16))
                        .to(fx.Float32)
                    )
                if const_expr(fuse_post):
                    hidden_values = (
                        fx.add_offset(
                            fx.get_iter(raw_inputs),
                            wave * 720
                            + 576
                            + local * 64
                            + local // 1 * 8
                            + local_column,
                        )
                        .load(T.vec(8, T.bf16))
                        .to(fx.Float32)
                    )
                fold = fx.Vector.filled(8, 0.0, fx.Float32)
                squares = fx.Vector.filled(8, 0.0, fx.Float32)
                for source in range_constexpr(4):
                    if const_expr(fuse_post):
                        mixed = fx.fma(
                            hidden_values,
                            fx.Vector.filled(8, post_coefficients[source], fx.Float32),
                            inputs[0] * combination_coefficients[0][source],
                        )
                        for origin in range_constexpr(1, 4):
                            mixed = fx.fma(
                                inputs[origin],
                                fx.Vector.filled(
                                    8,
                                    combination_coefficients[origin][source],
                                    fx.Float32,
                                ),
                                mixed,
                            )
                        rounded = mixed.to(fx.BFloat16)
                        fx.add_offset(
                            fx.get_iter(raw_inputs), address + source * 72
                        ).store(rounded)
                        if valid:
                            buf_copy_store(
                                residual_buffer,
                                ((row * 4 + source) * width + split * 320 + column)
                                // 8,
                                rounded,
                                fx.BFloat16,
                                8,
                                cache_modifier=1,
                            )
                    else:
                        rounded = inputs[source].to(fx.BFloat16)
                    values = rounded.to(fx.Float32)
                    squares = fx.fma(values, values, squares)
                    fold = fold + values * pre_coefficients[source]
                fold = fold.to(fx.BFloat16).to(fx.Float32)
                folded_address = local * 384 + (column ^ ((local % 16) * 8))
                fx.add_offset(fx.get_iter(folded_shared), folded_address).store(
                    fold.to(fx.BFloat16)
                )
                for item in range_constexpr(8):
                    total = total + squares[item]
                    folded_total = fx.fma(fold[item], fold[item], folded_total)
            for shift in (4, 2, 1):
                total = total + total.shuffle_xor(shift, 32)
                folded_total = folded_total + folded_total.shuffle_xor(shift, 32)
            rnorm.append(total)
            xnorm.append(folded_total)
        # The DMA slot is wave-private; only its LDS users must finish.
        _wait_wave_lds()
        local_row = lane % 16
        row = base_row + local_row
        atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        accumulators = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(2)]
        for target in range_constexpr(2):
            accumulators[target].store(fx.Vector.filled(8, 0.0, fx.Float32))
        for column_part in range_constexpr(2):
            for source in range_constexpr(4):
                address = (
                    wave * 720
                    + local_row * 288
                    + source * 72
                    + column_part * 32
                    + half * 8
                )
                first = fx.Vector.filled(8, 0.0, fx.BFloat16)
                second = fx.Vector.filled(8, 0.0, fx.BFloat16)
                if local_row < 2:
                    first = fx.add_offset(fx.get_iter(raw_inputs), address).load(
                        T.vec(8, T.bf16)
                    )
                    second = fx.add_offset(fx.get_iter(raw_inputs), address + 16).load(
                        T.vec(8, T.bf16)
                    )
                activation = fx.make_rmem_tensor(16, fx.BFloat16)
                activation.store(first.shuffle(second, list(range(16))))
                for operand in range_constexpr(3):
                    weights = prefetched[(column_part * 4 + source) * 3 + operand]
                    fx.gemm(
                        atom,
                        accumulators[operand // 2],
                        weights,
                        activation,
                        accumulators[operand // 2],
                    )
        if local_row < 2:
            for item in range_constexpr(8):
                partials[local_row, wave, half * 8 + item] = accumulators[0].load()[
                    item
                ]
                partials[local_row, wave, 16 + half * 8 + item] = accumulators[
                    1
                ].load()[item]
        for part in range_constexpr(1):
            local = lane // 8 + part * 4
            if (lane % 8 == 0) & (local < 2):
                partials[local, wave, 32] = rnorm[part]
                partials[local, wave, 33] = xnorm[part]
        fx.gpu.barrier()
        # Adjacent threads publish adjacent float4 vectors after the LDS
        # transpose. This avoids one scattered projection store per token lane.
        publish_row = thread // 9
        publish_column = thread % 9 * 4
        if (publish_row < 2) & (base_row + publish_row < rows):
            published = []
            for item in range_constexpr(4):
                value = fx.Float32(0.0)
                for other in range_constexpr(5):
                    if publish_column < 32:
                        value = (
                            value + partials[publish_row, other, publish_column + item]
                        )
                    else:
                        if const_expr(item < 2):
                            value = value + partials[publish_row, other, 32 + item]
                published.append(value)
            address = ((base_row + publish_row) * 16 + split) * 36 + publish_column
            fx.add_offset(fx.get_iter(global_parts), address).store(
                fx.Vector.from_elements(published, fx.Float32)
            )

        # Publish the disjoint projection and normalize_norm partials before the cluster join.
        fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Release)
        cluster.cluster_barrier()
        fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Acquire)
        base_row = (
            fx.Int32(0) if const_expr(0 < shape_rows <= 2) else fx.block_idx.y * 2
        )
        # Sixteen adjacent lanes read the split norms in one load issue.
        # Each lane group owns one complete token and meets before its LDS store.
        if thread < 32:
            parallel_norm_local = thread // 16
            parallel_norm_token = base_row + parallel_norm_local
            if parallel_norm_token < rows:
                parallel_norm_square = global_parts[
                    parallel_norm_token, thread % 16, 33
                ]
                for parallel_norm_shift in (8, 4, 2, 1):
                    parallel_norm_square = (
                        parallel_norm_square
                        + parallel_norm_square.shuffle_xor(parallel_norm_shift, 32)
                    )
                if thread % 16 == 0:
                    norms[0, parallel_norm_local, 0] = fx.rsqrt(
                        parallel_norm_square * fx.Float32(1.0 / width) + norm_eps
                    )
        for parallel_gate_offset in range_constexpr(1):
            parallel_gate_local = split + parallel_gate_offset * 16
            parallel_gate_token = base_row + parallel_gate_local
            if (
                (thread < 144)
                & (parallel_gate_local < 2)
                & (parallel_gate_token < rows)
            ):
                parallel_gate_column = thread // 16 * 4
                parallel_gate_vector = fx.Vector.filled(4, 0.0, fx.Float32)
                for parallel_gate_step in range_constexpr(1):
                    parallel_gate_split = thread % 16 + parallel_gate_step * 16
                    parallel_gate_address = (
                        parallel_gate_token * 16 + parallel_gate_split
                    ) * 36 + parallel_gate_column
                    parallel_gate_part = fx.add_offset(
                        fx.get_iter(global_parts), parallel_gate_address
                    ).load(T.vec(4, T.f32))
                    parallel_gate_vector = parallel_gate_vector + parallel_gate_part
                parallel_gate_components = []
                for parallel_gate_component in range_constexpr(4):
                    parallel_gate_value = parallel_gate_vector[parallel_gate_component]
                    for parallel_gate_shift in (8, 4, 2, 1):
                        parallel_gate_value = (
                            parallel_gate_value
                            + parallel_gate_value.shuffle_xor(parallel_gate_shift, 32)
                        )
                    parallel_gate_components.append(parallel_gate_value)
                if thread % 16 == 0:
                    parallel_gate_result = fx.Vector.from_elements(
                        parallel_gate_components, fx.Float32
                    )
                    fx.add_offset(
                        fx.get_iter(gate_totals),
                        parallel_gate_local * 36 + parallel_gate_column,
                    ).store(parallel_gate_result)
        fx.gpu.barrier()
        if thread < 32:
            quad_gate_local = split + (thread // 16) * 16
            quad_gate_token = base_row + quad_gate_local
            if (quad_gate_local < 2) & (quad_gate_token < rows):
                mhc_lane_gates(
                    gate_totals,
                    cached_scale,
                    cached_base,
                    post,
                    comb,
                    pre,
                    epsilon,
                    pre_eps,
                    sink_eps,
                    multiplier,
                    quad_gate_local,
                    quad_gate_token,
                )
        else:
            weight_buffer = ptr_buf_tensor(weight, fx.BFloat16, unit_elems=8)
            output_buffer = ptr_buf_tensor(output, fx.BFloat16, unit_elems=8)
            if const_expr(quantize):
                quant_buffer = ptr_buf_tensor(quant, fx.Float8E4M3FN, unit_elems=8)
            for normalize_chunk in range(
                fx.Int32(0),
                fx.Int32(
                    (min(2, shape_rows) * 320 + 1023) // 1024 if shape_rows > 0 else 1
                ),
                fx.Int32(1),
                unroll=1,
            ):
                normalize_linear = (thread - 32) * 8 + fx.Int32(normalize_chunk) * 1024
                normalize_local_row = normalize_linear // 320
                normalize_column = normalize_linear % 320
                normalize_row = base_row + normalize_local_row
                if (normalize_local_row < 2) & (normalize_row < rows):
                    normalize_address = normalize_local_row * 384 + (
                        normalize_column ^ ((normalize_local_row % 16) * 8)
                    )
                    normalize_values = (
                        fx.add_offset(fx.get_iter(folded_shared), normalize_address)
                        .load(T.vec(8, T.bf16))
                        .to(fx.Float32)
                    )
                    normalize_global_column = split * 320 + normalize_column
                    normalize_weights = buf_copy_load(
                        weight_buffer, normalize_global_column // 8, fx.BFloat16, 8
                    ).to(fx.Float32)
                    normalize_norm = norms[0, normalize_local_row, 0]
                    normalize_rounded = (
                        ((normalize_values * normalize_norm) * normalize_weights)
                        .to(fx.BFloat16)
                        .to(fx.Float32)
                    )
                    buf_copy_store(
                        output_buffer,
                        (normalize_row * width + normalize_global_column) // 8,
                        normalize_rounded.to(fx.BFloat16),
                        fx.BFloat16,
                        8,
                    )
                    if const_expr(quantize):
                        normalize_peak = fx.Float32(1e-10)
                        for normalize_item in range_constexpr(8):
                            normalize_peak = fx.maxnumf(
                                normalize_peak,
                                fx.absf(normalize_rounded[normalize_item]),
                            )
                        for normalize_shift in (2, 1):
                            normalize_peak = fx.maxnumf(
                                normalize_peak,
                                normalize_peak.shuffle_xor(normalize_shift, 32),
                            )
                        normalize_exponent = (
                            (normalize_peak.bitcast(fx.Int32) + 0x1FFFFF) >> 23
                        ) - 8
                        normalize_codes = _packed_mxfp8(
                            normalize_rounded, normalize_exponent
                        )
                        buf_copy_store(
                            quant_buffer,
                            (normalize_row * width + normalize_global_column) // 8,
                            normalize_codes,
                            fx.Float8E4M3FN,
                            8,
                        )
                        if thread % 4 == 0:
                            scales[normalize_row, normalize_global_column // 32] = (
                                normalize_exponent.to(fx.Uint8)
                            )

    @flyc.jit
    def launch(
        residual: fx.Tensor,
        packed: fx.Tensor,
        sums: fx.Tensor,
        scale: fx.Tensor,
        base: fx.Tensor,
        post: fx.Tensor,
        comb: fx.Tensor,
        pre: fx.Tensor,
        previous: fx.Tensor,
        weight: fx.Tensor,
        output: fx.Tensor,
        quant: fx.Tensor,
        scales: fx.Tensor,
        epsilon: fx.Float32,
        pre_eps: fx.Float32,
        sink_eps: fx.Float32,
        multiplier: fx.Float32,
        norm_eps: fx.Float32,
        parts: fx.Tensor,
        rows: fx.Int32,
        original: fx.Tensor,
        hidden: fx.Tensor,
        previous_post: fx.Tensor,
        previous_comb: fx.Tensor,
        collapsed: fx.Tensor,
        stream: fx.Stream,
    ):
        if const_expr(scope in ("full", "fused")):
            mhc_wmma_tdm_wave(
                residual,
                packed,
                parts,
                previous,
                collapsed,
                rows,
                original,
                hidden,
                previous_post,
                previous_comb,
                sums,
                scale,
                base,
                post,
                comb,
                pre,
                weight,
                output,
                quant,
                scales,
                epsilon,
                pre_eps,
                sink_eps,
                multiplier,
                norm_eps,
                value_attrs={"rocdl.cluster_dims": "16,1,1"},
            ).launch(grid=(16, (rows + 1) // 2, 1), block=(160, 1, 1), stream=stream)

    return launch


@cache
def _build_four(
    device,
    width,
    repeats,
    quantize,
    fuse_post,
    splits,
    prefill=False,
    scope="full",
    large=False,
    shape_rows=0,
):

    @fx.struct
    class Staging:
        inputs: fx.Array[fx.BFloat16, 7200, 16]
        collapsed: fx.Array[fx.BFloat16, 1536, 16]
        partials: fx.Array[fx.Float32, 680, 16]
        norms: fx.Array[fx.Float32, 8, 16]
        gate_totals: fx.Array[fx.Float32, 144, 16]
        cached_scale: fx.Array[fx.Float32, 3, 16]
        cached_base: fx.Array[fx.Float32, 24, 16]

    @flyc.jit
    def mhc_lane_gates(
        g_parts: fx.Tensor,
        g_scale: fx.Tensor,
        g_base: fx.Tensor,
        g_post: fx.Tensor,
        g_comb: fx.Tensor,
        g_pre: fx.Tensor,
        g_epsilon: fx.Float32,
        g_pre_eps: fx.Float32,
        g_sink_eps: fx.Float32,
        g_multiplier: fx.Float32,
        g_local: fx.Int32,
        g_token: fx.Int32,
    ):
        # Sixteen lanes represent one 4x4 matrix. XOR 1/2 reduces
        # columns within a row; XOR 4/8 reduces rows within a column.
        g_lane = fx.thread_idx.x % 16
        g_row = g_lane // 4
        g_column = g_lane % 4
        g_square = g_parts[g_local, 32]
        g_rms = fx.rsqrt(g_square * fx.Float32(1.0 / (4 * width)) + g_epsilon)
        if g_row == 0:
            g_before = (
                g_parts[g_local, g_column] * g_rms * g_scale[0] + g_base[g_column]
            )
            g_after = (
                g_parts[g_local, 4 + g_column] * g_rms * g_scale[1]
                + g_base[4 + g_column]
            )
            g_pre[g_token, g_column] = (
                _normalize_gate(fx.Float32(1.0), fx.exp(-g_before) + 1.0) + g_pre_eps
            )
            g_post[g_token, g_column] = _normalize_gate(
                g_multiplier, fx.exp(-g_after) + 1.0
            )
        g_projection = g_parts[g_local, 8 + g_lane]
        if g_row >= 2:
            g_projection = g_projection + g_parts[g_local, 16 + g_lane]
        g_logit = g_projection * g_rms * g_scale[2] + g_base[8 + g_lane]
        g_peak = fx.maxnumf(g_logit, g_logit.shuffle_xor(1, 32))
        g_peak = fx.maxnumf(g_peak, g_peak.shuffle_xor(2, 32))
        g_value = fx.exp(g_logit - g_peak)
        g_total = g_value + g_value.shuffle_xor(1, 32)
        g_total = g_total + g_total.shuffle_xor(2, 32)
        g_value = _normalize_gate(g_value, g_total) + g_sink_eps
        g_total = g_value + g_value.shuffle_xor(4, 32)
        g_total = g_total + g_total.shuffle_xor(8, 32)
        g_value = _normalize_gate(g_value, g_total + g_sink_eps)
        g_carried = [g_value.ir_value()]
        for g_iteration, g_state in range(
            fx.Int32(1), fx.Int32(repeats), fx.Int32(1), init=g_carried, unroll=8
        ):
            g_value = fx.Float32(g_state[0])
            g_total = g_value + g_value.shuffle_xor(1, 32)
            g_total = g_total + g_total.shuffle_xor(2, 32)
            g_value = _normalize_gate(g_value, g_total + g_sink_eps)
            g_total = g_value + g_value.shuffle_xor(4, 32)
            g_total = g_total + g_total.shuffle_xor(8, 32)
            g_value = _normalize_gate(g_value, g_total + g_sink_eps)
            g_carried = yield [g_value.ir_value()]
        g_value = fx.Float32(g_carried)
        g_comb[g_token, g_lane] = g_value

    @flyc.kernel(known_block_size=(160, 1, 1))
    def mhc_wmma_tdm_wave(
        residual: fx.Tensor,
        packed: fx.Tensor,
        global_parts: fx.Tensor,
        previous: fx.Tensor,
        collapsed: fx.Tensor,
        rows: fx.Int32,
        original: fx.Tensor,
        hidden: fx.Tensor,
        previous_post: fx.Tensor,
        previous_comb: fx.Tensor,
        sums: fx.Tensor,
        scale: fx.Tensor,
        base: fx.Tensor,
        post: fx.Tensor,
        comb: fx.Tensor,
        pre: fx.Tensor,
        weight: fx.Tensor,
        output: fx.Tensor,
        quant: fx.Tensor,
        scales: fx.Tensor,
        epsilon: fx.Float32,
        pre_eps: fx.Float32,
        sink_eps: fx.Float32,
        multiplier: fx.Float32,
        norm_eps: fx.Float32,
    ):
        thread = fx.thread_idx.x
        lane = thread % 32
        wave = fx.Int32(fx.rocdl.wave_id())
        half = lane // 16
        split = fx.block_idx.x
        base_row = (
            fx.Int32(0) if const_expr(0 < shape_rows <= 4) else fx.block_idx.y * 4
        )
        storage = fx.SharedAllocator().allocate(Staging)
        raw_inputs = storage.inputs.peek().view(fx.make_layout(7200, 1))
        folded_shared = storage.collapsed.peek().view(fx.make_layout(1536, 1))
        partials = storage.partials.peek().view(
            fx.make_layout((4, 5, 34), (170, 34, 1))
        )
        norms = storage.norms.peek().view(fx.make_layout((2, 4, 1), (4, 1, 1)))
        gate_totals = storage.gate_totals.peek().view(fx.make_layout((4, 36), (36, 1)))
        cached_scale = storage.cached_scale.peek().view(fx.make_layout(3, 1))
        cached_base = storage.cached_base.peek().view(fx.make_layout(24, 1))
        # Existing workgroup and cluster joins precede the gate consumers.
        if thread < 3:
            cached_scale[thread] = scale[thread]
        if thread < 24:
            cached_base[thread] = base[thread]
        residual_buffer = ptr_buf_tensor(residual, fx.BFloat16, unit_elems=8)
        packed_buffer = ptr_buf_tensor(packed, fx.BFloat16, unit_elems=8)

        # A single 2D request treats residual as [token*4, H]. For KC32,
        # pad every four physical rows (256 bytes), retaining vector alignment.
        descriptor = tdm.make_tensor_descriptor_2d(
            original if const_expr(fuse_post) else residual,
            raw_inputs,
            global_offset=(
                fx.arith.index_cast(T.index, (base_row * 4).ir_value()),
                fx.arith.index_cast(T.index, (split * 320 + wave * 64).ir_value()),
            ),
            tensor_shape=(16, width),
            strides=(width, 1),
            tile_shape=(16, 64),
            elem_bytes=2,
            pad_interval=64,
            pad_amount=8,
            num_warps=1,
            lds_byte_offset=fx.arith.index_cast(T.index, (wave * 2880).ir_value()),
            oob_outer_bound=(rows * 4).ir_value(),
        )
        tdm.tensor_load_2d(descriptor, cache_policy=1)
        if const_expr(fuse_post):
            descriptor = tdm.make_tensor_descriptor_2d(
                hidden,
                raw_inputs,
                global_offset=(
                    fx.arith.index_cast(T.index, base_row.ir_value()),
                    fx.arith.index_cast(T.index, (split * 320 + wave * 64).ir_value()),
                ),
                tensor_shape=(4, width),
                strides=(width, 1),
                tile_shape=(4, 64),
                elem_bytes=2,
                pad_interval=64,
                pad_amount=8,
                num_warps=1,
                lds_byte_offset=fx.arith.index_cast(
                    T.index, (wave * 2880 + 2304).ir_value()
                ),
                oob_outer_bound=rows.ir_value(),
            )
            tdm.tensor_load_2d(descriptor, cache_policy=1)
        # Overlap packed-weight loads with the independent TDM requests.
        prefetched = []
        for column_part in range_constexpr(2):
            for source in range_constexpr(4):
                for operand in range_constexpr(3):
                    offset = (
                        ((split * 10 + wave * 2 + column_part) * 4 + source) * 1536
                        + half * 128
                        + lane % 16 * 8
                        + operand * 512
                    )
                    first = buf_copy_load(packed_buffer, offset // 8, fx.BFloat16, 8)
                    second = buf_copy_load(
                        packed_buffer, (offset + 256) // 8, fx.BFloat16, 8
                    )
                    value = fx.make_rmem_tensor(16, fx.BFloat16)
                    value.store(first.shuffle(second, list(range(16))))
                    prefetched.append(value)
        tdm.tensor_wait(0)
        rnorm, xnorm = [], []
        for part in range_constexpr(1):
            local = lane // 8 + part * 4
            row = base_row + local
            valid = (row < rows) & (local < 4)
            safe = valid.select(row, fx.Int32(0))
            local_column = lane % 8 * 8
            column = wave * 64 + local_column
            address = wave * 1440 + local * 288 + local_column
            total, folded_total = fx.Float32(0.0), fx.Float32(0.0)
            if valid:
                pre_coefficients = fx.add_offset(fx.get_iter(previous), safe * 4).load(
                    T.vec(4, T.f32)
                )
                if const_expr(fuse_post):
                    post_coefficients = fx.add_offset(
                        fx.get_iter(previous_post), safe * 4
                    ).load(T.vec(4, T.f32))
                    combination_coefficients = [
                        fx.add_offset(
                            fx.get_iter(previous_comb), safe * 16 + i * 4
                        ).load(T.vec(4, T.f32))
                        for i in range_constexpr(4)
                    ]
                inputs = []
                for source in range_constexpr(4):
                    inputs.append(
                        fx.add_offset(fx.get_iter(raw_inputs), address + source * 72)
                        .load(T.vec(8, T.bf16))
                        .to(fx.Float32)
                    )
                if const_expr(fuse_post):
                    hidden_values = (
                        fx.add_offset(
                            fx.get_iter(raw_inputs),
                            wave * 1440
                            + 1152
                            + local * 64
                            + local // 1 * 8
                            + local_column,
                        )
                        .load(T.vec(8, T.bf16))
                        .to(fx.Float32)
                    )
                fold = fx.Vector.filled(8, 0.0, fx.Float32)
                squares = fx.Vector.filled(8, 0.0, fx.Float32)
                for source in range_constexpr(4):
                    if const_expr(fuse_post):
                        mixed = fx.fma(
                            hidden_values,
                            fx.Vector.filled(8, post_coefficients[source], fx.Float32),
                            inputs[0] * combination_coefficients[0][source],
                        )
                        for origin in range_constexpr(1, 4):
                            mixed = fx.fma(
                                inputs[origin],
                                fx.Vector.filled(
                                    8,
                                    combination_coefficients[origin][source],
                                    fx.Float32,
                                ),
                                mixed,
                            )
                        rounded = mixed.to(fx.BFloat16)
                        fx.add_offset(
                            fx.get_iter(raw_inputs), address + source * 72
                        ).store(rounded)
                        if valid:
                            buf_copy_store(
                                residual_buffer,
                                ((row * 4 + source) * width + split * 320 + column)
                                // 8,
                                rounded,
                                fx.BFloat16,
                                8,
                                cache_modifier=1,
                            )
                    else:
                        rounded = inputs[source].to(fx.BFloat16)
                    values = rounded.to(fx.Float32)
                    squares = fx.fma(values, values, squares)
                    fold = fold + values * pre_coefficients[source]
                fold = fold.to(fx.BFloat16).to(fx.Float32)
                folded_address = local * 384 + (column ^ ((local % 16) * 8))
                fx.add_offset(fx.get_iter(folded_shared), folded_address).store(
                    fold.to(fx.BFloat16)
                )
                for item in range_constexpr(8):
                    total = total + squares[item]
                    folded_total = fx.fma(fold[item], fold[item], folded_total)
            for shift in (4, 2, 1):
                total = total + total.shuffle_xor(shift, 32)
                folded_total = folded_total + folded_total.shuffle_xor(shift, 32)
            rnorm.append(total)
            xnorm.append(folded_total)
        # The DMA slot is wave-private; only its LDS users must finish.
        _wait_wave_lds()
        local_row = lane % 16
        row = base_row + local_row
        atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        accumulators = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(2)]
        for target in range_constexpr(2):
            accumulators[target].store(fx.Vector.filled(8, 0.0, fx.Float32))
        for column_part in range_constexpr(2):
            for source in range_constexpr(4):
                address = (
                    wave * 1440
                    + local_row * 288
                    + source * 72
                    + column_part * 32
                    + half * 8
                )
                first = fx.Vector.filled(8, 0.0, fx.BFloat16)
                second = fx.Vector.filled(8, 0.0, fx.BFloat16)
                if local_row < 4:
                    first = fx.add_offset(fx.get_iter(raw_inputs), address).load(
                        T.vec(8, T.bf16)
                    )
                    second = fx.add_offset(fx.get_iter(raw_inputs), address + 16).load(
                        T.vec(8, T.bf16)
                    )
                activation = fx.make_rmem_tensor(16, fx.BFloat16)
                activation.store(first.shuffle(second, list(range(16))))
                for operand in range_constexpr(3):
                    weights = prefetched[(column_part * 4 + source) * 3 + operand]
                    fx.gemm(
                        atom,
                        accumulators[operand // 2],
                        weights,
                        activation,
                        accumulators[operand // 2],
                    )
        if local_row < 4:
            for item in range_constexpr(8):
                partials[local_row, wave, half * 8 + item] = accumulators[0].load()[
                    item
                ]
                partials[local_row, wave, 16 + half * 8 + item] = accumulators[
                    1
                ].load()[item]
        for part in range_constexpr(1):
            local = lane // 8 + part * 4
            if (lane % 8 == 0) & (local < 4):
                partials[local, wave, 32] = rnorm[part]
                partials[local, wave, 33] = xnorm[part]
        fx.gpu.barrier()
        # Adjacent threads publish adjacent float4 vectors after the LDS
        # transpose. This avoids one scattered projection store per token lane.
        publish_row = thread // 9
        publish_column = thread % 9 * 4
        if (publish_row < 4) & (base_row + publish_row < rows):
            published = []
            for item in range_constexpr(4):
                value = fx.Float32(0.0)
                for other in range_constexpr(5):
                    if publish_column < 32:
                        value = (
                            value + partials[publish_row, other, publish_column + item]
                        )
                    else:
                        if const_expr(item < 2):
                            value = value + partials[publish_row, other, 32 + item]
                published.append(value)
            address = ((base_row + publish_row) * 16 + split) * 36 + publish_column
            fx.add_offset(fx.get_iter(global_parts), address).store(
                fx.Vector.from_elements(published, fx.Float32)
            )

        # Publish the disjoint projection and normalize_norm partials before the cluster join.
        fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Release)
        cluster.cluster_barrier()
        fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Acquire)
        base_row = (
            fx.Int32(0) if const_expr(0 < shape_rows <= 4) else fx.block_idx.y * 4
        )
        # Sixteen adjacent lanes read the split norms in one load issue.
        # Each lane group owns one complete token and meets before its LDS store.
        if thread < 64:
            parallel_norm_local = thread // 16
            parallel_norm_token = base_row + parallel_norm_local
            if parallel_norm_token < rows:
                parallel_norm_square = global_parts[
                    parallel_norm_token, thread % 16, 33
                ]
                for parallel_norm_shift in (8, 4, 2, 1):
                    parallel_norm_square = (
                        parallel_norm_square
                        + parallel_norm_square.shuffle_xor(parallel_norm_shift, 32)
                    )
                if thread % 16 == 0:
                    norms[0, parallel_norm_local, 0] = fx.rsqrt(
                        parallel_norm_square * fx.Float32(1.0 / width) + norm_eps
                    )
        for parallel_gate_offset in range_constexpr(1):
            parallel_gate_local = split + parallel_gate_offset * 16
            parallel_gate_token = base_row + parallel_gate_local
            if (
                (thread < 144)
                & (parallel_gate_local < 4)
                & (parallel_gate_token < rows)
            ):
                parallel_gate_column = thread // 16 * 4
                parallel_gate_vector = fx.Vector.filled(4, 0.0, fx.Float32)
                for parallel_gate_step in range_constexpr(1):
                    parallel_gate_split = thread % 16 + parallel_gate_step * 16
                    parallel_gate_address = (
                        parallel_gate_token * 16 + parallel_gate_split
                    ) * 36 + parallel_gate_column
                    parallel_gate_part = fx.add_offset(
                        fx.get_iter(global_parts), parallel_gate_address
                    ).load(T.vec(4, T.f32))
                    parallel_gate_vector = parallel_gate_vector + parallel_gate_part
                parallel_gate_components = []
                for parallel_gate_component in range_constexpr(4):
                    parallel_gate_value = parallel_gate_vector[parallel_gate_component]
                    for parallel_gate_shift in (8, 4, 2, 1):
                        parallel_gate_value = (
                            parallel_gate_value
                            + parallel_gate_value.shuffle_xor(parallel_gate_shift, 32)
                        )
                    parallel_gate_components.append(parallel_gate_value)
                if thread % 16 == 0:
                    parallel_gate_result = fx.Vector.from_elements(
                        parallel_gate_components, fx.Float32
                    )
                    fx.add_offset(
                        fx.get_iter(gate_totals),
                        parallel_gate_local * 36 + parallel_gate_column,
                    ).store(parallel_gate_result)
        fx.gpu.barrier()
        if thread < 32:
            quad_gate_local = split + (thread // 16) * 16
            quad_gate_token = base_row + quad_gate_local
            if (quad_gate_local < 4) & (quad_gate_token < rows):
                mhc_lane_gates(
                    gate_totals,
                    cached_scale,
                    cached_base,
                    post,
                    comb,
                    pre,
                    epsilon,
                    pre_eps,
                    sink_eps,
                    multiplier,
                    quad_gate_local,
                    quad_gate_token,
                )
        else:
            weight_buffer = ptr_buf_tensor(weight, fx.BFloat16, unit_elems=8)
            output_buffer = ptr_buf_tensor(output, fx.BFloat16, unit_elems=8)
            if const_expr(quantize):
                quant_buffer = ptr_buf_tensor(quant, fx.Float8E4M3FN, unit_elems=8)
            for normalize_chunk in range(
                fx.Int32(0),
                fx.Int32(
                    (min(4, shape_rows) * 320 + 1023) // 1024 if shape_rows > 0 else 2
                ),
                fx.Int32(1),
                unroll=1,
            ):
                normalize_linear = (thread - 32) * 8 + fx.Int32(normalize_chunk) * 1024
                normalize_local_row = normalize_linear // 320
                normalize_column = normalize_linear % 320
                normalize_row = base_row + normalize_local_row
                if (normalize_local_row < 4) & (normalize_row < rows):
                    normalize_address = normalize_local_row * 384 + (
                        normalize_column ^ ((normalize_local_row % 16) * 8)
                    )
                    normalize_values = (
                        fx.add_offset(fx.get_iter(folded_shared), normalize_address)
                        .load(T.vec(8, T.bf16))
                        .to(fx.Float32)
                    )
                    normalize_global_column = split * 320 + normalize_column
                    normalize_weights = buf_copy_load(
                        weight_buffer, normalize_global_column // 8, fx.BFloat16, 8
                    ).to(fx.Float32)
                    normalize_norm = norms[0, normalize_local_row, 0]
                    normalize_rounded = (
                        ((normalize_values * normalize_norm) * normalize_weights)
                        .to(fx.BFloat16)
                        .to(fx.Float32)
                    )
                    buf_copy_store(
                        output_buffer,
                        (normalize_row * width + normalize_global_column) // 8,
                        normalize_rounded.to(fx.BFloat16),
                        fx.BFloat16,
                        8,
                    )
                    if const_expr(quantize):
                        normalize_peak = fx.Float32(1e-10)
                        for normalize_item in range_constexpr(8):
                            normalize_peak = fx.maxnumf(
                                normalize_peak,
                                fx.absf(normalize_rounded[normalize_item]),
                            )
                        for normalize_shift in (2, 1):
                            normalize_peak = fx.maxnumf(
                                normalize_peak,
                                normalize_peak.shuffle_xor(normalize_shift, 32),
                            )
                        normalize_exponent = (
                            (normalize_peak.bitcast(fx.Int32) + 0x1FFFFF) >> 23
                        ) - 8
                        normalize_codes = _packed_mxfp8(
                            normalize_rounded, normalize_exponent
                        )
                        buf_copy_store(
                            quant_buffer,
                            (normalize_row * width + normalize_global_column) // 8,
                            normalize_codes,
                            fx.Float8E4M3FN,
                            8,
                        )
                        if thread % 4 == 0:
                            scales[normalize_row, normalize_global_column // 32] = (
                                normalize_exponent.to(fx.Uint8)
                            )

    @flyc.jit
    def launch(
        residual: fx.Tensor,
        packed: fx.Tensor,
        sums: fx.Tensor,
        scale: fx.Tensor,
        base: fx.Tensor,
        post: fx.Tensor,
        comb: fx.Tensor,
        pre: fx.Tensor,
        previous: fx.Tensor,
        weight: fx.Tensor,
        output: fx.Tensor,
        quant: fx.Tensor,
        scales: fx.Tensor,
        epsilon: fx.Float32,
        pre_eps: fx.Float32,
        sink_eps: fx.Float32,
        multiplier: fx.Float32,
        norm_eps: fx.Float32,
        parts: fx.Tensor,
        rows: fx.Int32,
        original: fx.Tensor,
        hidden: fx.Tensor,
        previous_post: fx.Tensor,
        previous_comb: fx.Tensor,
        collapsed: fx.Tensor,
        stream: fx.Stream,
    ):
        if const_expr(scope in ("full", "fused")):
            mhc_wmma_tdm_wave(
                residual,
                packed,
                parts,
                previous,
                collapsed,
                rows,
                original,
                hidden,
                previous_post,
                previous_comb,
                sums,
                scale,
                base,
                post,
                comb,
                pre,
                weight,
                output,
                quant,
                scales,
                epsilon,
                pre_eps,
                sink_eps,
                multiplier,
                norm_eps,
                value_attrs={"rocdl.cluster_dims": "16,1,1"},
            ).launch(grid=(16, (rows + 3) // 4, 1), block=(160, 1, 1), stream=stream)

    return launch


@cache
def build_mhc(
    device,
    width,
    repeats,
    quantize,
    fuse_post,
    splits,
    prefill=False,
    scope="full",
    large=False,
    shape_rows=None,
):
    """Use only the captured decode signatures accepted against both baselines."""
    if (
        width != 5120
        or repeats != 20
        or shape_rows not in (1, 2, 4, 8, 16, 32, 48, 64, 128, 256)
    ):
        raise ValueError("Unsupported mHC decode specialization")
    if scope not in ("full", "fused") or prefill:
        raise ValueError("The decode path is a single fused launch")
    # The compact eight-token tile and 32-word partial stride were accepted
    # for this complete captured call; keep the existing paths elsewhere.
    if shape_rows == 128 and quantize and not fuse_post:
        from .mhc_pre_compact import build_mhc_compact128

        return build_mhc_compact128(
            device, width, repeats, quantize, fuse_post, 16,
            False, scope=scope, large=False
        )
    if shape_rows == 1:
        factory = _build_one
    elif fuse_post and not quantize and shape_rows == 2:
        factory = _build_two
    elif fuse_post and not quantize and shape_rows in (4, 8):
        factory = _build_four
    elif shape_rows >= 128:
        factory = _build_matrix16
    elif shape_rows <= 4:
        factory = _build_post2 if fuse_post else _build_matrix16
    else:
        factory = _build_matrix4
    options = (
        {"shape_rows": shape_rows}
        if factory in (_build_one, _build_two, _build_four)
        else {}
    )
    return factory(
        device,
        width,
        repeats,
        quantize,
        fuse_post,
        16,
        False,
        scope=scope,
        large=False,
        **options
    )
