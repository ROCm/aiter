"""Wave32 dual RMSNorm with MXFP8 query output and BF16 key output."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T


def _partial(values):
    squares = [value * value for value in values]
    for stride in (2, 4, 8):
        for start in range(0, len(values) - stride, 2 * stride):
            for index in (start, start + 1):
                squares[index] = squares[index] + squares[index + stride]
    total = squares[0] + squares[1]
    for offset in (8, 4, 2, 1, 16):
        total = total + total.shuffle_xor(offset, 32)
    return total


def _norm(partials, base, width, epsilon):
    total = (partials[base] + partials[base + 2]) + (
        partials[base + 1] + partials[base + 3]
    )
    return fx.rsqrt(total / fx.Float32(width) + epsilon)


@cache
def build_dual_norm(
    device, query_width, key_width, query_stride, key_stride, rows_static=0
):
    """Keep compiled launchers local to each GPU and input layout."""

    keys_per_thread = key_width // 128
    queries_per_thread = max(2, (1 << (query_width - 1).bit_length()) // 128)
    lanes_per_group = 32 // queries_per_thread
    use_pk8 = query_width == 1280 and key_width == 512 and rows_static >= 4096

    @fx.struct
    class Scratch:
        sums: fx.Array[fx.Float32, 8, 16]

    @flyc.kernel(known_block_size=(128, 1, 1) if use_pk8 else None)
    def dual_rmsnorm_mxfp8(
        query: fx.Pointer,
        key: fx.Pointer,
        query_weight: fx.Pointer,
        key_weight: fx.Pointer,
        quantized: fx.Pointer,
        scales: fx.Pointer,
        normalized: fx.Pointer,
        eps_query: fx.Float32,
        eps_key: fx.Float32,
        floor: fx.Float32,
    ):
        row = fx.block_idx.x
        thread = fx.thread_idx.x
        partials = (
            fx.SharedAllocator()
            .allocate(Scratch)
            .sums.peek()
            .view(fx.make_layout(8, 1))
        )
        active = thread < query_width // queries_per_thread
        start = active.select(thread * queries_per_thread, fx.Int32(0))
        query_values = fx.add_offset(query, row * query_stride + start).load(
            T.vec(queries_per_thread, T.bf16)
        )
        query_weights = fx.add_offset(query_weight, start).load(
            T.vec(queries_per_thread, T.bf16)
        )
        key_values = fx.add_offset(
            key, row * key_stride + thread * keys_per_thread
        ).load(T.vec(keys_per_thread, T.bf16))
        key_weights = fx.add_offset(key_weight, thread * keys_per_thread).load(
            T.vec(keys_per_thread, T.bf16)
        )
        queries, keys = [], []
        for index in range_constexpr(queries_per_thread):
            value = query_values[index].to(fx.Float32)
            queries.append(active.select(value, fx.Float32(0.0)))
        for index in range_constexpr(keys_per_thread):
            keys.append(key_values[index].to(fx.Float32))
        query_sum = _partial(queries)
        key_sum = _partial(keys)
        if thread % 32 == 0:
            partials[thread // 32] = query_sum
            partials[4 + thread // 32] = key_sum
        fx.gpu.barrier()
        query_norm = _norm(partials, 0, query_width, eps_query)
        key_norm = _norm(partials, 4, key_width, eps_key)
        if active:
            peak = floor
            for index in range_constexpr(queries_per_thread):
                queries[index] = (
                    queries[index] * query_norm * query_weights[index].to(fx.Float32)
                )
                peak = fx.maxnumf(peak, fx.absf(queries[index]))
            for stage in range_constexpr(lanes_per_group.bit_length() - 1):
                peak = fx.maxnumf(peak, peak.shuffle_xor(1 << stage, 32))
            rounded_bits = peak.bitcast(fx.Int32) + 0x200000
            exponent = (rounded_bits >> 23) - 8
            scale = (exponent < 0).select(fx.Int32(0), exponent)
            scale = (rounded_bits >= fx.Int32(0x7F800000)).select(fx.Int32(254), scale)
            destination = fx.add_offset(quantized, row * query_width + start)
            if fx.const_expr(use_pk8):
                if scale == fx.Int32(254):
                    # The native Triton path rounds an overflowing amax to Inf,
                    # clamps its exponent, and multiplies by a flushed zero.
                    overflow_values = [value * fx.Float32(0.0) for value in queries]
                    destination.store(
                        fx.Vector.from_elements(overflow_values, fx.Float32).to(
                            fx.Float8E4M3FN
                        )
                    )
                else:
                    divisor = (scale << 23).bitcast(fx.Float32)
                    words = []
                    for chunk in range_constexpr(queries_per_thread // 8):
                        values = fx.Vector.from_elements(
                            queries[chunk * 8 : chunk * 8 + 8], fx.Float32
                        )
                        # FlyDSL 0.5.5 lacks a typed PK8 scaled-FP8 converter.
                        # CDNA5 ISA 15.14 (p.608) scales by the E8M0 exponent directly.
                        packed = llvm.call_intrinsic(
                            T.vec(2, T.i32),
                            "llvm.amdgcn.cvt.scalef32.pk8.fp8.f32",
                            [ir.Value(values), divisor.ir_value()],
                            [],
                            [],
                        )
                        words += [fx.Vector(packed)[0], fx.Vector(packed)[1]]
                    destination.store(
                        fx.Vector.from_elements(words, fx.Int32).bitcast(
                            fx.Float8E4M3FN
                        )
                    )
            else:
                multiplier = ((fx.Int32(254) - scale) << 23).bitcast(fx.Float32)
                for index in range_constexpr(queries_per_thread):
                    queries[index] = queries[index] * multiplier
                destination.store(
                    fx.Vector.from_elements(queries, fx.Float32).to(fx.Float8E4M3FN)
                )
            if thread % lanes_per_group == 0:
                scale_index = row * (query_width // 32) + thread // lanes_per_group
                fx.add_offset(scales, scale_index).store(scale.to(fx.Uint8))
        for group in range_constexpr(keys_per_thread):
            keys[group] = keys[group] * key_norm * key_weights[group].to(fx.Float32)
        key_destination = fx.add_offset(
            normalized, row * key_width + thread * keys_per_thread
        )
        key_destination.store(fx.Vector.from_elements(keys, fx.Float32).to(fx.BFloat16))

    @flyc.jit
    def launch(
        query: fx.Tensor,
        key: fx.Tensor,
        query_weight: fx.Tensor,
        key_weight: fx.Tensor,
        quantized: fx.Tensor,
        scales: fx.Tensor,
        normalized: fx.Tensor,
        eps_query: fx.Float32,
        eps_key: fx.Float32,
        floor: fx.Float32,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        dual_rmsnorm_mxfp8(
            fx.get_iter(query),
            fx.get_iter(key),
            fx.get_iter(query_weight),
            fx.get_iter(key_weight),
            fx.get_iter(quantized),
            fx.get_iter(scales),
            fx.get_iter(normalized),
            eps_query,
            eps_key,
            floor,
        ).launch(grid=(rows, 1, 1), block=(128, 1, 1), stream=stream)

    launch.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 17,
    }
    return launch
