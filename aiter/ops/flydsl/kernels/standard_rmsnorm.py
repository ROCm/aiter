"""BF16 RMSNorm with the weight applied after normalization."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T


@cache
def build_rmsnorm(device, width, row_stride, threads, rows_per_block):
    """Compile a row reduction with an integral number of waves per row."""
    if width <= 0 or width % threads:
        raise ValueError("Width must be a positive multiple of the block size")
    waves = threads // 32
    count = width // threads
    vector_width = min(8, count & -count)

    @fx.struct
    class Scratch:
        sums: fx.Array[fx.Float32, waves, 16]

    @flyc.kernel
    def standard_rmsnorm(
        inputs: fx.Pointer,
        weight: fx.Pointer,
        output: fx.Pointer,
        epsilon: fx.Float32,
    ):
        row = fx.Int64(fx.block_idx.x) * rows_per_block + fx.thread_idx.y
        thread = fx.thread_idx.x
        values = []
        weights = []
        squares = []
        for group in range_constexpr(count // vector_width):
            column = (thread + threads * group) * vector_width
            source = fx.add_offset(inputs, row * row_stride + column)
            gain = fx.add_offset(weight, column)
            vector = source.load(T.vec(vector_width, T.bf16))
            weights.append(gain.load(T.vec(vector_width, T.bf16)))
            for item in range_constexpr(vector_width):
                value = vector[item].to(fx.Float32)
                values.append(value)
                squares.append(value * value)
        total = sum(squares[::2], fx.Float32(0.0)) + sum(squares[1::2], fx.Float32(0.0))
        for offset in (16, 8, 4, 2, 1):
            total = total + total.shuffle_xor(offset, 32)
        if fx.const_expr(waves > 1):
            partials = (
                fx.SharedAllocator()
                .allocate(Scratch)
                .sums.peek()
                .view(fx.make_layout(waves, 1))
            )
            if thread % 32 == 0:
                partials[thread // 32] = total
            fx.gpu.barrier()
            total = partials[0] + partials[1]
            for index in range_constexpr(2, waves, 2):
                total = total + (partials[index] + partials[index + 1])
        norm = fx.rsqrt(fx.fma(total, fx.Float32(1.0 / width), epsilon))
        for group in range_constexpr(count // vector_width):
            column = (thread + threads * group) * vector_width
            normalized = []
            for item in range_constexpr(vector_width):
                index = group * vector_width + item
                value = values[index] * weights[group][item].to(fx.Float32) * norm
                normalized.append(value)
            destination = fx.add_offset(output, row * width + column)
            result = fx.Vector.from_elements(normalized, fx.Float32)
            destination.store(result.to(fx.BFloat16))

    @flyc.jit
    def launch(
        inputs: fx.Tensor,
        weight: fx.Tensor,
        output: fx.Tensor,
        epsilon: fx.Float32,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        standard_rmsnorm(
            fx.get_iter(inputs), fx.get_iter(weight), fx.get_iter(output), epsilon
        ).launch(
            grid=(rows // rows_per_block, 1, 1),
            block=(threads, rows_per_block, 1),
            stream=stream,
        )

    launch.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 7,
    }
    return launch
