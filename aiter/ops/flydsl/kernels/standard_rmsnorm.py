"""BF16 RMSNorm with the weight applied after normalization."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr


@cache
def build_rmsnorm(device, width):
    """Compile one workgroup per contiguous activation row."""
    threads = 64 if width <= 512 else 256
    if width <= 0 or width % threads:
        raise ValueError("Width must be a positive multiple of the block size")
    waves = threads // 32
    count = width // threads

    @fx.struct
    class Scratch:
        sums: fx.Array[fx.Float32, waves, 16]

    @flyc.kernel
    def standard_rmsnorm(
        inputs: fx.Tensor, weight: fx.Tensor, output: fx.Tensor, epsilon: fx.Float32,
    ):
        row = fx.block_idx.x
        thread = fx.thread_idx.x
        partials = fx.SharedAllocator().allocate(Scratch).sums.peek().view(fx.make_layout(waves, 1))
        values = []
        total = fx.Float32(0.0)
        for index in range_constexpr(count):
            value = inputs[row, thread + threads * index].to(fx.Float32)
            total = total + value * value
            values.append(value)
        for offset in (16, 8, 4, 2, 1):
            total = total + total.shuffle_xor(offset, 32)
        if thread % 32 == 0:
            partials[thread // 32] = total
        fx.gpu.barrier()
        total = partials[0]
        for index in range_constexpr(1, waves):
            total = total + partials[index]
        norm = fx.rsqrt(total / fx.Float32(width) + epsilon)
        for index in range_constexpr(count):
            column = thread + threads * index
            value = values[index] * weight[column].to(fx.Float32) * norm
            bits = value.bitcast(fx.Int32)
            even = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
            output[row, column] = even.bitcast(fx.Float32).to(fx.BFloat16)

    @flyc.jit
    def launch(
        inputs: fx.Tensor, weight: fx.Tensor, output: fx.Tensor,
        epsilon: fx.Float32, rows: fx.Int32, stream: fx.Stream,
    ):
        standard_rmsnorm(inputs, weight, output, epsilon).launch(
            grid=(rows, 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch
