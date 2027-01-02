# SPDX-License-Identifier: MIT

"""Small-M BF16 dot products on split-nibble, word-major MXFP4 weights."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx

from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load, buf_copy_store

from .common import _check_shape, _decode_bf16_word, _register_bf16_tables


@dataclass(frozen=True)
class Rdna3Mxfp4W4a16Dot2Config:
    group_tile_m: int
    group_tile_n: int
    split_k: int
    k_unroll: int = 1
    right_cache_modifier: int = 0

    @property
    def lds_bytes(self):
        return 4 * (self.split_k - 1) * self.group_tile_m * self.group_tile_n

    def validate(self, shape):
        _check_shape(shape)
        m, n, k = shape
        bm, bn = self.group_tile_m, self.group_tile_n
        # Each lane consumes a complete 32-element block. The only LDS
        # storage is (waves - 1) FP32 tiles, at most 15 * 8 * 32 * 4 bytes.
        waves, unroll, cache = self.split_k, self.k_unroll, self.right_cache_modifier
        if (
            any(type(x) is not int for x in (bm, bn, waves, unroll, cache))
            or bm != m
            or m > 8
            or bn not in (4, 8, 32)
            or n % bn
            or (bn < 32 and m * bn > 32)
            or not 2 <= waves <= 16
            or k % (32 * waves * (32 // bn))
            or unroll not in (1, 2, 4)
            or cache not in (0, 2, 6)
            or (cache == 6 and (bn != 32 or unroll != 1))
        ):
            raise ValueError("dot2 needs exact small M, whole column tiles and equal K partitions")
        return self


def _buffer(tensor, elements, width=1):
    # The exact shape is known. Bound the descriptor without recomputing
    # the byte count from runtime strides on each wave.
    nbytes = elements * (tensor.element_type.width // 8)
    buf = fx.rocdl.make_buffer_tensor(tensor, num_records_bytes=nbytes)
    layout = (
        fx.make_layout(elements, 1)
        if width == 1
        else fx.make_layout((elements // width, width), (width, 1))
    )
    return fx.make_view(fx.get_iter(buf), layout)


def _dot2(a, b, i, acc):
    pair = [2 * i, 2 * i + 1]
    # FlyDSL 0.6 has no typed BF16 dot2 atom. This intrinsic emits
    # v_dot2_f32_bf16 on gfx1151 without converting either input to FP16.
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16_(
            fx.Float32.ir_type,
            a.shuffle(a, pair),
            b.shuffle(b, pair),
            acc.ir_value(),
            clamp=False,
        )
    )


@flyc.kernel
def _gemv_mxfp4_dot2(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    out: fx.Tensor,
    M: fx.Constexpr,
    N: fx.Constexpr,
    K: fx.Constexpr,
    config: fx.Constexpr,
    ALIGNED: fx.Constexpr,
):
    COLUMNS = config.group_tile_n
    WAVES = config.split_k
    UNROLL = config.k_unroll
    CACHE = config.right_cache_modifier

    # Adjacent lanes read adjacent words. On narrow projections several
    # lanes in each wave own different scale blocks of the same column.
    LANES_K = 32 // COLUMNS
    PARTS = WAVES * LANES_K
    STEPS = K // (32 * PARTS)
    tid = fx.thread_idx.x
    lane = tid % 32
    col = fx.block_idx.x * COLUMNS + tid % COLUMNS
    part = tid // COLUMNS
    words = _buffer(packed, N * K // 2, 4)
    exponents = _buffer(scales, N * K // 32)
    dst = _buffer(out, M * N)
    if fx.const_expr(ALIGNED):
        load = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    else:
        activations = _buffer(a, M * K, 8)

    # For one or two rows, accumulate independent BF16 pairs in parallel
    # to break the dependency chain through all sixteen dots per scale.
    CHAINS = 4 // M if COLUMNS == 8 and M <= 2 else 1
    acc = fx.make_rmem_tensor(M * CHAINS, fx.Float32)
    acc.fill(0)

    def step(index, early=False):
        group = part + index * PARTS
        policy = 2 if COLUMNS == 32 else CACHE
        scale = buf_copy_load(exponents, group * N + col, fx.Uint8, 1, policy)
        # The buffer helper returns a signless byte. Widen E8M0 as unsigned.
        tables = _register_bf16_tables(fx.Uint8(scale))
        for w in fx.range_constexpr(4):
            chunk = group * 4 + w
            # For the phased schedule, stream the middle two words in
            # the first two thirds and only the third word thereafter.
            stream_word = w == 2 or (early and w == 1)
            data = buf_copy_load(
                words, chunk * N + col, fx.Uint8, 4, CACHE if stream_word else policy
            )
            decoded = _decode_bf16_word(data.bitcast(fx.Uint32)[0], tables)
            for row in fx.range_constexpr(M):
                offset = row * (K // 8) + chunk
                # At 32 columns the offset is wave-uniform. UniversalCopy
                # lets LLVM use scalar loads instead of replicating A in VGPRs.
                if fx.const_expr(ALIGNED):
                    src = fx.make_view(fx.get_iter(a) + offset * 8, fx.make_layout(8, 1))
                    regs = fx.make_rmem_tensor(8, fx.BFloat16)
                    fx.copy(load, src, regs)
                    values = regs.load()
                else:
                    values = buf_copy_load(activations, offset, fx.BFloat16, 8)
                for i in fx.range_constexpr(4):
                    target = row + M * (i % CHAINS)
                    acc[target] = _dot2(values, decoded, i, acc[target])

    if fx.const_expr(CACHE == 6):
        # Two loops keep the cache policy static on each buffer load.
        boundary = 2 * STEPS // 3
        for it in range(boundary):
            step(it, True)
        for it in range(STEPS - boundary):
            step(it + boundary)
    else:
        for it in range(STEPS // UNROLL):
            for slot in fx.range_constexpr(UNROLL):
                step(it * UNROLL + slot)
        for tail in fx.range_constexpr(STEPS % UNROLL):
            step(STEPS // UNROLL * UNROLL + tail)

    for row in fx.range_constexpr(M):
        for chain in fx.range_constexpr(CHAINS - 1):
            acc[row] = acc[row] + acc[row + M * (chain + 1)]

    # Reduce-scatter within the wave. Lanes paired by XOR own the same
    # column but different K ranges. Each keeps the row selected by its
    # lane bit and sends the other row to its partner. For COLUMNS == 32
    # each lane already owns a whole column and there are no shuffles.
    for level in fx.range_constexpr(LANES_K.bit_length() - 1):
        distance = 16 >> level
        rows = distance // COLUMNS
        upper = (lane & distance) != 0
        for row in fx.range_constexpr(min(M, rows)):
            keep = acc[row]
            send = acc[row]
            if fx.const_expr(row + rows < M):
                keep = upper.select(acc[row + rows], acc[row])
                send = upper.select(acc[row], acc[row + rows])
            acc[row] = keep + fx.gpu.shuffle_xor(send, distance, 32)

    # Narrow tiles fit in a wave after reduce-scatter. Keep wave zero's
    # partials in registers and publish one FP32 tile per remaining wave.
    ACTIVE = min(32, M * COLUMNS)
    SLOTS = M * COLUMNS // ACTIVE
    SIZE = (WAVES - 1) * M * COLUMNS
    shared = fx.SharedAllocator().allocate(fx.Array[fx.Float32, SIZE, 16]).peek()
    sums = shared.view(fx.make_layout(SIZE, 1))
    if (tid >= 32) & (lane < ACTIVE):
        for slot in fx.range_constexpr(SLOTS):
            sums[((tid // 32 - 1) * SLOTS + slot) * ACTIVE + lane] = acc[slot]
    fx.barrier()
    if tid < ACTIVE:
        for slot in fx.range_constexpr(SLOTS):
            total = acc[slot]
            for wave in fx.range_constexpr(WAVES - 1):
                total = total + sums[(wave * SLOTS + slot) * ACTIVE + lane]
            offset = (slot + lane // COLUMNS) * N + col
            buf_copy_store(dst, offset, total.to(fx.BFloat16), fx.BFloat16)
