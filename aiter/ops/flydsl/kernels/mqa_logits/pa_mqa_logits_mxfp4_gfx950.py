# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL gfx950 paged MXFP4 MQA logits kernel for DeepSeek-V4.1-Flash prefill.

Computes ``logits[r, t] = sum_h weights[r, h] * relu(q[r, h, :] . k[t, :])`` for
``t < row_ends[r]`` over a paged, preshuffled MXFP4 cache (32 indexer heads,
head size 128, page size a multiple of 64).
"""

from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import rocdl
from flydsl.expr.primitive import range_constexpr
from flydsl.expr.typing import Float4E2M1FN, T, as_ir_value

__all__ = [
    "BLOCK_KV",
    "HEAD_BYTES",
    "HEAD_SIZE",
    "NUM_HEADS",
    "NUM_SCALES",
    "WAVES_PER_EU",
    "WAVES_PER_GROUP",
    "compile_pa_mqa_logits_mxfp4_gfx950",
]

NUM_HEADS = 32
HEAD_SIZE = 128
HEAD_BYTES = HEAD_SIZE // 2
NUM_SCALES = HEAD_SIZE // 32
WARP_SIZE = 64
BLOCK_KV = 64
WAVES_PER_EU = 3
WAVES_PER_GROUP = 4
_ROWS_UNBOUNDED = 2**31 - 1


def _buffer(tensor, width, dtype=None, byte_offset=None, num_records_bytes=None):
    """Build a 32-bit word buffer view over a tensor in rows of ``width`` words."""
    start = fx.get_iter(tensor)
    words = fx.recast_iter(fx.PointerType.get(dtype or T.i32, start.memspace, 4), start)
    if byte_offset is not None:
        words = fx.add_offset(words, byte_offset // fx.Int64(4))
    layout = fx.make_layout((_ROWS_UNBOUNDED, width), (width, 1))
    if num_records_bytes is None:
        return fx.rocdl.make_buffer_tensor(fx.make_view(words, layout))
    return fx.rocdl.make_buffer_tensor(
        fx.make_view(words, layout),
        max_size=False,
        num_records_bytes=num_records_bytes,
    )


def _scalars(tensor, num_records_bytes=None):
    """Build a buffer pointer for wave-uniform scalar 32-bit loads."""
    start = fx.get_iter(tensor)
    ptr = fx.recast_iter(fx.PointerType.get(T.i32, start.memspace, 4), start)
    if num_records_bytes is None:
        return fx.rocdl.make_buffer_ptr(ptr)
    return fx.rocdl.make_buffer_ptr(ptr, num_records_bytes=num_records_bytes)


def _scalar(pointer, word):
    """Load one wave-uniform 32-bit word into an SGPR."""
    return fx.rocdl.s_buffer_load(pointer, word)


def _load_words(buffer, row, width, word_offset=None):
    """Load ``width`` words from ``row`` with an optional wave-uniform scalar offset."""
    words = fx.logical_divide(fx.slice(buffer, (row, None)), fx.make_layout(width, 1))
    registers = fx.memref_alloca(
        fx.MemRefType.get(T.i32, fx.LayoutType.get(width, 1), fx.AddressSpace.Register),
        fx.make_layout(width, 1),
    )
    atom = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b() if width == 4 else fx.rocdl.BufferCopy32b(), 32
    )
    source = fx.slice(words, (None, fx.Int32(0)))
    if word_offset is None:
        fx.copy(atom, source, registers)
    else:
        fx.copy(atom, source, registers, soffset=word_offset)
    return fx.Vector(fx.memref_load_vec(registers))


@functools.cache
def compile_pa_mqa_logits_mxfp4_gfx950(
    block_m: int, page_size: int, waves_per_eu: int = WAVES_PER_EU
):
    """Build the gfx950 FlyDSL launcher for paged MXFP4 MQA logits."""
    page_words = page_size * (HEAD_BYTES + NUM_SCALES) // 4
    value_words = page_size * HEAD_BYTES // 4
    tiles_per_page = page_size // BLOCK_KV
    name = f"_pa_mqa_logits_mxfp4_flydsl_bm{block_m}_p{page_size}_w{waves_per_eu}"

    @flyc.kernel(name=name, known_block_size=[WARP_SIZE * WAVES_PER_GROUP, 1, 1])
    def _pa_mqa_logits_mxfp4_kernel(
        q: fx.Tensor,
        q_scales: fx.Tensor,
        kv_cache: fx.Tensor,
        weights: fx.Tensor,
        context_lens: fx.Tensor,
        row_ends: fx.Tensor,
        query_start_loc: fx.Tensor,
        block_table: fx.Tensor,
        logits: fx.Tensor,
        batch: fx.Int32,
        num_kv_splits: fx.Int32,
        stride_logits: fx.Int32,
        stride_block_table: fx.Int32,
        max_blocks: fx.Int32,
        units: fx.Int32,
        plan: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid & fx.Int32(WARP_SIZE - 1)
        # Adjacent waves in a workgroup serve adjacent row blocks of one split
        # so shared key lines hit vector L1 instead of L2.
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, (tid >> fx.Int32(6)).ir_value()))
        n = lane & fx.Int32(31)
        half = lane >> fx.Int32(5)
        flat = fx.min(
            fx.Int32(fx.block_idx.x) * fx.Int32(WAVES_PER_GROUP) + wave,
            units * num_kv_splits - fx.Int32(1),
        )
        # Two-phase split: first s1 splits walk the leading share/64 tiles in
        # long pieces, then the remaining splits walk the tail in short pieces.
        # share is in [0, 64] (low 8 bits); s1 occupies the upper bits.
        share = plan & fx.Int32(255)
        s1 = plan >> fx.Int32(8)
        phase_b = flat >= units * s1
        local = phase_b.select(flat - units * s1, flat)
        split = local // units
        unit = units - fx.Int32(1) - local % units

        starts = _scalars(query_start_loc)
        for s, state in range(fx.Int32(0), batch, fx.Int32(1), init=[fx.Int32(0)]):
            s = fx.Int32(s)
            begins = _scalar(starts, s) // fx.Int32(block_m) + s <= unit
            found = yield [fx.Int32(state[0]) + begins.select(fx.Int32(1), fx.Int32(0))]
        found = found[0] if isinstance(found, (list, tuple)) else found
        sequence = fx.Int32(found) - fx.Int32(1)
        q_start = _scalar(starts, sequence)
        rows = _scalar(starts, sequence + fx.Int32(1)) - q_start
        row_block = unit - (q_start // fx.Int32(block_m) + sequence)
        context_len = _scalar(_scalars(context_lens), sequence)
        n0 = fx.max(
            fx.min(row_block * fx.Int32(block_m), rows - fx.Int32(block_m)),
            fx.Int32(0),
        )
        live = row_block * fx.Int32(block_m) < rows

        ends_pointer = _scalars(row_ends)
        q_buffer = _buffer(q, 4)
        q_scale_buffer = _buffer(q_scales, 1)
        weight_buffer = _buffer(weights, 4)
        row_ids, ends = [], []
        q_parts, q_scale_parts = [], []
        weight_regs = [[] for _ in range(block_m)]
        for r in range_constexpr(block_m):
            row = fx.max(
                q_start + fx.min(n0 + fx.Int32(r), rows - fx.Int32(1)),
                fx.Int32(0),
            )
            end = fx.min(_scalar(ends_pointer, row), context_len)
            ends.append((live & (n0 + fx.Int32(r) < rows)).select(end, fx.Int32(0)))
            row_ids.append(row)
            q_parts.append(
                [
                    _load_words(
                        q_buffer,
                        row * fx.Int32(128)
                        + n * fx.Int32(4)
                        + fx.Int32(2 * step)
                        + half,
                        4,
                    )
                    for step in range_constexpr(2)
                ]
            )
            scale_word = fx.Int32(
                _load_words(q_scale_buffer, row * fx.Int32(32) + n, 1)[0]
            )
            q_scale_parts.append(
                [
                    (scale_word >> ((fx.Int32(2 * step) + half) * fx.Int32(8)))
                    & fx.Int32(0xFF)
                    for step in range_constexpr(2)
                ]
            )
            for j in range_constexpr(4):
                quad = fx.Int32(2 * j) + half
                words = _load_words(weight_buffer, row * fx.Int32(8) + quad, 4)
                weight_regs[r].append(words.bitcast(fx.Float32))

        block_end = ends[0]
        for r in range_constexpr(1, block_m):
            block_end = fx.max(block_end, ends[r])
        keys = fx.min(context_len, block_end)
        n_tiles = (keys + fx.Int32(BLOCK_KV - 1)) // fx.Int32(BLOCK_KV)
        a_tiles = (n_tiles * share + fx.Int32(63)) // fx.Int32(64)
        phase_lo = phase_b.select(a_tiles, fx.Int32(0))
        phase_hi = phase_b.select(n_tiles, a_tiles)
        phase_splits = phase_b.select(num_kv_splits - s1, s1)
        per_split = (phase_hi - phase_lo + phase_splits - fx.Int32(1)) // phase_splits
        tile_lo = phase_lo + split * per_split
        tile_hi = fx.min(tile_lo + per_split, phase_hi)
        last_page_row = fx.max(
            fx.min(
                (context_len + fx.Int32(page_size - 1)) // fx.Int32(page_size),
                max_blocks,
            )
            - fx.Int32(1),
            fx.Int32(0),
        )

        # Hardware bounds-checked store buffer per row drops stores >= row_ends[r].
        out_buffers = []
        for r in range_constexpr(block_m):
            bound = fx.max(fx.min(ends[r], tile_hi * fx.Int32(BLOCK_KV)), fx.Int32(0))
            bound = (tile_lo < tile_hi).select(bound, fx.Int32(0))
            out_buffers.append(
                _buffer(
                    logits,
                    1,
                    T.f32,
                    byte_offset=fx.Int64(row_ids[r])
                    * fx.Int64(stride_logits)
                    * fx.Int64(4),
                    num_records_bytes=bound * fx.Int32(4),
                )
            )
        out_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(cache_modifier=3), 32)
        out_register_type = fx.MemRefType.get(
            T.f32, fx.LayoutType.get(1, 1), fx.AddressSpace.Register
        )

        table = _scalars(
            block_table,
            num_records_bytes=(
                (batch - fx.Int32(1)) * stride_block_table + max_blocks
            )
            * fx.Int32(4),
        )
        kv_buffer = _buffer(kv_cache, 4)
        kv_scale_buffer = _buffer(kv_cache, 1)
        mfmas = [
            fx.make_mma_atom(
                fx.rocdl.cdna4.MFMA_Scale(
                    32, 32, 64, Float4E2M1FN, Float4E2M1FN, opsel_b=step
                )
            )
            for step in range(2)
        ]
        zero = fx.full(16, 0.0, fx.Float32)
        value_row = half * fx.Int32(32) + n
        value_consts = [
            (g * 128 + step * 64) * 4
            for g in range_constexpr(2)
            for step in range_constexpr(2)
        ]
        scale_row = fx.Int32(value_words) + (lane >> fx.Int32(1))
        scale_shift = (lane & fx.Int32(1)) * fx.Int32(16)

        def page_of(tile):
            row = fx.max(
                fx.min(tile // fx.Int32(tiles_per_page), last_page_row), fx.Int32(0)
            )
            return _scalar(table, sequence * stride_block_table + row)

        def load_tile(tile, page):
            page_word = page * fx.Int32(page_words)
            in_page = tile % fx.Int32(tiles_per_page)
            value_word = page_word + in_page * fx.Int32(BLOCK_KV * HEAD_BYTES // 4)
            scale_word = page_word + in_page * fx.Int32(BLOCK_KV * NUM_SCALES // 4)
            scales = [
                _load_words(
                    kv_scale_buffer, scale_row, 1, scale_word + fx.Int32(g * 32)
                )[0]
                for g in range_constexpr(2)
            ]
            values = [
                _load_words(kv_buffer, value_row, 4, value_word + fx.Int32(c))
                for c in value_consts
            ]
            return [fx.Int32(s).ir_value() for s in scales] + [
                v.ir_value() for v in values
            ]

        def group_mfmas(r, g, words):
            pair = fx.Int32(words[g]) >> scale_shift
            acc = fx.make_rmem_tensor(16, fx.Float32)
            acc.store(zero)
            for step in range_constexpr(2):
                a = fx.make_rmem_tensor(4, fx.Int32)
                a.store(q_parts[r][step])
                b = fx.make_rmem_tensor(4, fx.Int32)
                b.store(fx.Vector(words[2 + 2 * g + step]))
                fx.gemm(
                    mfmas[step],
                    acc,
                    a,
                    b,
                    acc,
                    scale_a=q_scale_parts[r][step],
                    scale_b=pair,
                )
            return acc.load()

        def fold(r, acc):
            scores = fx.Vector(
                fx.maxnumf(fx.Vector(acc), zero, fastmath=fx.FastMathFlags.nnan)
            )
            w = weight_regs[r]
            total = scores[0] * w[0][0]
            for k in range_constexpr(1, 16):
                total = fx.fma(scores[k], w[k // 4][k % 4], total)
            return total

        def store(r, sums, tile):
            # raw llvm/rocdl: FlyDSL has no typed permlane32_swap wrapper.
            pair = rocdl.permlane32_swap(
                llvm.StructType.get_literal([T.i32, T.i32]),
                as_ir_value(fx.Float32(sums[0]).bitcast(fx.Int32)),
                as_ir_value(fx.Float32(sums[1]).bitcast(fx.Int32)),
                False,
                False,
            )
            a, c = (
                fx.Int32(llvm.extractvalue(T.i32, pair, [j])).bitcast(fx.Float32)
                for j in range(2)
            )
            logit = a + c
            registers = fx.memref_alloca(out_register_type, fx.make_layout(1, 1))
            fx.memref_store_vec(
                fx.Vector.from_elements([logit], dtype=fx.Float32), registers
            )
            fx.copy(
                out_atom,
                registers,
                fx.slice(out_buffers[r], (tile * fx.Int32(BLOCK_KV) + lane, None)),
            )

        def compute_tile(words, tile, hook=None):
            order = [(r, g) for r in range(block_m) for g in range(2)]
            pending = group_mfmas(*order[0], words)
            sums = []
            for i in range_constexpr(len(order)):
                r, g = order[i]
                acc = pending
                if i + 1 < len(order):
                    pending = group_mfmas(*order[i + 1], words)
                    if hook is not None and i + 2 == len(order):
                        hook()
                sums.append(fold(r, acc))
                if g == 1:
                    store(r, sums, tile)
                    sums = []

        # 2-tile double-buffered ring: loads for tile t+2 issue during tile t.
        first_row = fx.max(
            fx.min(tile_lo // fx.Int32(tiles_per_page), last_page_row), fx.Int32(0)
        )
        quad = fx.rocdl.s_buffer_load(
            table, sequence * stride_block_table + first_row, count=4
        )
        first_pages = []
        for k in range_constexpr(4):
            row_k = fx.max(
                fx.min(
                    (tile_lo + fx.Int32(k)) // fx.Int32(tiles_per_page), last_page_row
                ),
                fx.Int32(0),
            )
            index = row_k - first_row
            pick = fx.Int32(quad[0])
            for j in range_constexpr(1, k + 1):
                pick = (index == fx.Int32(j)).select(fx.Int32(quad[j]), pick)
            first_pages.append(fx.max(pick, fx.Int32(0)))
        state0 = (
            load_tile(tile_lo, first_pages[0])
            + load_tile(tile_lo + fx.Int32(1), first_pages[1])
            + [fx.Int32(p).ir_value() for p in first_pages[2:]]
        )
        for tile, state in range(
            tile_lo, tile_hi - fx.Int32(1), fx.Int32(2), init=state0
        ):
            tile = fx.Int32(tile)
            pages = [fx.Int32(state[12 + k]) for k in range_constexpr(2)]
            next_pages = [page_of(tile + fx.Int32(4 + k)) for k in range_constexpr(2)]
            ring = []
            for k in range_constexpr(2):
                loaded = []
                compute_tile(
                    [state[6 * k + i] for i in range(6)],
                    tile + fx.Int32(k),
                    hook=lambda k=k, loaded=loaded, tile=tile, pages=pages: (
                        loaded.extend(load_tile(tile + fx.Int32(2 + k), pages[k]))
                    ),
                )
                ring = ring + loaded
            results = yield ring + [p.ir_value() for p in next_pages]
        span = tile_hi - fx.Int32(1) - tile_lo
        trips = fx.max((span + fx.Int32(1)) // fx.Int32(2), fx.Int32(0))
        tail_lo = tile_lo + trips * fx.Int32(2)
        tail0 = [results[i] for i in range(6)]
        for tile, state in range(tail_lo, tile_hi, fx.Int32(1), init=tail0):
            tile = fx.Int32(tile)
            compute_tile([state[i] for i in range(6)], tile)
            yield [state[i] for i in range(6)]

    @flyc.jit
    def launch(
        q: fx.Tensor,
        q_scales: fx.Tensor,
        kv_cache: fx.Tensor,
        weights: fx.Tensor,
        context_lens: fx.Tensor,
        row_ends: fx.Tensor,
        query_start_loc: fx.Tensor,
        block_table: fx.Tensor,
        logits: fx.Tensor,
        batch: fx.Int32,
        num_kv_splits: fx.Int32,
        stride_logits: fx.Int32,
        stride_block_table: fx.Int32,
        max_blocks: fx.Int32,
        units: fx.Int32,
        plan: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _pa_mqa_logits_mxfp4_kernel(
            q,
            q_scales,
            kv_cache,
            weights,
            context_lens,
            row_ends,
            query_start_loc,
            block_table,
            logits,
            batch,
            num_kv_splits,
            stride_logits,
            stride_block_table,
            max_blocks,
            units,
            plan,
        ).launch(
            grid=(
                (
                    fx.Int64(units) * fx.Int64(num_kv_splits)
                    + fx.Int64(WAVES_PER_GROUP - 1)
                )
                // fx.Int64(WAVES_PER_GROUP),
                1,
                1,
            ),
            block=(WARP_SIZE * WAVES_PER_GROUP, 1, 1),
            stream=stream,
        )

    launch.compile_hints = {
        "waves_per_eu": waves_per_eu,
        "llvm_options": {
            "amdgpu-sched-strategy": "max-ilp",
            "slp-threshold": 10000,
            "amdgpu-use-amdgpu-trackers": True,
            "misched-cluster": False,
        },
    }
    return launch
