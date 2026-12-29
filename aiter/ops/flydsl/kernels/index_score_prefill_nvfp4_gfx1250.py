# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 causal prefill block scores of index queries over an NVFP4 key cache.

The cache is two byte views, each with its own page stride: e2m1 pairs
``[pages, 128, 64]`` and one E4M3 scale per 16 values ``[pages, 128, 8]``. For
request b, query row r, index head h and 128-key block blk of b's pages,

    score[h, r, blk] = max over the block's keys k at or before r's position of
                       dot(e4m3(clamp(q[r, h], +-448)), dequant(K[page, k])) * (sm_scale * log2 e)

stored for the blocks up to the block of the last row of r's ``BLOCK_Q``-row tile
(grid: query tiles x batch*heads x block chunks). Every dot is one
``v_wmma_scale16_f32_16x16x128_f8f6f4`` (A = the page's e2m1 rows with their E4M3
block scales, B = the E4M3 query with unit E8M0 scales, K = 128 = head_dim), so K
is never widened. The max is taken before the scale, which is exact for a
positive scale (rounding is monotone).

Data movement: the page (8 KB payload + 1 KB scales) arrives by tensor DMA into a
CTA-shared LDS ring of a few pages (wave 0 copies the payload, wave 1 the
scales, as in the decode tiles: each wave waits on its own copies, then a CTA
barrier), and every wave reads the A operands with 16-byte LDS loads. Each of
the 4 waves owns 4 16-row query tiles of the CTA's 256 rows; a page is 8 key
tiles x 4 WMMAs a wave. A CTA's scores are staged in LDS and leave ``STAGED``
blocks at a time, two rows a store.

The ``select`` build also keeps each row's 16 best blocks of the CTA's chunk, so
the scores never leave LDS: see ``compile_index_score_prefill_nvfp4``.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import T

from .index_nvfp4_gfx1250 import (
    E8M0_ONE,
    INIT_PIN,
    LOCAL_PIN,
    WAVE,
    e8m0_scales,
    wmma_scale16,
)
from .minimax_m3_index_score import DATA_BYTES, E4M3_MAX, NVFP4_SCALE_BYTES, PAGE
from .pa_decode.op_lds import Gfx1250Memory, _gptr

ROW, SROW = DATA_BYTES, NVFP4_SCALE_BYTES  # payload / scale bytes a key
TOPK = 16  # blocks a row keeps in the ``select`` build
# Blocks a CTA scores at most. (On MI455X, one 4-byte store per block and row
# instead of staging them in LDS was up to 1.37x slower, at most 0.5 us faster.)
CHUNK_MAX = 32
BLOCK_Q, WAVES = 256, 4  # query rows a CTA, over its waves
TILES_PER_WAVE = BLOCK_Q // (16 * WAVES)  # 16-row query tiles
ROWS_PER_WAVE = BLOCK_Q // WAVES  # whole WAVE rows: the select build's passes
# Pages in flight: the scorer, the select build. With two pages and STAGED blocks of
# scores in LDS seven of the scorer's workgroups fit a CU; its registers allow
# SCORE_WAVES waves a SIMD, so six.
SCORE_RING, TOPK_RING = 2, 3
SCORE_WAVES = 6
STAGED = 16  # blocks the scorer keeps in LDS before it stores them
STORE_ROWS = 8  # rows of them a wave has in registers at once: two stores of 128 bytes
# LDS pitch of a payload row: 16 bytes of padding by the tensor DMA. A wave reads
# the A operand with 16-byte loads, lane l16 at row l16: 64 bytes apart the 16
# lanes of a half hit only 4 of the 16 four-bank groups (a 4-way bank conflict),
# 80 bytes apart all 16. A ring slot: the payload, then the scales.
PROW = ROW + 16
PAGE_BYTES = PAGE * PROW + PAGE * SROW
# Pitch of a row's staged scores and of its list (128 bytes are half the banks'
# period: 8 bytes of padding).
SROW_B = CHUNK_MAX * 4 + 8
LROW_B = TOPK * 8 + 8
INT32_MIN = -(1 << 31)
# An empty place of a row's list (its place in the low bits, as in every
# entry): under every block's entry.
EMPTY = INT32_MIN << 32


def _score_order(score):
    """A score as the int32 that orders like ATOM's ``_pack_score_key``: -0.0 is
    0.0 and a NaN is under -inf (``INT32_MIN``)."""
    bits = score.bitcast(fx.Int32)
    bits = (bits == INT32_MIN).select(fx.Int32(0), bits)
    order = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    return ((bits & 0x7FFFFFFF) > 0x7F800000).select(fx.Int32(INT32_MIN), order)


class _Lds(Gfx1250Memory):
    """pa_decode's LDS accessors and tensor DMA (``pointer``, ``load``,
    ``store``, ``fp8``, ``tdm_copy``) over this kernel's own LDS: they read
    only ``base`` and the DMA's element type, so no tile context is built."""

    class _T:
        kv_dtype = fx.BFloat16

    def __init__(self, base):
        self.base = base
        self.t = self._T


_CACHE = {}


def compile_index_score_prefill_nvfp4(*, select=None):
    """Compile (cached) the scorer: ``BLOCK_Q`` query rows a CTA (``WAVES`` waves
    of ``ROWS_PER_WAVE`` rows), ``SCORE_RING`` pages in flight. Each WMMA's 8
    values are folded into the running max with ``v_max3_num_f32`` only.

    ``select`` = (init_blocks, local_blocks) builds the fused scorer + top-16
    instead, ``TOPK_RING`` pages in flight. The scores stay in LDS, and
    ``score_ptr`` is ``[heads, total_q, 1 + chunks * TOPK]`` int64: a row's
    ``TOPK`` best blocks of chunk z from ``1 + z * TOPK``, as ATOM's
    ``_pack_score_key`` keys (score, then the larger block; a NaN last; the
    forced blocks pinned), in no order, 0 for no block.

    Every ``CHUNK_MAX`` blocks a wave takes its rows a lane each, 32 at a time.
    A row keeps its ``TOPK`` best blocks of the chunk as a list in LDS; a new
    block over the list's lowest takes that one's place and the lowest is found
    again (16 loads a lane). Only blocks at or over the row's floor are tried,
    one a row a step. The floor is the score order of some full list's lowest
    block -- 16 blocks of the row are at or over it, so none under it is one of
    the row's 16 best. A row's CTAs (one a chunk) share it through column 0 of
    ``score_ptr``, which the caller sets to ``INT32_MIN``: a CTA stores the
    floor its list reaches and reads the others' at each pass. Any value read
    is some list's floor, so which one it is changes what a chunk keeps under
    the row's 16 best, never those.

    The selection pass compares 32 bits only (a 64-bit min / max / compare
    costs about 20 times a 32-bit VALU op on this SIMD). Blocks are tried in
    rising order, so a tried block is over every block of the list, and over
    the list's lowest entry exactly when its score order is not under the
    lowest's; the lowest entry is the lowest order, then the lowest low word
    among the places at that order.
    """
    if select in _CACHE:
        return _CACHE[select]
    ring = TOPK_RING if select else SCORE_RING
    ring_bytes = ring * PAGE_BYTES
    staged = CHUNK_MAX if select else STAGED
    srow_b = SROW_B if select else STAGED * 4 + 8
    list_base = ring_bytes + BLOCK_Q * srow_b
    total = list_base + (BLOCK_Q * LROW_B if select else 0)

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.Int32, total // 4, 16]

    name = "index_score_prefill_nvfp4_d128"
    if select:
        init_blocks, local_blocks = select
        name = f"index_topk_prefill_nvfp4_d128_i{init_blocks}_l{local_blocks}"

    @flyc.kernel(name=name, known_block_size=(WAVES * WAVE, 1, 1))
    def index_score_kernel(
        q_ptr: fx.Pointer,  # [total_q, heads, 128] bf16
        payload_ptr: fx.Pointer,  # [blocks, 128, 64] u8
        scale_ptr: fx.Pointer,  # [blocks, 128, 8] u8 (E4M3)
        score_ptr: fx.Pointer,  # [heads, total_q, max_block] f32 (select: keys)
        block_table_ptr: fx.Pointer,  # [reqs, max_blocks] i32
        cu_seqlens: fx.Pointer,
        seq_lens: fx.Pointer,
        prefix_lens: fx.Pointer,
        num_heads: fx.Int32,
        scale: fx.Float32,  # sm_scale * log2(e), FP32
        chunk_blocks: fx.Int32,
        max_block: fx.Int32,  # blocks ``score_ptr`` and a table row both hold
        stride_q_n: fx.Int32,
        stride_q_h: fx.Int32,
        stride_p_blk: fx.Int32,  # payload page stride (bytes)
        stride_s_blk: fx.Int32,  # scale page stride (bytes)
        stride_s_h: fx.Int64,
        stride_s_n: fx.Int64,
        stride_bt_b: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        # Raw readfirstlane (here and for the selection's step count): makes a
        # wave-uniform value an SGPR, which fx cannot state about one derived
        # from the thread id or from a cross-lane max.
        warp = fx.Int32(fx.rocdl.readfirstlane(T.i32, tid // WAVE))
        lane = tid % WAVE
        lane16, half = lane % 16, lane // 16
        pid_q = fx.Int32(gpu.block_id("x"))
        pid_bh = fx.Int32(gpu.block_id("y"))
        pid_chunk = fx.Int32(gpu.block_id("z"))
        pid_b = pid_bh // num_heads
        pid_h = pid_bh % num_heads
        cu = fx.recast_iter(fx.Int32, cu_seqlens)
        seq_start = fx.Int32(cu[pid_b])
        q_len = fx.Int32(cu[pid_b + 1]) - seq_start
        seq_len = fx.Int32(fx.recast_iter(fx.Int32, seq_lens)[pid_b])
        prefix = fx.Int32(fx.recast_iter(fx.Int32, prefix_lens)[pid_b])
        hi = fx.min(seq_len, prefix + (pid_q + 1) * BLOCK_Q)
        blk_end = fx.min((hi + PAGE - 1) // PAGE, max_block)
        blk_lo = pid_chunk * chunk_blocks
        blk_hi = fx.min(blk_lo + chunk_blocks, blk_end)
        # CTA-uniform early exit: past the request's rows or blocks.
        live = (pid_q * BLOCK_Q < q_len) & (blk_lo < blk_end)
        storage = fx.SharedAllocator().allocate(SharedStorage).peek()
        mem = _Lds(fx.recast_iter(fx.Uint8, storage.buf.ptr))

        # Closures, not ``mem.`` calls, inside runtime branches: FlyDSL's
        # rewriter would carry ``mem`` as branch state.
        def lds_load(offset, dtype, n=1):
            return mem.load(offset, dtype, n)

        def tdm(*args):
            mem.tdm_copy(*args)

        def lds_store(offset, value, dtype):
            mem.store(offset, value, dtype)

        def to_fp8(values):
            return mem.fp8(values)

        out_f32 = fx.recast_iter(fx.Float32, score_ptr)

        def put(at, value):
            out_f32[at] = value

        bt = fx.recast_iter(fx.Int32, block_table_ptr)

        def stage(blk, slot):
            """Wave 0 DMAs the page's payload, wave 1 its scales (whole rows)."""
            page = fx.Int32(bt[pid_b * stride_bt_b + blk])
            base = slot * PAGE_BYTES
            if warp == 0:
                # Rows of ROW bytes, PROW bytes apart in LDS.
                tdm(
                    _gptr(payload_ptr, fx.BFloat16, 16),
                    fx.Int64(page) * fx.Int64(stride_p_blk) // 2,
                    base,
                    (PAGE, ROW // 2),
                    (ROW // 2, 1),
                    (None, None),
                    ROW // 2,
                    PROW // 2,
                )
            if warp == 1:
                tdm(
                    _gptr(scale_ptr, fx.BFloat16, 16),
                    fx.Int64(page) * fx.Int64(stride_s_blk) // 2,
                    base + PAGE * PROW,
                    (PAGE * SROW // 2,),
                    (1,),
                    (None,),
                    8,
                    8,
                )

        row0 = pid_q * BLOCK_Q + warp * (16 * TILES_PER_WAVE)

        def page_max(masked, base, unit, blk, q_ops):
            """Per query tile, this lane's max over its keys of the page
            (causally masked on the diagonal pages only)."""
            out = [fx.Float32(float("-inf")) for _ in range_constexpr(TILES_PER_WAVE)]
            for kt in range_constexpr(PAGE // 16):
                key = kt * 16 + lane16
                at = base + key * PROW + half * 16
                frags = [lds_load(at + j * 32, fx.Int32, 4) for j in range_constexpr(2)]
                k_rows = fx.Vector.from_elements(
                    [
                        frags[j][i]
                        for j in range_constexpr(2)
                        for i in range_constexpr(4)
                    ],
                    dtype=fx.Int32,
                )
                k_scale = lds_load(base + PAGE * PROW + key * SROW, fx.Int64, 1)[0]
                for rt in range_constexpr(TILES_PER_WAVE):
                    dots = wmma_scale16(
                        k_rows,
                        q_ops[rt],
                        fx.Vector.filled(8, 0.0, fx.Float32),
                        k_scale,
                        unit,
                    )
                    vals = [dots[e] for e in range_constexpr(8)]
                    if const_expr(masked):
                        r_pos = prefix + row0 + rt * 16 + lane16
                        vals = [
                            (blk * PAGE + kt * 16 + half * 8 + e <= r_pos).select(
                                vals[e], fx.Float32(float("-inf"))
                            )
                            for e in range_constexpr(8)
                        ]
                    # One by one, not a vector reduction first: the same
                    # maxnum (NaN handling included), but the reduction leaves
                    # two-input maxnums whose operands LLVM quiets (4 VALU
                    # instructions a WMMA instead of ~5.6 on an unmasked page).
                    for e in range_constexpr(8):
                        out[rt] = fx.maxnumf(out[rt], vals[e])
            return out

        def page_max_ahead(masked, base, unit, blk, q_ops):
            """``page_max`` of the scorer: a key tile's rows are read while the tile
            before it is used, the scales of two key tiles in one read (rows 0 and
            1 of the WMMA's scale operand), and a WMMA's 8 values meet the running
            max two ``v_max3_num_f32`` deep instead of four."""
            out = [fx.Float32(float("-inf")) for _ in range_constexpr(TILES_PER_WAVE)]
            at_key = base + lane16 * PROW + half * 16
            at_scale = base + PAGE * PROW + lane * SROW
            rows, scales = {}, {}

            def read(kt):
                frags = [
                    lds_load(at_key + (kt * 16 * PROW + j * 32), fx.Int32, 4)
                    for j in range_constexpr(2)
                ]
                rows[kt] = fx.Vector.from_elements(
                    [
                        frags[j][i]
                        for j in range_constexpr(2)
                        for i in range_constexpr(4)
                    ],
                    dtype=fx.Int32,
                )
                if const_expr(kt % 2 == 0):
                    scales[kt] = scales[kt + 1] = lds_load(
                        at_scale + kt * 16 * SROW, fx.Int64, 1
                    )[0]

            read(0)
            for kt in range_constexpr(PAGE // 16):
                if const_expr(kt + 1 < PAGE // 16):
                    read(kt + 1)
                # The tiles' WMMAs back to back, then their maxima. Left alone the
                # compiler may put a WMMA's maxima right behind it, with four idle
                # slots of the wave in between (10% of this kernel's time).
                rocdl.sched_barrier(0)
                dots = [
                    wmma_scale16(
                        rows[kt],
                        q_ops[rt],
                        fx.Vector.filled(8, 0.0, fx.Float32),
                        scales[kt],
                        unit,
                        row_a=kt % 2,
                    )
                    for rt in range_constexpr(TILES_PER_WAVE)
                ]
                rocdl.sched_barrier(0)
                for rt in range_constexpr(TILES_PER_WAVE):
                    vals = [dots[rt][e] for e in range_constexpr(8)]
                    if const_expr(masked):
                        r_pos = prefix + row0 + rt * 16 + lane16
                        vals = [
                            (blk * PAGE + kt * 16 + half * 8 + e <= r_pos).select(
                                vals[e], fx.Float32(float("-inf"))
                            )
                            for e in range_constexpr(8)
                        ]
                    vals.append(out[rt])
                    thirds = [
                        fx.maxnumf(fx.maxnumf(vals[i], vals[i + 1]), vals[i + 2])
                        for i in range_constexpr(0, 9, 3)
                    ]
                    out[rt] = fx.maxnumf(fx.maxnumf(thirds[0], thirds[1]), thirds[2])
                    if const_expr(masked or rt == TILES_PER_WAVE - 1):
                        rocdl.sched_barrier(0)
            return out

        tile_max = page_max if const_expr(select) else page_max_ahead
        if live:
            # Query: e4m3(clamp(q)) as the B operand of each of this wave's tiles
            # (lane (row, half): dims 32 j + 16 half + [0, 16), j < 4). Loaded by live
            # CTAs only: a dead one's request may be empty and end at idx_q's end.
            q_bf16 = fx.recast_iter(fx.BFloat16, q_ptr)
            q_ops = []
            for rt in range_constexpr(TILES_PER_WAVE):
                r = row0 + rt * 16 + lane16
                safe_r = (r < q_len).select(r, fx.Int32(0))
                qbase = (
                    fx.Int64(seq_start + safe_r) * stride_q_n
                    + fx.Int64(pid_h) * stride_q_h
                )
                words = []
                for j in range_constexpr(4):
                    vals = fx.Vector(
                        fx.ptr_load(
                            fx.add_offset(q_bf16, qbase + j * 32 + half * 16),
                            result_type=fx.Vector.make_type(16, fx.BFloat16),
                        )
                    ).to(fx.Float32)
                    live_row = (r < q_len).select(fx.Float32(1.0), fx.Float32(0.0))
                    for h in range_constexpr(2):
                        eight = fx.Vector.from_elements(
                            [
                                fx.maxnumf(
                                    fx.minnumf(
                                        vals[h * 8 + e] * live_row, fx.Float32(E4M3_MAX)
                                    ),
                                    fx.Float32(-E4M3_MAX),
                                )
                                for e in range_constexpr(8)
                            ],
                            dtype=fx.Float32,
                        )
                        pair = to_fp8(eight)
                        words.extend([pair[0], pair[1]])
                q_ops.append(fx.Vector.from_elements(words, dtype=fx.Int32))
            for ahead in range_constexpr(ring - 1):
                if blk_lo + ahead < blk_hi:
                    stage(blk_lo + ahead, fx.Int32(ahead))
            q_start = prefix + pid_q * BLOCK_Q
            if const_expr(select):
                # This wave's live rows, their lists empty.
                n_rows = fx.max(
                    fx.min(q_len - row0, fx.Int32(ROWS_PER_WAVE)), fx.Int32(0)
                )
                wave_row = warp * ROWS_PER_WAVE
                out_row = fx.Int64(pid_h) * stride_s_h + fx.Int64(
                    seq_start + pid_q * BLOCK_Q
                ) * fx.Int64(stride_s_n)
                floors = fx.recast_iter(fx.Int32, score_ptr)
                # An entry: (score order << 32) | (block + 1) << 4 | its place.
                for i in range_constexpr(ROWS_PER_WAVE * TOPK // WAVE):
                    lds_store(
                        list_base + (wave_row + i * 2 + half) * LROW_B + lane16 * 8,
                        fx.Vector.from_elements(
                            [fx.Int64(EMPTY) | fx.Int64(lane16)], dtype=fx.Int64
                        ),
                        fx.Int64,
                    )

                BIG = 0x7FFFFFFF  # over every low word ((block + 1) << 4 | place)

                def lowest(rl):
                    """The lowest entry of row ``rl``'s list, as (its score order,
                    its low word)."""
                    ws = [
                        lds_load(list_base + rl * LROW_B + p * 8, fx.Int32, 2)
                        for p in range_constexpr(TOPK)
                    ]
                    order = ws[0][1]
                    for p in range_constexpr(1, TOPK):
                        order = fx.min(order, ws[p][1])
                    word = fx.Int32(BIG)
                    for p in range_constexpr(TOPK):
                        word = fx.min(
                            word,
                            (ws[p][1] == order).select(ws[p][0], fx.Int32(BIG)),
                        )
                    return order, word

                def low_bits(n):
                    """A mask of the n lowest bits, n in [0, 32]."""
                    return (n >= 32).select(
                        fx.Int32(-1), (fx.Int32(1) << fx.min(n, fx.Int32(31))) - 1
                    )

            # The loop carries a state it does not use: without one FlyDSL's
            # rewriter refuses the select build (``floors`` crossing the
            # runtime branches) and the scorer's ISA changes.
            init = [fx.Int32(0)]
            for blk_i, state in range(blk_lo, blk_hi, 1, init=init):
                blk = fx.Int32(blk_i)
                slot = (blk - blk_lo) % ring
                # This wave's copies of the page are the oldest in flight.
                outstanding = fx.min(blk_hi - 1 - blk, fx.Int32(ring - 2))
                for n in range_constexpr(ring - 1):
                    if outstanding == n:
                        tdm_ops.tensor_wait(n)
                gpu.barrier()
                if blk + (ring - 1) < blk_hi:
                    stage(blk + (ring - 1), (blk + (ring - 1) - blk_lo) % ring)
                base = slot * PAGE_BYTES
                unit = e8m0_scales(E8M0_ONE, lane + blk)  # the query's scales
                diagonal = q_start < (blk + 1) * PAGE

                maxes = [
                    fx.Float32(float("-inf")) for _ in range_constexpr(TILES_PER_WAVE)
                ]
                if diagonal:
                    maxes = tile_max(True, base, unit, blk, q_ops)
                else:
                    maxes = tile_max(False, base, unit, blk, q_ops)
                for rt in range_constexpr(TILES_PER_WAVE):
                    m = fx.maxnumf(maxes[rt], maxes[rt].shuffle_xor(16, WAVE))
                    r = row0 + rt * 16 + lane16
                    # Staged in LDS: a wave stores ``STAGED`` blocks of its rows
                    # below, or keeps each row's best of them.
                    at = (blk - blk_lo) % staged
                    if half == 0:
                        lds_store(
                            ring_bytes + (r - pid_q * BLOCK_Q) * srow_b + at * 4,
                            fx.Vector.from_elements([m * scale], dtype=fx.Float32),
                            fx.Float32,
                        )
                if const_expr(not select):
                    s_at = (blk - blk_lo) % STAGED
                    if (s_at == STAGED - 1) | (blk == blk_hi - 1):
                        # Two rows a store: lane l has row l // STAGED, block l % STAGED.
                        # A loop, not unrolled: the rows' addresses would be computed
                        # ahead of the page loop and held in registers through it.
                        s_col = lane % STAGED
                        for s_i in range(
                            fx.Int32(0),
                            fx.Int32(ROWS_PER_WAVE // STORE_ROWS // 2),
                            fx.Int32(1),
                        ):
                            s_row = (
                                warp * ROWS_PER_WAVE
                                + s_i * (2 * STORE_ROWS)
                                + lane // STAGED
                            )
                            s_vals = [
                                lds_load(
                                    ring_bytes + (s_row + 2 * n) * srow_b + s_col * 4,
                                    fx.Float32,
                                    1,
                                )[0]
                                for n in range_constexpr(STORE_ROWS)
                            ]
                            s_to = (
                                fx.Int64(pid_h) * stride_s_h
                                + fx.Int64(seq_start + pid_q * BLOCK_Q + s_row)
                                * stride_s_n
                                + (blk - s_at + s_col)
                            )
                            for n in range_constexpr(STORE_ROWS):
                                if (pid_q * BLOCK_Q + s_row + 2 * n < q_len) & (
                                    s_col <= s_at
                                ):
                                    put(s_to + fx.Int64(2 * n) * stride_s_n, s_vals[n])
                if const_expr(select):
                    at = (blk - blk_lo) % CHUNK_MAX
                    if (at == CHUNK_MAX - 1) | (blk == blk_hi - 1):
                        # The blocks staged since the last pass: blk - at .. blk.
                        for g in range_constexpr(ROWS_PER_WAVE // WAVE):
                            rl = wave_row + g * WAVE + lane
                            row_live = g * WAVE + lane < n_rows
                            cell = (
                                out_row
                                + fx.Int64(row_live.select(rl, fx.Int32(0)))
                                * fx.Int64(stride_s_n)
                            ) * 2
                            low_o, low = lowest(rl)
                            # An empty place or a NaN is the lowest order: no floor.
                            floor = fx.max(fx.Int32(floors[cell]), low_o)
                            # The score of that order (a NaN for no floor: under
                            # no score). A NaN score passes too, to be ordered
                            # against the list.
                            bound = (floor ^ ((floor >> 31) & 0x7FFFFFFF)).bitcast(
                                fx.Float32
                            )
                            own_block = (q_start + rl) >> (PAGE.bit_length() - 1)
                            enter = fx.Int32(0)
                            for c in range_constexpr(CHUNK_MAX):
                                under = (
                                    lds_load(
                                        ring_bytes + rl * SROW_B + c * 4,
                                        fx.Float32,
                                        1,
                                    )[0]
                                    < bound
                                )
                                enter = enter | under.select(
                                    fx.Int32(0), fx.Int32(1 << c)
                                )
                            # A forced block is tried whatever it scores. Bit c
                            # is block ``first + c``.
                            first = blk - at
                            if const_expr(init_blocks):
                                enter = enter | low_bits(
                                    fx.max(init_blocks - first, fx.Int32(0))
                                )
                            if const_expr(local_blocks):
                                enter = enter | ~low_bits(
                                    fx.max(
                                        own_block + 1 - local_blocks - first,
                                        fx.Int32(0),
                                    )
                                )
                            # Of the blocks staged, those the row may attend.
                            reach = fx.min(own_block, blk) + 1 - first
                            enter = enter & low_bits(
                                row_live.select(fx.max(reach, fx.Int32(0)), fx.Int32(0))
                            )
                            # A block a row a step, for the most any row has.
                            steps = fx.Int32(fx.ctpop(enter))
                            for half_wave in (16, 8, 4, 2, 1):
                                steps = fx.max(
                                    steps,
                                    steps.shuffle_xor(
                                        fx.Int32(half_wave), fx.Int32(WAVE)
                                    ),
                                )
                            for _ in range(
                                fx.Int32(0),
                                fx.Int32(fx.rocdl.readfirstlane(T.i32, steps)),
                                fx.Int32(1),
                            ):
                                has = enter != 0
                                c = fx.Int32(fx.cttz(enter))
                                enter = enter & (enter - 1)
                                col = first + c
                                value = lds_load(
                                    ring_bytes + rl * SROW_B + c * 4, fx.Float32, 1
                                )[0]
                                if const_expr(init_blocks):
                                    value = (col < init_blocks).select(
                                        fx.Float32(INIT_PIN), value
                                    )
                                if const_expr(local_blocks):
                                    value = (col > own_block - local_blocks).select(
                                        fx.Float32(LOCAL_PIN), value
                                    )
                                e_order = _score_order(value)
                                # A tried block is over every block of the list.
                                if has & (e_order >= low_o):
                                    place = fx.Int32(low) & (TOPK - 1)
                                    lds_store(
                                        list_base + rl * LROW_B + place * 8,
                                        fx.Vector.from_elements(
                                            [((col + 1) << 4) | place, e_order],
                                            dtype=fx.Int32,
                                        ),
                                        fx.Int32,
                                    )
                                    # Only a row that took a place has a new lowest.
                                    low_o, low = lowest(rl)
                            # (A row past the request keeps an empty list.)
                            if low_o > floor:
                                floors[cell] = low_o
                final = yield [state[0]]  # noqa: F841 -- the loop result is unused
            tdm_ops.tensor_wait(0)
            if const_expr(select):
                keys = fx.recast_iter(fx.Int64, score_ptr)
                for i in range(fx.Int32(0), n_rows, fx.Int32(1)):
                    rl = wave_row + i
                    entry = lds_load(list_base + rl * LROW_B + lane16 * 8, fx.Int64, 1)[
                        0
                    ]
                    block1 = (entry & 0xFFFFFFFF) >> 4
                    ordered = ((entry >> 32) ^ INT32_MIN) & 0xFFFFFFFF
                    if lane < TOPK:
                        keys[
                            out_row
                            + fx.Int64(rl) * fx.Int64(stride_s_n)
                            + (1 + pid_chunk * TOPK + lane)
                        ] = (block1 != 0).select(
                            fx.Int64(1 << 48) | (ordered << 16) | block1, fx.Int64(0)
                        )

    @flyc.jit
    def launch(
        q_ptr: fx.Pointer,
        payload_ptr: fx.Pointer,
        scale_ptr: fx.Pointer,
        score_ptr: fx.Pointer,
        block_table_ptr: fx.Pointer,
        cu_seqlens: fx.Pointer,
        seq_lens: fx.Pointer,
        prefix_lens: fx.Pointer,
        num_heads: fx.Int32,
        scale: fx.Float32,
        chunk_blocks: fx.Int32,
        max_block: fx.Int32,
        stride_q_n: fx.Int32,
        stride_q_h: fx.Int32,
        stride_p_blk: fx.Int32,
        stride_s_blk: fx.Int32,
        stride_s_h: fx.Int64,
        stride_s_n: fx.Int64,
        stride_bt_b: fx.Int32,
        q_tiles: fx.Int32,
        batch: fx.Int32,
        chunks: fx.Int32,
        stream: fx.Stream,
    ):
        index_score_kernel(
            q_ptr,
            payload_ptr,
            scale_ptr,
            score_ptr,
            block_table_ptr,
            cu_seqlens,
            seq_lens,
            prefix_lens,
            num_heads,
            scale,
            chunk_blocks,
            max_block,
            stride_q_n,
            stride_q_h,
            stride_p_blk,
            stride_s_blk,
            stride_s_h,
            stride_s_n,
            stride_bt_b,
        ).launch(
            grid=(q_tiles, batch * num_heads, chunks),
            block=(WAVES * WAVE, 1, 1),
            stream=stream,
        )

    if not select:
        launch.compile_hints["waves_per_eu"] = SCORE_WAVES
    _CACHE[select] = launch
    return launch
