# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 MiniMax-M3 decode index top-k: four waves a (query row, index
head).

Reads the decode scorer's fp32 block scores ``score[h, row, blk]`` and writes
what ATOM's Triton ``_topk_index_packed_kernel`` writes in decode mode: the
row's ``topk`` best blocks by ATOM's ``_pack_score_key`` order, in that order,
-1 past ``min(topk, valid_blocks)``, and optionally the attention's sparse block
table and context lengths (``_emit_sparse_block_table_row``).

Row geometry (decode, ``query_len`` rows a request): row ``r = b * query_len +
t`` sees ``valid = (seq_len[b] - query_len + t + 128) // 128`` blocks; the first
``init_blocks`` are pinned at 1e30, the last ``local_blocks`` at 1e29 (local
second), then each block becomes the 64-bit key

    (1 << 48) | ordered(score) << 16 | (blk + 1)

with -0.0 as 0.0 and a NaN under -inf: every live key is unique and above the
padding key 0, so the selection and its order are a function of the scores.

The selection is a chunk-maximum narrowing (as aiter's ``topk_per_row_small_k``;
described here for one wave -- the row's four waves split it, see
:func:`compile_index_select_decode`):

1. the live part of the score row goes global -> LDS by 16 B async copies (a
   row of the plane is read in whole 128-column steps: the plane's rows are
   padded to them, :func:`plane_columns`);
2. lane l owns the chunk of blocks l, l + 32, ... (strided rather than its
   own copies' columns: an ascending row -- the newest blocks scoring highest
   -- then leaves ~16 survivors rather than ~60); its maximum key is the
   chunk's maximum;
3. ``cut`` = the ``topk``-th largest chunk maximum (a ballot bit search, MSB
   first). ``topk`` distinct keys (those maxima) are at least ``cut``, so every
   block of the row's top ``topk`` is at least ``cut``, and lies in one of the
   ``topk`` chunks whose maximum is at least ``cut``;
4. those chunks' blocks at or above ``cut`` are compacted into LDS (at most
   ``topk`` chunks x ``ceil(max_block / 32)`` blocks; on scores ~20 at
   ``topk`` 16);
5. a survivor's rank is the number of survivors with a larger key; a block of
   the true top ``topk`` has only top-``topk`` blocks above it, all survivors,
   so ranks below ``topk`` are exactly the answer, in key order;
6. lane s writes slot s, and for the emit gathers its block's page from the
   block table.

Rows with fewer than ``topk`` live lanes end with ``cut`` 0: every live block
survives. A row with no live block (a graph pad request) writes -1s and, with
the emit, an empty table row.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr.typing import T

from .index_nvfp4_gfx1250 import INIT_PIN, LOCAL_PIN, WAVE
from .kernels_common import create_llvm_ptr

WAVES = 4  # a row; faster than one wave at every context measured (see the op)
THREADS = WAVES * WAVE
BLOCK = 128  # tokens a block
BLOCK_SHIFT = BLOCK.bit_length() - 1
KEY_LIVE = 1 << 48
KEY_BITS = 49  # bit 48 down to bit 0
COL_STEP = 4  # columns a lane takes a step (one 16 B copy)
STEP = WAVE * COL_STEP  # columns a step
# Async copies a wave keeps in flight at most (a row of 8192 blocks is 64
# steps; the wait keeps the ASYNCcnt counter far from its width).
ASYNC_CAP = 24


def plane_columns(max_block: int) -> int:
    """The width a score plane's rows need (``max_block`` rounded up to whole
    steps, at least one): the copy of a row reads whole steps."""
    return max(1, -(-max_block // STEP)) * STEP


def survivor_cap(topk: int, columns: int) -> int:
    """Survivors a row can have: ``topk`` chunks of ``columns / 32`` blocks,
    rounded up to whole 32-wide rank tiles (the rank loop reads whole tiles)."""
    return -(-topk * (columns // WAVE) // WAVE) * WAVE


def wave_segment(topk: int, columns: int) -> int:
    """Survivors one wave of a row can have: its (at most ``topk``) chunks of
    ``columns / THREADS`` blocks, whole rank tiles."""
    return survivor_cap(topk, columns // WAVES + WAVE)


def lds_bytes(topk: int, columns: int) -> int:
    """LDS of a build: the score row (then its order) and its scratch slot,
    the waves' survivors, the slots, the waves' cuts and counts."""
    return 4 * columns + 64 + 8 * WAVES * wave_segment(topk, columns) + 4 * WAVE + 48


@functools.cache
def compile_index_select_decode(
    *,
    heads: int,
    query_len: int,
    topk: int,
    columns: int,
    emit: bool,
    pages_per_block: int = 1,
    block_page_stride: int = 1,
    cut_rank: bool = False,
    compact: bool = False,
    xcds: int = 0,
):
    """Launcher for (index heads, query rows a request, ``topk`` <= 32,
    ``columns`` = :func:`plane_columns` of the score plane's width, the emit and
    its page geometry).

    The four waves share the row: thread t's chunk is blocks t, t + 128, ...;
    wave w copies the 128-column steps w, w + 4, ...; each wave takes the cut
    of its own 32 chunks and the row's cut is the largest of the four (each is
    at most its wave's ``topk``-th largest block, so at most the row's: still a
    floor no winner is under); a wave's survivors go to its own quarter of the
    buffer (no LDS atomics), and the waves split the ranking. The output and
    the emit are wave 0's. Four barriers.

    A row is one workgroup's dependent chain (a decode batch has 64-160 of
    them on 256 CUs), so its latency is the kernel's. ``cut_rank``: a wave's
    cut is the least chunk maximum with fewer than ``topk`` of the wave's 32
    above it -- 32 independent compares instead of the 49-step bit search, the
    same value. ``compact``: the survivors go to one list for the row, each
    lane taking room for a step's survivors with one LDS atomic add, instead of
    a wave-serial ballot / mbcnt / popcount chain a column (the list's order is
    free: the ranking orders by key); a block at or above the cut lies in a
    chosen chunk, so only the cut is tested. Neither changes an output (MI455X,
    4 x 16-40 rows, 160K: 5.0 -> 4.3 us a launch with both).

    ``xcds`` (> 1): workgroup g = row + rows * head runs on XCD g % xcds, and
    XCD x takes the x-th run of rows * heads / xcds (row, head) pairs in row
    order, so a request's rows are selected on the XCD whose L2 the scorer's
    XCD placement wrote its score rows from; a grid that does not divide keeps
    the plain order. Only the placement changes, not an output."""
    seg = wave_segment(topk, columns)  # a wave's survivors
    K = topk
    PPB = pages_per_block
    BPS = block_page_stride
    NKV = heads
    fill = K * PPB  # a table row: topk blocks of PPB pages
    name = f"index_select_decode_h{heads}_q{query_len}_k{K}_c{columns}" + (
        f"_emit{PPB}x{BPS}" if emit else ""
    )
    name += ("_cr" if cut_rank else "") + ("_ac" if compact else "")
    name += f"_x{xcds}" if xcds > 1 else ""

    @fx.struct
    class SharedStorage:
        # the score row (fp32 bits) + a scratch slot for the columns past the
        # row's last step
        sc: fx.Array[fx.Int32, columns + 16, 16]
        surv: fx.Array[fx.Int64, WAVES * seg, 16]
        out: fx.Array[fx.Int32, WAVE, 16]
        cuts: fx.Array[fx.Int64, 4, 16]  # each wave's cut
        counts: fx.Array[fx.Int32, 4, 16]  # each wave's survivors

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def index_select_kernel(
        arg_score: fx.Pointer,  # [heads, >= rows, plane_columns] f32
        arg_len: fx.Pointer,  # [batch] i32
        arg_bt: fx.Pointer,  # [batch, >= max_block] i32 (emit only)
        arg_idx: fx.Pointer,  # [heads, >= rows, topk] i32
        arg_sbt: fx.Pointer,  # [rows * heads, topk * PPB] i32 (emit only)
        arg_sctx: fx.Pointer,  # [rows * heads] i32 (emit only)
        i32_s_head: fx.Int32,
        i32_s_row: fx.Int32,
        i32_bt_stride: fx.Int32,
        i32_ti_head: fx.Int32,
        i32_ti_row: fx.Int32,
        i32_sbt_row: fx.Int32,
        i32_max_block: fx.Int32,
        i32_init: fx.Int32,
        i32_local: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid % WAVE
        # Raw readfirstlane: the wave id is wave-uniform (an SGPR), which fx
        # cannot state about a value derived from the thread id.
        wave = fx.Int32(rocdl.readfirstlane(T.i32, fx.as_ir_value(tid // WAVE)))
        row = fx.Int32(gpu.block_id("x"))
        h = fx.Int32(gpu.block_id("y"))
        zero = fx.Int32(0)
        if const_expr(xcds > 1):  # XCD placement (see the builder)
            pairs = fx.Int32(gpu.grid_dim.x) * NKV
            per = pairs // xcds
            g = row + fx.Int32(gpu.grid_dim.x) * h
            p = (g % xcds) * per + g // xcds
            even = per * xcds == pairs
            row = even.select(p // NKV, row)
            h = even.select(p % NKV, h)
        b = row // query_len
        t = row - b * query_len

        length = fx.Int32(fx.recast_iter(fx.Int32, arg_len)[b])
        prefix = length - query_len
        causal_len = prefix + t + 1
        # (prefix + t + 128) // 128: never negative (seq_len >= 0, query_len < 128)
        valid = (prefix + t + BLOCK) >> BLOCK_SHIFT
        n = (valid < i32_max_block).select(valid, i32_max_block)
        local_start = n - i32_local
        local_start = (local_start < zero).select(zero, local_start)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        sc_base = fx.Int64(fx.ptrtoint(lds.sc.ptr))
        sc = fx.recast_iter(fx.Int32, lds.sc.ptr)
        surv = fx.recast_iter(fx.Int64, lds.surv.ptr)
        out = fx.recast_iter(fx.Int32, lds.out.ptr)
        cuts = fx.recast_iter(fx.Int64, lds.cuts.ptr)
        counts = fx.recast_iter(fx.Int32, lds.counts.ptr)
        if const_expr(compact):
            if tid == zero:
                counts[0] = zero  # the survivor count (the copy barrier orders it)

        # ---- 1. the live row into LDS, whole steps -------------------------
        steps = (n + (STEP - 1)) // STEP
        s_row = fx.Int64(fx.ptrtoint(arg_score)) + 4 * (
            fx.Int64(h) * fx.Int64(i32_s_head) + fx.Int64(row) * fx.Int64(i32_s_row)
        )
        for v in range(wave, steps, WAVES):
            off = fx.Int64((fx.Int32(v) * WAVE + lane) * (4 * COL_STEP))
            # Raw ROCDL: per-lane 16 B async copies to each lane's own LDS
            # slot (fx.copy's tile atoms take whole tiles, not a row's prefix).
            rocdl.global_load_async_to_lds_b128(
                create_llvm_ptr(s_row + off, address_space=1),
                create_llvm_ptr(sc_base + off, address_space=3),
                0,
            )
            # Raw s_wait_asynccnt (here and below): the async-copy counter is
            # not modelled by fx; at most ASYNC_CAP copies in flight.
            rocdl.s_wait_asynccnt(ASYNC_CAP)
        rocdl.s_wait_asynccnt(0)
        gpu.barrier()  # every wave's copies have landed

        def col_of(v, u):
            """Thread tid's u-th column of step v (blocks tid, tid + THREADS, ...)."""
            return (fx.Int32(v) * COL_STEP + u) * THREADS + tid

        def lds_slot(col):
            """The LDS slot of a column: the waves step past the plane's
            columns, which all share a scratch slot (never a live column's:
            their keys are masked, and their in-place writes must not land on
            a column another thread converts)."""
            return (col < columns).select(col, fx.Int32(columns))

        def key64(col, ordered):
            live = col < n
            key = (
                fx.Int64(KEY_LIVE)
                | ((fx.Int64(ordered) & fx.Int64(0xFFFFFFFF)) << 16)
                | fx.Int64(col + 1)
            )
            return live.select(key, fx.Int64(0))

        def ordered_of(col, raw):
            """The block's pinned score (``raw``: its fp32 bits) in the key's
            32-bit order."""
            live = col < n
            s = raw.bitcast(fx.Float32)
            s = (live & (col < i32_init)).select(fx.Float32(INIT_PIN), s)
            s = (live & (col >= local_start)).select(fx.Float32(LOCAL_PIN), s)
            bits = s.bitcast(fx.Int32)
            bits = (bits == fx.Int32(-(1 << 31))).select(zero, bits)
            ordered = (bits < zero).select(
                bits ^ fx.Int32(-1), bits ^ fx.Int32(-(1 << 31))
            )
            is_nan = (bits & fx.Int32(0x7FFFFFFF)) > fx.Int32(0x7F800000)
            return is_nan.select(zero, ordered)

        # ---- 2. each lane's chunk maximum ----------------------------------
        lane_max = fx.Int64(0)
        vsteps = (n + (COL_STEP * THREADS - 1)) // (COL_STEP * THREADS)
        for v in range(zero, vsteps):
            # the step's four scores first (a store to the shared scratch slot
            # would otherwise order each load behind the last store)
            cols = [col_of(v, u) for u in range_constexpr(COL_STEP)]
            raws = [fx.Int32(sc[lds_slot(c)]) for c in cols]
            for u in range_constexpr(COL_STEP):
                col = cols[u]
                ordered = ordered_of(col, raws[u])
                # in place: pass 2 reads back the order, not the score (each
                # thread only its own columns)
                sc[lds_slot(col)] = ordered
                k = key64(col, ordered)
                lane_max = (k > lane_max).select(k, lane_max)

        # ---- 3. cut: the topk-th largest chunk maximum ---------------------
        # Raw ballot (here and below): the lanes' predicate as a wave mask; raw
        # mbcnt_lo (below): the mask's bits under each lane, its place in a
        # compaction. fx has neither cross-lane operation.
        cut = fx.Int64(0)
        if const_expr(cut_rank):
            # the topk-th largest of the wave's 32 maxima: the least maximum
            # with fewer than topk others above it
            m_lo = fx.Int32(lane_max)
            m_hi = fx.Int32(lane_max >> 32)
            above = zero
            for u in range_constexpr(WAVE):
                # Raw readlane: a wave-uniform broadcast of lane u's maximum.
                p_lo = fx.Int32(
                    rocdl.readlane(
                        T.i32, fx.as_ir_value(m_lo), fx.as_ir_value(fx.Int32(u))
                    )
                )
                p_hi = fx.Int32(
                    rocdl.readlane(
                        T.i32, fx.as_ir_value(m_hi), fx.as_ir_value(fx.Int32(u))
                    )
                )
                peer = (fx.Int64(p_hi) << 32) | (fx.Int64(p_lo) & fx.Int64(0xFFFFFFFF))
                above = above + (peer > lane_max).select(fx.Int32(1), zero)
            cand = (above < K).select(lane_max, fx.Int64(1 << 62))
            for d in range_constexpr(5):
                o_lo = fx.Int32(cand).shuffle_xor(1 << d, WAVE)
                o_hi = fx.Int32(cand >> 32).shuffle_xor(1 << d, WAVE)
                other = (fx.Int64(o_hi) << 32) | (fx.Int64(o_lo) & fx.Int64(0xFFFFFFFF))
                cand = (other < cand).select(other, cand)
            cut = cand
        for bit in range_constexpr(0 if cut_rank else KEY_BITS):
            probe = cut | fx.Int64(1 << (KEY_BITS - 1 - bit))
            hits = fx.Int32(rocdl.ballot(T.i32, fx.as_ir_value(lane_max >= probe)))
            cut = (fx.Int32(fx.ctpop(hits)) >= K).select(probe, cut)
        # the row's cut: the largest of the waves' own (each a floor)
        if lane == zero:
            cuts[wave] = cut
        gpu.barrier()
        for w in range_constexpr(WAVES):
            c_w = fx.Int64(cuts[w])
            cut = (c_w > cut).select(c_w, cut)
        chosen = lane_max >= cut

        # ---- 4. the chosen chunks' blocks at or above the cut -> LDS -------
        count = zero
        base = wave * seg
        if const_expr(compact):
            # one list for the row (see the builder)
            ctr = create_llvm_ptr(
                fx.Int64(fx.ptrtoint(lds.counts.ptr)), address_space=3
            )
            for v in range(zero, vsteps):
                cols = [col_of(v, u) for u in range_constexpr(COL_STEP)]
                orders = [fx.Int32(sc[lds_slot(c)]) for c in cols]
                ks = [key64(cols[u], orders[u]) for u in range_constexpr(COL_STEP)]
                keeps = [
                    (ks[u] >= cut) & (ks[u] != fx.Int64(0))
                    for u in range_constexpr(COL_STEP)
                ]
                before = [zero]
                for u in range_constexpr(COL_STEP):
                    before.append(before[-1] + keeps[u].select(fx.Int32(1), zero))
                at = zero
                if before[COL_STEP] > zero:
                    # Raw LLVM atomicrmw add (ds_add_rtn_u32): fx's atomics do
                    # not return the old value.
                    at = fx.Int32(
                        _llvm.atomicrmw(
                            _llvm.AtomicBinOp.add,
                            ctr,
                            fx.as_ir_value(before[COL_STEP]),
                            _llvm.AtomicOrdering.monotonic,
                            syncscope="workgroup",
                        )
                    )
                for u in range_constexpr(COL_STEP):
                    if keeps[u]:
                        surv[at + before[u]] = ks[u]
        for v in range(zero, zero if compact else vsteps):
            # the step's four orders first: one LDS round trip a step
            cols = [col_of(v, u) for u in range_constexpr(COL_STEP)]
            orders = [fx.Int32(sc[lds_slot(c)]) for c in cols]
            for u in range_constexpr(COL_STEP):
                col = cols[u]
                k = key64(col, orders[u])
                keep = chosen & (k >= cut) & (k != fx.Int64(0))
                mask = fx.Int32(rocdl.ballot(T.i32, fx.as_ir_value(keep)))
                below = fx.Int32(
                    rocdl.mbcnt_lo(T.i32, fx.as_ir_value(mask), fx.as_ir_value(zero))
                )
                if keep:
                    surv[base + count + below] = k
                count = count + fx.Int32(fx.ctpop(mask))
        # Raw s_wait_dscnt: lanes read what other lanes wrote (one wave, LDS in
        # order; the wait keeps the compiler from reordering across it).
        rocdl.s_wait_dscnt(0)
        if const_expr(not compact):
            if lane == zero:
                counts[wave] = count
        gpu.barrier()
        # survivor i of the row: wave w's j-th at w * seg + j, the waves'
        # counts end to end (one list: compact)
        ends = []
        total = zero
        for w in range_constexpr(1 if compact else WAVES):
            total = total + fx.Int32(counts[w])
            ends.append(total)
        count = total

        def surv_at(i):
            """Survivor i's key (0 past the count)."""
            at = i
            for w in range_constexpr(0 if compact else WAVES - 1):
                at = (i >= ends[w]).select(i - ends[w] + (w + 1) * seg, at)
            at = (i < count).select(at, zero)
            return (i < count).select(fx.Int64(surv[at]), fx.Int64(0))

        # ---- 5. rank: survivors with a larger key; rank < topk is the slot --
        for i0 in range(zero, count, THREADS):
            mine_i = fx.Int32(i0) + tid
            mine = surv_at(mine_i)
            place = zero
            for j0 in range(zero, count, WAVE):
                other = surv_at(fx.Int32(j0) + lane)
                o_lo = fx.Int32(other)
                o_hi = fx.Int32(other >> 32)
                for u in range_constexpr(WAVE):
                    # Raw readlane: a wave-uniform broadcast of lane u's key.
                    lo = fx.Int32(
                        rocdl.readlane(
                            T.i32, fx.as_ir_value(o_lo), fx.as_ir_value(fx.Int32(u))
                        )
                    )
                    hi = fx.Int32(
                        rocdl.readlane(
                            T.i32, fx.as_ir_value(o_hi), fx.as_ir_value(fx.Int32(u))
                        )
                    )
                    peer = (fx.Int64(hi) << 32) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))
                    place = place + (peer > mine).select(fx.Int32(1), zero)
            if (mine_i < count) & (place < K):
                out[place] = fx.Int32(mine & fx.Int64(0xFFFF)) - 1
        rocdl.s_wait_dscnt(0)
        gpu.barrier()  # every wave's slots are written

        # ---- 6. top-k ids (lane = slot), then the emit ---------------------
        # pointers bound outside the (wave 0) branch below
        ti = fx.recast_iter(fx.Int32, arg_idx)
        bt = fx.recast_iter(fx.Int32, arg_bt)
        sbt = fx.recast_iter(fx.Int32, arg_sbt)
        sctx = fx.recast_iter(fx.Int32, arg_sctx)
        if wave == zero:
            n_sel = (n < K).select(n, fx.Int32(K))
            slot_live = lane < n_sel
            blk = slot_live.select(
                fx.Int32(out[(lane < K).select(lane, zero)]), fx.Int32(-1)
            )
            if lane < K:
                ti[
                    fx.Int64(h) * fx.Int64(i32_ti_head)
                    + fx.Int64(row) * fx.Int64(i32_ti_row)
                    + fx.Int64(lane)
                ] = blk

            if const_expr(emit):
                self_blk = (
                    (causal_len > zero).select(causal_len - 1, zero)
                ) >> BLOCK_SHIFT
                # a pad row (causal_len <= 0) has no key: no slot, context 0
                ok = (blk >= zero) & (blk <= self_blk) & (causal_len > zero)
                is_tail = ok & (blk == self_blk)
                is_full = ok & (blk < self_blk)
                full_mask = fx.Int32(rocdl.ballot(T.i32, fx.as_ir_value(is_full)))
                n_full = fx.Int32(fx.ctpop(full_mask))
                n_valid = fx.Int32(
                    fx.ctpop(fx.Int32(rocdl.ballot(T.i32, fx.as_ir_value(ok))))
                )
                has_tail = (
                    fx.Int32(rocdl.ballot(T.i32, fx.as_ir_value(is_tail))) != zero
                )
                earlier = fx.Int32(
                    rocdl.mbcnt_lo(
                        T.i32, fx.as_ir_value(full_mask), fx.as_ir_value(zero)
                    )
                )
                slot = is_full.select(earlier, n_full)
                page = zero
                if ok:
                    page = fx.Int32(
                        bt[fx.Int64(b) * fx.Int64(i32_bt_stride) + fx.Int64(blk)]
                    )
                base_phys = page * (BPS * NKV) + h
                erow = fx.Int64(row * NKV + h)
                row_base = erow * fx.Int64(i32_sbt_row)
                if ok:
                    for j in range_constexpr(PPB):
                        sbt[row_base + fx.Int64(slot * PPB + j)] = base_phys + j * NKV
                for w in range_constexpr(-(-fill // WAVE)):
                    off = lane + w * WAVE
                    if (off < fill) & (off >= n_valid * PPB):
                        sbt[row_base + fx.Int64(off)] = zero
                tail_tokens = causal_len - self_blk * BLOCK
                with_tail = n_full * BLOCK + tail_tokens
                no_tail = n_valid * BLOCK
                no_tail = (no_tail < causal_len).select(no_tail, causal_len)
                ctx = has_tail.select(with_tail, no_tail)
                ctx = (ctx < zero).select(zero, ctx)
                if lane == zero:
                    sctx[erow] = ctx

    @flyc.jit
    def launch(
        arg_score: fx.Pointer,
        arg_len: fx.Pointer,
        arg_bt: fx.Pointer,
        arg_idx: fx.Pointer,
        arg_sbt: fx.Pointer,
        arg_sctx: fx.Pointer,
        i32_s_head: fx.Int32,
        i32_s_row: fx.Int32,
        i32_bt_stride: fx.Int32,
        i32_ti_head: fx.Int32,
        i32_ti_row: fx.Int32,
        i32_sbt_row: fx.Int32,
        i32_max_block: fx.Int32,
        i32_init: fx.Int32,
        i32_local: fx.Int32,
        i32_rows: fx.Int32,
        stream: fx.Stream,
    ):
        index_select_kernel(
            arg_score,
            arg_len,
            arg_bt,
            arg_idx,
            arg_sbt,
            arg_sctx,
            i32_s_head,
            i32_s_row,
            i32_bt_stride,
            i32_ti_head,
            i32_ti_row,
            i32_sbt_row,
            i32_max_block,
            i32_init,
            i32_local,
        ).launch(
            grid=(fx.Int64(i32_rows), heads, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch
