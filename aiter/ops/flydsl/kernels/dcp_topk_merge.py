# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL DCP decode TopK merge: global threshold select + owned-slot emit."""

# mypy: allow-untyped-defs

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import (
    Array,
    Int32,
    const_expr,
    gpu,
    range_constexpr,
)

from .kernels_common import atomic_add_i32, uint32_to_int32
from .topk.topk_common import _warp_inclusive_prefix_i32

_RADIX_BITS = 8
_RADIX_MASK = (1 << _RADIX_BITS) - 1
_RADIX_SIGN_BIT = 1 << (_RADIX_BITS - 1)
_NUM_RADIX_PASSES = 32 // _RADIX_BITS
# Sentinel for out-of-range candidate slots: sorts below every real ord value.
_INT32_MIN = -(1 << 31)
# Pack (above, equal) counts into one i32 for a single block scan. The select
# kernel scans whole-plane totals, so both fields are bounded by k_loc: `above`
# sits in bits 16..30 and must stay below 2^15, which the wrapper checks.
_PACK_SHIFT = 16
_PACK_MASK = (1 << _PACK_SHIFT) - 1
_MAX_K_LOC = 1 << (31 - _PACK_SHIFT)
_N_HIST_BINS = 1 << _RADIX_BITS
# One workgroup per row. The select kernel is latency-bound: a row is one
# workgroup and a decode batch fills only a fraction of the CUs, so a call costs
# one workgroup's serial chain. 1024 threads (16 waves on wave64) cut every
# per-thread loop 4x against 256 threads: 16 instead of 64 radix steps per pass
# at n_cand = 16384, and one emit scan instead of k_loc / 256.
_SELECT_THREADS = 1024
# The pack kernel copies a few hundred slots per row; 256 threads are plenty.
_PACK_THREADS = 256
# Lane-replicated LDS histograms: lane l adds into copy l % _HIST_REPLICAS.
# Real indexer scores are narrow (the union of W per-rank upper tails), so one
# or two 8-bit buckets hold most of a row, and with a single histogram every
# lane of a wave hits the same LDS word. The copies sit _HIST_STRIDE words
# apart, and 257 == 1 mod 64 (the LDS bank count on gfx942/gfx950), so the
# copies of one bin are in different banks. kernels/topk/radix_topk_one_block.py
# replicates its first-pass histogram for the same reason.
_HIST_REPLICAS = 16
_HIST_STRIDE = _N_HIST_BINS + 1
_HIST_WORDS = _HIST_REPLICAS * _HIST_STRIDE
# The wave width is a build parameter: wave64 on gfx942/gfx950, wave32 on
# gfx1250. Block sizes stay fixed, so wave32 runs twice the waves.
_WAVE_SIZES = (32, 64)
# Threads 0.._N_HIST_BINS-1 each own one bin in the bucket pick.
assert _SELECT_THREADS >= _N_HIST_BINS
# _block_exclusive_prefix_i32 scans the wave totals with one wave.
assert _SELECT_THREADS // min(_WAVE_SIZES) <= min(_WAVE_SIZES)


def _f32_to_ord(val):
    """Order-preserving float32 -> int32 map, with NaN forced to the bottom.

    NaN maps to INT32_MIN, the same ordinal -inf gets, so a NaN score loses the
    global threshold comparison instead of winning it. The reference model
    treats every non-finite value as -inf (torch.isfinite), and a disagreement
    here is not a crash: a NaN that sorts to the top steals a real candidate's
    slot and silently changes which rank owns that KV.
    """
    bits = val.bitcast(Int32)
    ords = bits ^ ((bits >> fx.Int32(31)) & fx.Int32(0x7FFFFFFF))
    abs_bits = bits & fx.Int32(0x7FFFFFFF)
    is_nan = fx.Uint32(abs_bits) > 0x7F800000
    return is_nan.select(fx.Int32(uint32_to_int32(0x80000000)), ords)


def _make_storage(hist_words, num_waves):
    @fx.struct
    class Storage:
        bins: Array[Int32, hist_words, 16]
        scan: Array[Int32, num_waves + 1, 16]
        # select: 0=prefix 1=mask 2=remaining_k; pack: 0=dst
        acc: Array[Int32, 5, 4]

    return Storage


@flyc.jit
def _block_exclusive_prefix_i32(
    val, scan, tid, WAVE_SIZE: fx.Constexpr[int], NUM_WAVES: fx.Constexpr[int]
):
    """Each thread's exclusive prefix sum of `val` across the block, and the total.

    `scan` holds NUM_WAVES + 1 int32 in LDS. NUM_WAVES <= WAVE_SIZE, so wave 0
    scans the wave totals in one pass.
    """
    lane = tid % fx.Int32(WAVE_SIZE)
    warp = tid // fx.Int32(WAVE_SIZE)
    inclusive = _warp_inclusive_prefix_i32(val, lane, WAVE_SIZE)
    exclusive = inclusive - val
    if lane == fx.Int32(WAVE_SIZE - 1):
        scan[warp] = inclusive
    gpu.barrier()
    if warp == 0:
        wv = fx.Int32(0)
        if lane < fx.Int32(NUM_WAVES):
            wv = scan[lane]
        wi = _warp_inclusive_prefix_i32(wv, lane, WAVE_SIZE)
        if lane < fx.Int32(NUM_WAVES):
            scan[lane] = wi - wv
        if lane == fx.Int32(NUM_WAVES - 1):
            scan[NUM_WAVES] = wi
    gpu.barrier()
    res = scan[warp] + exclusive
    tot = scan[NUM_WAVES]
    # Trailing barrier: without it a fast wave entering the *next* call would
    # execute `scan[warp] = inclusive` above while a slow wave is still reading
    # this call's results, corrupting the totals. Every call site is in uniform
    # control flow, so every thread reaches every barrier.
    gpu.barrier()
    return res, tot


def build_dcp_topk_merge_module(
    n_cand, k_loc, topk_tokens, page_size, world_size, wave_size
):
    if wave_size not in _WAVE_SIZES:
        raise ValueError(f"wave size must be 32 or 64, got {wave_size}")
    if k_loc >= _MAX_K_LOC:
        raise ValueError(f"k_loc must be below {_MAX_K_LOC}, got {k_loc}")
    num_waves = _SELECT_THREADS // wave_size
    pack_waves = _PACK_THREADS // wave_size
    steps = (n_cand + _SELECT_THREADS - 1) // _SELECT_THREADS
    # Own plane: each thread owns `own_per` CONTIGUOUS plane positions, so one
    # block scan over per-thread totals gives every candidate's plane-order
    # write offset.
    own_per = (k_loc + _SELECT_THREADS - 1) // _SELECT_THREADS
    pack_steps = (k_loc + _PACK_THREADS - 1) // _PACK_THREADS
    # Clamp to the candidate count: with topk_tokens > n_cand the radix select
    # can never satisfy `above + cnt >= rem`, would leave the threshold at 0 (the
    # ord of +0.0) and silently emit a wrong set. Clamping degenerates the
    # selection to "take everything", which matches the documented expected
    # total min(topk, world * k_loc).
    take = min(topk_tokens, n_cand)

    @flyc.kernel(known_block_size=[_SELECT_THREADS, 1, 1])
    def select_kernel(
        gathered_scores: fx.Tensor,
        local_idx: fx.Tensor,
        block_table: fx.Tensor,
        staging: fx.Tensor,
        owned_counts: fx.Tensor,
        rank: fx.Int32,
    ):
        row = fx.block_idx.x
        tid = fx.thread_idx.x
        lane = tid % fx.Int32(wave_size)
        row_sc = fx.slice(gathered_scores, (row, None))
        row_local = fx.slice(local_idx, (row, None))
        row_bt = fx.slice(block_table, (row, None))
        row_stage = fx.slice(staging, (row, None))
        base = rank * fx.Int32(k_loc)

        # Own-plane inputs first, so the emit at the end waits on no global
        # load. local_idx is issued before the row loads below, which lets the
        # block_table gather after radix pass 0 find it already in registers.
        # Padding (j < 0) and t >= k_loc both become j = -1: dead.
        own_j = fx.make_rmem_tensor(own_per, Int32)
        own_ord = fx.make_rmem_tensor(own_per, Int32)
        own_slot = fx.make_rmem_tensor(own_per, Int32)
        for e in range_constexpr(own_per):
            t = tid * fx.Int32(own_per) + fx.Int32(e)
            in_range = t < fx.Int32(k_loc)
            safe_t = in_range.select(t, fx.Int32(0))
            own_j[e] = in_range.select(row_local[safe_t], fx.Int32(-1))
            own_ord[e] = _f32_to_ord(row_sc[base + safe_t])

        # Stage the whole row's candidates in registers, converted to ord space
        # once. The four radix passes and the prior-equal sweep all re-scan
        # these same values; reading them from global each time cost 4 x n_cand
        # loads whose latency dominated the kernel (the data is only 64 KB per
        # row -- this was never bandwidth-bound).
        ords_reg = fx.make_rmem_tensor(steps, Int32)
        for step in range_constexpr(steps):
            c = step * _SELECT_THREADS + tid
            in_cand = c < fx.Int32(n_cand)
            ords_reg[step] = in_cand.select(
                _f32_to_ord(row_sc[in_cand.select(c, fx.Int32(0))]),
                fx.Int32(_INT32_MIN),
            )

        storage = fx.SharedAllocator().allocate(_make_storage(_HIST_WORDS, num_waves))
        s_hist = storage.bins.peek().view(fx.make_layout(_HIST_WORDS, 1))
        s_scan = storage.scan.peek().view(fx.make_layout(num_waves + 1, 1))
        s_acc = storage.acc.peek().view(fx.make_layout(5, 1))
        # This lane's histogram copy.
        replica_off = (lane % fx.Int32(_HIST_REPLICAS)) * fx.Int32(_HIST_STRIDE)

        if tid == 0:
            s_acc[0] = 0
            s_acc[1] = 0
            s_acc[2] = fx.Int32(take)
        gpu.barrier()

        # 4 radix passes, entirely inside this block.
        for byte_pos in range_constexpr(_NUM_RADIX_PASSES):
            shift = (_NUM_RADIX_PASSES - 1 - byte_pos) * _RADIX_BITS
            xor_val = _RADIX_SIGN_BIT if byte_pos == 0 else 0
            for hi in range_constexpr(
                (_HIST_WORDS + _SELECT_THREADS - 1) // _SELECT_THREADS
            ):
                b = tid + hi * _SELECT_THREADS
                if b < _HIST_WORDS:
                    s_hist[b] = 0
            gpu.barrier()

            prefix = s_acc[0]
            dmask = s_acc[1]
            for step in range_constexpr(steps):
                c = step * _SELECT_THREADS + tid
                if c < fx.Int32(n_cand):
                    ords = ords_reg[step]
                    keep = fx.Int32(1) if const_expr(byte_pos == 0) else fx.Int32(0)
                    if const_expr(byte_pos == 0):
                        pass
                    else:
                        keep = ((ords & dmask) == prefix).select(
                            fx.Int32(1), fx.Int32(0)
                        )
                    if keep != 0:
                        bv = (
                            (ords >> fx.Int32(shift)) & fx.Int32(_RADIX_MASK)
                        ) ^ fx.Int32(xor_val)
                        atomic_add_i32(s_hist, 1, replica_off + bv, "workgroup")

            if const_expr(byte_pos == 0):
                # block_table gather for every live own candidate, issued here
                # so its latency hides behind passes 1..3. A live j is a real
                # local KV position, so j // page_size is in range; a dead one
                # reads entry 0 and is never stored.
                for e in range_constexpr(own_per):
                    j = own_j[e]
                    jj = (j >= fx.Int32(0)).select(j, fx.Int32(0))
                    own_slot[e] = row_bt[jj // fx.Int32(page_size)] * fx.Int32(
                        page_size
                    ) + (jj % fx.Int32(page_size))
            gpu.barrier()

            # Threads 0..255 own bins 255..0 (descending); the other threads
            # carry 0 and sit after every real bin in the scan, so they never
            # hit. A bin's count is the sum of its replicas.
            in_bins = tid < fx.Int32(_N_HIST_BINS)
            sel = fx.Int32(_N_HIST_BINS - 1) - tid
            sel_safe = in_bins.select(sel, fx.Int32(0))
            cnt_all = fx.Int32(0)
            for r in range_constexpr(_HIST_REPLICAS):
                cnt_all = cnt_all + s_hist[sel_safe + fx.Int32(r * _HIST_STRIDE)]
            cnt = in_bins.select(cnt_all, fx.Int32(0))
            above, _tot = _block_exclusive_prefix_i32(
                cnt, s_scan, tid, wave_size, num_waves
            )
            rem = s_acc[2]
            # Every thread reads `rem` above, but only the thread whose bucket
            # holds the k-th element writes it below. Without this barrier a
            # fast writer can update s_acc[2] while a slow thread is still
            # reading it; the slow thread then tests the hit condition against
            # the NEW remaining_k, can spuriously satisfy it, and writes a
            # second wrong bucket into s_acc[0] -- a corrupted threshold.
            gpu.barrier()
            if above < rem and above + cnt >= rem:
                actual = sel ^ fx.Int32(xor_val)
                s_acc[0] = prefix | (actual << fx.Int32(shift))
                s_acc[1] = dmask | fx.Int32(uint32_to_int32(_RADIX_MASK << shift))
                s_acc[2] = rem - above
            gpu.barrier()

        threshold = s_acc[0]
        remaining_k = s_acc[2]

        # Count equal-threshold candidates from all planes before this rank
        # (flat positions 0 .. rank*k_loc - 1), live or not: the other planes
        # carry no liveness signal. Among the remaining_k equal slots allowed
        # globally, this many are already claimed by earlier ranks. Only the
        # total is needed, so accumulate in registers and reduce once.
        prior_eq_local = fx.Int32(0)
        for step in range_constexpr(steps):
            c = step * _SELECT_THREADS + tid
            in_cand = c < fx.Int32(n_cand)
            before_base = in_cand.select(
                (c < base).select(fx.Int32(1), fx.Int32(0)), fx.Int32(0)
            )
            prior_eq_local = prior_eq_local + (before_base != 0).select(
                (ords_reg[step] == threshold).select(fx.Int32(1), fx.Int32(0)),
                fx.Int32(0),
            )
        _, prior_eq_total = _block_exclusive_prefix_i32(
            prior_eq_local, s_scan, tid, wave_size, num_waves
        )

        # Own plane only. Candidates strictly above the threshold are
        # unconditionally in. Live candidates equal to it are admitted in
        # plane order, capped by the room the global selection left after the
        # earlier planes: room = max(remaining_k - prior_eq_total, 0).
        #
        # A kept candidate's staging offset is the number of kept candidates
        # before it in plane order: (aboves before it) + min(equals before it,
        # room). ONE packed (above, equal) scan over per-thread totals gives the
        # counts before each thread; the thread walks its own contiguous
        # positions for the rest.
        packed_thread = fx.Int32(0)
        for e in range_constexpr(own_per):
            live = own_j[e] >= fx.Int32(0)
            o = own_ord[e]
            ab = live.select(
                (o > threshold).select(fx.Int32(1), fx.Int32(0)), fx.Int32(0)
            )
            eq = live.select(
                (o == threshold).select(fx.Int32(1), fx.Int32(0)), fx.Int32(0)
            )
            packed_thread = packed_thread + (ab << fx.Int32(_PACK_SHIFT)) + eq
        pack_before, pack_total = _block_exclusive_prefix_i32(
            packed_thread, s_scan, tid, wave_size, num_waves
        )
        room = remaining_k - prior_eq_total
        room = (room < 0).select(fx.Int32(0), room)
        ab_run = pack_before >> fx.Int32(_PACK_SHIFT)
        eq_run = pack_before & fx.Int32(_PACK_MASK)
        for e in range_constexpr(own_per):
            live = own_j[e] >= fx.Int32(0)
            o = own_ord[e]
            ab = live.select(
                (o > threshold).select(fx.Int32(1), fx.Int32(0)), fx.Int32(0)
            )
            eq = live.select(
                (o == threshold).select(fx.Int32(1), fx.Int32(0)), fx.Int32(0)
            )
            admit_eq = (eq != 0).select(
                (eq_run < room).select(fx.Int32(1), fx.Int32(0)), fx.Int32(0)
            )
            # Equals admitted strictly before this candidate.
            eq_adm_before = (eq_run < room).select(eq_run, room)
            if ab + admit_eq != 0:
                row_stage[ab_run + eq_adm_before] = own_slot[e]
            ab_run = ab_run + ab
            eq_run = eq_run + eq

        if tid == 0:
            ab_total = pack_total >> fx.Int32(_PACK_SHIFT)
            eq_total = pack_total & fx.Int32(_PACK_MASK)
            owned_counts[row] = ab_total + (eq_total < room).select(eq_total, room)

    @flyc.kernel(known_block_size=[_PACK_THREADS, 1, 1])
    def pack_kernel(
        staging: fx.Tensor,
        owned_counts: fx.Tensor,
        out_kv_indices: fx.Tensor,
        out_kv_indptr: fx.Tensor,
        rows_n: fx.Int32,
    ):
        """One block per row: scan the counts, then copy this row's slots.

        The scan used to be its own grid=(1,) kernel walking the rows on a single
        thread. That is O(rows) serial work between two parallel kernels, and it
        showed: 37% of the op's runtime at rows=128 (15.7 of 42.3 us) to prefix-
        sum 128 integers.

        Instead every block recomputes the prefix sum it needs, in parallel. The
        redundancy is real -- rows blocks each scan rows counts -- but a block
        scan over <=256 values is a handful of barriers, and it removes both the
        serial loop and a kernel launch. Only this row's exclusive prefix and the
        running total are needed, so the scan is over a predicate, not a
        materialised array.

        Block 0 also writes out_kv_indptr, which nothing here reads back: each
        block derives its own `dst` locally, so no block waits on another. That
        keeps the kernel free of any cross-block dependency -- the reason this
        could not simply be merged into select_kernel, where `dst` depends on
        every OTHER row's count.
        """
        row = fx.block_idx.x
        tid = fx.thread_idx.x

        storage = fx.SharedAllocator().allocate(_make_storage(16, pack_waves))
        s_scan = storage.scan.peek().view(fx.make_layout(pack_waves + 1, 1))
        s_dst = storage.acc.peek().view(fx.make_layout(5, 1))

        # Exclusive prefix of the counts, chunked so rows > _PACK_THREADS still
        # works -- the caller does not bound rows. Production runs <= 256, a
        # single chunk, but 257 must not silently truncate.
        if tid == 0:
            s_dst[0] = 0
        gpu.barrier()
        base = fx.Int32(0)
        running = fx.Int32(0)
        step_blk = fx.Int32(_PACK_THREADS)
        for _ in range(fx.Int32(0), (rows_n + step_blk - 1) // step_blk, fx.Int32(1)):
            r = base + tid
            cnt = (r < rows_n).select(
                owned_counts[(r < rows_n).select(r, fx.Int32(0))], fx.Int32(0)
            )
            excl, chunk_total = _block_exclusive_prefix_i32(
                cnt, s_scan, tid, wave_size, pack_waves
            )
            # Exactly one thread holds this block's row, and `excl` is a private
            # register -- publish it through LDS so the whole block can address
            # the output. Without this only thread `row` has a correct `dst` and
            # every other thread writes at offset 0.
            if r == row:
                s_dst[0] = running + excl
            # Block 0 publishes the indptr; every other block only needs `dst`.
            if row == 0 and r < rows_n:
                out_kv_indptr[r + fx.Int32(1)] = running + excl + cnt
            running = running + chunk_total
            base = base + step_blk
        if row == 0 and tid == 0:
            out_kv_indptr[0] = 0
        gpu.barrier()
        dst = s_dst[0]

        n = owned_counts[row]
        row_stage = fx.slice(staging, (row, None))
        for step in range_constexpr(pack_steps):
            t = step * _PACK_THREADS + tid
            if t < n:
                out_kv_indices[dst + t] = row_stage[t]

    # Fixed launcher signature: 7 tensors
    @flyc.jit
    def launch(
        gathered_scores: fx.Tensor,
        local_idx: fx.Tensor,
        block_table: fx.Tensor,
        out_kv_indices: fx.Tensor,
        out_kv_indptr: fx.Tensor,
        staging: fx.Tensor,
        owned_counts: fx.Tensor,
        rows_m: fx.Int32,
        rank_i32: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008  framework idiom
    ):
        sel = select_kernel(
            gathered_scores,
            local_idx,
            block_table,
            staging,
            owned_counts,
            rank_i32,
        )
        sel.launch(
            grid=(rows_m, 1, 1),
            block=(_SELECT_THREADS, 1, 1),
            stream=stream,
        )
        pk = pack_kernel(staging, owned_counts, out_kv_indices, out_kv_indptr, rows_m)
        pk.launch(grid=(rows_m, 1, 1), block=(_PACK_THREADS, 1, 1), stream=stream)

    return launch
