# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Single-pass sampled-bound top-k for long fp32 rows on gfx950.

One workgroup handles one row.  A small coalesced sample picks a conservative
top-level radix bucket, one streaming pass compacts every key at or above that
bucket into LDS, and a short radix selection over the compacted candidates
writes the top k.  Rows whose bucket cannot hold k..capacity candidates run the
one-block kernel's two-pass streaming selection instead, so the sample decides
only the speed.
"""

import math
from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, const_expr, gpu, range_constexpr

from ..kernels_common import atomic_add_i32
from .radix_topk_one_block import build_radix_topk_one_block_body
from .topk_common import _f32_to_ord, _load_f32x4, _row_length

_VEC = 4
_BLOCK_THREADS = 1024
_WAVE_SIZE = 64
_MAX_ROW_ELEMENTS = ((1 << 32) - 1) // 4
# 12-bit top-level buckets (sign + exponent + 3 mantissa bits) for the
# candidate selection, reused for its two lower 10-bit levels.
_HIST_BINS = 4096
# The sample bounds the row with a 14-bit bucket (sign + exponent + 6 mantissa
# bits): the finer bucket keeps the compacted candidates within a few keys of
# the sample rank.
_SAMPLE_HIST_BINS = 1 << 14
_SAMPLE_BUCKET_SHIFT = 32 - 14
# Two blocks per CU on gfx950: 160 KiB / 2 = 80 KiB.  The sample histogram,
# the 12-bit selection histogram and the 8000-slot candidate buffer (key +
# column, 8 B each) share one arena; the candidate buffer alone is 62.5 KiB.
_CAND_CAPACITY = 8000
# 2048 keys spread over the row in chunks: the sample is one contiguous load
# per chunk, and the chunk length stays below the sample rank so a sorted
# (or blocked) row is still sampled proportionally.
_SAMPLE_COUNT = 2048
# The bound bucket is the sample at rank E + 5 sqrt(E) + 2 with E = k S / W.
# A bucket holding A of the S samples holds about A W / S row keys with a
# standard deviation of sqrt(A) W / S.  The admission gate keeps 5 standard
# deviations of that count inside the buffer for the sample rank; the kernel
# re-checks the count its own sample measured, which the bucket's width can
# raise, with 3.5.
_SAMPLE_TARGET_SIGMAS = 5.0
_GATE_SIGMAS = 5.0
_BOUND_SIGMAS = 3.5
# The candidates are the T / S fraction of the row the sample rank T bounds.
# Past a quarter of the row the sample read and the LDS selection no longer
# amortize against the two-pass selection, so the gate stops there.
_SAMPLE_TARGET_MAX = _SAMPLE_COUNT // 4
_META_SIZE = 16

_META_CAND_COUNT = 0
_META_CHOOSE_BUCKET = 1
_META_CHOOSE_ABOVE = 2
_META_CHOOSE_COUNT = 3


def _ugt(a, b):
    return arith.cmpi(arith.CmpIPredicate.ugt, a, b)


def _uge(a, b):
    return arith.cmpi(arith.CmpIPredicate.uge, a, b)


def _sample_target(k: int, width: int) -> int:
    """Sample rank whose bucket bounds the k-th largest key."""
    expected = k * _SAMPLE_COUNT / width
    return int(expected + _SAMPLE_TARGET_SIGMAS * math.sqrt(expected)) + 2


@cache
def single_pass_max_k(width: int) -> int:
    """Largest k whose sampled bound keeps within the candidate buffer.

    The sample picks the bucket of the sample at rank
    T = floor(E + 5 sqrt(E)) + 2, E = k S / W.  The row holds about T W / S
    keys at or above that bucket with a standard deviation of sqrt(T) W / S,
    so the buffer holds the candidates while T + 5 sqrt(T) <= capacity S / W,
    and the candidates stay within a quarter of the row while
    T <= S / 4.
    """
    limit = _CAND_CAPACITY * _SAMPLE_COUNT / width
    t_max = ((-_GATE_SIGMAS + math.sqrt(_GATE_SIGMAS**2 + 4.0 * limit)) / 2.0) ** 2
    t_max = min(t_max, float(_SAMPLE_TARGET_MAX))
    lo, hi = 0, _CAND_CAPACITY
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _sample_target(mid, width) <= t_max:
            lo = mid
        else:
            hi = mid - 1
    return lo


def single_pass_max_width() -> int:
    return 1 << 18


@cache
def build_single_pass_topk_module(
    k: int,
    *,
    is_decode: bool = False,
    wave_size: int = _WAVE_SIZE,
    cache_modifier: int = 2,
):
    """Build the gfx950 single-pass selector for one top-k value."""
    if k <= 0:
        raise ValueError("k must be positive")
    block_threads = _BLOCK_THREADS
    if wave_size != _WAVE_SIZE:
        raise ValueError("the single-pass gfx950 selector takes wave64")
    if _SAMPLE_COUNT % block_threads:
        raise ValueError("sample count must cover whole blocks")
    samples_per_thread = _SAMPLE_COUNT // block_threads
    if k > _CAND_CAPACITY:
        raise ValueError("k exceeds the single-pass candidate capacity")

    block_scan = fx.coop.BlockScan[fx.Int32, block_threads]
    one_block_storage, run_one_block_body = build_radix_topk_one_block_body(
        k,
        block_threads,
        wave_size=wave_size,
        arch="gfx950",
        sampled_bound=False,
    )

    @fx.struct
    class SampleStorage:
        histogram: fx.Array[fx.Int32, _SAMPLE_HIST_BINS, 16]

    @fx.struct
    class SelectStorage:
        histogram: fx.Array[fx.Int32, _HIST_BINS, 16]
        candidate_keys: fx.Array[fx.Int32, _CAND_CAPACITY, 16]
        candidate_cols: fx.Array[fx.Int32, _CAND_CAPACITY, 16]

    # The sample histogram, the candidate buffer and the one-block kernel's
    # streaming-selection storage are never live at the same time; they share
    # one 80 KiB arena so two blocks stay resident per CU.
    @fx.union
    class ArenaStorage:
        sample: SampleStorage
        select: SelectStorage
        one_block: one_block_storage

    @fx.struct
    class SharedStorage:
        arena: ArenaStorage
        metadata: fx.Array[fx.Int32, _META_SIZE, 16]
        scan: block_scan.SharedStorage

    kernel_name = (
        f"radix_topk_single_pass_{'decode' if is_decode else 'prefill'}"
        f"_k{k}_b{block_threads}_w{wave_size}_c{cache_modifier}"
    )

    @flyc.kernel(name=kernel_name, known_block_size=[block_threads, 1, 1])
    def radix_topk_single_pass_kernel(
        input: fx.Tensor,
        row_starts: fx.Tensor,
        row_ends: fx.Tensor,
        indices: fx.Tensor,
        width: fx.Int32,
    ):
        tid = fx.thread_idx.x
        zero = fx.Int32(0)
        one = fx.Int32(1)
        top_k = fx.Int32(k)
        block_size = fx.Int32(block_threads)
        vec_width = fx.Int32(_VEC)
        capacity = fx.Int32(_CAND_CAPACITY)
        sign_bit = fx.Int32(-2147483648)

        storage = fx.SharedAllocator().allocate(SharedStorage)
        sample_hist = storage.arena.sample.histogram.peek().view(
            fx.make_layout(_SAMPLE_HIST_BINS, 1)
        )
        select = storage.arena.select
        hist = select.histogram.peek().view(fx.make_layout(_HIST_BINS, 1))
        cand_keys = select.candidate_keys.peek().view(fx.make_layout(_CAND_CAPACITY, 1))
        cand_cols = select.candidate_cols.peek().view(fx.make_layout(_CAND_CAPACITY, 1))
        meta = storage.metadata.peek().view(fx.make_layout(_META_SIZE, 1))
        scan = storage.scan.peek()

        row = fx.Int32(fx.block_idx.x)
        if const_expr(is_decode):
            row_start = zero
            row_len = _row_length(row, row_ends, width, 1, False)
        else:
            row_start = row_starts[row]
            row_end = row_ends[row]
            row_len = row_end - row_start
            row_len = (row_len < zero).select(zero, row_len)

        physical_row = fx.slice(input, (row, None))
        row_iter = fx.add_offset(fx.get_iter(physical_row), row_start)
        input_row = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                row_iter,
                fx.make_layout(_MAX_ROW_ELEMENTS, 1),
            ),
            num_records_bytes=fx.Int64(row_len) * 4,
        )
        input_vector_tiles = fx.logical_divide(input_row, fx.make_layout(_VEC, 1))
        row_indices = fx.slice(indices, (row, None))

        def ordered_key(value):
            return _f32_to_ord(value) ^ sign_bit

        def bucket_of(key, shift, mask):
            return (key >> shift) & mask

        def clear_hist(hist, bins_per_thread):
            for item in range_constexpr(bins_per_thread):
                hist[tid + fx.Int32(item * block_threads)] = zero
            gpu.barrier()

        def choose_bucket(hist, target, meta, scan, bins_per_thread):
            """Bucket holding the target-th largest histogram entry, the count
            above it and its own count; bins_per_thread consecutive bins per
            thread.  Only the thread holding the target bucket re-reads its
            bins, so a 16-bin thread keeps no bin counts live in registers."""
            first_bin = tid * fx.Int32(bins_per_thread)
            local_total = zero
            for item in range_constexpr(bins_per_thread):
                local_total = local_total + hist[first_bin + fx.Int32(item)]
            exclusive, total = block_scan.exclusive_with_aggregate(
                local_total, fx.ReductionOp.ADD, storage=scan
            )
            target_prefix = total - target
            if (exclusive <= target_prefix) & (exclusive + local_total > target_prefix):
                running = exclusive
                for item in range_constexpr(bins_per_thread):
                    count = hist[first_bin + fx.Int32(item)]
                    inclusive = running + count
                    if (running <= target_prefix) & (inclusive > target_prefix):
                        meta[_META_CHOOSE_BUCKET] = first_bin + fx.Int32(item)
                        meta[_META_CHOOSE_ABOVE] = total - inclusive
                        meta[_META_CHOOSE_COUNT] = count
                    running = inclusive
            gpu.barrier()
            return (
                meta[_META_CHOOSE_BUCKET],
                meta[_META_CHOOSE_ABOVE],
                meta[_META_CHOOSE_COUNT],
            )

        def collect_vector(
            vec_idx,
            values,
            bound,
            meta,
            cand_keys,
            cand_cols,
            capacity,
        ):
            col_base = vec_idx * vec_width
            keys = [ordered_key(values[item]) for item in range_constexpr(_VEC)]
            taken = [
                bucket_of(
                    key,
                    fx.Int32(_SAMPLE_BUCKET_SHIFT),
                    fx.Int32(_SAMPLE_HIST_BINS - 1),
                )
                >= bound
                for key in keys
            ]
            count = (
                taken[0].select(one, zero)
                + taken[1].select(one, zero)
                + taken[2].select(one, zero)
                + taken[3].select(one, zero)
            )
            if count > zero:
                pos = atomic_add_i32(
                    meta, count, fx.Int32(_META_CAND_COUNT), "workgroup"
                )
                for item in range_constexpr(_VEC):
                    if taken[item]:
                        if pos < capacity:
                            cand_keys[pos] = keys[item]
                            cand_cols[pos] = col_base + fx.Int32(item)
                        pos = pos + one

        def collect_row(
            bound,
            row_len,
            input_row,
            input_vector_tiles,
            meta,
            cand_keys,
            cand_cols,
            capacity,
        ):
            full_vector_count = row_len // vec_width
            # Four independent vector loads per iteration keep enough memory
            # parallelism with two resident blocks per CU.
            unroll_stride = block_size * fx.Int32(4)
            unroll_end = (full_vector_count > block_size * fx.Int32(3)).select(
                full_vector_count - block_size * fx.Int32(3), zero
            )
            for offset in range(tid, unroll_end, unroll_stride):
                idx0 = offset
                idx1 = idx0 + block_size
                idx2 = idx1 + block_size
                idx3 = idx2 + block_size
                values0 = _load_f32x4(
                    input_vector_tiles, idx0, cache_modifier=cache_modifier
                )
                values1 = _load_f32x4(
                    input_vector_tiles, idx1, cache_modifier=cache_modifier
                )
                values2 = _load_f32x4(
                    input_vector_tiles, idx2, cache_modifier=cache_modifier
                )
                values3 = _load_f32x4(
                    input_vector_tiles, idx3, cache_modifier=cache_modifier
                )
                collect_vector(
                    idx0, values0, bound, meta, cand_keys, cand_cols, capacity
                )
                collect_vector(
                    idx1, values1, bound, meta, cand_keys, cand_cols, capacity
                )
                collect_vector(
                    idx2, values2, bound, meta, cand_keys, cand_cols, capacity
                )
                collect_vector(
                    idx3, values3, bound, meta, cand_keys, cand_cols, capacity
                )
            n_unroll = (tid < unroll_end).select(
                (unroll_end - one - tid) // unroll_stride + one, zero
            )
            cleanup_offset = tid + n_unroll * unroll_stride
            for offset in range(cleanup_offset, full_vector_count, block_size):
                values = _load_f32x4(
                    input_vector_tiles, offset, cache_modifier=cache_modifier
                )
                collect_vector(
                    offset, values, bound, meta, cand_keys, cand_cols, capacity
                )
            remain_col = full_vector_count * vec_width + tid
            if remain_col < row_len:
                key = ordered_key(input_row[remain_col])
                bucket = bucket_of(
                    key,
                    fx.Int32(_SAMPLE_BUCKET_SHIFT),
                    fx.Int32(_SAMPLE_HIST_BINS - 1),
                )
                if bucket >= bound:
                    pos = atomic_add_i32(
                        meta, one, fx.Int32(_META_CAND_COUNT), "workgroup"
                    )
                    if pos < capacity:
                        cand_keys[pos] = key
                        cand_cols[pos] = remain_col

        def emit_candidates_ge(
            threshold,
            candidate_count,
            meta,
            scan,
            cand_keys,
            cand_cols,
            row_indices,
            row_start,
        ):
            local = zero
            for pos in range(tid, candidate_count, block_size):
                key = cand_keys[pos]
                if _uge(key, threshold):
                    local = local + one
            out_pos, _ = block_scan.exclusive_with_aggregate(
                local, fx.ReductionOp.ADD, storage=scan
            )
            for pos in range(tid, candidate_count, block_size):
                key = cand_keys[pos]
                if _uge(key, threshold):
                    if out_pos < top_k:
                        row_indices[out_pos] = row_start + cand_cols[pos]
                    out_pos = out_pos + one

        def emit_candidates_gt_eq(
            threshold,
            need_equal,
            candidate_count,
            meta,
            scan,
            cand_keys,
            cand_cols,
            row_indices,
            row_start,
        ):
            local_above = zero
            local_equal = zero
            for pos in range(tid, candidate_count, block_size):
                key = cand_keys[pos]
                if _ugt(key, threshold):
                    local_above = local_above + one
                elif key == threshold:
                    local_equal = local_equal + one
            packed = (local_above << fx.Int32(16)) | local_equal
            pref, _ = block_scan.exclusive_with_aggregate(
                packed, fx.ReductionOp.ADD, storage=scan
            )
            above_pos = pref >> fx.Int32(16)
            eq_pos = pref & fx.Int32(0xFFFF)
            for pos in range(tid, candidate_count, block_size):
                key = cand_keys[pos]
                if _ugt(key, threshold):
                    if above_pos < top_k:
                        row_indices[above_pos] = row_start + cand_cols[pos]
                    above_pos = above_pos + one
                elif key == threshold:
                    if eq_pos < need_equal:
                        row_indices[top_k - one - eq_pos] = row_start + cand_cols[pos]
                    eq_pos = eq_pos + one

        def select_candidates(
            candidate_count,
            hist,
            meta,
            scan,
            cand_keys,
            cand_cols,
            row_indices,
            row_start,
        ):
            prefix = zero
            rem = top_k
            done = zero
            threshold = zero
            b = zero
            above = zero
            bcount = zero
            for level in range(zero, fx.Int32(3), one):
                if done == zero:
                    if level == zero:
                        clear_hist(hist, 4)
                        for pos in range(tid, candidate_count, block_size):
                            key = cand_keys[pos]
                            atomic_add_i32(
                                hist,
                                one,
                                bucket_of(key, fx.Int32(20), fx.Int32(4095)),
                                "workgroup",
                            )
                        gpu.barrier()
                        b, above, bcount = choose_bucket(hist, rem, meta, scan, 4)
                    else:
                        prefix_shift = (level == one).select(fx.Int32(20), fx.Int32(10))
                        prefix_mask = (level == one).select(
                            fx.Int32(4095), fx.Int32(0x3FFFFF)
                        )
                        bucket_shift = (level == one).select(fx.Int32(10), zero)
                        clear_hist(hist, 1)
                        for pos in range(tid, candidate_count, block_size):
                            key = cand_keys[pos]
                            active = ((key >> prefix_shift) & prefix_mask) == prefix
                            if active:
                                atomic_add_i32(
                                    hist,
                                    one,
                                    bucket_of(key, bucket_shift, fx.Int32(1023)),
                                    "workgroup",
                                )
                        gpu.barrier()
                        b, above, bcount = choose_bucket(hist, rem, meta, scan, 1)
                    rem = rem - above
                    bits = (level == zero).select(fx.Int32(12), fx.Int32(10))
                    prefix = (prefix << bits) | b
                    final_shift = (level == zero).select(
                        fx.Int32(20),
                        (level == one).select(fx.Int32(10), zero),
                    )
                    threshold = prefix << final_shift
                    done = (bcount == rem).select(one, zero)
            if done == one:
                emit_candidates_ge(
                    threshold,
                    candidate_count,
                    meta,
                    scan,
                    cand_keys,
                    cand_cols,
                    row_indices,
                    row_start,
                )
            else:
                emit_candidates_gt_eq(
                    threshold,
                    rem,
                    candidate_count,
                    meta,
                    scan,
                    cand_keys,
                    cand_cols,
                    row_indices,
                    row_start,
                )

        # Body
        if row_len <= top_k:
            for step in range_constexpr((k + block_threads - 1) // block_threads):
                pos = fx.Int32(step * block_threads) + tid
                if pos < top_k:
                    row_indices[pos] = (pos < row_len).select(
                        row_start + pos, fx.Int32(-1)
                    )
        else:
            if tid < fx.Int32(_META_SIZE):
                meta[tid] = zero
            gpu.barrier()

            bound = zero
            selected = zero
            if row_len > capacity:
                # The bound sample is the row's key at the expected k-th rank
                # plus five standard deviations of the sample draw.
                expected = (fx.Int32(k) * fx.Int32(_SAMPLE_COUNT)).to(
                    fx.Float32
                ) / row_len.to(fx.Float32)
                sample_target = (
                    expected + fx.Float32(_SAMPLE_TARGET_SIGMAS) * fx.sqrt(expected)
                ).to(fx.Int32) + fx.Int32(2)
                sample_target = (sample_target > fx.Int32(_SAMPLE_COUNT)).select(
                    fx.Int32(_SAMPLE_COUNT), sample_target
                )
                sample_target = (sample_target < one).select(one, sample_target)
                # A chunk holds fewer keys than the sample rank, so a sorted
                # row's run of top keys cannot fill one chunk; narrower rows
                # use longer chunks so the sample touches fewer cache lines.
                chunk_shift = (sample_target <= fx.Int32(16)).select(
                    fx.Int32(8),
                    (sample_target <= fx.Int32(32)).select(
                        fx.Int32(7),
                        (sample_target <= fx.Int32(128)).select(
                            fx.Int32(6), fx.Int32(5)
                        ),
                    ),
                )
                row_shift = (
                    fx.Int32(5)
                    + (row_len > fx.Int32(16384)).select(one, zero)
                    + (row_len > fx.Int32(32768)).select(one, zero)
                    + (row_len > fx.Int32(200000)).select(one, zero)
                )
                chunk_shift = (chunk_shift > row_shift).select(chunk_shift, row_shift)
                threads_per_chunk = block_size >> chunk_shift
                chunk_stride = row_len >> chunk_shift
                chunk = tid >> (fx.Int32(10) - chunk_shift)
                in_chunk = tid & (threads_per_chunk - one)
                sample_keys = []
                for item in range_constexpr(samples_per_thread):
                    pos = (
                        chunk * chunk_stride
                        + in_chunk * fx.Int32(samples_per_thread)
                        + fx.Int32(item)
                    )
                    pos = (pos < row_len).select(pos, row_len - one)
                    sample_keys.append(ordered_key(input_row[pos]))

                clear_hist(sample_hist, _SAMPLE_HIST_BINS // block_threads)
                for item in range_constexpr(samples_per_thread):
                    key = sample_keys[item]
                    bucket = bucket_of(
                        key,
                        fx.Int32(_SAMPLE_BUCKET_SHIFT),
                        fx.Int32(_SAMPLE_HIST_BINS - 1),
                    )
                    atomic_add_i32(sample_hist, one, bucket, "workgroup")
                gpu.barrier()

                bound, above, bucket_count = choose_bucket(
                    sample_hist,
                    sample_target,
                    meta,
                    scan,
                    _SAMPLE_HIST_BINS // block_threads,
                )
                # A bucket holding A samples holds about A L / S row keys with
                # a standard deviation of sqrt(A) L / S for a row of L keys;
                # compact only when that stays inside the buffer, else run the
                # streaming selection.
                held = (above + bucket_count).to(fx.Float32)
                limit = fx.Float32(_CAND_CAPACITY * _SAMPLE_COUNT) / row_len.to(
                    fx.Float32
                )
                selected = (
                    held + fx.Float32(_BOUND_SIGMAS) * fx.sqrt(held) <= limit
                ).select(one, zero)
            else:
                selected = one

            candidate_count = zero
            if selected == one:
                collect_row(
                    bound,
                    row_len,
                    input_row,
                    input_vector_tiles,
                    meta,
                    cand_keys,
                    cand_cols,
                    capacity,
                )
                gpu.barrier()
                candidate_count = meta[_META_CAND_COUNT]
                selected = (
                    (candidate_count >= top_k) & (candidate_count <= capacity)
                ).select(one, zero)

            if selected == one:
                select_candidates(
                    candidate_count,
                    hist,
                    meta,
                    scan,
                    cand_keys,
                    cand_cols,
                    row_indices,
                    row_start,
                )
            else:
                gpu.barrier()
                run_one_block_body(
                    storage.arena.one_block,
                    row_iter,
                    row_len,
                    row_indices,
                    row_indices,
                    row_start,
                )

    @flyc.jit
    def launch_radix_topk_single_pass(
        input: fx.Tensor,
        row_starts: fx.Tensor,
        row_ends: fx.Tensor,
        indices: fx.Tensor,
        width: fx.Int32,
        rows_m: fx.Int32,
        stream: fx.Stream,
    ):
        radix_topk_single_pass_kernel(
            input, row_starts, row_ends, indices, width
        ).launch(
            grid=(rows_m, 1, 1),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    return launch_radix_topk_single_pass
