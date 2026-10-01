# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""One-workgroup FlyDSL decode TopK."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr

from ..kernels_common import atomic_add_i32, kernel_signature
from .topk_common import (
    _f32_to_ord,
    _load_f32x4,
    _row_length,
    _row_view,
    _warp_inclusive_prefix_i32,
)

_BLOCK_THREADS = 1024
# Two contiguous float4s per thread, so an 8192-wide row is one scatter scan
# instead of two. Column order stays thread-major: thread t walks [2t, 2t+2).
_SCATTER_PAIR = 2
_VEC = 4
_RADIX_BITS = 11
_NUM_BUCKETS = 1 << _RADIX_BITS
_MID_SHIFT = 10
_LOW_MASK = (1 << _MID_SHIFT) - 1
# A long row rereads the score buffer for every radix pass. Once the first
# threshold is known, the entries that can still win fit in a few thousand
# slots on real indexer scores. Keep those, in column order, and run the
# remaining passes there. Wider ties fall back to the full-row passes.
_COMPACT_LIMIT = 4096
# Widest row the wrapper sends to this kernel; the wrapper imports it from here.
_ONE_WORKGROUP_MAX_ROW_WIDTH = 20_000
# Compaction is tried only on rows past the one-workgroup width.
_COMPACT_MIN_ROW = _ONE_WORKGROUP_MAX_ROW_WIDTH

_FIRST_ABOVE = 0
_FIRST_THRESHOLD = 1
_SECOND_ABOVE = 2
_SECOND_THRESHOLD = 3
_THIRD_ABOVE = 4
_THIRD_THRESHOLD = 5
# Descending key of -inf: `_f32_to_ord(-inf) ^ 0x80000000`.
_NEG_INF_KEY = 0x007FFFFF
# -inf's first-pass bucket, the top `_RADIX_BITS` of its key (what
# `high_bucket` takes). `_f32_to_ord` sends NaN to the top key, so no other
# value shares it. `finite_only` remaps +inf and NaN onto -inf's descending
# key before this bucket is taken, so they share it too.
_NEG_INF_BUCKET = _NEG_INF_KEY >> (32 - _RADIX_BITS)


def one_workgroup_rows_are_exact(width: int) -> bool:
    """Whether full rows of `width` are a whole number of this kernel's vectors."""
    return width % _VEC == 0


@cache
def build_topk_per_row_decode_one_workgroup_module(
    k: int,
    wave_size: int,
    write_values: bool = False,
    packed_rows: bool = False,
    full_rows: bool = False,
    exact_rows: bool = False,
    compact: bool = False,
    finite_only: bool = False,
    pair_scatter: bool = False,
):
    """packed_rows: row r is read from element row_starts[r] of a flat input
    (indices still relative to that start); otherwise from the input's row r
    and row_starts is not read.

    full_rows: every row is `width` long and row_ends is not read.

    exact_rows: a full-rows build for a width that is a whole number of
    vectors (see `one_workgroup_rows_are_exact`), so no column a vector covers
    lies past the row and the per-element row test is compiled out. Measured
    against the same build without it, interleaved in one process: 0.976x at
    64 rows of 16384, k=2048, but 1.007x-1.012x at k=512 over 8192 with fewer
    instructions and branches -- unexplained. `topk_select` only routes k >= 1024
    to widths this kernel serves, which is the side that gains.

    finite_only: never select a nonfinite column (NaN, +inf, or -inf). A row
    with fewer than k finite values returns those, in column order, then -1.
    A row with at least k returns the same top-k as if the nonfinites were
    -inf. +inf and NaN join -inf's histogram bucket, so a row that needs no
    packing pays one LDS read.

    compact: a long-row path that keeps the first-threshold candidates in LDS
    and finishes from them; valid only for k < `_COMPACT_LIMIT`."""
    if exact_rows and not full_rows:
        raise ValueError("exact_rows is a full-rows build; pass full_rows=True")
    if wave_size not in (32, 64):
        raise ValueError("wave size must be 32 or 64")
    if compact and k >= _COMPACT_LIMIT:
        raise ValueError(
            f"compact needs k < _COMPACT_LIMIT ({_COMPACT_LIMIT}), got k={k}: the "
            f"candidate list holds at most _COMPACT_LIMIT entries and the "
            f"candidates number at least k"
        )
    num_waves = _BLOCK_THREADS // wave_size
    output_steps = (k + _BLOCK_THREADS - 1) // _BLOCK_THREADS

    if compact:

        @fx.struct
        class SharedStorage:
            histogram: fx.Array[fx.Int32, _NUM_BUCKETS, 16]
            scan: fx.Array[fx.Int32, num_waves * 2, 16]
            metadata: fx.Array[fx.Int32, 8, 16]
            cand_bits: fx.Array[fx.Int32, _COMPACT_LIMIT, 16]
            cand_cols: fx.Array[fx.Int32, _COMPACT_LIMIT, 16]

    else:

        @fx.struct
        class SharedStorage:
            histogram: fx.Array[fx.Int32, _NUM_BUCKETS, 16]
            scan: fx.Array[fx.Int32, num_waves * 2, 16]
            metadata: fx.Array[fx.Int32, 8, 16]

    @flyc.kernel(
        name="topk_per_row_decode_1wg_"
        + kernel_signature(
            k=k,
            wave=wave_size,
            wv=write_values,
            **({"compact": 1} if compact else {}),
            **({"packed": 1} if packed_rows else {}),
            **({"full": 1} if full_rows else {}),
            **({"exact": 1} if exact_rows else {}),
            **({"pair": _SCATTER_PAIR} if pair_scatter else {}),
            **({"finite": 1} if finite_only else {}),
        ),
        known_block_size=[_BLOCK_THREADS, 1, 1],
    )
    def topk_per_row_decode_one_workgroup_kernel(
        input: fx.Tensor,
        row_starts: fx.Tensor,
        row_ends: fx.Tensor,
        indices: fx.Tensor,
        values: fx.Tensor,
        width: fx.Int32,
        next_n: fx.Int32,
        stride0: fx.Int32,
        write_values: fx.Constexpr[bool],
    ):
        row = fx.block_idx.x
        tid = fx.thread_idx.x
        lane = tid % wave_size
        wave = tid // wave_size

        zero = fx.Int32(0)
        one = fx.Int32(1)
        two = fx.Int32(2)
        vec_width = fx.Int32(_VEC)
        block_threads = fx.Int32(_BLOCK_THREADS)
        top_k = fx.Int32(k)
        sign_bit = fx.Int32(-2147483648)

        storage = fx.SharedAllocator().allocate(SharedStorage)
        histogram = storage.histogram.peek().view(fx.make_layout(_NUM_BUCKETS, 1))
        scan = storage.scan.peek().view(fx.make_layout(num_waves * 2, 1))
        metadata = storage.metadata.peek().view(fx.make_layout(8, 1))
        if const_expr(compact):
            cand_bits = storage.cand_bits.peek().view(fx.make_layout(_COMPACT_LIMIT, 1))
            cand_cols = storage.cand_cols.peek().view(fx.make_layout(_COMPACT_LIMIT, 1))

        # Slice the row first, then build the descriptor over it. Built over
        # the whole tensor and sliced afterwards, the row offset has to fit the
        # descriptor's 32-bit byte count and its 32-bit voffset, so anything at
        # or past 4 GiB is unaddressable -- measured on the small-k selector,
        # which had the same shape: at exactly 4 GiB every row came back wrong
        # with nothing raised. A row is 4 MiB at the widest width here.
        input_row = _row_view(
            input, row_starts, row_ends, row, width, next_n, packed_rows, full_rows
        )
        input_resource = fx.logical_divide(
            fx.rocdl.make_buffer_tensor(input_row, max_size=False),
            fx.make_layout(_VEC, 1),
        )
        row_len = _row_length(row, row_ends, width, next_n, full_rows)
        row_indices = fx.slice(indices, (row, None))
        row_values = fx.slice(values, (row, None))
        row_vectors = (row_len + vec_width - one) // vec_width

        def in_row(col):
            """Whether `col` lies in the row; a Python True when it must."""
            return True if exact_rows else col < row_len

        def ordered_key(value):
            key = _f32_to_ord(value) ^ sign_bit
            if const_expr(finite_only):
                key = fx.math.isfinite(value).select(key, fx.Int32(_NEG_INF_KEY))
            return key

        def high_bucket(value):
            return ordered_key(value).shrui(fx.Int32(21))

        def radix_bucket(value, shift, mask):
            return ordered_key(value).shrui(shift) & mask

        def clear_histogram(histogram):
            histogram[tid] = zero
            histogram[tid + _BLOCK_THREADS] = zero
            gpu.barrier()

        def block_exclusive_scan_pair(first, second, scan, metadata):
            first_inclusive = _warp_inclusive_prefix_i32(first, lane, wave_size)
            second_inclusive = _warp_inclusive_prefix_i32(second, lane, wave_size)
            first_exclusive = first_inclusive - first
            second_exclusive = second_inclusive - second
            if lane == wave_size - 1:
                scan[wave] = first_inclusive
                scan[wave + num_waves] = second_inclusive
            gpu.barrier()

            if wave == 0:
                active = lane < num_waves
                safe_lane = active.select(lane, zero)
                first_wave = active.select(scan[safe_lane], zero)
                second_wave = active.select(scan[safe_lane + num_waves], zero)
                first_wave_inclusive = _warp_inclusive_prefix_i32(
                    first_wave, lane, wave_size
                )
                second_wave_inclusive = _warp_inclusive_prefix_i32(
                    second_wave, lane, wave_size
                )
                if active:
                    scan[lane] = first_wave_inclusive - first_wave
                    scan[lane + num_waves] = second_wave_inclusive - second_wave
                if lane == num_waves - 1:
                    metadata[_THIRD_ABOVE] = first_wave_inclusive
                    metadata[_THIRD_THRESHOLD] = second_wave_inclusive
            gpu.barrier()
            return (
                scan[wave] + first_exclusive,
                scan[wave + num_waves] + second_exclusive,
                metadata[_THIRD_ABOVE],
                metadata[_THIRD_THRESHOLD],
            )

        def choose_threshold(
            target_k,
            above_slot,
            threshold_slot,
            histogram,
            scan,
            metadata,
            clear_histogram_after=False,
        ):
            first_bin = tid * two
            count0 = histogram[first_bin]
            count1 = histogram[first_bin + one]
            local_total = count0 + count1
            wave_inclusive = _warp_inclusive_prefix_i32(local_total, lane, wave_size)
            wave_exclusive = wave_inclusive - local_total

            if lane == wave_size - 1:
                scan[wave] = wave_inclusive
            gpu.barrier()
            if const_expr(clear_histogram_after):
                # Every thread has read its counts, and the barrier at the end
                # of this function publishes the clear to the next pass.
                histogram[tid] = zero
                histogram[tid + _BLOCK_THREADS] = zero

            if wave == 0:
                active = lane < num_waves
                safe_lane = active.select(lane, zero)
                wave_total = active.select(scan[safe_lane], zero)
                wave_prefix = (
                    _warp_inclusive_prefix_i32(wave_total, lane, wave_size) - wave_total
                )
                if active:
                    scan[lane + num_waves] = wave_prefix
            gpu.barrier()

            wave_offset = scan[wave + num_waves]
            total = scan[num_waves - 1] + scan[num_waves * 2 - 1]
            target_prefix = total - target_k
            exclusive0 = wave_offset + wave_exclusive
            inclusive0 = exclusive0 + count0
            inclusive1 = inclusive0 + count1

            def emit(bucket, exclusive, inclusive, metadata):
                if (exclusive <= target_prefix) & (inclusive > target_prefix):
                    metadata[threshold_slot] = bucket
                    metadata[above_slot] = total - inclusive

            emit(first_bin, exclusive0, inclusive0, metadata)
            emit(first_bin + one, inclusive0, inclusive1, metadata)
            gpu.barrier()

        def reread_row(chunk):
            for vector_idx in range(tid, row_vectors, block_threads):
                col_base = vector_idx * vec_width
                chunk(col_base, _load_f32x4(input_resource, vector_idx))

        def histogram_pass1(col_base, values):
            for lane_idx in range_constexpr(_VEC):
                col = col_base + lane_idx
                if in_row(col):
                    atomic_add_i32(
                        histogram,
                        one,
                        high_bucket(values[lane_idx]),
                        "workgroup",
                    )

        def count_second(value, first_threshold):
            """Count `value` at the second level if the first level kept it."""
            if high_bucket(value) == first_threshold:
                atomic_add_i32(
                    histogram,
                    one,
                    radix_bucket(
                        value,
                        fx.Int32(_MID_SHIFT),
                        fx.Int32(_NUM_BUCKETS - 1),
                    ),
                    "workgroup",
                )

        def count_third(value, first_threshold, second_threshold):
            """Count `value` at the third level if the first two kept it."""
            if (high_bucket(value) == first_threshold) & (
                radix_bucket(
                    value,
                    fx.Int32(_MID_SHIFT),
                    fx.Int32(_NUM_BUCKETS - 1),
                )
                == second_threshold
            ):
                atomic_add_i32(
                    histogram,
                    one,
                    radix_bucket(value, zero, fx.Int32(_LOW_MASK)),
                    "workgroup",
                )

        def histogram_pass2(col_base, values, first_threshold):
            for lane_idx in range_constexpr(_VEC):
                col = col_base + lane_idx
                if in_row(col):
                    count_second(values[lane_idx], first_threshold)

        def histogram_pass3(
            col_base,
            values,
            first_threshold,
            second_threshold,
        ):
            for lane_idx in range_constexpr(_VEC):
                col = col_base + lane_idx
                if in_row(col):
                    count_third(values[lane_idx], first_threshold, second_threshold)

        def classify(
            value,
            first_threshold,
            second_threshold,
            third_threshold,
        ):
            first = high_bucket(value)
            second = radix_bucket(
                value,
                fx.Int32(_MID_SHIFT),
                fx.Int32(_NUM_BUCKETS - 1),
            )
            third = radix_bucket(value, zero, fx.Int32(_LOW_MASK))
            above = (first > first_threshold) | (
                (first == first_threshold)
                & (
                    (second > second_threshold)
                    | ((second == second_threshold) & (third > third_threshold))
                )
            )
            equal = (
                (first == first_threshold)
                & (second == second_threshold)
                & (third == third_threshold)
            )
            return above, equal

        def compact_row(keep, store, scan, metadata):
            """Walk the row in column order, calling `store(cursor, col, value)`
            for each element `keep(value)` accepts, `cursor` counting the kept
            elements in column order. Returns how many were kept."""
            # Each thread keeps the running base. A shared cursor was read by
            # every wave and then advanced by thread 0 with no barrier between,
            # so a late wave could compact from the next base.
            running = zero
            num_steps = (row_vectors + block_threads - one) // block_threads
            for step in range(zero, num_steps, one):
                vector_idx = step * block_threads + tid
                active_vector = vector_idx < row_vectors
                safe_vector_idx = active_vector.select(vector_idx, zero)
                col_base = safe_vector_idx * vec_width
                rvals = _load_f32x4(input_resource, safe_vector_idx)
                flags = fx.make_rmem_tensor(_VEC, fx.Int32)
                for lane_idx in range_constexpr(_VEC):
                    col = col_base + lane_idx
                    kept = active_vector & (col < row_len) & keep(rvals[lane_idx])
                    flags[lane_idx] = kept.select(one, zero)
                local = flags[0] + flags[1] + flags[2] + flags[3]
                (
                    prefix,
                    _equal_prefix,
                    block_total,
                    _block_equal,
                ) = block_exclusive_scan_pair(local, zero, scan, metadata)
                cursor = running + prefix
                for lane_idx in range_constexpr(_VEC):
                    if flags[lane_idx] == one:
                        store(cursor, col_base + lane_idx, rvals[lane_idx])
                        cursor = cursor + one
                running = running + block_total
            return running

        def scatter_selected(
            num_steps,
            load,
            first_threshold,
            second_threshold,
            third_threshold,
            num_needed,
            row_indices,
            row_values,
            scan,
            metadata,
        ):
            """Write the top-k by threshold: elements above the cutoff, then the
            first `num_needed` equal to it, each in the order `load` yields them.

            `load(step)` returns the lists (active, col, elem) of this thread's
            elements for that step.
            """
            # Each thread keeps the running bases; see compact_row.
            running_above = zero
            running_equal = zero
            for step in range(zero, num_steps, one):
                actives, cols, elems = load(step)
                classes = []
                local_above = zero
                local_equal = zero
                for lane_idx in range_constexpr(len(elems)):
                    above, equal = classify(
                        elems[lane_idx],
                        first_threshold,
                        second_threshold,
                        third_threshold,
                    )
                    above_i32 = (actives[lane_idx] & above).select(one, zero)
                    equal_i32 = (actives[lane_idx] & equal).select(one, zero)
                    classes.append(above_i32 * two + equal_i32)
                    local_above = local_above + above_i32
                    local_equal = local_equal + equal_i32

                (
                    above_prefix,
                    equal_prefix,
                    block_above,
                    block_equal,
                ) = block_exclusive_scan_pair(local_above, local_equal, scan, metadata)
                my_above = running_above + above_prefix
                my_equal = running_equal + equal_prefix
                for lane_idx in range_constexpr(len(elems)):
                    accepted_equal = (my_equal < num_needed).select(
                        my_equal, num_needed
                    )
                    out_pos = my_above + accepted_equal
                    if classes[lane_idx] == two:
                        row_indices[out_pos] = cols[lane_idx]
                        if const_expr(write_values):
                            row_values[out_pos] = elems[lane_idx]
                        my_above = my_above + one
                    elif classes[lane_idx] == one:
                        if my_equal < num_needed:
                            row_indices[out_pos] = cols[lane_idx]
                            if const_expr(write_values):
                                row_values[out_pos] = elems[lane_idx]
                        my_equal = my_equal + one
                running_above = running_above + block_above
                running_equal = running_equal + block_equal

        def stable_scatter(
            first_threshold,
            second_threshold,
            third_threshold,
            num_needed,
            row_indices,
            row_values,
            scan,
            metadata,
        ):
            def load_vector(vector_idx):
                active_vector = vector_idx < row_vectors
                safe_vector_idx = active_vector.select(vector_idx, zero)
                col_base = safe_vector_idx * vec_width
                rvals = _load_f32x4(input_resource, safe_vector_idx)
                cols = [col_base + lane_idx for lane_idx in range_constexpr(_VEC)]
                actives = [active_vector] * _VEC
                if const_expr(not exact_rows):
                    actives = [active_vector & (col < row_len) for col in cols]
                elems = [rvals[lane_idx] for lane_idx in range_constexpr(_VEC)]
                return actives, cols, elems

            if const_expr(pair_scatter):
                span = fx.Int32(_BLOCK_THREADS * _SCATTER_PAIR)

                def load(step):
                    vector_base = step * span + tid * fx.Int32(_SCATTER_PAIR)
                    actives, cols, elems = [], [], []
                    for vec_offset in range_constexpr(_SCATTER_PAIR):
                        vec_actives, vec_cols, vec_elems = load_vector(
                            vector_base + vec_offset
                        )
                        actives += vec_actives
                        cols += vec_cols
                        elems += vec_elems
                    return actives, cols, elems

            else:
                span = block_threads

                def load(step):
                    return load_vector(step * block_threads + tid)

            scatter_selected(
                (row_vectors + span - one) // span,
                load,
                first_threshold,
                second_threshold,
                third_threshold,
                num_needed,
                row_indices,
                row_values,
                scan,
                metadata,
            )

        def finish_global(
            first_threshold,
            first_above,
            histogram,
            scan,
            metadata,
            row_indices,
            row_values,
        ):
            if const_expr(compact):
                # Elsewhere choose_threshold cleared it; the compact build reads
                # the first-level count after that call.
                clear_histogram(histogram)
            reread_row(
                lambda col, values: histogram_pass2(col, values, first_threshold)
            )
            gpu.barrier()
            need_after_first = top_k - first_above
            choose_threshold(
                need_after_first,
                _SECOND_ABOVE,
                _SECOND_THRESHOLD,
                histogram,
                scan,
                metadata,
                clear_histogram_after=True,
            )
            second_threshold = metadata[_SECOND_THRESHOLD]

            reread_row(
                lambda col, values: histogram_pass3(
                    col,
                    values,
                    first_threshold,
                    second_threshold,
                )
            )
            gpu.barrier()
            need_after_second = need_after_first - metadata[_SECOND_ABOVE]
            choose_threshold(
                need_after_second,
                _THIRD_ABOVE,
                _THIRD_THRESHOLD,
                histogram,
                scan,
                metadata,
            )
            third_threshold = metadata[_THIRD_THRESHOLD]
            num_needed = need_after_second - metadata[_THIRD_ABOVE]
            stable_scatter(
                first_threshold,
                second_threshold,
                third_threshold,
                num_needed,
                row_indices,
                row_values,
                scan,
                metadata,
            )

        def finish_compact(
            first_threshold,
            first_above,
            candidate_count,
            cand_bits,
            cand_cols,
            histogram,
            scan,
            metadata,
            row_indices,
            row_values,
        ):
            def store_candidate(cursor, col, value):
                cand_bits[cursor] = value.bitcast(fx.Int32)
                cand_cols[cursor] = col

            compact_row(
                lambda value: high_bucket(value) >= first_threshold,
                store_candidate,
                scan,
                metadata,
            )

            clear_histogram(histogram)
            for index in range(tid, candidate_count, block_threads):
                count_second(cand_bits[index].bitcast(fx.Float32), first_threshold)
            gpu.barrier()
            need_after_first = top_k - first_above
            choose_threshold(
                need_after_first,
                _SECOND_ABOVE,
                _SECOND_THRESHOLD,
                histogram,
                scan,
                metadata,
            )
            second_threshold = metadata[_SECOND_THRESHOLD]

            clear_histogram(histogram)
            for index in range(tid, candidate_count, block_threads):
                count_third(
                    cand_bits[index].bitcast(fx.Float32),
                    first_threshold,
                    second_threshold,
                )
            gpu.barrier()
            need_after_second = need_after_first - metadata[_SECOND_ABOVE]
            choose_threshold(
                need_after_second,
                _THIRD_ABOVE,
                _THIRD_THRESHOLD,
                histogram,
                scan,
                metadata,
            )
            third_threshold = metadata[_THIRD_THRESHOLD]
            num_needed = need_after_second - metadata[_THIRD_ABOVE]

            def load(step):
                index = step * block_threads + tid
                active = index < candidate_count
                safe = active.select(index, zero)
                value = cand_bits[safe].bitcast(fx.Float32)
                col = cand_cols[safe]
                return [active], [col], [value]

            scatter_selected(
                (candidate_count + block_threads - one) // block_threads,
                load,
                first_threshold,
                second_threshold,
                third_threshold,
                num_needed,
                row_indices,
                row_values,
                scan,
                metadata,
            )

        def finish_finite(scan, metadata, row_indices, row_values):
            """Write the row's finite columns in order, then -1 up to k.

            Called only when the row has fewer than k of them. -inf, +inf,
            and NaN stay unselected."""

            def store_finite(cursor, col, value):
                row_indices[cursor] = col
                if const_expr(write_values):
                    row_values[cursor] = value

            running = compact_row(fx.math.isfinite, store_finite, scan, metadata)

            for output_step in range_constexpr(output_steps):
                out_pos = output_step * _BLOCK_THREADS + tid
                if (out_pos < k) & (out_pos >= running):
                    row_indices[out_pos] = fx.Int32(-1)
                    if const_expr(write_values):
                        row_values[out_pos] = fx.Float32(float("-inf"))

        # finite_only builds only: a row with fewer than top_k finite scores,
        # including a row no longer than top_k, is written by finish_finite at
        # the end of the kernel, the only place it is emitted. Defined for every
        # build because the rewriter carries it through the branch below.
        fill_finite = row_len <= top_k

        if row_len <= top_k:  # noqa: SIM102
            if const_expr(not finite_only):
                for output_step in range_constexpr(output_steps):
                    out_pos = output_step * _BLOCK_THREADS + tid
                    if out_pos < k:
                        valid = out_pos < row_len
                        row_indices[out_pos] = valid.select(out_pos, fx.Int32(-1))
                        if const_expr(write_values):
                            # read only inside the row: a packed row's next
                            # elements are another row's, or past the buffer
                            value = fx.Float32(float("-inf"))
                            if valid:
                                value = input_row[out_pos]
                            row_values[out_pos] = value

        def finish_select(histogram, scan, metadata, row_indices, row_values):
            choose_threshold(
                top_k,
                _FIRST_ABOVE,
                _FIRST_THRESHOLD,
                histogram,
                scan,
                metadata,
                clear_histogram_after=not compact,
            )
            first_threshold = metadata[_FIRST_THRESHOLD]
            first_above = metadata[_FIRST_ABOVE]
            if const_expr(compact):
                # The histogram holds all row_len > top_k >= 1 entries, and the
                # threshold bin is the one where the count above plus its own
                # reaches top_k, so candidate_count >= top_k >= 1 here.
                candidate_count = first_above + histogram[first_threshold]
                use_compact = (row_len > fx.Int32(_COMPACT_MIN_ROW)) & (
                    candidate_count <= fx.Int32(_COMPACT_LIMIT)
                )
                # Every wave has read histogram[first_threshold] into
                # use_compact. finish_global clears that bucket before its
                # own barrier, so a wave that has not read yet would take
                # finish_compact and the workgroup would barrier at two sites.
                gpu.barrier()
                if use_compact:
                    finish_compact(
                        first_threshold,
                        first_above,
                        candidate_count,
                        cand_bits,
                        cand_cols,
                        histogram,
                        scan,
                        metadata,
                        row_indices,
                        row_values,
                    )
                else:
                    finish_global(
                        first_threshold,
                        first_above,
                        histogram,
                        scan,
                        metadata,
                        row_indices,
                        row_values,
                    )
            else:
                finish_global(
                    first_threshold,
                    first_above,
                    histogram,
                    scan,
                    metadata,
                    row_indices,
                    row_values,
                )

        if row_len > top_k:
            if tid < 8:
                metadata[tid] = zero
            clear_histogram(histogram)
            reread_row(histogram_pass1)
            gpu.barrier()
            if const_expr(finite_only):
                finite_count = row_len - histogram[fx.Int32(_NEG_INF_BUCKET)]
                fill_finite = finite_count < top_k
                if finite_count >= top_k:
                    finish_select(histogram, scan, metadata, row_indices, row_values)
            else:
                finish_select(histogram, scan, metadata, row_indices, row_values)

        if const_expr(finite_only):  # noqa: SIM102
            if fill_finite:
                finish_finite(scan, metadata, row_indices, row_values)

    @flyc.jit
    def launch_topk_per_row_decode_one_workgroup(
        input: fx.Tensor,
        row_starts: fx.Tensor,
        row_ends: fx.Tensor,
        indices: fx.Tensor,
        values: fx.Tensor,
        width: fx.Int32,
        next_n: fx.Int32,
        stride0: fx.Int32,
        rows_m: fx.Int32,
        stream: fx.Stream,
    ):
        topk_per_row_decode_one_workgroup_kernel(
            input,
            row_starts,
            row_ends,
            indices,
            values,
            width,
            next_n,
            stride0,
            write_values,
        ).launch(
            grid=(rows_m, 1, 1),
            block=(_BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    return launch_topk_per_row_decode_one_workgroup
