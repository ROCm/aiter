# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 FlyDSL Project Contributors

"""GPU work planning for FlyDSL paged attention with mixed context lengths."""

from dataclasses import dataclass
from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_lds_capacity_bytes
from aiter.ops.flydsl.aot_launch import aot_factory

from .tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    _run_compiled,
    buf_copy_atom,
    ptr_arg,
    ptr_buf_tensor,
)

DEFAULT_MAX_BATCH_SIZE = 4096
# int32 slots per arrival counter: one 128-byte line per (sequence, KV head).
ARRIVAL_COUNTER_STRIDE = 32
# Largest gfx1250 workgroup cluster.
CLUSTER_PARTITIONS = 16
# Tokens per step of a step-split cluster CTA.
CLUSTER_STEP_TOKENS = 128
# Two warp scans and one reduction use at most 512 bytes at 1024 wave32 threads.
_PLAN_SCAN_LDS_BYTES = 512


def _lds_max_batch(lds_bytes):
    """Largest batch whose task ends and scan storage fit ``lds_bytes``."""
    return (lds_bytes - _PLAN_SCAN_LDS_BYTES) // 16 * 4


def _block_threads(capacity):
    return max(64, min(1024, 1 << (capacity - 1).bit_length()))


@aot_factory("pa_decode_plan")
@cache
def compile_pa_decode_plan(max_batch, threads, windowed, balanced=False):
    """Compile a batch bucket and block size for dense or windowed plans.

    Actual batch, task capacity, partition cap and window are runtime values.
    ``balanced`` (gfx942, gfx950) sizes each row's tasks by the smallest tile count
    per task that fits the capacity, instead of one task per row plus a
    tile-proportional share of the rest.
    """
    warp_threads = fx.gpu.num_warp_threads()
    num_warps = threads // warp_threads
    # Single-warp balanced path: wave 0 owns every row (B <= warp_threads) and
    # runs all reductions, binary search and prefix scan in registers via DPP
    # with zero cross-warp barriers; the whole kernel takes one barrier before
    # all threads write work_info in parallel.
    single_warp = (
        balanced and max_batch <= warp_threads and (max_batch & (max_batch - 1)) == 0
    )
    scan_tiles = fx.coop.BlockScan[fx.Int64, threads]
    scan_counts = fx.coop.BlockScan[fx.Int32, threads]
    reduce_rows = fx.coop.BlockReduce[fx.Int32, threads]

    @fx.struct
    class BalancedStorage:
        totals: fx.Array[fx.Int64, num_warps, 16]
        # [0..W-1]: rows, [W..2W-1]: max tiles, [2W..3W-1]: min nonzero tiles,
        # [3W..4W-1]: binary-search ping-pong slot 0 (slot 1 reuses [0..W-1]).
        meta: fx.Array[fx.Int32, 4 * num_warps, 16]

    @fx.struct
    class SingleWarpStorage:
        total_tasks: fx.Array[fx.Int32, 1, 16]
        ctx: fx.Array[fx.Int32, max_batch, 16]

    @fx.struct
    class TaskStorage:
        ends: fx.Array[fx.Int32, max_batch, 16]

    def visible_tiles(ctx, window):
        """Return the first visible tile and the visible tile count."""
        length = fx.max(fx.Int64(ctx), fx.Int64(0))
        first = fx.Int64(0)
        if windowed:
            first = fx.max(length - fx.Int64(window), fx.Int64(0)) // 256
        return first, (length + 255) // 256 - first

    def split(tiles, lower, upper, max_parts):
        """Return a row's task count from its cumulative slot bounds."""
        # Tiles of an int32 length fit Int32, so clamp the partition cap there.
        return fx.min(
            fx.Int32(fx.min(fx.Int64(tiles > 0) + upper - lower, tiles)), max_parts
        )

    def store_i32x2(buf, idx, v0, v1):
        frag = fx.make_rmem_tensor(2, fx.Int32)
        frag.store(fx.Vector.from_elements([v0, v1], dtype=fx.Int32))
        fx.copy(buf_copy_atom(8, fx.Int32), frag, fx.slice(buf, (idx, None)))

    def store_i32x4(buf, idx, v0, v1, v2, v3):
        frag = fx.make_rmem_tensor(4, fx.Int32)
        frag.store(fx.Vector.from_elements([v0, v1, v2, v3], dtype=fx.Int32))
        fx.copy(buf_copy_atom(16, fx.Int32), frag, fx.slice(buf, (idx, None)))

    @flyc.jit
    def init_minimax_bounds(
        total, nonempty_rows, max_row_tiles, min_row_tiles, capacity, max_parts
    ):
        """Tight [lo, hi] tile-per-task bounds with closed-form uniform shortcut."""
        max_t = fx.max(max_row_tiles, fx.Int32(1))
        remaining = capacity - nonempty_rows
        lo = max_t
        hi = max_t
        if remaining > 0:
            if fx.const_expr(single_warp):
                # max_batch <= 64 and tiles <= 2**23, so total + capacity < 2**30.
                total_c = fx.max(total, fx.Int32(1))
                lo = fx.max((total_c + capacity - 1) // capacity, fx.Int32(1))
                lo = fx.min(lo, max_t)
                if (nonempty_rows > 0) & (min_row_tiles == max_t):
                    per_row = fx.min((max_t + lo - 1) // lo, max_parts)
                    if fx.Int64(nonempty_rows) * fx.Int64(per_row) <= fx.Int64(
                        capacity
                    ):
                        hi = lo
                    else:
                        s_max = fx.max(capacity // nonempty_rows, fx.Int32(1))
                        lo = (max_t + s_max - 1) // s_max
                        hi = lo
                else:
                    hi = fx.max((total_c + remaining - 1) // remaining, lo)
                    hi = fx.min(hi, max_t)
            else:
                total_c = fx.max(total, fx.Int64(1))
                cap = fx.Int64(capacity)
                lo64 = fx.max((total_c + cap - 1) // cap, fx.Int64(1))
                lo = fx.Int32(fx.min(lo64, fx.Int64(max_t)))
                if (nonempty_rows > 0) & (min_row_tiles == max_t):
                    per_row = fx.min((max_t + lo - 1) // lo, max_parts)
                    if fx.Int64(nonempty_rows) * fx.Int64(per_row) <= cap:
                        hi = lo
                    else:
                        s_max = fx.max(capacity // nonempty_rows, fx.Int32(1))
                        lo = (max_t + s_max - 1) // s_max
                        hi = lo
                else:
                    rem64 = fx.Int64(remaining)
                    hi64 = fx.max((total_c + rem64 - 1) // rem64, lo64)
                    hi = fx.Int32(fx.min(hi64, fx.Int64(max_t)))
        return lo, hi

    def _alloc_plan_smem(smem):
        if single_warp:
            sw = smem.allocate(SingleWarpStorage).peek()
            return sw.total_tasks, sw.ctx, None, None, None, None, None
        if balanced:
            bal = smem.allocate(BalancedStorage).peek()
            cnt = smem.allocate(scan_counts.SharedStorage).peek()
            return None, None, bal.totals, bal.meta, None, None, cnt
        return (
            None,
            None,
            None,
            None,
            smem.allocate(scan_tiles.SharedStorage).peek(),
            smem.allocate(reduce_rows.SharedStorage).peek(),
            smem.allocate(scan_counts.SharedStorage).peek(),
        )

    # Lookup reaches rows below max_batch, so it needs one fewer level than
    # max_batch.bit_length() at power-of-two buckets.
    lookup_bits = (max_batch - 1).bit_length()

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def pa_decode_plan_kernel(
        lengths_ptr: fx.Pointer,
        work_ptr: fx.Pointer,
        reduce_ptr: fx.Pointer,
        batch: fx.Int32,
        capacity: fx.Int32,
        max_parts: fx.Int32,
        window: fx.Int32,
    ):
        tid = fx.thread_idx.x
        lengths = ptr_buf_tensor(lengths_ptr)
        work_vec = ptr_buf_tensor(work_ptr, elem=fx.Int32, unit_elems=4)
        reduce_vec = ptr_buf_tensor(reduce_ptr, elem=fx.Int32, unit_elems=2)
        smem = fx.SharedAllocator()
        task_ends = smem.allocate(TaskStorage).peek().ends
        (
            total_tasks_lds,
            ctx_lds,
            bal_totals,
            bal_meta,
            tile_storage,
            row_storage,
            count_storage,
        ) = _alloc_plan_smem(smem)
        tile_sentinel = fx.Int32((1 << 23) + 1)

        if fx.const_expr(single_warp):
            if fx.Int32(tid) < fx.Int32(max_batch):
                row = fx.Int32(tid)
                row_ctx = fx.Int32(0)
                if row < batch:
                    row_ctx = lengths[row]
                    ctx_lds[row] = row_ctx
                _, row_tiles64 = visible_tiles(row_ctx, window)
                row_tiles = fx.Int32(row_tiles64)
                total = fx.coop.warp_sum(row_tiles, width=max_batch)
                nonempty_rows = fx.coop.warp_sum(
                    fx.Int32(row_tiles > 0), width=max_batch
                )
                max_row_tiles = fx.coop.warp_max(row_tiles, width=max_batch)
                min_row_tiles = fx.coop.warp_min(
                    (row_tiles > 0).select(row_tiles, tile_sentinel), width=max_batch
                )
                lo, hi = init_minimax_bounds(
                    total,
                    nonempty_rows,
                    max_row_tiles,
                    min_row_tiles,
                    capacity,
                    max_parts,
                )
                while lo < hi:
                    mid = (lo + hi) >> 1
                    need_i = fx.Int32(0)
                    if row_tiles > 0:
                        need_i = fx.min((row_tiles + mid - 1) // mid, max_parts)
                    if fx.coop.warp_sum(need_i, width=max_batch) <= capacity:
                        hi = mid
                    else:
                        lo = mid + 1
                thread_tasks = fx.Int32(0)
                if row_tiles > 0:
                    thread_tasks = fx.min((row_tiles + lo - 1) // lo, max_parts)
                row_end_pos, row_start, w_total = fx.coop.warp_scan_with_aggregate(
                    thread_tasks, fx.ReductionOp.ADD, width=max_batch
                )
                if row < batch:
                    store_i32x2(reduce_vec, row, row_start, thread_tasks)
                    task_ends[row] = row_end_pos
                if row == 0:
                    total_tasks_lds[0] = w_total
            fx.gpu.barrier()
            total_tasks = total_tasks_lds[0]
        else:
            # Each thread owns consecutive rows, so scans of per-thread totals
            # preserve sequence order. Buckets that fit the block give each
            # thread at most one row; larger ones walk rows with runtime bounds,
            # so padding rows cost nothing and register use does not grow with
            # the bucket.
            single = max_batch <= threads
            if fx.const_expr(single):
                row = fx.Int32(tid)
                row_ctx = fx.Int32(0)
                if row < batch:
                    row_ctx = lengths[row]
                _, thread_tiles = visible_tiles(row_ctx, window)
                row_tiles = fx.Int32(thread_tiles)
                thread_rows = fx.Int32(row_tiles > 0)
                thread_max = row_tiles
                thread_min = (row_tiles > 0).select(row_tiles, tile_sentinel)
            else:
                rows = (batch + threads - 1) // threads
                row_begin = fx.min(fx.Int32(tid) * rows, batch)
                row_end = fx.min(row_begin + rows, batch)
                thread_tiles = fx.Int64(0)
                thread_rows = fx.Int32(0)
                thread_max = fx.Int32(0)
                thread_min = tile_sentinel
                for seq in range(row_begin, row_end):
                    _, tiles = visible_tiles(lengths[seq], window)
                    tiles32 = fx.Int32(tiles)
                    if fx.const_expr(balanced):
                        # Cache per-row visible tiles in thread-private LDS
                        # slots so binary search and count writeback skip global
                        # loads.
                        task_ends[seq] = tiles32
                        thread_max = fx.max(thread_max, tiles32)
                        if tiles32 > 0:
                            thread_min = fx.min(thread_min, tiles32)
                    thread_tiles = thread_tiles + tiles
                    thread_rows = thread_rows + fx.Int32(tiles32 > 0)

            if fx.const_expr(balanced):
                # Fuse total tiles, nonempty row count, max tiles and min
                # nonzero tiles into one cross-warp barrier.
                w_total = fx.coop.warp_sum(thread_tiles)
                w_rows = fx.coop.warp_sum(thread_rows)
                w_max = fx.coop.warp_max(thread_max)
                w_min = fx.coop.warp_min(thread_min)
                if fx.const_expr(num_warps == 1):
                    total = w_total
                    nonempty_rows = w_rows
                    max_row_tiles = w_max
                    min_row_tiles = w_min
                else:
                    warp_id = fx.Int32(tid) // warp_threads
                    lane = fx.Int32(tid) % warp_threads
                    if lane == 0:
                        bal_totals[warp_id] = w_total
                        bal_meta[warp_id] = w_rows
                        bal_meta[num_warps + warp_id] = w_max
                        bal_meta[2 * num_warps + warp_id] = w_min
                    fx.gpu.barrier()
                    total = bal_totals[0]
                    nonempty_rows = bal_meta[0]
                    max_row_tiles = bal_meta[num_warps]
                    min_row_tiles = bal_meta[2 * num_warps]
                    for w in fx.range_constexpr(1, num_warps):
                        total = total + bal_totals[w]
                        nonempty_rows = nonempty_rows + bal_meta[w]
                        max_row_tiles = fx.max(max_row_tiles, bal_meta[num_warps + w])
                        min_row_tiles = fx.min(
                            min_row_tiles, bal_meta[2 * num_warps + w]
                        )

                lo, hi = init_minimax_bounds(
                    total,
                    nonempty_rows,
                    max_row_tiles,
                    min_row_tiles,
                    capacity,
                    max_parts,
                )

                def thread_need(bound):
                    if fx.const_expr(single):
                        need = fx.Int32(0)
                        if row_tiles > 0:
                            need = fx.min((row_tiles + bound - 1) // bound, max_parts)
                        return need
                    need = fx.Int32(0)
                    for seq in range(row_begin, row_end):
                        tiles = task_ends[seq]
                        if tiles > 0:
                            need = need + fx.min(
                                (tiles + bound - 1) // bound, max_parts
                            )
                    return need

                # Ping-pong between meta[3W..4W-1] and meta[0..W-1] so each
                # iteration needs only one barrier instead of two.
                base = fx.Int32(3 * num_warps)
                while lo < hi:
                    mid = (lo + hi) >> 1
                    w_need = fx.coop.warp_sum(thread_need(mid))
                    if fx.const_expr(num_warps == 1):
                        need = w_need
                    else:
                        if lane == 0:
                            bal_meta[base + warp_id] = w_need
                        fx.gpu.barrier()
                        need = bal_meta[base]
                        for w in fx.range_constexpr(1, num_warps):
                            need = need + bal_meta[base + w]
                        base = fx.Int32(3 * num_warps) - base
                    if need <= capacity:
                        hi = mid
                    else:
                        lo = mid + 1

                if fx.const_expr(single):
                    thread_tasks = fx.Int32(0)
                    if row_tiles > 0:
                        thread_tasks = fx.min((row_tiles + lo - 1) // lo, max_parts)
                else:
                    thread_tasks = fx.Int32(0)
                    for seq in range(row_begin, row_end):
                        tiles = task_ends[seq]
                        count = fx.Int32(0)
                        if tiles > 0:
                            count = fx.min((tiles + lo - 1) // lo, max_parts)
                        task_ends[seq] = count
                        thread_tasks = thread_tasks + count
            else:
                cumulative, total = scan_tiles.exclusive_with_aggregate(
                    thread_tiles, fx.ReductionOp.ADD, storage=tile_storage
                )
                total = fx.max(total, fx.Int64(1))
                remaining = fx.Int64(
                    capacity
                    - reduce_rows(thread_rows, fx.ReductionOp.ADD, storage=row_storage)
                )
                if fx.const_expr(single):
                    # Empty and padding rows get no tasks; skip Int64 divisions.
                    thread_tasks = fx.Int32(0)
                    if thread_tiles > 0:
                        thread_tasks = split(
                            thread_tiles,
                            cumulative * remaining // total,
                            (cumulative + thread_tiles) * remaining // total,
                            max_parts,
                        )
                else:
                    # Each row's lower bound is the previous row's upper bound.
                    lower = cumulative * remaining // total
                    thread_tasks = fx.Int32(0)
                    for seq in range(row_begin, row_end):
                        _, tiles = visible_tiles(lengths[seq], window)
                        cumulative = cumulative + tiles
                        upper = cumulative * remaining // total
                        count = split(tiles, lower, upper, max_parts)
                        lower = upper
                        task_ends[seq] = count
                        thread_tasks = thread_tasks + count
            row_start, total_tasks = scan_counts.exclusive_with_aggregate(
                thread_tasks, fx.ReductionOp.ADD, storage=count_storage
            )

            if fx.const_expr(single):
                if row < batch:
                    store_i32x2(reduce_vec, row, row_start, thread_tasks)
                    task_ends[row] = row_start + thread_tasks
            else:
                # Rows are thread-private here; convert counts to ends in place.
                for seq in range(row_begin, row_end):
                    count = task_ends[seq]
                    store_i32x2(reduce_vec, seq, row_start, count)
                    row_start = row_start + count
                    task_ends[seq] = row_start
            fx.gpu.barrier()

        # Spread packed task writes across all threads, including small batches
        # with many partitions. Upper-bound search skips repeated ends from empty
        # rows and uses one LDS int32 per sequence (16 KiB at the default cap).
        zero = fx.Int32(0)
        for slot in range(tid, capacity, threads):
            if slot < total_tasks:
                seq = fx.Int32(-1)
                for bit in fx.range_constexpr(lookup_bits - 1, -1, -1):
                    candidate = seq + (1 << bit)
                    if candidate < batch:  # noqa: SIM102 -- guard the LDS read
                        if task_ends[candidate] <= slot:
                            seq = candidate
                seq = seq + 1
                start = fx.Int32(0)
                if seq > 0:
                    start = task_ends[seq - 1]
                count = task_ends[seq] - start
                ctx = ctx_lds[seq] if fx.const_expr(single_warp) else lengths[seq]
                first, num_tiles = visible_tiles(ctx, window)
                nt = fx.Int32(num_tiles)
                base_t = nt // count
                rem_t = nt - base_t * count
                part = fx.Int32(slot) - start
                begin = fx.Int32(first) + part * base_t + fx.min(part, rem_t)
                end = begin + base_t + fx.Int32(part < rem_t)
                store_i32x4(work_vec, slot, seq, begin, end, ctx)
            else:
                # Padding is disjoint from active records, even for empty batches.
                store_i32x4(work_vec, slot, zero, zero, zero, zero)

    @flyc.jit
    def launch(
        lengths: fx.Pointer,
        work: fx.Pointer,
        reduce_info: fx.Pointer,
        batch: fx.Int32,
        capacity: fx.Int32,
        max_parts: fx.Int32,
        window: fx.Int32,
        stream: fx.Stream,
    ):
        pa_decode_plan_kernel(
            lengths, work, reduce_info, batch, capacity, max_parts, window
        ).launch(grid=(1, 1, 1), block=(threads, 1, 1), stream=stream)

    # All 40 argument bytes preload into user SGPRs, so the length loads need
    # not wait for an argument load.
    launch.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    }
    return launch


def _step_slots(properties, batch, num_kv_heads, query_length, sliding_window):
    """Task slots per sequence that gfx1250 step-split cluster grids need.

    Decode batches of at most one cluster of CLUSTER_PARTITIONS CTAs per CU
    split each sequence into that many step-sized parts, whatever the plan's
    partition cap, and keep one partial per part.
    """
    if (
        properties.gcnArchName.split(":")[0] == "gfx1250"
        and query_length == 1
        and sliding_window == 0
        and batch * num_kv_heads * CLUSTER_PARTITIONS
        <= properties.multi_processor_count
    ):
        return CLUSTER_PARTITIONS
    return 1


@dataclass(frozen=True)
class PADecodePlan:
    """Reusable GPU metadata; refresh it whenever context lengths change.

    ``work_info`` is [capacity, 4]: sequence, begin/end absolute 256-token tile,
    original context length. Tile ranges are half-open and cover the MTP union.
    ``reduce_info`` is [batch, 2]: first packed task, actual task count.
    ``arrival_counters`` is [batch, num_kv_heads, ARRIVAL_COUNTER_STRIDE]
    int32 and zero between decodes: gfx1250 decodes that merge partitions in
    the tile kernel count finished tasks in slot 0 and the last one resets it,
    so decodes running concurrently must not share a plan. ``None`` keeps the
    shared reducer.
    """

    work_info: torch.Tensor
    reduce_info: torch.Tensor
    num_kv_heads: int
    max_partitions: int
    sliding_window: int = 0
    query_length: int = 1
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE
    arrival_counters: torch.Tensor | None = None

    @property
    def capacity(self) -> int:
        return self.work_info.shape[0]

    def validate(self, batch_size: int, num_kv_heads: int, device: torch.device):
        if type(self.max_batch_size) is not int or self.max_batch_size < 1:
            raise ValueError("plan max_batch_size must be a positive int")
        if not 1 <= batch_size <= self.max_batch_size:
            raise ValueError(f"plan supports batches in [1, {self.max_batch_size}]")
        if self.num_kv_heads != num_kv_heads:
            raise ValueError("plan KV head count does not match the cache")
        num_compute_units = torch.cuda.get_device_properties(
            device
        ).multi_processor_count
        if not 1 <= self.max_partitions <= num_compute_units:
            raise ValueError(f"plan max_partitions must be in [1, {num_compute_units}]")
        if self.sliding_window < 0 or self.query_length < 1:
            raise ValueError("invalid plan sliding_window or query_length")
        if self.reduce_info.shape != (batch_size, 2):
            raise ValueError("reduce_info must have shape [batch_size, 2]")
        if self.work_info.ndim != 2 or self.work_info.shape[1] != 4:
            raise ValueError("work_info must have shape [capacity, 4]")
        slots = max(self.max_partitions, CLUSTER_PARTITIONS)
        if not batch_size <= self.capacity <= batch_size * slots:
            raise ValueError(
                "plan capacity must be in [batch, batch * max(max_partitions, "
                f"{CLUSTER_PARTITIONS})]"
            )
        metadata = [self.work_info, self.reduce_info]
        if self.arrival_counters is not None:
            counter_shape = (batch_size, num_kv_heads, ARRIVAL_COUNTER_STRIDE)
            if self.arrival_counters.shape != counter_shape:
                raise ValueError(
                    "arrival_counters must have shape "
                    "[batch_size, num_kv_heads, ARRIVAL_COUNTER_STRIDE]"
                )
            metadata.append(self.arrival_counters)
        for tensor in metadata:
            if tensor.device != device or tensor.dtype != torch.int32:
                raise ValueError("plan metadata must be int32 on the query device")
            if not tensor.is_contiguous():
                raise ValueError("plan metadata must be contiguous")


def plan_pa_decode(
    context_lengths: torch.Tensor,
    num_kv_heads: int,
    *,
    max_partitions: int | None = None,
    max_batch_size: int | None = None,
    workgroup_budget: int | None = None,
    sliding_window: int = 0,
    query_length: int = 1,
    plan: PADecodePlan | None = None,
) -> PADecodePlan:
    """Build/refresh GPU work metadata on the current stream without readback.

    Allocate outside graph capture; pass ``plan`` to refresh buffers in place.
    The budget counts task slots across KV heads before query splitting. It
    defaults to two slots per CU. On gfx950 with ``query_length`` > 1 it is
    four slots per sequence and KV head, clamped to one to two slots per CU.
    Each nonempty sequence gets at least one task. On gfx942 and gfx950, every
    batch gives a sequence of t tiles min(ceil(t / T), max_partitions) tasks,
    with T the smallest tile bound from ceil(total tiles / capacity) up whose
    tasks fit the capacity. Tasks then end close together when lengths differ.
    Elsewhere the remaining slots go to sequences in proportion to their tiles.

    ``max_partitions`` is in [1, device CU count], defaulting to CU count;
    omitting it on refresh preserves the existing limit. gfx1250 decode plans
    (query length 1, no window) for at most CU count / 16 sequences per KV head
    hold at least 16 slots per sequence, for clusters that split each sequence
    into 16 parts whatever the cap.
    ``max_batch_size`` defaults to 4096 for a new plan and is retained on refresh.
    Kernels use batch buckets with upper bounds 1, 2, 4, ... clipped to the
    device's LDS capacity, independent of ``max_batch_size``. Each bucket
    requires four LDS bytes per sequence plus scan storage. Actual batch, task
    capacity, partition cap and window are runtime values; capacity only
    specializes the block size (64--1024), and the window whether it is enabled.
    The first launch that finds no AOT entry builds every variant for this
    device (``aiter.aot.flydsl.pa_decode_plan``, ``aot_warm_up``).

    ``workgroup_budget=None`` takes twice the CU count; pass
    ``pa_decode_default_workgroup_budget`` for the shape-aware default.

    Lengths include MTP tokens. Positive windows include each query's position;
    nonpositive windows disable them. Plans cover the MTP window union: match
    the window and query length when decoding or refreshing. Dense plans use
    query length only for the gfx950 default budget.
    """
    if not isinstance(sliding_window, int):
        raise TypeError("sliding_window must be an int")
    sliding_window = max(sliding_window, 0)
    if not isinstance(query_length, int):
        raise TypeError("query_length must be an int")
    if query_length < 1:
        raise ValueError("query_length must be positive")
    if context_lengths.device.type != "cuda" or context_lengths.dtype != torch.int32:
        raise ValueError("context_lengths must be a CUDA int32 tensor")
    if context_lengths.ndim != 1 or not context_lengths.is_contiguous():
        raise ValueError("context_lengths must be a contiguous vector")
    if max_batch_size is None:
        max_batch_size = DEFAULT_MAX_BATCH_SIZE if plan is None else plan.max_batch_size
    if type(max_batch_size) is not int:
        raise TypeError("max_batch_size must be an int")
    if max_batch_size < 1:
        raise ValueError("max_batch_size must be positive")
    batch = context_lengths.numel()
    if batch < 1 or batch > max_batch_size:
        raise ValueError(f"plan supports batches in [1, {max_batch_size}]")
    if num_kv_heads < 1:
        raise ValueError("num_kv_heads must be positive")
    dev = context_lengths.device
    properties = torch.cuda.get_device_properties(dev)
    num_compute_units = properties.multi_processor_count
    shared_memory_per_block = getattr(properties, "shared_memory_per_block", None)
    if shared_memory_per_block is None:
        shared_memory_per_block = get_lds_capacity_bytes(properties.gcnArchName)
    task_end_bytes = (batch * 4 + 15) // 16 * 16
    if task_end_bytes + _PLAN_SCAN_LDS_BYTES > shared_memory_per_block:
        raise ValueError(
            f"batch={batch} exceeds planner LDS capacity: requires up to "
            f"{task_end_bytes + _PLAN_SCAN_LDS_BYTES} bytes, device supports "
            f"{shared_memory_per_block} bytes per block"
        )
    # A cap below the power-of-two bound has the same lookup depth and row path,
    # so buckets ignore it. Clip the last bucket so rounding up cannot reject a
    # batch that fits LDS.
    lds_max_batch = _lds_max_batch(shared_memory_per_block)
    max_batch = min(lds_max_batch, 1 << (batch - 1).bit_length())
    if max_partitions is None:
        max_partitions = num_compute_units if plan is None else plan.max_partitions
    if not 1 <= max_partitions <= num_compute_units:
        raise ValueError(f"max_partitions must be in [1, {num_compute_units}]")
    if plan is None:
        if workgroup_budget is None:
            # gfx950 multi-query tasks quantize and stage every query row, so
            # down to one slot per CU, with longer tasks, pays that cost less
            # often. Four slots per sequence stay so that uneven lengths can
            # still be split.
            workgroup_budget = 2 * num_compute_units
            if query_length > 1 and properties.gcnArchName.split(":", 1)[0] == "gfx950":
                workgroup_budget = min(
                    max(4 * batch * num_kv_heads, num_compute_units),
                    workgroup_budget,
                )
        if workgroup_budget < 1:
            raise ValueError("workgroup_budget must be positive")
        capacity = min(
            batch
            * max(
                max_partitions,
                _step_slots(
                    properties, batch, num_kv_heads, query_length, sliding_window
                ),
            ),
            max(batch, (workgroup_budget + num_kv_heads - 1) // num_kv_heads),
        )
        plan = PADecodePlan(
            torch.empty((capacity, 4), dtype=torch.int32, device=dev),
            torch.empty((batch, 2), dtype=torch.int32, device=dev),
            num_kv_heads,
            max_partitions,
            sliding_window,
            query_length,
            max_batch_size,
            # Zeroed once here: every decode that counts arrivals resets them.
            torch.zeros(
                (batch, num_kv_heads, ARRIVAL_COUNTER_STRIDE),
                dtype=torch.int32,
                device=dev,
            ),
        )
    else:
        if workgroup_budget is not None:
            raise ValueError("workgroup_budget is fixed when reusing a plan")
        if max_partitions != plan.max_partitions:
            raise ValueError("max_partitions must match the reused plan")
        if max_batch_size != plan.max_batch_size:
            raise ValueError("max_batch_size must match the reused plan")
        if sliding_window != plan.sliding_window:
            raise ValueError("sliding_window must match the reused plan")
        if sliding_window > 0 and query_length != plan.query_length:
            raise ValueError("query_length must match the reused plan")
    plan.validate(batch, num_kv_heads, dev)
    # The first visible token is length - window. Clamping to int32 keeps
    # every visible range, since no length exceeds it.
    window = min(query_length - 1 + sliding_window, 2**31 - 1) if sliding_window else 0
    with torch.cuda.device(dev):
        launch = compile_pa_decode_plan.lazy(
            max_batch,
            _block_threads(plan.capacity),
            sliding_window > 0,
            properties.gcnArchName.split(":", 1)[0] in ("gfx942", "gfx950"),
        )
        _run_compiled(
            launch,
            ptr_arg(context_lengths, fx.Int32),
            ptr_arg(plan.work_info, fx.Int32),
            ptr_arg(plan.reduce_info, fx.Int32),
            batch,
            plan.capacity,
            plan.max_partitions,
            window,
            torch.cuda.current_stream(dev),
        )
    return plan
