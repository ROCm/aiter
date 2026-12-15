# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 FlyDSL Project Contributors

"""GPU work planning for FlyDSL paged attention with mixed context lengths."""

from dataclasses import dataclass
from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.jit.utils.chip_info import get_lds_capacity_bytes

from .tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    _run_compiled,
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
    scan_tiles = fx.coop.BlockScan[fx.Int64, threads]
    scan_counts = fx.coop.BlockScan[fx.Int32, threads]
    reduce_rows = fx.coop.BlockReduce[fx.Int32, threads]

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
        work = ptr_buf_tensor(work_ptr)
        reduce_info = ptr_buf_tensor(reduce_ptr)
        smem = fx.SharedAllocator()
        tile_storage = smem.allocate(scan_tiles.SharedStorage).peek()
        count_storage = smem.allocate(scan_counts.SharedStorage).peek()
        row_storage = smem.allocate(reduce_rows.SharedStorage).peek()
        task_ends = smem.allocate(TaskStorage).peek().ends
        # Each thread owns consecutive rows, so scans of per-thread totals
        # preserve sequence order. Buckets that fit the block give each thread
        # at most one row; larger ones walk rows with runtime bounds, so padding
        # rows cost nothing and register use does not grow with the bucket.
        single = max_batch <= threads
        if fx.const_expr(single):
            row = fx.Int32(tid)
            row_ctx = fx.Int32(0)
            if row < batch:
                row_ctx = lengths[row]
            _, thread_tiles = visible_tiles(row_ctx, window)
            thread_rows = fx.Int32(thread_tiles > 0)
        else:
            rows = (batch + threads - 1) // threads
            row_begin = fx.min(fx.Int32(tid) * rows, batch)
            row_end = fx.min(row_begin + rows, batch)
            thread_tiles = fx.Int64(0)
            thread_rows = fx.Int32(0)
            for seq in range(row_begin, row_end):
                _, tiles = visible_tiles(lengths[seq], window)
                thread_tiles = thread_tiles + tiles
                thread_rows = thread_rows + fx.Int32(tiles > 0)

        cumulative, total = scan_tiles.exclusive_with_aggregate(
            thread_tiles, fx.ReductionOp.ADD, storage=tile_storage
        )
        total = fx.max(total, fx.Int64(1))
        remaining = fx.Int64(
            capacity - reduce_rows(thread_rows, fx.ReductionOp.ADD, storage=row_storage)
        )
        if fx.const_expr(single and balanced):
            # Smallest per-task tile bound T with sum(min(ceil(t / T), P)) <=
            # capacity. ceil(total / capacity) bounds it below; with one slot
            # per nonempty row reserved, ceil(total / (capacity - rows)) is
            # feasible. The search halves [lo, hi] once per bit of hi - lo.
            # 2**23 tiles (an int32 context) already gives every row one task,
            # so the bounds clamp there and the search runs in int32.
            cap = fx.Int64(capacity)
            spare = fx.max(remaining, fx.Int64(1))
            lo64 = fx.max((total + cap - 1) // cap, fx.Int64(1))
            hi64 = fx.max((total + spare - 1) // spare, lo64)
            hi = fx.Int32(fx.min(hi64, fx.Int64(1 << 23)))
            lo = fx.Int32(fx.min(lo64, fx.Int64(1 << 23)))
            # A full plan (one slot per nonempty row) has only one choice.
            lo = (remaining > fx.Int64(0)).select(lo, hi)
            row_tiles = fx.Int32(thread_tiles)
            steps = fx.Int32(0)
            if hi > lo:
                span = fx.Vector.from_elements(
                    [fx.Float32(hi - lo)], dtype=fx.Float32
                ).bitcast(fx.Int32)[0]
                steps = ((span >> 23) & fx.Int32(0xFF)) - fx.Int32(126)
            for _, bounds in range(0, steps, 1, init=[lo, hi]):
                lo, hi = bounds
                mid = (lo + hi) >> 1
                need = fx.Int32(0)
                if row_tiles > 0:
                    need = fx.min((row_tiles + mid - 1) // mid, max_parts)
                fx.gpu.barrier()
                need = reduce_rows(need, fx.ReductionOp.ADD, storage=row_storage)
                fits = need <= capacity
                results = yield [fits.select(lo, mid + 1), fits.select(mid, hi)]
            lo, hi = results
            thread_tasks = fx.Int32(0)
            if row_tiles > 0:
                thread_tasks = fx.min((row_tiles + lo - 1) // lo, max_parts)
        elif fx.const_expr(single):
            # Empty and padding rows get no tasks; skip their Int64 divisions.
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
                reduce_info[row * 2] = row_start
                reduce_info[row * 2 + 1] = thread_tasks
                task_ends[row] = row_start + thread_tasks
        else:
            # Rows are thread-private here; convert counts to ends in place.
            for seq in range(row_begin, row_end):
                count = task_ends[seq]
                reduce_info[seq * 2] = row_start
                reduce_info[seq * 2 + 1] = count
                row_start = row_start + count
                task_ends[seq] = row_start
        fx.gpu.barrier()

        # Spread packed task writes across all threads, including small batches
        # with many partitions. Upper-bound search skips repeated ends from empty
        # rows and uses one LDS int32 per sequence (16 KiB at the default cap).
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
                ctx = lengths[seq]
                first, num_tiles = visible_tiles(ctx, window)
                part = fx.Int64(slot - start)
                work[slot * 4] = seq
                work[slot * 4 + 1] = fx.Int32(first + part * num_tiles // count)
                work[slot * 4 + 2] = fx.Int32(first + (part + 1) * num_tiles // count)
                work[slot * 4 + 3] = ctx
            else:
                # Padding is disjoint from active records, even for empty batches.
                for field in fx.range_constexpr(4):
                    work[slot * 4 + field] = fx.Int32(0)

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


# Query-map CTAs per launch at most; each recomputes the batch's block ends.
_QUERY_MAP_MAX_CTAS = 1024


@aot_factory("pa_decode_query_block_map")
@cache
def compile_query_block_map(max_batch, threads, query_block, longest_first=False):
    """Split varlen queries into blocks of ``query_block`` in sequence order.

    Slot p of ``query_map`` gets (first query row, sequence, valid queries, 0)
    and ``contexts[p]`` the KV tokens its last query sees; slots past the last
    block get no queries and no context. Batch and capacity are runtime values.

    ``longest_first`` orders live blocks by context, longest first, ties in
    sequence order (a stable descending sort). A block's position is a count
    over the batch, which one wave splits across its lanes; without it each
    thread maps one slot. Every CTA scans the batch's block ends into LDS, then
    takes a grid-strided share of the slots.
    """
    scan_blocks = fx.coop.BlockScan[fx.Int32, threads]
    wave = 64
    waves = threads // wave

    @fx.struct
    class EndStorage:
        ends: fx.Array[fx.Int32, max_batch, 16]
        # Per sequence, for longest_first: KV minus query tokens, and the
        # context of its last block.
        offsets: fx.Array[fx.Int32, max_batch if longest_first else 1, 16]
        lengths: fx.Array[fx.Int32, max_batch if longest_first else 1, 16]

    lookup_bits = (max_batch - 1).bit_length()

    def queries_of(cu, seq, num_tokens):
        # Rows past num_tokens are not in q: their blocks do not exist.
        return fx.min(cu[seq + 1], num_tokens) - fx.min(cu[seq], num_tokens)

    def blocks_of(cu, seq, num_tokens):
        return (queries_of(cu, seq, num_tokens) + (query_block - 1)) // query_block

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def query_block_map_kernel(
        cu_seqlens_ptr: fx.Pointer,
        lengths_ptr: fx.Pointer,
        map_ptr: fx.Pointer,
        contexts_ptr: fx.Pointer,
        batch: fx.Int32,
        capacity: fx.Int32,
        num_tokens: fx.Int32,
        num_ctas: fx.Int32,
    ):
        tid = fx.thread_idx.x
        cta = fx.Int32(fx.block_idx.x)
        cu = ptr_buf_tensor(cu_seqlens_ptr)
        lengths = ptr_buf_tensor(lengths_ptr)
        query_map = ptr_buf_tensor(map_ptr)
        contexts = ptr_buf_tensor(contexts_ptr)
        smem = fx.SharedAllocator()
        scan_storage = smem.allocate(scan_blocks.SharedStorage).peek()
        storage = smem.allocate(EndStorage).peek()
        block_ends = storage.ends
        rows = (batch + threads - 1) // threads
        row_begin = fx.min(fx.Int32(tid) * rows, batch)
        row_end = fx.min(row_begin + rows, batch)
        thread_blocks = fx.Int32(0)
        for seq in range(row_begin, row_end):
            thread_blocks = thread_blocks + blocks_of(cu, seq, num_tokens)
        row_start, _ = scan_blocks.exclusive_with_aggregate(
            thread_blocks, fx.ReductionOp.ADD, storage=scan_storage
        )
        for seq in range(row_begin, row_end):
            row_start = row_start + blocks_of(cu, seq, num_tokens)
            block_ends[seq] = row_start
            if fx.const_expr(longest_first):
                offset = lengths[seq] - (cu[seq + 1] - cu[seq])
                storage.offsets[seq] = offset
                # The last block's context, short of the KV length if q
                # truncates the sequence.
                storage.lengths[seq] = offset + queries_of(cu, seq, num_tokens)
        fx.gpu.barrier()

        def rank_of(seq, block, num_blocks, first, step):
            """This lane's share (sequences first, first + step, ...) of the blocks
            sorting before (seq, block): longer, or as long and earlier.

            Ordering keys are block contexts without the clamp at zero: block b
            of n has key offset + b_end with b_end = b + 1 blocks of queries,
            except the last, whose key is its stored context. Keys rise
            strictly within a sequence, so each sequence's count is closed-form.
            """
            offset = storage.offsets[seq]
            key = (block == num_blocks - 1).select(
                storage.lengths[seq], offset + (block + 1) * query_block
            )
            rank = fx.Int32(0)
            for other in range(first, batch, step):
                prev = block_ends[fx.max(other - 1, 0)]
                blocks = block_ends[other] - (other > 0).select(prev, fx.Int32(0))
                gap = key - storage.offsets[other]
                last = storage.lengths[other]
                # Non-last blocks with keys <= key: b_end in [1, gap // qb].
                inner = fx.max(blocks - 1, 0)
                below = fx.min(fx.max(gap // query_block, 0), inner)
                longer = fx.Int32(last > key) + inner - below
                ties = fx.Int32(last == key) + fx.Int32(
                    (gap >= query_block)
                    & (gap % query_block == 0)
                    & (gap // query_block <= inner)
                )
                live = blocks > 0
                rank = rank + live.select(longer, fx.Int32(0))
                rank = rank + (live & (other < seq)).select(ties, fx.Int32(0))
            return rank

        def write_map(query_map, contexts, slot_first, slot_step):
            last_row = fx.max(num_tokens - 1, 0)
            total_blocks = block_ends[batch - 1]
            for slot in range(slot_first, capacity, slot_step):
                seq = fx.Int32(-1)
                for bit in fx.range_constexpr(lookup_bits - 1, -1, -1):
                    candidate = seq + (1 << bit)
                    if candidate < batch:  # noqa: SIM102 -- guard the LDS read
                        if block_ends[candidate] <= slot:
                            seq = candidate
                live = slot < total_blocks
                seq = fx.min(seq + 1, batch - 1)
                first_block = fx.Int32(0)
                if seq > 0:
                    first_block = block_ends[seq - 1]
                query0 = cu[seq]
                seq_queries = cu[seq + 1] - query0
                first = (slot - first_block) * query_block
                row = query0 + first
                valid = fx.min(
                    fx.min(seq_queries - first, num_tokens - row), query_block
                )
                valid = live.select(fx.max(valid, 0), 0)
                ctx = fx.max(lengths[seq] - seq_queries + first + valid, 0)
                dest = slot
                if fx.const_expr(longest_first):
                    # The slot is wave-uniform: every lane stores the same record.
                    lane = fx.Int32(tid) % wave
                    block = slot - first_block
                    rank = rank_of(
                        seq, block, block_ends[seq] - first_block, lane, wave
                    )
                    rank = fx.coop.warp_reduce(rank, fx.ReductionOp.ADD)
                    # Dead slots keep their place after every live block.
                    dest = live.select(rank, slot)
                query_map[dest * 4] = fx.min(fx.max(row, 0), last_row)
                query_map[dest * 4 + 1] = seq
                query_map[dest * 4 + 2] = valid
                query_map[dest * 4 + 3] = fx.Int32(0)
                contexts[dest] = live.select(ctx, 0)

        # Captured tensors written under a runtime branch would become branch
        # state: pass them in.
        if fx.const_expr(longest_first):
            write_map(
                query_map,
                contexts,
                cta * waves + fx.Int32(tid) // wave,
                num_ctas * waves,
            )
        else:
            write_map(
                query_map, contexts, cta * threads + fx.Int32(tid), num_ctas * threads
            )

    @flyc.jit
    def launch(
        cu_seqlens: fx.Pointer,
        lengths: fx.Pointer,
        query_map: fx.Pointer,
        contexts: fx.Pointer,
        batch: fx.Int32,
        capacity: fx.Int32,
        num_tokens: fx.Int32,
        num_ctas: fx.Int32,
        stream: fx.Stream,
    ):
        query_block_map_kernel(
            cu_seqlens,
            lengths,
            query_map,
            contexts,
            batch,
            capacity,
            num_tokens,
            num_ctas,
        ).launch(grid=(num_ctas, 1, 1), block=(threads, 1, 1), stream=stream)

    return launch


def build_query_block_map(
    cu_seqlens_q,
    seqused_k,
    num_tokens,
    query_block,
    query_map,
    contexts,
    longest_first=False,
):
    """Fill ``query_map`` [capacity, 4] and ``contexts`` [capacity] on the GPU.

    ``capacity`` must hold ``ceil(num_tokens / query_block) + batch`` blocks;
    query rows of ``cu_seqlens_q`` past ``num_tokens`` get no blocks.
    """
    batch = seqused_k.numel()
    if batch < 1:
        raise ValueError("build_query_block_map needs at least one sequence")
    capacity = query_map.shape[0]
    max_batch = 1 << (batch - 1).bit_length()
    threads = 1024
    per_cta = threads // 64 if longest_first else threads
    num_ctas = max(1, min(-(-capacity // per_cta), _QUERY_MAP_MAX_CTAS))
    launch = compile_query_block_map.lazy(
        max_batch, threads, query_block, bool(longest_first)
    )
    _run_compiled(
        launch,
        ptr_arg(cu_seqlens_q, fx.Int32),
        ptr_arg(seqused_k, fx.Int32),
        ptr_arg(query_map, fx.Int32),
        ptr_arg(contexts, fx.Int32),
        batch,
        capacity,
        num_tokens,
        num_ctas,
        torch.cuda.current_stream(seqused_k.device),
    )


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
    Each nonempty sequence gets at least one task. Elsewhere the remaining
    slots go to sequences in proportion to their tiles. On gfx942 and gfx950,
    batches that fit one row per planner thread instead give a sequence of t
    tiles min(ceil(t / T), max_partitions) tasks, with T the smallest tile
    bound from ceil(total tiles / capacity) up whose tasks fit the capacity. Tasks
    then end close together when lengths differ.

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
    with torch.cuda.device(dev):
        refresh_plan(
            plan,
            context_lengths,
            lds_max_batch,
            properties.gcnArchName.split(":", 1)[0] in ("gfx942", "gfx950"),
            torch.cuda.current_stream(dev),
        )
    return plan


def refresh_plan(plan, context_lengths, lds_max_batch, balanced, stream):
    """Launch ``plan``'s refresh from ``context_lengths`` on ``stream``, unchecked.

    For callers that build a valid plan per call: ``plan_pa_decode`` without its
    validation. ``lds_max_batch`` is ``_lds_max_batch`` of the device's LDS bytes
    and ``balanced`` its gfx942/gfx950 split; the current device must own the
    tensors.
    """
    batch = context_lengths.numel()
    # The first visible token is length - window. Clamping to int32 keeps
    # every visible range, since no length exceeds it.
    window = (
        min(plan.query_length - 1 + plan.sliding_window, 2**31 - 1)
        if plan.sliding_window
        else 0
    )
    launch = compile_pa_decode_plan.lazy(
        min(lds_max_batch, 1 << (batch - 1).bit_length()),
        _block_threads(plan.capacity),
        plan.sliding_window > 0,
        balanced,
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
        stream,
    )
