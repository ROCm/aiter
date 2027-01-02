# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import (
    const_expr,
    gpu,
    range_constexpr,
    rocdl,
)
from flydsl.expr import llvm as fx_llvm

from .tensor_shim import buf_base_i64

GFX950_DMA_BYTES = 16
GFX950_WAVE_SIZE = 64
# Keep fixed buffers stable across graph captures and cover larger split-K grids.
SPLIT_K_SEMAPHORE_MAX_LEN = 2048
# Int32 words between two tiles' split-K counters: one 128-byte line each, so the
# tiles' arrivals do not serialize on a shared line.
SPLIT_K_COUNTER_STRIDE = 32


def wait_vmcnt_and_barrier(vmcnt=0):
    rocdl.s_waitcnt(vmcnt=vmcnt)
    rocdl.s_barrier()


def wait_lds_and_barrier():
    # s_barrier does not wait for the LDS reads and writes of the wave.
    rocdl.s_waitcnt(lgkmcnt=0)
    rocdl.s_barrier()


def _global_sync_ptr(ptr, offset, dtype):
    """Naturally aligned global pointer for split-K tickets and signals."""
    size = dtype.width // 8
    address = buf_base_i64(ptr) + fx.Int64(offset) * size
    ptr_type = fx.PointerType.get(dtype.ir_type, fx.AddressSpace.Global, size)
    return fx.inttoptr(ptr_type, address)


class BlockSwizzle:
    def __init__(
        self, NUM_XCDS, NUM_PIDS_THRESHOLD, GROUP_M, GROUP_M_ON_ALL_GRIDS=False
    ):
        self.NUM_XCDS = NUM_XCDS
        self.NUM_PIDS_THRESHOLD = NUM_PIDS_THRESHOLD
        self.GROUP_M = GROUP_M
        # False: a grid with no XCD remap keeps the row-major order.
        self.GROUP_M_ON_ALL_GRIDS = GROUP_M_ON_ALL_GRIDS

    @flyc.jit
    def swizzle(self, num_pid_m, num_pid_n, pid):
        simple_m = pid // num_pid_n
        simple_n = pid % num_pid_n
        if const_expr(self.GROUP_M <= 0):
            return simple_m, simple_n
        num_xcds = self.NUM_XCDS
        swizzle_threshold = self.NUM_PIDS_THRESHOLD
        num_wg = num_pid_m * num_pid_n
        linear_id = pid
        intra_xcd = linear_id // num_xcds
        xcd = linear_id % num_xcds
        wgid = xcd * (num_wg // num_xcds) + intra_xcd
        if const_expr(self.GROUP_M_ON_ALL_GRIDS):
            use_xcd = (num_wg >= swizzle_threshold) & ((num_wg % num_xcds) == 0)
            wgid = use_xcd.select(wgid, linear_id)
        group_m = self.GROUP_M
        wgid_per_group = group_m * num_pid_n
        group_id = wgid // wgid_per_group
        intra_group = wgid % wgid_per_group
        first_pid_m = group_id * group_m
        remaining_m = num_pid_m - first_pid_m
        group_size_m = (remaining_m < group_m).select(remaining_m, group_m)
        swizzled_n = intra_group // group_size_m
        swizzled_m = first_pid_m + (intra_group % group_size_m)
        if const_expr(self.GROUP_M_ON_ALL_GRIDS):
            return swizzled_m, swizzled_n
        use_simple = (num_wg < swizzle_threshold) | ((num_wg % num_xcds) != 0)
        return (
            use_simple.select(simple_m, swizzled_m),
            use_simple.select(simple_n, swizzled_n),
        )


@flyc.jit
def _atomic_i32(ptr, op, val):
    return fx.Int32(
        llvm.atomicrmw(
            op,
            ptr.llvm_ptr,
            fx.as_ir_value(fx.Int32(val)),
            llvm.AtomicOrdering.monotonic,
            syncscope="agent",
            alignment=4,
        )
    )


class SplitKReduction:
    """Deterministic fp32 split-K reduction.

    Every workgroup stores its fp32 partial, waits for the stores to land, then
    counts itself in on the tile's counter. The last split to arrive adds every
    split's partial in split order, so the sum does not depend on arrival order,
    and writes C once; no workgroup waits for another (the shared reduction
    below spreads the adds over the splits, which wait a bounded time for each
    other). The counter increments
    with wrap at SPLIT_K - 1, so the last arrival also resets it for the next
    launch. Partials use sc1 buffer stores and loads, which are coherent at agent
    scope (what LLVM emits for monotonic agent-scope accesses), so no cache-wide
    fence is needed. Partials are thread-major float4 groups of the MMA
    fragments, or row-major float4 vectors under the one-pass slice-K combine;
    ``tid`` and ``THREADS`` index the threads that hold the tile. Groups and
    vectors outside C take an offset beyond the workspace, so the bounds-checked
    buffer drops their stores and returns zeros without touching memory.
    """

    SC1 = 16  # buffer cache policy: coherent at agent scope
    # Element offset past any workspace (validation keeps it below 2**31 bytes).
    SKIP = (2**31 - 16) // 4

    # Polls of a helping split before it leaves the reduction to the last arrival.
    HELP_POLLS = 64

    def __init__(self, SPLIT_K, TILE_ELEMS, THREADS, HELP_POLLS=HELP_POLLS):
        self.SPLIT_K = SPLIT_K
        self.TILE_ELEMS = TILE_ELEMS
        self.THREADS = THREADS
        self.HELP_POLLS = HELP_POLLS

    @flyc.jit
    def init(self, semaphore, workspace, flag_ptr, tid, tile_idx, ks_idx):
        self.counter_ptr = _global_sync_ptr(
            semaphore, tile_idx * SPLIT_K_COUNTER_STRIDE, fx.Int32
        )
        self.help_flag_ptr = flag_ptr + 1
        # Bounds-checked: a slot past the workspace drops stores and reads zero.
        self.slots = fx.logical_divide(
            fx.rocdl.make_buffer_tensor(workspace, max_size=False),
            fx.make_layout(1, 1),
        )
        self.flag_ptr = flag_ptr
        self.tid = tid
        self.ks_idx = ks_idx
        self.tile_base = tile_idx * (self.SPLIT_K * self.TILE_ELEMS)
        self.copy_atom = fx.make_copy_atom(
            fx.rocdl.BufferCopy128b(self.SC1), fx.Float32
        )

    def _at(self, offset, valid):
        return fx.slice(self.slots, (None, valid.select(offset, fx.Int32(self.SKIP))))

    def _slot(self, ks, group, live=None):
        offset = (
            self.tile_base
            + ks * self.TILE_ELEMS
            + (group * self.THREADS + self.tid) * 4
        )
        if const_expr(live is not None):
            return self._at(offset, live(group))
        return fx.slice(self.slots, (None, offset))

    def store_partial(self, frags, live=None):
        """Store the fp32 partial; ``live(group)``, if given, skips groups that
        hold only rows past M."""
        group = 0
        for frag in frags:
            for i in range_constexpr(fx.size(frag.shape).unpack() // 4):
                vec = fx.make_rmem_tensor(4, fx.Float32)
                vec.store(
                    fx.Vector.from_elements(
                        [frag[i * 4 + e] for e in range_constexpr(4)], fx.Float32
                    )
                )
                fx.copy(self.copy_atom, vec, self._slot(self.ks_idx, group, live))
                group += 1

    def _vec_slot(self, ks, vector_idx, valid):
        return self._at(self.tile_base + ks * self.TILE_ELEMS + vector_idx * 4, valid)

    def store_partial_vec(self, vector_idx, vals, valid):
        """Store float4 ``vector_idx`` of this split's row-major partial tile."""
        vec = fx.make_rmem_tensor(4, fx.Float32)
        vec.store(fx.Vector.from_elements(vals, fx.Float32))
        fx.copy(self.copy_atom, vec, self._vec_slot(self.ks_idx, vector_idx, valid))

    def load_partial_vec(self, ks, vector_idx, valid):
        part = fx.make_rmem_tensor(4, fx.Float32)
        fx.copy(self.copy_atom, self._vec_slot(ks, vector_idx, valid), part)
        return [part[e] for e in range_constexpr(4)]

    @flyc.jit
    def arrive(self):
        """Count this split in once its partial has landed; true in every thread
        of the tile's last split to arrive."""
        rocdl.s_waitcnt(vmcnt=0)
        # The flag sits in shared C, which aliases the A/B stages: the barrier also
        # waits for the K loop of every wave before it is written.
        gpu.barrier()
        if fx.thread_idx.x == 0:
            old = llvm.atomicrmw(
                llvm.AtomicBinOp.uinc_wrap,
                self.counter_ptr.llvm_ptr,
                fx.as_ir_value(fx.Int32(self.SPLIT_K - 1)),
                llvm.AtomicOrdering.monotonic,
                syncscope="agent",
                alignment=4,
            )
            last = fx.Int32(old) == (self.SPLIT_K - 1)
            fx.ptr_store(last.select(fx.Int32(1), fx.Int32(0)), self.flag_ptr)
        gpu.barrier()
        return fx.ptr_load(self.flag_ptr) != 0

    # Shared reduction: one word per tile holds the arrival count (bits 0-7) and
    # one promise bit per split (bits 8-23). Every split arrives with its
    # promise bit set: it will reduce its own range of the tile once every
    # split arrived. If its polls run out first it withdraws the promise with a
    # CAS, which fails once the last split arrived, so the last arrival's atomic
    # returns exactly the promises that will be kept; it reduces every other
    # range. Every wait is bounded, so no split depends on one that is not
    # resident.
    PROMISE_SHIFT = 8

    @flyc.jit
    def arrive_poll(self):
        """Count in with a promise and, if this split is not the last to arrive,
        poll (at most HELP_POLLS times) until every split arrived. Returns, in
        every thread, the word before this arrival; ``arrived()`` then tells
        whether every split has arrived. The last arrival also clears the word
        for the next launch."""
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if fx.thread_idx.x == 0:
            inc = fx.Int32(1) + (fx.Int32(1) << (self.ks_idx + self.PROMISE_SHIFT))
            old = _atomic_i32(self.counter_ptr, llvm.AtomicBinOp.add, inc)
            done = fx.Int32(0)
            if (old & 0xFF) == (self.SPLIT_K - 1):
                _atomic_i32(self.counter_ptr, llvm.AtomicBinOp.xchg, 0)
                done = fx.Int32(1)
            else:
                polls = fx.Int32(0)
                while (done == 0) & (polls < self.HELP_POLLS):
                    w = fx.Int32(
                        fx.generic_load(
                            self.counter_ptr,
                            memory_order=fx.AtomicOrdering.Monotonic,
                            syncscope="agent",
                        )
                    )
                    done = self._all_arrived(w)
                    polls = polls + 1
            fx.ptr_store(old, self.flag_ptr)
            fx.ptr_store(done, self.help_flag_ptr)
        gpu.barrier()
        return fx.ptr_load(self.flag_ptr)

    def arrived(self):
        return fx.ptr_load(self.help_flag_ptr)

    def _all_arrived(self, w):
        return ((w == 0) | ((w & 0xFF) == self.SPLIT_K)).select(
            fx.Int32(1), fx.Int32(0)
        )

    @flyc.jit
    def withdraw(self):
        """Withdraw this split's promise once its own range has landed; in every
        thread, 1 if withdrawn, 0 if the last split arrived first (the CAS fails
        then, and this split must keep the promise)."""
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if fx.thread_idx.x == 0:
            mine = fx.Int32(1) << (self.ks_idx + self.PROMISE_SHIFT)
            w = _atomic_i32(self.counter_ptr, llvm.AtomicBinOp._or, 0)
            done = self._all_arrived(w)
            withdrawn = fx.Int32(0)
            # The CAS also fails when another split arrives or withdraws: retry.
            while (done == 0) & (withdrawn == 0):
                seen, _ = fx_llvm.atomic_cas(
                    self.counter_ptr, w, w - mine, syncscope="agent"
                )
                withdrawn = (seen == w).select(fx.Int32(1), fx.Int32(0))
                w = seen
                done = self._all_arrived(w)
            fx.ptr_store(withdrawn, self.help_flag_ptr + 1)
        gpu.barrier()
        return fx.ptr_load(self.help_flag_ptr + 1)

    def accumulate(self, frag, first_group, init_frag, own_split=None, live=None):
        """Set ``frag`` to init + every split's partial, in split order;
        ``init_frag`` writes the bias (or zero) into ``frag``. With ``own_split``
        (this split's index, a constant), this split's partial is taken from
        ``frag`` instead of being read back. ``live(group)`` skips padding groups."""
        groups = fx.size(frag.shape).unpack() // 4
        if const_expr(own_split is not None):
            own = [frag[j] for j in range_constexpr(groups * 4)]
        init_frag()
        for ks in range_constexpr(self.SPLIT_K):
            for i in range_constexpr(groups):
                if const_expr(ks == own_split):
                    for e in range_constexpr(4):
                        frag[i * 4 + e] = frag[i * 4 + e] + own[i * 4 + e]
                else:
                    partial = fx.make_rmem_tensor(4, fx.Float32)
                    fx.copy(
                        self.copy_atom, self._slot(ks, first_group + i, live), partial
                    )
                    for e in range_constexpr(4):
                        frag[i * 4 + e] = frag[i * 4 + e] + partial[e]


def make_lds_layout(rows, block_k):
    swizzle = fx.static(fx.SwizzleType.get(3, 3, 3))
    return fx.make_composed_layout(
        swizzle,
        fx.make_ordered_layout((rows, block_k), (1, 0)),
    )


def make_transposed_lds_layout(rows, block_k):
    # Preserve the 16-element groups required by ds_read_tr16 and XOR low K
    # bits into contiguous-dimension bits [4:6] to spread LDS bank accesses.
    base_layout = fx.make_ordered_layout((rows, block_k), (0, 1))
    if const_expr(rows == 64):
        trans_swizzle = fx.static(fx.SwizzleType.get(2, 4, 2))
        return fx.make_composed_layout(trans_swizzle, base_layout)
    if const_expr(rows == 128):
        trans_swizzle = fx.static(fx.SwizzleType.get(2, 4, 3))
        return fx.make_composed_layout(trans_swizzle, base_layout)
    if const_expr(rows == 256):
        trans_swizzle = fx.static(fx.SwizzleType.get(2, 4, 4))
        return fx.make_composed_layout(trans_swizzle, base_layout)
    return base_layout


def get_wave_lds_offset(tid, async_load_bytes):
    return rocdl.readfirstlane(
        fx.Int64.ir_type,
        fx.Int64(tid // GFX950_WAVE_SIZE * GFX950_WAVE_SIZE * async_load_bytes),
    )


def swizzled_col_idx(row, col, layout, block_k):
    elem_offset = fx.get_scalar(fx.crd2idx((row, col), layout))
    return elem_offset % block_k


def transposed_contiguous_idx(idx, k_idx, layout, rows):
    # The XOR swizzle is self-inverse. Given the physical contiguous
    # position written by direct-to-LDS DMA, select the logical global
    # vector that belongs at that position.
    elem_offset = fx.get_scalar(fx.crd2idx((idx, k_idx), layout))
    return elem_offset % rows
