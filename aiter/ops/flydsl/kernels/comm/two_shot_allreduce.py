# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 two-shot all-reduce of large bf16 messages: pushed reduce-scatter,
then pushed all-gather, both in flight at once.

Rank ``r`` owns segment ``r`` of the message. Exact: fp32 sum in rank order, one
rounding, the same bits on every rank. One block per compute unit lives for the
whole message, and each of its waves has one role:

* ``send``   pushes the peers' segments of the input into their inboxes,
* ``reduce`` polls the reduce-scatter inbox, sums, stores the own segment and
  leaves the sums in LDS,
* ``push``   pushes the sums from LDS into the all-gather inboxes of the peers,
* ``gather`` polls the all-gather inbox and stores the peers' segments.

A wave that polls so has no store to a peer of its own to wait for, and the slow
links are never idle while a wave sums.

The payload is its own flag, as in ``one_shot_allreduce``, but per 32-bit word: a
word has arrived once its upper half-word is not ``0xFFFF``. The reader puts the
sentinel back.

Reuse of the inboxes. A rank starts call ``c`` after it took data of call
``c - 1`` from every peer, so every peer has ended call ``c - 2``: the
reduce-scatter inbox has two banks, for even and odd calls. A rank pushes a sum of
call ``c`` after it took the addends of call ``c`` from every peer, so every peer
has ended call ``c - 1``: the all-gather inbox needs one bank.

Progress. Blocks start in order, and perhaps not all of them are resident. The first
two chunks of a wave follow from its place, so the same block takes them on every
rank. The later ones come from a counter per role. ``send`` waits for nobody, and a
``reduce`` wave takes from the counter only once its second chunk has arrived, so
whoever holds a later chunk can finish it. The first block that has not ended is
resident on every rank and can always go on.

Every inbox and tensor is accessed through a buffer descriptor as long as the
segment: the hardware drops what lies past the end, so tails need no branch.
"""

from functools import reduce
from operator import add, or_

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from ..communication_ops_utils import (
    _to_ptr_shared,
    atomic_add_agent,
    load_i32_lds,
    store_i32_global_system_monotonic,
    store_i32_lds,
    wave_uniform_i32,
)
from ..kernels_common import pin_i32
from ..tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)
from .transport import (
    _buffer_load,
    _buffer_ptr,
    _buffer_store,
    atom_bf16_to_f32,
    atom_f32_to_bf16,
)

WAVE = 32
ROLES = 4
# A row is 16 bytes per lane of a wave.
ROW_BYTES = WAVE * 16
ROW_I32 = ROW_BYTES // 4
# Cache policies on gfx12: scope DEV for the state, scope SYS for the inboxes.
_SCOPE_DEV = 2 << 3
_SCOPE_SYS = 3 << 3
SENTINEL_FILL_BYTE = 0xFF
# A word below this has arrived.
_PENDING_U32 = 0xFFFF0000
# State buffer, in i32: one call number per block, 64 B apart, the error line
# (error word, then the address of its copy for the host), then the chunk counters
# of send, reduce and gather, one set per bank.
_LINE_I32 = 16
_COUNTER_I32 = 32
_COUNTER_SET_I32 = 4 * _COUNTER_I32
# An LDS trip is shorter than a trip to the inbox.
_LDS_TRIPS = 8
MAX_WORLD = 8


def two_shot_state_i32(blocks: int) -> int:
    """Size of the zero-initialized state buffer, in i32."""
    return (blocks + 4) * _LINE_I32 + 2 * _COUNTER_SET_I32


def host_error_at_i32(blocks: int) -> int:
    """Where the host stores the address of its copy of the error word, 64 bits."""
    return blocks * _LINE_I32 + 2


def two_shot_inbox_slots(world_size: int) -> int:
    """Segments an inbox holds: two reduce-scatter banks and one all-gather."""
    return 3 * (world_size - 1)


def _u32(vec_i32):
    return vec_i32.bitcast(fx.Uint32)


def _mark_sent(vec_i32):
    """``0xFFFF`` in the upper half-word of a word turned into ``0x7FFF``, also a
    NaN, so that no payload looks like the sentinel."""
    u = _u32(vec_i32)
    return (
        (u >= fx.Uint32(_PENDING_U32))
        .select(u & fx.Uint32(0x7FFFFFFF), u)
        .bitcast(fx.Int32)
    )


def _late_lanes(vecs_i32):
    """Mask of the lanes for which a word of *vecs_i32* has not arrived."""
    top = reduce(fx.max, [_u32(v)[e] for v in vecs_i32 for e in range(v.numel)])
    # FlyDSL has no typed ballot.
    return fx.Int32(rocdl.ballot(T.i32, top >= fx.Uint32(_PENDING_U32)))


def make_two_shot_allreduce_kernel(
    *, world_size: int, rank: int, blocks: int, waves: int, rows: int, slots: int
):
    """Build the kernel for *rank*.

    ``waves``: waves per role in a block. ``rows``: rows of a chunk, per peer.
    ``slots``: chunks the LDS ring between a reduce and a push wave holds.
    """
    if world_size not in (2, 4, 8) or not 0 <= rank < world_size:
        raise ValueError(f"bad rank {rank} of {world_size}")
    if min(blocks, waves, rows, slots) < 1 or slots & (slots - 1) or waves > 8:
        raise ValueError(
            f"bad setting: {blocks} blocks, {waves} waves, {rows} rows, {slots} slots"
        )
    n_peers = world_size - 1
    # Peer d in push order, and slot s of the inboxes, belong to these ranks.
    ranks = [(rank + 1 + d) % world_size for d in range(n_peers)]
    chunk_bytes = rows * ROW_BYTES
    threads = ROLES * waves * WAVE
    ring_i32 = waves * slots * rows * ROW_I32

    @fx.struct
    class Shared:
        ring: fx.Array[fx.Int32, ring_i32, 16]
        chunk: fx.Array[fx.Int32, waves * slots]  # chunk in a ring slot, -1: end
        # A word per lane of the first wave: call number, error word of the calls
        # before, then per pair of reduce and push waves the slots filled and freed.
        head: fx.Array[fx.Int32, WAVE]

    name = (
        f"two_shot_allreduce_ws{world_size}_r{rank}_g{blocks}_w{waves}_c{rows}_s{slots}"
    )

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def two_shot_allreduce(
        inp_ptr: fx.Int64,
        out_ptr: fx.Int64,
        state_ptr: fx.Int64,
        stride: fx.Int64,
        nbytes: fx.Int32,
        wait_trips: fx.Int32,
        inbox0: fx.Int64,
        inbox1: fx.Int64,
        inbox2: fx.Int64,
        inbox3: fx.Int64,
        inbox4: fx.Int64,
        inbox5: fx.Int64,
        inbox6: fx.Int64,
        inbox7: fx.Int64,
    ):
        inboxes = [inbox0, inbox1, inbox2, inbox3, inbox4, inbox5, inbox6, inbox7]
        tid = fx.Int32(gpu.thread_id("x"))
        bid = fx.Int32(gpu.block_id("x"))
        lane = tid & fx.Int32(WAVE - 1)
        wave = wave_uniform_i32(tid >> fx.Int32(5))
        role = wave // fx.Int32(waves)
        k = wave - role * fx.Int32(waves)

        lds = fx.SharedAllocator().allocate(Shared).peek()
        ring_addr = fx.Int64(fx.ptrtoint(lds.ring.ptr))
        chunk_addr = fx.Int64(fx.ptrtoint(lds.chunk.ptr))
        head_addr = fx.Int64(fx.ptrtoint(lds.head.ptr))
        filled_addr = head_addr + fx.Int64((k + fx.Int32(2)) * 4)
        freed_addr = filled_addr + fx.Int64(waves * 4)

        state = _buffer_ptr(state_ptr, T.i32, 4)
        call_at = bid * fx.Int32(_LINE_I32)
        error_at = fx.Int32(blocks * _LINE_I32)
        call_vec = _buffer_load(state, call_at, 1, fx.Int32, _SCOPE_DEV)
        error_vec = _buffer_load(state, error_at, 1, fx.Int32, _SCOPE_DEV)

        def _store_state(index, value):
            word = fx.Vector.from_elements([value], fx.Int32)
            _buffer_store(state, index, word, _SCOPE_DEV)

        def _fence():
            """Keep the compiler from moving memory accesses across."""
            fx.memory_fence(
                syncscope=fx.SyncScope.SingleThread,
                ordering=fx.AtomicOrdering.AcqRel,
            )

        def _load_count(addr):
            return wave_uniform_i32(
                fx.generic_load(
                    _to_ptr_shared(addr),
                    memory_order=fx.AtomicOrdering.Monotonic,
                    syncscope=rocdl.SyncScope.WorkgroupOneAs,
                )
            )

        def _begin():
            """(call number, patience). Every role calls it once, after the first
            loads that need neither. Waits are bounded: *patience* is wait_trips, the
            trips a wait may take, or 0 once a wait of this wave has run out or an
            earlier call failed. A wave without patience touches no inbox."""
            if wave == fx.Int32(0):
                # For all waves: a late one could read the number of the next call.
                word = (lane == fx.Int32(1)).select(error_vec[0], fx.Int32(0))
                word = (lane == fx.Int32(0)).select(call_vec[0], word)
                store_i32_lds(head_addr + fx.Int64(lane * 4), word)
            # Raw barrier: gpu.barrier also waits for the global loads in flight.
            _fence()
            rocdl.s_wait_dscnt(0)
            rocdl.s_barrier_signal(-1)
            rocdl.s_barrier_wait(-1)
            _fence()
            call, failed = _load_count(head_addr), _load_count(head_addr + fx.Int64(4))
            return call, (failed == fx.Int32(0)).select(wait_trips, fx.Int32(0))

        # The segments: whole rows, all as long as the first, the last ones shorter.
        # 32-bit, because a descriptor built from a 64-bit min is not scalar.
        rows_of_all = world_size * ROW_BYTES
        seg_bytes = (
            (nbytes + fx.Int32(rows_of_all - 1))
            // fx.Int32(rows_of_all)
            * fx.Int32(ROW_BYTES)
        )

        def _segment(r):
            """(byte offset, bytes) of the segment of rank *r*."""
            off = seg_bytes * fx.Int32(r)
            n = fx.min(fx.max(nbytes - off, fx.Int32(0)), seg_bytes)
            return fx.Int64(off), n

        def _chunks(n):
            return (n + fx.Int32(chunk_bytes - 1)) // fx.Int32(chunk_bytes)

        def _rs_inbox(call, r, slot, n):
            at = (fx.Int64((call & fx.Int32(1)) * fx.Int32(n_peers) + slot)) * stride
            return _buffer_ptr(inboxes[r] + at, T.i32, 16, n)

        def _ag_inbox(r, slot, n):
            at = fx.Int64(2 * n_peers + slot) * stride
            return _buffer_ptr(inboxes[r] + at, T.i32, 16, n)

        def _lane_at(chunk):
            return chunk * fx.Int32(rows * ROW_I32) + lane * fx.Int32(4)

        def _load_rows(buf, at, policy=0):
            return [
                _buffer_load(buf, at + fx.Int32(q * ROW_I32), 4, fx.Int32, policy)
                for q in range_constexpr(rows)
            ]

        def _store_rows(buf, at, vecs, policy=0):
            for q in range_constexpr(rows):
                _buffer_store(buf, at + fx.Int32(q * ROW_I32), vecs[q], policy)

        def _sentinel():
            """The sentinel in registers of its own for a whole loop: a register
            written again waits until the stores in front have read theirs."""
            return fx.Vector.from_elements([pin_i32(-1) for _ in range(4)], fx.Int32)

        def _rearm(bufs, at, sentinel):
            for buf in bufs:
                _store_rows(buf, at, [sentinel] * rows, _SCOPE_SYS)

        # A small message is done after two chunks a wave, without a counter.
        round_chunks = fx.Int32(blocks * waves)
        first_chunk = bid * fx.Int32(waves) + k

        def _counter_at(bank, counter):
            return (
                error_at
                + fx.Int32(4 * _LINE_I32 + counter * _COUNTER_I32)
                + (bank * fx.Int32(_COUNTER_SET_I32))
            )

        def _ask(call, counter):
            """Take a chunk number, before the chunk in hand moves, so that the
            answer is there when it is needed. Lane 0's word counts. The others add
            to words of their own: a branch for lane 0 changes EXEC, which waits for
            the stores in flight, and one word for all lanes brings in LLVM's atomic
            optimizer, which waits for the answer at once."""
            at = _counter_at(call & fx.Int32(1), counter) + lane
            ticket = atomic_add_agent(state_ptr + fx.Int64(at * 4), 1)
            # Or LLVM moves it behind the arrival of the loads in front. FlyDSL has no
            # typed scheduling barrier.
            rocdl.sched_barrier(0)
            return ticket

        def _next_chunk(done, ticket):
            """The chunk of a wave after *done* chunks."""
            drawn = fx.Int32(2) * round_chunks + wave_uniform_i32(ticket)
            return (done < fx.Int32(2)).select(first_chunk + round_chunks, drawn)

        def _reload(buf, at, vecs, late):
            if late != fx.Int32(0):
                vecs = _load_rows(buf, at, _SCOPE_SYS)
            return vecs

        def _await_rows(bufs, at, got, patience):
            """The rows of every peer once they have all arrived. All were loaded
            once, and a trip reads every late peer again. The wave decides as one:
            lanes that leave alone change EXEC, see _ask."""
            left = patience
            late = [_late_lanes(vecs) for vecs in got]
            while (reduce(or_, late) != fx.Int32(0)) & (left > fx.Int32(0)):
                # FlyDSL has no typed sleep.
                rocdl.s_sleep(1)
                _fence()
                got = [_reload(*peer) for peer in zip(bufs, [at] * n_peers, got, late)]
                late = [_late_lanes(vecs) for vecs in got]
                left = left - fx.Int32(1)
            return got, (left > fx.Int32(0)).select(patience, fx.Int32(0))

        def _await_count(addr, target, patience):
            left = fx.Int64(patience) * fx.Int64(_LDS_TRIPS)
            while (_load_count(addr) < target) & (left != fx.Int64(0)):
                # FlyDSL has no typed sleep.
                rocdl.s_sleep(1)
                left = left - fx.Int64(1)
            _fence()
            return (left != fx.Int64(0)).select(patience, fx.Int32(0))

        def _store_count(addr, value):
            """Publish what this wave did in LDS before."""
            _fence()
            # FlyDSL has no typed wait for the LDS accesses alone.
            rocdl.s_wait_dscnt(0)
            _fence()
            if lane == fx.Int32(0):
                store_i32_lds(addr, value)

        def _slot(i):
            return k * fx.Int32(slots) + (i & fx.Int32(slots - 1))

        def _ring_ptr(i, q):
            row = _slot(i) * fx.Int32(rows) + fx.Int32(q)
            byte = row * fx.Int32(ROW_BYTES) + lane * fx.Int32(16)
            ptr = fx.PointerType.get(
                T.i32, address_space=fx.AddressSpace.Shared, alignment=16
            )
            return fx.inttoptr(ptr, ring_addr + fx.Int64(byte))

        def _put_chunk(i, chunk):
            """Hand ring slot *i* to the push wave, which ends at chunk -1."""
            if lane == fx.Int32(0):
                store_i32_lds(chunk_addr + fx.Int64(_slot(i) * 4), chunk)
            _store_count(filled_addr, i + fx.Int32(1))

        def _await_slot(i, patience):
            return _await_count(freed_addr, i - fx.Int32(slots - 1), patience)

        def _take_chunk(i, patience):
            """(chunk in ring slot *i* once it is filled, or -1, patience)."""
            patience = _await_count(filled_addr, i + fx.Int32(1), patience)
            chunk = wave_uniform_i32(load_i32_lds(chunk_addr + fx.Int64(_slot(i) * 4)))
            return (patience > fx.Int32(0)).select(chunk, fx.Int32(-1)), patience

        def _end(patience):
            """Report the first wait that ran out, to later calls and to the host."""
            failed = _load_count(head_addr + fx.Int64(4))
            if (patience == fx.Int32(0)) & (failed == fx.Int32(0)):
                _store_state(error_at, role + fx.Int32(1))
                host = _buffer_load(
                    state, fx.Int32(host_error_at_i32(blocks)), 2, fx.Int32
                ).bitcast(fx.Int64)[0]
                if host != fx.Int64(0):
                    store_i32_global_system_monotonic(host, role + fx.Int32(1))

        def _send():
            src = []
            for r in ranks:
                off, n = _segment(r)
                src.append(_buffer_ptr(inp_ptr + off, T.i32, 16, n))
            chunk = first_chunk
            vecs = [_load_rows(buf, _lane_at(chunk)) for buf in src]
            call, patience = _begin()
            dst = [
                _rs_inbox(call, r, n_peers - 1 - d, _segment(r)[1])
                for d, r in enumerate(ranks)
            ]
            n_chunks = _chunks(seg_bytes)
            i = fx.Int32(0)
            while (chunk < n_chunks) & (patience > fx.Int32(0)):
                ticket = fx.Int32(0)
                if i > fx.Int32(0):
                    ticket = _ask(call, 0)
                vecs = [[_mark_sent(v) for v in vs] for vs in vecs]
                rocdl.sched_barrier(0)  # the stores to all peers back to back
                for buf, vs in zip(dst, vecs):
                    _store_rows(buf, _lane_at(chunk), vs, _SCOPE_SYS)
                i = i + fx.Int32(1)
                chunk = _next_chunk(i, ticket)
                vecs = [_load_rows(buf, _lane_at(chunk)) for buf in src]
            if tid + bid == fx.Int32(0):
                # the chunk counters of the next call
                for c in range_constexpr(3):
                    _store_state(_counter_at(~call & fx.Int32(1), c), fx.Int32(0))

        def _sum(own, got):
            """fp32 sum in rank order of a row, rounded to bf16."""
            terms = [
                own if r == rank else got[ranks.index(r)] for r in range(world_size)
            ]
            acc = reduce(add, [atom_bf16_to_f32(v) for v in terms])
            return _mark_sent(atom_f32_to_bf16(acc))

        def _reduce():
            call, patience = _begin()
            off, n = _segment(rank)
            own_in = _buffer_ptr(inp_ptr + off, T.i32, 16, n)
            own_out = _buffer_ptr(out_ptr + off, T.i32, 16, n)
            inbox = [_rs_inbox(call, rank, s, n) for s in range_constexpr(n_peers)]
            n_chunks = _chunks(n)
            chunk = first_chunk
            sentinel = _sentinel()
            i = fx.Int32(0)
            while (chunk < n_chunks) & (patience > fx.Int32(0)):
                at = _lane_at(chunk)
                got = [_load_rows(buf, at, _SCOPE_SYS) for buf in inbox]
                own = _load_rows(own_in, at)
                ticket = fx.Int32(0)
                if i > fx.Int32(1):
                    ticket = _ask(call, 1)
                got, patience = _await_rows(inbox, at, got, patience)
                if i == fx.Int32(1):  # not earlier, see Progress
                    ticket = _ask(call, 1)
                sums = [
                    _sum(own[q], [vs[q] for vs in got]) for q in range_constexpr(rows)
                ]
                patience = _await_slot(i, patience)
                # Without patience the sums are not valid: no peer may get them.
                if patience > fx.Int32(0):
                    for q in range_constexpr(rows):
                        fx.generic_store(_ring_ptr(i, q), sums[q])
                    _put_chunk(i, chunk)
                    _store_rows(own_out, at, sums)
                    _rearm(inbox, at, sentinel)
                    i = i + fx.Int32(1)
                chunk = _next_chunk(i, ticket)
            patience = _await_slot(i, patience)
            _put_chunk(i, fx.Int32(-1))
            _end(patience)

        def _push():
            _, patience = _begin()
            _, n = _segment(rank)
            dst = [_ag_inbox(r, n_peers - 1 - d, n) for d, r in enumerate(ranks)]
            i = fx.Int32(0)
            chunk, patience = _take_chunk(i, patience)
            while chunk >= fx.Int32(0):
                vecs = [
                    fx.generic_load(_ring_ptr(i, q), dtype=fx.Int32, count=4)
                    for q in range_constexpr(rows)
                ]
                i = i + fx.Int32(1)
                _store_count(freed_addr, i)
                for buf in dst:
                    _store_rows(buf, _lane_at(chunk), vecs, _SCOPE_SYS)
                chunk, patience = _take_chunk(i, patience)
            _end(patience)

        def _gather():
            call, patience = _begin()
            inbox, dst = [], []
            for s, r in enumerate(ranks):
                off, n = _segment(r)
                inbox.append(_ag_inbox(rank, s, n))
                dst.append(_buffer_ptr(out_ptr + off, T.i32, 16, n))
            n_chunks = _chunks(seg_bytes)
            chunk = first_chunk
            sentinel = _sentinel()
            i = fx.Int32(0)
            while (chunk < n_chunks) & (patience > fx.Int32(0)):
                at = _lane_at(chunk)
                got = [_load_rows(buf, at, _SCOPE_SYS) for buf in inbox]
                ticket = fx.Int32(0)
                if i > fx.Int32(0):
                    ticket = _ask(call, 2)
                got, patience = _await_rows(inbox, at, got, patience)
                if patience > fx.Int32(0):
                    for buf, vs in zip(dst, got):
                        _store_rows(buf, at, vs)
                    _rearm(inbox, at, sentinel)
                i = i + fx.Int32(1)
                chunk = _next_chunk(i, ticket)
            if tid == fx.Int32(3 * waves * WAVE):
                _store_state(call_at, call + fx.Int32(1))
            _end(patience)

        if role == fx.Int32(0):
            _send()
        if role == fx.Int32(1):
            _reduce()
        if role == fx.Int32(2):
            _push()
        if role == fx.Int32(3):
            _gather()

    @flyc.jit
    def launch_two_shot_allreduce(
        inp_ptr: fx.Int64,
        out_ptr: fx.Int64,
        state_ptr: fx.Int64,
        stride: fx.Int64,
        nbytes: fx.Int32,
        wait_trips: fx.Int32,
        inbox0: fx.Int64,
        inbox1: fx.Int64,
        inbox2: fx.Int64,
        inbox3: fx.Int64,
        inbox4: fx.Int64,
        inbox5: fx.Int64,
        inbox6: fx.Int64,
        inbox7: fx.Int64,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        two_shot_allreduce(
            inp_ptr,
            out_ptr,
            state_ptr,
            stride,
            nbytes,
            wait_trips,
            inbox0,
            inbox1,
            inbox2,
            inbox3,
            inbox4,
            inbox5,
            inbox6,
            inbox7,
        ).launch(grid=(blocks, 1, 1), block=(threads, 1, 1), stream=stream)

    launch_two_shot_allreduce.func.__name__ = f"launch_{name}"
    launch_two_shot_allreduce.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    }
    return launch_two_shot_allreduce
