# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The part of a gfx1250 kernel that all-reduces a few bf16 rows, one trip or two
over the links, for kernels that go on with the sums in the same launch.

Exact: fp32 sum in rank order, one rounding, the same bits on every rank. A block has
one role, in launch order:

* one hop: a block per row sends it to every peer, then the reading blocks,
* two hops: a block per ``world_size`` rows sends each to its owner, ``row %
  world_size``, a block per own row sums it and sends the sum to every rank, then the
  reading blocks. Half of the traffic on four GPUs.

A trip over the links takes longer than all of the arithmetic, and loads behind the
stores to three peers in the same compute unit wait for a full trip, so does a second
round of stores. Hence a role a block. Blocks wait only for blocks that start before
them, so a launch always ends.

The payload is its own flag, see ``two_shot_allreduce``. The reader of a slot puts the
sentinel back one call later, while it waits for the next row, not behind a row that
everybody waits for. So a slot rests for a call: three banks for the addends, two for
the sums. Whoever sends call ``c`` of a row has seen call ``c - 1`` of every rank, so
every rank has ended call ``c - 2``. A sum of call ``c`` holds an addend of its reader,
which had ended call ``c - 1``.
"""

from dataclasses import dataclass
from functools import partial, reduce
from operator import or_

import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr, gpu, rocdl
from flydsl.expr.typing import T

from ..communication_ops_utils import (
    store_i32_global_system_monotonic,
    wave_uniform_i32,
)
from .transport import (
    _buffer_load,
    _buffer_ptr,
    _buffer_store,
    atom_bf16_to_f32,
    atom_f32_to_bf16,
)
from .two_shot_allreduce import _SCOPE_DEV, _SCOPE_SYS, WAVE, _late_lanes, _mark_sent

PACK_I32 = 4  # 16 B, 8 values
PACK_ROW = 16 * WAVE  # bytes a wave takes with one pack a lane
# Distance between two rows in the inbox, the same for every row length.
SLOT_BYTES = 16 * 1024
# Calls until the banks come round: three for the addends, two for the sums.
CALLS = 6


def row_state_i32(max_rows: int) -> int:
    """Size of the zero-initialized state buffer, in i32: call numbers per row for
    the readers and the senders of the one hop and for the two hops, the error word,
    and the address of its copy for the host."""
    return 3 * max_rows + 4


def row_host_error_at(max_rows: int) -> int:
    """Where the host stores the address of its copy of the error word, 64 bits, in
    i32."""
    return 3 * max_rows + 2


def row_inbox_bytes(world_size: int, max_rows: int) -> int:
    """Size of a rank's inbox: a slot per rank, row and bank for the one hop, a slot
    per rank, own row and bank and the sums for the two hops."""
    return (3 * world_size + 3 + 2) * max_rows * SLOT_BYTES


@dataclass(frozen=True)
class RowLayout:
    """What the blocks and waves of a launch take. The same on every rank but for
    ``rank``.

    ``packs``: 16 B packs of a row a lane of a reading block takes.
    ``rows_per_block``: rows a reading block takes, 2 where there would be more blocks
    than compute units.
    """

    world_size: int
    rank: int
    hidden: int
    max_rows: int
    two_hops: bool
    packs: int = 2
    rows_per_block: int = 1

    def __post_init__(self):
        if self.world_size not in (2, 4, 8) or not 0 <= self.rank < self.world_size:
            raise ValueError(f"bad rank {self.rank} of {self.world_size}")
        if self.max_rows % 8:
            raise ValueError(f"{self.max_rows} rows are not a multiple of 8")
        if self.row_bytes % (PACK_ROW * self.packs) or self.row_bytes > SLOT_BYTES:
            raise ValueError(f"{self.packs} packs a lane do not fit {self.hidden}")
        if self.threads > 1024 or self.send_waves > self.waves:
            raise ValueError(f"{self.waves} waves a row: more packs or fewer")

    @property
    def row_bytes(self) -> int:
        return self.hidden * 2

    @property
    def waves(self) -> int:
        """Waves of a block."""
        return self.row_bytes // (PACK_ROW * self.packs)

    @property
    def threads(self) -> int:
        return self.waves * WAVE

    @property
    def send_packs(self) -> int:
        """Packs a lane of a block that sends takes: a compute unit with stores to
        peers under way holds back the loads of a ninth wave."""
        return next(p for p in (4, 3, 2, 1) if self.row_bytes % (PACK_ROW * p) == 0)

    @property
    def send_waves(self) -> int:
        return self.row_bytes // (PACK_ROW * self.send_packs)

    @property
    def peers(self) -> list[int]:
        """The other ranks, in the order of the stores."""
        n = self.world_size
        return [(self.rank + 1 + d) % n for d in range(n - 1)]

    @property
    def tag(self) -> str:
        """For kernel names."""
        return (
            f"{'two' if self.two_hops else 'one'}_hop_ws{self.world_size}_r{self.rank}"
            f"_h{self.hidden}_p{self.packs}_b{self.rows_per_block}"
        )

    def blocks(self, n_rows: int) -> int:
        """Blocks of a launch: those that send and sum, then those that read."""
        readers = -(-n_rows // self.rows_per_block)
        senders = 2 * -(-n_rows // self.world_size) if self.two_hops else n_rows
        return senders + readers


def fence():
    """Keep the compiler from moving memory accesses across."""
    fx.memory_fence(
        syncscope=fx.SyncScope.SingleThread, ordering=fx.AtomicOrdering.AcqRel
    )


def lds_barrier():
    """Of the block, for LDS only: ``gpu.barrier`` waits for the stores too."""
    fence()
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)
    fence()


@ASTRewriter.transform
def await_late(loads, got, patience, awaited=None):
    """(*got*, patience) once all of it has arrived. *loads*: functions that load a part
    of it again, a list of vectors each. *awaited*: a mask per part, 0 for one nobody
    fills. *patience*: trips the wait may take, returned as 0 if it ran out."""

    def _late(got):
        late = [_late_lanes(vecs) for vecs in got]
        if const_expr(awaited is not None):
            late = [a & b for a, b in zip(late, awaited)]
        return late

    def _again(load, vecs, late):
        if late != fx.Int32(0):
            vecs = load()
        return vecs

    left = patience
    late = _late(got)
    while (reduce(or_, late) != fx.Int32(0)) & (left > fx.Int32(0)):
        rocdl.s_sleep(1)
        fence()
        got = [_again(*part) for part in zip(loads, got, late)]
        late = _late(got)
        left = left - fx.Int32(1)
    return got, (left > fx.Int32(0)).select(patience, fx.Int32(0))


@ASTRewriter.transform
def report_timeout(state, error_at, who, failed, patience):
    """The first wait that ran out, for later calls and for the host. *error_at*: of the
    error word in *state*, the address of the host's copy is two words behind it."""
    if (patience == fx.Int32(0)) & (failed == fx.Int32(0)):
        word = fx.Vector.from_elements([who], fx.Int32)
        _buffer_store(state, error_at, word, _SCOPE_DEV)
        host = _buffer_load(state, error_at + fx.Int32(2), 2, fx.Int32)
        host = host.bitcast(fx.Int64)[0]
        if host != fx.Int64(0):
            store_i32_global_system_monotonic(host, who)


def _sized(there, size):
    """*size*, 0 unless *there*. A descriptor of 0 bytes: loads give 0, stores are
    dropped."""
    if there is True:
        return fx.Int32(size)
    return there.select(fx.Int32(size), fx.Int32(0))


class RowExchange:
    """The exchange inside a kernel. ``send_and_sum`` for the first blocks, then in a
    reading block (``reader >= 0``) ``begin``, ``arm``, ``receive`` and ``end``."""

    def __init__(self, layout, *, inp_ptr, state_ptr, inboxes, n_rows, limit):
        n = layout.world_size
        self.layout = layout
        self.inp_ptr = inp_ptr
        self.state_ptr = state_ptr
        self.inboxes = inboxes
        self.n_rows = n_rows
        self.limit = limit
        self.block = fx.Int32(gpu.block_id("x"))
        self.tid = fx.Int32(gpu.thread_id("x"))
        self.lane = self.tid & fx.Int32(WAVE - 1)
        self.wave = wave_uniform_i32(self.tid >> fx.Int32(5))
        self.n_senders = n_rows
        self.n_adders = fx.Int32(0)
        if layout.two_hops:
            self.n_senders = (n_rows + fx.Int32(n - 1)) // fx.Int32(n)
            self.n_adders = self.n_senders
        self.reader = self.block - self.n_senders - self.n_adders
        # A wave takes a contiguous piece of the row. Its offset goes into the base
        # address, so that an offset is the lane's part plus a constant.
        self.at = self.lane * fx.Int32(PACK_I32)
        self.piece = fx.Int64(self.wave) * fx.Int64(layout.packs * PACK_ROW)
        self.send_piece = self.wave * fx.Int32(layout.send_packs * PACK_ROW)
        self.state = _buffer_ptr(state_ptr, T.i32, 4)
        self.error_at = fx.Int32(3 * layout.max_rows)
        # First call number of the readers and of the senders.
        self.calls_at = fx.Int32(2 * layout.max_rows if layout.two_hops else 0)
        self.send_calls_at = fx.Int32((2 if layout.two_hops else 1) * layout.max_rows)

    # Packs of a wave

    def load(self, buf, off=0, policy=0, n=None):
        n = self.layout.packs if n is None else n
        return [
            _buffer_load(buf, self._pack_at(k) + fx.Int32(off), 4, fx.Int32, policy)
            for k in range(n)
        ]

    def store(self, buf, vecs, off=0, policy=0):
        for k, vec in enumerate(vecs):
            _buffer_store(buf, self._pack_at(k) + fx.Int32(off), vec, policy)

    def _pack_at(self, k):
        return self.at + fx.Int32(k * WAVE * PACK_I32)

    def row_buf(self, ptr, row=None, here=True):
        """This wave's piece of row *row* at *ptr*, without bytes if *ptr* is 0 or the
        row is not *here*."""
        there = ptr != fx.Int64(0)
        if here is not True:
            there = there & here
        off = fx.Int64(0)
        if row is not None:
            off = fx.Int64(row) * fx.Int64(self.layout.row_bytes)
        size = _sized(there, self.layout.row_bytes)
        return _buffer_ptr(ptr + off + self.piece, T.i32, 16, size)

    # Call numbers

    def _begin(self, call_at, n):
        """Loads of the *n* call numbers at *call_at* and of the error word."""
        call_vec = _buffer_load(self.state, call_at, n, fx.Int32, _SCOPE_DEV)
        error_vec = _buffer_load(self.state, self.error_at, 1, fx.Int32, _SCOPE_DEV)
        return call_vec, error_vec

    def _begun(self, vecs):
        """(call numbers, whether an earlier call failed, patience). Waits are
        bounded: *patience* is the trips a wait may take, 0 once a wait of this wave
        has run out or an earlier call failed."""
        call_vec, error_vec = vecs
        calls = [wave_uniform_i32(call_vec[i]) for i in range(call_vec.numel)]
        failed = wave_uniform_i32(error_vec[0])
        patience = (failed == fx.Int32(0)).select(self.limit, fx.Int32(0))
        return calls, failed, patience

    def _next_call(self, at, call, here=True):
        """Lane 0's word fits, the others are dropped: a branch for one lane would
        wait for the stores in flight."""
        line = _buffer_ptr(
            self.state_ptr + fx.Int64(at) * fx.Int64(4), T.i32, 4, _sized(here, 4)
        )
        call = call + fx.Int32(1)
        call = (call == fx.Int32(CALLS)).select(fx.Int32(0), call)
        word = fx.Vector.from_elements([call], fx.Int32)
        _buffer_store(line, self.tid, word, _SCOPE_DEV)

    def _report(self, failed, patience):
        who = self.block + fx.Int32(1)
        report_timeout(self.state, self.error_at, who, failed, patience)

    # Slots of the inboxes

    def _slot(self, r, at, piece, size=SLOT_BYTES):
        """Slot *at* in the inbox of rank *r*."""
        base = self.inboxes[r] + fx.Int64(at) * fx.Int64(SLOT_BYTES)
        return _buffer_ptr(base + fx.Int64(piece), T.i32, 16, size)

    def _own_slots(self, at, piece, here=True):
        """Slot *at* and those behind it in the own inbox."""
        size = _sized(here, self.layout.world_size * SLOT_BYTES)
        return self._slot(self.layout.rank, at, piece, size)

    @staticmethod
    def _addend_bank(call):
        """(bank of this call, bank of the call before)."""
        bank = (call < fx.Int32(3)).select(call, call - fx.Int32(3))
        before = (bank == fx.Int32(0)).select(fx.Int32(2), bank - fx.Int32(1))
        return bank, before

    def _addends_at(self, bank, who):
        """First of the slots, one per rank, for a row or a group of rows."""
        lay = self.layout
        per_bank, first = lay.max_rows, 0
        if lay.two_hops:
            per_bank = lay.max_rows // lay.world_size
            first = 3 * lay.world_size * lay.max_rows
        at = (bank * fx.Int32(per_bank) + who) * fx.Int32(lay.world_size)
        return at + fx.Int32(first)

    def _sum_at(self, bank, row):
        lay = self.layout
        first = (3 * lay.world_size + 3) * lay.max_rows
        return fx.Int32(first) + bank * fx.Int32(lay.max_rows) + row

    def _addend_offs(self):
        """Offsets of the peers' slots behind the first one, in i32."""
        return [r * SLOT_BYTES // 4 for r in self.layout.peers]

    def _rearm(self, buf, offs, n):
        sentinel = fx.Vector.filled((4,), -1, fx.Int32)
        for off in offs:
            self.store(buf, [sentinel] * n, off, _SCOPE_SYS)

    def _push(self, bufs, rows):
        rocdl.sched_barrier(0)
        for buf, vecs in zip(bufs, rows):
            self.store(buf, vecs, 0, _SCOPE_SYS)
        rocdl.sched_barrier(0)

    def _await(self, slots, patience, n, awaited=None):
        """The *n* packs in each of *slots*, (buffer, offset) pairs, once they have
        all arrived."""
        loads = [partial(self.load, *slot, _SCOPE_SYS, n) for slot in slots]
        fence()
        return await_late(loads, [load() for load in loads], patience, awaited)

    def _sum(self, own, got):
        """fp32 sum of the packs of every rank in rank order, one rounding."""
        addends = [[_mark_sent(v) for v in own]] * self.layout.world_size
        for r, vecs in zip(self.layout.peers, got):
            addends[r] = vecs
        out = []
        for packs in zip(*addends):
            acc = fx.Vector.filled((8,), 0.0, fx.Float32)
            for pack in packs:
                acc = acc + atom_bf16_to_f32(pack)
            out.append(atom_f32_to_bf16(acc))
        return out

    # Blocks that send and sum

    @ASTRewriter.transform
    def send_and_sum(self):
        """The roles of the blocks before the reading ones."""
        sends = self.wave < fx.Int32(self.layout.send_waves)
        if (self.block < self.n_senders) & sends:
            if const_expr(self.layout.two_hops):
                self._scatter()
            else:
                self._send()
        if const_expr(self.layout.two_hops):
            group = self.block - self.n_senders
            row = group * fx.Int32(self.layout.world_size) + fx.Int32(self.layout.rank)
            adds = (group >= fx.Int32(0)) & (self.reader < fx.Int32(0))
            if adds & (row < self.n_rows) & sends:
                self._sum_own(group, row)

    def _inp_buf(self, row, size=None):
        base = self.inp_ptr + fx.Int64(row) * fx.Int64(self.layout.row_bytes)
        return _buffer_ptr(base + fx.Int64(self.send_piece), T.i32, 16, size)

    @ASTRewriter.transform
    def _send(self):
        """One hop: row ``block`` to every peer."""
        lay, row = self.layout, self.block
        inp = self._inp_buf(row)
        begun = self._begin(self.send_calls_at + row, 1)
        own = self.load(inp, n=lay.send_packs)
        (call,), _, patience = self._begun(begun)
        sent = [_mark_sent(v) for v in own]
        slot = self._addends_at(self._addend_bank(call)[0], row) + fx.Int32(lay.rank)
        if patience > fx.Int32(0):
            bufs = [self._slot(r, slot, self.send_piece) for r in lay.peers]
            self._push(bufs, [sent] * len(bufs))
        lds_barrier()  # every wave has its call number
        self._next_call(self.send_calls_at + row, call)

    @ASTRewriter.transform
    def _scatter(self):
        """Two hops: a row to every other owner. Rows past the last have no bytes."""
        lay = self.layout
        n = lay.world_size
        first = self.block * fx.Int32(n)
        n_here = self.n_rows - first
        inp = self._inp_buf(first, n_here * fx.Int32(lay.row_bytes) - self.send_piece)
        begun = [
            self._begin(self.send_calls_at + first + fx.Int32(i), min(n, 4))
            for i in range(0, n, 4)
        ]
        rows = [
            self.load(inp, r * lay.row_bytes // 4, n=lay.send_packs) for r in lay.peers
        ]
        begun = [self._begun(vecs) for vecs in begun]
        calls = [call for calls, _, _ in begun for call in calls]
        patience = begun[0][2]
        rows = [[_mark_sent(v) for v in vecs] for vecs in rows]
        if patience > fx.Int32(0):
            bufs = []
            for r in lay.peers:
                slot = self._addends_at(self._addend_bank(calls[r])[0], self.block)
                size = _sized(n_here > fx.Int32(r), SLOT_BYTES)
                bufs.append(
                    self._slot(r, slot + fx.Int32(lay.rank), self.send_piece, size)
                )
            self._push(bufs, rows)

    @ASTRewriter.transform
    def _sum_own(self, group, row):
        """Two hops: the sum of the own row to every rank."""
        lay = self.layout
        begun = self._begin(self.calls_at + row, 1)
        own = self.load(self._inp_buf(row), n=lay.send_packs)
        (call,), failed, patience = self._begun(begun)
        bank, before = self._addend_bank(call)
        offs = self._addend_offs()
        old = self._own_slots(self._addends_at(before, group), self.send_piece)
        self._rearm(old, offs, lay.send_packs)
        buf = self._own_slots(self._addends_at(bank, group), self.send_piece)
        got, patience = self._await(
            [(buf, off) for off in offs], patience, lay.send_packs
        )
        delta = [_mark_sent(v) for v in self._sum(own, got)]
        slot = self._sum_at(call & fx.Int32(1), row)
        if patience > fx.Int32(0):
            ranks = [*lay.peers, lay.rank]
            bufs = [self._slot(r, slot, self.send_piece) for r in ranks]
            self._push(bufs, [delta] * len(bufs))
        self._report(failed, patience)

    # Blocks that read

    def rows(self):
        """(rows of this reading block, whether each is there)."""
        first = self.reader * fx.Int32(self.layout.rows_per_block)
        rows = [first + fx.Int32(i) for i in range(self.layout.rows_per_block)]
        # The first one is there for sure.
        return rows, [True] + [row < self.n_rows for row in rows[1:]]

    def begin(self, rows):
        """Loads that ``arm`` waits for. Loads of the kernel can follow."""
        return self._begin(self.calls_at + rows[0], len(rows))

    def arm(self, begun, rows, here):
        """Puts the sentinel back where the call before was read. Returns what
        ``receive`` and ``end`` need."""
        lay = self.layout
        calls, failed, patience = self._begun(begun)
        slots, awaited = [], None
        for call, row, there in zip(calls, rows, here):
            offs = [0]
            if lay.two_hops:
                bank = call & fx.Int32(1)
                slot = self._sum_at(bank, row)
                before = self._sum_at(fx.Int32(1) - bank, row)
            else:
                offs = self._addend_offs()
                banks = self._addend_bank(call)
                slot, before = [self._addends_at(bank, row) for bank in banks]
            self._rearm(self._own_slots(before, self.piece, there), offs, lay.packs)
            buf = self._own_slots(slot, self.piece, there)
            slots += [(buf, off) for off in offs]
            if lay.rows_per_block > 1:
                awaited = (awaited or []) + [_sized(there, -1)] * len(offs)
        return calls, failed, patience, slots, awaited

    def load_own(self, row, here):
        """The own addend of *row*, None where the sum comes ready."""
        if self.layout.two_hops:
            return None
        return self.load(self.row_buf(self.inp_ptr, row, here))

    def receive(self, armed, owns):
        """(sums of the rows, *armed* for ``end``) once they are there. *owns*: from
        ``load_own``."""
        calls, failed, patience, slots, awaited = armed
        lay = self.layout
        got, patience = self._await(slots, patience, lay.packs, awaited)
        if not lay.two_hops:
            n = lay.world_size - 1
            got = [self._sum(own, got[i * n :]) for i, own in enumerate(owns)]
        return got, (calls, failed, patience)

    def end(self, received, rows, here):
        """After a barrier behind ``receive``: then every wave of this rank has read the
        call numbers, with two hops those that send and sum too."""
        calls, failed, patience = received
        for call, row, there in zip(calls, rows, here):
            self._next_call(self.calls_at + row, call, there)
        self._report(failed, patience)
