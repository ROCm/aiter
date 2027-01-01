# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 DCP LSE combine. Every rank has a partial output and an LSE for every head
and row. The owner of a head weights the partial outputs by the softmax of their LSE
and sums them.

One launch, a block is a wave and has one role: first the senders, then the readers.
A job is a few heads of a row. The first job of a sender and the first two of a reader
follow from its place, later ones come from a counter per role: with fixed lists the
links run empty while the last waves finish. Every wave draws one number past the last
job, and the wave with the last of those clears the counter.

The payload is its own flag, see ``two_shot_allreduce``. A reader puts the sentinel
back one call later, before it waits for the next data, not behind data that everybody
waits for. So a slot rests for a call, which takes three banks: whoever sends call
``c`` of a row has seen call ``c - 1`` of every rank, so every rank has ended call
``c - 2``. The state counts the calls per head and row, so calls may differ in rows.

Waves that store to the same cache line of a peer wait for each other. So a job has a
line of its own for its LSE.

Progress: a sender waits for nobody, and all senders start before the first reader.
"""

from dataclasses import dataclass
from functools import reduce

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import T

from ..comm.row_exchange import PACK_ROW, await_late, fence, report_timeout
from ..comm.transport import (
    _buffer_load,
    _buffer_ptr,
    _buffer_store,
    atom_bf16_to_f32,
    atom_f32_to_bf16,
)
from ..comm.two_shot_allreduce import _SCOPE_DEV, _SCOPE_SYS, WAVE, _mark_sent
from ..communication_ops_utils import atomic_add_agent, wave_uniform_i32
from ..tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)

BANKS = 3
LINE = 128
_LINE_I32 = LINE // 4
# Sleep of a reader before its first access, in 64 clocks: nothing arrives in the first
# 3 us, and its loads and stores would hold up those of the senders.
_NAP = 60
_NEG_INF, _POS_INF = float("-inf"), float("inf")
_SEND, _READ = 0, 1


@dataclass(frozen=True)
class CombineLayout:
    """Compile-time shape. The same on every rank but for ``rank``.

    ``heads``: heads a rank owns. ``job_heads``: heads of a job, every
    ``heads // job_heads``-th of a row, so that waves next to each other are a head
    apart. Layouts that differ only here can share an inbox and a state.
    """

    world_size: int
    rank: int
    heads: int
    dim: int
    max_rows: int
    job_heads: int

    def __post_init__(self):
        if self.world_size not in (2, 4, 8) or not 0 <= self.rank < self.world_size:
            raise ValueError(f"bad rank {self.rank} of {self.world_size}")
        if self.dim <= 0 or self.head_bytes % PACK_ROW:
            raise ValueError(f"no kernel for heads of {self.dim} values")
        if (
            self.heads <= 0
            or not 0 < self.job_heads <= WAVE
            or self.heads % self.job_heads
        ):
            raise ValueError(f"{self.job_heads} of {self.heads} heads a job")
        # The kernel counts slots, and bytes of the state, in 32 bits
        if self.max_rows <= 0 or max(self.slots, self.state_i32 * 4) >= 1 << 31:
            raise ValueError(f"no inbox for {self.max_rows} rows")

    @property
    def head_bytes(self) -> int:
        return self.dim * 2

    @property
    def packs(self) -> int:
        """Packs of a head a lane takes."""
        return self.head_bytes // PACK_ROW

    @property
    def groups(self) -> int:
        """Jobs of a row."""
        return self.heads // self.job_heads

    @property
    def peers(self) -> list[int]:
        """The other ranks, in the order of the stores."""
        n = self.world_size
        return [(self.rank + 1 + d) % n for d in range(n - 1)]

    @property
    def slot_bytes(self) -> int:
        """What a rank sends another for a row, without the LSE."""
        return self.heads * self.head_bytes

    @property
    def slots(self) -> int:
        """Slots of an inbox: per bank, row and sender."""
        return BANKS * self.max_rows * self.world_size

    @property
    def inbox_bytes(self) -> int:
        """The slots, then a line for the LSE per slot and head."""
        return self.slots * (self.slot_bytes + self.heads * LINE)

    @property
    def calls_i32(self) -> int:
        """Bank of the next call per row and head, for one role."""
        return self.max_rows * self.heads

    @property
    def error_at(self) -> int:
        """Error word, a word free, then 64 bits: the address of its copy for the
        host."""
        return -(-2 * self.calls_i32 // _LINE_I32) * _LINE_I32

    def counter_at(self, role: int) -> int:
        """A word a lane."""
        return self.error_at + (1 + role) * _LINE_I32

    @property
    def state_i32(self) -> int:
        """Size of the zero-initialized state buffer."""
        return self.counter_at(2)


class _Combine:
    """A block of the launch. A job number counts the jobs of all rows."""

    def __init__(self, layout, *, out, lse, res, state, seq, qsl, inboxes, **scalars):
        self.layout = layout
        self.out, self.lse, self.res = out, lse, res
        self.seq, self.qsl = _buffer_ptr(seq, T.i32, 4), _buffer_ptr(qsl, T.i32, 4)
        self.state_ptr = state
        self.inboxes = inboxes
        self.n_requests = scalars["n_requests"]
        self.limit = scalars["limit"]
        self.n_senders, self.n_readers = scalars["n_senders"], scalars["n_readers"]
        self.res_row, self.res_head = scalars["res_row"], scalars["res_head"]
        self.block = fx.Int32(gpu.block_id("x"))
        self.lane = fx.Int32(gpu.thread_id("x"))
        self.at = self.lane * fx.Int32(4)
        self.n_jobs = scalars["n_rows"] * fx.Int32(layout.groups)
        self.state = _buffer_ptr(state, T.i32, 4, layout.state_i32 * 4)
        self.error_at = fx.Int32(layout.error_at)

    def _split(self, job):
        """(row, first head)."""
        row = job // fx.Int32(self.layout.groups)
        return row, job - row * fx.Int32(self.layout.groups)

    # Packs of a job: a list per head

    def _pack_at(self, head, j, k):
        lay = self.layout
        off = (head + j * lay.groups) * lay.head_bytes + k * PACK_ROW
        return self.at + fx.Int32(off // 4)

    def _load_heads(self, buf, head=0, policy=0):
        lay = self.layout
        return [
            [
                _buffer_load(buf, self._pack_at(head, j, k), 4, fx.Int32, policy)
                for k in range(lay.packs)
            ]
            for j in range(lay.job_heads)
        ]

    def _store_heads(self, buf, heads, head=0):
        for j, packs in enumerate(heads):
            for k, pack in enumerate(packs):
                _buffer_store(buf, self._pack_at(head, j, k), pack, _SCOPE_SYS)

    def _slot(self, r, bank, job, sender):
        """(outputs, LSE) of *job* from rank *sender* in the inbox of rank *r*. The
        slots of the next senders follow."""
        lay = self.layout
        row, head = self._split(job)
        at = (bank * fx.Int32(lay.max_rows) + row) * fx.Int32(lay.world_size)
        at = fx.Int64(at + fx.Int32(sender))
        outs = at * fx.Int64(lay.slot_bytes) + fx.Int64(head) * fx.Int64(lay.head_bytes)
        lse = (at * fx.Int64(lay.heads) + fx.Int64(head)) * fx.Int64(LINE)
        lse = lse + fx.Int64(lay.slots * lay.slot_bytes)
        base = self.inboxes[r]
        return _buffer_ptr(base + outs, T.i32, 16), _buffer_ptr(base + lse, T.i32, 4)

    def _lse_at(self, r, j=0):
        """Offset of a line behind the first one of a job, in i32."""
        lay = self.layout
        return fx.Int32((r * lay.heads + j * lay.groups) * _LINE_I32) + self.lane

    # State

    def _head_off(self, stride, past):
        """The lane's head of the job in steps of *stride*, *past* for lanes without."""
        here = self.lane < fx.Int32(self.layout.job_heads)
        off = self.lane * fx.Int32(self.layout.groups * stride)
        return here.select(off, fx.Int32(past))

    def _load_bank(self, role, job):
        """A job past the last row gets any value."""
        lay = self.layout
        row, head = self._split(job)
        ptr = self.state_ptr + fx.Int64(role * lay.calls_i32 * 4)
        calls = _buffer_ptr(ptr, T.i32, 4, lay.calls_i32 * 4)
        at = row * fx.Int32(lay.heads) + head
        return _buffer_load(calls, at, 1, fx.Int32, _SCOPE_DEV)

    def _take_bank(self, role, job, word):
        """(bank of this call, bank of the call before) from ``_load_bank``. Counts the
        call for the heads of *job*, unless it is past the last."""
        lay = self.layout
        row, head = self._split(job)
        bank = wave_uniform_i32(word[0])
        after = (bank == fx.Int32(BANKS - 1)).select(fx.Int32(0), bank + fx.Int32(1))
        before = (bank == fx.Int32(0)).select(fx.Int32(BANKS - 1), bank - fx.Int32(1))
        at = row * fx.Int32(lay.heads) + head + fx.Int32(role * lay.calls_i32)
        size = (job < self.n_jobs).select(fx.Int32(lay.heads * 4), fx.Int32(0))
        calls = _buffer_ptr(self.state_ptr + fx.Int64(at) * fx.Int64(4), T.i32, 4, size)
        word = fx.Vector.from_elements([after], fx.Int32)
        _buffer_store(calls, self._head_off(1, lay.heads), word, _SCOPE_DEV)
        return bank, before

    def _load_error(self):
        return _buffer_load(self.state, self.error_at, 1, fx.Int32, _SCOPE_DEV)

    def _patience(self, error):
        """(whether an earlier call failed, trips a wait may take)."""
        failed = wave_uniform_i32(error[0])
        return failed, (failed == fx.Int32(0)).select(self.limit, fx.Int32(0))

    @ASTRewriter.transform
    def _draw(self, role, more):
        """Asks for a job number, before the job in hand moves. Lane 0's word counts,
        the others have words of their own, see ``two_shot_allreduce``."""
        ticket = fx.Int32(0)
        if more:
            at = fx.Int32(self.layout.counter_at(role)) + self.lane
            ticket = atomic_add_agent(self.state_ptr + fx.Int64(at * fx.Int32(4)), 1)
        rocdl.sched_barrier(0)
        return ticket

    @ASTRewriter.transform
    def _close(self, role, job, waves, more):
        """Clears the counter if *job* is the last number that is drawn."""
        if more & (job == self.n_jobs + waves - fx.Int32(1)):
            at = fx.Int32(self.layout.counter_at(role)) + self.lane
            zero = fx.Vector.from_elements([fx.Int32(0)], fx.Int32)
            _buffer_store(self.state, at, zero, _SCOPE_DEV)

    # Requests without keys on this rank

    def _load_ends(self, first, step):
        """Where every *step*-th request behind *first* ends, and its number of keys.
        A lane takes one."""
        last = self.n_requests - fx.Int32(1)
        end = fx.min(first + (self.lane + fx.Int32(1)) * step, self.n_requests)
        request = fx.min(first + self.lane * step, last)
        return (
            _buffer_load(self.qsl, end, 1, fx.Int32),
            _buffer_load(self.seq, request, 1, fx.Int32),
        )

    def _ended(self, ends, row):
        """How many of *ends* are not behind *row*."""
        return fx.ctpop(fx.Int32(rocdl.ballot(T.i32, ends[0][0] <= row)))

    @ASTRewriter.transform
    def _seek(self, job, ends, step):
        """Loads of the last step of a search with 32 lanes for the request of *job*.
        *ends*: those of the first step, *step* requests apart."""
        row = self._split(job)[0]
        first = fx.Int32(0)
        while step > fx.Int32(1):
            first = first + self._ended(ends, row) * step
            step = (step + fx.Int32(WAVE - 1)) >> fx.Int32(5)
            ends = self._load_ends(first, step)
        return ends

    def _empty(self, job, ends):
        """Whether the request of *job* has no keys here, or the row no request."""
        n = self._ended(ends, self._split(job)[0])
        lane = fx.min(n, fx.Int32(WAVE - 1))
        keys = fx.Int32(rocdl.readlane(T.i32, ends[1][0], lane))
        return (keys == fx.Int32(0)) | (n == fx.Int32(WAVE))

    # Senders

    def _job_ptrs(self, job):
        """(outputs, LSE) of the row of *job*, from the job's first head on."""
        lay = self.layout
        row, head = self._split(job)
        at = fx.Int64(row) * fx.Int64(lay.world_size * lay.heads) + fx.Int64(head)
        outs = _buffer_ptr(self.out + at * fx.Int64(lay.head_bytes), T.i32, 16)
        return outs, _buffer_ptr(self.lse + at * fx.Int64(4), T.i32, 4)

    def _load_parts(self, job):
        """What the peers get of the partial outputs, and the LSE for every rank."""
        lay = self.layout
        outs, lse = self._job_ptrs(job)
        parts = [self._load_heads(outs, r * lay.heads) for r in lay.peers]
        # Lanes past the last head repeat it.
        head = fx.min(self.lane, fx.Int32(lay.job_heads - 1)) * fx.Int32(lay.groups)
        lses = [
            _buffer_load(lse, fx.Int32(r * lay.heads) + head, 1, fx.Int32)
            for r in range(lay.world_size)
        ]
        return parts, lses

    def _push(self, bank, job, parts, lses):
        lay = self.layout
        slots = [self._slot(r, bank, job, lay.rank) for r in range(lay.world_size)]
        rocdl.sched_barrier(0)
        for r, heads in zip(lay.peers, parts):
            self._store_heads(slots[r][0], heads)
        # The own LSE takes the same way: the reader does not search for the request.
        for (_, lse), word in zip(slots, lses):
            _buffer_store(lse, self.lane, word, _SCOPE_SYS)
        rocdl.sched_barrier(0)

    @ASTRewriter.transform
    def send(self):
        job = self.block
        more = self.n_jobs > self.n_senders
        word, error = self._load_bank(_SEND, job), self._load_error()
        step = (self.n_requests + fx.Int32(WAVE - 1)) >> fx.Int32(5)
        top = self._load_ends(fx.Int32(0), step)
        parts, lses = self._load_parts(job)
        ends = self._seek(job, top, step)
        _, patience = self._patience(error)
        while job < self.n_jobs:
            ticket = self._draw(_SEND, more)
            bank, _ = self._take_bank(_SEND, job, word)
            empty = self._empty(job, ends)
            sent = [[[_mark_sent(v) for v in vs] for vs in heads] for heads in parts]
            words = [_clean(v[0].bitcast(fx.Float32), empty) for v in lses]
            here = job
            job = self.n_senders + wave_uniform_i32(ticket)
            job = more.select(job, self.n_jobs)
            if patience > fx.Int32(0):
                self._push(bank, here, sent, words)
            if job < self.n_jobs:
                word = self._load_bank(_SEND, job)
                ends = self._seek(job, top, step)
                parts, lses = self._load_parts(job)
        self._close(_SEND, job, self.n_senders, more)

    # Readers

    def _load_own(self, job):
        lay = self.layout
        return self._load_heads(self._job_ptrs(job)[0], lay.rank * lay.heads)

    def _rearm(self, bank, job):
        """The sentinel where the call before was read, whatever its ``job_heads``."""
        lay = self.layout
        outs, lse = self._slot(lay.rank, bank, job, 0)
        pack, word = [fx.Vector.filled((n,), -1, fx.Int32) for n in (4, 1)]
        for r in lay.peers:
            self._store_heads(outs, [[pack] * lay.packs] * lay.job_heads, r * lay.heads)
        for r in range(lay.world_size):
            for j in range(lay.job_heads):
                _buffer_store(lse, self._lse_at(r, j), word, _SCOPE_SYS)

    def _loads(self, bank, job):
        """What a reader waits for, as functions that load it: the outputs of each
        peer, then the LSE of all ranks."""
        lay = self.layout
        outs, lse = self._slot(lay.rank, bank, job, 0)

        def part(r):
            heads = self._load_heads(outs, r * lay.heads, _SCOPE_SYS)
            return [pack for packs in heads for pack in packs]

        def lses():
            return [
                _buffer_load(lse, self._lse_at(r), 1, fx.Int32, _SCOPE_SYS)
                for r in range(lay.world_size)
            ]

        return [lambda r=r: part(r) for r in lay.peers] + [lses]

    @ASTRewriter.transform
    def read(self):
        job = self.block - self.n_senders
        coming = job + self.n_readers
        more = self.n_jobs > fx.Int32(2) * self.n_readers
        word, error = self._load_bank(_READ, job), self._load_error()
        coming_word = self._load_bank(_READ, coming)
        rocdl.s_sleep(_NAP)
        own = self._load_own(job)
        failed, patience = self._patience(error)
        bank, before = self._take_bank(_READ, job, word)
        self._rearm(before, job)
        fence()
        got = [load() for load in self._loads(bank, job)]
        while job < self.n_jobs:
            draws = more & (coming < self.n_jobs)
            ticket = self._draw(_READ, draws)
            got, patience = await_late(self._loads(bank, job), got, patience)
            self._store(job, self._merge(own, got[:-1], got[-1]))
            bank, before = self._take_bank(_READ, coming, coming_word)
            if coming < self.n_jobs:
                own = self._load_own(coming)
                self._rearm(before, coming)
                fence()
                got = [load() for load in self._loads(bank, coming)]
            job = coming
            if draws:
                coming = fx.Int32(2) * self.n_readers + wave_uniform_i32(ticket)
                coming_word = self._load_bank(_READ, coming)
            else:
                coming = fx.max(coming, self.n_jobs)
        self._close(_READ, coming, self.n_readers, more)
        who = self.block + fx.Int32(1)
        report_timeout(self.state, self.error_at, who, failed, patience)

    def _weights(self, lses):
        """Softmax over the ranks, a list per head. A lane computes a head."""
        low = fx.Float32(_NEG_INF)
        top = reduce(fx.max, lses)
        top = (top == low).select(fx.Float32(0.0), top)
        total = fx.Float32(0.0)
        for v in lses:
            total = total + fx.exp(v - top)
        total = fx.log(total) + top
        shares = []
        for v in lses:
            v = v - total
            share = fx.exp((v < fx.Float32(_POS_INF)).select(v, low))
            shares.append(share.bitcast(fx.Int32))
        return [
            [fx.Int32(rocdl.readlane(T.i32, w, j)).bitcast(fx.Float32) for w in shares]
            for j in range(self.layout.job_heads)
        ]

    def _merge(self, own, parts, lses):
        """The weighted sums, packs per head."""
        lay = self.layout
        sums = []
        for j, weights in enumerate(
            self._weights([v[0].bitcast(fx.Float32) for v in lses])
        ):
            # A rank without weight may hold anything.
            masks = [
                (w == fx.Float32(0.0)).select(fx.Int32(0), fx.Int32(-1))
                for w in weights
            ]
            packs = []
            for k in range(lay.packs):
                terms = [own[j][k]] * lay.world_size
                for r, part in zip(lay.peers, parts):
                    terms[r] = part[j * lay.packs + k]
                terms = [
                    atom_bf16_to_f32(v & fx.Vector.filled((4,), m, fx.Int32)) * w
                    for v, m, w in zip(terms, masks, weights)
                ]
                while len(terms) > 1:
                    terms = [a + b for a, b in zip(terms[::2], terms[1::2])]
                packs.append(atom_f32_to_bf16(terms[0]))
            sums.append(packs)
        return sums

    def _store(self, job, sums):
        row, first = self._split(job)
        base = self.res + fx.Int64(row) * fx.Int64(self.res_row)
        for j, packs in enumerate(sums):
            head = first + fx.Int32(j * self.layout.groups)
            buf = _buffer_ptr(
                base + fx.Int64(head) * fx.Int64(self.res_head), T.i32, 16
            )
            for k, pack in enumerate(packs):
                _buffer_store(buf, self.at + fx.Int32(k * PACK_ROW // 4), pack)


def _clean(lse, empty):
    """An LSE as it is sent: -inf for NaN, +inf and *empty*, so never the sentinel."""
    low = fx.Float32(_NEG_INF)
    lse = (lse < fx.Float32(_POS_INF)).select(lse, low)
    word = empty.select(low, lse).bitcast(fx.Int32)
    return fx.Vector.from_elements([word], fx.Int32)


def make_combine_kernel(layout: CombineLayout):
    """Launcher: (out, lse, state, seq_lens, query_start_loc, res, inboxes 0 to 3, rows,
    requests, trips of a wait, senders, readers, bytes from row to row and from head to
    head of res, inboxes 4 to 7, blocks, stream)."""
    name = (
        f"dcp_lse_combine_gfx1250_ws{layout.world_size}_r{layout.rank}"
        f"_h{layout.heads}_d{layout.dim}_m{layout.max_rows}_j{layout.job_heads}"
    )

    @flyc.kernel(name=name, known_block_size=[WAVE, 1, 1])
    def dcp_lse_combine(
        out: fx.Int64,
        lse: fx.Int64,
        state: fx.Int64,
        seq: fx.Int64,
        qsl: fx.Int64,
        res: fx.Int64,
        inbox0: fx.Int64,
        inbox1: fx.Int64,
        inbox2: fx.Int64,
        inbox3: fx.Int64,
        n_rows: fx.Int32,
        n_requests: fx.Int32,
        limit: fx.Int32,
        n_senders: fx.Int32,
        n_readers: fx.Int32,
        res_row: fx.Int32,
        res_head: fx.Int32,
        inbox4: fx.Int64,
        inbox5: fx.Int64,
        inbox6: fx.Int64,
        inbox7: fx.Int64,
    ):
        inboxes = [inbox0, inbox1, inbox2, inbox3, inbox4, inbox5, inbox6, inbox7]
        combine = _Combine(
            layout,
            out=out,
            lse=lse,
            res=res,
            state=state,
            seq=seq,
            qsl=qsl,
            inboxes=inboxes,
            n_rows=n_rows,
            n_requests=n_requests,
            limit=limit,
            n_senders=n_senders,
            n_readers=n_readers,
            res_row=res_row,
            res_head=res_head,
        )
        send, read = combine.send, combine.read
        if combine.block < n_senders:
            send()
        else:
            read()

    @flyc.jit
    def launch_dcp_lse_combine(
        out: fx.Int64,
        lse: fx.Int64,
        state: fx.Int64,
        seq: fx.Int64,
        qsl: fx.Int64,
        res: fx.Int64,
        inbox0: fx.Int64,
        inbox1: fx.Int64,
        inbox2: fx.Int64,
        inbox3: fx.Int64,
        n_rows: fx.Int32,
        n_requests: fx.Int32,
        limit: fx.Int32,
        n_senders: fx.Int32,
        n_readers: fx.Int32,
        res_row: fx.Int32,
        res_head: fx.Int32,
        inbox4: fx.Int64,
        inbox5: fx.Int64,
        inbox6: fx.Int64,
        inbox7: fx.Int64,
        blocks: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        dcp_lse_combine(
            out,
            lse,
            state,
            seq,
            qsl,
            res,
            inbox0,
            inbox1,
            inbox2,
            inbox3,
            n_rows,
            n_requests,
            limit,
            n_senders,
            n_readers,
            res_row,
            res_head,
            inbox4,
            inbox5,
            inbox6,
            inbox7,
        ).launch(grid=(blocks, 1, 1), block=(WAVE, 1, 1), stream=stream)

    launch_dcp_lse_combine.func.__name__ = f"launch_{name}"
    launch_dcp_lse_combine.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        # Plain branches where all lanes agree.
        "structurizecfg-skip-uniform-regions": True,
    }
    return launch_dcp_lse_combine
