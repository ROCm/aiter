# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250: what sparse MLA decode with decode context parallelism does in front of its
attention, in one kernel: the pack of the bf16 queries into fp8_k3_mla_640 records, their
all-gather over the heads, the all-gather of the best scores of every rank, and the insert
of the new keys into the cache of this rank.

The first blocks pack and send a row of this rank each, or half of one, the others wait
for a row of the peers and store it. The exchange is that of ``RowExchange`` with one hop;
a row has a slot for its records and one for its scores.

A compute unit holds about 100 KB of loads and of stores to peers, and frees it only when
the peers acknowledge. What does not fit waits for a trip over the links. Hence halves of
rows where there are units for them, and the own copy of a row last.
"""

from dataclasses import dataclass
from functools import partial

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr, rocdl
from flydsl.expr.typing import T

from ..communication_ops_utils import wave_uniform_i32
from ..gemm_common_gfx1250 import prefetch_kernel_code
from ..mla_gfx1250.dcp_top_scores import BEST
from ..mla_gfx1250.k3_mla_640_q_pack import (
    NOPE,
    RECORD,
    RECORDS_PER_BLOCK,
    ROPE,
    pack_records,
)
from ..mla_gfx1250.sparse_mla_decode import NUM_HEADS
from ..tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)
from .row_exchange import (
    PACK_ROW,
    SLOT_BYTES,
    RowExchange,
    _sized,
    await_late,
    fence,
    lds_barrier,
)
from .transport import _buffer_load, _buffer_ptr, _buffer_store
from .two_shot_allreduce import _SCOPE_SYS, _mark_sent

SCORE_BYTES = BEST * 4  # of a row and rank
_WAVE_RECORDS = RECORDS_PER_BLOCK * RECORD  # bytes a wave packs of a row
_SCORE_WAVES = 2  # of a sending block


def query_score_inbox_bytes(world_size: int, max_rows: int) -> int:
    """Size of a rank's inbox: two slots per rank, row and bank."""
    return 2 * 3 * world_size * max_rows * SLOT_BYTES


def can_join(world_size: int) -> bool:
    """Whether two waves can take the records of a row and rank: whole packs each."""
    return NUM_HEADS // world_size * RECORD % (2 * PACK_ROW) == 0


@dataclass(frozen=True)
class QueryScoreLayout:
    """What the waves of a launch take."""

    world_size: int
    rank: int
    max_rows: int
    halves: int = 1  # blocks that send a row: 1 or 2
    joined: bool = False  # the block of a half also takes that half of the peers' rows

    # What RowExchange asks for besides.
    two_hops = False
    rows_per_block = 1
    packs = send_packs = 1

    def __post_init__(self):
        if self.world_size not in (4, 8) or not 0 <= self.rank < self.world_size:
            raise ValueError(f"bad rank {self.rank} of {self.world_size}")
        if self.halves not in (1, 2):
            raise ValueError(f"{self.halves} blocks for a row")
        if self.joined and (self.halves != 2 or not can_join(self.world_size)):
            raise ValueError("only halves of a row can be sent and read by one block")

    @property
    def query_bytes(self) -> int:
        """Records of a row and rank."""
        return NUM_HEADS // self.world_size * RECORD

    @property
    def query_waves(self) -> int:
        return self.query_bytes // _WAVE_RECORDS

    @property
    def send_waves(self) -> int:
        """That send a row, in all its blocks."""
        return self.query_waves + _SCORE_WAVES

    @property
    def half_waves(self) -> int:
        """That send, of a block."""
        return -(-self.send_waves // self.halves)

    @property
    def waves_per_peer(self) -> int:
        """Parts of a peer's row, a wave each."""
        return 2 if self.world_size == 4 or self.joined else 1

    @property
    def read_waves(self) -> int:
        """Of a block that reads."""
        parts = 1 if self.joined else self.waves_per_peer
        return parts * (self.world_size - 1)

    @property
    def waves(self) -> int:
        if self.joined:
            return self.half_waves + self.read_waves
        return max(self.half_waves, self.read_waves)

    @property
    def peers(self) -> list[int]:
        """The other ranks, in the order of the stores."""
        n = self.world_size
        return [(self.rank + 1 + d) % n for d in range(n - 1)]

    def blocks(self, n_rows: int) -> int:
        """Blocks of a launch: those that send, then those that only read."""
        return (self.halves + (not self.joined)) * n_rows


class _QueryScoreExchange(RowExchange):
    """``inp_ptr``: the scores. ``keys``: (address, bytes from row to row) of the two parts
    of the new keys, the address of their places in the cache, that of the cache, the
    tokens and the bytes of a page of it. Without a cache nothing is inserted."""

    def __init__(
        self, layout, *, nope_ptr, rope_ptr, rope_stride, keys, outs, **kwargs
    ):
        super().__init__(layout, **kwargs)
        self.nope_ptr = nope_ptr
        self.rope_ptr = rope_ptr
        self.rope_stride = rope_stride
        self.keys = keys
        # (address, bytes of a row and rank) of the gathered records and scores
        self.outs = list(zip(outs, (layout.query_bytes, SCORE_BYTES)))
        halves = fx.Int32(layout.halves)
        self.reader = self.block - self.n_rows * halves
        # Of a block that sends: its row, which half, and this wave among all of the row
        self.sent_row = self.block // halves
        self.half = self.block - self.sent_row * halves
        self.part = self.half * fx.Int32(layout.half_waves) + self.wave

    def _pair_slot(self, r, slot, which, at):
        """From byte *at* on: slot *slot* in the inbox of rank *r*, that for the
        records (*which* 0) or the one for the scores (1)."""
        lay = self.layout
        slot = slot + fx.Int32(which * 3 * lay.world_size * lay.max_rows)
        return self._slot(r, slot, at, fx.Int32(SLOT_BYTES))

    def _out(self, which, row, rank, at):
        """From byte *at* on: what *rank* has in *row* of an output."""
        ptr, row_bytes = self.outs[which]
        off = fx.Int64(row) * fx.Int64(self.layout.world_size * row_bytes)
        off = off + fx.Int64(rank * fx.Int32(row_bytes) + at)
        return _buffer_ptr(ptr + off, T.i32, 16, fx.Int32(row_bytes))

    # Blocks that send

    @ASTRewriter.transform
    def send(self):
        """The role of the first blocks."""
        lay = self.layout
        sends = self.wave < fx.Int32(lay.half_waves)
        sends = sends & (self.part < fx.Int32(lay.send_waves))
        if (self.reader < fx.Int32(0)) & sends:
            begun = self._begin(self._send_call_at(self.half), 1)
            if self.part < fx.Int32(lay.query_waves):
                self._send_records(begun)
            else:
                self._send_scores(begun)

    def _send_call_at(self, half):
        """Each half of a row has a call number of its own. A block for a whole row
        counts both."""
        rows = fx.Int32(self.layout.max_rows)
        return self.send_calls_at + half * rows + self.sent_row

    def _load_groups(self, nope, rope, n):
        """NoPE and RoPE of *n* records, as ``pack_records`` takes them. *rope*: (buffer,
        bytes from record to record)."""
        groups = [
            _buffer_load(nope, self.at + fx.Int32(i * NOPE // 4), 4, fx.Int32)
            for i in range(2 * n)
        ]
        rope, stride = rope
        record, in_group = self.lane >> fx.Int32(3), self.lane & fx.Int32(7)
        at = record * (stride >> fx.Int32(2)) + in_group * fx.Int32(4)
        return [*groups, _buffer_load(rope, at, 4, fx.Int32)]

    def _send_records(self, begun):
        """Those of 4 heads."""
        n, stride = RECORDS_PER_BLOCK, self.rope_stride
        heads = fx.Int32(NUM_HEADS // self.layout.world_size)
        first = self.sent_row * heads + self.part * fx.Int32(n)
        nope = self.nope_ptr + fx.Int64(first) * fx.Int64(NOPE * 2)
        nope = _buffer_ptr(nope, T.i32, 16, fx.Int32(n * NOPE * 2))
        rope = self.rope_ptr + fx.Int64(first) * fx.Int64(stride)
        size = fx.Int32(n - 1) * stride + fx.Int32(ROPE * 2)
        rope = _buffer_ptr(rope, T.i32, 4, size)
        groups = self._load_groups(nope, (rope, stride), n)
        rocdl.sched_barrier(0)
        fp8, last_lines = pack_records(self.lane, groups)
        packed = [_mark_sent(v) for v in [*fp8, last_lines]]
        self._push_row(0, self.part * fx.Int32(_WAVE_RECORDS), begun, packed)

    def _send_scores(self, begun):
        n = SCORE_BYTES // (_SCORE_WAVES * PACK_ROW)
        part = self.part - fx.Int32(self.layout.query_waves)
        at = part * fx.Int32(n * PACK_ROW)
        scores = self.inp_ptr + fx.Int64(self.sent_row) * fx.Int64(SCORE_BYTES)
        scores = _buffer_ptr(scores + fx.Int64(at), T.i32, 16, fx.Int32(SCORE_BYTES))
        packed = [_mark_sent(v) for v in self.load(scores, n=n)]
        key = self._load_key(part == fx.Int32(0))
        self._push_row(1, at, begun, packed)
        self._insert_key(*key)

    def _load_key(self, mine):
        """(whether this wave inserts the new key of the row, its groups, its place in
        the cache), loads under way."""
        parts, places, cache, *_ = self.keys
        mine = mine & (cache != fx.Int64(0))
        bufs = []
        for (ptr, stride), values in zip(parts, (NOPE, ROPE)):
            at = ptr + fx.Int64(self.sent_row) * fx.Int64(stride)
            bufs.append(_buffer_ptr(at, T.i32, 4, _sized(mine, values * 2)))
        nope, rope = bufs
        # A wave has a single record: the RoPE part again for the other lanes.
        groups = self._load_groups(nope, (rope, fx.Int32(0)), 1)
        places = places + fx.Int64(self.sent_row) * fx.Int64(8)
        places = _buffer_ptr(places, T.i32, 4, _sized(mine, 4))
        return mine, groups, _buffer_load(places, fx.Int32(0), 1, fx.Int32)

    def _insert_key(self, mine, groups, place):
        """A record behind the end of the buffer, so of the other lanes, is dropped."""
        *_, cache, page, page_bytes = self.keys
        place = wave_uniform_i32(place[0])
        mine = mine & (place >= fx.Int32(0))
        first = place // page
        at = fx.Int64(first) * fx.Int64(page_bytes)
        at = at + fx.Int64((place - first * page) * fx.Int32(RECORD))
        fp8, last_lines = pack_records(self.lane, groups)
        buf = _buffer_ptr(cache + at, T.i32, 16, _sized(mine, RECORD))
        self._store_vecs(0, buf, [*fp8, last_lines])

    def _store_vecs(self, which, buf, vecs, policy=0):
        if which == 1:
            self.store(buf, vecs, policy=policy)
            return
        for i, vec in enumerate(vecs[:-1]):
            at = (i // 2) * RECORD + (i % 2) * (NOPE // 2)
            at = self.lane * fx.Int32(2) + fx.Int32(at // 4)
            _buffer_store(buf, at, vec, policy)
        record, in_group = self.lane >> fx.Int32(3), self.lane & fx.Int32(7)
        at = record * fx.Int32(RECORD // 4) + in_group * fx.Int32(4)
        _buffer_store(buf, at + fx.Int32(NOPE // 4), vecs[-1], policy)

    @ASTRewriter.transform
    def _push_row(self, which, at, begun, packed):
        """*packed*, what this wave has of the row, to the peers and into the output."""
        lay, row = self.layout, self.sent_row
        me = fx.Int32(lay.rank)
        (call,), _, patience = self._begun(begun)
        slot = self._addends_at(self._addend_bank(call)[0], row) + me
        slots = [self._pair_slot(r, slot, which, at) for r in lay.peers]
        rocdl.sched_barrier(0)
        if patience > fx.Int32(0):
            for buf in slots:
                self._store_vecs(which, buf, packed, _SCOPE_SYS)
        rocdl.sched_barrier(0)
        # Every wave has its call number, and the stores to the peers are under way.
        lds_barrier()
        self._store_vecs(which, self._out(which, row, me, at), packed)
        self._next_call(self._send_call_at(self.half), call)
        if const_expr(lay.halves == 1):
            self._next_call(self._send_call_at(fx.Int32(1)), call)
        if const_expr(lay.joined):
            # No block reads the call number of the readers: counted for later launches.
            self._next_call(self.calls_at + row, call, self.half == fx.Int32(0))

    # Blocks that read

    @ASTRewriter.transform
    def read(self):
        """The role of the other blocks: a wave takes the row of one peer, or a part.
        Joined: of the waves behind those that send."""
        lay = self.layout
        if const_expr(lay.joined):
            if self.wave >= fx.Int32(lay.half_waves):
                self._read_half()
        else:
            reads = self.wave < fx.Int32(lay.read_waves)
            if (self.reader >= fx.Int32(0)) & reads:
                self._read_row()

    def _read_half(self):
        """What it waits for comes from the two blocks of this row of every peer (the halves
        are cut in another place than the parts). They send before they wait, so two
        blocks at a time are enough on every rank: the lowest row that is not done needs
        only blocks that come next."""
        lay, row = self.layout, self.sent_row
        begun = self._begin(self._send_call_at(self.half), 1)
        (call,), failed, patience = self._begun(begun)
        # Behind the barrier the senders of the block write the next call number: it has
        # to be here, not only asked for. The compiler would wait at its first use.
        fence()
        rocdl.s_wait_loadcnt(0)
        # The stores to the peers get the room in the compute unit first.
        lds_barrier()
        rank = self._peer_rank(self.wave - fx.Int32(lay.half_waves))
        patience = self._take(row, rank, self.half, call, patience)
        self._report(failed, patience)

    def _read_row(self):
        lay, row = self.layout, self.reader
        begun = self._begin(self.calls_at + row, 1)
        per_peer = fx.Int32(lay.waves_per_peer)
        peer = self.wave // per_peer
        part = self.wave - peer * per_peer
        rank = self._peer_rank(peer)

        (call,), failed, patience = self._begun(begun)
        patience = self._take(row, rank, part, call, patience)
        lds_barrier()  # every wave has its call number
        self.end(([call], failed, patience), [row], [True])

    def _peer_rank(self, peer):
        rank = peer + fx.Int32(self.layout.rank + 1)
        ws = fx.Int32(self.layout.world_size)
        return (rank < ws).select(rank, rank - ws)

    def _take(self, row, rank, part, call, patience):
        """Part *part* of what *rank* has of *row* into the outputs."""
        lay = self.layout
        slot, before = [
            self._addends_at(bank, row) + rank for bank in self._addend_bank(call)
        ]
        loads, outs = [], []
        for which, (_, row_bytes) in enumerate(self.outs):
            n = row_bytes // (lay.waves_per_peer * PACK_ROW)  # packs a lane
            at = part * fx.Int32(n * PACK_ROW)
            self._rearm(self._pair_slot(lay.rank, before, which, at), [0], n)
            buf = self._pair_slot(lay.rank, slot, which, at)
            loads.append(partial(self.load, buf, 0, _SCOPE_SYS, n))
            outs.append(self._out(which, row, rank, at))
        fence()
        got = [load() for load in loads]
        got, patience = await_late(loads, got, patience)
        for buf, vecs in zip(outs, got):
            self.store(buf, vecs)
        return patience


def make_query_score_gather_kernel(layout: QueryScoreLayout):
    threads = layout.waves * 32
    name = f"query_score_gather_ws{layout.world_size}_r{layout.rank}_h{layout.halves}"
    name += "_joined" if layout.joined else ""

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def query_score_gather(
        nope_ptr: fx.Int64,
        rope_ptr: fx.Int64,
        scores_ptr: fx.Int64,
        state_ptr: fx.Int64,
        inbox0: fx.Int64,
        inbox1: fx.Int64,
        inbox2: fx.Int64,
        inbox3: fx.Int64,
        n_rows: fx.Int32,
        limit: fx.Int32,
        rope_stride: fx.Int32,
        inbox4: fx.Int64,
        inbox5: fx.Int64,
        inbox6: fx.Int64,
        inbox7: fx.Int64,
        query_out_ptr: fx.Int64,
        score_out_ptr: fx.Int64,
        key_nope_ptr: fx.Int64,
        key_rope_ptr: fx.Int64,
        places_ptr: fx.Int64,
        cache_ptr: fx.Int64,
        key_nope_stride: fx.Int32,
        key_rope_stride: fx.Int32,
        page: fx.Int32,
        page_bytes: fx.Int32,
    ):
        prefetch_kernel_code(layout.waves)
        ex = _QueryScoreExchange(
            layout,
            nope_ptr=nope_ptr,
            rope_ptr=rope_ptr,
            rope_stride=rope_stride,
            keys=(
                ((key_nope_ptr, key_nope_stride), (key_rope_ptr, key_rope_stride)),
                places_ptr,
                cache_ptr,
                page,
                page_bytes,
            ),
            outs=(query_out_ptr, score_out_ptr),
            inp_ptr=scores_ptr,
            state_ptr=state_ptr,
            inboxes=[inbox0, inbox1, inbox2, inbox3, inbox4, inbox5, inbox6, inbox7],
            n_rows=n_rows,
            limit=limit,
        )
        ex.send()
        ex.read()

    @flyc.jit
    def launch_query_score_gather(
        nope_ptr: fx.Int64,
        rope_ptr: fx.Int64,
        scores_ptr: fx.Int64,
        state_ptr: fx.Int64,
        inbox0: fx.Int64,
        inbox1: fx.Int64,
        inbox2: fx.Int64,
        inbox3: fx.Int64,
        n_rows: fx.Int32,
        limit: fx.Int32,
        rope_stride: fx.Int32,
        inbox4: fx.Int64,
        inbox5: fx.Int64,
        inbox6: fx.Int64,
        inbox7: fx.Int64,
        query_out_ptr: fx.Int64,
        score_out_ptr: fx.Int64,
        key_nope_ptr: fx.Int64,
        key_rope_ptr: fx.Int64,
        places_ptr: fx.Int64,
        cache_ptr: fx.Int64,
        key_nope_stride: fx.Int32,
        key_rope_stride: fx.Int32,
        page: fx.Int32,
        page_bytes: fx.Int32,
        blocks: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        query_score_gather(
            nope_ptr,
            rope_ptr,
            scores_ptr,
            state_ptr,
            inbox0,
            inbox1,
            inbox2,
            inbox3,
            n_rows,
            limit,
            rope_stride,
            inbox4,
            inbox5,
            inbox6,
            inbox7,
            query_out_ptr,
            score_out_ptr,
            key_nope_ptr,
            key_rope_ptr,
            places_ptr,
            cache_ptr,
            key_nope_stride,
            key_rope_stride,
            page,
            page_bytes,
        ).launch(grid=(blocks, 1, 1), block=(threads, 1, 1), stream=stream)

    launch_query_score_gather.func.__name__ = f"launch_{name}"
    launch_query_score_gather.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    }
    return launch_query_score_gather
