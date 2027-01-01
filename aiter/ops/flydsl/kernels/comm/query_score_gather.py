# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250: what sparse MLA decode with decode context parallelism does in front of its
attention, in one kernel: the pack of the bf16 queries into fp8_k3_mla_640 records, their
all-gather over the heads, and the all-gather of the best scores of every rank.

The first blocks pack and send rows of this rank, the others wait for those of the peers
and store them. The exchange is that of ``RowExchange`` with one hop; a row has a slot for
its records and one for its scores.
"""

from dataclasses import dataclass
from functools import partial

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import rocdl
from flydsl.expr.typing import T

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


@dataclass(frozen=True)
class QueryScoreLayout:
    """What the blocks and waves of a launch take. ``rows_per_block``: for the blocks
    that send and for those that read."""

    world_size: int
    rank: int
    max_rows: int
    rows_per_block: int = 1

    # What RowExchange asks for besides.
    two_hops = False
    packs = send_packs = 1

    def __post_init__(self):
        if self.world_size not in (4, 8) or not 0 <= self.rank < self.world_size:
            raise ValueError(f"bad rank {self.rank} of {self.world_size}")

    @property
    def query_bytes(self) -> int:
        """Records of a row and rank."""
        return NUM_HEADS // self.world_size * RECORD

    @property
    def query_waves(self) -> int:
        return self.query_bytes // _WAVE_RECORDS

    @property
    def send_waves(self) -> int:
        return self.query_waves + _SCORE_WAVES

    @property
    def waves_per_peer(self) -> int:
        """Of a reading block."""
        return 2 if self.world_size == 4 else 1

    @property
    def read_waves(self) -> int:
        return self.waves_per_peer * (self.world_size - 1)

    @property
    def waves(self) -> int:
        return max(self.send_waves, self.read_waves)

    @property
    def peers(self) -> list[int]:
        """The other ranks, in the order of the stores."""
        n = self.world_size
        return [(self.rank + 1 + d) % n for d in range(n - 1)]

    def blocks(self, n_rows: int) -> int:
        return 2 * -(-n_rows // self.rows_per_block)


class _QueryScoreExchange(RowExchange):
    """``inp_ptr``: the scores."""

    def __init__(self, layout, *, nope_ptr, rope_ptr, rope_stride, outs, **kwargs):
        super().__init__(layout, **kwargs)
        self.nope_ptr = nope_ptr
        self.rope_ptr = rope_ptr
        self.rope_stride = rope_stride
        # (address, bytes of a row and rank) of the gathered records and scores
        self.outs = list(zip(outs, (layout.query_bytes, SCORE_BYTES)))
        rows = fx.Int32(layout.rows_per_block)
        self.n_senders = (self.n_rows + rows - fx.Int32(1)) // rows
        self.reader = self.block - self.n_senders

    def _rows_of(self, block):
        """(rows of a block of its role, whether each is there)."""
        first = block * fx.Int32(self.layout.rows_per_block)
        rows = [first + fx.Int32(i) for i in range(self.layout.rows_per_block)]
        # The first one is there for sure.
        return rows, [True] + [row < self.n_rows for row in rows[1:]]

    def _pair_slot(self, r, slot, which, at, there):
        """From byte *at* on: slot *slot* in the inbox of rank *r*, that for the
        records (*which* 0) or the one for the scores (1)."""
        lay = self.layout
        slot = slot + fx.Int32(which * 3 * lay.world_size * lay.max_rows)
        return self._slot(r, slot, at, _sized(there, SLOT_BYTES))

    def _out(self, which, row, rank, at, there):
        """From byte *at* on: what *rank* has in *row* of an output."""
        ptr, row_bytes = self.outs[which]
        off = fx.Int64(row) * fx.Int64(self.layout.world_size * row_bytes)
        off = off + fx.Int64(rank * fx.Int32(row_bytes) + at)
        return _buffer_ptr(ptr + off, T.i32, 16, _sized(there, row_bytes))

    # Blocks that send

    @ASTRewriter.transform
    def send(self):
        """The role of the first blocks."""
        sends = self.wave < fx.Int32(self.layout.send_waves)
        if (self.block < self.n_senders) & sends:
            self._send_rows()

    @ASTRewriter.transform
    def _send_rows(self):
        rows, here = self._rows_of(self.block)
        begun = self._begin(self.send_calls_at + rows[0], len(rows))
        if self.wave < fx.Int32(self.layout.query_waves):
            self._send_records(rows, here, begun)
        else:
            self._send_scores(rows, here, begun)

    def _load_queries(self, row, there):
        """NoPE and RoPE of 4 heads, as ``pack_records`` takes them."""
        n, stride = RECORDS_PER_BLOCK, self.rope_stride
        heads = fx.Int32(NUM_HEADS // self.layout.world_size)
        first = row * heads + self.wave * fx.Int32(n)
        nope = self.nope_ptr + fx.Int64(first) * fx.Int64(NOPE * 2)
        nope = _buffer_ptr(nope, T.i32, 16, _sized(there, n * NOPE * 2))
        groups = [
            _buffer_load(nope, self.at + fx.Int32(i * NOPE // 4), 4, fx.Int32)
            for i in range(2 * n)
        ]
        size = fx.Int32(n - 1) * stride + fx.Int32(ROPE * 2)
        if there is not True:
            size = there.select(size, fx.Int32(0))
        rope = self.rope_ptr + fx.Int64(first) * fx.Int64(stride)
        rope = _buffer_ptr(rope, T.i32, 4, size)
        record, in_group = self.lane >> fx.Int32(3), self.lane & fx.Int32(7)
        at = record * (stride >> fx.Int32(2)) + in_group * fx.Int32(4)
        return [*groups, _buffer_load(rope, at, 4, fx.Int32)]

    def _send_records(self, rows, here, begun):
        loaded = [self._load_queries(*row) for row in zip(rows, here)]
        rocdl.sched_barrier(0)
        packed = []
        for groups in loaded:
            fp8, last_lines = pack_records(self.lane, groups)
            packed.append([_mark_sent(v) for v in [*fp8, last_lines]])
        at = self.wave * fx.Int32(_WAVE_RECORDS)
        self._push_rows(0, at, rows, here, begun, packed)

    def _send_scores(self, rows, here, begun):
        n = SCORE_BYTES // (_SCORE_WAVES * PACK_ROW)
        at = (self.wave - fx.Int32(self.layout.query_waves)) * fx.Int32(n * PACK_ROW)
        packed = []
        for row, there in zip(rows, here):
            scores = self.inp_ptr + fx.Int64(row) * fx.Int64(SCORE_BYTES)
            size = _sized(there, SCORE_BYTES)
            scores = _buffer_ptr(scores + fx.Int64(at), T.i32, 16, size)
            packed.append([_mark_sent(v) for v in self.load(scores, n=n)])
        self._push_rows(1, at, rows, here, begun, packed)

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
    def _push_rows(self, which, at, rows, here, begun, packed):
        """*packed*, what this wave has of *rows*, to the peers and into the output."""
        lay = self.layout
        me = fx.Int32(lay.rank)
        calls, _, patience = self._begun(begun)
        stores = []
        for call, row, there, vecs in zip(calls, rows, here, packed):
            slot = self._addends_at(self._addend_bank(call)[0], row) + me
            stores += [
                (self._pair_slot(r, slot, which, at, there), vecs) for r in lay.peers
            ]
        rocdl.sched_barrier(0)
        if patience > fx.Int32(0):
            for buf, vecs in stores:
                self._store_vecs(which, buf, vecs, _SCOPE_SYS)
        rocdl.sched_barrier(0)
        for row, there, vecs in zip(rows, here, packed):
            self._store_vecs(which, self._out(which, row, me, at, there), vecs)
        lds_barrier()  # every wave has its call numbers
        for call, row, there in zip(calls, rows, here):
            self._next_call(self.send_calls_at + row, call, there)

    # Blocks that read

    @ASTRewriter.transform
    def read(self):
        """The role of the other blocks: a wave takes the rows of one peer, or a part."""
        reads = self.wave < fx.Int32(self.layout.read_waves)
        if (self.reader >= fx.Int32(0)) & reads:
            self._read_rows()

    def _read_rows(self):
        lay = self.layout
        rows, here = self._rows_of(self.reader)
        begun = self._begin(self.calls_at + rows[0], len(rows))
        per_peer = fx.Int32(lay.waves_per_peer)
        peer = self.wave // per_peer
        part = self.wave - peer * per_peer
        rank = peer + fx.Int32(lay.rank + 1)
        ws = fx.Int32(lay.world_size)
        rank = (rank < ws).select(rank, rank - ws)
        takes = [
            row_bytes // (lay.waves_per_peer * PACK_ROW) for _, row_bytes in self.outs
        ]  # packs a lane
        ats = [part * fx.Int32(n * PACK_ROW) for n in takes]

        calls, failed, patience = self._begun(begun)
        loads, outs, awaited = [], [], []
        for call, row, there in zip(calls, rows, here):
            slot, before = [
                self._addends_at(bank, row) + rank for bank in self._addend_bank(call)
            ]
            for which, (n, at) in enumerate(zip(takes, ats)):
                old = self._pair_slot(lay.rank, before, which, at, there)
                self._rearm(old, [0], n)
                buf = self._pair_slot(lay.rank, slot, which, at, there)
                loads.append(partial(self.load, buf, 0, _SCOPE_SYS, n))
                outs.append(self._out(which, row, rank, at, there))
                awaited.append(_sized(there, -1))
        fence()
        got = [load() for load in loads]
        alone = lay.rows_per_block == 1
        got, patience = await_late(loads, got, patience, None if alone else awaited)
        for buf, vecs in zip(outs, got):
            self.store(buf, vecs)
        lds_barrier()  # every wave has its call numbers
        self.end((calls, failed, patience), rows, here)


def make_query_score_gather_kernel(layout: QueryScoreLayout):
    threads = layout.waves * 32
    name = (
        f"query_score_gather_ws{layout.world_size}_r{layout.rank}"
        f"_b{layout.rows_per_block}"
    )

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
    ):
        prefetch_kernel_code(layout.waves)
        ex = _QueryScoreExchange(
            layout,
            nope_ptr=nope_ptr,
            rope_ptr=rope_ptr,
            rope_stride=rope_stride,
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
        ).launch(grid=(blocks, 1, 1), block=(threads, 1, 1), stream=stream)

    launch_query_score_gather.func.__name__ = f"launch_{name}"
    launch_query_score_gather.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    }
    return launch_query_score_gather
