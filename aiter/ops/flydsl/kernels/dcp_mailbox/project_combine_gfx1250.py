# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 DCP LSE combine of projected outputs. Every rank has a partial output and an
LSE for every head and row. It multiplies the outputs of a head with the matrix of the
head and sends the product to the owner of the head. The owner weights the products by
the softmax of their LSE and sums them. Its own product stays in fp32.

One launch. A block has one head and one role, all senders stand before the readers. It
takes every n-th tile of 32 rows, so rows leave and arrive in the same order. A wave
holds a quarter of the columns of the matrix in registers.

Loads that are issued behind stores to a peer wait in the compute unit until those have
arrived. So a unit alone cannot keep the links busy, many have to send. Hence the small
blocks: two fit into a unit, mostly a sender and a reader.

The exchange is that of ``combine_gfx1250``: the payload is its own flag, a reader puts
the sentinel back one call later, which takes three banks, and the state counts the calls
per head and tile, so calls may differ in rows.

Progress: a sender waits for nobody, and all senders start before the first reader.
"""

from dataclasses import dataclass
from functools import reduce

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import as_ir_value, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from ..comm.row_exchange import await_late, fence, lds_barrier, report_timeout
from ..comm.transport import (
    _buffer_load,
    _buffer_ptr,
    _buffer_store,
    _global_ptr,
    atom_bf16_to_f32,
    atom_f32_to_bf16,
)
from ..comm.two_shot_allreduce import _SCOPE_DEV, _SCOPE_SYS, WAVE, _mark_sent
from ..communication_ops_utils import wave_uniform_i32
from ..gemm_common_gfx1250 import _lds_ptr
from ..gfx1250_ops import set_wave_sched_mode, tensor_load, tensor_store
from ..tdm_ops_gfx1250 import (
    make_tensor_descriptor_2d,
    update_tensor_descriptor_2d_rows,
)
from ..tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)
from .combine_gfx1250 import BANKS, LINE, _clean

LATENT, DIM = 512, 128
ROWS = 32  # of a tile
WAVES = 4  # of a block
TILE_BYTES = ROWS * DIM * 2
MESSAGE = TILE_BYTES + LINE  # a tile, then the LSE of its rows

_STEPS = LATENT // 32  # products of a sum
_HALVES = ROWS // 16
_PANELS = DIM // WAVES // 16  # of 16 columns, a wave
_PIECES = _HALVES * _PANELS  # of a tile, a wave: 16 rows of a panel, 512 B
_ROUND = 2  # steps whose values are loaded at once
_PEERS = 4  # whose products are loaded at once
# Bytes of a row in the LDS. The rows of a fragment lie on different banks.
_X_PITCH = LATENT * 2 + 16
_W_PITCH = DIM * 2 + 32
_Y_PITCH = DIM * 2 + 16
# The LDS of a block: tiles that come in and results that go out, two rings. The matrix
# lies over them until it is in registers.
_X_SLOTS, _Y_SLOTS = 4, 3
_X_SLOT, _Y_SLOT = ROWS * _X_PITCH, ROWS * _Y_PITCH
_Y_AT = _X_SLOTS * _X_SLOT
_LDS_BYTES = _Y_AT + _Y_SLOTS * _Y_SLOT  # at most half of the 320 KB of a unit
# In a block that reads, two waves load tiles and two store results: the data mover ends
# the loads and stores of a wave in order.
_LOADERS = WAVES // 2
_NEG_INF = float("-inf")
_SEND, _READ = 0, 1
_NOWHERE = 1 << 28  # a word behind the end of the state


@dataclass(frozen=True)
class ProjectLayout:
    """Compile-time shape. The same on every rank but for ``rank``. ``heads``: heads a
    rank owns."""

    world_size: int
    rank: int
    heads: int
    max_rows: int

    def __post_init__(self):
        if self.world_size not in (2, 4, 8) or not 0 <= self.rank < self.world_size:
            raise ValueError(f"bad rank {self.rank} of {self.world_size}")
        if self.heads <= 0 or self.max_rows <= 0 or self.state_i32 > _NOWHERE:
            raise ValueError(f"no kernel for {self.heads} heads, {self.max_rows} rows")

    @property
    def all_heads(self) -> int:
        return self.world_size * self.heads

    @property
    def peers(self) -> int:
        return self.world_size - 1

    @property
    def max_tiles(self) -> int:
        return -(-self.max_rows // ROWS)

    @property
    def inbox_bytes(self) -> int:
        """A message per bank, tile, sender and head."""
        return BANKS * self.max_tiles * self.peers * self.heads * MESSAGE

    @property
    def bank_words(self) -> int:
        """Bank of the next call per tile, for one head and role."""
        return -(-self.max_tiles // (4 * WAVE)) * 4 * WAVE

    @property
    def error_at(self) -> int:
        """Behind the banks of the senders and of the readers. Error word, a word free,
        then 64 bits: the address of its copy for the host."""
        return (self.all_heads + self.heads) * self.bank_words

    @property
    def state_i32(self) -> int:
        """Size of the zero-initialized state buffer."""
        return self.error_at + LINE // 4


def _tensor(at, row):
    """bf16 rows of *row* values at a byte address, for the data mover."""
    return fx.make_view(_global_ptr(at, T.bf16, 16), fx.make_layout((1, row), (row, 1)))


def _lds_load(base, at):
    """8 values a lane."""
    return fx.generic_load(_lds_ptr(base, at, T.bf16, 16), count=8)


def _lds_turned(base, at):
    """8 values of a column a lane. 8 lanes read 8 rows of 8 values and turn them."""
    # FlyDSL has no typed form of the turning load.
    space = llvm.PointerType.get(address_space=3)
    ptr = llvm.IntToPtrOp(space, as_ir_value(base + at)).result
    return fx.Vector(rocdl.ds_load_tr16_b128(T.vec(8, T.bf16), ptr))


def _product(w, x, acc):
    """16 columns of the matrix x 16 rows, 32 values of each, added to *acc*."""
    # ``fx.mma_atom_call`` takes tensors, these are values in registers.
    ty = T.vec(8, T.f32)
    w, x, acc = (as_ir_value(v) for v in (w, x, acc))
    return fx.Vector(rocdl.wmma_f32_16x16x32_bf16(ty, w, x, acc).result)


def _below(n):
    """The lowest *n* bits, all of them from 32 on and none below 1."""
    n = fx.max(fx.min(n, fx.Int32(32)), fx.Int32(0))
    bits = (fx.Int32(1) << (n & fx.Int32(31))) - fx.Int32(1)
    return (n == fx.Int32(32)).select(fx.Int32(-1), bits)


def _unset(values):
    """Values that nobody reads in the place of *values*, whose registers are free."""
    if isinstance(values, list):
        return [_unset(v) for v in values]
    # FlyDSL has no value without content.
    return type(values)(llvm.mlir_poison(as_ir_value(values).type))


def _next(place, n):
    """The place behind *place* in a ring of *n*."""
    return (place == fx.Int32(n - 1)).select(fx.Int32(0), place + fx.Int32(1))


class _Project:
    """A block of the launch."""

    def __init__(self, layout, lds, *, o, w_uv, lse, out, state, seq, qsl, **scalars):
        self.layout = layout
        self.lds = fx.make_view(lds, fx.make_layout(_LDS_BYTES // 2, 1))
        self.lds_at = fx.Int32(fx.ptrtoint(lds))
        self.o, self.w_uv, self.lse, self.out = o, w_uv, lse, out
        self.o_row, self.o_head = scalars["o_row"], scalars["o_head"]
        self.lse_row, self.lse_head = scalars["lse_row"], scalars["lse_head"]
        self.n_rows, self.limit = scalars["n_rows"], scalars["limit"]
        self.n_requests = n_requests = scalars["n_requests"]
        # Nothing is read without requests, the addresses may be 0.
        words = (n_requests > fx.Int32(0)).select(n_requests, fx.Int32(-1))
        size = (words + fx.Int32(1)) * fx.Int32(4)
        self.qsl_buf = _buffer_ptr(qsl, T.i32, 4, size)
        self.seq_buf = _buffer_ptr(seq, T.i32, 4, size)
        self.state_buf = _buffer_ptr(state, T.i32, 4, layout.state_i32 * 4)
        self.error_at = fx.Int32(layout.error_at)
        self.n_tiles = (self.n_rows + fx.Int32(ROWS - 1)) >> fx.Int32(5)
        self.block = fx.Int32(gpu.block_id("x"))
        thread = fx.Int32(gpu.thread_id("x"))
        self.lane = thread & fx.Int32(WAVE - 1)
        self.wave = wave_uniform_i32(thread >> fx.Int32(5))
        # A lane has 8 columns of a row in every piece.
        self.row, self.side = self.lane & fx.Int32(15), self.lane >> fx.Int32(4)
        self._take_head(**scalars)
        self._start()

    def _take_head(self, *, inboxes, n_senders, senders_a_head, readers_a_head, **_):
        """The head of the block, its first tile and the step to the next one."""
        lay = self.layout
        self.sending = self.block < n_senders
        place = self.block - self.sending.select(fx.Int32(0), n_senders)
        foreign = fx.Int32(lay.peers * lay.heads)
        turn = place // foreign
        unit = place - turn * foreign
        head = unit // fx.Int32(lay.peers)
        # Blocks next to each other send to different ranks.
        away = unit - head * fx.Int32(lay.peers)
        owner = (fx.Int32(lay.rank + 1) + away) & fx.Int32(lay.world_size - 1)
        own_turn = place // fx.Int32(lay.heads)
        pick = self.sending.select
        self.owner = pick(owner, fx.Int32(lay.rank))
        self.local_head = pick(head, place - own_turn * fx.Int32(lay.heads))
        self.first = pick(turn, own_turn)
        self.step = pick(senders_a_head, readers_a_head)
        self.head = self.owner * fx.Int32(lay.heads) + self.local_head
        # This rank among the senders of the owner
        self.place = pick(fx.Int32(lay.peers - 1) - away, fx.Int32(0))
        self.inbox = inboxes[0]
        for r in range(1, lay.world_size):
            self.inbox = (self.owner == fx.Int32(r)).select(inboxes[r], self.inbox)

    def _start(self):
        """The first loads."""
        self._load_matrix()
        # Requests at a distance of a 32nd of their number
        self.top_step = (self.n_requests + fx.Int32(WAVE - 1)) >> fx.Int32(5)
        self.top = self._window(fx.Int32(0), self.top_step)
        self.error = _buffer_load(
            self.state_buf, self.error_at, 1, fx.Int32, _SCOPE_DEV
        )

    # Matrix products

    def _load_matrix(self):
        """The matrix of the head to the end of the LDS. Every wave loads a quarter."""
        at = self.w_uv + fx.Int64(self.head) * fx.Int64(LATENT * DIM * 2)
        desc = make_tensor_descriptor_2d(
            _tensor(at, DIM),
            self.lds,
            (fx.Index(0), fx.Index(0)),
            (LATENT, DIM),
            (DIM, 1),
            (LATENT, DIM),
            elem_bytes=2,
            pad_interval=DIM,
            pad_amount=_W_PITCH // 2 - DIM,
            num_warps=WAVES,
            lds_byte_offset=fx.Index(_LDS_BYTES - LATENT * _W_PITCH),
            unit_dim1_stride=True,
        )
        tensor_load(desc.dgroup0, desc.dgroup1)

    def _load_tile(self, tile, slot, loaders):
        """The part of a tile of outputs that one of *loaders* waves loads. Zeros for
        rows that do not exist, also for a tile behind the last: the waits count the
        loads."""
        rows = ROWS // loaders
        here = tile < self.n_tiles
        row = here.select(tile * fx.Int32(ROWS) + self.wave * fx.Int32(rows), 0)
        at = self.o + fx.Int64(self.head) * fx.Int64(self.o_head)
        lds_at = slot * fx.Int32(_X_SLOT) + self.wave * fx.Int32(rows * _X_PITCH)
        desc = make_tensor_descriptor_2d(
            _tensor(at, LATENT),
            self.lds,
            (fx.Index(row), fx.Index(0)),
            (rows, LATENT),
            (self.o_row >> fx.Int32(1), 1),
            (rows, LATENT),
            elem_bytes=2,
            pad_interval=LATENT,
            pad_amount=_X_PITCH // 2 - LATENT,
            lds_byte_offset=fx.Index(lds_at),
            oob_outer_bound=here.select(self.n_rows, fx.Int32(0)),
            unit_dim1_stride=True,
        )
        tensor_load(desc.dgroup0, desc.dgroup1)

    def _fragment(self, at, more, load):
        """16 values a lane: 8 at byte *at* of the LDS, 8 at *more* behind it."""
        parts = [load(self.lds_at, at), load(self.lds_at, at + fx.Int32(more))]
        values = [p[i] for p in parts for i in range(8)]
        return fx.Vector.from_elements(values, fx.BFloat16)

    def _matrix(self):
        """The wave's columns: a fragment per panel and step. A lane holds 16 values of
        a column."""
        at = (self.side * fx.Int32(16) + (self.lane & fx.Int32(7))) * fx.Int32(_W_PITCH)
        at = at + ((self.lane >> fx.Int32(3)) & fx.Int32(1)) * fx.Int32(16)
        at = at + self.wave * fx.Int32(_PANELS * 32)
        at = at + fx.Int32(_LDS_BYTES - LATENT * _W_PITCH)

        def fragment(j, k):
            more = fx.Int32(k * 32 * _W_PITCH + j * 32)
            return self._fragment(at + more, 8 * _W_PITCH, _lds_turned)

        return [[fragment(j, k) for k in range(_STEPS)] for j in range(_PANELS)]

    def _products(self, matrix, slot):
        """The wave's columns of a tile times the matrix, in fp32, a vector a piece."""
        at = slot * fx.Int32(_X_SLOT) + self.row * fx.Int32(_X_PITCH)
        at = at + self.side * fx.Int32(32)

        def values(steps):
            """Fragments of the tile, a pair of halves per step."""
            return [
                [
                    self._fragment(
                        at + fx.Int32(h * 16 * _X_PITCH + k * 64), 16, _lds_load
                    )
                    for h in range(_HALVES)
                ]
                for k in steps
            ]

        sums = [fx.Vector.filled((8,), 0.0, fx.Float32)] * _PIECES
        coming = values(range(_ROUND))
        for first in range(0, _STEPS, _ROUND):
            here = coming
            coming = values(range(first + _ROUND, min(first + 2 * _ROUND, _STEPS)))
            rocdl.sched_barrier(0)
            for k, halves in enumerate(here, first):
                sums = [
                    _product(matrix[p % _PANELS][k], halves[p // _PANELS], total)
                    for p, total in enumerate(sums)
                ]
            rocdl.sched_barrier(0)
        return sums

    def _meet(self, loads):
        """A barrier of the block, once at most *loads* of a wave are under way."""
        rocdl.sched_barrier(0)
        rocdl.s_wait_tensorcnt(loads)
        lds_barrier()

    @ASTRewriter.transform
    def _take_matrix(self, loaders):
        """The matrix in registers. Then the first tiles take its place in the LDS, and
        the first of them is there at the end."""
        rocdl.sched_barrier(0)
        rocdl.s_wait_loadcnt(0)  # all waves have the banks before one changes them
        self._meet(0)
        matrix = self._matrix()
        self._meet(0)
        if self.wave < fx.Int32(loaders):
            for s in range_constexpr(_X_SLOTS):
                tile = self.first + self.step * fx.Int32(s)
                self._load_tile(tile, fx.Int32(s), loaders)
        self._meet(_X_SLOTS - 1)
        rocdl.sched_barrier(0)
        return matrix

    # State

    def _banks_at(self, role):
        lay = self.layout
        if role == _SEND:
            return self.head * fx.Int32(lay.bank_words)
        return (self.local_head + fx.Int32(lay.all_heads)) * fx.Int32(lay.bank_words)

    def _load_banks(self, role):
        """The banks of all tiles of the head, 4 a lane and vector."""
        at = self._banks_at(role) + self.lane * fx.Int32(4)
        return [
            _buffer_load(self.state_buf, at + fx.Int32(k), 4, fx.Int32, _SCOPE_DEV)
            for k in range(0, self.layout.bank_words, 4 * WAVE)
        ]

    def _bank(self, banks, tile):
        words = [v[i] for v in banks for i in range(4)]
        place = (tile >> fx.Int32(7)) * fx.Int32(4) + (tile & fx.Int32(3))
        word = words[0]
        for i, w in enumerate(words[1:], 1):
            word = (place == fx.Int32(i)).select(w, word)
        lane = (tile >> fx.Int32(2)) & fx.Int32(WAVE - 1)
        return fx.Int32(rocdl.readlane(T.i32, word, lane))

    @ASTRewriter.transform
    def _count(self, role, tile, bank):
        """The next call takes the next bank."""
        if self.wave == fx.Int32(0):
            word = fx.Vector.from_elements([_next(bank, BANKS)], fx.Int32)
            at = self._banks_at(role) + tile
            at = (self.lane == fx.Int32(0)).select(at, fx.Int32(_NOWHERE))
            _buffer_store(self.state_buf, at, word, _SCOPE_DEV)

    def _patience(self):
        """(whether an earlier call failed, trips a wait may take)."""
        failed = wave_uniform_i32(self.error[0])
        return failed, (failed == fx.Int32(0)).select(self.limit, fx.Int32(0))

    # LSE. A rank has no keys for some requests, their rows have no weight.

    def _load_lse(self, tile, row):
        """The LSE of row *row* of *tile*, any behind the last."""
        at = fx.min(tile * fx.Int32(ROWS) + row, self.n_rows - fx.Int32(1))
        at = fx.Int64(at) * fx.Int64(self.lse_row)
        at = self.lse + fx.Int64(self.head) * fx.Int64(self.lse_head) + at
        return fx.generic_load(_global_ptr(at, T.i32, 4), count=1)

    def _window(self, first, step):
        """[*first*, begin, end, keys] of the requests *first*, *first* + *step*, ...: a
        lane has one, and the end is where the next one of these begins."""
        at = fx.min(first + self.lane * step, self.n_requests)
        end = fx.min(at + step, self.n_requests)
        last = self.n_requests - fx.Int32(1)
        return [
            first,
            _buffer_load(self.qsl_buf, at, 1, fx.Int32),
            _buffer_load(self.qsl_buf, end, 1, fx.Int32),
            _buffer_load(self.seq_buf, fx.min(at, last), 1, fx.Int32),
        ]

    @ASTRewriter.transform
    def _seek(self, tile):
        """Loads of 32 requests from that of the first row of *tile* on. Waits for all
        loads under way."""
        row = tile * fx.Int32(ROWS)
        window, step = self.top, self.top_step
        while step > fx.Int32(1):
            ended = fx.ctpop(fx.Int32(rocdl.ballot(T.i32, window[2][0] <= row)))
            first = window[0] + ended * step
            step = (step + fx.Int32(WAVE - 1)) >> fx.Int32(5)
            window = self._window(first, step)
        return window

    def _empty_rows(self, window, row):
        """Mask of the rows from *row* on whose request has no keys."""
        begin, end, keys = (v[0] for v in window[1:])
        bits = _below(end - row) & (_below(begin - row) ^ fx.Int32(-1))
        bits = (keys == fx.Int32(0)).select(bits, fx.Int32(0))
        return reduce(
            lambda a, b: a | b,
            [fx.Int32(rocdl.readlane(T.i32, bits, i)) for i in range(WAVE)],
        )

    @ASTRewriter.transform
    def _without_weight(self, tile, window):
        """Mask of the rows of *tile* without weight on this rank. *window*: from
        ``_seek``."""
        row = tile * fx.Int32(ROWS)
        mask = self._empty_rows(window, row)
        end = fx.Int32(rocdl.readlane(T.i32, window[2][0], WAVE - 1))
        first = window[0] + fx.Int32(WAVE)
        while (end < row + fx.Int32(ROWS)) & (first < self.n_requests):
            window = self._window(first, fx.Int32(1))
            mask = mask | self._empty_rows(window, row)
            end = fx.Int32(rocdl.readlane(T.i32, window[2][0], WAVE - 1))
            first = first + fx.Int32(WAVE)
        # Rows behind the last request
        mask = mask | (_below(end - row) ^ fx.Int32(-1))
        return (self.n_requests >= fx.Int32(0)).select(mask, fx.Int32(0))

    def _masked(self, word, mask, tile, row):
        """The LSE in *word* as it is used: -inf without weight. Never the sentinel."""
        behind = tile * fx.Int32(ROWS) + row >= self.n_rows
        empty = ((mask >> row) & fx.Int32(1)) != fx.Int32(0)
        return _clean(word.bitcast(fx.Float32), empty | behind)

    # Messages

    def _message(self, bank, tile, sender):
        """That of *sender* in the inbox of the owner. The next ones follow, all heads of
        each."""
        lay = self.layout
        at = (bank * fx.Int32(lay.max_tiles) + tile) * fx.Int32(lay.peers) + sender
        at = at * fx.Int32(lay.heads) + self.local_head
        return _buffer_ptr(self.inbox + fx.Int64(at) * fx.Int64(MESSAGE), T.i32, 16)

    def _piece_at(self, p, sender=0):
        """Word of the lane in piece *p* of the wave, *sender* messages further."""
        at = self.wave * fx.Int32(_PIECES * 128) + self.lane * fx.Int32(4)
        return at + fx.Int32(sender * self.layout.heads * (MESSAGE // 4) + p * 128)

    def _lse_at(self, row, sender=0):
        at = sender * self.layout.heads * MESSAGE + TILE_BYTES
        return row + fx.Int32(at // 4)

    # Senders

    @ASTRewriter.transform
    def _send_lse(self, banks, tile, window, lse):
        """Of a whole tile: waves that store to one line of a peer wait for each
        other."""
        if tile < self.n_tiles:
            mask = self._without_weight(tile, window)
            word = self._masked(lse, mask, tile, self.lane)
            message = self._message(self._bank(banks, tile), tile, self.place)
            _buffer_store(message, self._lse_at(self.lane), word, _SCOPE_SYS)

    @ASTRewriter.transform
    def send(self):
        tile, slot, turn = self.first, fx.Int32(0), fx.Int32(0)
        banks = self._load_banks(_SEND)
        # Every fourth turn sends the LSE of four tiles, a wave has one of them.
        mine = tile + self.step * self.wave
        window, lse = self._seek(mine), self._load_lse(mine, self.lane)
        matrix = self._take_matrix(WAVES)
        while tile < self.n_tiles:
            sums = self._products(matrix, slot)
            bank = self._bank(banks, tile)
            self._count(_SEND, tile, bank)
            message = self._message(bank, tile, self.place)
            for p in range_constexpr(_PIECES):
                pack = _mark_sent(atom_f32_to_bf16(sums[p]))
                _buffer_store(message, self._piece_at(p), pack, _SCOPE_SYS)
            if turn == fx.Int32(0):
                self._send_lse(banks, mine, window, lse)
                mine = mine + self.step * fx.Int32(WAVES)
                window, lse = self._seek(mine), self._load_lse(mine, self.lane)
            turn = _next(turn, WAVES)
            # The next tile is there and all waves have read this one.
            self._meet(_X_SLOTS - 2)
            self._load_tile(tile + self.step * fx.Int32(_X_SLOTS), slot, WAVES)
            slot = _next(slot, _X_SLOTS)
            tile = tile + self.step
            rocdl.sched_barrier(0)

    # Readers

    @ASTRewriter.transform
    def _rearm(self, bank, tile):
        """The sentinel where the call before was read, in all rows: it may have had
        more of them."""
        inbox = self._message(bank, tile, fx.Int32(0))
        pack, word = [fx.Vector.filled((n,), -1, fx.Int32) for n in (4, 1)]
        for r in range_constexpr(self.layout.peers):
            for p in range_constexpr(_PIECES):
                _buffer_store(inbox, self._piece_at(p, r), pack, _SCOPE_SYS)
        if self.wave == fx.Int32(0):
            for r in range_constexpr(self.layout.peers):
                _buffer_store(inbox, self._lse_at(self.lane, r), word, _SCOPE_SYS)
        fence()

    def _loads(self, bank, tile, first=0):
        """What a reader waits for, as functions that load it: the pieces of each of the
        next peers from *first* on. At first also the LSE of all peers, for the lane's
        row in each half."""
        inbox = self._message(bank, tile, fx.Int32(0))
        peers = range(self.layout.peers)

        def pieces(r):
            return [
                _buffer_load(inbox, self._piece_at(p, r), 4, fx.Int32, _SCOPE_SYS)
                for p in range(_PIECES)
            ]

        def lses():
            rows = [self.row + fx.Int32(h * 16) for h in range(_HALVES)]
            return [
                _buffer_load(inbox, self._lse_at(row, r), 1, fx.Int32, _SCOPE_SYS)
                for row in rows
                for r in peers
            ]

        loads = [lambda r=r: pieces(r) for r in peers[first : first + _PEERS]]
        return loads if first else [*loads, lses]

    def _ask(self, banks, tile):
        """[bank, requests, own LSE, what the peers send] of *tile*, loads under way."""
        bank = self._bank(banks, tile)
        window = self._seek(tile)
        self._rearm(_next(_next(bank, BANKS), BANKS), tile)
        got = [load() for load in self._loads(bank, tile)]
        rows = [self.row + fx.Int32(h * 16) for h in range(_HALVES)]
        return [bank, window, [self._load_lse(tile, row) for row in rows], got]

    @ASTRewriter.transform
    def read(self):
        tile, slot, out = self.first, fx.Int32(0), fx.Int32(0)
        banks = self._load_banks(_READ)
        matrix = self._take_matrix(_LOADERS)
        failed, patience = self._patience()
        asked = self._ask(banks, tile)
        while tile < self.n_tiles:
            bank, window, own, got = asked
            sums = self._products(matrix, slot)
            got, patience = await_late(self._loads(bank, tile), got, patience)
            weights = self._weights(
                own, got[-1], self._without_weight(tile, window), tile
            )
            sums = self._weighted(sums, weights)
            sums = self._add(sums, got[:-1], weights, 0)
            sums, patience = self._add_others(sums, weights, bank, tile, patience)
            self._stage(sums, out)
            self._count(_READ, tile, bank)
            coming = tile + self.step
            if coming < self.n_tiles:
                asked = self._ask(banks, coming)
            else:
                asked = _unset(asked)
            # As in ``send``. And the next place for a result is free.
            rocdl.sched_barrier(0)
            if self.wave < fx.Int32(_LOADERS):
                rocdl.s_wait_tensorcnt(_X_SLOTS - 2)
            else:
                rocdl.s_wait_tensorcnt(_Y_SLOTS - 2)
            lds_barrier()
            if self.wave < fx.Int32(_LOADERS):
                later = tile + self.step * fx.Int32(_X_SLOTS)
                self._load_tile(later, slot, _LOADERS)
            else:
                self._store_tile(tile, out)
            slot, out = _next(slot, _X_SLOTS), _next(out, _Y_SLOTS)
            tile = coming
            rocdl.sched_barrier(0)
        who = self.block + fx.Int32(1)
        report_timeout(self.state_buf, self.error_at, who, failed, patience)

    def _weights(self, own, peers, mask, tile):
        """Of every rank, this one first, for the lane's row in each half: the softmax of
        the LSE, zeros if nobody has keys."""
        n = self.layout.peers
        zero = fx.Float32(0.0)
        weights = []
        for h in range(_HALVES):
            word = self._masked(own[h], mask, tile, self.row + fx.Int32(h * 16))
            lses = [v[0] for v in (word, *peers[h * n : (h + 1) * n])]
            lses = [v.bitcast(fx.Float32) for v in lses]
            top = reduce(fx.max, lses)
            top = (top == fx.Float32(_NEG_INF)).select(zero, top)
            shares = [fx.exp(v - top) for v in lses]
            total = reduce(lambda a, b: a + b, shares)
            scale = (total > zero).select(fx.Float32(1.0) / total, zero)
            weights.append([v * scale for v in shares])
        return weights

    def _weighted(self, sums, weights):
        """The own products. A rank without weight may hold anything."""
        zeros = fx.Vector.filled((8,), 0.0, fx.Float32)
        return [
            self._plus(zeros, v.bitcast(fx.Int32), weights[p // _PANELS][0], 8)
            for p, v in enumerate(sums)
        ]

    def _add(self, sums, parts, weights, first):
        """The pieces of the peers from *first* on, *parts* has a list of each."""
        for r, part in enumerate(parts, first + 1):
            sums = [
                self._plus(total, part[p], weights[p // _PANELS][r], 4)
                for p, total in enumerate(sums)
            ]
        return sums

    def _add_others(self, sums, weights, bank, tile, patience):
        """The peers whose products have not been loaded yet."""
        for first in range(_PEERS, self.layout.peers, _PEERS):
            loads = self._loads(bank, tile, first)
            got = [load() for load in loads]
            got, patience = await_late(loads, got, patience)
            sums = self._add(sums, got, weights, first)
        return sums, patience

    def _plus(self, total, words, weight, n):
        """*total* + *weight* x the values in *n* words, fp32 or pairs of bf16."""
        mask = (weight == fx.Float32(0.0)).select(fx.Int32(0), fx.Int32(-1))
        words = words & fx.Vector.filled((n,), mask, fx.Int32)
        term = words.bitcast(fx.Float32) if n == 8 else atom_bf16_to_f32(words)
        return fmath.fma(term, fx.Vector.filled((8,), weight, fx.Float32), total)

    def _stage(self, sums, out):
        """The wave's pieces of a result to their place in the LDS, in bf16."""
        at = fx.Int32(_Y_AT) + out * fx.Int32(_Y_SLOT) + self.side * fx.Int32(16)
        at = at + self.row * fx.Int32(_Y_PITCH) + self.wave * fx.Int32(_PANELS * 32)
        for p, total in enumerate(sums):
            more = p // _PANELS * 16 * _Y_PITCH + p % _PANELS * 32
            ptr = _lds_ptr(self.lds_at, at + fx.Int32(more), T.i32, 16)
            fx.generic_store(ptr, atom_f32_to_bf16(total))

    @ASTRewriter.transform
    def _store_tile(self, tile, out):
        """The wave's half of a result to memory."""
        n = ROWS // (WAVES - _LOADERS)
        half = self.wave - fx.Int32(_LOADERS)
        row = tile * fx.Int32(ROWS) + half * fx.Int32(n)
        lds_at = (
            fx.Int32(_Y_AT) + out * fx.Int32(_Y_SLOT) + half * fx.Int32(n * _Y_PITCH)
        )
        desc = make_tensor_descriptor_2d(
            _tensor(self.out + fx.Int64(self.local_head * fx.Int32(DIM * 2)), DIM),
            self.lds,
            (fx.Index(row), fx.Index(0)),
            (n, DIM),
            (self.layout.heads * DIM, 1),
            (n, DIM),
            elem_bytes=2,
            pad_interval=DIM,
            pad_amount=_Y_PITCH // 2 - DIM,
            lds_byte_offset=fx.Index(lds_at),
            for_store=True,
            unit_dim1_stride=True,
        )
        rows = fx.min(self.n_rows - row, fx.Int32(n))
        desc = update_tensor_descriptor_2d_rows(desc, rows)
        if rows > fx.Int32(0):
            tensor_store(desc.dgroup0, desc.dgroup1)


def make_project_combine_kernel(layout: ProjectLayout):
    """Launcher: (o, w_uv, lse, out, state, seq_lens, query_start_loc, inboxes 0 to 3,
    rows, senders, senders a head, readers a head, bytes from row to row and from head to
    head of o, the same of lse, requests or -1 if all rows have keys, trips of a wait,
    inboxes 4 to 7, blocks, stream)."""
    name = (
        f"dcp_project_combine_gfx1250_ws{layout.world_size}_r{layout.rank}"
        f"_h{layout.heads}_m{layout.max_rows}"
    )

    @fx.struct
    class Shared:
        data: fx.Array[fx.BFloat16, _LDS_BYTES // 2, 256]

    @flyc.kernel(name=name, known_block_size=[WAVES * WAVE, 1, 1])
    def dcp_project_combine(
        o: fx.Int64,
        w_uv: fx.Int64,
        lse: fx.Int64,
        out: fx.Int64,
        state: fx.Int64,
        seq: fx.Int64,
        qsl: fx.Int64,
        inbox0: fx.Int64,
        inbox1: fx.Int64,
        inbox2: fx.Int64,
        inbox3: fx.Int64,
        n_rows: fx.Int32,
        n_senders: fx.Int32,
        senders_a_head: fx.Int32,
        readers_a_head: fx.Int32,
        o_row: fx.Int32,
        o_head: fx.Int32,
        lse_row: fx.Int32,
        lse_head: fx.Int32,
        n_requests: fx.Int32,
        limit: fx.Int32,
        inbox4: fx.Int64,
        inbox5: fx.Int64,
        inbox6: fx.Int64,
        inbox7: fx.Int64,
    ):
        set_wave_sched_mode()
        shared = fx.SharedAllocator(static=True).allocate(Shared).peek()
        block = _Project(
            layout,
            shared.data.ptr,
            o=o,
            w_uv=w_uv,
            lse=lse,
            out=out,
            state=state,
            seq=seq,
            qsl=qsl,
            inboxes=[inbox0, inbox1, inbox2, inbox3, inbox4, inbox5, inbox6, inbox7],
            n_rows=n_rows,
            n_senders=n_senders,
            senders_a_head=senders_a_head,
            readers_a_head=readers_a_head,
            o_row=o_row,
            o_head=o_head,
            lse_row=lse_row,
            lse_head=lse_head,
            n_requests=n_requests,
            limit=limit,
        )
        send, read = block.send, block.read
        if block.sending:
            send()
        else:
            read()
        rocdl.s_wait_tensorcnt(0)

    @flyc.jit
    def launch_dcp_project_combine(
        o: fx.Int64,
        w_uv: fx.Int64,
        lse: fx.Int64,
        out: fx.Int64,
        state: fx.Int64,
        seq: fx.Int64,
        qsl: fx.Int64,
        inbox0: fx.Int64,
        inbox1: fx.Int64,
        inbox2: fx.Int64,
        inbox3: fx.Int64,
        n_rows: fx.Int32,
        n_senders: fx.Int32,
        senders_a_head: fx.Int32,
        readers_a_head: fx.Int32,
        o_row: fx.Int32,
        o_head: fx.Int32,
        lse_row: fx.Int32,
        lse_head: fx.Int32,
        n_requests: fx.Int32,
        limit: fx.Int32,
        inbox4: fx.Int64,
        inbox5: fx.Int64,
        inbox6: fx.Int64,
        inbox7: fx.Int64,
        blocks: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        dcp_project_combine(
            o,
            w_uv,
            lse,
            out,
            state,
            seq,
            qsl,
            inbox0,
            inbox1,
            inbox2,
            inbox3,
            n_rows,
            n_senders,
            senders_a_head,
            readers_a_head,
            o_row,
            o_head,
            lse_row,
            lse_head,
            n_requests,
            limit,
            inbox4,
            inbox5,
            inbox6,
            inbox7,
        ).launch(grid=(blocks, 1, 1), block=(WAVES * WAVE, 1, 1), stream=stream)

    launch_dcp_project_combine.func.__name__ = f"launch_{name}"
    launch_dcp_project_combine.compile_hints["waves_per_eu"] = 2  # 512 registers
    launch_dcp_project_combine.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        # Plain branches where all lanes agree.
        "structurizecfg-skip-uniform-regions": True,
    }
    return launch_dcp_project_combine
