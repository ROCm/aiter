# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 sparse MLA decode on the fp8_k3_mla_640 cache, in one launch: the best 2,048
of the scores of all ranks, the pack of bf16 queries, and the attention over the winners
of this rank.

A block of four waves has 96 heads of a query, or 32 with three blocks a query. It works
through tiles of 32 keys. Pass t is QK(t) with a barrier, then PV(t - 1). Behind the
products of PV(t - 1) run the softmax of tile t and the loads of V(t) and K(t + 1). A load
from shared memory waits for the products in front of it, so there are few groups of
them. The base of the exponent is the maximum of the first tile. A row whose sum passes
``limit`` is done again with its true maximum.
"""

import math
from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import T

from ..gemm_common_gfx1250 import prefetch_kernel_code
from ..gfx1250_ops import (
    hold_sgprs,
    hold_vgprs,
    opaque_sgpr_i64,
    prefetch_long_code,
    set_wave_sched_mode,
    unlikely,
)
from ..tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)
from .dcp_top_scores import BEST, best_scores
from .k3_mla_640_q_pack import _ODD, _pack_group, _pack_odd_group
from .sparse_mla_common import (
    P_PITCH,
    PITCH,
    RECORD,
    SLOT,
    Frame,
    Tile,
    ballot,
    buffer_store,
    fence,
    fresh_lane,
    gather_records,
    global_load,
    greatest,
    greatest4,
    lane_of,
    lds_load,
    lds_store,
    load_records,
    mem_store,
    output_buffer,
    pair_of,
    pin,
    record_source,
    repeat_while,
    settle,
    signal,
    sum4,
    uniform,
    wait,
    wait_records,
    when,
)

BLOCK = 128
NUM_HEADS, V_DIM, Q_DIM = 96, 512, 576
ROW_BYTES = NUM_HEADS * V_DIM * 2
OUT_PITCH = 272
# Tiles that are asked for in advance. The data mover writes them to shared memory in front
# of the waves, so more of them delay the start of a row. With fewer a row runs dry when
# the memory is busy.
AHEAD = 4
# Places in shared memory: three slots of 32 records for Q, a ring of slots for the tiles,
# a spare one, which is scratch for the selection.
AT_RING = 3 * SLOT
AT_SPARE = AT_RING + (AHEAD + 1) * SLOT
AT_P = AT_SPARE + SLOT
P_BYTES = NUM_HEADS * P_PITCH
AT_SUMS = AT_P + 2 * P_BYTES
SUM_BYTES = NUM_HEADS * 32
AT_SCALES = AT_SUMS + 2 * SUM_BYTES
AT_OUT = AT_SCALES + 2 * 512
AT_IDS = AT_OUT + 4 * 16 * OUT_PITCH
LDS_BYTES = AT_IDS + 4 * BEST

I32, U32, I64, U64 = fx.Int32, fx.Uint32, fx.Int64, fx.Uint64
F32, BF16 = fx.Float32, fx.BFloat16
INF = math.inf
LN2 = 0.6931471805599453

# Product of QK with the barrier signal behind it. It also says that this wave has read
# the slot that is filled next.
_SIGNAL_AT = 2
# Products of PV with K of the next tile, with its first scale for V, and with the group
# of stores and loads for this tile behind them.
_K_AT, _SCALE_AT, _V_AT = 3, 37, 40
# The same group for a block of 32 heads.
_STORE_AT_32 = 9
_SOFTMAX_STEPS_32 = 17
_AGAIN_BYTES = 12 * 1024  # code of a second pass
_LATE_BYTES = 24 * 1024  # code between the pack of the queries and the end of the tiles


class _Queries:
    """The bf16 queries [ranks, rows, 96 / ranks, 576] of a wave, packed into the records
    in shared memory that packed queries would be loaded to: the bytes of
    k3_mla_640_q_pack. Batches of 4 heads, two for each slot of 32 heads."""

    def __init__(self, frame, q_ptr, num_rows, row, wave, lane, ranks, slots):
        self.frame, self.wave, self.lane, self.slots = frame, wave, lane, slots
        self.of_rank = 24 // ranks  # batches
        self.q_ptr, self.num_rows, self.row = U64(q_ptr), num_rows, row

    def base(self, slot, half):
        batch = U32((I32(slot) * 4 + self.wave) * 2 + half)
        rank, inside = batch // U32(self.of_rank), batch % U32(self.of_rank)
        size = 4 * Q_DIM * 2
        first = U64(rank) * U64(self.num_rows) + U64(self.row)
        at = first * U64(size * self.of_rank) + U64(inside * U32(size))
        return I64(self.q_ptr + at)

    def read(self, base, values, rope):
        head = Q_DIM * 2
        groups = [
            global_load(base, values, I32, 4, (i // 2) * head + (i % 2) * V_DIM)
            for i in range(8)
        ]
        return [*groups, global_load(base, rope, I32, 4)]

    def offsets(self, lane):
        """Of a lane in a batch: of the values without and with a position."""
        rope = (lane >> 3) * (Q_DIM * 2) + (lane & 7) * 16 + 2 * V_DIM
        return pin(U32(lane * 16)), pin(U32(rope))

    def load(self):
        offsets = self.offsets(self.lane)
        bases = [
            opaque_sgpr_i64(self.base(s, half)) for s in self.slots for half in range(2)
        ]
        self.groups = [self.read(b, *offsets) for b in bases]
        hold_sgprs(bases)
        hold_vgprs(offsets)

    def write(self, lane, at, scales, fp8):
        """*at*: the first of the 4 records."""
        record = lane >> 3
        values = at + U32(lane * 8 + (lane >> 4) * 16)
        rope = at + U32(record * PITCH + 576)
        pairs = at + U32(record * 2 + RECORD)
        for i in range(8):
            off = i // 2 * PITCH
            lds_store(values + U32(off + i % 2 * 288), fp8[i])
            # The 8 lanes of a group write the same scale, twice.
            twice = fx.Int16(scales[i] * U32(0x0101))
            lds_store(pairs + U32(off + i % 2 * 8), twice)
        lds_store(rope + U32((lane & 7) * 8), fp8[8])
        twice = I32(scales[8] * U32(0x0101))
        lds_store(rope + U32(80), fx.Vector.from_elements([twice, I32(0)], I32))

    def store(self, at, between):
        """*at*: the first slot. *between*: runs behind a batch."""

        def place(i):
            """Of batch *i*, a number or a value."""
            return at + U32((i // 2) * SLOT + (self.wave * 8 + (i % 2) * 4) * PITCH)

        most = U32(0)
        for i, groups in enumerate(self.groups):
            packed = [_pack_group(g) for g in groups]
            for largest, _, _ in packed:
                most = fx.max(most, largest)
            _, scales, fp8 = zip(*packed)
            self.write(self.lane, place(i), scales, fp8)
            fence()
            between(i)

        def again():
            """NaN, inf or a value above the range of the scale: all batches again, one
            by one, so that this code exists once."""
            lane, i = fresh_lane(), self.frame.reg(I32, init=0)
            offsets = self.offsets(lane)

            def one():
                slot, half = I32(U32(i.v) >> U32(1)), i.v & 1
                base = opaque_sgpr_i64(self.base(self.slots[0] + slot, half))
                packed = [_pack_odd_group(g) for g in self.read(base, *offsets)]
                first = U32(slot) * U32(SLOT)
                first = first + U32((self.wave * 8 + half * 4) * PITCH)
                self.write(lane, at + first, *zip(*packed))
                i.v = i.v + 1
                return i.v < 2 * len(self.slots)

            repeat_while(one)

        when(unlikely(ballot(most >= U32(_ODD)) != U32(0)), again)


def _decode(a, ranks, packed, blocks):
    """*a*: the arguments of the kernel by name. *blocks* x 32 heads in a block."""
    shared = fx.SharedAllocator(static=True).allocate(LDS_BYTES, alignment=256)
    lds = U32(fx.ptrtoint(shared._ptr))
    frame = Frame()
    reg, regs = frame.reg, frame.regs
    set_wave_sched_mode()
    prefetch_kernel_code(BLOCK // 32)
    small = blocks == 1  # three blocks a row
    heads = 32 * blocks
    tid = I32(gpu.thread_id("x"))
    w, lane = uniform(tid >> 5), tid & 31
    group = U32(gpu.block_id("x"))
    row, part = (group // U32(3), group % U32(3)) if small else (group, U32(0))
    row, first_head = I32(row), I32(part) * 32
    low, high = lane & 15, lane >> 4
    ids_at = lds + U32(AT_IDS)
    of_wave = uniform(lds + U32(w * (8 * PITCH)))

    def query_records(i):
        """Loads the packed records of 8 heads of slot *i*."""
        first = U64(row) * U64(NUM_HEADS) + U64(first_head + i * 32 + w * 8)
        addr = U64(a.q_ptr) + first * U64(RECORD)
        load_records(of_wave + U32((2 if small else i) * SLOT), addr)

    slots = [I32(part)] if small else [I32(i) for i in range(3)]
    queries = _Queries(frame, a.q_ptr, a.num_rows, row, w, lane, ranks, slots)
    if packed and not small:
        for i in range(3):
            query_records(i)
    fence()
    n = best_scores(
        frame,
        ranks=ranks,
        rows_first=packed,
        row=row,
        wave=w,
        lane=lane,
        scores=a.scores,
        own_ids=a.own_ids,
        requests=a.requests,
        pages=a.pages,
        num_rows=a.num_rows,
        rank=a.rank,
        num_requests=a.num_requests,
        num_pages=a.num_pages,
        page_stride=a.page_stride,
        page=a.page,
        page_inverse=a.page_inverse,
        page_pitch=a.page_pitch,
        num_slots=a.num_slots,
        drop=a.drop,
        scratch=lds + U32(0 if small else AT_SPARE),
        out=ids_at,
        more_loads=(lambda: None) if packed else queries.load,
    )
    out = output_buffer(a.out_ptr, U32(a.num_rows) * U32(ROW_BYTES))
    of_row = (U32(row) * U32(NUM_HEADS) + U32(first_head)) * U32(V_DIM * 2)
    lse_at = I64(row) * I64(NUM_HEADS) + I64(first_head + w * 32 + lane)

    def no_keys():
        """No key of this rank: zeros and -inf."""
        wait_records(0)
        zeros = fx.Vector.filled(4, 0, I32)
        first = of_row + U32(w * (heads // 4)) * U32(1024)
        for i in range(heads // 2):
            buffer_store(out, zeros, U32(lane * 16) + U32(i * 512), first)
        when(w < blocks, lambda: mem_store(a.lse_ptr, lse_at, F32(-INF)))

    def attention():
        tiles = (n + 31) >> 5
        behind = n - (tiles - 1) * 32
        tile = Tile(
            frame, lds, w, lane, blocks, 8 if small else 2, AT_P, AT_SUMS, AT_SCALES
        )
        source = record_source(U64(a.kv_ptr), a.num_slots)
        last_slot = U32(a.num_slots) - U32(1)
        # Register pairs of lanes hold the 8 record numbers of this wave for a tile, for
        # 16 tiles and for the 16 behind them.
        ids, ids_next = reg(U32, 4), reg(U32, 4)
        t = reg(I32, init=1)  # tile of QK
        # Slots of tiles t - 1, t and t + 1, buffers of P(t - 1) and of the scales of V(t).
        before, here, there = (reg(U32, init=AT_RING + i * SLOT) for i in range(3))
        p_buffer, scale_buffer = reg(U32, init=0), reg(U32, init=512)
        bad = reg(I32, init=0)

        def ask(block):
            """Numbers of 512 keys. Masked keys read the record of the first one."""
            first = block * 512 + (lane >> 1) * 32 + w * 8 + (lane & 1) * 4
            for i in range(4):
                at = (first + i < n).select(first + i, I32(0))
                ids_next.put(i, lds_load(ids_at + U32(at * 4), U32))

        def turn(block):
            fence()
            for i in range(4):
                ids.put(i, fx.min(ids_next.v[i], last_slot))
            fence()
            when(I32(block) * 512 < n, lambda: ask(I32(block)))

        def gather(slot, pick):
            first, second = (
                [lane_of(I32(ids.v[i]), pick + o) for i in range(4)] for o in (0, 1)
            )
            gather_records(of_wave + slot, source, first, second)

        def fetch_start(i):
            """Tile *i* of the first ones, if the row has it."""

            def run():
                if i == 0:
                    turn(1)
                gather(U32(AT_RING + i * SLOT), I32(2 * i))

            when(tiles > i, run) if i else run()

        def fetch_next():
            """To the slot of tile t - 1."""
            x = t.v + AHEAD

            def run():
                when((x & 15) == 0, lambda: turn((x >> 4) + 1))
                gather(before.v, (x & 15) * 2)

            when(x < tiles, run)

        def wait_open(count, most):
            """At most *count* loads of records stay open. 0 <= count <= most."""
            if most == 0:
                wait_records(0)
                return

            def choose(lo, hi):
                if lo == hi:
                    wait_records(lo)
                    return
                mid = (lo + hi + 1) // 2
                when(count >= mid, lambda: choose(mid, hi), lambda: choose(lo, mid - 1))

            choose(0, most)

        def clear():
            for x in tile.acc:
                for y in x:
                    y.v = settle(fx.Vector.filled(8, 0.0, F32))

        # ---- the first records, and the pack of the queries behind them ----
        ask(I32(0))
        started = fx.min(tiles, I32(AHEAD + 1))
        if packed:
            if small:
                query_records(0)
            for i in range(AHEAD + 1):
                fetch_start(i)
        else:
            for i in range(3):
                fetch_start(i)
            fence()

            def between(batch):
                if 3 + batch <= AHEAD:
                    fetch_start(3 + batch)
                fence()

            queries.store(lds + U32(2 * SLOT if small else 0), between)
            if ranks == 8 and not small:
                # The selection is longer: prefetch_kernel_code ends in front of the tiles.
                when(w == 2, lambda: prefetch_long_code(_LATE_BYTES, part=2))
        clear()  # here, so that the first pass of the tiles is as the others
        wait_open(started - 1, AHEAD)  # tile 0, and the packed queries
        signal()
        wait()

        # ---- sums and maxima over the block: [heads][4 quarters of the keys] ----
        top, total, norm = (regs(blocks, dtype=F32) for _ in range(3))
        scratch = lds + U32(AT_OUT + w * (16 * OUT_PITCH))

        def store_max(values):
            for b, v in enumerate(values):
                lds_store(tile.sum_to + U32(b * 512), v)

        def load_max():
            return [
                lds_load(tile.sum_from + U32(g * 1024), F32, 4) for g in range(blocks)
            ]

        def store_sums():
            for b in range(blocks):
                at = tile.sum_to + U32(SUM_BYTES + b * 512)
                lds_store(at, tile.sums[b].v[1])
            for b in range(blocks):
                at = tile.sum_to + U32(SUM_BYTES + b * 512 + 16)
                lds_store(at, tile.sums[b].v[0])

        def load_sums():
            of = tile.sum_from + U32(SUM_BYTES)
            return [
                [lds_load(of + U32(g * 1024 + o), F32, 4) for g in range(blocks)]
                for o in (0, 16)
            ]

        def set_total(exact, rounded):
            for g in range(blocks):
                total[g].v, norm[g].v = sum4(exact[g]), sum4(rounded[g])

        def spread(values):
            """A value per head to a register for each block of 16 heads."""
            for g, v in enumerate(values):
                lds_store(scratch + U32((g * 32 + lane) * 4), v)
            return [
                lds_load(scratch + U32((i * 16 + low) * 4), F32)
                for i in range(2 * blocks)
            ]

        def set_base(maxima, meanwhile=lambda: None):
            for g, m in enumerate(maxima):
                top[g].v = greatest4(m)
            x = spread([(m.v == F32(-INF)).select(F32(0.0), m.v) for m in top])
            meanwhile()
            for b in range(blocks):
                tile.base[b].v = (w & 1 != 0).select(x[blocks + b], x[b])

        scale2 = pair_of(a.scale, a.scale)

        # ---- the softmax of a tile in small steps ----
        def softmax_96(i):
            """18 steps of at most 4 instructions, then the first sums in 5 more."""
            if i < 18:
                b, x = divmod(i, 6)
                if x == 0:
                    for e in range(4):
                        tile.scale_scores(b, e, scale2)
                elif x < 5:
                    tile.exponent(b, 2 * x - 2)
                    tile.exponent(b, 2 * x - 1)
                else:
                    for e in range(4):
                        tile.round_p(b, e)
            elif i < 20:
                for y in range((i - 18) * 3, (i - 17) * 3):
                    tile.exact_pairs(y >> 1, y & 1)
            elif i < 23:
                for h in range(2):
                    for e in range(2):
                        tile.rounded_pair(i - 20, h, e)

        def sums_96(i):
            """The last sums of a tile in 12 steps."""
            b = i % 3
            if i < 6:
                tile.halve_sums(b, i // 3)
            elif i < 9:
                tile.join_sums(b)
            elif i < 12:
                tile.add_sums(b)

        def softmax_32(i):
            if i < 2:
                tile.scale_scores(0, 2 * i, scale2, hold=True)
                tile.scale_scores(0, 2 * i + 1, scale2, hold=True)
            elif i < 10:
                tile.exponent(0, i - 2, hold=True)
            elif i < 12:
                tile.round_p(0, 2 * i - 20)
                tile.round_p(0, 2 * i - 19)
            elif i == 12:
                tile.exact_pairs(0, 0, hold=True)
                tile.exact_pairs(0, 1, hold=True)
            elif i < _SOFTMAX_STEPS_32:
                tile.rounded_pair(0, (i - 13) >> 1, (i - 13) & 1)

        def sums_32(i):
            if i == 0:
                tile.halve_sums(0, 0, hold=True)
                tile.halve_sums(0, 1, hold=True)
            elif i == 1:
                tile.join_sums(0)
            else:
                tile.add_sums(0, hold=True)

        softmax, softmax_steps = (softmax_32, 17) if small else (softmax_96, 23)
        last_sums, sum_steps = (sums_32, 3) if small else (sums_96, 12)
        products, pieces = 5 * blocks, range(4 * blocks)

        def load_tile_k(at):
            for i in range(18):
                tile.load_k(tile.k_at + at, i)

        def load_tile_k_scales(at):
            for j in range(3):
                tile.load_k_scale(tile.k_scale_at + at, j)

        def load_tile_v(at):
            for i in range(16):
                tile.load_v(tile.v_at + at, i)

        def mask_behind():
            when(behind < 32, lambda: tile.mask(behind))

        # ---- the queries and tile 0 ----
        q_at, q_scale_at = [], []
        for b in range(blocks):
            head = (w & 1) * (16 * blocks) + b * 16
            slot = U32(2 * SLOT) if small else U32(head >> 5) * U32(SLOT)
            of_head = lds + slot + U32(((head & 31) + low) * PITCH)
            q_at.append(of_head + U32(high * 16))
            q_scale_at.append(of_head + U32(RECORD + high * 4))
        for i in range(18):
            for b in range(blocks):
                tile.load_q(q_at[b], b, i)
        for j in range(3):
            for b in range(blocks):
                tile.load_q_scale(q_scale_at[b], b, j)
        first_slot, second_slot = U32(AT_RING), U32(AT_RING + SLOT)
        load_tile_k(first_slot)
        load_tile_k_scales(first_slot)
        fence()
        for i in range(products):
            tile.qk(i)
            if i == 0:
                tile.store_loaded_v_scale(tile.scale_to)
            fence()
        when(tiles == 1, mask_behind)
        store_max([tile.tile_max(b) * a.scale for b in range(blocks)])
        when(tiles > 1, lambda: wait_open(started - 2, AHEAD - 1))  # tile 1
        signal()
        wait()
        maxima = load_max()
        load_tile_v(first_slot)
        for i in range(4):
            tile.load_v_scale(tile.scale_from, i)

        def second_k():
            load_tile_k_scales(second_slot)
            load_tile_k(second_slot)

        when(tiles > 1, second_k)
        fence()

        def most_v():
            fence()
            for j in range(7):
                for x in range(3):
                    tile.convert_v(j, x, hold=True)
                fence()

        set_base(maxima, most_v if small else lambda: None)
        fence()
        for x in tile.sums:
            x.v = pair_of(F32(0.0), F32(0.0))
        until = 12 if small else softmax_steps
        for i in range(until):
            softmax(i)
        for b in range(blocks):
            tile.store_p(tile.p_to, b)
        when(tiles > 1, lambda: tile.store_loaded_v_scale(tile.scale_to + U32(512)))
        for i in range(until, softmax_steps):
            softmax(i)
        fence()

        # ---- the other tiles ----
        def step():
            t.v = t.v + 1
            before.v, here.v = here.v, there.v
            end = U32(AT_RING + AHEAD * SLOT)
            there.v = (there.v == end).select(U32(AT_RING), there.v + U32(SLOT))
            p_buffer.v = p_buffer.v ^ U32(P_BYTES)
            scale_buffer.v = scale_buffer.v ^ U32(512)

        def wait_next():
            """Tile t + 1 is there. All up to t - 1 + AHEAD were asked for."""
            left = tiles - (t.v + 2)
            when(
                left >= AHEAD - 2,
                lambda: wait_records(AHEAD - 2),
                lambda: wait_open(left, AHEAD - 3),
            )

        def finish_sums():
            """The totals of the row, one barrier. The loads of P(t - 1) go with it."""
            for i in range(sum_steps):
                last_sums(i)
            store_sums()
            wait_records(0)
            signal()
            wait()

        def check():
            over = fx.Boolean(False)
            for g in range(blocks):
                over = over | ~(total[g].v <= a.limit)
            bad.v = (ballot(over) != U32(0)).select(I32(1), I32(0))

        def tile_96(now, later):
            """*now*: tile t exists, *later*: tile t + 1 too."""
            p_in = tile.p_from + p_buffer.v
            if now:
                for i in range(15):
                    tile.qk(i)
                    if i == 0:
                        p_in = pin(p_in)
                        p_out = pin(tile.p_to + (p_buffer.v ^ U32(P_BYTES)))
                    if i == 1:
                        v_in = pin(tile.v_at + here.v)
                        k_in = pin(tile.k_at + there.v) if later else None
                    if i == 2 and later:
                        k_scale_in = pin(tile.k_scale_at + there.v)
                        scale_out = tile.scale_to + (scale_buffer.v ^ U32(512))
                        scale_out = pin(scale_out)
                    if i == 13:
                        scale_in = pin(tile.scale_from + scale_buffer.v)
                    if 4 <= i < 7:
                        sums_96((i - 4) * 2)
                        sums_96((i - 4) * 2 + 1)
                    elif 7 <= i < 13:
                        sums_96(i - 1)
                    if i == 1 and later:
                        wait_next()
                    if i == _SIGNAL_AT:
                        signal()
                    if i == 3:
                        wait()
                        for x in pieces:
                            tile.load_p(p_in, x)
                        fence()
                    if i == 9 and later:
                        fence()
                        fetch_next()
                    if 11 <= i < 14:
                        tile.convert_v(0, i - 11)
                    fence()
                if not later:
                    mask_behind()
                fence()
            else:
                p_in = pin(p_in)
                finish_sums()
                for x in pieces:
                    tile.load_p(p_in, x)
                sums = load_sums()
                fence()
                for x in range(3):
                    tile.convert_v(0, x)
                set_total(*sums)
                check()

            def pv_part():
                for m in range(48):
                    j, i = divmod(m, 6)
                    tile.pv(m)
                    if j < 7 and 1 <= i < 4:
                        tile.convert_v(j + 1, i - 1)
                    if now:
                        if i == 0:
                            softmax_96(3 * j)
                        if i > 3:
                            softmax_96(3 * j + i - 3)
                        if later and m == _K_AT:
                            fence()
                            mine = (w & 1 != 0).select(U32(8), U32(0))
                            scale_pair.v = lds_load(k_scale_in + mine, U32)
                            for x in range(18):
                                tile.load_k(k_in, x)
                        if later and m == _SCALE_AT:
                            scale_pair.v = pin(tile.v_scale_of(scale_pair.v))
                        if m == _V_AT:
                            fence()
                            if later:
                                for x in range(3):
                                    tile.load_k_scale(k_scale_in, x)
                            for b in range(3):
                                tile.store_p(p_out, b)
                            if later:
                                tile.store_v_scale(scale_out, scale_pair.v)
                            for x in range(4):
                                tile.load_v_scale(scale_in, x)
                            for x in range(16):
                                tile.load_v(v_in, x)
                    fence()

            if now:
                pv_part()
            else:
                when(unlikely(bad.v != 0), clear, pv_part)

        scale_pair = reg(U32)

        def tile_32(now, later):
            """The same for 32 heads. There is one group of loads, behind QK, and the 21
            products of a pass follow each other."""
            p_in = tile.p_from + p_buffer.v
            if now:
                for i in range(5):
                    tile.qk(i)
                    if i == 0:  # the last block of V(t - 1)
                        tile.convert_v(7, 0, hold=True)
                    if i == 1:
                        tile.convert_v(7, 1)
                        tile.convert_v(7, 2)
                    if i == 1 and later:
                        wait_next()
                    if i == 2:
                        sums_32(0)
                        p_in = pin(p_in)
                        v_in = pin(tile.v_at + here.v)
                        scale_in = pin(tile.scale_from + scale_buffer.v)
                        signal()
                    if i == 3:
                        wait()
                        sums_32(1)
                        if later:
                            k_in = pin(tile.k_at + there.v)
                            k_scale_in = pin(tile.k_scale_at + there.v)
                    if i == 4:
                        sums_32(2)
                        p_out = pin(tile.p_to + (p_buffer.v ^ U32(P_BYTES)))
                        if later:
                            scale_out = tile.scale_to + (scale_buffer.v ^ U32(512))
                            scale_out = pin(scale_out)
                            fetch_next()
                    fence()
                if not later:
                    mask_behind()
                fence()
                for x in pieces:
                    tile.load_p(p_in, x)
                if later:
                    for x in range(3):
                        tile.load_k_scale(k_scale_in, x)
                    for x in range(18):
                        tile.load_k(k_in, x)
                for x in range(4):
                    tile.load_v_scale(scale_in, x)
                for x in range(16):
                    tile.load_v(v_in, x)
                fence()
                for _ in range(4):  # scales of a product must be in v0 to v255
                    hold_vgprs([x.v for x in tile.q_scale[0]])
            else:
                p_in = pin(p_in)
                for x in range(3):
                    tile.convert_v(7, x, hold=True)
                finish_sums()
                for x in pieces:
                    tile.load_p(p_in, x)
                sums = load_sums()
                fence()
                set_total(*sums)
                check()

            def pv_part():
                for m in range(16):
                    j, i = divmod(m, 2)
                    tile.pv(m)
                    if now:
                        softmax_32(2 * m)
                        softmax_32(2 * m + 1)
                        if m == _STORE_AT_32:
                            fence()
                            tile.store_p(p_out, 0)
                            if later:
                                tile.store_loaded_v_scale(scale_out)
                            fence()
                        if j > 0 and i == 0:  # V(t) over what the products have read
                            tile.convert_v(j - 1, 0, hold=True)
                        elif j > 0:
                            tile.convert_v(j - 1, 1)
                            tile.convert_v(j - 1, 2)
                    fence()

            if now:
                pv_part()
            else:
                when(unlikely(bad.v != 0), clear, pv_part)

        run_tile = tile_32 if small else tile_96

        def middle():
            run_tile(True, True)
            step()

        def all_tiles():
            repeat_while(lambda: t.v < tiles - 1, middle)
            run_tile(True, False)
            step()

        when(tiles > 1, all_tiles)
        run_tile(False, False)

        # ---- the row again with its true maxima, from the same slots ----
        def again():
            prefetch_long_code(_AGAIN_BYTES, part=1)
            true_max = regs(blocks, dtype=F32)
            for b in range(blocks):
                true_max[b].v = -INF
                tile.sums[b].v = pair_of(F32(0.0), F32(0.0))

            def slot_of(x):
                return U32(AT_RING) + U32(x) % U32(AHEAD + 1) * U32(SLOT)

            def fetch(x):
                """Tile *x*. Every wave has read the slot."""
                first = x * 32 + w * 8 + (lane & 7)
                at = (first < n).select(first, I32(0))
                number = lds_load(ids_at + U32(at * 4), U32)
                number = I32(fx.min(number, last_slot))
                halves = (
                    [lane_of(number, I32(i + o)) for i in range(4)] for o in (0, 4)
                )
                gather_records(of_wave + slot_of(x), source, *halves)

            def fetch_first():
                def one():
                    fetch(t.v)
                    t.v = t.v + 1

                t.v = 0
                repeat_while(lambda: t.v < fx.min(tiles, I32(AHEAD)), one)
                t.v = 0

            def scores():
                when(t.v + AHEAD < tiles, lambda: fetch(t.v + AHEAD))
                wait_open(fx.min(tiles - 1 - t.v, I32(AHEAD)), AHEAD)
                signal()
                wait()
                load_tile_k(slot_of(t.v))
                load_tile_k_scales(slot_of(t.v))
                fence()
                for i in range(products):
                    tile.qk(i)
                when(t.v == tiles - 1, lambda: tile.mask(behind))

            def one_max():
                scores()
                for b in range(blocks):
                    true_max[b].v = greatest(true_max[b].v, tile.tile_max(b))
                signal()
                wait()  # every wave has read the slot
                t.v = t.v + 1

            def one_tile():
                scores()
                for i in range(softmax_steps):
                    softmax(i)
                for i in range(sum_steps):
                    last_sums(i)
                for b in range(blocks):
                    tile.store_p(tile.p_to, b)
                tile.store_loaded_v_scale(tile.scale_to)
                signal()
                wait()
                for x in pieces:
                    tile.load_p(tile.p_from, x)
                for i in range(4):
                    tile.load_v_scale(tile.scale_from, i)
                load_tile_v(slot_of(t.v))
                fence()
                for j in range(8):
                    for x in range(3):
                        tile.convert_v(j, x)
                    for i in range(2 * blocks):
                        tile.pv(j * 2 * blocks + i)
                    fence()
                signal()
                wait()
                t.v = t.v + 1

            fetch_first()
            repeat_while(lambda: t.v < tiles, one_max)
            fetch_first()
            store_max([m.v * a.scale for m in true_max])
            signal()
            wait()
            maxima = load_max()
            fence()
            set_base(maxima)
            fence()
            repeat_while(lambda: t.v < tiles, one_tile)
            store_sums()
            signal()
            wait()
            sums = load_sums()
            fence()
            set_total(*sums)
            signal()
            wait()

        when(unlikely(bad.v != 0), again)

        # ---- output: [16 heads, 128 columns] through shared memory, so that a store
        # writes whole lines. The accesses of a wave run in order, one buffer is enough ----
        inverse = [
            F32(
                rocdl.rcp(
                    T.f32,
                    (top[g].v == F32(-INF)).select(F32(1.0), norm[g].v).ir_value(),
                )
            )
            for g in range(blocks)
        ]
        factor = spread(inverse)
        fence()
        out_to = scratch + U32(low * OUT_PITCH + high * 16)
        out_from = scratch + U32(high * OUT_PITCH + low * 16)
        # Eleven bits: the rest of the address goes into the offsets of the stores.
        out_at = pin(U32(high * 1024 + low * 16 + w * 256)) & U32(2047)
        lines = []

        def transpose(i):
            by = fx.Vector.filled(8, factor[i], F32)
            for j in range(8):
                x = tile.acc[i][j].v * by
                x = fx.Vector.from_elements([BF16(x[e]) for e in range(8)], BF16)
                lds_store(out_to + U32(j * 32), x.bitcast(I32))
            fence()
            lines.append(
                [lds_load(out_from + U32(e * 2 * OUT_PITCH), I32, 4) for e in range(8)]
            )
            fence()

        def write(i):
            for e in range(8):
                at = out_at | U32((i * 16 + e * 2) * 1024)
                buffer_store(out, lines[i][e], at, of_row)
            fence()

        for i in range(2 * blocks):
            transpose(i)
            if i:
                write(i - 1)
        write(2 * blocks - 1)

        def store_lse():
            m, x = top[blocks - 1].v, total[blocks - 1].v
            for g in range(blocks - 2, -1, -1):
                m = (w == g).select(top[g].v, m)
                x = (w == g).select(total[g].v, x)
            value = (m + F32(rocdl.log(T.f32, x.ir_value()))) * F32(LN2)
            mem_store(a.lse_ptr, lse_at, value)

        when(w < blocks, store_lse)

    when(unlikely(n == 0), no_keys, attention)


def make_sparse_mla_decode_kernel(ranks: int, packed: bool, heads: int):
    """Launcher for *ranks* ranks and *heads* heads a block, 96 or 32.

    *packed*: the queries are records [rows, 96, 640] and the scores [rows, ranks x 2048],
    else bf16 [ranks, rows, 96 / ranks, 576] and [ranks, rows, 2048].
    Sums above ``limit`` make the second pass of a row.
    """
    if ranks not in (4, 8) or heads not in (32, 96):
        raise ValueError(f"no kernel for {ranks} ranks, {heads} heads a block")
    name = f"sparse_mla_decode_h{heads}_r{ranks}_{'packed' if packed else 'bf16'}"

    @flyc.kernel(name=name, known_block_size=[BLOCK, 1, 1])
    def sparse_mla_decode(
        q_ptr: fx.Int64,
        kv_ptr: fx.Int64,
        scores: fx.Int64,
        own_ids: fx.Int64,
        requests: fx.Int64,
        pages: fx.Int64,
        out_ptr: fx.Int64,
        lse_ptr: fx.Int64,
        num_rows: fx.Int32,
        num_slots: fx.Int32,
        rank: fx.Int32,
        num_requests: fx.Int32,
        num_pages: fx.Int32,
        page_stride: fx.Int32,
        page: fx.Int32,
        page_inverse: fx.Int32,
        page_pitch: fx.Int32,
        drop: fx.Int32,
        scale: fx.Float32,
        limit: fx.Float32,
    ):
        arguments = SimpleNamespace(
            q_ptr=q_ptr,
            kv_ptr=kv_ptr,
            scores=scores,
            own_ids=own_ids,
            requests=requests,
            pages=pages,
            out_ptr=out_ptr,
            lse_ptr=lse_ptr,
            num_rows=num_rows,
            num_slots=num_slots,
            rank=rank,
            num_requests=num_requests,
            num_pages=num_pages,
            page_stride=page_stride,
            page=page,
            page_inverse=page_inverse,
            page_pitch=page_pitch,
            drop=drop,
            scale=scale,
            limit=limit,
        )
        _decode(arguments, ranks, packed, heads // 32)

    @flyc.jit
    def launch_sparse_mla_decode(
        q_ptr: fx.Int64,
        kv_ptr: fx.Int64,
        scores: fx.Int64,
        own_ids: fx.Int64,
        requests: fx.Int64,
        pages: fx.Int64,
        out_ptr: fx.Int64,
        lse_ptr: fx.Int64,
        num_rows: fx.Int32,
        num_slots: fx.Int32,
        rank: fx.Int32,
        num_requests: fx.Int32,
        num_pages: fx.Int32,
        page_stride: fx.Int32,
        page: fx.Int32,
        page_inverse: fx.Int32,
        page_pitch: fx.Int32,
        drop: fx.Int32,
        scale: fx.Float32,
        limit: fx.Float32,
        blocks: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        sparse_mla_decode(
            q_ptr,
            kv_ptr,
            scores,
            own_ids,
            requests,
            pages,
            out_ptr,
            lse_ptr,
            num_rows,
            num_slots,
            rank,
            num_requests,
            num_pages,
            page_stride,
            page,
            page_inverse,
            page_pitch,
            drop,
            scale,
            limit,
        ).launch(grid=(blocks, 1, 1), block=(BLOCK, 1, 1), stream=stream)

    launch_sparse_mla_decode.func.__name__ = f"launch_{name}"
    launch_sparse_mla_decode.compile_hints["waves_per_eu"] = (1, 1)
    launch_sparse_mla_decode.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        # Branches on scalar conditions stay branches.
        "structurizecfg-skip-uniform-regions": True,
        "vectorize-slp": False,
    }
    return launch_sparse_mla_decode
