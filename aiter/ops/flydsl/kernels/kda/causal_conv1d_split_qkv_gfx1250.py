# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Prefill causal convolution (width 4) with split q, k, v and SiLU for bf16 rows with
contiguous channels, gfx1250.

A block of three teams owns the channels of q, k or v for one tile of rows. A team has
``team_channels`` channels and one wave per 128 of them. Tensor loads stream the rows
through a ring of ``_RING`` places of 8 rows in LDS, so that a row block is loaded while
the one before is computed. All waves meet once per row block. Results go back into the
ring, into the place of their input, and tensor stores write them to memory.

The first three rows of a sequence need its old state, not the rows before. A tile leaves
them out, and one sequence per tile gets them and its new state as an extra head job.

The float operations and their order are those of the Triton tile kernel, so the bits are
the same.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as llvm_dialect
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from ..comm.row_exchange import lds_barrier
from ..comm.transport import _global_ptr
from ..communication_ops_utils import wave_uniform_i32
from ..gemm_common_gfx1250 import _lds_ptr, get_flush_lds_size, prefetch_kernel_code
from ..gfx1250_ops import (
    hold_vgprs,
    memory_order,
    opaque_sgpr_i32,
    tensor_load,
    tensor_store,
)
from ..kernels_common import LOG2E, pin_i32
from ..mega_moe_gfx1250.tdm_prims import tdm_group0, tdm_wait
from ..tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)
from .flash_prefill_common_gfx1250 import (
    exp2,
    nothing,
    pack_bf16,
    pair,
    rcp,
    widen_bf16,
)

WAVE = 32
TEAMS = 3
PARTS = 3 * TEAMS  # teams that own all channels of a tile
MAX_TILE_ROWS = 256
_ROWS = 8  # rows of a row block
_AHEAD = 3  # row blocks in flight: one in use, the others on their way
_RING = 6  # places: the blocks in flight and those with results that go to memory
_WAVE_CHANNELS = 128


def team_waves(team_channels: int) -> int:
    return team_channels // _WAVE_CHANNELS


def block_threads(team_channels: int) -> int:
    return TEAMS * team_waves(team_channels) * WAVE


@functools.cache
def _half_block_order(activate=True, convolve=True, first_widen=0, load_at=None):
    """The order of the vector instructions for half a row block: 4 rows, 8 pairs of
    values a lane. The SiLU of the half before runs with the convolution of this one,
    because exp2 and rcp take turns with the other vector instructions.

    A list schedule: *first_widen* is the first position of a conversion to f32, where
    the raw rows still come from LDS. *load_at*: where the raw rows of the next half go.
    Returns (operation, pair, detail) tuples.
    """
    latency = {"exp2": 9, "rcp": 9}
    apart = 3  # positions between two transcendental instructions
    needs = {}
    pairs = range(8)
    if activate:
        for j in pairs:
            needs["log2e", j, 0] = []
            for part in (0, 1):
                needs["exp2", j, part] = [("log2e", j, 0)]
                needs["rcp", j, part] = [("add1", j, 0)]
            needs["add1", j, 0] = [("exp2", j, part) for part in (0, 1)]
            needs["silu", j, 0] = [("rcp", j, part) for part in (0, 1)]
            needs["pack", j, 0] = [("silu", j, 0)]
        for j in (0, 4):
            needs["put", j, 0] = [("pack", j + i, 0) for i in range(4)]
    if convolve:
        for j in pairs:
            needs["widen", j, 0] = []
            last = []
            for tap in range(4):
                # Pair j of the row *tap* rows further on, of this half from tap 3 on.
                own = j + 2 * tap - 6
                row = [("widen", own, 0)] if own >= 0 else []
                needs["tap", j, tap] = last + row
                last = [("tap", j, tap)]

    def late(op):
        return latency.get(op[0], 6)

    @functools.cache
    def urgency(op):
        after = [urgency(other) for other, need in needs.items() if op in need]
        return late(op) + max(after, default=0)

    place, order, left, last_slow = {}, [], list(needs), -99
    while left:
        now = len(order)

        def ready(op):
            if not all(need in place for need in needs[op]):
                return 1 << 30
            at = max((place[need] + late(need) for need in needs[op]), default=0)
            return max(at, first_widen if op[0] == "widen" else 0)

        due = [op for op in left if ready(op) <= now]
        slow = [op for op in due if op[0] in latency]
        fast = [op for op in due if op[0] not in latency]
        if slow and (now - last_slow >= apart or not fast):
            op = max(slow, key=urgency)
        elif fast:
            op = max(fast, key=urgency)
        else:
            op = min(left, key=lambda op: (ready(op), -urgency(op)))
        if op[0] in latency:
            last_slow = now
        place[op] = now
        order.append(op)
        left.remove(op)
    if load_at is not None:
        order.insert(load_at, ("load", 0, 0))
    return tuple(order)


# The kernel arguments in their order, and the bytes of each.
_ARGUMENTS = {
    "x_ptr": 8,
    "weight_ptr": 8,
    "starts_ptr": 8,
    "out_ptr": 8,
    "slots_ptr": 8,
    "has_state_ptr": 8,
    "x_stride": 4,
    "n_seqs": 4,
    "tokens": 4,
    "tile_rows": 4,
    "groups": 4,
    "slots_stride": 4,
    "state_ptr": 8,
    "seq_stride": 8,
    "dim_stride": 4,
    "token_stride": 4,
    "pad_slot": 4,
    "job_shift": 4,
}


def _arguments_ptr():
    # FlyDSL has no pointer to the kernel arguments.
    ptr = llvm_dialect.PointerType.get(address_space=4)
    return llvm_dialect.call_intrinsic(
        ptr, "llvm.amdgcn.kernarg.segment.ptr", [], [], []
    )


def _arguments(*names):
    """Kernel arguments, read again from memory.

    The head jobs come last. The compiler would keep their arguments in scalar registers
    during all rounds, and there are not enough of them.
    """
    # The empty asm keeps LLVM from using the values that are there since the start.
    ptr = llvm_dialect.PointerType.get(address_space=4)
    base = llvm_dialect.inline_asm(ptr, [_arguments_ptr()], "", "=s,0")
    values, at = {}, 0
    for name, size in _ARGUMENTS.items():
        at = -(-at // size) * size
        if name in names:
            ir_type, fx_type = (T.i64, fx.Int64) if size == 8 else (T.i32, fx.Int32)
            addr = llvm_dialect.getelementptr(ptr, base, [], [at], T.i8, 0)
            value = llvm_dialect.load(ir_type, addr, alignment=size, invariant=True)
            values[name] = fx_type(value)
        at += size
    return [values[name] for name in names]


def _start_lds_flush(at):
    """``flush_lds_store`` with its lane addresses in a register and without the wait,
    which the barrier has anyway. That is two instead of six vector instructions a
    round. The result has to live until after the wait."""
    both = llvm_dialect.InlineAsmOp(
        res=llvm_dialect.StructType.get_literal([T.i32, T.i32]),
        operands_=[fx.as_ir_value(at)],
        asm_string=(
            "s_mov_b32 $0, exec_lo\n"
            "s_mov_b32 exec_lo, 0x1f\n"
            "ds_store_b32 $2, $2\n"
            "ds_load_b32 $1, $2\n"
            "s_mov_b32 exec_lo, $0"
        ),
        constraints="=&s,=&v,v,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
    )
    return fx.Int32(llvm_dialect.extractvalue(T.i32, both.res, [1]))


def _fill(value):
    return fx.Vector.filled((2,), value, fx.Float32)


def _in_turn(values):
    """The same i32 values. LLVM swaps the operands of an addition by their rank, and the
    sum of two NaNs has the bits of the first operand. Behind these statements the ranks
    follow the order of the values."""
    # FlyDSL has no opaque identity. The side effects give each statement its own rank.
    return [
        fx.Int32(
            llvm_dialect.InlineAsmOp(
                res=T.i32,
                operands_=[fx.as_ir_value(value)],
                asm_string="",
                constraints="=v,0",
                has_side_effects=True,
                is_align_stack=False,
            ).res
        )
        for value in values
    ]


def _silu(y):
    """y / (1 + exp(-y)) as two bf16 in an i32."""
    q = y * _fill(LOG2E)
    q = pair(exp2(-q[0]), exp2(-q[1])) + _fill(1.0)
    return pack_bf16(y * pair(rcp(q[0]), rcp(q[1])))


def _lds_pair(addr):
    vec = fx.Vector.make_type(2, fx.Int32)
    return fx.ptr_load(_lds_ptr(addr, 0, T.i32, 8), result_type=vec)


def _put_pair(addr, low, high):
    data = fx.Vector.from_elements([low, high], fx.Int32)
    fx.ptr_store(data, _lds_ptr(addr, 0, T.i32, 8))


def _store_pair(addr, low, high):
    data = fx.Vector.from_elements([low, high], fx.Int32)
    fx.ptr_store(data, _global_ptr(addr, T.i32, 8))


def _load_pair(addr):
    vec = fx.Vector.make_type(2, fx.Int32)
    return fx.ptr_load(_global_ptr(addr, T.i32, 8), result_type=vec)


def _load_i32(addr, count=1):
    ptr = _global_ptr(addr, T.i32, 4)
    if count == 1:
        return fx.Int32(fx.ptr_load(ptr))
    return fx.ptr_load(ptr, result_type=fx.Vector.make_type(count, fx.Int32))


def _no_job():
    """What ``_start_job`` returns if there is nothing to do."""
    return [fx.Int32(0)] * 2 + [fx.Int64(0)] * 2 + [nothing(2) for _ in range(9)]


def _rows_2d(lds, addr, row_bytes, rows, stride):
    """Descriptor for *rows* rows, packed in LDS and *stride* bytes apart in memory.

    The rows and the stride are run-time values, tdm_group1 takes constants.
    """
    group1 = [
        fx.Int32(0),
        fx.Int32(row_bytes << 16),
        fx.Int32(rows) << fx.Int32(16),
        fx.Int32(row_bytes << 16),
        fx.Int32(rows),
        fx.Int32(stride),
        # The distance of the second dimension, which has one entry. The data mover
        # stops for a load of one row where it is zero.
        fx.Int32(1 << 16),
        fx.Int32(0),
    ]
    group1 = fx.Vector.from_elements(group1, fx.Int32).ir_value()
    return tdm_group0(lds, addr), group1


def _raw_rows(at, row_bytes, count=4):
    """The lane's four channels of *count* rows in LDS."""
    return [_lds_pair(at + fx.Int32(i * row_bytes)) for i in range(count)]


def _half_block(
    order, taps, high_half, row_bytes, old, y_old, put_at, raw=None, next_at=None
):
    """Runs *order* for the *raw* rows of this half. *old*, *y_old*: the rows of the last
    one as f32 and their sums, whose SiLU goes to *put_at*. Returns the rows and sums of
    this half, and the raw rows at *next_at*. The barriers keep the order."""
    new, y_new, y_old, coming = [None] * 8, [None] * 8, list(y_old or []), []
    q, packed, exps, rcps = [None] * 8, [None] * 8, {}, {}
    source = None  # of the exp2 or rcp before
    for op, j, detail in order:
        side = j & 1
        last_source, source = source, q[j] if op in ("exp2", "rcp") else None
        if op == "log2e":
            q[j] = y_old[j] * _fill(LOG2E)
        elif op == "exp2":
            exps[j, detail] = exp2(-q[j][detail])
        elif op == "add1":
            q[j] = pair(exps[j, 0], exps[j, 1]) + _fill(1.0)
        elif op == "rcp":
            rcps[j, detail] = rcp(q[j][detail])
        elif op == "silu":
            y_old[j] = y_old[j] * pair(rcps[j, 0], rcps[j, 1])
        elif op == "pack":
            packed[j] = pack_bf16(y_old[j])
        elif op == "put":
            for i in (0, 1):
                to = put_at + fx.Int32((j // 2 + i) * row_bytes)
                _put_pair(to, packed[j + 2 * i], packed[j + 2 * i + 1])
        elif op == "widen":
            new[j] = widen_bf16(raw[j // 2][side], high_half)
        elif op == "load":
            coming = _raw_rows(next_at, row_bytes)
        else:
            at = j + 2 * detail
            value = old[at + 2] if at < 6 else new[at - 6]
            if detail == 0:
                y_new[j] = taps[0][side] * value
            else:
                y_new[j] = fmath.fma(taps[detail][side], value, y_new[j])
        if last_source is not None:
            # LLVM puts a v_nop between exp2 or rcp and an instruction that writes the
            # register of its source.
            hold_vgprs([last_source])
        rocdl.sched_barrier(0)
    return new, y_new, coming


def _by_entry(d):
    """24 B of a lane, [4 channels][3 entries] to [3 entries][4 channels]."""
    low, high, by16 = fx.Int32(0xFFFF), fx.Int32(-(1 << 16)), fx.Uint32(16)
    a, b, c, e, f, g = d

    def down(v):
        return fx.Int32(fx.Uint32(v) >> by16)

    def up(v):
        return v << fx.Int32(16)

    return [
        (a & low) | (b & high),
        (e & low) | (f & high),
        down(a) | up(c),
        down(e) | up(g),
        (b & low) | (c & high),
        (f & low) | (g & high),
    ]


def _by_channel(n):
    """The way back of ``_by_entry``."""
    low, high, by16 = fx.Int32(0xFFFF), fx.Int32(-(1 << 16)), fx.Uint32(16)
    out = []
    for i in (0, 1):
        a, b, c = n[i], n[2 + i], n[4 + i]
        out += [
            (a & low) | (b << fx.Int32(16)),
            (c & low) | (a & high),
            fx.Int32(fx.Uint32(b) >> by16) | (c & high),
        ]
    return out


def make_causal_conv1d_split_qkv_kernel(team_channels: int):
    """Launch function for ``PARTS * team_channels`` channels."""
    if team_channels not in (512, 1024):
        raise ValueError(f"no kernel for teams of {team_channels} channels")
    waves = team_waves(team_channels)
    loaders = waves // 2  # the waves of a team that load, the others store
    op_rows = _ROWS // loaders  # rows of a tensor operation
    first_late = loaders + loaders // 2  # from here on waves store first halves
    dim = 3 * team_channels  # channels of q, of k and of v
    row = 2 * team_channels  # bytes of a team's part of a row
    halo = _RING * _ROWS * row  # behind the ring: three rows before the tile
    team_lds = halo + 3 * row
    threads = block_threads(team_channels)
    lds_bytes = TEAMS * team_lds
    flush_bytes = get_flush_lds_size(waves * TEAMS)
    # Five lanes a wave, 256 bytes from each other.
    assert flush_bytes >= 4 * 256 + waves * TEAMS * 4
    first_half = _half_block_order(first_widen=24, load_at=62)
    first_of_tile = _half_block_order(activate=False, load_at=30)
    second_half = _half_block_order()
    silu_only = _half_block_order(convolve=False)
    name = f"causal_conv1d_split_qkv_{dim}_gfx1250"

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def causal_conv1d_split_qkv(
        x_ptr: fx.Int64,
        weight_ptr: fx.Int64,
        starts_ptr: fx.Int64,
        out_ptr: fx.Int64,
        slots_ptr: fx.Int64,
        has_state_ptr: fx.Int64,
        x_stride: fx.Int32,
        n_seqs: fx.Int32,
        tokens: fx.Int32,
        tile_rows: fx.Int32,
        groups: fx.Int32,
        slots_stride: fx.Int32,
        state_ptr: fx.Int64,
        seq_stride: fx.Int64,
        dim_stride: fx.Int32,
        token_stride: fx.Int32,
        pad_slot: fx.Int32,
        job_shift: fx.Int32,
    ):
        prefetch_kernel_code(waves)
        lds = fx.SharedAllocator().allocate(lds_bytes + flush_bytes)
        lds = fx.Int32(fx.ptrtoint(lds.peek().ptr))
        zero, one = fx.Int32(0), fx.Int32(1)
        lane = fx.Int32(fx.thread_idx.x) & fx.Int32(31)
        block_wave = fx.Int32(rocdl.wave_id())
        team = fx.Int32(fx.Uint32(block_wave) // fx.Uint32(waves))
        wave = block_wave & fx.Int32(waves - 1)
        flush_at = lds + fx.Int32(lds_bytes) + block_wave * fx.Int32(4)
        flush_at = pin_i32(flush_at + lane * fx.Int32(256))

        # The three teams have the same tile.
        part = fx.Int32(fx.block_idx.x) * fx.Int32(TEAMS) + team
        tile = fx.Int32(fx.Uint32(part) // fx.Uint32(PARTS))
        part = part - tile * fx.Int32(PARTS)
        first_row = tile * tile_rows
        rows = fx.max(fx.min(tile_rows, tokens - first_row), zero)
        blocks = (rows + fx.Int32(_ROWS - 1)) >> fx.Int32(3)
        team_channel = part * fx.Int32(team_channels)
        channel = team_channel + wave * fx.Int32(_WAVE_CHANNELS)
        qkv = fx.Int32(fx.Uint32(part) // fx.Uint32(3))
        last_is_full = rows > (blocks - one) * fx.Int32(_ROWS) + fx.Int32(4)
        ring = lds + team * fx.Int32(team_lds)
        lane_at = wave * fx.Int32(2 * _WAVE_CHANNELS) + lane * fx.Int32(8)
        does_load = wave < fx.Int32(loaders)

        stride = x_stride * fx.Int32(2)
        x_at = (
            x_ptr
            + fx.Int64(first_row) * fx.Int64(stride)
            + fx.Int64(part * fx.Int32(row))
        )

        def _own_load(at, place):
            """The own rows of a row block, from row *at* of the tile on: how many, and
            where the first goes in LDS."""
            to = place * fx.Int32(_ROWS) + wave * fx.Int32(op_rows)
            return fx.min(rows - at, fx.Int32(op_rows)), ring + to * fx.Int32(row)

        def _load_rows(place, at, addr):
            if does_load:
                count, to = _own_load(at, place)
                if count > zero:
                    tensor_load(*_rows_2d(to, addr, row, count, stride))

        def _head_values(seq, starts, slots, has_state, slots_stride):
            """Start, end, slot and state flag of a sequence, in vector registers until
            the job starts, so that nothing waits for them."""
            seq = fx.Int64(pin_i32(seq))
            # Both ends in one value: a copy of one of them would wait for the load.
            ends = _load_i32(starts + seq * fx.Int64(4), 2).bitcast(fx.Int64)[0]
            slot = _load_i32(slots + seq * fx.Int64(slots_stride) * fx.Int64(4))
            flag = fx.ptr_load(_global_ptr(has_state + seq, T.i8, 1))
            return [ends, slot, fx.Int32(fx.Uint8(flag))]

        def _start_job(values, given):
            """Starts the loads of a head job, the lane's four channels of nine rows: the
            old state, the first and the last three rows of the sequence. Returns the
            length of the sequence, 0 if there is nothing to do, the distance of the
            state's rows, the addresses of the results and of the state, and the rows.
            All of that stays in vector registers during the rounds. Behind the rounds
            the loads would wait for the stores of all tiles."""
            (
                x_from,
                per_row,
                outs,
                per_part,
                states,
                per_seq,
                per_channel,
                per_token,
                pad,
            ) = given
            ends, slot, flag = values
            start = wave_uniform_i32(fx.Int32(ends))
            length = wave_uniform_i32(fx.Int32(ends >> fx.Int64(32))) - start
            slot, flag = wave_uniform_i32(slot), wave_uniform_i32(flag)
            length = (slot != pad).select(fx.max(length, zero), zero)
            job = _no_job()
            if length > zero:
                per_row = per_row * fx.Int32(2)
                lane_8 = lane * fx.Int32(8)
                rows_at = (
                    x_from
                    + fx.Int64(start) * fx.Int64(per_row)
                    + fx.Int64(channel * fx.Int32(2))
                )
                state_at = (
                    states
                    + fx.Int64(2) * fx.Int64(slot) * per_seq
                    + fx.Int64(channel * per_channel * fx.Int32(2))
                    + fx.Int64(fx.Uint32(lane_8 * per_channel))
                )
                # By rows or by channels.
                apart = (per_channel == one).select(
                    per_token * fx.Int32(2), fx.Int32(8)
                )
                old = [fx.Vector.filled((2,), 0, fx.Int32)] * 3
                if flag != zero:
                    old = [
                        _load_pair(state_at + fx.Int64(apart * fx.Int32(i)))
                        for i in range(3)
                    ]
                # Of shorter sequences a row twice, which nobody reads.
                first = [fx.min(fx.Int32(i), length - one) for i in range(3)]
                last = [fx.max(length - fx.Int32(3 - i), zero) for i in range(3)]
                found = [
                    _load_pair(
                        rows_at
                        + fx.Int64(row_at) * fx.Int64(per_row)
                        + fx.Int64(fx.Uint32(lane_8))
                    )
                    for row_at in first + last
                ]
                out_at = (
                    outs
                    + fx.Int64(qkv * fx.Int32(2 * dim)) * fx.Int64(per_part)
                    + fx.Int64(start) * fx.Int64(2 * dim)
                    + fx.Int64((channel - qkv * fx.Int32(dim)) * fx.Int32(2))
                    + fx.Int64(fx.Uint32(lane_8))
                )
                job = [pin_i32(length), pin_i32(apart), out_at, state_at, *old, *found]
            return job

        load_row = wave * fx.Int32(op_rows)
        load_addr = x_at + fx.Int64(load_row) * fx.Int64(stride)
        block_step = fx.Int64(stride) * fx.Int64(_ROWS)
        _load_rows(zero, load_row, load_addr)
        load_row = load_row + fx.Int32(_ROWS)
        load_addr = load_addr + block_step
        if (first_row != zero) & (rows > zero) & (wave == zero):
            before = x_at - fx.Int64(stride) * fx.Int64(3)
            tensor_load(*_rows_2d(ring + fx.Int32(halo), before, row, 3, stride))

        # Each tile takes one sequence, with the same channels, from *job_shift* on. The
        # loads of a head job wait for these values.
        tiles = fx.Int32(fx.Uint32(groups) // fx.Uint32(PARTS // TEAMS))
        seq = tile + job_shift
        seq = seq - (seq >= tiles).select(tiles, zero)
        seq = (tile < tiles).select(seq, n_seqs)
        values = [fx.Int64(0), zero, zero]
        if seq < n_seqs:
            values = _head_values(
                seq, starts_ptr, slots_ptr, has_state_ptr, slots_stride
            )

        # The taps of the four channels of the lane.
        weight_at = weight_ptr + fx.Int64(channel) * fx.Int64(8)
        weight_at = weight_at + fx.Int64(fx.Uint32(lane * fx.Int32(32)))
        raw_taps = [
            fx.ptr_load(
                _global_ptr(weight_at + fx.Int64(16 * half), T.i32, 16),
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
            for half in (0, 1)
        ]

        # LLVM moves these loads behind the loop below otherwise, and then they wait for
        # the loads of the loop.
        memory_order()

        # Rows that this tile must not write, a bit per row, 32 a lane: the rows behind
        # the tile and the first three of a sequence, which its head job writes.
        lane_row = (lane & fx.Int32(7)) * fx.Int32(32)
        behind = rows - lane_row
        skip = (behind < fx.Int32(32)).select(fx.Int32(-1) << behind, zero)
        skip = (behind <= zero).select(fx.Int32(-1), skip)

        def _begins(at):
            """The first rows of 128 sequences from number *at* on, four a lane."""
            numbers = [at + fx.Int32(i * WAVE) + lane for i in range(4)]
            # The entry behind the last sequence is there, so no lane needs a branch.
            entries = [fx.Uint32(fx.min(n, n_seqs) * fx.Int32(4)) for n in numbers]
            return [_load_i32(starts_ptr + fx.Int64(entry)) for entry in entries]

        begins = _begins(zero)
        # The next row blocks go out when the first values are there. Earlier, they would
        # come between the first row blocks of other tiles.
        rocdl.s_wait_loadcnt(0)
        for place in range_constexpr(1, _AHEAD - 1):
            _load_rows(fx.Int32(place), load_row, load_addr)
            load_row = load_row + fx.Int32(_ROWS)
            load_addr = load_addr + block_step
        for base in range(zero, n_seqs, fx.Int32(4 * WAVE)):
            for i in range_constexpr(4):
                begin = begins[i] - first_row
                hit = base + fx.Int32(i * WAVE) + lane < n_seqs
                hit = hit & (begin > fx.Int32(-3)) & (begin < rows)
                hits = fx.Int32(rocdl.ballot(T.i32, hit))
                while hits != zero:
                    begin_row = rocdl.readlane(T.i32, begin, fmath.cttz(hits))
                    by = fx.Int32(begin_row) - lane_row + fx.Int32(3)
                    inside = (by > zero) & (by < fx.Int32(35))
                    three = fx.Uint64(7) << fx.Uint64(fx.Uint32(by & fx.Int32(63)))
                    three = fx.Int32(fx.Uint32(three >> fx.Uint64(3)))
                    skip = skip | inside.select(three, zero)
                    hits = hits & (hits - one)
            if base + fx.Int32(4 * WAVE) < n_seqs:
                begins = _begins(base + fx.Int32(4 * WAVE))
                memory_order()  # LLVM would put each load in front of its use
        job = _no_job()
        # All loads up to here are done, so nothing waits for those of the head job before
        # its end.
        rocdl.s_wait_loadcnt(0)
        if seq < n_seqs:
            given = x_ptr, x_stride, out_ptr, tokens, state_ptr
            given = *given, seq_stride, dim_stride, token_stride, pad_slot
            job = _start_job(values, given)

        high_half = opaque_sgpr_i32(fx.Int32(-(1 << 16)))
        taps = []  # [tap][half of the lane], a pair of channels each
        for word in (0, 1):
            pairs = [
                [
                    (raw[word] << fx.Int32(16), raw[word + 2] << fx.Int32(16)),
                    (raw[word] & high_half, raw[word + 2] & high_half),
                ]
                for raw in raw_taps
            ]
            for tap in (0, 1):
                taps.append(
                    [
                        pair(*[v.bitcast(fx.Float32) for v in half[tap]])
                        for half in pairs
                    ]
                )

        def _wait_tensors(still_open):
            """Waits until at most *still_open* tensor operations of this wave are."""
            if still_open == one:
                tdm_wait(1)
            elif still_open == fx.Int32(2):
                tdm_wait(2)
            elif still_open == zero:
                tdm_wait(0)
            else:
                tdm_wait(3)

        def _later_loads(b):
            """Loads of this wave for the row blocks behind *b* that have started."""
            started = zero
            for ahead in range_constexpr(1, _AHEAD - 1):
                at = (b + fx.Int32(ahead)) * fx.Int32(_ROWS) + wave * fx.Int32(op_rows)
                started = started + (at < rows).select(one, zero)
            return started

        # Waves that store: the next own rows, their address and place. Waves below
        # first_late have the second half of the row block two rounds back, the others
        # the first half of the last one.
        store_row = wave * fx.Int32(op_rows) - fx.Int32(12)
        store_addr = out_ptr + fx.Int64(2) * (
            fx.Int64(qkv) * fx.Int64(tokens) * fx.Int64(dim)
            + fx.Int64(first_row + store_row) * fx.Int64(dim)
            + fx.Int64(team_channel - qkv * fx.Int32(dim))
        )
        store_place = wave * fx.Int32(op_rows) + (wave < fx.Int32(first_late)).select(
            fx.Int32((_RING - 1) * _ROWS - 4), fx.Int32(-12)
        )
        sent = zero  # a bit per round, newest first: this wave has started a store
        out_row = 2 * dim

        def _own_store(at, addr, place):
            """The own rows of a half block that this tile writes: how many, and where
            the first is in LDS and in memory."""
            every = fx.Int32((1 << op_rows) - 1)
            word = fx.Int32(rocdl.readlane(T.i32, skip, at >> fx.Int32(5)))
            left = fx.Int32(fx.Uint32(word) >> fx.Uint32(at & fx.Int32(31)))
            left = (left & every) ^ every
            left = (fx.Uint32(at) < fx.Uint32(rows)).select(left, zero)
            # Neighbours: a gap between them has at least three rows.
            first = fmath.cttz(left | fx.Int32(1 << op_rows))
            to = ring + (place + first) * fx.Int32(row)
            return fmath.ctpop(left), to, addr + fx.Int64(first * fx.Int32(out_row))

        def _next_store(at, addr, place):
            """The same of the next row block."""
            place = place + fx.Int32(_ROWS)
            around = fx.Int32(_RING * _ROWS)
            place = place - (place >= around).select(around, zero)
            return at + fx.Int32(_ROWS), addr + fx.Int64(_ROWS * out_row), place

        fixed = (taps, high_half, row)
        # Round b: row block b becomes results. Those of the first half of block b - 1 and
        # of the second half of b - 2 go to memory, and row block b + _AHEAD - 1 comes into
        # the place of b + _AHEAD - 1 - _RING. Round 0 has nothing to store and reads the
        # three rows before the tile.
        old = y_old = [_fill(0.0)] * 8  # the rows of the last half block and their sums
        put_at = ring + lane_at
        if rows > zero:
            if does_load:
                _wait_tensors(_later_loads(zero))
            lds_barrier()
            _load_rows(fx.Int32(_AHEAD - 1), load_row, load_addr)
            before = _raw_rows(pin_i32(ring + lane_at + fx.Int32(halo)), row, 3)
            old = old[:2] + [
                widen_bf16(v[side], high_half) for v in before for side in (0, 1)
            ]
            at = ring + lane_at
            put_at = at + fx.Int32(4 * row)
            new, y_new, raw = _half_block(
                first_of_tile, *fixed, old, None, None, _raw_rows(at, row), put_at
            )
            if rows > fx.Int32(4):
                old, y_old, _ = _half_block(second_half, *fixed, new, y_new, at, raw)
            else:
                _half_block(silu_only, *fixed, new, y_new, at)
        load_row = load_row + fx.Int32(_ROWS)
        load_addr = load_addr + block_step
        place, load_place = one, fx.Int32(_AHEAD)

        for b in range(one, blocks):
            # The results of the last round have to be in LDS before a tensor store reads
            # them.
            flushed = _start_lds_flush(flush_at)
            # What this wave starts behind the barrier, and how many of its tensor
            # operations may stay open: those that came later. The own loads of row block
            # b are done, or the own stores of the block whose place is loaded next.
            still_open = count = to = later = zero
            addr = fx.Int64(0)
            if does_load:
                still_open = _later_loads(b)
                count, to = _own_load(load_row, load_place)
                addr = load_addr
                load_row = load_row + fx.Int32(_ROWS)
                load_addr = load_addr + block_step
            else:
                newest = (wave < fx.Int32(first_late)).select(
                    fx.Int32((1 << (_RING - _AHEAD - 2)) - 1),
                    fx.Int32((1 << (_RING - _AHEAD - 1)) - 1),
                )
                still_open = fmath.ctpop(sent & newest)
                count, to, addr = _own_store(store_row, store_addr, store_place)
                sent = (sent << one) | (count > zero).select(one, zero)
                store_row, store_addr, store_place = _next_store(
                    store_row, store_addr, store_place
                )
                # The next round needs the loads soon, so they go first.
                later = (b < blocks - fx.Int32(_AHEAD - 1)).select(count, zero)
                count = count - later
            _wait_tensors(still_open)
            lds_barrier()
            hold_vgprs([flushed])
            if count > zero:
                if does_load:
                    tensor_load(*_rows_2d(to, addr, row, count, stride))
                else:
                    tensor_store(*_rows_2d(to, addr, row, count, out_row))
            load_place = (load_place == fx.Int32(_RING - 1)).select(
                zero, load_place + one
            )
            at = ring + lane_at + place * fx.Int32(_ROWS * row)
            middle = at + fx.Int32(4 * row)
            new, y_new, raw = _half_block(
                first_half, *fixed, old, y_old, put_at, _raw_rows(at, row), middle
            )
            if later > zero:
                tensor_store(*_rows_2d(to, addr, row, later, out_row))
            if b * fx.Int32(_ROWS) + fx.Int32(4) < rows:
                old, y_old, _ = _half_block(second_half, *fixed, new, y_new, at, raw)
            else:
                _half_block(silu_only, *fixed, new, y_new, at)
            put_at = middle
            place = (place == fx.Int32(_RING - 1)).select(zero, place + one)
        # Compared again: a flag from before the rounds would hold a scalar register.
        stores = opaque_sgpr_i32(wave) >= fx.Int32(loaders)
        if opaque_sgpr_i32(rows) > zero:
            # Nothing comes into the ring any more, so no wave waits for its tensor
            # operations. The stores go out before the last SiLU, all blocks store here.
            for last in range_constexpr(2):
                if const_expr(last == 0) or last_is_full:
                    if const_expr(last == 1):
                        _half_block(silu_only, *fixed, old, y_old, put_at)
                    flushed = _start_lds_flush(flush_at)
                    lds_barrier()
                    hold_vgprs([flushed])
                    if stores:
                        count, to, addr = _own_store(store_row, store_addr, store_place)
                        if count > zero:
                            tensor_store(*_rows_2d(to, addr, row, count, out_row))
                store_row, store_addr, store_place = _next_store(
                    store_row, store_addr, store_place
                )

        def _finish_job(job):
            """The new state of a sequence and its first three results."""
            length, apart, out_at, state_at, *found = job
            length, apart = wave_uniform_i32(length), wave_uniform_i32(apart)
            by_token = apart != fx.Int32(8)
            words = [row[side] for row in found for side in (0, 1)]
            old = [
                by_token.select(a, b) for a, b in zip(words[:6], _by_entry(words[:6]))
            ]
            raw = old + words[6:12]  # six rows, a pair of i32 each
            # The last three rows of the old state and the sequence. They go out first,
            # because nothing has touched the memory of a new state before.
            new = [
                (length >= fx.Int32(3)).select(
                    whole, (length == fx.Int32(2)).select(after_two, after_one)
                )
                for whole, after_two, after_one in zip(words[12:], raw[4:10], raw[2:8])
            ]
            moved = [by_token.select(a, b) for a, b in zip(new, _by_channel(new))]
            for i in range_constexpr(3):
                _store_pair(
                    state_at + fx.Int64(apart * fx.Int32(i)), *moved[2 * i : 2 * i + 2]
                )
            wide = [widen_bf16(v, high_half) for v in _in_turn(raw)]
            results = []
            for i in range_constexpr(3):
                for side in range_constexpr(2):
                    y = taps[0][side] * wide[2 * i + side]
                    for tap in range_constexpr(1, 4):
                        y = y + taps[tap][side] * wide[2 * (i + tap) + side]
                    results.append(_silu(y))
            for i in range_constexpr(3):
                if length > fx.Int32(i):
                    _store_pair(
                        out_at + fx.Int64(i * out_row), *results[2 * i : 2 * i + 2]
                    )

        # The head job of this tile or of a block without a tile, and more where there
        # are more sequences than tiles.
        while seq < n_seqs:
            seq = seq + tiles
            values = [fx.Int64(0), zero, zero]
            if seq < n_seqs:  # its values come while this job computes
                sources = "starts_ptr", "slots_ptr", "has_state_ptr", "slots_stride"
                values = _head_values(seq, *_arguments(*sources))
            if wave_uniform_i32(job[0]) > zero:
                _finish_job(job)
            job = _no_job()
            if seq < n_seqs:
                names = "x_ptr", "x_stride", "out_ptr", "tokens", "state_ptr"
                names = *names, "seq_stride", "dim_stride", "token_stride", "pad_slot"
                job = _start_job(values, _arguments(*names))
        tdm_wait(0)

    @flyc.jit
    def launch_causal_conv1d_split_qkv(
        x_ptr: fx.Int64,
        weight_ptr: fx.Int64,
        starts_ptr: fx.Int64,
        out_ptr: fx.Int64,
        slots_ptr: fx.Int64,
        has_state_ptr: fx.Int64,
        x_stride: fx.Int32,
        n_seqs: fx.Int32,
        tokens: fx.Int32,
        tile_rows: fx.Int32,
        groups: fx.Int32,
        slots_stride: fx.Int32,
        state_ptr: fx.Int64,
        seq_stride: fx.Int64,
        dim_stride: fx.Int32,
        token_stride: fx.Int32,
        pad_slot: fx.Int32,
        job_shift: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        causal_conv1d_split_qkv(
            x_ptr,
            weight_ptr,
            starts_ptr,
            out_ptr,
            slots_ptr,
            has_state_ptr,
            x_stride,
            n_seqs,
            tokens,
            tile_rows,
            groups,
            slots_stride,
            state_ptr,
            seq_stride,
            dim_stride,
            token_stride,
            pad_slot,
            job_shift,
        ).launch(grid=(groups, 1, 1), block=(threads, 1, 1), stream=stream)

    launch_causal_conv1d_split_qkv.func.__name__ = f"launch_{name}"
    launch_causal_conv1d_split_qkv.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        # All waves of a team or of the block take the same way at every branch. LLVM
        # would replace these branches by flags otherwise.
        "structurizecfg-skip-uniform-regions": True,
    }
    return launch_causal_conv1d_split_qkv
