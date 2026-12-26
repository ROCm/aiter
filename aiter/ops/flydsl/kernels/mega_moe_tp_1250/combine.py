# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""In-grid FC2 stripe consumers, one-shot TP exchange and row epilogue."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.utility.mx_types import MxDtypeInt
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Constexpr, T
from flydsl.expr.typing import Vector as Vec

from ..buffer_ops import buffer_load, buffer_store, create_buffer_resource_from_addr
from ..quant_utils import emit_cvt_scalef32_pk8_fp8_f32, emit_mx_e8m0_scale
from . import schedule as s
from .device import AGENT, MONO, SYSTEM, clock, wait_ready, wide

SYS_CACHE = 3 << 3  # gfx1250 SCOPE_SYS
PACK = 8  # BF16 values per 128-bit transfer
PLANE = s.WAVE * PACK
PACKS = s.HIDDEN // (s.THREADS * PACK)


def _bf16x8(ptr):
    return Vec(fx.generic_load(ptr, count=4)).bitcast(fx.BFloat16).to(fx.Float32)


def _partial(rsrc, row_ids, gates, shared, token, col):
    # OOB masking on a bounded resource avoids reading a not-yet-written
    # row zero for a dropped route, including when every route was dropped.
    values = [
        Vec(buffer_load(rsrc, row * (s.HIDDEN // 2) + col, dtype=T.i32, mask=row >= 0))
        .bitcast(fx.BFloat16)
        .to(fx.Float32)
        for row in row_ids
    ]
    dense = _bf16x8(shared + token * (s.HIDDEN // 2) + col)
    acc = []
    for i in range_constexpr(PACK):
        total = fx.Float32(0)
        for k in range_constexpr(s.TOPK):
            total = total + values[k][i] * gates[k]
        acc.append(total.to(fx.BFloat16).to(fx.Float32) * fx.Float32(2))
    scaled = Vec.from_elements(acc, fx.Float32).to(fx.BFloat16).to(fx.Float32)
    return (scaled + dense).to(fx.BFloat16).bitcast(fx.Int32)


@flyc.jit
def send(
    token,
    stripe,
    tid,
    lane,
    bank,
    error,
    rows,
    weights,
    routed,
    shared,
    peers,
    rank,
    parity,
    epoch,
    tp: Constexpr[int],
    width: Constexpr[int],
    routed_columns: Constexpr[int],
    shared_columns: Constexpr[int],
):
    """One wave per (token, stripe). No sender waits for a receiver."""
    if lane == 0:
        wait_ready(bank + s.ROW_READY + token, fx.Int32(1), error, 4)
    gpu.barrier()
    row = fx.Int32(-1)
    weight = fx.Float32(0)
    if lane < s.TOPK:
        idx = token * s.TOPK + lane
        rid = fx.Int32(fx.generic_load(rows + idx))
        if (rid >= 0) & (rid < s.ROWS):
            row = rid
            weight = fx.Float32(
                fx.generic_load(fx.recast_iter(fx.Float32, weights) + idx)
            )
            wait_ready(
                bank + s.down_counter(rid // s.M, stripe),
                fx.Int32(routed_columns),
                error,
                8,
            )
    if lane == s.TOPK:
        mt = s.ROUTED_TILES + token // s.SHARED_M
        wait_ready(
            bank + s.down_counter(mt, stripe), fx.Int32(shared_columns), error, 8
        )
    gpu.barrier()
    row_ids = [fx.Int32(rocdl.readlane(T.i32, row, k)) for k in range_constexpr(s.TOPK)]
    gates = [
        fx.Int32(rocdl.readlane(T.i32, weight.bitcast(fx.Int32), k)).bitcast(fx.Float32)
        for k in range_constexpr(s.TOPK)
    ]
    src = create_buffer_resource_from_addr(
        fx.ptrtoint(routed), num_records_bytes=s.ROWS * s.HIDDEN * 2
    )
    targets = [
        create_buffer_resource_from_addr(
            fx.ptrtoint(peers[p]), num_records_bytes=s.inbox_words(tp) * 4
        )
        for p in range_constexpr(tp)
    ]
    base = s.inbox_row(tp, parity, rank, token)
    for j in range_constexpr(width // PLANE):
        col = stripe * (width // 2) + j * (PLANE // 2) + lane * (PACK // 2)
        packet = _partial(src, row_ids, gates, shared, token, col)
        for p in range_constexpr(tp):
            buffer_store(packet, targets[p], base + col, cache_modifier=SYS_CACHE)

    # A CTA always owns four consecutive tokens of the same stripe. Drain
    # all their writes and publish one tag per destination in one wave.
    rocdl.s_wait_storecnt(0)
    gpu.barrier()
    if tid < tp:
        tag = s.inbox_tag(tp, parity, token, rank, stripe)
        addr = fx.Int64(fx.ptrtoint(peers[0]))
        for p in range_constexpr(1, tp):
            addr = (tid == p).select(fx.Int64(fx.ptrtoint(peers[p])), addr)
        ty = fx.PointerType.get(fx.Int64.ir_type, fx.AddressSpace.Global, 8)
        dest = fx.inttoptr(ty, addr + fx.Int64(tag) * 4)
        fx.generic_store(
            dest, epoch, memory_order=fx.AtomicOrdering.Release, syncscope=SYSTEM
        )


@flyc.jit
def _wait_peer(ptr, epoch, error):
    current = fx.Int64(
        fx.generic_load(ptr, memory_order=MONO, syncscope=SYSTEM, volatile=True)
    )
    if current != epoch:
        start = clock()
        polls = fx.Int32(0)
        alive = fx.Boolean(True)
        while (current != epoch) & alive:
            rocdl.s_sleep(1)
            current = fx.Int64(
                fx.generic_load(ptr, memory_order=MONO, syncscope=SYSTEM, volatile=True)
            )
            polls = polls + 1
            if (polls & 1023) == 0:
                alive = (clock() - start) < fx.Int64(2_000_000_000)
        if current != epoch:
            fx.atomic_or(error, fx.Int32(16), syncscope=AGENT)
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope=SYSTEM)


def _column(wave, lane, j):
    # Each wave folds two consecutive 768-element slabs, three planes each.
    return (wave * PACKS + j) * PLANE + lane * PACK


def _wave_sum(value, wide_row):
    for d in ((16, 8, 4, 2, 1) if wide_row else (1, 2, 4, 8, 16)):
        value = value + value.shuffle_xor(d, s.WAVE)
    return value


def _inverse(lds, wide_row):
    # The 256-row case reduces 24 virtual waves in order; smaller steps
    # reduce eight 768-value slabs in a balanced tree.
    if wide_row:
        total = fx.Float32(fx.ptr_load(lds))
        for i in range_constexpr(1, s.HIDDEN // PLANE):
            total = total + fx.Float32(fx.ptr_load(lds + i))
        return fx.math.rsqrt(total / fx.Float32(s.HIDDEN) + fx.Float32(1e-6))
    parts = [fx.Float32(fx.ptr_load(lds + i)) for i in range_constexpr(8)]
    while len(parts) > 1:
        parts = [a + b for a, b in zip(parts[::2], parts[1::2])]
    mean = parts[0] * fx.Float32(rocdl.rcp(T.f32, fx.Float32(s.HIDDEN)))
    return fx.math.rsqrt((mean.to(fx.Float64) + fx.Float64(1e-6)).to(fx.Float32))


def _normalize(z, w, inv, wide_row):
    vals = []
    for j in range_constexpr(PACK):
        gain = fx.Float32(1) + w[j]
        v = z[j] * (inv * gain) if wide_row else (z[j] * inv) * gain
        vals.append(v.to(fx.BFloat16).to(fx.Float32))
    # Four adjacent lanes share exactly one 32-element E8M0 block.
    maximum = fx.Float32(0 if wide_row else 1e-10)
    for v in vals:
        maximum = fx.maxnumf(maximum, abs(v))
    for d in (1, 2):
        maximum = fx.maxnumf(maximum, maximum.shuffle_xor(d, s.WAVE))
    exponent = fx.Int32(emit_mx_e8m0_scale(maximum, dtype=MxDtypeInt.FP8_E4M3))
    scale = (fx.max(exponent, fx.Int32(1)) << 23).bitcast(fx.Float32)
    packed = emit_cvt_scalef32_pk8_fp8_f32(
        Vec.from_elements(vals, fx.Float32).ir_value(),
        scale.ir_value(),
        v2i32_ty=T.vec(2, T.i32),
        rocdl=rocdl,
    )
    return Vec(packed), fx.Int8(exponent)


@flyc.jit
def receive(
    token,
    tid,
    wave,
    lane,
    lds,
    inbox,
    parity,
    epoch,
    error,
    residual,
    norm,
    output,
    q,
    scales,
    tp: Constexpr[int],
    stripes: Constexpr[int],
    full: Constexpr[bool],
    wide_row: Constexpr[bool],
):
    """One resident CTA per token; the inbox is local to this GPU."""
    if tid < tp * stripes:
        tag = s.inbox_tag(tp, parity, token, tid // stripes, tid % stripes)
        _wait_peer(wide(inbox + tag), epoch, error)
    gpu.barrier()
    data = create_buffer_resource_from_addr(
        fx.ptrtoint(inbox), num_records_bytes=s.inbox_words(tp) * 4
    )
    values = []
    for j in range_constexpr(PACKS):
        col = _column(wave, lane, j)
        off = (token * s.HIDDEN + col) // 2
        parts = [
            Vec(
                buffer_load(
                    data,
                    s.inbox_row(tp, parity, p, token) + col // 2,
                    dtype=T.i32,
                    cache_modifier=SYS_CACHE,
                )
            )
            .bitcast(fx.BFloat16)
            .to(fx.Float32)
            for p in range_constexpr(tp)
        ]
        total = parts[0]
        for p in range_constexpr(1, tp):
            total = total + parts[p]
        reduced = total.to(fx.BFloat16)
        if const_expr(full):
            z = reduced.to(fx.Float32) + _bf16x8(residual + off)
            values.append(z)
            fx.generic_store(output + off, z.to(fx.BFloat16).bitcast(fx.Int32))
        else:
            fx.generic_store(output + off, reduced.bitcast(fx.Int32))

    if const_expr(full):
        scratch = fx.recast_iter(fx.Float32, lds)
        planes = 1 if wide_row else 3
        for slab in range_constexpr(PACKS // planes):
            ss = fx.Float32(0)
            for j in range_constexpr(planes):
                v = values[slab * planes + j]
                for k in range_constexpr(PACK):
                    ss = ss + v[k] * v[k]
            total_ss = _wave_sum(ss, wide_row)
            if lane == 0:
                fx.ptr_store(total_ss, scratch + wave * (PACKS // planes) + slab)
        gpu.barrier()
        inv = _inverse(scratch, wide_row)
        for j in range_constexpr(PACKS):
            col = _column(wave, lane, j)
            idx = token * s.HIDDEN + col
            packed, code = _normalize(
                values[j], _bf16x8(norm + col // 2), inv, wide_row
            )
            fx.generic_store(q + idx // 4, packed)
            if (lane & 3) == 0:
                fx.generic_store(fx.recast_iter(fx.Int8, scales) + idx // 32, code)
