# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""slots' in-kernel router: MiniMax-M3.1's BF16 router GEMM and biased sigmoid
top-k ahead of the dispatch, in the CTAs that then send the rows.

The arithmetic is moe_router_topk_gfx1250's (one chain a wave): each 16-token
tile is 8 K splits x 8 groups of 16 experts, one a wave, spread over the CTAs
before the shared experts' (partials). CTA ``t`` quantizes token ``t``'s row,
waits for the token's 8 x 128 partial sums and selects its experts; its wave
``k`` goes on to send route ``(t, k)`` (dispatch_slots.produce) without reading
it back. The other CTAs do not wait: they start on the shared experts and the W1
prefetch.
"""

from __future__ import annotations

import flydsl.expr as fx
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.rocdl import ballot, readlane
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from aiter.ops.flydsl.kernels.moe_router_topk_gfx1250 import (
    EXPERTS,
    TILE,
    WMMA_K,
    _rmem_vec,
    select_topk,
)
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load, ptr_buf_tensor

from ..config import _WAVE_SIZE as WAVE
from ..s1f_stage1 import SCOPE_DEV
from .protocol import device_fn

SPLIT_K = 8
UNITS = SPLIT_K * (EXPERTS // TILE)  # partial sums (waves) a token tile has
#: CTAs the partial sums are spread over, those before the shared experts'.
SPREAD = 256
SUMS = SPLIT_K * TILE * EXPERTS  # fp32 a token tile's partial sums take


#: Most local tokens of a step, one CTA each (moe_front_gfx1250's bound is 120).
MAX_TOKENS = 128
#: i32 words of the scratch, all SENT between launches.
ROUTER_WORDS = MAX_TOKENS // TILE * SUMS
#: Marks a partial sum not there yet: a NaN no BF16 WMMA returns.
SENT = -1


def _ws(kc):
    # Sized resources: a masked store sends its idle lanes to offset 0x7FFFFFFF.
    return create_buffer_resource_from_addr(
        kc.addr_route, num_records_bytes=ROUTER_WORDS * 4
    )


def _partial(kc, x, w, tile, unit):
    """This wave's WMMA chain: (16 tokens) x (16 experts) over K / 8."""
    H, lane, tok = kc.H, kc.lane, kc.tok
    chunk = H // SPLIT_K
    steps = chunk // WMMA_K
    split, group = unit >> fx.Int32(3), unit & fx.Int32(7)
    lane16, half = lane & fx.Int32(TILE - 1), lane >> fx.Int32(4)
    row = tile * fx.Int32(TILE) + lane16
    row = fx.Int32((row < tok).select(row, tok - fx.Int32(1)))
    kbase = split * fx.Int32(chunk) + half * fx.Int32(8)
    x_dw = (row * fx.Int32(H) + kbase) >> fx.Int32(1)
    w_dw = ((group * fx.Int32(TILE) + lane16) * fx.Int32(H) + kbase) >> fx.Int32(1)

    def frag(rsrc, base, j):
        lo = buf_copy_load(rsrc, base + fx.Int32(j * 16), fx.Int32, 4)
        hi = buf_copy_load(rsrc, base + fx.Int32(j * 16 + 8), fx.Int32, 4)
        return lo.shuffle(hi, list(range(8))).bitcast(fx.BFloat16)

    def step(j):
        return frag(w, w_dw, j), frag(x, x_dw, j)

    wmma = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
    acc = fx.full(8, 0.0, fx.Float32)
    pending = [step(j) for j in range(steps)]
    for j in range(steps):
        rocdl.sched_barrier(0)
        wf, xf = pending[j]
        acc_t = _rmem_vec(acc, 8, fx.Float32)
        fx.gemm(
            wmma,
            acc_t,
            _rmem_vec(wf, 16, fx.BFloat16),
            _rmem_vec(xf, 16, fx.BFloat16),
            acc_t,
        )
        acc = acc_t.load()
        pending[j] = None
        rocdl.sched_barrier(0)
    # acc[i]: expert group * 16 + half * 8 + i of token row tile * 16 + lane16.
    off = (split * fx.Int32(TILE) + lane16) * fx.Int32(EXPERTS)
    off = off + group * fx.Int32(TILE) + half * fx.Int32(8)
    return fx.Vector(acc), off


@device_fn
def partials(kc):
    """This wave's partial sum, if it has one: one wave each of SPREAD CTAs, then
    a second one. Lanes read 16 B of 16 rows at a time, so a CU's cache lookups,
    not the memory, bound a CTA that runs four."""
    bid, lane, wave, tok = kc.bid, kc.lane, kc.wave, kc.tok
    ws = _ws(kc)
    first = max(0, kc.G - kc.SH_NCTA - SPREAD)
    n = (bid - fx.Int32(first)) + wave * fx.Int32(SPREAD)
    mine = (bid >= fx.Int32(first)) & (bid < fx.Int32(first + SPREAD))
    tile = n // fx.Int32(UNITS)
    if mine & (tile < ((tok + fx.Int32(TILE - 1)) >> fx.Int32(4))):
        sums = tile * fx.Int32(SUMS)
        unit = n & fx.Int32(UNITS - 1)
        x_t = ptr_buf_tensor(kc.addr_x, fx.Int32, unit_elems=4, unit_stride=1)
        w_t = ptr_buf_tensor(kc.addr_router[0], fx.Int32, unit_elems=4, unit_stride=1)
        acc, off = _partial(kc, x_t, w_t, tile, unit)
        row_ok = (tile * fx.Int32(TILE) + (lane & fx.Int32(TILE - 1))) < tok
        for half in range_constexpr(2):
            buffer_store(
                fx.Vector.from_elements(
                    [acc[half * 4 + i] for i in range_constexpr(4)], fx.Float32
                ).bitcast(fx.Int32),
                ws,
                sums + off + fx.Int32(half * 4),
                mask=row_ok,
                cache_modifier=SCOPE_DEV,
            )


@device_fn
def select(kc):
    """(expert id, routing weight) of this wave's route."""
    lane, wave, token = kc.lane, kc.wave, kc.bid
    spin_end, alive, spin_fail = kc.spin_end, kc.alive, kc.spin_fail
    K = kc.K
    renorm, has_bias, counted = kc.ROUTER
    ws = _ws(kc)
    tile = token >> fx.Int32(4)
    base = (
        tile * fx.Int32(SUMS) + (token & fx.Int32(TILE - 1)) * fx.Int32(EXPERTS) + lane
    )
    ept = EXPERTS // WAVE

    def word(rsrc, w_, cm):
        return fx.Int32(
            buffer_load(rsrc, w_, vec_width=1, dtype=T.i32, cache_modifier=cm)
        )

    bias = [None] * ept
    if const_expr(has_bias):
        rb = create_buffer_resource_from_addr(kc.addr_router[1])
        bias = [
            word(rb, lane + fx.Int32(i * WAVE), 0).bitcast(fx.Float32)
            for i in range_constexpr(ept)
        ]

    if const_expr(counted):
        rows = word(create_buffer_resource_from_addr(kc.addr_router[2]), fx.Int32(0), 0)

    def read():
        # Not volatile (each would wait for its own data): the fence, no
        # instruction, keeps the loads in the loop.
        fx.memory_fence(syncscope="singlethread", ordering=fx.AtomicOrdering.AcqRel)
        return [
            word(ws, base + fx.Int32(s * TILE * EXPERTS + i * WAVE), SCOPE_DEV)
            for s in range_constexpr(SPLIT_K)
            for i in range_constexpr(ept)
        ]

    def unset(vs):
        late = fx.Int32(vs[0]) == fx.Int32(SENT)
        for i in range_constexpr(1, SPLIT_K * ept):
            late = late | (fx.Int32(vs[i]) == fx.Int32(SENT))
        return fx.Int32(ballot(T.i32, late))

    end = spin_end()
    live = fx.Int32(1)
    # The sums are their own flags: one round trip after the last one lands.
    v = fx.Vector.from_elements(read(), fx.Int32)
    bad = unset(v)
    while (bad != fx.Int32(0)) & (live != fx.Int32(0)):
        v = fx.Vector.from_elements(read(), fx.Int32)
        bad = unset(v)
        live = alive(end)
    if bad != fx.Int32(0):
        spin_fail(1)
    parts = [
        [fx.Int32(v[s * ept + i]).bitcast(fx.Float32) for i in range_constexpr(ept)]
        for s in range_constexpr(SPLIT_K)
    ]
    w_, id_ = select_topk(parts, bias, lane, K, renorm, 1.0)
    if const_expr(counted):
        # A padding row goes nowhere: flydsl_moe_router_topk's (0, -1).
        padding = token >= rows
        w_ = fx.Float32(padding.select(fx.Float32(0.0), w_))
        id_ = fx.Int32(padding.select(fx.Int32(-1), id_))
    # The reduce of any CTA reads the ids back; the caller may read both.
    # They retire before this wave's rows leave (dispatch_slots.produce).
    for addr, val in ((kc.addr_ids, id_), (kc.addr_wts, w_.bitcast(fx.Int32))):
        buffer_store(
            val,
            create_buffer_resource_from_addr(
                addr, num_records_bytes=MAX_TOKENS * K * 4
            ),
            token * fx.Int32(K) + lane,
            mask=(lane < fx.Int32(K)) & (wave == fx.Int32(0)),
            cache_modifier=SCOPE_DEV,
        )
    gid = fx.Int32(readlane(T.i32, arith.unwrap(id_), arith.unwrap(wave)))
    w_i = fx.Int32(
        readlane(T.i32, arith.unwrap(w_.bitcast(fx.Int32)), arith.unwrap(wave))
    )
    return gid, w_i.bitcast(fx.Float32)


@device_fn
def rearm(kc):
    """Put SENT back over the sums this CTA read, once its waves have."""
    lane, wave, token = kc.lane, kc.wave, kc.bid
    if token < kc.tok:
        base = (token >> fx.Int32(4)) * fx.Int32(SUMS) + lane * fx.Int32(4)
        base = base + (token & fx.Int32(TILE - 1)) * fx.Int32(EXPERTS)
        rocdl.s_barrier_signal(-1)
        rocdl.s_barrier_wait(-1)
        for d in range_constexpr(SPLIT_K // 4):
            split = wave + fx.Int32(d * 4)
            buffer_store(
                fx.Vector.from_elements([fx.Int32(SENT)] * 4, fx.Int32),
                _ws(kc),
                base + split * fx.Int32(TILE * EXPERTS),
                cache_modifier=SCOPE_DEV,
            )
