# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""In-grid BF16 gate projection and biased sigmoid top-4. No child launches."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import Constexpr, T
from flydsl.expr.typing import Vector as Vec

from . import schedule as s
from .device import publish, wait_ready


def _fragment(ptr):
    # WMMA K32: lanes 0/16 share a row, each owns eight values in both K16s.
    lo = Vec(fx.generic_load(ptr, count=4))
    hi = Vec(fx.generic_load(ptr + 8, count=4))
    frag = fx.make_rmem_tensor(16, fx.BFloat16)
    frag.store(lo.shuffle(hi, list(range(8))).bitcast(fx.BFloat16))
    return frag


def _gate(partials, bias, lane, splits):
    # Each lane owns four experts. Round logits only after summing all
    # independent WMMA chains in split order. Bias affects selection only.
    scores = []
    for j in range_constexpr(s.EXPERTS // s.WAVE):
        expert = lane + j * s.WAVE
        total = fx.Float32(fx.generic_load(partials + expert))
        for part in range_constexpr(1, splits):
            total = total + fx.Float32(
                fx.generic_load(partials + part * s.M * s.EXPERTS + expert)
            )
        logit = total.to(fx.BFloat16).to(fx.Float32)
        denom = fx.Float32(1.0) + fx.exp2(logit * fx.Float32(-1.4426950408889634))
        score = fx.Float32(rocdl.rcp(T.f32, denom))
        score = (score < fx.Float32(1.1754943508222875e-38)).select(
            fx.Float32(0), score
        )
        key = score + fx.Float32(fx.generic_load(bias + expert))
        key = fx.math.isnan(key).select(fx.Float32(float("-inf")), key)
        scores.append((key, fx.math.isnan(score).select(fx.Float32(0), score), expert))

    # Strict sorting network within a lane, then four wave-wide merges.
    # Equal heads are taken from the lowest lane, not the lowest expert id.
    for a, b in ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2)):
        swap = scores[a][0] < scores[b][0]
        left, right = scores[a], scores[b]
        scores[a] = tuple(swap.select(y, x) for x, y in zip(left, right))
        scores[b] = tuple(swap.select(x, y) for x, y in zip(left, right))

    weight, index, total = fx.Float32(0), fx.Int32(0), fx.Float32(0)
    for k in range_constexpr(s.TOPK):
        key, raw, expert = scores[0]
        maximum = key
        for d in (16, 8, 4, 2, 1):
            maximum = fx.maxnumf(maximum, maximum.shuffle_xor(d, s.WAVE))
        mask = fx.Int32(rocdl.ballot(T.i32, key == maximum))
        winner = fx.Int32(fx.cttz(mask))
        picked = fx.Int32(rocdl.readlane(T.i32, expert, winner))
        value = fx.Int32(rocdl.readlane(T.i32, raw.bitcast(fx.Int32), winner)).bitcast(
            fx.Float32
        )
        index = (lane == k).select(picked, index)
        weight = (lane == k).select(value, weight)
        total = total + value
        for j in range_constexpr(s.TOPK - k - 1):
            scores[j] = tuple(
                (lane == winner).select(y, x) for x, y in zip(scores[j], scores[j + 1])
            )
    return weight * (fx.Float32(1) / fx.maxnumf(total, fx.Float32(1e-20))), index


@flyc.jit
def route(
    x,
    gate,
    bias,
    scratch,
    weights,
    ids,
    bank,
    error,
    tokens,
    bid,
    tid,
    wave,
    lane,
    splits: Constexpr[int],
):
    """One CTA computes 64 experts for one split of a 16-token tile."""
    tile, part, group = s.router_tile(bid, splits)
    row = lane % s.M
    token = fx.min(tile * s.M + row, tokens - 1)
    col = (group * s.WAVES + wave) * s.M
    start = part * (s.HIDDEN // (splits * 2)) + lane // s.M * 4
    x_base = x + token * (s.HIDDEN // 2) + start
    w_base = gate + (col + row) * (s.HIDDEN // 2) + start
    atom = fx.make_mma_atom(rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
    acc = fx.make_rmem_tensor(8, fx.Float32)
    acc.store(fx.full(8, 0.0, fx.Float32))

    def fetch(block, j):
        off = (block * 8 + j) * 16
        return _fragment(w_base + off), _fragment(x_base + off)

    # Keep the loop small enough to share the I-cache with the expert
    # projections. Issue four independent fragment pairs ahead of each WMMA.
    for block in range(s.HIDDEN // (splits * 32 * 8), unroll=1):
        pending = [fetch(block, j) for j in range_constexpr(4)]
        for j in range_constexpr(8):
            if fx.const_expr(j < 4):
                pending.append(fetch(block, j + 4))
            rocdl.sched_barrier(0)
            w, a = pending[j]
            fx.gemm(atom, acc, w, a, acc)
            rocdl.sched_barrier(0)

    plane = fx.recast_iter(fx.Float32, scratch) + tile * splits * s.M * s.EXPERTS
    output = plane + (part * s.M + row) * s.EXPERTS + col + lane // s.M * 8
    values = Vec(acc.load())
    for half in range_constexpr(2):
        fx.generic_store(
            output + half * 4,
            Vec.from_elements(
                [values[half * 4 + i] for i in range_constexpr(4)], fx.Float32
            ),
        )
    gpu.barrier()
    ready = bank + s.PROJECTED + tile
    if tid == 0:
        publish(ready)

    # Four CTAs per tile gate four rows each. The short tile at T8/T24
    # emits just two CTAs' worth. All accepted T are multiples of four.
    base = (bid % (splits * s.ROUTER_GROUPS)) * s.WAVES
    token0 = tile * s.M + base
    if (base < s.M) & (token0 < tokens):
        if tid == 0:
            wait_ready(ready, fx.Int32(splits * s.ROUTER_GROUPS), error, 2)
        gpu.barrier()
        weight, expert = _gate(
            plane + (base + wave) * s.EXPERTS,
            fx.recast_iter(fx.Float32, bias),
            lane,
            splits,
        )
        if lane < s.TOPK:
            slot = (token0 + wave) * s.TOPK + lane
            fx.generic_store(ids + slot, expert)
            fx.generic_store(fx.recast_iter(fx.Float32, weights) + slot, weight)
        gpu.barrier()
        if tid == 0:
            publish(bank + s.GATED)
