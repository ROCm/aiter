# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Kimi-K3 AttnRes read for the decode all-reduce epilogue (one_shot_allreduce_attn_res.py): the epoch-tagged
exchange of a row's partials between its workgroups, and the lane-parallel finish.

    score_k = dot(B_k, cw) * rsqrt(G_kk / H + score_eps)      w = softmax(score)
    out     = bf16(sum_k w_k B_k * rsqrt(w^T G w / H + out_eps) * ow)

A row's partials (the dots with cw and the Gram matrix of the nvb + 1 candidates) are exchanged as fp32 words tagged
with an epoch in the high dword, so a reader tells a fresh word from last call's without a separate flag or barrier.
"""

import flydsl.expr as fx
from flydsl.expr import math as fmath
from flydsl.expr import rocdl
from flydsl.expr.typing import ReductionOp, T
from flydsl.extension.coop.warp.rocdl import warp_reduce

WAVE = 64


def _tag(f, tag):
    bits = fx.Vector.from_elements([f], fx.Float32).bitcast(fx.Int32)[0]
    return fx.Vector.from_elements([bits, tag], fx.Int32).bitcast(fx.Int64)[0]


def _store_tagged(ptr, v):
    fx.generic_store(
        ptr,
        v,
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=fx.rocdl.SyncScope.AgentOneAs,
    )


def _load_tagged(ptr):
    return fx.Int64(
        fx.generic_load(
            ptr,
            volatile=True,
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope=fx.rocdl.SyncScope.AgentOneAs,
        )
    )


def _load_all(ptrs):
    return fx.Vector.from_elements([_load_tagged(p) for p in ptrs], fx.Int64)


def _any_missing(v, n, epoch):
    """wave-uniform: some lane still sees a stale tag. XOR/OR on the vector unit, one ballot, a scalar branch."""
    vi = v.bitcast(fx.Int32)
    x = vi[1] ^ epoch
    for k in range(1, n):
        x = x | (vi[2 * k + 1] ^ epoch)
    # raw ballot: FlyDSL 0.6.0 has no vote / any-lane API
    b = fx.Int64(rocdl.ballot(T.i64, (x != fx.Int32(0)).ir_value()))
    return b != fx.Int64(0)


def _values(v, n):
    vf = v.bitcast(fx.Float32)
    return [vf[2 * k] for k in range(n)]


def _from_row_above(x):
    """lanes of rows 0 and 2 get x from 16 lanes up (v_permlane16_swap: one VALU op, no LDS round trip).

    Raw permlane16_swap: FlyDSL 0.6.0 has it only as the private coop _permlane_swap; warp_broadcast and shuffle
    go through ds_bpermute, the LDS pipe."""
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import llvm

    xi = fx.Vector.from_elements([fx.Float32(x)], fx.Float32).bitcast(fx.Int32)[0]
    st = ir.Type.parse("!llvm.struct<(i32, i32)>")
    r = rocdl.permlane16_swap(st, xi.ir_value(), xi.ir_value(), False, False)
    v = fx.Int32(llvm.extractvalue(T.i32, r, [1]))
    return fx.Vector.from_elements([v], fx.Int32).bitcast(fx.Float32)[0]


def _finish_idx(lane, N_CAND, NG, HALFD, PERM):
    """_finish's lane-only indices, computed before the poll instead of after it."""
    glive = lane < fx.Int32(NG)
    # slot layout: dots in lanes 0..N-1, G_ii in lanes 16 + i, the other entries in lanes N..15 and 16 + N..
    if PERM:
        gk = (lane < fx.Int32(N_CAND)).select(
            lane + fx.Int32(16),
            (lane < fx.Int32(16)).select(lane, lane + fx.Int32(N_CAND)),
        )
    else:
        gk = lane + fx.Int32(N_CAND)
    gk = glive.select(gk, fx.Int32(0))
    # lane k holds G[i, (i + d) % N] with i = k % N, d = k // N
    gi_l = lane % fx.Int32(N_CAND)
    gd_l = lane // fx.Int32(N_CAND)
    gj_l = gi_l + gd_l
    gj_l = (gj_l >= fx.Int32(N_CAND)).select(gj_l - fx.Int32(N_CAND), gj_l)
    gi_l = glive.select(gi_l, fx.Int32(0))
    gj_l = glive.select(gj_l, fx.Int32(0))
    cf = ((gd_l == fx.Int32(0)) | (gd_l == fx.Int32(HALFD))).select(
        fx.Int32(1), fx.Int32(2)
    )
    cf = glive.select(cf, fx.Int32(0))  # 0 drops the lanes past NG
    # ds_bpermute byte addresses, ready before the poll (no bounds select after it)
    return [
        fx.Int32(v)
        for v in (gk * fx.Int32(4), gi_l * fx.Int32(4), gj_l * fx.Int32(4), cf)
    ]


def _pub_idx(lane, N_CAND, NV, PERM):
    """the publisher's LDS part indices (lane-only), computed before the first barrier."""
    live = lane < fx.Int32(NV)
    isdot = lane < fx.Int32(N_CAND)
    # position -> logical index of [dots, G in circulant order]
    lg = lane
    if PERM:
        lg = (lane < fx.Int32(16)).select(
            lane + fx.Int32(N_CAND),
            (lane < fx.Int32(16 + N_CAND)).select(lane - fx.Int32(16 - N_CAND), lane),
        )
    kk = lg - fx.Int32(N_CAND)
    ci = kk % fx.Int32(N_CAND)
    cd = kk // fx.Int32(N_CAND)
    cj = ci + cd
    cj = (cj >= fx.Int32(N_CAND)).select(cj - fx.Int32(N_CAND), cj)
    i1 = isdot.select(lane * fx.Int32(16) + fx.Int32(N_CAND), ci * fx.Int32(16) + cj)
    i1 = live.select(i1, fx.Int32(0))
    i2 = isdot.select(lane * fx.Int32(16) + fx.Int32(N_CAND + 1), fx.Int32(0))
    return [fx.Int32(i1), fx.Int32(i2)]


def _bperm(v, addr):
    """v from lane addr // 4 (addr: a byte address, precomputed before the poll).

    Raw ds_bpermute: fgpu.shuffle_idx takes a lane index and bounds-checks it, 4 more VALU per exchange
    (v_ashrrev + v_cmp_gt + v_cndmask + v_lshlrev, gfx950 ISA, FlyDSL 0.5.5), 12 on _finish's critical path.
    """
    bits = fx.Vector.from_elements([fx.Float32(v)], fx.Float32).bitcast(fx.Int32)[0]
    r = fx.Int32(rocdl.ds_bpermute(T.i32, addr.ir_value(), bits.ir_value()))
    return fx.Vector.from_elements([r], fx.Int32).bitcast(fx.Float32)[0]


def _tree_sum(vals):
    vals = list(vals)
    while len(vals) > 1:
        nxt = [vals[i] + vals[i + 1] for i in range(0, len(vals) - 1, 2)]
        if len(vals) % 2:
            nxt.append(vals[-1])
        vals = nxt
    return vals[0]


L2E = 1.4426950408889634


def _row_sum(x):
    """sum over each row of 16 lanes into every lane of it"""
    return fx.Float32(warp_reduce(fx.Float32(x), ReductionOp.ADD, width=16))


def _wave_sum(x):
    """sum over the 64 lanes into every lane"""
    return fx.Float32(warp_reduce(fx.Float32(x), ReductionOp.ADD, width=64))


def _row_max(x):
    """max over each row of 16 lanes into every lane of it (maxnum: the scores are finite or -inf)"""
    with fx.fastmath("nnan,ninf"):
        return fx.Float32(warp_reduce(fx.Float32(x), ReductionOp.MAX, width=16))


def _finish(
    F, FD, lane, wbuf, N_CAND, NG, HALFD, INV_H, PERM, idxs, SCORE_EPS, OUT_EPS
):
    """wave 0: lane l holds value l of [dot_0..dot_{N-1}, G in circulant order] in F, and lanes l < N hold G_ll in
    FD; the softmax weights times the output scale rsqrt(w^T G w / H + eps) go to wbuf. No branches.
    w^T G w = (e^T G e) / denom^2. Scores are kept in log2 units so every exp is one v_exp_f32.
    """
    gk, gi_l, gj_l, cf = idxs
    live = lane < fx.Int32(N_CAND)
    # log2(e) folded into the rsq argument: rsq(x / L2E^2) = L2E * rsq(x)
    with fx.fastmath("fast"):
        score = F * fmath.rsqrt(FD * (INV_H / (L2E * L2E)) + SCORE_EPS / (L2E * L2E))
    score = live.select(score, fx.Float32(float("-inf")))
    fg = _bperm(F, gk)
    # the exchanges take score (ready before the max), so they overlap the max reduction instead of following it
    si = _bperm(score, gi_l)
    sj = _bperm(score, gj_l)
    m = _row_max(score)
    with fx.fastmath("afn"):
        e = live.select(fmath.exp2(score - m), fx.Float32(0.0))
    # lane 0's max: lanes past 16 reduced only -inf
    m0 = fx.Float32(fx.coop.warp_broadcast(m, 0, width=WAVE))
    with fx.fastmath("afn"):
        ei = fmath.exp2(si - m0)
        ej = fmath.exp2(sj - m0)
    denom = _row_sum(e)
    term = fx.Float32(cf) * ei * ej * fg
    # qe = sum_ij e_i e_j G_ij has terms of both signs: anti-correlated candidates can cancel it to a tiny or
    # (by rounding) negative value, and rsqrt of a negative argument under fast math is poison. The exact value is
    # a squared norm, >= 0: clamp there.
    qe = _wave_sum(term)
    qe = (qe > fx.Float32(0.0)).select(qe, fx.Float32(0.0))
    with fx.fastmath("afn"):
        rd = fx.Float32(1.0) / denom
    with fx.fastmath("fast"):
        sc = fmath.rsqrt(qe * rd * rd * INV_H + OUT_EPS)
    idx = live.select(lane, fx.Int32(N_CAND))
    fx.ptr_store(e * (rd * sc), wbuf + fx.Int64(idx))
