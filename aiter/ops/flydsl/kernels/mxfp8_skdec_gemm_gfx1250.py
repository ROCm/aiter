# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Balanced decode-shaped native-MXFP8 GEMM on gfx1250 (stream-K over 16-column blocks).

out[M, N] (bf16) = A[M, K] (e4m3, row-major, + row-major e8m0 per 32) x W[N, K]^T
((16, 16)-preshuffled e4m3 + 32x4-shuffled e8m0), M <= tile_m a workgroup.

At decode M the GEMM streams the weight once. Measured on MI455X, the decode kernel
loses time around the stream, not in it: a weight load queue that empties while the
waves wait for the activation tile, per-step scale loads on the vector memory path
(the path that is already full with weight loads), and stores issued between weight
loads (a store makes its wave wait until the whole load queue ahead of it has been
taken). This kernel

* splits a cluster's ``Q`` n-blocks (16 weight rows each) over its ``C`` workgroups
  as C equal runs of K steps in address order. A run holds whole n-blocks and at
  most a head piece of the next block and a tail piece of the previous one; the
  head piece is streamed first and its FP32 partial (real rows only) published,
  the tail piece is streamed last and adds the partial the previous rank
  published at its start, so the exchange stays off the critical path and any
  N / C split keeps every workgroup equally loaded;
* lets the ``W`` waves of a workgroup take interleaved K steps of one n-block at a
  time (one contiguous run of the weight), each wave with ``D`` steps of weight
  loads in flight (4 x 16 B a lane, straight into VGPRs, non-temporal);
* moves the activation tile, its scales and the workgroup's weight scales to LDS by
  TDM (``mc``: the cluster's ranks share the activation by multicast), so the
  vector memory path carries weight loads only;
* reduces each finished n-block over the waves through LDS and keeps the bf16
  result in VGPRs; all outputs are stored after the last weight load.

Sums run in a fixed order, so results are bit-identical across runs.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.rocdl import cluster
from flydsl.expr.typing import Constexpr, T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels import tdm_ops_gfx1250 as tdm_ops
from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import make_lds_copy_ops
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)

WAVE = 32
WMMA_K = 128
A_KC = 512  # K bytes of one activation TDM chunk
A_PAD = 16  # LDS row pad of an activation chunk
P_ROW = 16 * 4 + 16  # LDS row of a wave's partial plane: 16 FP32 columns + pad
CPOL_NT = 1
CPOL_SE = 8  # slab traffic: the workgroups of a cluster share a shader engine
OOB = 0x0F000000  # a buffer unit index past any operand: the load returns zeros


def skdec_plan(N, K, C, Q):
    """Per cluster rank, its pieces in streaming order: (kind, q, k0, k1) with q the
    n-block inside the cluster and [k0, k1) its K steps; kind is "head" (published),
    "full" or "tail" (completed with the previous rank's head)."""
    S = K // WMMA_K
    U = Q * S // C
    plans = []
    for r in range(C):
        lo, hi = r * U, (r + 1) * U
        pieces = []
        for q in range(Q):
            a, b = max(q * S, lo), min((q + 1) * S, hi)
            if a >= b:
                continue
            k0, k1 = a - q * S, b - q * S
            if k0 == 0 and k1 == S:
                kind = "full"
            elif k0 == 0:
                kind = "head"
            elif k1 == S:
                kind = "tail"
            else:
                kind = "mid"
            pieces.append((kind, q, k0, k1))
        order = {"head": 0, "full": 1, "tail": 2, "mid": 3}
        plans.append(sorted(pieces, key=lambda p: order[p[0]]))
    return plans


def skdec_wave_seq(pieces, W):
    """A wave's stream over a rank's pieces: (piece, iteration, masked) in order;
    iteration i of a piece is K step k0 + wave + W i, and the last iteration is
    masked when W does not divide the piece. Also each piece's first and last
    element."""
    seq = []
    for p_i, (_, _, k0, k1) in enumerate(pieces):
        n_it = (k1 - k0 + W - 1) // W
        for i in range(n_it):
            seq.append((p_i, i, (k1 - k0) % W != 0 and i == n_it - 1))
    first_of, last_of = {}, {}
    for e, (p_i, _, _) in enumerate(seq):
        first_of.setdefault(p_i, e)
        last_of[p_i] = e
    return seq, first_of, last_of


def skdec_rank_groups(pieces):
    """32-column B-scale groups a rank's pieces can span: its blocks run from
    q_lo to q_hi, and the first group starts at (g0 + q_lo) // 2."""
    qs = [p[1] for p in pieces]
    return (max(qs) - min(qs) + 1) // 2 + 1


def skdec_lds_layout(N, K, tile_m, C, Q, W):
    """(planes, activation, activation scales, weight scales, total) LDS offsets."""
    planes = 2 * W * tile_m * P_ROW
    a = planes
    sa = a + tile_m * (A_KC + A_PAD) * (K // A_KC)
    sb = sa + tile_m * (K // 32)
    ngrp = max(skdec_rank_groups(p) for p in skdec_plan(N, K, C, Q))
    return planes, a, sa, sb, sb + ngrp * K


def skdec_config_error(N, K, tile_m, C, Q, W, D):
    if K % A_KC or K > 16384:
        return f"K={K}: whole {A_KC}-byte activation chunks, <= 16384"
    S = K // WMMA_K
    nblk = N // 16
    if N % 32 or nblk % Q:
        return f"Q={Q} must divide {nblk} n-blocks"
    if tile_m not in (16, 32):
        return f"tile_m={tile_m} (16 or 32)"
    # Cluster sizes this kernel was validated with on MI455X.
    if not 1 <= C <= 8 or (Q * S) % C:
        return f"C={C} must split {Q} x {S} steps evenly (1..8)"
    if C > 1 and Q * S // C < S:
        return "a cluster rank must stream at least one n-block"
    if not 4 <= W <= 32 or not 1 <= D <= 12:
        return f"W={W} (4..32), D={D} (1..12)"
    if W * WAVE < 4 * tile_m:
        return "fewer threads than a 16-column reduction"
    for pieces in skdec_plan(N, K, C, Q):
        if any(p[0] == "mid" for p in pieces):
            return "a rank inside one n-block"
    if skdec_lds_layout(N, K, tile_m, C, Q, W)[-1] > 320 * 1024:
        return "LDS over 320 KB"
    return None


def _lds_barrier():
    """Workgroup barrier for LDS hand-offs (waits the LDS counter only, so weight
    loads stay in flight)."""
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)


def tdm_load_2d(
    g_base, g_off, rows, cols, g_stride, lds_base, lds_off, lds_row, oob, mask
):
    """One wave's TDM load of a [rows, cols] byte tile (row stride g_stride; rows
    from oob on read as zeros) into LDS rows of lds_row bytes at lds_base + lds_off,
    multicast to the cluster ranks in mask. The full-M kernel uses it too."""
    pad = lds_row - cols
    desc = tdm_ops.make_tensor_descriptor_2d(
        global_ptr=fx.Tensor(
            fx.make_view(
                fx.add_offset(g_base, g_off),
                fx.make_layout((rows, cols), (cols, 1)),
            )
        ),
        lds_memref=fx.Tensor(
            fx.make_view(
                fx.add_offset(lds_base, lds_off),
                fx.make_layout((rows, cols), (lds_row, 1)),
            )
        ),
        global_offset=(0, 0),
        tensor_shape=(rows, cols),
        strides=(g_stride, 1),
        tile_shape=(rows, cols),
        elem_bytes=1,
        pad_interval=cols if pad else 0,
        pad_amount=pad,
        num_warps=1,
        workgroup_mask=mask,
        oob_outer_bound=oob,
    )
    tdm_ops.tensor_load_2d(desc)


@flyc.jit
def launch_mxfp8_skdec_gemm(
    arg_a: fx.Pointer,
    arg_as: fx.Pointer,
    arg_w: fx.Pointer,
    arg_ws: fx.Pointer,
    arg_out: fx.Pointer,
    arg_slab: fx.Pointer,
    i32_m: fx.Int32,
    i32_lda: fx.Int32,
    stream: fx.Stream,
    N: Constexpr[int],
    K: Constexpr[int],
    tile_m: Constexpr[int],
    C: Constexpr[int],
    Q: Constexpr[int],
    W: Constexpr[int],
    D: Constexpr[int],
    mc: Constexpr[int] = 0,
    bnt: Constexpr[int] = 1,
):
    err = skdec_config_error(N, K, tile_m, C, Q, W, D)
    if err is not None:
        raise ValueError(f"mxfp8_skdec_gemm: {err}")
    NBLK = N // 16
    mbt = tile_m // 16
    block = W * WAVE
    plans = skdec_plan(N, K, C, Q)
    sa_opsel = mbt % 2 == 0
    KB = K // 32  # activation-scale bytes of a row
    SA_ROW = KB  # its LDS row
    P_PLANE = tile_m * P_ROW
    A_ROW = A_KC + A_PAD
    A_STAGE = tile_m * A_ROW
    n_chunks = K // A_KC
    _, A_OFF, SA_OFF, SB_OFF, lds_bytes = skdec_lds_layout(N, K, tile_m, C, Q, W)
    red_thr = tile_m * 4  # threads of a 16-column reduction (one float4 each)
    nred = (red_thr + WAVE - 1) // WAVE  # waves of a reduction
    GROWS = K // A_KC  # 512-byte rows of one 32-column B-scale group
    # mc: the cluster's ranks share the activation tile and its scales by TDM
    # multicast (every rank issues the same loads with the cluster mask; the
    # hardware fetches once)
    mcast = (1 << C) - 1 if (mc and C > 1) else 0
    exch = any(p[0] in ("head", "tail") for pcs in plans for p in pcs)
    kernel_name = (
        f"mxfp8_skdec_gemm_gfx1250_n{N}_k{K}_t{tile_m}_c{C}_q{Q}_w{W}_d{D}"
        + ("_mc" if mcast else "")
        + ("" if bnt else "_bc")
    )

    @flyc.kernel(name=kernel_name, known_block_size=[block, 1, 1])
    def kernel_skdec(
        arg_a: fx.Pointer,
        arg_as: fx.Pointer,
        arg_w: fx.Pointer,
        arg_ws: fx.Pointer,
        arg_out: fx.Pointer,
        arg_slab: fx.Pointer,
        i32_m: fx.Int32,
        i32_lda: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid_x, bid_y, bid_z = fx.block_idx
        rank = fx.Int32(bid_x)
        clu = fx.Int32(bid_y)
        mgrp = fx.Int32(bid_z)
        wave = rocdl.readfirstlane(T.i32, tid // WAVE)
        lane = tid % WAVE
        lane16 = lane % 16
        kgrp = lane // 16
        m0 = mgrp * tile_m
        g0 = clu * Q  # first n-block of the cluster

        arena = fx.SharedAllocator(static=False)
        arena.allocate(lds_bytes)
        base_ptr = arena.base_ptr
        lds_idx = fx.Int64(fx.ptrtoint(base_ptr))
        lds_load_b128, lds_store_b128 = make_lds_copy_ops(128)
        lds_load_b32, _ = make_lds_copy_ops(32)

        # ---- activation tile and its scales -> LDS by TDM (rows past M zero);
        # a cluster's ranks share them: rank r moves every C-th chunk to all ----
        gA = fx.recast_iter(fx.Int8, arg_a)
        gSA = fx.recast_iter(fx.Int8, arg_as)
        for rnd in range_constexpr((n_chunks + W - 1) // W):
            chunk = wave + rnd * W
            if chunk < n_chunks:
                tdm_load_2d(
                    gA,
                    fx.Int64(m0) * fx.Int64(i32_lda) + fx.Int64(chunk * A_KC),
                    tile_m,
                    A_KC,
                    i32_lda,
                    base_ptr,
                    A_OFF + chunk * A_STAGE,
                    A_ROW,
                    i32_m - m0,
                    mcast,
                )
        if wave == W - 1:
            tdm_load_2d(
                gSA,
                fx.Int64(m0) * fx.Int64(KB),
                tile_m,
                KB,
                KB,
                base_ptr,
                SA_OFF,
                SA_ROW,
                i32_m - m0,
                mcast,
            )

        b_buf = ptr_buf_tensor(
            arg_w, fx.Int32, unit_elems=4, num_records_bytes=fx.Int32(N * K)
        )
        out_buf = ptr_buf_tensor(
            arg_out, fx.Int32, unit_elems=2, num_records_bytes=i32_m * (N * 2)
        )
        slab_buf = ptr_buf_tensor(arg_slab, fx.Float32, unit_elems=4)
        gSB = fx.recast_iter(fx.Int8, arg_ws)

        atoms = [
            fx.make_mma_atom(
                fx.rocdl.WMMAScale(
                    16,
                    16,
                    WMMA_K,
                    fx.Float8E4M3FN,
                    fx.Float8E4M3FN,
                    fx.Float32,
                    opsel_a=0,
                    opsel_b=sel,
                )
            )
            for sel in range_constexpr(2 if sa_opsel else 1)
        ]

        def _cat16(v):
            v01 = v[0].shuffle(v[1], list(range(8)))
            v23 = v[2].shuffle(v[3], list(range(8)))
            return v01.shuffle(v23, list(range(16)))

        def _rmem(v):
            t = fx.make_rmem_tensor(16, fx.Int32)
            t.store(v)
            return t

        def slab_index(g, r, c4):
            return ((mgrp * NBLK + g) * tile_m + r) * 4 + c4

        def plane_sum(area, r, c4):
            tot = None
            for w in range_constexpr(W):
                part = Vec(
                    lds_load_b128(lds_idx, area + w * P_PLANE + r * P_ROW + c4 * 16)
                ).bitcast(fx.Float32)
                tot = part if tot is None else tot + part
            return tot

        def run_rank(pieces):
            seq, first_of, last_of = skdec_wave_seq(pieces, W)
            has_tail = any(p[0] == "tail" for p in pieces)
            q_lo = min(p[1] for p in pieces)
            ngrp = skdec_rank_groups(pieces)
            grp0 = (g0 + q_lo) // 2

            # this rank's weight scales -> LDS by TDM: whole 32-column groups
            for rnd in range_constexpr((ngrp + W - 1) // W):
                gi = wave + rnd * W
                if gi < ngrp:
                    tdm_load_2d(
                        gSB,
                        fx.Int64(grp0 + gi) * fx.Int64(K),
                        GROWS,
                        A_KC,
                        A_KC,
                        base_ptr,
                        SB_OFF + gi * K,
                        A_KC,
                        fx.Int32(N // 32) * GROWS - (grp0 + gi) * GROWS,
                        0,
                    )

            def step_info(e):
                p_i, i, masked = seq[e]
                _, q, k0, k1 = pieces[p_i]
                s = k0 + i * W + wave
                if const_expr(masked):
                    valid = (i * W + wave) < (k1 - k0)
                    s_c = valid.select(s, fx.Int32(k1 - 1))
                else:
                    valid = None
                    s_c = s
                return q, s, s_c, valid

            def load(e):
                q, s, _, valid = step_info(e)
                g = g0 + q
                boff = g * K + s * 128 + lane
                if const_expr(valid is not None):
                    boff = valid.select(boff, fx.Int32(OOB))
                return [
                    buf_copy_load(
                        b_buf,
                        boff + jj * 32,
                        fx.Int32,
                        4,
                        cache_modifier=CPOL_NT if bnt else 0,
                    )
                    for jj in range_constexpr(4)
                ]

            def compute(e, bfr, acc):
                q, _, s_c, _ = step_info(e)
                g = g0 + q
                sb = lds_load_b32(
                    lds_idx,
                    SB_OFF
                    + (g // 2 - grp0) * K
                    + ((g % 2) * 16 + lane16 + s_c * 32) * 4,
                )[0]
                bt = _rmem(_cat16(bfr))
                for mi in range_constexpr(mbt):
                    base = (
                        A_OFF
                        + (s_c // 4) * A_STAGE
                        + (mi * 16 + lane16) * A_ROW
                        + (s_c % 4) * 128
                        + kgrp * 16
                    )
                    af = [
                        Vec(lds_load_b128(lds_idx, base + 32 * jj))
                        for jj in range_constexpr(4)
                    ]
                    if const_expr(sa_opsel):
                        row = (mi // 2) * 32 + lane
                    else:
                        row = mi * 16 + lane16
                    sa = lds_load_b32(lds_idx, SA_OFF + row * SA_ROW + s_c * 4)[0]
                    fx.gemm(
                        atoms[mi % 2 if sa_opsel else 0],
                        acc[mi],
                        bt,
                        _rmem(_cat16(af)),
                        acc[mi],
                        scale_a=sb,
                        scale_b=sa,
                    )

            def red_rel(j):
                # reductions rotate over the waves: piece j uses waves j*nred ..
                return (wave + W * nred - (j * nred) % W) % W

            def fetch_partial(j, g):
                # the previous rank published its head piece of this block at its
                # start; the reducer waves fetch it now, behind their weight loads
                part = fx.full(4, 0.0, fx.Float32)
                rel = red_rel(j)
                if rel < nred:
                    rocdl.s_barrier_wait(cluster.CLUSTER_BARRIER_ID)
                    tr = (rel * WAVE + lane) % red_thr
                    part = Vec(
                        buf_copy_load(
                            slab_buf,
                            slab_index(g, tr // 4, tr % 4),
                            fx.Float32,
                            4,
                            cache_modifier=CPOL_SE,
                        )
                    )
                return part

            def publish_head(area, g):
                # wave 0 publishes the real rows, then signals the cluster
                if wave == 0:
                    for t in range_constexpr((red_thr + WAVE - 1) // WAVE):
                        u = lane + t * WAVE
                        rr = u // 4
                        cc = u % 4
                        tot = plane_sum(area, rr, cc)
                        ok = (m0 + rr) < i32_m
                        if const_expr(red_thr % WAVE):
                            ok = ok & (u < red_thr)
                        if ok:
                            buf_copy_store(
                                slab_buf,
                                slab_index(g, rr, cc),
                                tot,
                                fx.Float32,
                                4,
                                cache_modifier=CPOL_SE,
                            )
                    rocdl.s_wait_storecnt(0)
                    rocdl.s_barrier_signal(cluster.CLUSTER_BARRIER_ID)

            def reduce_block(area, j, part):
                # the block's bf16 values, kept until the end: a store between
                # weight loads stalls its wave behind the whole load queue
                yw = fx.full(2, 0, fx.Int32)
                rel = red_rel(j)
                if rel < nred:
                    t = rel * WAVE + lane
                    tot = plane_sum(area, (t % red_thr) // 4, t % 4)
                    if const_expr(part is not None):
                        tot = part + tot
                    yw = tot.to(fx.BFloat16).bitcast(fx.Int32)
                return yw

            def store_block(j, g, yw):
                rel = red_rel(j)
                t = rel * WAVE + lane
                rr = t // 4
                ok = (rel < nred) & ((m0 + rr) < i32_m)
                if const_expr(red_thr % WAVE):
                    ok = ok & (t < red_thr)
                if ok:
                    buf_copy_store(
                        out_buf, ((m0 + rr) * N + g * 16) // 4 + t % 4, yw, fx.Int32, 2
                    )

            inflight = [load(e) for e in range_constexpr(min(D, len(seq)))]
            rocdl.sched_barrier(0)
            # the TDM fence: activation, its scales (a whole cluster's) and the
            # weight scales are in LDS; the weight loads stay in flight
            tdm_ops.tensor_wait(0)
            _lds_barrier()
            # a rank with nothing to publish signals the exchange barrier now
            # (nested ifs: the outer test is trace-time, the inner a branch)
            signal_now = exch and not any(p[0] == "head" for p in pieces)
            if const_expr(signal_now):  # noqa: SIM102
                if wave == 0:
                    rocdl.s_barrier_signal(cluster.CLUSTER_BARRIER_ID)

            acc = None
            part = None
            n_red = 0
            outs = []
            for e in range_constexpr(len(seq)):
                p_i = seq[e][0]
                kind, q, _, _ = pieces[p_i]
                if const_expr(e == first_of[p_i]):
                    acc = [
                        fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(mbt)
                    ]
                    for a_ in acc:
                        a_.store(fx.full(8, 0.0, fx.Float32))
                    if const_expr(kind == "tail"):
                        part = fetch_partial(p_i, g0 + q)
                st = inflight.pop(0)
                if const_expr(e + D < len(seq)):
                    inflight.append(load(e + D))
                    rocdl.sched_barrier(0)
                compute(e, st, acc)
                if const_expr(e == last_of[p_i]):
                    # ---- the block's wave partials through LDS, in wave order ----
                    area = (n_red % 2) * (W * P_PLANE)
                    n_red += 1
                    for mi in range_constexpr(mbt):
                        v = Vec(acc[mi].load())
                        off = (
                            area
                            + wave * P_PLANE
                            + (mi * 16 + lane16) * P_ROW
                            + kgrp * 32
                        )
                        lds_store_b128(
                            lds_idx, off, v.shuffle(v, [0, 1, 2, 3]).bitcast(fx.Int32)
                        )
                        lds_store_b128(
                            lds_idx,
                            off + 16,
                            v.shuffle(v, [4, 5, 6, 7]).bitcast(fx.Int32),
                        )
                    _lds_barrier()
                    if const_expr(kind == "head"):
                        publish_head(area, g0 + q)
                    else:
                        outs.append(
                            (
                                p_i,
                                g0 + q,
                                reduce_block(
                                    area, p_i, part if kind == "tail" else None
                                ),
                            )
                        )

            if const_expr(exch):
                if const_expr(has_tail):
                    j_t = next(j for j, p in enumerate(pieces) if p[0] == "tail")
                    if red_rel(j_t) >= nred:
                        rocdl.s_barrier_wait(cluster.CLUSTER_BARRIER_ID)
                else:
                    rocdl.s_barrier_wait(cluster.CLUSTER_BARRIER_ID)
            for j, g, yw in outs:
                store_block(j, g, yw)

        if const_expr(C == 1):
            run_rank(plans[0])
        else:
            for r_ in range_constexpr(C):
                if rank == r_:
                    run_rank(plans[r_])

    mgroups = (i32_m + (tile_m - 1)) // tile_m
    kernel_skdec(
        arg_a,
        arg_as,
        arg_w,
        arg_ws,
        arg_out,
        arg_slab,
        i32_m,
        i32_lda,
        value_attrs={"rocdl.cluster_dims": (f"{C},1,1" if C > 1 else None)},
    ).launch(
        grid=(C, NBLK // Q, mgroups),
        block=(block, 1, 1),
        stream=stream,
        cluster=(C, 1, 1) if C > 1 else None,
    )


launch_mxfp8_skdec_gemm.compile_hints["llvm_options"] = {
    "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
    "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
}
