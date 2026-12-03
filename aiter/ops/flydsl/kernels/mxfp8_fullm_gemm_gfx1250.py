# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Full-M native-MXFP8 GEMM on gfx1250 for M of 48..160 rows.

out[M, N] (bf16) = A[M, K] (e4m3, row-major, + row-major e8m0 per 32) x W[N, K]^T
((16, 16)-preshuffled e4m3 + 32x4-shuffled e8m0).

At these M the GEMM is bound by the weight stream, and every M tile reads all of
it. One workgroup therefore holds every row (``tile_m`` = M rounded up to 16) and
reads each weight byte once, straight into VGPRs with non-temporal vector loads
(the vector memory path only carries weights). What a workgroup cannot avoid is
the activation: it needs A[tile_m, its K range], ``tile_m / its N width`` times
the bytes of its weights. A cluster of ``ks x cn`` workgroups keeps that small:

* the ``ks`` ranks split K, so a workgroup needs only K / ks of the activation,
  moved to LDS by TDM (a ring of 512-byte K chunks when it does not fit); the FP32
  partials meet in a global slab after a cluster barrier. With equal K runs each
  rank sums a 1/ks share of the tile in rank order. With ``u`` (ks 2) the reducer
  rank takes 4u more K steps than the publisher, which writes its whole partial
  and finishes first, so the reducer finds it ready when its own run ends: the
  exchange leaves the critical path but for one read;
* the ``cn`` ranks that share a K range read the activation by TDM multicast (each
  issues the same loads with the same mask; the hardware fetches once).

A workgroup covers ``nb`` 16-column blocks; its waves are ``wn`` (N) x ``wk`` (K):
a wave owns nb / wn blocks for every row and takes every wk-th K step, with ``d``
K steps of weight loads in flight (2-3 suit: deeper queues flood the vector path
and delay the activation). The wk partials are summed in LDS in wave order and
the ranks' in rank order, so the result is bit-identical across runs.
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
T_ROW = 16 * 4 + 16  # LDS row of a partial tile: 16 FP32 columns + pad
CPOL_NT = 1
# (cn, ks) cluster shapes other kernels of this GEMM already launch on MI455X
CLUSTER_SHAPES = (
    (1, 1),
    (2, 1),
    (1, 2),
    (2, 2),
    (4, 1),
    (1, 4),
    (4, 2),
    (2, 4),
    (1, 3),
)
# (wn, wk) wave splits that ran on MI455X
WAVE_SHAPES = ((1, 4), (2, 2), (2, 4), (3, 2), (3, 4), (2, 1), (4, 1), (4, 2))


def fullm_rank_steps(K, ks, u=0):
    """(first K step, K steps) of each K rank: equal runs, or (u > 0, ks 2) the
    reducer (rank 0) takes 4u more steps than the publisher (rank 1)."""
    S = K // WMMA_K
    if u == 0:
        e = S // ks
        return [(r * e, e) for r in range(ks)]
    s0 = S // 2 + 4 * u
    return [(0, s0), (s0, S - s0)]


LDS_BYTES = 320 * 1024


def fullm_lds_layout(N, K, tile_m, ks, nb, wk, u=0):
    """(activation chunk slots, activation scales, weight scales, partial planes,
    total) of the LDS: the rank's activation slice in 512-byte K chunks at 0, as
    many slots as fit beside the scales (a ring when fewer than the chunks), then
    the scales; the partial planes reuse the activation after the K loop."""
    steps = max(n for _, n in fullm_rank_steps(K, ks, u))
    ngrp = nb // 2 + 1  # 32-row weight-scale groups nb blocks can touch
    sa_bytes = (tile_m * steps * 4 + 15) // 16 * 16
    stage = tile_m * (A_KC + A_PAD)
    room = LDS_BYTES - sa_bytes - ngrp * steps * 128
    slots = min(steps // 4, max(0, room // stage))
    sa = slots * stage
    sb = sa + sa_bytes
    planes = wk * tile_m * nb * 16 * T_ROW // 16
    return slots, sa, sb, planes, max(sb + ngrp * steps * 128, planes)


def fullm_config_error(N, K, tile_m, ks, cn, nb, wn, wk, D, u=0):
    """Why (N, K, config) cannot run, or None. Kept to what ran on MI455X."""
    # nothing in the kernel caps tile_m (the VGPR and LDS checks below grow with
    # it); 160 bounds what has run on MI455X
    if tile_m % 16 or not 48 <= tile_m <= 160:
        return f"tile_m={tile_m}: 48..160, a multiple of 16"
    if (cn, ks) not in CLUSTER_SHAPES:
        return f"cluster cn={cn} x ks={ks} is not one of {CLUSTER_SHAPES}"
    if N % 32 or K % (ks * A_KC) or K > 16384:
        return f"N={N} (multiple of 32), K={K} (multiple of {ks * A_KC}, <= 16384)"
    if u and (ks != 2 or not 1 <= u <= 2):
        return f"u={u}: an uneven split is for ks=2, u 1..2"
    nblk = N // 16
    if nb < 1 or nb > 12 or nblk % (nb * cn):
        return f"nb={nb} (1..12) x cn={cn} must divide {nblk} 16-column blocks"
    if (wn, wk) not in WAVE_SHAPES or nb % wn:
        return f"waves {wn}x{wk} (one of {WAVE_SHAPES}, wn dividing nb={nb})"
    if wn * wk == 2 and tile_m > 128:
        # two waves keep far more live than the count below once tile_m passes
        # 128: on MI455X (FlyDSL 0.5.0) 3 of 18 such kernels at 144 / 160 rows
        # spilled and 4 more took 983..1023 of a wave's 1024 VGPRs; none of 36
        # at 64..128 rows did (951 at most)
        return f"waves {wn}x{wk} at tile_m={tile_m}: two waves run 128 rows at most"
    runs = fullm_rank_steps(K, ks, u)
    if any(n < 4 or n % 4 or n % wk for _, n in runs):
        return f"K runs {runs}: whole 4-step chunks, a multiple of wk={wk}"
    if not 1 <= D <= 6:
        return f"D={D} (1..6)"
    if (ks * (nblk // nb)) > 256:
        return "more than 256 workgroups"
    mbt = tile_m // 16
    nbw = nb // wn
    acc = 8 * mbt * nbw
    # beyond ~768 live VGPRs a SIMD the kernel spills (MI455X: 2-4x slower)
    vgpr_cap = 768 // max(1, (wn * wk + 3) // 4)
    steps = max(n for _, n in runs)
    peer = 4 * ((tile_m * nb * 4 + wn * wk * WAVE - 1) // (wn * wk * WAVE)) if u else 0
    if acc + 16 * nbw * min(D, steps // wk) + peer + 64 > vgpr_cap:
        return f"accumulators + weight loads over {vgpr_cap} VGPRs"
    slots, *_, lds = fullm_lds_layout(N, K, tile_m, ks, nb, wk, u)
    if lds > LDS_BYTES:
        return "LDS over 320 KB"
    if slots < steps // 4 and (u or slots < 3):
        # a ring refills a slot after every rank of its multicast group has
        # read it (a cluster barrier a chunk), so all ranks need the same run
        return f"activation ring of {slots} slots (3+, equal K runs)"
    return None


def _lds_barrier():
    """Workgroup barrier for LDS hand-offs. Raw rocdl: gpu.barrier (and FlyDSL's
    cluster_barrier) also waits every load counter, which empties the weight
    queue; this waits the LDS counter only, so weight loads stay in flight."""
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)


@flyc.jit
def launch_mxfp8_fullm_gemm(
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
    ks: Constexpr[int],
    cn: Constexpr[int],
    nb: Constexpr[int],
    wn: Constexpr[int],
    wk: Constexpr[int],
    D: Constexpr[int],
    u: Constexpr[int] = 0,
):
    err = fullm_config_error(N, K, tile_m, ks, cn, nb, wn, wk, D, u)
    if err is not None:
        raise ValueError(f"mxfp8_fullm_gemm: {err}")
    NBLK = N // 16
    mbt = tile_m // 16
    nbw = nb // wn
    W = wn * wk
    block = W * WAVE
    runs = fullm_rank_steps(K, ks, u)
    A_ROW = A_KC + A_PAD
    A_STAGE = tile_m * A_ROW
    SLOTS, SA_OFF, SB_OFF, _, lds_bytes = fullm_lds_layout(N, K, tile_m, ks, nb, wk, u)
    sa_opsel = mbt % 2 == 0
    n_slices = NBLK // nb
    TILE_F = tile_m * nb * 4  # float4s of a workgroup tile
    PLANE = tile_m * nb * T_ROW  # bytes of one partial plane in LDS
    nthr = W * WAVE

    def share(r):
        """(first float4, float4s) of rank r's share of the tile in the balanced
        split: r * TILE_F // ks onwards, so the shares differ by at most one
        float4 when ks does not divide the tile (ks 3)."""
        lo = r * TILE_F // ks
        return lo, (r + 1) * TILE_F // ks - lo

    def share_it(r):
        return (share(r)[1] + nthr - 1) // nthr

    tile_it = (TILE_F + nthr - 1) // nthr
    slab_f = n_slices * ks * TILE_F
    kernel_name = (
        f"mxfp8_fullm_gemm_gfx1250_n{N}_k{K}_t{tile_m}_ks{ks}_cn{cn}_nb{nb}"
        f"_wn{wn}_wk{wk}_d{D}" + (f"_u{u}" if u else "")
    )

    @flyc.kernel(name=kernel_name, known_block_size=[block, 1, 1])
    def kernel_fullm(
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
        bid_x, bid_y, _ = fx.block_idx
        ns = fx.Int32(bid_x)  # N slice
        kr = fx.Int32(bid_y)  # K rank
        wave = rocdl.readfirstlane(T.i32, tid // WAVE)
        lane = tid % WAVE
        lane16 = lane % 16
        kgrp = lane // 16
        wi_n = wave % wn
        wi_k = wave // wn
        g0 = ns * nb  # first 16-column block of the workgroup
        grp0 = g0 // 2
        slab_buf = ptr_buf_tensor(
            arg_slab, fx.Float32, unit_elems=4, num_records_bytes=fx.Int32(slab_f * 16)
        )

        arena = fx.SharedAllocator(static=False)
        arena.allocate(lds_bytes)
        base_ptr = arena.base_ptr
        lds_idx = fx.Int64(fx.ptrtoint(base_ptr))
        lds_load_b128, lds_store_b128 = make_lds_copy_ops(128)
        lds_load_b32, _ = make_lds_copy_ops(32)

        if const_expr(cn > 1):
            mcast = (fx.Int32((1 << cn) - 1) << (kr * cn)).ir_value()
        else:
            mcast = 0

        def tdm_2d(g_base, g_off, rows, cols, g_stride, lds_off, lds_row, oob, mask):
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
                        fx.add_offset(base_ptr, lds_off),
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

        gA = fx.recast_iter(fx.Int8, arg_a)
        gSA = fx.recast_iter(fx.Int8, arg_as)
        gSB = fx.recast_iter(fx.Int8, arg_ws)
        b_buf = ptr_buf_tensor(
            arg_w, fx.Int32, unit_elems=4, num_records_bytes=fx.Int32(N * K)
        )
        out_buf = ptr_buf_tensor(
            arg_out, fx.Int32, unit_elems=2, num_records_bytes=i32_m * (N * 2)
        )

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

        # Stores are masked by the buffer bounds (rows past M, lanes past a share
        # are given an out-of-range index), so the epilogue has no branches and
        # its loads issue back to back.
        OOB8 = 0x0FFFFFFF  # an 8-byte unit index past any output
        OOB16 = 0x07FFFFFF  # a 16-byte unit index past the slab

        def f_addr(f):
            # float4 f of the tile -> LDS byte offset in a plane, tile layout
            # [mi][block][row 16][16 FP32 + pad]
            return (f // 4) * T_ROW + (f % 4) * 16

        def plane_sum(f):
            tot = None
            for w in range_constexpr(wk):
                part = Vec(lds_load_b128(lds_idx, w * PLANE + f_addr(f))).bitcast(
                    fx.Float32
                )
                tot = part if tot is None else tot + part
            return tot

        def thread_f(base, i, count):
            # the thread's i-th float4 of [base, base + count) and whether it
            # exists (count need not fill the last round); clamped into the tile
            f = base + i * nthr + tid
            if const_expr(count % nthr == 0):
                return f, None
            ok = (i * nthr + tid) < count
            return ok.select(f, fx.Int32(0)), ok

        def masked(idx, ok, oob):
            return idx if ok is None else ok.select(idx, fx.Int32(oob))

        def out_index(f, ok):
            # f -> (tile = mi * nb + j, row 16, column quad) -> 4-bf16 unit
            tile = f // 64
            r16 = (f // 4) % 16
            q = f % 4
            row = (tile // nb) * 16 + r16
            idx = (row * N + (g0 + tile % nb) * 16 + q * 4) // 4
            return masked(idx, ok, OOB8)

        def store_out(f, ok, tot):
            buf_copy_store(
                out_buf,
                out_index(f, ok),
                tot.to(fx.BFloat16).bitcast(fx.Int32),
                fx.Int32,
                2,
            )

        def cluster_signal():
            if wave == 0:
                rocdl.s_barrier_signal(cluster.CLUSTER_BARRIER_ID)

        def cluster_wait():
            rocdl.s_barrier_wait(cluster.CLUSTER_BARRIER_ID)

        def release_and_signal():
            # this workgroup's slab stores are visible, then it signals
            rocdl.s_wait_storecnt(0)
            rocdl.s_barrier_signal(-1)
            rocdl.s_barrier_wait(-1)
            cluster_signal()

        def body(ks0, steps, role):
            # ks0: first K step of the rank (int, or the balanced split's runtime
            # value), steps: its K steps; role: "rs" (balanced, reduce-scatter),
            # "pub" (uneven: publishes its whole partial early) or "red" (uneven:
            # adds the publisher's partial and writes the tile)
            n_it = steps // wk
            n_chunks = steps // 4
            sa_row = steps * 4
            sb_row = steps * 128
            if const_expr(role == "red"):
                cluster_signal()  # nothing to publish; the publisher waits on it
            # ---- the rank's activation slice (multicast over the cn ranks of
            # this K range), its scales and the workgroup's weight scales -> LDS
            # by TDM; scales first, so the chunk fences below cover them ----
            if wave == W - 1:
                tdm_2d(
                    gSA,
                    fx.Int64(ks0 * 4),
                    tile_m,
                    sa_row,
                    K // 32,
                    SA_OFF,
                    sa_row,
                    i32_m,
                    mcast,
                )
            if wave == (W - 2) % W:
                tdm_2d(
                    gSB,
                    fx.Int64(grp0) * fx.Int64(K) + fx.Int64(ks0 * 128),
                    nb // 2 + 1,
                    sb_row,
                    K,
                    SB_OFF,
                    sb_row,
                    fx.Int32(N // 32) - grp0,
                    0,
                )
            issued = [[] for _ in range(W)]  # trace time: each wave's chunks

            def issue_chunk(c):
                # chunk c -> slot c % SLOTS, by wave c % W
                issued[c % W].append(c)
                if wave == c % W:
                    tdm_2d(
                        gA,
                        fx.Int64(ks0 * WMMA_K + c * A_KC),
                        tile_m,
                        A_KC,
                        i32_lda,
                        (c % SLOTS) * A_STAGE,
                        A_ROW,
                        i32_m,
                        mcast,
                    )

            for c in range_constexpr(min(SLOTS, n_chunks)):
                issue_chunk(c)

            def chunk_fence(c):
                # each wave waits until its activation chunks up to c (and the
                # scales issued before them) have landed, then the workgroup
                # syncs; weight loads stay in flight
                for w_ in range_constexpr(W):
                    later = len([x for x in issued[w_] if x > c])
                    if wave == w_:
                        tdm_ops.tensor_wait(later)
                _lds_barrier()

            def refill(chunks):
                # every wave of every rank sharing the slots by multicast has
                # read these chunks: reuse their slots for the chunks SLOTS on
                _lds_barrier()
                if const_expr(cn > 1):
                    cluster_signal()
                    cluster_wait()
                for c in chunks:
                    issue_chunk(c + SLOTS)

            kstep0 = ks0 + wi_k  # first global K step of this wave

            def load(it):
                # weight fragments of K step kstep0 + wk * it for the wave's blocks
                frags = []
                for jl in range_constexpr(nbw):
                    g = g0 + wi_n * nbw + jl
                    boff = g * K + (kstep0 + it * wk) * 128 + lane
                    frags.append(
                        [
                            buf_copy_load(
                                b_buf,
                                boff + jj * 32,
                                fx.Int32,
                                4,
                                cache_modifier=CPOL_NT,
                            )
                            for jj in range_constexpr(4)
                        ]
                    )
                return frags

            def compute(it, frags, acc):
                s = wi_k + it * wk  # K step inside the rank
                sbs = []
                for jl in range_constexpr(nbw):
                    g = g0 + wi_n * nbw + jl
                    sbs.append(
                        lds_load_b32(
                            lds_idx,
                            SB_OFF
                            + (g // 2 - grp0) * sb_row
                            + s * 128
                            + ((g % 2) * 16 + lane16) * 4,
                        )[0]
                    )
                bts = [_rmem(_cat16(f)) for f in frags]
                for mi in range_constexpr(mbt):
                    base = (
                        ((s // 4) % SLOTS) * A_STAGE
                        + (mi * 16 + lane16) * A_ROW
                        + (s % 4) * 128
                        + kgrp * 16
                    )
                    af = _rmem(
                        _cat16(
                            [
                                Vec(lds_load_b128(lds_idx, base + 32 * jj))
                                for jj in range_constexpr(4)
                            ]
                        )
                    )
                    if const_expr(sa_opsel):
                        row = (mi // 2) * 32 + lane
                    else:
                        row = mi * 16 + lane16
                    sa = lds_load_b32(lds_idx, SA_OFF + row * sa_row + s * 4)[0]
                    for jl in range_constexpr(nbw):
                        fx.gemm(
                            atoms[mi % 2 if sa_opsel else 0],
                            acc[mi][jl],
                            bts[jl],
                            af,
                            acc[mi][jl],
                            scale_a=sbs[jl],
                            scale_b=sa,
                        )

            acc = []
            for mi in range_constexpr(mbt):
                row_acc = []
                for jl in range_constexpr(nbw):
                    a_ = fx.make_rmem_tensor(8, fx.Float32)
                    a_.store(fx.full(8, 0.0, fx.Float32))
                    row_acc.append(a_)
                acc.append(row_acc)

            fenced = -1  # last activation chunk fenced
            inflight = [load(it) for it in range_constexpr(min(D, n_it))]
            rocdl.sched_barrier(0)
            for it in range_constexpr(n_it):
                # the chunk holding the last K step any wave computes this round
                need = (it * wk + wk - 1) // 4
                if const_expr(need > fenced):
                    chunk_fence(need)
                    fenced = need
                st = inflight.pop(0)
                if const_expr(it + D < n_it):
                    inflight.append(load(it + D))
                    rocdl.sched_barrier(0)
                compute(it, st, acc)
                done = [c for c in range(n_chunks - SLOTS) if (4 * c + 3) // wk == it]
                if const_expr(done):
                    refill(done)

            peer = []
            if const_expr(role == "red"):
                # the publisher finished its shorter run earlier: wait for it
                # and fetch its partial while the planes are written
                cluster_wait()
                for i in range_constexpr(tile_it):
                    f, _ = thread_f(0, i, TILE_F)
                    peer.append(
                        Vec(
                            buf_copy_load(
                                slab_buf,
                                ns * TILE_F + f,
                                fx.Float32,
                                4,
                                cache_modifier=CPOL_NT,
                            )
                        )
                    )

            # ---- the wk partials -> LDS planes (over the activation) ----
            _lds_barrier()
            for mi in range_constexpr(mbt):
                for jl in range_constexpr(nbw):
                    v = Vec(acc[mi][jl].load())
                    tile = mi * nb + wi_n * nbw + jl
                    off = wi_k * PLANE + (tile * 16 + lane16) * T_ROW + kgrp * 32
                    lds_store_b128(
                        lds_idx, off, v.shuffle(v, [0, 1, 2, 3]).bitcast(fx.Int32)
                    )
                    lds_store_b128(
                        lds_idx,
                        off + 16,
                        v.shuffle(v, [4, 5, 6, 7]).bitcast(fx.Int32),
                    )
            _lds_barrier()

            if const_expr(role == "pub"):
                for i in range_constexpr(tile_it):
                    f, ok = thread_f(0, i, TILE_F)
                    buf_copy_store(
                        slab_buf,
                        masked(ns * TILE_F + f, ok, OOB16),
                        plane_sum(f),
                        fx.Float32,
                        4,
                        cache_modifier=0,
                    )
                release_and_signal()
                cluster_wait()
            elif const_expr(role == "red"):
                for i in range_constexpr(tile_it):
                    f, ok = thread_f(0, i, TILE_F)
                    store_out(f, ok, plane_sum(f) + peer[i])
            else:
                run_rs()

        def slab_index(r, f):
            return (ns * ks + r) * TILE_F + f

        def run_rank(r):
            # ---- balanced split: the other ranks' shares -> slab, own share
            # kept; after the barrier each rank sums its share in rank order ----
            if const_expr(ks > 1):
                for d in range_constexpr(1, ks):
                    o = (r + d) % ks
                    for i in range_constexpr(share_it(o)):
                        f, ok = thread_f(share(o)[0], i, share(o)[1])
                        buf_copy_store(
                            slab_buf,
                            masked(slab_index(r, f), ok, OOB16),
                            plane_sum(f),
                            fx.Float32,
                            4,
                            cache_modifier=0,
                        )
            mine = [
                plane_sum(thread_f(share(r)[0], i, share(r)[1])[0])
                for i in range_constexpr(share_it(r))
            ]
            if const_expr(ks > 1):
                release_and_signal()
                cluster_wait()
            parts = []
            for i in range_constexpr(share_it(r)):
                f = thread_f(share(r)[0], i, share(r)[1])[0]
                row_parts = []
                for rr in range_constexpr(ks):
                    if const_expr(rr == r):
                        row_parts.append(mine[i])
                    else:
                        row_parts.append(
                            Vec(
                                buf_copy_load(
                                    slab_buf,
                                    slab_index(rr, f),
                                    fx.Float32,
                                    4,
                                    cache_modifier=CPOL_NT,
                                )
                            )
                        )
                parts.append(row_parts)
            for i in range_constexpr(share_it(r)):
                f, ok = thread_f(share(r)[0], i, share(r)[1])
                tot = parts[i][0]
                for rr in range_constexpr(1, ks):
                    tot = tot + parts[i][rr]
                store_out(f, ok, tot)

        def run_rs():
            if const_expr(ks == 1):
                run_rank(0)
            else:
                for r_ in range_constexpr(ks):
                    if kr == r_:
                        run_rank(r_)

        if const_expr(u):
            if kr == 0:
                body(runs[0][0], runs[0][1], "red")
            else:
                body(runs[1][0], runs[1][1], "pub")
        else:
            body(kr * runs[0][1], runs[0][1], "rs")

    kernel_fullm(
        arg_a,
        arg_as,
        arg_w,
        arg_ws,
        arg_out,
        arg_slab,
        i32_m,
        i32_lda,
        value_attrs={"rocdl.cluster_dims": (f"{cn},{ks},1" if cn * ks > 1 else None)},
    ).launch(
        grid=(n_slices, ks, 1),
        block=(block, 1, 1),
        stream=stream,
        cluster=(cn, ks, 1) if cn * ks > 1 else None,
    )


launch_mxfp8_fullm_gemm.compile_hints["llvm_options"] = {
    "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
    "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
}
