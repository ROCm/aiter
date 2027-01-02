# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Pieces the fused_moe_onestage kernels (bf16, MXFP8, MXFP6) share: the clamped SwiGLU in f32 registers, the
atomic bf16 epilogue, the MX weight-scale repacking and the routing sort.

Routing sort (sort_routes): two FlyDSL launches with no device-wide wait and no state kept between calls.
    count    each workgroup counts SORT_R * 256 routes in an LDS histogram, adds it to the global counts and
             records each route's rank within its expert; it also zeroes `out`. The last workgroup to arrive
             (a ticket counter) scans the counts into padded block offsets.
    scatter  each route goes to its expert's run, then the padding slots of each expert's last block and the
             expert id of every block are written.
The output follows aiter moe_sorting: sorted_ids = token | slot << 24, padding (K << 24) | M; sorted weights by
position; one expert id per BM-row block; num_valid[0] = the padded row total. Routes whose expert id is outside
[0, E) are dropped. Above 1024 experts (rounded up to 256) aiter moe_sorting runs instead (out-of-range routes
then become weight-0 routes to expert 0).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.mxfp4_gemm_common import (
    global_typed_ptr,
    lds_typed_ptr,
    lds_vec_load,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    buf_copy_load,
    ptr_buf_tensor,
)
from aiter.ops.flydsl.kernels.tensor_shim import _to_raw as _raw

SWIGLU_ALPHA = 1.702
NEG_ALPHA_LOG2E = -SWIGLU_ALPHA * 1.4426950408889634


def swiglu4s(gv, uv, neg_lim):
    """Clamped SwiGLU (aiter ActivationType.Swiglu) of 4 gate / up values, as scalar f32 (VOP2) ops:
    h = g * sigmoid(alpha * g) * (u + 1), g clamped above, u on both sides.

    Raw rocdl.fmed3 / exp2 / rcp: packed f32 ops do not issue beside the other wave's MFMAs, and the fx math
    ops lower to a precise exp / division sequence.
    """
    lim = -neg_lim
    big = fx.Float32(-3.0e38)
    c = fx.Float32(NEG_ALPHA_LOG2E)
    one = fx.Float32(1.0)
    out = []
    for i in range(4):
        g = fx.Float32(
            rocdl.fmed3(T.f32, _raw(fx.Float32(gv[i])), _raw(big), _raw(lim))
        )
        u = fx.Float32(
            rocdl.fmed3(T.f32, _raw(fx.Float32(uv[i])), _raw(neg_lim), _raw(lim))
        )
        e = fx.Float32(rocdl.exp2(T.f32, _raw(g * c)))
        r = fx.Float32(rocdl.rcp(T.f32, _raw(e + one)))
        gr = g * r
        out.append(fx.fma(gr, u, gr))
    return out


def epilog_lds_bytes(BM, D):
    """LDS the epilogue's f32 staging tile takes: BM rows at a pitch of D + 4 dwords."""
    return BM * (D + 4) * 4


@flyc.jit
def atomic_bf16_epilog(
    lds_i32, accm, arg_out, arg_sids, arg_sw, m_row, wave, lane, i32_M, BM, D
):
    """out[token] += weight * Y for the BM rows of sorted block m_row / BM, as packed bf16 atomics.

    The workgroup has D / 64 waves (one per 64 output columns). accm[i][J]: the 4 f32 accumulators of
    wave `wave` for rows 16i + 4 * (lane / 16) .. + 3, column 64 * wave + 16J + lane % 16. They are staged
    through LDS (pitch D + 4 dwords: rows four dwords apart in bank, so neither the column writes nor the row
    reads conflict), then thread (m, n) of (D / 32) x 32 takes rows m * BM / (D / 32) .. and column pairs
    2n + 64s. Its sorted ids and weights are contiguous and are read as dwordx4 before any LDS read; every
    load is issued before the guarded atomics.
    """
    assert D % 64 == 0
    m_groups = D // 32  # threads (64 per wave, D / 64 waves) in groups of 32 column-pair lanes
    M_REPS = BM // m_groups
    n_per_wave = 64
    num_acc_n = n_per_wave // 16
    s_count = D // 64
    pitch = D + 4
    U = min(4, M_REPS)  # ids / weights per load (dwordx4, or x2 for the D 512 half block)
    assert M_REPS % U == 0 and U in (2, 4)
    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)
    stage = lds_typed_ptr(lds_i32, T.f32)
    tx = fx.Int32(gpu.thread_id("x"))
    m_lane = tx // fx.Int32(32)
    col_start = (tx % fx.Int32(32)) * fx.Int32(2)

    # ids / weights: rows m_row .. m_row + BM - 1 are always inside the sorted arrays (the kernels exit above
    # num_valid); out: its real extent, so a token id out of range drops the atomic
    sids4 = ptr_buf_tensor(
        arg_sids, fx.Int32, unit_elems=U, num_records_bytes=fx.Int64(0x7FFFFFF0)
    )
    sw4 = ptr_buf_tensor(
        arg_sw, fx.Int32, unit_elems=U, num_records_bytes=fx.Int64(0x7FFFFFF0)
    )
    out2 = ptr_buf_tensor(
        arg_out,
        fx.BFloat16,
        unit_elems=2,
        num_records_bytes=fx.Int64(i32_M) * fx.Int64(D * 2),
    )
    atomic_bf16x2 = fx.make_copy_atom(
        fx.rocdl.BufferAtomicPkAdd(fx.BFloat16), fx.BFloat16
    )

    packed = []
    weight = []
    q0 = (m_row + m_lane * fx.Int32(M_REPS)) // fx.Int32(U)
    for q in range_constexpr(M_REPS // U):
        pv = buf_copy_load(sids4, q0 + fx.Int32(q), fx.Int32, U)
        wv4 = buf_copy_load(sw4, q0 + fx.Int32(q), fx.Int32, U)
        for k in range_constexpr(U):
            packed.append(fx.Int32(pv[k]))
            weight.append(fx.Int32(wv4[k]).bitcast(fx.Float32))

    for i in range_constexpr(BM // 16):
        row_base = fx.Int32(i * 16) + lane_div_16 * fx.Int32(4)
        for J in range_constexpr(num_acc_n):
            col = wave * fx.Int32(n_per_wave) + fx.Int32(J * 16) + lane_mod_16
            vec = Vec(accm[i][J])
            for v in range_constexpr(4):
                stage[(row_base + fx.Int32(v)) * fx.Int32(pitch) + col] = fx.Float32(
                    vec[v]
                )

    gpu.barrier()

    pks = []
    for mr in range_constexpr(M_REPS):
        row = m_lane * fx.Int32(M_REPS) + fx.Int32(mr)
        wv = Vec.from_elements([weight[mr], weight[mr]], fx.Float32)
        prow = []
        for s in range_constexpr(s_count):
            v2 = Vec(
                lds_vec_load(
                    lds_i32,
                    (row * fx.Int32(pitch) + col_start + fx.Int32(s * 64))
                    * fx.Int32(4),
                    Vec.make_type(2, fx.Float32),
                    fx.Float32,
                    align=8,
                )
            )
            prow.append((v2 * wv).to(fx.BFloat16))
        pks.append(prow)

    # Every id / weight load is done long since: wait for them once here, so the waits at the joins of the
    # guarded atomics below do not count the atomics in flight.
    rocdl.s_waitcnt(vmcnt=0)
    for mr in range_constexpr(M_REPS):
        token = packed[mr] & fx.Int32(0x00FFFFFF)
        if token < i32_M:
            pair0 = (token * fx.Int32(D) + col_start) // fx.Int32(2)
            for s in range_constexpr(s_count):
                frag = fx.make_rmem_tensor(2, fx.BFloat16)
                frag.store(pks[mr][s])
                fx.copy(
                    atomic_bf16x2,
                    frag,
                    fx.slice(out2, (pair0 + fx.Int32(s * 32), None)),
                )


def repack_w1s(w1s):
    """MX scales of w1 [E, 2I, D/32] -> [E, C, wave NW, lane (g, r16), gate|up, ni, ks] bytes, NW = D / 64 waves
    and chunks of TILE_I = 32 * NW (128 at D 256, 256 at D 512): lane (g, r16) of wave w at chunk c needs row
    c*TILE_I + w*32 + ni*16 + r16 (gate, and + I for up), K block ks*4 + g. 2 * 2 * KS1 bytes per lane per
    chunk (KS1 = D / 128), byte ni*KS1 + ks of the gate (then up) dwords the MFMA's opsel_a.
    """
    E, two_i, nb = w1s.shape
    D = nb * 32
    assert D in (256, 512)
    NW, KS1 = D // 64, D // 128
    tile_i = 32 * NW
    assert two_i % (2 * tile_i) == 0
    C = two_i // (2 * tile_i)
    t = w1s.reshape(E, 2, C, NW, 2, 16, KS1, 4)  # E, gu, c, w, ni, r16, ks, g
    return t.permute(0, 2, 3, 7, 5, 1, 4, 6).contiguous()


def repack_w2s(w2s):
    """MX scales of w2 [E, D, I/32] -> [E, C, wave NW, k2, lane (g, r16), ni] bytes, NW = D / 64 waves, chunks of
    TILE_I = 32 * NW, KS2 = TILE_I / 128 K steps per chunk: lane (g, r16) of wave w at chunk c, step k2 needs
    row w*64 + ni*16 + r16, K block (c*KS2 + k2)*4 + g. One dword per lane per step, byte ni the MFMA's opsel_b."""
    E, D, nb = w2s.shape
    assert D in (256, 512)
    NW = D // 64
    KS2 = 32 * NW // 128
    assert nb % (4 * KS2) == 0
    C = nb // (4 * KS2)
    t = w2s.reshape(E, NW, 4, 16, C, KS2, 4)  # E, w, ni, r16, c, k2, g
    return t.permute(0, 4, 1, 5, 6, 3, 2).contiguous()


SORT_R = 16  # routes per thread in the count kernel
SORT_MAX_EXPERTS = 1024


@functools.cache
def compile_sort(E, K, BM, NE):
    """The two sort launches for E experts (a multiple of 256, <= 1024), top-K routes and BM-row blocks; routes
    with ids outside [0, NE) are dropped."""
    assert E % 256 == 0 and E <= SORT_MAX_EXPERTS and NE <= E
    EPT = E // 256  # experts per thread in the scan
    tag = f"e{E}_ne{NE}_k{K}_bm{BM}"

    @fx.struct
    class CountLds:
        raw: fx.Array[fx.Uint8, (SORT_MAX_EXPERTS + 512 + 4) * 4, 16]

    def valid(e):
        # one unsigned compare: negative ids wrap above NE
        return fx.Uint32(e) < fx.Uint32(NE)

    @flyc.kernel(
        name=f"fused_moe_onestage_sort_count_{tag}", known_block_size=[256, 1, 1]
    )
    def kcount(
        arg_ids: fx.Int64,
        arg_rank: fx.Int64,
        arg_cnt: fx.Int64,
        i32_n: fx.Int32,
        arg_out: fx.Int64,
        i32_u: fx.Int32,
        i32_nz: fx.Int32,
        i32_nwg: fx.Int32,
        arg_offs: fx.Int64,
        arg_nvalid: fx.Int64,
    ):
        lds_i32 = fx.Int32(
            fx.ptrtoint(fx.SharedAllocator().allocate(CountLds).peek().raw.ptr)
        )
        tx = fx.Int32(gpu.thread_id("x"))
        bx = fx.Int32(gpu.block_id("x"))
        hist = lds_typed_ptr(lds_i32, T.i32)
        for k in range_constexpr(EPT):
            hist[tx + fx.Int32(k * 256)] = fx.Int32(0)
        gpu.barrier()
        ids = global_typed_ptr(arg_ids, T.i32)
        nm1 = i32_n - fx.Int32(1)
        es, lrs, oks = [], [], []
        for k in range_constexpr(SORT_R):
            j = bx * fx.Int32(256 * SORT_R) + fx.Int32(k * 256) + tx
            e = fx.Int32(ids[(j < i32_n).select(j, nm1)])
            ok = (j < i32_n) & valid(e)
            es.append(ok.select(e, fx.Int32(0)))
            oks.append(ok)
        for k in range_constexpr(SORT_R):
            inc = oks[k].select(fx.Int32(1), fx.Int32(0))
            p = lds_typed_ptr(lds_i32, T.i32, byte_offset=es[k] * fx.Int32(4))
            lrs.append(
                fx.Int32(fx.atomic_add(p, inc, syncscope=fx.rocdl.SyncScope.Workgroup))
            )
        # zero the output while the LDS atomics drain
        z4 = fx.full(4, 0, fx.Int32)
        for k in range(i32_nz):
            u = (fx.Int32(k) * i32_nwg + bx) * fx.Int32(256) + tx
            if u < i32_u:
                fx.ptr_store(
                    Vec(z4),
                    global_typed_ptr(
                        arg_out, T.i32, align=16, byte_offset=fx.Int64(u) * fx.Int64(16)
                    ),
                )
        gpu.barrier()
        for k in range_constexpr(EPT):
            idx = tx + fx.Int32(k * 256)
            c = fx.Int32(hist[idx])
            if c > fx.Int32(0):
                gp = global_typed_ptr(
                    arg_cnt, T.i32, byte_offset=fx.Int64(idx) * fx.Int64(4)
                )
                hist[idx] = fx.Int32(
                    fx.atomic_add(gp, c, syncscope=fx.rocdl.SyncScope.Agent)
                )
        gpu.barrier()
        rank = global_typed_ptr(arg_rank, T.i32)
        for k in range_constexpr(SORT_R):
            if oks[k]:
                j = bx * fx.Int32(256 * SORT_R) + fx.Int32(k * 256) + tx
                rank[j] = fx.Int32(hist[es[k]]) + lrs[k]
        # arrival ticket (cnt[E]): the last workgroup scans the counts
        flag = lds_typed_ptr(
            lds_i32, T.i32, byte_offset=fx.Int32((SORT_MAX_EXPERTS + 512) * 4)
        )
        if tx == fx.Int32(0):
            tp = global_typed_ptr(arg_cnt, T.i32, byte_offset=fx.Int64(E * 4))
            flag[0] = fx.Int32(
                fx.atomic_add(tp, fx.Int32(1), syncscope=fx.rocdl.SyncScope.Agent)
            )
        gpu.barrier()
        if fx.Int32(flag[0]) == i32_nwg - fx.Int32(1):
            cs, nbs = [], []
            tot = fx.Int32(0)
            for k in range_constexpr(EPT):
                e = tx * fx.Int32(EPT) + fx.Int32(k)
                gp = global_typed_ptr(
                    arg_cnt, T.i32, byte_offset=fx.Int64(e) * fx.Int64(4)
                )
                # device-scope read of the other workgroups' sums
                c = fx.Int32(
                    fx.atomic_add(gp, fx.Int32(0), syncscope=fx.rocdl.SyncScope.Agent)
                )
                nb = (c + fx.Int32(BM - 1)) // fx.Int32(BM)
                cs.append(c)
                nbs.append(nb)
                tot = tot + nb if k else nb
            buf = [
                lds_typed_ptr(
                    lds_i32, T.i32, byte_offset=fx.Int32(SORT_MAX_EXPERTS * 4)
                ),
                lds_typed_ptr(
                    lds_i32, T.i32, byte_offset=fx.Int32((SORT_MAX_EXPERTS + 256) * 4)
                ),
            ]
            buf[0][tx] = tot
            gpu.barrier()
            v = tot
            for s in range_constexpr(8):
                d = 1 << s
                src, dst = buf[s % 2], buf[(s + 1) % 2]
                o = fx.Int32(src[(tx >= fx.Int32(d)).select(tx - fx.Int32(d), tx)])
                v = v + (tx >= fx.Int32(d)).select(o, fx.Int32(0))
                dst[tx] = v
                gpu.barrier()
            off = v - tot
            offs = global_typed_ptr(arg_offs, T.i32)
            for k in range_constexpr(EPT):
                e = tx * fx.Int32(EPT) + fx.Int32(k)
                offs[e] = off
                offs[e + fx.Int32(E)] = cs[k]
                off = off + nbs[k]
            if tx == fx.Int32(255):
                global_typed_ptr(arg_nvalid, T.i32)[0] = v * fx.Int32(BM)

    @flyc.kernel(
        name=f"fused_moe_onestage_sort_scatter_{tag}", known_block_size=[256, 1, 1]
    )
    def kscatter(
        arg_ids: fx.Int64,
        arg_w: fx.Int64,
        arg_rank: fx.Int64,
        arg_offs: fx.Int64,
        arg_sids: fx.Int64,
        arg_sw: fx.Int64,
        arg_sexp: fx.Int64,
        i32_n: fx.Int32,
        i32_m: fx.Int32,
        i32_g: fx.Int32,
    ):
        tx = fx.Int32(gpu.thread_id("x"))
        bx = fx.Int32(gpu.block_id("x"))
        if bx < i32_g:
            j = bx * fx.Int32(256) + tx
            if j < i32_n:
                e = fx.Int32(global_typed_ptr(arg_ids, T.i32)[j])
                if valid(e):
                    r = fx.Int32(global_typed_ptr(arg_rank, T.i32)[j])
                    w = fx.Float32(global_typed_ptr(arg_w, T.f32)[j])
                    pos = (
                        fx.Int32(global_typed_ptr(arg_offs, T.i32)[e]) * fx.Int32(BM)
                        + r
                    )
                    global_typed_ptr(arg_sids, T.i32)[pos] = (j // fx.Int32(K)) | (
                        (j % fx.Int32(K)) << fx.Int32(24)
                    )
                    global_typed_ptr(arg_sw, T.f32)[pos] = w
        else:
            # thread (e, s): padding slot s of expert e's last block, and expert ids of blocks s, s + BM, ...
            t = (bx - i32_g) * fx.Int32(256) + tx
            e = t // fx.Int32(BM)
            s = t % fx.Int32(BM)
            if e < fx.Int32(E):
                offs = global_typed_ptr(arg_offs, T.i32)
                o = fx.Int32(offs[e])
                c = fx.Int32(offs[e + fx.Int32(E)])
                nb = (c + fx.Int32(BM - 1)) // fx.Int32(BM)
                rem = c % fx.Int32(BM)
                # nested: both are runtime values, and `and` on them would not branch in the IR
                if rem != fx.Int32(0):  # noqa: SIM102
                    if s >= rem:
                        pos = (o + nb - fx.Int32(1)) * fx.Int32(BM) + s
                        global_typed_ptr(arg_sids, T.i32)[pos] = i32_m | fx.Int32(
                            K << 24
                        )
                        global_typed_ptr(arg_sw, T.f32)[pos] = fx.Float32(0.0)
                if s < nb:
                    sexp = global_typed_ptr(arg_sexp, T.i32)
                    for i in range((nb - s + fx.Int32(BM - 1)) // fx.Int32(BM)):
                        sexp[o + s + fx.Int32(i) * fx.Int32(BM)] = e

    @flyc.jit
    def run(
        arg_ids: fx.Int64,
        arg_w: fx.Int64,
        arg_rank: fx.Int64,
        arg_cnt: fx.Int64,
        arg_offs: fx.Int64,
        arg_sids: fx.Int64,
        arg_sw: fx.Int64,
        arg_sexp: fx.Int64,
        arg_nvalid: fx.Int64,
        arg_out: fx.Int64,
        i32_n: fx.Int32,
        i32_m: fx.Int32,
        i32_u: fx.Int32,
        i32_nz: fx.Int32,
        i32_g1: fx.Int32,
        i32_g3: fx.Int32,
        i32_g3b: fx.Int32,
        stream: fx.Stream,
    ):
        kcount(
            arg_ids,
            arg_rank,
            arg_cnt,
            i32_n,
            arg_out,
            i32_u,
            i32_nz,
            i32_g1,
            arg_offs,
            arg_nvalid,
        ).launch(grid=(fx.Int64(i32_g1), 1, 1), block=(256, 1, 1), stream=stream)
        kscatter(
            arg_ids,
            arg_w,
            arg_rank,
            arg_offs,
            arg_sids,
            arg_sw,
            arg_sexp,
            i32_n,
            i32_m,
            i32_g3,
        ).launch(
            grid=(fx.Int64(i32_g3 + i32_g3b), 1, 1), block=(256, 1, 1), stream=stream
        )

    return run


def sort_routes(topk_ids, topk_weight, NE, BM, out, stream):
    """Sort the routes of topk_ids [M, K] int32 (weights topk_weight [M, K] f32) over NE experts into BM-row
    blocks, and zero out [M, D] bf16. Returns (sorted_ids, sorted_weights, sorted_experts, num_valid), see the
    module docstring."""
    M, K = topk_ids.shape
    dev = topk_ids.device
    # each of the scan's 256 threads takes E / 256 experts: E rounded up (the extra experts get no routes)
    E = -(-NE // 256) * 256
    if E > SORT_MAX_EXPERTS:
        from aiter.fused_moe import moe_sorting

        # moe_sorting takes ids in [0, NE) only: an out-of-range route becomes expert 0 with weight 0
        bad = (topk_ids < 0) | (topk_ids >= NE)
        topk_ids = topk_ids.masked_fill(bad, 0)
        topk_weight = topk_weight.masked_fill(bad, 0.0)
        sids, sw, sexp, nvalid, _ = moe_sorting(
            topk_ids, topk_weight, NE, out.shape[1], out.dtype, BM, output=out
        )  # zeroes out
        return sids, sw, sexp, nvalid
    N = M * K
    i32 = torch.int32
    nblk = N // BM + E + 1
    cnt = torch.zeros(E + 1, dtype=i32, device=dev)  # expert counts, arrival ticket
    rank = torch.empty(N, dtype=i32, device=dev)
    offs = torch.empty(2 * E, dtype=i32, device=dev)
    sids = torch.empty(nblk * BM, dtype=i32, device=dev)
    sw = torch.empty(nblk * BM, dtype=torch.float32, device=dev)
    sexp = torch.empty(nblk, dtype=i32, device=dev)
    nvalid = torch.empty(1, dtype=i32, device=dev)
    g1 = (N + 256 * SORT_R - 1) // (256 * SORT_R)
    u = out.numel() * out.element_size() // 16
    nz = (u + g1 * 256 - 1) // (g1 * 256)
    g3 = (N + 255) // 256
    g3b = (E * BM + 255) // 256
    _run_compiled(
        compile_sort(E, K, BM, NE),
        topk_ids.data_ptr(),
        topk_weight.data_ptr(),
        rank.data_ptr(),
        cnt.data_ptr(),
        offs.data_ptr(),
        sids.data_ptr(),
        sw.data_ptr(),
        sexp.data_ptr(),
        nvalid.data_ptr(),
        out.data_ptr(),
        int(N),
        int(M),
        int(u),
        int(nz),
        int(g1),
        int(g3),
        int(g3b),
        stream,
    )
    return sids, sw, sexp, nvalid
