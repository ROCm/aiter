# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Graph-safe pure-FlyDSL front-end for MegaMoeTP BigM v2:

1. ``compile_bigm_v2_ag_quant``:
   - ``xl=True`` (``ar`` mode): local 1x32 MXFP4/MXFP8 quantization of replicated
     ``[T, D]`` BF16 input directly into device buffers (zero peer traffic).
   - ``xl=False`` (``ag_rs`` mode): fuses local 1x32 MX quantization + direct P2P
     AllGather of ``(x_q, x_scale, topk_ids, topk_weights)`` over ``SdmaComm``
     hipIpc peer arenas with wrap-safe monotonic device-resident epoch barriers.
2. ``compile_bigm_v2_sort``:
   - 3-pass pure-FlyDSL ``BM=64`` expert-major counting-sort (histogram -> prefix +
     tile-id & tail-pad emission -> scatter) with zero separate memset and zero
     host sync. Handles masked ``< 0`` / ``>= E`` slots, empty experts, skewed/hot
     experts, zero valid routes, and mutated CUDA graph replays.
"""

from __future__ import annotations

import functools
import hashlib
import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from ..communication_ops_utils import fence_acquire, fence_release
from ..kernels_common import ceildiv
from ..mxfp4_gemm_common import _e8m0_from_amax
from .common import (
    AUX_SC1,
    AUX_SYS,
    V4I,
    alive,
    amax,
    before,
    bf16x8_to_f32,
    bld,
    bst,
    fp4_pack,
    fp8x4_pack,
    g_add_agent,
    g_ld_sys,
    g_or_agent,
    g_st_sys,
    i32,
    lds_atomic_add,
    lds_ld_i32,
    lds_st,
    now,
    poll_sys_ge,
    rsrc,
    scales4,
    uni,
    uni64,
    wait_lgkm0,
    wait_vm,
)

__all__ = [
    "AG_CTRL_WORDS",
    "AG_FLAG_BYTES",
    "SORT_BLOCK_M",
    "SORT_MAX_EXPERTS",
    "compile_bigm_v2_ag_ids_sdma",
    "compile_bigm_v2_ag_quant",
    "compile_bigm_v2_sort",
    "max_sorted_tiles",
    "sort_scratch_words",
]

SORT_BLOCK_M = 64
SORT_MAX_EXPERTS = 2048
AG_GRID = 64
AG_NT = 256
SORT_GRID = 256
SORT_NT = 256
SORT_NW = SORT_NT // 64
MX_GROUP = 32

# ag_quant device-resident control words (in main ctrl persistent tail or dedicated ctrl)
AG_C_CNT = 0
AG_C_RDY = 32
AG_C_EPB = 64  # [AG_GRID] per-CTA monotonic epoch
AG_CTRL_WORDS = AG_C_EPB + AG_GRID
AG_FLAG_BYTES = 8 * 64  # [MAX_TP] 64B-aligned flag slots in hipIpc arena


def max_sorted_tiles(max_tokens: int, num_experts: int, topk: int) -> int:
    """Upper bound on BM=64 sorted tiles for ``(max_tokens, num_experts, topk)``."""
    return int(num_experts) + ceildiv(max(int(max_tokens), 1) * int(topk), SORT_BLOCK_M)


def sort_scratch_words(num_experts: int) -> int:
    """Int32 scratch words needed by ``compile_bigm_v2_sort`` (3 * num_experts)."""
    return 3 * ceildiv(int(num_experts), 64) * 64


def _src_digest() -> str:
    p = os.path.abspath(__file__)
    with open(p, "rb") as f:
        return hashlib.sha1(f.read(), usedforsecurity=False).hexdigest()[:8]


@functools.cache
def compile_bigm_v2_ag_ids_sdma(
    *,
    model_dim: int,
    topk: int,
    tp: int,
    a_dtype: str = "fp8",
    q_xq: int = 1,
    q_xs: int = 3,
    dev: int = 0,
):
    """Graph-safe ag_rs input AllGather:
    - Fires ONE contiguous MORI SDMA put per peer for ``x_q`` (on ``q_xq``) and
      ``x_scale`` (on ``q_xs``) from local arena slice ``rank * m`` (runs at full
      54+ GB/s/peer on copy engines, overlapping downstream routing sort!).
    - Scatters tiny ``(topk_ids, topk_weights)`` via coalesced CU P2P stores +
      wrap-safe monotonic device epoch exit barrier so routing sort starts in <5 us.
    """
    del dev
    is_fp8 = a_dtype == "fp8"
    if not is_fp8 and a_dtype != "fp4":
        raise ValueError(f"unsupported a_dtype={a_dtype!r}")
    x_row_b = model_dim if is_fp8 else (model_dim // 2)
    xs_row_b = model_dim // MX_GROUP

    put_ptr = None
    if tp > 1:
        from flydsl.compiler.extern_link import link_extern
        from flydsl.expr.extern import ffi

        from ....communication import sdma_bitcode

        put_ptr = link_extern(
            ffi(
                "cco_sdma_put_ptr_rsig__thread",
                ["uint64", "int32", "uint64", "uint64", "uint64", "int32"],
                "int32",
            ),
            bitcode_path=sdma_bitcode(),
        )

    kname = f"bigm_v2_agsdma_d{model_dim}_k{topk}_tp{tp}_{a_dtype}_q{q_xq}_{q_xs}_{_src_digest()}"

    @flyc.kernel(name=kname, known_block_size=[AG_NT, 1, 1])
    def kernel(
        pbases: fx.Int64,
        own_base: fx.Int64,
        dc: fx.Int64,
        off_xq: fx.Int64,
        off_xs: fx.Int64,
        off_ids: fx.Int64,
        off_tw: fx.Int64,
        off_agf: fx.Int64,
        ids_in: fx.Int64,
        tw_in: fx.Int64,
        ag_ctrl: fx.Int64,
        err_ptr: fx.Int64,
        rank: fx.Int32,
        m_rows: fx.Int32,
    ):
        tid = i32(gpu.thread_id("x"))
        bid = i32(gpu.block_id("x"))
        gtid = bid * i32(AG_NT) + tid
        stride = i32(AG_GRID * AG_NT)
        rpb = rsrc(pbases, tp * 8)

        # 1. Immediately fire MORI SDMA puts for x_q and x_scale (overlaps ids scatter + sort!)
        if const_expr(tp > 1):  # noqa: SIM102
            if (bid == i32(0)) & (tid < i32(tp)):  # noqa: SIM102
                if tid != rank:
                    pb_lane = fx.Int64(bld(rpb, tid * i32(8), 0, T.i64))
                    xq_b = fx.Int64(m_rows) * fx.Int64(x_row_b)
                    xs_b = fx.Int64(m_rows) * fx.Int64(xs_row_b)
                    xq_ro = fx.Int64(rank) * xq_b
                    xs_ro = fx.Int64(rank) * xs_b
                    put_ptr(
                        dc,
                        tid,
                        pb_lane + off_xq + xq_ro,
                        own_base + off_xq + xq_ro,
                        xq_b,
                        i32(q_xq),
                    )
                    put_ptr(
                        dc,
                        tid,
                        pb_lane + off_xs + xs_ro,
                        own_base + off_xs + xs_ro,
                        xs_b,
                        i32(q_xs),
                    )

        # 2. Scatter tiny topk_ids & topk_weights to own + peers (ring-rotated)
        n_rt = m_rows * i32(topk)
        rt_tot_b = fx.Int64(m_rows * i32(tp)) * fx.Int64(topk * 4)
        rt_dst_base = rank * n_rt
        rids_in = rsrc(ids_in, fx.Int64(n_rt) * fx.Int64(4))
        rtw_in = rsrc(tw_in, fx.Int64(n_rt) * fx.Int64(4))

        rot_bases = []
        for k_off in range_constexpr(tp):
            p_rot = (rank + i32(k_off)) % i32(tp)
            rot_bases.append(uni64(fx.Int64(bld(rpb, p_rot * i32(8), 0, T.i64))))
        rids_peers = [rsrc(rot_bases[k] + off_ids, rt_tot_b) for k in range(tp)]
        rtw_peers = [rsrc(rot_bases[k] + off_tw, rt_tot_b) for k in range(tp)]

        for idx_ in range(gtid, n_rt, stride):
            idx = i32(idx_)
            id_v = i32(bld(rids_in, idx * i32(4), 0, T.i32))
            tw_v = i32(bld(rtw_in, idx * i32(4), 0, T.i32))
            doff = (rt_dst_base + idx) * i32(4)
            for k_off in range_constexpr(tp):
                aux_p = AUX_SC1 if const_expr(k_off == 0) else AUX_SYS
                bst(id_v, rids_peers[k_off], doff, 0, aux_p)
                bst(tw_v, rtw_peers[k_off], doff, 0, aux_p)

        # 3. Exit peer barrier on ids/tw only (x_q / x_scale SDMA stays in flight across sort!)
        if const_expr(tp > 1):
            peer_bases = [
                uni64(fx.Int64(bld(rpb, i32(p * 8), 0, T.i64))) for p in range(tp)
            ]
            wait_vm(0)
            gpu.barrier()
            if tid == i32(0):
                ep_addr = ag_ctrl + fx.Int64((i32(AG_C_EPB) + bid) * i32(4))
                ep = g_ld_sys(ep_addr) + i32(1)
                cnt_addr = ag_ctrl + fx.Int64(AG_C_CNT * 4)
                rdy_addr = ag_ctrl + fx.Int64(AG_C_RDY * 4)
                if g_add_agent(cnt_addr, i32(1)) == i32(AG_GRID - 1):
                    g_st_sys(cnt_addr, i32(0))
                    fence_release(fx.rocdl.SyncScope.OneAs)
                    for p in range_constexpr(tp):
                        if i32(p) != rank:
                            g_st_sys(
                                peer_bases[p] + off_agf + fx.Int64(rank * i32(64)),
                                ep,
                            )
                    t0 = now()
                    bad = i32(0)
                    for p in range_constexpr(tp):
                        if i32(p) != rank:
                            f_addr = own_base + off_agf + fx.Int64(i32(p * 64))
                            cur = g_ld_sys(f_addr)
                            while before(cur, ep) & alive(t0):
                                rocdl.s_sleep(2)
                                cur = g_ld_sys(f_addr)
                            bad = bad | before(cur, ep).select(i32(1), i32(0))
                    if bad != i32(0):
                        g_or_agent(err_ptr, i32(1))
                    g_st_sys(rdy_addr, ep)
                else:
                    cur = poll_sys_ge(rdy_addr, ep)
                    if before(cur, ep):
                        g_or_agent(err_ptr, i32(1))
                g_st_sys(ep_addr, ep)
            gpu.barrier()
            fence_acquire(fx.rocdl.SyncScope.OneAs)

    @flyc.jit
    def launch(
        pbases: fx.Int64,
        own_base: fx.Int64,
        dc: fx.Int64,
        off_xq: fx.Int64,
        off_xs: fx.Int64,
        off_ids: fx.Int64,
        off_tw: fx.Int64,
        off_agf: fx.Int64,
        ids_in: fx.Int64,
        tw_in: fx.Int64,
        ag_ctrl: fx.Int64,
        err_ptr: fx.Int64,
        rank: fx.Int32,
        m_rows: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            pbases,
            own_base,
            dc,
            off_xq,
            off_xs,
            off_ids,
            off_tw,
            off_agf,
            ids_in,
            tw_in,
            ag_ctrl,
            err_ptr,
            rank,
            m_rows,
        ).launch(grid=(AG_GRID, 1, 1), block=(AG_NT, 1, 1), stream=stream)

    return launch


@functools.cache
def compile_bigm_v2_ag_quant(
    *,
    model_dim: int,
    topk: int,
    tp: int,
    a_dtype: str = "fp8",
    xl: bool = False,
    dev: int = 0,
):
    """Compile the graph-safe input quantization (+ P2P AllGather when ``xl=False``) kernel.

    When ``xl=True`` (``ar``): quantizes replicated ``x [T, D]`` locally into
    ``own_base + off_xq / off_xs`` (``m_rows = T``; ``ids``/``tw`` stay in caller buffers).
    When ``xl=False`` (``ag_rs``): quantizes local ``x [m, D]`` and writes
    ``(x_q, x_scale, ids, tw)`` at ``rank * m`` in own and all ``tp - 1`` peer arenas,
    ending with a wrap-safe monotonic device epoch peer barrier.
    """
    del dev
    is_fp8 = a_dtype == "fp8"
    if not is_fp8 and a_dtype != "fp4":
        raise ValueError(f"unsupported a_dtype={a_dtype!r}")
    if model_dim % 128 != 0:
        raise ValueError(f"model_dim={model_dim} must be a multiple of 128")

    g_per_row = model_dim // MX_GROUP  # multiple of 4 (128 cols = 4 groups)
    x_row_b = model_dim if is_fp8 else (model_dim // 2)
    xs_row_b = g_per_row
    max_norm = 448.0 if is_fp8 else 6.0
    kname = f"bigm_v2_agq_d{model_dim}_k{topk}_tp{tp}_{a_dtype}_{'xl' if xl else 'ag'}_{_src_digest()}"

    @flyc.kernel(name=kname, known_block_size=[AG_NT, 1, 1])
    def kernel(
        pbases: fx.Int64,
        off_xq: fx.Int64,
        off_xs: fx.Int64,
        off_ids: fx.Int64,
        off_tw: fx.Int64,
        off_agf: fx.Int64,
        x_in: fx.Int64,
        ids_in: fx.Int64,
        tw_in: fx.Int64,
        ag_ctrl: fx.Int64,
        err_ptr: fx.Int64,
        rank: fx.Int32,
        m_rows: fx.Int32,
    ):
        tid = i32(gpu.thread_id("x"))
        bid = i32(gpu.block_id("x"))
        lane = tid & i32(63)
        gtid = bid * i32(AG_NT) + tid
        stride = i32(AG_GRID * AG_NT)

        rpb = rsrc(pbases, tp * 8)
        peer_bases = [
            uni64(fx.Int64(bld(rpb, i32(p * 8), 0, T.i64))) for p in range(tp)
        ]
        # Ring-rotated peer bases [rank, (rank+1)%tp, ..., (rank+tp-1)%tp] so k=0 is
        # own rank (local AUX_SC1) and k>=1 spreads remote xGMI traffic without incast.
        rot_bases = []
        for k_off in range_constexpr(tp):
            p_rot = (rank + i32(k_off)) % i32(tp)
            rot_bases.append(uni64(fx.Int64(bld(rpb, p_rot * i32(8), 0, T.i64))))
        own_base = rot_bases[0]

        rx = rsrc(x_in, fx.Int64(m_rows) * fx.Int64(model_dim * 2))

        if const_expr(xl or tp == 1):
            rxq_own = rsrc(
                own_base + off_xq,
                fx.Int64(m_rows) * fx.Int64(x_row_b),
            )
            rxs_own = rsrc(
                own_base + off_xs,
                fx.Int64(m_rows) * fx.Int64(xs_row_b),
            )
            if const_expr(not xl):
                # tp == 1 ag_rs: copy ids/tw into arena for uniform downstream pointers
                n_rt = m_rows * i32(topk)
                rids_in = rsrc(ids_in, fx.Int64(n_rt) * fx.Int64(4))
                rtw_in = rsrc(tw_in, fx.Int64(n_rt) * fx.Int64(4))
                rids_dst = rsrc(own_base + off_ids, fx.Int64(n_rt) * fx.Int64(4))
                rtw_dst = rsrc(own_base + off_tw, fx.Int64(n_rt) * fx.Int64(4))
                for idx_ in range(gtid, n_rt, stride):
                    idx = i32(idx_)
                    bst(
                        i32(bld(rids_in, idx * i32(4), 0, T.i32)),
                        rids_dst,
                        idx * i32(4),
                        0,
                        AUX_SC1,
                    )
                    bst(
                        i32(bld(rtw_in, idx * i32(4), 0, T.i32)),
                        rtw_dst,
                        idx * i32(4),
                        0,
                        AUX_SC1,
                    )

            # Coalesced 4-lanes-per-MX32-group quant:
            # 64 lanes = 512 BF16 elems = 1024 B contiguous V4I load,
            # 512 B (fp8 V2I) or 256 B (fp4 i32) contiguous store, and 1 x 16B V4I scale store.
            total_v8 = m_rows * i32(model_dim // 8)
            for v_ in range(gtid, total_v8, stride):
                v = i32(v_)
                vals = bf16x8_to_f32(bld(rx, v * i32(16), 0, V4I))
                am = amax(vals)
                am = am.maximumf(am.shuffle_xor(i32(1), i32(64)))
                am = am.maximumf(am.shuffle_xor(i32(2), i32(64)))
                e8, _ = _e8m0_from_amax(am, max_norm=max_norm)
                e8 = fx.max(i32(e8), i32(1))
                qs = (e8 << i32(23)).bitcast(fx.Float32)

                if const_expr(is_fp8):
                    dv = fx.Vector.from_elements(
                        [fp8x4_pack(vals[0:4], qs), fp8x4_pack(vals[4:8], qs)],
                        fx.Int32,
                    )
                    bst(dv, rxq_own, v * i32(8), 0, AUX_SC1)
                else:
                    bst(fp4_pack(vals, qs), rxq_own, v * i32(4), 0, AUX_SC1)

                sc4 = scales4(e8 & i32(0xFF))
                sv = fx.Vector.from_elements(
                    [i32(rocdl.readlane(T.i32, sc4, i32(16 * q))) for q in range(4)],
                    fx.Int32,
                )
                if lane == i32(0):
                    bst(sv, rxs_own, v.shrui(i32(2)), 0, AUX_SC1)
        else:
            # ag_rs multi-GPU: 100% coalesced quant + ring-rotated P2P scatter to all tp peers
            tot_rows = m_rows * i32(tp)
            xq_tot_b = fx.Int64(tot_rows) * fx.Int64(x_row_b)
            xs_tot_b = fx.Int64(tot_rows) * fx.Int64(xs_row_b)
            rt_tot_b = fx.Int64(tot_rows) * fx.Int64(topk * 4)

            rxq_peers = [rsrc(rot_bases[k] + off_xq, xq_tot_b) for k in range(tp)]
            rxs_peers = [rsrc(rot_bases[k] + off_xs, xs_tot_b) for k in range(tp)]
            rids_peers = [rsrc(rot_bases[k] + off_ids, rt_tot_b) for k in range(tp)]
            rtw_peers = [rsrc(rot_bases[k] + off_tw, rt_tot_b) for k in range(tp)]

            # 1. Scatter topk_ids and topk_weights (tiny: < 0.3 MiB)
            n_rt = m_rows * i32(topk)
            rt_dst_base = rank * n_rt
            rids_in = rsrc(ids_in, fx.Int64(n_rt) * fx.Int64(4))
            rtw_in = rsrc(tw_in, fx.Int64(n_rt) * fx.Int64(4))
            for idx_ in range(gtid, n_rt, stride):
                idx = i32(idx_)
                id_v = i32(bld(rids_in, idx * i32(4), 0, T.i32))
                tw_v = i32(bld(rtw_in, idx * i32(4), 0, T.i32))
                doff = (rt_dst_base + idx) * i32(4)
                for k_off in range_constexpr(tp):
                    aux_p = AUX_SC1 if const_expr(k_off == 0) else AUX_SYS
                    bst(id_v, rids_peers[k_off], doff, 0, aux_p)
                    bst(tw_v, rtw_peers[k_off], doff, 0, aux_p)

            # 2. Coalesced 4-lanes-per-MX32-group quant -> 512B/256B contiguous P2P scatter
            # (repacks pairs of lanes into 16B V4I on lanes 0..31 / 0..15 for peak xGMI efficiency!)
            total_v8 = m_rows * i32(model_dim // 8)
            v8_dst_base = rank * total_v8
            for v_ in range(gtid, total_v8, stride):
                v = i32(v_)
                vals = bf16x8_to_f32(bld(rx, v * i32(16), 0, V4I))
                am = amax(vals)
                am = am.maximumf(am.shuffle_xor(i32(1), i32(64)))
                am = am.maximumf(am.shuffle_xor(i32(2), i32(64)))
                e8, _ = _e8m0_from_amax(am, max_norm=max_norm)
                e8 = fx.max(i32(e8), i32(1))
                qs = (e8 << i32(23)).bitcast(fx.Float32)

                dv_idx = v8_dst_base + v
                if const_expr(is_fp8):
                    p0 = fp8x4_pack(vals[0:4], qs)
                    p1 = fp8x4_pack(vals[4:8], qs)
                    # Repack 64 lanes x 8B -> 32 lanes x 16B (V4I) contiguous 512B wave write!
                    w_base = dv_idx - lane
                    if lane < i32(32):
                        s_lo = (lane * i32(2)) * i32(4)
                        s_hi = (lane * i32(2) + i32(1)) * i32(4)
                        q0 = i32(rocdl.ds_bpermute(T.i32, s_lo, p0))
                        q1 = i32(rocdl.ds_bpermute(T.i32, s_lo, p1))
                        q2 = i32(rocdl.ds_bpermute(T.i32, s_hi, p0))
                        q3 = i32(rocdl.ds_bpermute(T.i32, s_hi, p1))
                        qv = fx.Vector.from_elements([q0, q1, q2, q3], fx.Int32)
                        doff = w_base * i32(8) + lane * i32(16)
                        for k_off in range_constexpr(tp):
                            aux_p = AUX_SC1 if const_expr(k_off == 0) else AUX_SYS
                            bst(qv, rxq_peers[k_off], doff, 0, aux_p)
                else:
                    pk = fp4_pack(vals, qs)
                    # Repack 64 lanes x 4B -> 16 lanes x 16B (V4I) contiguous 256B wave write!
                    w_base = dv_idx - lane
                    if lane < i32(16):
                        q0 = i32(rocdl.ds_bpermute(T.i32, (lane * i32(4)) * i32(4), pk))
                        q1 = i32(
                            rocdl.ds_bpermute(
                                T.i32, (lane * i32(4) + i32(1)) * i32(4), pk
                            )
                        )
                        q2 = i32(
                            rocdl.ds_bpermute(
                                T.i32, (lane * i32(4) + i32(2)) * i32(4), pk
                            )
                        )
                        q3 = i32(
                            rocdl.ds_bpermute(
                                T.i32, (lane * i32(4) + i32(3)) * i32(4), pk
                            )
                        )
                        qv = fx.Vector.from_elements([q0, q1, q2, q3], fx.Int32)
                        doff = w_base * i32(4) + lane * i32(16)
                        for k_off in range_constexpr(tp):
                            aux_p = AUX_SC1 if const_expr(k_off == 0) else AUX_SYS
                            bst(qv, rxq_peers[k_off], doff, 0, aux_p)

                sc4 = scales4(e8 & i32(0xFF))
                sv = fx.Vector.from_elements(
                    [i32(rocdl.readlane(T.i32, sc4, i32(16 * q))) for q in range(4)],
                    fx.Int32,
                )
                if lane == i32(0):
                    s_doff = dv_idx.shrui(i32(2))
                    for k_off in range_constexpr(tp):
                        aux_p = AUX_SC1 if const_expr(k_off == 0) else AUX_SYS
                        bst(sv, rxs_peers[k_off], s_doff, 0, aux_p)

            # 3. Exit peer barrier (wrap-safe monotonic device epoch)
            wait_vm(0)
            gpu.barrier()
            if tid == i32(0):
                ep_addr = ag_ctrl + fx.Int64((i32(AG_C_EPB) + bid) * i32(4))
                ep = g_ld_sys(ep_addr) + i32(1)
                cnt_addr = ag_ctrl + fx.Int64(AG_C_CNT * 4)
                rdy_addr = ag_ctrl + fx.Int64(AG_C_RDY * 4)
                if g_add_agent(cnt_addr, i32(1)) == i32(AG_GRID - 1):
                    g_st_sys(cnt_addr, i32(0))
                    fence_release(fx.rocdl.SyncScope.OneAs)
                    for p in range_constexpr(tp):
                        if i32(p) != rank:
                            g_st_sys(
                                peer_bases[p] + off_agf + fx.Int64(rank * i32(64)),
                                ep,
                            )
                    t0 = now()
                    bad = i32(0)
                    for p in range_constexpr(tp):
                        if i32(p) != rank:
                            f_addr = own_base + off_agf + fx.Int64(i32(p * 64))
                            cur = g_ld_sys(f_addr)
                            while before(cur, ep) & alive(t0):
                                rocdl.s_sleep(2)
                                cur = g_ld_sys(f_addr)
                            bad = bad | before(cur, ep).select(i32(1), i32(0))
                    if bad != i32(0):
                        g_or_agent(err_ptr, i32(1))
                    g_st_sys(rdy_addr, ep)
                else:
                    cur = poll_sys_ge(rdy_addr, ep)
                    if before(cur, ep):
                        g_or_agent(err_ptr, i32(1))
                g_st_sys(ep_addr, ep)
            gpu.barrier()
            fence_acquire(fx.rocdl.SyncScope.OneAs)

    @flyc.jit
    def launch(
        pbases: fx.Int64,
        off_xq: fx.Int64,
        off_xs: fx.Int64,
        off_ids: fx.Int64,
        off_tw: fx.Int64,
        off_agf: fx.Int64,
        x_in: fx.Int64,
        ids_in: fx.Int64,
        tw_in: fx.Int64,
        ag_ctrl: fx.Int64,
        err_ptr: fx.Int64,
        rank: fx.Int32,
        m_rows: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            pbases,
            off_xq,
            off_xs,
            off_ids,
            off_tw,
            off_agf,
            x_in,
            ids_in,
            tw_in,
            ag_ctrl,
            err_ptr,
            rank,
            m_rows,
        ).launch(grid=(AG_GRID, 1, 1), block=(AG_NT, 1, 1), stream=stream)

    return launch


@functools.cache
def compile_bigm_v2_sort(
    *,
    num_experts: int,
    topk: int,
    dev: int = 0,
):
    """Compile the 3-pass pure-FlyDSL BM=64 counting-sort launcher.

    Scratch layout (int32, ``sort_scratch_words(num_experts)`` words, zeroed at init):
      - ``[0 .. E_STRIDE)``: ``expert_counts`` (reset to 0 by Pass 2 after reading!)
      - ``[E_STRIDE .. 2*E_STRIDE)``: ``expert_tile_off``
      - ``[2*E_STRIDE .. 3*E_STRIDE)``: ``expert_fill`` (reset to 0 by Pass 2!)
    """
    del dev
    ne = int(num_experts)
    if not (1 <= ne <= SORT_MAX_EXPERTS):
        raise ValueError(f"num_experts must be in 1..{SORT_MAX_EXPERTS}, got {ne}")
    e_stride = ceildiv(ne, 64) * 64
    neb = ceildiv(ne, SORT_NT)
    dig = _src_digest()

    HistShared = fx.struct(
        type(
            "HistShared",
            (),
            {"__annotations__": {"raw": fx.Array[fx.Uint8, e_stride * 4, 16]}},
        )
    )
    PrefixShared = fx.struct(
        type(
            "PrefixShared",
            (),
            {"__annotations__": {"raw": fx.Array[fx.Uint8, 64, 16]}},
        )
    )
    ScatShared = fx.struct(
        type(
            "ScatShared",
            (),
            {"__annotations__": {"raw": fx.Array[fx.Uint8, 2 * e_stride * 4, 16]}},
        )
    )

    @flyc.kernel(
        name=f"bigm_v2_sort_hist_e{ne}_k{topk}_{dig}",
        known_block_size=[SORT_NT, 1, 1],
    )
    def k_hist(
        topk_ids: fx.Int64,
        scratch: fx.Int64,
        tokens: fx.Int32,
    ):
        st = fx.SharedAllocator().allocate(HistShared).peek()
        L = fx.Int32(fx.ptrtoint(st.raw.ptr))
        tid = i32(gpu.thread_id("x"))
        bid = i32(gpu.block_id("x"))

        for b_i in range_constexpr(neb):
            e = tid + i32(b_i * SORT_NT)
            if e < i32(ne):
                lds_st(L, e * i32(4), i32(0))
        gpu.barrier()

        n_rt = tokens * i32(topk)
        rids = rsrc(topk_ids, fx.Int64(n_rt) * fx.Int64(4))
        for idx_ in range(bid * i32(SORT_NT) + tid, n_rt, i32(SORT_GRID * SORT_NT)):
            e = i32(bld(rids, i32(idx_) * i32(4), 0, T.i32))
            if (e >= i32(0)) & (e < i32(ne)):
                lds_atomic_add(L, e * i32(4), i32(1))
        gpu.barrier()

        for b_i in range_constexpr(neb):
            e = tid + i32(b_i * SORT_NT)
            if e < i32(ne):
                c = lds_ld_i32(L, e * i32(4))
                if c > i32(0):
                    g_add_agent(scratch + fx.Int64(e * i32(4)), c)

    @flyc.kernel(
        name=f"bigm_v2_sort_prefix_e{ne}_k{topk}_{dig}",
        known_block_size=[SORT_NT, 1, 1],
    )
    def k_prefix(
        scratch: fx.Int64,
        sorted_ids: fx.Int64,
        sorted_weights: fx.Int64,
        sorted_expert_ids: fx.Int64,
        num_valid_ids: fx.Int64,
        tokens: fx.Int32,
    ):
        st = fx.SharedAllocator().allocate(PrefixShared).peek()
        L = fx.Int32(fx.ptrtoint(st.raw.ptr))
        tid = i32(gpu.thread_id("x"))
        lane = tid & i32(63)
        w = uni(tid.shrui(i32(6)))

        rs_cnt = rsrc(scratch, e_stride * 4)
        rs_off = rsrc(scratch + fx.Int64(e_stride * 4), e_stride * 4)
        rs_fill = rsrc(scratch + fx.Int64(2 * e_stride * 4), e_stride * 4)
        r_sids = rsrc(sorted_ids)
        r_swts = rsrc(sorted_weights)
        r_eids = rsrc(sorted_expert_ids)
        r_nvid = rsrc(num_valid_ids, 8)

        def blk_scan(v):
            x = v
            for k_ in (1, 2, 4, 8, 16, 32):
                y = i32(
                    rocdl.ds_bpermute(T.i32, fx.max(lane - i32(k_), i32(0)) * i32(4), x)
                )
                x = x + (lane >= i32(k_)).select(y, i32(0))
            if lane == i32(63):
                lds_st(L, w * i32(4), x)
            wait_lgkm0()
            gpu.barrier()
            ws = [lds_ld_i32(L, i32(4 * i_)) for i_ in range(SORT_NW)]
            below = i32(0)
            tot = i32(0)
            for i_ in range_constexpr(SORT_NW):
                below = below + (i32(i_) < w).select(ws[i_], i32(0))
                tot = tot + ws[i_]
            gpu.barrier()
            return x - v + below, tot

        # Exclusive prefix sum over tile counts nt(e) = ceil(c(e) / 64), and reset scratch
        carry = i32(0)
        for b_i in range_constexpr(neb):
            e = tid + i32(b_i * SORT_NT)
            ok = e < i32(ne)
            c = ok.select(
                i32(bld(rs_cnt, ok.select(e, i32(0)) * i32(4), 0, T.i32, AUX_SC1)),
                i32(0),
            )
            nt = (c + i32(SORT_BLOCK_M - 1)).shrui(i32(6))
            ex, tot = blk_scan(nt)
            t_off = carry + ex
            carry = carry + tot
            if ok:
                # Reset expert_counts and expert_fill to 0 (eliminates separate memset!)
                bst(i32(0), rs_cnt, e * i32(4), 0, AUX_SC1)
                bst(t_off, rs_off, e * i32(4), 0, AUX_SC1)
                bst(i32(0), rs_fill, e * i32(4), 0, AUX_SC1)
                for t_ in range(i32(0), nt, i32(1)):
                    bst(e, r_eids, (t_off + i32(t_)) * i32(4), 0, AUX_SC1)
                rem = c & i32(SORT_BLOCK_M - 1)
                if rem != i32(0):
                    last_base = (t_off + nt - i32(1)) * i32(SORT_BLOCK_M)
                    for r_ in range(rem, i32(SORT_BLOCK_M), i32(1)):
                        pos = (last_base + i32(r_)) * i32(4)
                        bst(tokens, r_sids, pos, 0, AUX_SC1)
                        bst(i32(0), r_swts, pos, 0, AUX_SC1)

        if tid == i32(0):
            bst(carry * i32(SORT_BLOCK_M), r_nvid, 0, 0, AUX_SC1)
            bst(tokens, r_nvid, 4, 0, AUX_SC1)

    @flyc.kernel(
        name=f"bigm_v2_sort_scatter_e{ne}_k{topk}_{dig}",
        known_block_size=[SORT_NT, 1, 1],
    )
    def k_scatter(
        topk_ids: fx.Int64,
        topk_weights: fx.Int64,
        scratch: fx.Int64,
        sorted_ids: fx.Int64,
        sorted_weights: fx.Int64,
        tokens: fx.Int32,
    ):
        st = fx.SharedAllocator().allocate(ScatShared).peek()
        L = fx.Int32(fx.ptrtoint(st.raw.ptr))
        OFF_BASE = e_stride * 4
        tid = i32(gpu.thread_id("x"))
        bid = i32(gpu.block_id("x"))

        for b_i in range_constexpr(neb):
            e = tid + i32(b_i * SORT_NT)
            if e < i32(ne):
                lds_st(L, e * i32(4), i32(0))
        gpu.barrier()

        n_rt = tokens * i32(topk)
        rids = rsrc(topk_ids, fx.Int64(n_rt) * fx.Int64(4))
        rtw = rsrc(topk_weights, fx.Int64(n_rt) * fx.Int64(4))
        rs_off = rsrc(scratch + fx.Int64(e_stride * 4), e_stride * 4)
        fill_base_ptr = scratch + fx.Int64(2 * e_stride * 4)
        r_sids = rsrc(sorted_ids)
        r_swts = rsrc(sorted_weights)

        # Contiguous token chunk per CTA (eliminates integer division idx // topk!)
        tok_chunk = (tokens + i32(SORT_GRID - 1)) // i32(SORT_GRID)
        t_lo = bid * tok_chunk
        t_hi = fx.min(t_lo + tok_chunk, tokens)

        # Pass A: count routes per expert in this CTA's token slice
        for t_ in range(t_lo + tid, t_hi, i32(SORT_NT)):
            tb = i32(t_) * i32(topk)
            for s_i in range_constexpr(topk):
                e = i32(bld(rids, (tb + i32(s_i)) * i32(4), 0, T.i32))
                if (e >= i32(0)) & (e < i32(ne)):
                    lds_atomic_add(L, e * i32(4), i32(1))
        gpu.barrier()

        # Pass B: claim global row bases per expert once per CTA, reset L[e]=0
        for b_i in range_constexpr(neb):
            e = tid + i32(b_i * SORT_NT)
            if e < i32(ne):
                c = lds_ld_i32(L, e * i32(4))
                if c > i32(0):
                    t_off = i32(bld(rs_off, e * i32(4), 0, T.i32, AUX_SC1))
                    g_base = g_add_agent(fill_base_ptr + fx.Int64(e * i32(4)), c)
                    lds_st(
                        L,
                        i32(OFF_BASE) + e * i32(4),
                        t_off * i32(SORT_BLOCK_M) + g_base,
                    )
                    lds_st(L, e * i32(4), i32(0))
        gpu.barrier()

        # Pass C: scatter sorted_ids = (slot << 24) | tok and sorted_weights (zero division!)
        for t_ in range(t_lo + tid, t_hi, i32(SORT_NT)):
            tok = i32(t_)
            tb = tok * i32(topk)
            for s_i in range_constexpr(topk):
                idx = tb + i32(s_i)
                e = i32(bld(rids, idx * i32(4), 0, T.i32))
                if (e >= i32(0)) & (e < i32(ne)):
                    rk = lds_atomic_add(L, e * i32(4), i32(1))
                    pos = (lds_ld_i32(L, i32(OFF_BASE) + e * i32(4)) + rk) * i32(4)
                    bst((i32(s_i) << i32(24)) | tok, r_sids, pos, 0, AUX_SC1)
                    wt = i32(bld(rtw, idx * i32(4), 0, T.i32))
                    bst(wt, r_swts, pos, 0, AUX_SC1)

    @flyc.jit
    def launch(
        topk_ids: fx.Int64,
        topk_weights: fx.Int64,
        scratch: fx.Int64,
        sorted_ids: fx.Int64,
        sorted_weights: fx.Int64,
        sorted_expert_ids: fx.Int64,
        num_valid_ids: fx.Int64,
        tokens: fx.Int32,
        stream: fx.Stream,
    ):
        k_hist(topk_ids, scratch, tokens).launch(
            grid=(SORT_GRID, 1, 1), block=(SORT_NT, 1, 1), stream=stream
        )
        k_prefix(
            scratch,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            tokens,
        ).launch(grid=(1, 1, 1), block=(SORT_NT, 1, 1), stream=stream)
        k_scatter(
            topk_ids,
            topk_weights,
            scratch,
            sorted_ids,
            sorted_weights,
            tokens,
        ).launch(grid=(SORT_GRID, 1, 1), block=(SORT_NT, 1, 1), stream=stream)

    return launch
