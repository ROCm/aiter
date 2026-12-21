# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Graph-safe FlyDSL front-end for MegaMoeTP BigM v2.

Provides ``compile_bigm_v2_ag_ids_sdma`` for ``ag_rs`` mode: broadcasts local
``(topk_ids, topk_weights)`` across TP peers via hipIpc with a wrap-safe
monotonic device epoch barrier, while issuing MORI CCO SDMA AllGather puts for
``(x_q, x_scale)`` on dedicated queues so routing sort runs in parallel with
the activation transfers.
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
from ..tensor_shim import ptr_buf_tensor
from .common import (
    AUX_SC1,
    AUX_SYS,
    alive,
    before,
    bld,
    bst,
    g_add_agent,
    g_ld_sys,
    g_or_agent,
    g_st_sys,
    i32,
    now,
    poll_sys_ge,
    rsrc,
    uni64,
    wait_vm,
)

__all__ = [
    "AG_CTRL_WORDS",
    "AG_FLAG_BYTES",
    "SORT_BLOCK_M",
    "compile_bigm_v2_ag_ids_sdma",
    "compile_bigm_v2_unpack_routes",
    "max_sorted_tiles",
]

SORT_BLOCK_M = 64
AG_GRID = 64
AG_NT = 256
MX_GROUP = 32

# ag_ids_sdma device-resident control words (in main ctrl persistent tail)
AG_C_ENT = 0
AG_C_CNT = 32
AG_C_RDY = 64
AG_C_EPB = 96  # [AG_GRID] per-CTA monotonic epoch
AG_CTRL_WORDS = AG_C_EPB + AG_GRID
AG_FLAG_STRIDE = 64
AG_FLAG_BANK_BYTES = 8 * AG_FLAG_STRIDE
AG_FLAG_BYTES = 2 * AG_FLAG_BANK_BYTES  # Entry and exit flags in the IPC arena.


def max_sorted_tiles(max_tokens: int, num_experts: int, topk: int) -> int:
    """Upper bound on BM=64 sorted tiles for ``(max_tokens, num_experts, topk)``."""
    return int(num_experts) + ceildiv(max(int(max_tokens), 1) * int(topk), SORT_BLOCK_M)


def _src_digest() -> str:
    p = os.path.abspath(__file__)
    with open(p, "rb") as f:
        return hashlib.sha1(f.read(), usedforsecurity=False).hexdigest()[:8]


@functools.cache
def compile_bigm_v2_unpack_routes(topk: int, dev: int):
    """Restore BigM's packed token/slot IDs after sorting flattened routes."""
    del dev
    block = 256
    grid = 256

    @flyc.kernel(
        name=f"bigm_v2_unpack_routes_k{topk}_{_src_digest()}",
        known_block_size=[block, 1, 1],
    )
    def kernel(sorted_ids: fx.Int64, num_valid_ids: fx.Int64):
        ids = ptr_buf_tensor(sorted_ids)
        nids = ptr_buf_tensor(num_valid_ids, n=2)
        gid = i32(gpu.block_id("x")) * i32(block) + i32(gpu.thread_id("x"))
        for row in range(gid, nids[i32(0)], i32(grid * block)):
            pos = i32(row)
            # Opus's padded ID is tokens * topk, which maps to the out-of-range
            # token 'tokens' just as it does with its regular packed IDs.
            flat = fx.Uint32(ids[pos] & i32(0xFFFFFF))
            token = flat // fx.Uint32(topk)
            slot = flat - token * fx.Uint32(topk)
            ids[pos] = i32(token | (slot << fx.Uint32(24)))

    @flyc.jit
    def launch(sorted_ids: fx.Int64, num_valid_ids: fx.Int64, stream: fx.Stream):
        kernel(sorted_ids, num_valid_ids).launch(
            grid=(grid, 1, 1), block=(block, 1, 1), stream=stream
        )

    return launch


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
    - Waits for peers to finish reading the previous batch before reusing arena
      slices, then scatters ``(topk_ids, topk_weights)`` via coalesced CU P2P stores.
    - Publishes routing data behind an exit barrier without waiting for SDMA.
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

        def exchange_epoch(flag_off, ep):
            peer_bases = [
                uni64(fx.Int64(bld(rpb, i32(p * 8), 0, T.i64))) for p in range(tp)
            ]
            for peer in range_constexpr(tp):
                if i32(peer) != rank:
                    g_st_sys(
                        peer_bases[peer]
                        + flag_off
                        + fx.Int64(rank * i32(AG_FLAG_STRIDE)),
                        ep,
                    )
            t0 = now()
            bad = i32(0)
            for peer in range_constexpr(tp):
                if i32(peer) != rank:
                    addr = own_base + flag_off + fx.Int64(peer * AG_FLAG_STRIDE)
                    cur = g_ld_sys(addr)
                    while before(cur, ep) & alive(t0):
                        # FlyDSL has no typed immediate sleep. Back off between
                        # system-scope polls to limit fabric traffic.
                        rocdl.s_sleep(2)
                        cur = g_ld_sys(addr)
                    bad = bad | before(cur, ep).select(i32(1), i32(0))
            return bad

        entry_ok = i32(1)
        if const_expr(tp > 1):
            # Stream ordering makes CTA 0's arrival proof that this rank has
            # finished reading the old slices, even if the batch size changed.
            ep_addr = ag_ctrl + fx.Int64((i32(AG_C_EPB) + bid) * i32(4))
            ep = g_ld_sys(ep_addr) + i32(1)
            entry_addr = ag_ctrl + fx.Int64(AG_C_ENT * 4)
            if tid == i32(0):
                if bid == i32(0):
                    if exchange_epoch(off_agf, ep) == i32(0):
                        g_st_sys(entry_addr, ep)
                    else:
                        g_or_agent(err_ptr, i32(1))
                else:
                    cur = poll_sys_ge(entry_addr, ep)
                    if before(cur, ep):
                        g_or_agent(err_ptr, i32(1))
            gpu.barrier()
            entry_ok = before(g_ld_sys(entry_addr), ep).select(i32(0), i32(1))

        if entry_ok != i32(0):
            # SDMA puts for activations overlap the routing scatter and sort.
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

        # The exit barrier publishes routing data. The compute kernel waits on
        # the SDMA queues separately before consuming the activation arena.
        if const_expr(tp > 1):
            wait_vm(0)
            gpu.barrier()
            if tid == i32(0):
                cnt_addr = ag_ctrl + fx.Int64(AG_C_CNT * 4)
                rdy_addr = ag_ctrl + fx.Int64(AG_C_RDY * 4)
                if g_add_agent(cnt_addr, i32(1)) == i32(AG_GRID - 1):
                    g_st_sys(cnt_addr, i32(0))
                    fence_release(fx.rocdl.SyncScope.OneAs)
                    bad = exchange_epoch(off_agf + fx.Int64(AG_FLAG_BANK_BYTES), ep)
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
