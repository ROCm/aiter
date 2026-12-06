# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Unique token/peer dispatch through wave-owned LDS TDM copies."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import range_constexpr

from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_base_i64,
    buf_copy_load as load,
    buf_copy_store as store,
    buf_scalar_load,
    ptr_buf_tensor as view,
)


def build_tdm_dispatch(*, rank, world, tokens, hidden, experts, route_k,
                       offsets, tile_m=8):
    """One wave owns one token and copies it at most once to the WG's peer.

    Payload and scales use disjoint LDS rows owned by that wave. The local
    loads complete before its remote stores, without a cross-wave dependency.
    Non-hit rows still publish route metadata, so the receive-side count/assign
    kernels ignore their unchanged payload slots. The caller publishes the
    rank rendezvous only after this entire producer kernel has retired.
    """
    if tile_m not in (2, 4, 8) or tokens % tile_m or hidden % 256:
        raise ValueError("TDM dispatch requires M2/M4/M8 and aligned rows")
    payload_bytes, scale_bytes = hidden // 2, hidden // 32
    threads = tile_m * 32
    epr = experts + 1

    @flyc.kernel(name=f"uniq_dispatch_tdm_m{tile_m}", known_block_size=(threads, 1, 1))
    def kernel(q: fx.Pointer, scales: fx.Pointer, ids: fx.Pointer,
               weights: fx.Pointer, arena: fx.Int64, counters: fx.Pointer):
        tid = fx.thread_idx.x
        wave, lane = tid // 32, tid % 32
        peer = fx.block_idx.x % world
        first_row = (fx.block_idx.x // world) * tile_m
        row = first_row + wave
        destination = rank * tokens + row
        ib, wb = view(ids), view(weights, fx.Float32)
        window = cco.Window(arena)
        dst_i = view(fx.Int64(window.lsa_ptr(peer, offsets["ids"])))
        dst_w = view(fx.Int64(window.lsa_ptr(peer, offsets["weights"])), fx.Float32)
        hit = fx.Int32(0)
        for slot in range_constexpr(route_k):
            gid = fx.Int32(buf_scalar_load(ib, row * (route_k + 1) + slot))
            hit = hit | (((gid >= 0) & (gid // epr == peer)
                          & (gid % epr < experts)).select(1, 0))
            if lane == slot:
                store(dst_i, destination * route_k + slot, gid,
                      cache_modifier=(3 << 3) | 1)
                value = load(wb, row * (route_k + 1) + slot, fx.Float32)
                store(dst_w, destination * route_k + slot, value, fx.Float32,
                      cache_modifier=(3 << 3) | 1)
        storage = fx.SharedAllocator()
        q_lds = storage.allocate(fx.Array[fx.Uint8, tile_m * payload_bytes]).peek()
        s_lds = storage.allocate(fx.Array[fx.Uint8, tile_m * scale_bytes]).peek()
        ptype = fx.PointerType.get(fx.Uint8.ir_type, fx.AddressSpace.Global, 16)
        src_q = buf_base_i64(q) + fx.Int64(first_row) * payload_bytes
        src_s = buf_base_i64(scales) + fx.Int64(first_row) * scale_bytes
        recv_first = rank * tokens + first_row
        dst_q = fx.Int64(window.lsa_ptr(peer, offsets["payload"]))
        dst_s = fx.Int64(window.lsa_ptr(peer, offsets["scales"]))
        dst_q = dst_q + fx.Int64(recv_first) * payload_bytes
        dst_s = dst_s + fx.Int64(recv_first) * scale_bytes
        q_tile, s_tile = (tile_m, payload_bytes), (tile_m, scale_bytes)
        q_layout = fx.make_layout(q_tile, (payload_bytes, 1))
        s_layout = fx.make_layout(s_tile, (scale_bytes, 1))
        q_box = fx.make_view(q_lds.ptr,
                             fx.make_layout((q_tile, 1), ((payload_bytes, 1), tile_m * payload_bytes)))
        s_box = fx.make_view(s_lds.ptr,
                             fx.make_layout((s_tile, 1), ((scale_bytes, 1), tile_m * scale_bytes)))
        q_in = fx.make_view(fx.inttoptr(ptype, src_q), q_layout)
        s_in = fx.make_view(fx.inttoptr(ptype, src_s), s_layout)
        q_out = fx.make_view(fx.inttoptr(ptype, dst_q), q_layout)
        s_out = fx.make_view(fx.inttoptr(ptype, dst_s), s_layout)
        q_load, q_coord = fx.rocdl.cdna5.make_tiled_tdm_atom(
            fx.rocdl.TensorLoad(cache_modifier=2 << 3), q_in, q_layout,
            q_tile, num_warps=tile_m)
        s_load, s_coord = fx.rocdl.cdna5.make_tiled_tdm_atom(
            fx.rocdl.TensorLoad(cache_modifier=2 << 3), s_in, s_layout,
            s_tile, num_warps=tile_m)
        q_store, q_dst = fx.rocdl.cdna5.make_tiled_tdm_atom(
            fx.rocdl.TensorStore(cache_modifier=(3 << 3) | 1), q_out, q_layout,
            q_tile, num_warps=tile_m)
        s_store, s_dst = fx.rocdl.cdna5.make_tiled_tdm_atom(
            fx.rocdl.TensorStore(cache_modifier=(3 << 3) | 1), s_out, s_layout,
            s_tile, num_warps=tile_m)
        warp_layout = fx.make_layout(tile_m, 1)
        qls, qlg = fx.rocdl.cdna5.tdm_partition(
            q_load, wave, warp_layout, q_box,
            fx.zipped_divide(q_coord, q_tile)[None, (0, None)])
        sls, slg = fx.rocdl.cdna5.tdm_partition(
            s_load, wave, warp_layout, s_box,
            fx.zipped_divide(s_coord, s_tile)[None, (0, None)])
        qss, qsg = fx.rocdl.cdna5.tdm_partition(
            q_store, wave, warp_layout, q_box,
            fx.zipped_divide(q_dst, q_tile)[None, (0, None)])
        sss, ssg = fx.rocdl.cdna5.tdm_partition(
            s_store, wave, warp_layout, s_box,
            fx.zipped_divide(s_dst, s_tile)[None, (0, None)])
        if hit != 0:
            fx.copy(q_load, qlg[None, 0], qls[None, 0])
            fx.copy(s_load, slg[None, 0], sls[None, 0])
            fx.rocdl.s_wait_tensorcnt(0)
            fx.copy(q_store, qss[None, 0], qsg[None, 0])
            fx.copy(s_store, sss[None, 0], ssg[None, 0])
        fx.rocdl.s_wait_tensorcnt(0)
        comm.waitcnt_stores()

    @flyc.jit
    def run(q: fx.Pointer, scales: fx.Pointer, ids: fx.Pointer,
            weights: fx.Pointer, arena: fx.Int64, counters: fx.Pointer,
            stream: fx.Stream):
        kernel(q, scales, ids, weights, arena, counters).launch(
            grid=(tokens // tile_m * world,), block=(threads,), stream=stream)

    return run
