# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Peer synchronization for persistent GEMM2 and standalone combine."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import const_expr, tdm_ops
from flydsl.expr.typing import Int32, Int64

from aiter.ops.flydsl.kernels import communication_ops_utils as comm_ops
from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import workgroup_barrier

from .config import _WAVE_SIZE as WAVE

# Eight arrival counters, each on a separate cache line.
_ARRIVAL_SHARDS = 8
_ARRIVAL_STRIDE = 128
COMBINE_ARRIVAL_WORDS = _ARRIVAL_SHARDS * _ARRIVAL_STRIDE // 4


@flyc.jit
def combine_sync(
    arrivals: Int64,
    workers: fx.Constexpr[int],
    arena: Int64,
    phase_address: Int64,
    rank: fx.Constexpr[int],
    peers: fx.Constexpr[int],
    barrier_offset: fx.Constexpr[int],
    coordinator: Int32,
    block_threads: fx.Constexpr[int],
):
    """Synchronize GEMM2 output stores and EP peers in a resident persistent grid.

    All threads call once per kernel. Each CTA completes its stores and reports
    arrival; non-coordinator CTAs then return to shared work or exit. Only the
    coordinator waits for all local arrivals and joins peer ranks. Kernel
    completion orders the following combine reduce on the same stream.
    On EP4, waves 1 and 2 prepare peer addresses while wave 0 waits for
    arrivals. All waves snapshot the phase before wave 0 can advance it;
    publication and polling then proceed independently, including self.
    The next launch on the same stream orders counter reset/reuse.
    """
    tid = fx.thread_idx.x
    tdm_ops.tensor_wait(0)
    comm_ops.waitcnt_stores()
    workgroup_barrier()
    if tid == 0:
        shard = fx.block_idx.x % _ARRIVAL_SHARDS
        comm_ops.atomic_add_agent(
            arrivals + fx.Int64(shard) * _ARRIVAL_STRIDE, fx.Int32(1)
        )
    if fx.block_idx.x == coordinator:
        if tid < _ARRIVAL_SHARDS:
            expected = (
                fx.Int32(workers + _ARRIVAL_SHARDS - 1) - tid
            ) // _ARRIVAL_SHARDS
            counter = arrivals + fx.Int64(tid) * _ARRIVAL_STRIDE
            current = fx.Int32(comm_ops.load_i32_global_agent(counter))
            while current != expected:
                # FlyDSL has no typed sleep API; this emits s_sleep in the poll loop.
                fx.rocdl.s_sleep(1)
                current = fx.Int32(comm_ops.load_i32_global_agent(counter))
            fx.generic_store(
                fx.inttoptr(
                    fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4),
                    counter,
                ),
                fx.Int32(0),
                memory_order=fx.AtomicOrdering.Monotonic,
                syncscope=fx.rocdl.SyncScope.AgentOneAs,
            )
        split_waves = const_expr(peers == 4 and block_threads >= 3 * WAVE)
        if const_expr(not split_waves):
            workgroup_barrier()
        _sync_peer_phases(
            arena,
            phase_address,
            rank,
            fx.Int32(rank),
            peers,
            barrier_offset,
            block_threads,
            split_waves,
        )


@flyc.jit
def _sync_peer_phases(
    arena: Int64,
    phase_address: Int64,
    rank: fx.Constexpr[int],
    local_rank: Int32,
    peers: fx.Constexpr[int],
    barrier_offset: fx.Constexpr[int],
    block_threads: fx.Constexpr[int],
    split_waves: fx.Constexpr[bool],
):
    """Publish the current phase, advance it once, and wait for every peer."""
    tid = fx.thread_idx.x
    phase_ptr = fx.inttoptr(
        fx.PointerType.get(fx.Int64.ir_type, fx.AddressSpace.Global, 8),
        phase_address,
    )
    phase = fx.Int64(
        fx.generic_load(
            phase_ptr,
            volatile=True,
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope=fx.rocdl.SyncScope.AgentOneAs,
        )
    )
    window = cco.Window(arena)
    if const_expr(split_waves):
        lane = tid % WAVE
        publish = (tid // WAVE == 1) & (lane < peers)
        poll = (tid // WAVE == 2) & (lane < peers)
        remote = fx.Int64(0)
        local = fx.Int64(0)
        if publish:
            remote = fx.Int64(window.lsa_ptr(lane, barrier_offset)) + rank * 8
        if poll:
            local = fx.Int64(window.lsa_ptr(local_rank, barrier_offset)) + fx.Int64(
                lane * 8
            )
        workgroup_barrier()
        if publish:
            comm_ops.store_i64_global_system(remote, phase)
    else:
        if const_expr(block_threads > WAVE):
            workgroup_barrier()
        for peer in range(tid, peers, block_threads):
            address = fx.Int64(window.lsa_ptr(peer, barrier_offset)) + fx.Int64(
                rank * 8
            )
            comm_ops.store_i64_global_system(address, phase)
    if tid == 0:
        fx.generic_store(
            phase_ptr,
            phase + fx.Int64(1),
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope=fx.rocdl.SyncScope.AgentOneAs,
        )
    # A faster peer can overwrite its slot with a later phase before we poll.
    # Wait for >= phase so we also accept that later value.
    if const_expr(split_waves):
        if poll:
            comm_ops.spin_until_ge_i64(local, phase)
    else:
        for peer in range(tid, peers, block_threads):
            address = fx.Int64(window.lsa_ptr(local_rank, barrier_offset)) + fx.Int64(
                peer * 8
            )
            comm_ops.spin_until_ge_i64(address, phase)


# The cross-device xdb barrier is combine's own, not shared with dispatch's: it
# waits on monotonic per-rank phase slots, while dispatch gates on a grid-wide
# disp_bar count and then hands each peer its recv_num. Different state, so nothing
# to factor out.
def _make_combine_fused_sync(
    *,
    rank,
    npes,
    off_xdb_mem,
):
    """Stage A: wait until every peer's gemm2 P2P writes into comb_inp land.

    Launch this before the reduce kernel; its retirement is stream-ordered, so
    the reduce needs no in-kernel fence and its grid stays unconstrained.

    One thread per peer publishes and polls. Multi-wave blocks snapshot
    the same phase before thread zero advances it.

    Being a rendezvous, it also fences the next dispatch off the regions this
    forward still reads, which is what lets ``Routing.source_token_map`` hand
    gemm2 a live view of ``recv_to_src_token`` instead of a copy.
    """

    sync_block_size = ((npes + WAVE - 1) // WAVE) * WAVE

    @flyc.kernel(known_block_size=[sync_block_size, 1, 1])
    def ep_combine_fused_sync(
        arena: Int64,
        addr_xdb_flag: Int64,
        my_lsa_rank: Int32,
    ):
        _sync_peer_phases(
            arena,
            addr_xdb_flag,
            rank,
            my_lsa_rank,
            npes,
            off_xdb_mem,
            sync_block_size,
            False,
        )

    @flyc.jit
    def run(
        arena: Int64,
        addr_xdb_flag: Int64,
        my_lsa_rank: Int32,
        stream=fx.Stream(None),  # noqa: B008
    ):
        ep_combine_fused_sync(arena, addr_xdb_flag, my_lsa_rank).launch(
            grid=(1, 1, 1),
            block=[sync_block_size, 1, 1],
            stream=stream,
        )

    return run
