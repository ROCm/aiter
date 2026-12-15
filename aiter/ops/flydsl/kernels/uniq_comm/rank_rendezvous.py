# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Rank epochs published by the last retired scatter workgroup."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import const_expr

from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_base_i64,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load as load,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_store as store,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    ptr_buf_tensor as view,
)


def completion_state_size(grid, group_size, padded=False):
    """Keep the three public phase epochs separate from private arrivals."""
    if grid < 1 or group_size < 0:
        raise ValueError("Scatter completion requires a positive grid")
    if group_size and (group_size & (group_size - 1) or grid % group_size):
        raise ValueError("Scatter arrival groups must be power-of-two grid divisors")
    if not group_size:
        return 17 if padded else 4
    return 32 + (grid // group_size - 1) * 16 + 1 if padded else 4 + grid // group_size


@flyc.jit
def publish_scatter_epoch_parallel(
    arena: fx.Int64,
    counters: fx.Pointer,
    rank: fx.Constexpr[int],
    world: fx.Constexpr[int],
    flag_offset: fx.Constexpr[int],
):
    """One elected full wave publishes and acquires the real peer epochs."""
    lane = fx.thread_idx.x % 32
    epochs = view(counters, fx.Int64)
    epoch = fx.Int64(comm.wave_uniform_i64(load(epochs, 1, fx.Int64))) + fx.Int64(1)
    if lane == 0:
        store(epochs, 1, epoch, fx.Int64)
    # A system release fence followed by monotonic stores retains the public
    # ready protocol with one flush, rather than one flush for each peer.
    comm.fence_system_release()
    window = cco.Window(arena)
    if lane < world:
        remote = fx.Int64(window.lsa_ptr(fx.Int32(lane), flag_offset))
        ptype = fx.PointerType.get(fx.Int64.ir_type, fx.AddressSpace.Global, 8)
        pointer = fx.inttoptr(ptype, remote + (world + rank) * 8)
        fx.generic_store(
            pointer,
            epoch,
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope=fx.rocdl.SyncScope.OneAs,
        )
    fx.rocdl.s_wait_storecnt(0)
    local = fx.Int64(comm.wave_uniform_i64(window.lsa_ptr(fx.Int32(rank), flag_offset)))
    if lane < world:
        comm.spin_until_ge_i64(local + fx.Int64(world + lane) * 8, epoch)
    comm.fence_system_acquire()


@flyc.jit
def retire_scatter_grid_parallel(
    arena: fx.Int64,
    counters: fx.Pointer,
    rank: fx.Constexpr[int],
    world: fx.Constexpr[int],
    flag_offset: fx.Constexpr[int],
    grid: fx.Constexpr[int],
):
    """Elect the truly last retired WG using a private release sequence.

    All output issuers must have drained SYS TENSORcnt before this call.
    The sole-issuer kernel first joins all LDS producers at a WG barrier,
    then wave0 issues and drains every output; other waves own no TDM output.
    The elected full wave acquires the rank-wide RMW release sequence before
    publishing ready. No fixed WG waits for a producer that is not resident.

    Counter 3 is a private monotonic uint32 arrival count. The power-of-two
    grid mask remains valid at wraparound; public phase epochs 0/1/2 are
    separate uint64 values and neither these nor sdma_epoch are reset here.
    """
    if const_expr(grid < 1 or grid & (grid - 1) or not 1 <= world <= 32):
        raise ValueError(
            "Parallel scatter completion needs a power-of-two grid and at most 32 ranks"
        )
    wave = comm.wave_uniform_i32(fx.thread_idx.x // 32)
    old = fx.Int32(0)
    if fx.thread_idx.x == 0:
        ptype = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 8)
        done = fx.inttoptr(ptype, fx.Int64(buf_base_i64(counters)) + 24)
        old = fx.Int32(
            fx.atomic_add(
                done,
                fx.Int32(1),
                ordering=fx.AtomicOrdering.Release,
                syncscope=fx.rocdl.SyncScope.AgentOneAs,
            )
        )
    elected = fx.gpu.shuffle_idx(old, fx.Int32(0), 32)
    if (wave == 0) & ((elected & (grid - 1)) == grid - 1):
        comm.fence_agent_acquire()
        publish_scatter_epoch_parallel(arena, counters, rank, world, flag_offset)
