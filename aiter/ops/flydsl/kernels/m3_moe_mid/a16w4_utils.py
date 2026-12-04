# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Copyright (C) 2025-2026 FlyDSL Project Contributors
"""Helpers of the MXFP4 MoE GEMMs: raw pointers, the agent-scope ready counters that order a fused GEMM1 -> GEMM2
launch, and the inline-sort routing table."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import buffer_ops

from .common.utils import _global_i32_ptr, _raw

LOG2E = 1.4426950408889634


# cache policy bit SC1 (device scope: write-through stores) and the bytes between two m-blocks' counters (ready
# count, then consumer count): each block in its own 256 B line, so the polls of waiting tiles spread over channels
SC1 = 16
READY_STRIDE = 256


def _global_atomic_agent(op, addr_i64, value):
    ptr = _global_i32_ptr(addr_i64)
    return fx.Int32(
        llvm.AtomicRMWOp(
            op,
            ptr.llvm_ptr,
            fx.Int32(value).ir_value(),
            llvm.AtomicOrdering.monotonic,
            syncscope="agent",
            alignment=4,
        ).result
    )


def global_atomic_add_agent(addr_i64, value):
    """``old = *addr; *addr += value`` on a global i32, device (agent) scope, relaxed."""
    return _global_atomic_agent(llvm.AtomicBinOp.add, addr_i64, value)


@flyc.jit
def wait_ready(addr, need, consumers):
    """A fused launch's GEMM2 tile: thread 0 spins until the m-block's ready count at ``addr`` reaches ``need`` (every
    GEMM1 tile of the block stored its rows), then counts itself at ``addr + 4``; the block's last consumer resets
    both words to 0 for the next call (every consumer has passed its wait by then, and no GEMM1 tile of the block is
    left). The workgroup waits at a barrier. No acquire fence: the rows were stored write-through and no load of this
    launch touched their lines before the wait; an agent acquire (``buffer_inv sc1``) per tile cost +13 us at 8 tokens
    and +76 us at 32 (it invalidates the XCD's L2 each time)."""
    if fx.thread_idx.x == 0:
        got = global_atomic_add_agent(addr, 0)
        while got < need:
            rocdl.s_sleep(2)
            got = global_atomic_add_agent(addr, 0)
        old = global_atomic_add_agent(addr + fx.Int64(4), 1)
        if old == consumers - 1:
            _global_atomic_agent(llvm.AtomicBinOp.xchg, addr, 0)
            _global_atomic_agent(llvm.AtomicBinOp.xchg, addr + fx.Int64(4), 0)
    gpu.barrier()


def poll_ready(addr, cpol=SC1):
    """Thread 0's first read of a ready counter (device scope; the other lanes' out-of-range offset drops theirs),
    issued early so its latency overlaps the work item's setup; ``wait_ready_from`` consumes the value.
    """
    rsrc = buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=8)
    off = (fx.thread_idx.x == 0).select(fx.Int32(0), fx.Int32(0x7FFFFFF0))
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.raw.ptr.buffer.atomic.add.i32",
            [
                _raw(fx.Int32(0)),
                _raw(rsrc),
                _raw(off),
                _raw(fx.Int32(0)),
                _raw(fx.Int32(cpol)),
            ],
            [],
            [],
        )
    )


@flyc.jit
def wait_ready_from(addr, need, consumers, got):
    """``wait_ready`` whose first poll ``got`` (``poll_ready``) was issued earlier."""
    if fx.thread_idx.x == 0:
        while got < need:
            rocdl.s_sleep(2)
            got = global_atomic_add_agent(addr, 0)
        old = global_atomic_add_agent(addr + fx.Int64(4), 1)
        if old == consumers - 1:
            _global_atomic_agent(llvm.AtomicBinOp.xchg, addr, 0)
            _global_atomic_agent(llvm.AtomicBinOp.xchg, addr + fx.Int64(4), 0)
    gpu.barrier()
