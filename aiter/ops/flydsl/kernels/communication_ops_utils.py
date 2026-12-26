# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# Tagged mailbox adapted from ROCm/ATOM at a526f0d under the MIT License.

"""Cross-card (P2P) communication primitives for communication kernels.

FlyDSL's generic memory and atomic APIs carry the required memory ordering,
syncscope, address space, and alignment for dispatch/combine synchronization.

Also hosts :class:`GeometryTuningTable`, the per-shape launch-geometry lookup
shared by the dispatch/combine ops.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import arith, const_expr, range_constexpr
from flydsl.expr.rocdl import readfirstlane
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)

__all__ = [
    "CACHE_DEVICE",
    "CACHE_SYSTEM",
    "EPOCH_MASK",
    "GeometryTuningTable",
    "TaggedMailbox",
    "atomic_add_agent",
    "atomic_add_agent_one_as",
    "atomic_add_global_at",
    "atomic_add_lds",
    "atomic_add_system",
    "atomic_add_workgroup",
    "atomic_or_global_at",
    "buffer_load_i32",
    "fence_acquire",
    "fence_agent_acquire",
    "fence_agent_release",
    "fence_release",
    "fence_system_acquire",
    "fence_system_release",
    "hw_xcc_id",
    "invalidate_l1",
    "load_i32_acquire",
    "load_i32_global_agent",
    "load_i32_global_system",
    "load_i32_lds",
    "load_i32_nt",
    "load_i32_system",
    "load_i64_acquire",
    "load_i64_from_buffer",
    "load_i64_global",
    "load_v4i32_nt",
    "memrealtime",
    "spin_mailbox",
    "spin_until_eq_i32",
    "spin_until_ge_i32_agent",
    "spin_until_ge_i32_system",
    "spin_until_ge_i64",
    "spin_until_gt_i32",
    "spin_until_ne_i32_agent",
    "spin_until_reached_i32",
    "spin_until_reached_i32_agent",
    "spin_until_reached_i32_system",
    "spin_until_shifted_eq_i64",
    "store_i32_global_agent_release",
    "store_i32_global_system_monotonic",
    "store_i32_global_system_release",
    "store_i32_lds",
    "store_i32_system",
    "store_i64_global",
    "store_i64_global_system",
    "tagged_peer_address",
    "tagged_shift",
    "wait_i32_until_equals",
    "wait_i32_until_greater_than",
    "wait_i64_until_equals",
    "wait_lds_wave",
    "waitcnt_all",
    "waitcnt_stores",
    "wave_uniform_i32",
    "wave_uniform_i64",
]

_TAGGED_POLL_MAX = 12
CACHE_DEVICE = 16
CACHE_SYSTEM = 17
EPOCH_MASK = (1 << 30) - 1
DIAG_TICKS = 10 * 100_000_000
TIMEOUT_BIT = -2147483648


def tagged_peer_address(base, byte_offset):
    """Return a byte address in an IPC-mapped peer buffer."""
    return base + fx.Int64(byte_offset)


def tagged_shift(address, byte_offset):
    return address + byte_offset


@ASTRewriter.transform
def _spin_tagged(load_all, pending):
    values = load_all()
    while pending(values):
        # FlyDSL has no typed sleep API; this wrapper emits s_sleep in the ISA.
        fx.rocdl.s_sleep(1)
        values = load_all()
    return values


def memrealtime():
    """Read the AMD 100 MHz device timer for bounded diagnostics."""
    # FlyDSL has no timer API; this intrinsic emits s_memrealtime in the ISA.
    return fx.Int64(llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))


@ASTRewriter.transform
def _spin_tagged_bounded(load_all, pending, on_timeout, initial_late):
    """Poll for at most ``DIAG_TICKS`` and record a diagnostic on timeout."""
    start = memrealtime()
    values = load_all()
    late = initial_late
    while pending(values) & (late == 0):
        # FlyDSL has no typed sleep API; this wrapper emits s_sleep in the ISA.
        fx.rocdl.s_sleep(1)
        values = load_all()
        late = (memrealtime() - start > DIAG_TICKS).select(fx.Int32(1), fx.Int32(0))
    if (late != 0) & (initial_late == 0):
        on_timeout()
    return values


def spin_mailbox(load_all, pending, debug, epoch_addresses, expected_epoch, diagnostic):
    """Spin ``load_all`` until ``pending`` is false. A debug build gives up after
    a bounded wait and ORs the ranks whose epoch is behind into ``diagnostic``."""
    if not (debug and epoch_addresses is not None):
        return _spin_tagged(load_all, pending)

    def on_timeout():
        missing = fx.Int32(0)
        for rank, address in enumerate(epoch_addresses):
            seen = buffer_load_i32(address, 0, cache_modifier=CACHE_SYSTEM)
            behind = ((expected_epoch - seen) & fx.Int32(EPOCH_MASK)) == 1
            missing = missing | behind.select(1 << rank, 0)
        atomic_or_global_at(
            diagnostic + 8,
            missing | fx.Int32(TIMEOUT_BIT),
            syncscope=fx.rocdl.SyncScope.Agent,
        )

    initial_late = (
        buffer_load_i32(diagnostic, 2, cache_modifier=CACHE_DEVICE) < 0
    ).select(fx.Int32(1), fx.Int32(0))
    return _spin_tagged_bounded(load_all, pending, on_timeout, initial_late)


class TaggedMailbox:
    """Transfer naturally aligned 32-bit values with adjacent launch tags.

    A payload and tag form one 8-byte pair and are written by one vector store.
    ``pair_layout`` preserves this alignment; splitting or widening a pair would
    remove the atomic hand-off that makes a separate release fence unnecessary.
    """

    def __init__(
        self,
        tag,
        *,
        debug=False,
        epoch_addresses=None,
        expected_epoch=None,
        diagnostic=None,
    ):
        self.tag = tag + 1
        self.debug = debug
        self.epoch_addresses = epoch_addresses
        self.expected_epoch = expected_epoch
        self.diagnostic = diagnostic

    def put_words(self, address, index, words):
        values = []
        for word in words:
            values += [fx.Int32(word), self.tag]
        buf_copy_store(
            ptr_buf_tensor(address, fx.Int32, unit_elems=len(values), unit_stride=1),
            index * 2,
            fx.Vector.from_elements(values, fx.Int32),
            fx.Int32,
            unit_elems=len(values),
            cache_modifier=CACHE_SYSTEM,
        )

    def poll(self, specs, batch=_TAGGED_POLL_MAX):
        """Poll ``(address, pair index, pair count)`` specifications."""
        if const_expr(len(specs) == 0):
            return []
        if const_expr(len(specs) > batch):
            return self.poll(specs[:batch], batch) + self.poll(specs[batch:], batch)
        tag = self.tag

        def load_all():
            words = []
            for address, index, count in specs:
                loaded = buf_copy_load(
                    ptr_buf_tensor(
                        address, fx.Int32, unit_elems=2 * count, unit_stride=1
                    ),
                    fx.Int32(index) * 2,
                    fx.Int32,
                    unit_elems=2 * count,
                    cache_modifier=CACHE_SYSTEM,
                )
                words += [loaded[item] for item in range(2 * count)]
            return fx.Vector.from_elements(words, fx.Int32)

        word_count = sum(2 * count for _, _, count in specs)

        def pending(values):
            stale = values[1] != tag
            for index in range_constexpr(3, word_count, 2):
                stale = stale | (values[index] != tag)
            return stale

        values = spin_mailbox(
            load_all,
            pending,
            self.debug,
            self.epoch_addresses,
            self.expected_epoch,
            self.diagnostic,
        )
        out, index = [], 0
        for _, _, count in specs:
            out.append([values[index + 2 * item] for item in range(count)])
            index += 2 * count
        return out


def wait_lds_wave():
    # A workgroup barrier would deadlock wave-selected branches.
    fx.rocdl.s_waitcnt(lgkmcnt=0)


def wave_uniform_i32(value):
    """Broadcast an i32 value from the first lane of the wave."""
    # FlyDSL has no typed broadcast API; prior ISA uses v_readfirstlane_b32.
    return fx.Int32(readfirstlane(T.i32, fx.Int32(value).ir_value()))


def wave_uniform_i64(addr):
    v = fx.Uint64(addr)
    # FlyDSL has no typed broadcast API; prior ISA uses v_readfirstlane_b32.
    lo = readfirstlane(T.i32, fx.Uint32(v))  # low 32 bits
    # FlyDSL has no typed broadcast API; prior ISA uses v_readfirstlane_b32.
    hi = readfirstlane(T.i32, fx.Uint32(v >> 32))  # high 32 bits (unsigned shift)
    return (fx.Uint64(hi) << 32) | fx.Uint64(lo)


def buffer_load_i32(address, index, cache_modifier=0):
    """Load one i32 from a raw device address through a buffer resource."""
    return fx.Int32(
        buf_copy_load(
            ptr_buf_tensor(address, fx.Int32),
            index,
            fx.Int32,
            cache_modifier=cache_modifier,
        )
    )


def load_i64_from_buffer(address, index):
    """Load a wave-uniform i64 from two adjacent i32 buffer words."""
    words = buf_copy_load(
        ptr_buf_tensor(address, fx.Int32, unit_elems=2, unit_stride=1),
        index * 2,
        fx.Int32,
        unit_elems=2,
    )
    return wave_uniform_i64((fx.Int64(words[1]) << 32) | fx.Int64(fx.Uint32(words[0])))


def _to_ptr_global(v, dtype=fx.Int32, alignment=4):
    """Cast an integer address to an aligned global FlyDSL pointer."""
    ptr_type = fx.PointerType.get(dtype.ir_type, fx.AddressSpace.Global, alignment)
    return fx.inttoptr(ptr_type, fx.Int64(v))


def _to_ptr_shared(v):
    """Cast an integer address to an aligned shared i32 pointer."""
    ptr_type = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 4)
    return fx.inttoptr(ptr_type, fx.Int64(v))


_to_ptr_lds = _to_ptr_shared


def _ptr_plus(base_i64, offset, elem_bytes):
    """Global pointer for base + offset*elem_bytes."""
    addr = fx.Int64(base_i64) + fx.Int64(offset) * elem_bytes
    return _to_ptr_global(addr)


def waitcnt_all():
    """Drain outstanding gfx12 load/store counters before a grid barrier."""
    fx.rocdl.s_wait_storecnt(0)
    fx.rocdl.s_wait_loadcnt(0)


def waitcnt_stores():
    """Drain outstanding stores only -- the narrow half of :func:`waitcnt_all`.

    Store completion alone is what makes those writes visible to a peer released
    by a grid barrier; in-flight loads need no wait, because their results are
    already ordered by the register dependencies that consume them.
    """
    fx.rocdl.s_wait_storecnt(0)


def atomic_add_lds(addr_i64, val):
    """Workgroup-scope LDS fetch-and-add at ``addr_i64``; returns the old value.

    ``addr_i64`` is a raw LDS byte address (``ptrtoint`` of a SharedAllocator
    pointer), not a global one: the block-local counters this serves are hit by
    every lane of every warp in the block, which in global memory would cost a
    device-scope atomic per route.
    """
    return fx.atomic_add(_to_ptr_lds(addr_i64), fx.Int32(val), syncscope="workgroup")


def load_i32_lds(addr_i64):
    """Plain i32 load from a raw LDS byte address."""
    return fx.ptr_load(_to_ptr_lds(addr_i64))


def store_i32_lds(addr_i64, val):
    """Plain i32 store to a raw LDS byte address."""
    fx.ptr_store(fx.Int32(val), _to_ptr_lds(addr_i64))


def load_i32_acquire(addr_i64):
    """Volatile monotonic i32 load suitable for a spin-wait."""
    return fx.generic_load(
        _to_ptr_global(addr_i64),
        volatile=True,
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope="one-as",
    )


def load_i32_global_system(addr_i64, *, acquire=False):
    """Volatile i32 load with system visibility for a spin-wait."""
    return fx.generic_load(
        _to_ptr_global(addr_i64),
        volatile=True,
        memory_order=(
            fx.AtomicOrdering.Acquire if acquire else fx.AtomicOrdering.Monotonic
        ),
        syncscope=fx.rocdl.SyncScope.OneAs,
    )


def load_i32_global_agent(addr_i64):
    """Volatile monotonic i32 load with agent-one-as visibility."""
    return fx.generic_load(
        _to_ptr_global(addr_i64),
        volatile=True,
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=fx.rocdl.SyncScope.AgentOneAs,
    )


def load_i64_acquire(addr_i64):
    """Volatile monotonic i64 load suitable for a spin-wait."""
    return fx.generic_load(
        _to_ptr_global(addr_i64, fx.Int64, 8),
        volatile=True,
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope="one-as",
    )


def load_i32_system(addr_i64, index):
    """Compatibility system-scope i32 load at ``addr_i64 + index * 4``."""
    item_addr = fx.Int64(addr_i64) + fx.Int64(index) * 4
    return fx.Int32(load_i32_acquire(item_addr))


def load_i32_nt(base_i64, offset):
    """Non-temporal global i32 load at base + offset*4."""
    return fx.generic_load(_ptr_plus(base_i64, offset, 4), nontemporal=True)


def load_v4i32_nt(base_i64, offset):
    """Non-temporal global vector<4xi32> load at base + offset*4."""
    return fx.generic_load(_ptr_plus(base_i64, offset, 4), count=4, nontemporal=True)


def _device_trap():
    # s_trap 2 is what llvm.trap lowers to on AMDGPU; it aborts the dispatch.
    llvm.InlineAsmOp(None, [], "s_trap 2", "", has_side_effects=True)


@flyc.jit
def spin_until_ge_i64(addr_i64, val, *, max_iters=0):
    """Spin until a monotonic cross-device i64 flag is at least ``val``.

    ``max_iters`` > 0 (compile-time, debug) traps the device after that many
    polls so a missing producer fails instead of hanging; 0 emits no counter.
    """
    cur = fx.Int64(load_i64_acquire(addr_i64))
    if fx.const_expr(max_iters > 0):
        polls = fx.Int32(0)
        while cur < fx.Int64(val):
            polls = polls + fx.Int32(1)
            if polls >= fx.Int32(max_iters):
                _device_trap()
            cur = fx.Int64(load_i64_acquire(addr_i64))
    else:
        while cur < fx.Int64(val):
            cur = fx.Int64(load_i64_acquire(addr_i64))
    return cur


@flyc.jit
def spin_until_shifted_eq_i64(addr_i64, val, *, shift):
    """Spin until an i64 flag shifted right by ``shift`` equals ``val``; returns the flag.

    Unlike a ``>=`` wait it stays correct when the generation in the high bits wraps.
    """
    cur = fx.Int64(load_i64_acquire(addr_i64))
    while (cur >> fx.Int64(shift)) != fx.Int64(val):
        cur = fx.Int64(load_i64_acquire(addr_i64))
    return cur


@flyc.jit
def spin_until_ge_i32_system(addr_i64, val, *, acquire=False, sleep=True):
    """Spin on a system-visible i32 flag until it reaches ``val``."""
    cur = fx.Int32(load_i32_global_system(addr_i64, acquire=acquire))
    while cur < fx.Int32(val):
        if fx.const_expr(sleep):
            fx.rocdl.s_sleep(1)
        cur = fx.Int32(load_i32_global_system(addr_i64, acquire=acquire))
    return cur


@flyc.jit
def spin_until_ge_i32_agent(addr_i64, val, *, sleep=True):
    """Spin on an agent-visible i32 flag until it reaches ``val``."""
    cur = fx.Int32(load_i32_global_agent(addr_i64))
    while cur < fx.Int32(val):
        if fx.const_expr(sleep):
            fx.rocdl.s_sleep(1)
        cur = fx.Int32(load_i32_global_agent(addr_i64))
    return cur


def _load_i32_counter(addr_i64, system, acquire):
    if system:
        return fx.Int32(load_i32_global_system(addr_i64, acquire=acquire))
    return fx.Int32(load_i32_global_agent(addr_i64))


@flyc.jit
def spin_until_reached_i32(
    addr_i64, target, *, system=False, acquire=False, max_iters=0
):
    """Spin until the i32 counter at ``addr_i64`` reaches ``target``, for a counter that is
    never reset and wraps at 2**32 as ``target`` does: the wait compares their difference,
    which stays within 2**31 of the target. The counter is agent-visible, or with ``system``
    system-visible (one that a peer or a copy engine writes), where ``acquire`` makes every
    poll an acquire. ``max_iters`` > 0 (compile-time, debug) traps the device after that
    many polls, so a missing producer fails instead of hanging; 0 emits no counter."""
    target = fx.Int32(target)
    cur = _load_i32_counter(addr_i64, system, acquire)
    if fx.const_expr(max_iters > 0):
        polls = fx.Int32(0)
        while cur - target < fx.Int32(0):
            polls = polls + fx.Int32(1)
            if polls >= fx.Int32(max_iters):
                _device_trap()
            fx.rocdl.s_sleep(1)
            cur = _load_i32_counter(addr_i64, system, acquire)
    else:
        while cur - target < fx.Int32(0):
            # FlyDSL has no typed sleep API; this wrapper emits s_sleep in the ISA.
            fx.rocdl.s_sleep(1)
            cur = _load_i32_counter(addr_i64, system, acquire)


@flyc.jit
def spin_until_reached_i32_agent(addr_i64, target):
    """``spin_until_reached_i32`` on an agent-visible counter."""
    spin_until_reached_i32(addr_i64, target)


@flyc.jit
def spin_until_reached_i32_system(addr_i64, val, *, acquire=False, sleep=True):
    """spin_until_ge_i32_system for a counter that wraps: waits until ``flag - val`` (wrapping i32) is >= 0.

    A plain signed ``flag < val`` passes at once when ``val`` has wrapped to INT_MIN; the difference stays right
    across the wrap while the flag is less than 2**31 steps from ``val``.
    """
    cur = fx.Int32(load_i32_global_system(addr_i64, acquire=acquire))
    while cur - fx.Int32(val) < fx.Int32(0):
        if fx.const_expr(sleep):
            fx.rocdl.s_sleep(1)
        cur = fx.Int32(load_i32_global_system(addr_i64, acquire=acquire))
    return cur


@flyc.jit
def spin_until_ne_i32_agent(addr_i64, val, *, sleep=True):
    """Spin on an agent-visible i32 word while it equals ``val`` (a generation word: no order, so no wrap)."""
    cur = fx.Int32(load_i32_global_agent(addr_i64))
    while cur == fx.Int32(val):
        if fx.const_expr(sleep):
            fx.rocdl.s_sleep(1)
        cur = fx.Int32(load_i32_global_agent(addr_i64))
    return cur


@flyc.jit
def spin_until_eq_i32(addr_i64, val):
    """Spin until an i32 flag equals ``val``."""
    cur = fx.Int32(load_i32_acquire(addr_i64))
    while cur != fx.Int32(val):
        cur = fx.Int32(load_i32_acquire(addr_i64))
    return cur


@flyc.jit
def spin_from_until_eq_i32(addr_i64, val, cur):
    """spin_until_eq_i32 from a first read ``cur`` of the flag issued earlier."""
    while cur != fx.Int32(val):
        cur = fx.Int32(load_i32_acquire(addr_i64))
    return cur


@flyc.jit
def spin_until_gt_i32(addr_i64, val):
    """Spin until an i32 flag exceeds ``val`` and return the observed value."""
    cur = fx.Int32(load_i32_acquire(addr_i64))
    while cur <= fx.Int32(val):
        cur = fx.Int32(load_i32_acquire(addr_i64))
    return cur


def wait_i32_until_equals(addr_i64, expected):
    """Compatibility wrapper for the historical MegaMoE wait helper."""
    spin_until_eq_i32(addr_i64, expected)


def wait_i32_until_greater_than(addr_i64, expected):
    """Compatibility wrapper returning the first i32 value above ``expected``."""
    return spin_until_gt_i32(addr_i64, expected)


@flyc.jit
def wait_i64_until_equals(addr_i64, expected):
    """Spin until a system-visible i64 flag equals ``expected``."""
    cur = fx.Int64(load_i64_acquire(addr_i64))
    while cur != fx.Int64(expected):
        cur = fx.Int64(load_i64_acquire(addr_i64))


def store_i32_system(addr_i64, offset, val):
    """System-scope release i32 store at ``addr_i64 + offset*4``."""
    off = arith.unwrap(offset)
    off64 = fx.Uint64(fx.Uint32(off)) if off.type == T.i32 else fx.Int64(off)
    addr = fx.Int64(addr_i64) + fx.Int64(off64) * 4
    fx.generic_store(
        _to_ptr_global(addr),
        fx.Int32(val),
        memory_order=fx.AtomicOrdering.Release,
        syncscope="one-as",
    )


def store_i64_global_system(addr_i64, val):
    """System-scope release i64 store to ``addr_i64``."""
    fx.generic_store(
        _to_ptr_global(addr_i64, fx.Int64, 8),
        fx.Int64(val),
        memory_order=fx.AtomicOrdering.Release,
        syncscope="one-as",
    )


def store_i32_global(addr_i64, val):
    """Plain (non-atomic) global i32 store to ``addr_i64``."""
    fx.ptr_store(fx.Int32(val), _to_ptr_global(addr_i64))


def store_i64_global(addr_i64, val):
    """Plain (non-atomic) global i64 store to ``addr_i64``."""
    fx.ptr_store(fx.Int64(val), _to_ptr_global(addr_i64, fx.Int64, 8))


# FlyDSL has no wrapper for the two instructions below.
def hw_xcc_id():
    """Wave-uniform XCC (die) index of the executing wave."""
    return fx.Int32(
        llvm.InlineAsmOp(
            T.i32,
            [],
            "s_getreg_b32 $0, hwreg(HW_REG_XCC_ID, 0, 4)",
            "=s",
            has_side_effects=True,
        ).result
    )


def invalidate_l1():
    """``buffer_inv sc0``: a work-group-scope invalidate; the XCD's L2 is untouched.

    On gfx950 it does not drop a line this CU already holds, so a plain load after it
    can still return a value cached before another work-group or GPU overwrote the
    word. It suffices only when the CU first reads the guarded data after the wait;
    otherwise use an agent/system acquire (``buffer_inv sc1`` / ``sc0 sc1``) or loads
    with sc0 | sc1.
    """
    llvm.InlineAsmOp(
        None, [], "buffer_inv sc0\ns_waitcnt vmcnt(0)", "", has_side_effects=True
    )


def store_i32_global_agent_release(addr_i64, val):
    """Agent-one-as release store to a global i32 address."""
    fx.generic_store(
        _to_ptr_global(addr_i64),
        fx.Int32(val),
        memory_order=fx.AtomicOrdering.Release,
        syncscope=fx.rocdl.SyncScope.AgentOneAs,
    )


def store_i32_global_system_monotonic(addr_i64, val):
    """System-visible monotonic store to a global i32 address."""
    fx.generic_store(
        _to_ptr_global(addr_i64),
        fx.Int32(val),
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=fx.rocdl.SyncScope.OneAs,
    )


def store_i32_global_system_release(addr_i64, val):
    """System-visible release store to a global i32 address."""
    fx.generic_store(
        _to_ptr_global(addr_i64),
        fx.Int32(val),
        memory_order=fx.AtomicOrdering.Release,
        syncscope=fx.rocdl.SyncScope.OneAs,
    )


def fence_acquire(syncscope):
    """Emit an acquire fence for the selected AMDGPU memory scope."""
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope=syncscope)


def fence_release(syncscope):
    """Emit a release fence for the selected AMDGPU memory scope."""
    fx.memory_fence(ordering=fx.AtomicOrdering.Release, syncscope=syncscope)


def fence_system_acquire():
    """System-scope acquire fence."""
    fence_acquire(fx.rocdl.SyncScope.OneAs)


def fence_system_release():
    """System-scope release fence."""
    fence_release(fx.rocdl.SyncScope.OneAs)


def fence_agent_acquire():
    """Agent-scope acquire fence."""
    fence_acquire(fx.rocdl.SyncScope.AgentOneAs)


def fence_agent_release():
    """Agent-scope release fence."""
    fence_release(fx.rocdl.SyncScope.AgentOneAs)


def load_i64_global(addr_i64):
    """Relaxed global i64 load from ``addr_i64``."""
    return fx.ptr_load(_to_ptr_global(addr_i64, fx.Int64, 8))


def atomic_add_global_at(addr_i64, val, syncscope="one-as"):
    """Monotonic global fetch-add with configurable agent/system visibility."""
    dtype = (
        fx.Int32
        if isinstance(val, int)
        else fx.Int64 if fx.as_ir_value(val).type == T.i64 else fx.Int32
    )
    ptr = _to_ptr_global(addr_i64, dtype, dtype.width // 8)
    return fx.atomic_add(ptr, dtype(val), syncscope=syncscope)


def atomic_or_global_at(addr_i64, val, syncscope="one-as"):
    """Monotonic global fetch-or with configurable agent/system visibility."""
    ptr = _to_ptr_global(addr_i64, fx.Int32, 4)
    return fx.atomic_or(ptr, fx.Int32(val), syncscope=syncscope)


def atomic_add_agent(addr_i64, val):
    """Agent-scope monotonic global fetch-and-add."""
    return atomic_add_global_at(addr_i64, val, syncscope=fx.rocdl.SyncScope.Agent)


def _llvm_ptr_global(addr_i64):
    """Raw ``!llvm.ptr<1>`` for LLVM-dialect ops that reject FlyDSL pointers."""
    return llvm.IntToPtrOp(
        llvm.PointerType.get(address_space=1), arith.unwrap(fx.Int64(addr_i64))
    ).result


def _av_scope(syncscope):
    return llvm.MetadataAsValueOp(
        ir.Attribute.parse(f'#llvm.md_node<#llvm.md_string<"{syncscope}">>')
    ).result


def av_store_b128(addr_i64, val, syncscope="agent"):
    """Store-available 128-bit global store at ``syncscope``.

    ``llvm.amdgcn.av.store.b128`` makes the payload available at the given
    scope by itself, which is what an ``amdgcn-av:none`` release relies on.
    The scope operand must be an MD node wrapping the scope string.
    """
    v4i32 = ir.VectorType.get([4], T.i32)
    data = llvm.BitcastOp(v4i32, arith.unwrap(val)).res
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.av.store.b128",
        [_llvm_ptr_global(addr_i64), data, _av_scope(syncscope)],
        [],
        [],
    )


def atomic_add_agent_acq_rel_av_none(addr_i64, val):
    """Agent-scope acq_rel global fetch-and-add without cache-wide maintenance.

    ``!mmra !{"amdgcn-av", "none"}`` removes the release's make-available and
    the acquire's make-visible steps (no ``buffer_wbl2``/``buffer_inv``); the
    RMW still synchronizes. Callers must provide payload availability and
    visibility independently through AV accesses or a documented
    target-specific cache-policy protocol.
    """
    op = llvm.AtomicRMWOp(
        llvm.AtomicBinOp.add,
        _llvm_ptr_global(addr_i64),
        arith.unwrap(val),
        llvm.AtomicOrdering.acq_rel,
        syncscope=fx.rocdl.SyncScope.Agent,
        alignment=4,
    )
    op.operation.attributes["llvm.mmra"] = ir.Attribute.parse(
        '#llvm.mmra_tag<"amdgcn-av":"none">'
    )
    return op.res


def atomic_add_agent_acq_rel(addr_i64, val):
    """Agent-scope acq_rel global fetch-and-add under the plain memory model.

    For targets without the AV protocol (RDNA4): the release makes the caller's
    earlier stores available at agent scope and the acquire makes later loads
    see them. No stable ``fx`` atomic takes an ordering, hence the raw LLVM op.
    """
    return llvm.AtomicRMWOp(
        llvm.AtomicBinOp.add,
        _llvm_ptr_global(addr_i64),
        arith.unwrap(val),
        llvm.AtomicOrdering.acq_rel,
        syncscope=fx.rocdl.SyncScope.Agent,
        alignment=4,
    ).res


def atomic_add_agent_one_as(addr_i64, val):
    """Agent-one-as monotonic global fetch-and-add."""
    return atomic_add_global_at(addr_i64, val, syncscope=fx.rocdl.SyncScope.AgentOneAs)


def atomic_add_system(addr_i64, val):
    """System-scope monotonic global fetch-and-add."""
    return atomic_add_global_at(addr_i64, val)


def atomic_add_workgroup(addr_i64, val):
    """Workgroup-scope monotonic shared-memory fetch-and-add."""
    return fx.atomic_add(_to_ptr_shared(addr_i64), fx.Int32(val), syncscope="workgroup")


@dataclass
class GeometryTuningTable:
    """Per-shape token-count -> (block_num, warp_num_per_block) lookup; rounds up
    to the smallest bucket >= count (largest on overflow, mori parity)."""

    dispatch: dict[int, tuple[int, int]] = field(default_factory=dict)
    combine: dict[int, tuple[int, int]] = field(default_factory=dict)

    def __post_init__(self):
        for phase, tbl in (("dispatch", self.dispatch), ("combine", self.combine)):
            for n_tok, (bn, wpb) in tbl.items():
                if bn <= 0 or wpb <= 0:
                    raise ValueError(
                        f"GeometryTuningTable.{phase}[{n_tok}] must be positive, "
                        f"got block_num={bn}, warp_num_per_block={wpb}"
                    )

    @classmethod
    def from_tuning_file(
        cls,
        path,
        *,
        ep_size,
        gfx=None,
        gpu_model=None,
        dtype,
        hidden_dim,
        zero_copy,
        topk=None,
        local_expert_num=None,
        combine_dtype="bf16",
    ):
        """Build a per-op table from ``tuned_dispatch_combine_intranode.csv``."""
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(
                csv.DictReader(line for line in f if not line.lstrip().startswith("#"))
            )

        def _row_match(r, want_dtype, need_zc):
            if (
                r.get("dtype") != want_dtype
                or int(r.get("hidden_dim", -1)) != hidden_dim
            ):
                return False
            if int(r.get("ep_size", ep_size)) != int(ep_size):
                return False
            row_gfx = (r.get("gfx") or "").strip()
            if gfx and row_gfx and row_gfx != gfx:
                return False
            row_model = (r.get("gpu_model") or "").strip()
            if gpu_model and row_model and row_model != gpu_model:
                return False
            if topk is not None and r.get("topk") and int(r["topk"]) != topk:
                return False
            if (
                local_expert_num is not None
                and r.get("local_expert_num")
                and int(r["local_expert_num"]) != local_expert_num
            ):
                return False
            if need_zc:
                zc_raw = (r.get("zero_copy") or "").strip()
                if zc_raw:
                    row_zc = zc_raw.lower() in ("1", "true", "yes")
                    if row_zc != bool(zero_copy):
                        return False
            return True

        def _build(phase, want_dtype, need_zc):
            out = {}
            for r in rows:
                if r.get("phase") != phase or not _row_match(r, want_dtype, need_zc):
                    continue
                out[int(r["num_tokens"])] = (
                    int(r["block_num"]),
                    int(r["warp_num_per_block"]),
                )
            return out

        return cls(
            dispatch=_build("dispatch", dtype, need_zc=False),
            combine=_build("combine", combine_dtype, need_zc=True),
        )

    def lookup(self, phase, num_tokens):
        """Smallest bucket >= num_tokens (largest on overflow); None if empty."""
        tbl = self.dispatch if phase == "dispatch" else self.combine
        if not tbl:
            return None
        if num_tokens in tbl:
            return tbl[num_tokens]
        candidates = [k for k in tbl if k >= num_tokens]
        return tbl[min(candidates)] if candidates else tbl[max(tbl)]
