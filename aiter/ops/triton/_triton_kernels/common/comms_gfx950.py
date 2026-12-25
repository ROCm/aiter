# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Triton device helpers of the multi-GPU comms kernels, for gfx950: the @triton.jit
counterparts of the Gluon helpers in _gluon_kernels/common/comms_gfx950.py (bf16 word
packing, the 0xFFFF empty mark) and bounded waits with the error record.

The IPC buffer of each rank starts with the error record [flag, rank, colour, site]
(ERROR_BYTES, see aiter/ops/triton/comms/ipc_buffers.py). A wait that passes its time
limit writes the record into the buffer of every rank; a wait that sees its own record
set stops too, so one rank that never arrives stops every rank with a record instead
of a hang."""

import triton
import triton.language as tl

ERROR_BYTES: tl.constexpr = tl.constexpr(256)
_SENT_SIGN: tl.constexpr = tl.constexpr(-0x7FFF8000)  # 0x80008000


@triton.jit
def canon(w):
    """A 16-bit word 0xFFFF becomes 0x7FFF: still a NaN, but not the empty mark."""
    x = w ^ -1
    nz = ((x & 0x7FFF7FFF) + 0x7FFF7FFF) | x
    return w ^ ((nz & _SENT_SIGN) ^ _SENT_SIGN)


@triton.jit
def bf_lo(w):
    return (w << 16).to(tl.float32, bitcast=True)


@triton.jit
def bf_hi(w):
    return (w & -65536).to(tl.float32, bitcast=True)


@triton.jit
def pack_bf16(lo, hi):
    """Two fp32 values to one dword of 2 bf16 (round to nearest even), lo first."""
    return tl.inline_asm_elementwise(
        "v_cvt_pk_bf16_f32 $0, $1, $2", "=v,v,v", [lo, hi], tl.int32, True, 1
    )


@triton.jit
def now(x):
    """The 100 MHz real-time counter (s_memrealtime), a uniform int64. x: any value of
    the kernel, so the read stays in program order."""
    return tl.inline_asm_elementwise(
        "s_memrealtime $0\ns_waitcnt lgkmcnt(0)",
        "=s,s",
        [x],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def no_deadline(ticks):
    """The deadline of a wait before its first step: -1, int64 (ticks may come in as an
    int32 kernel argument)."""
    return ticks.to(tl.int64) * 0 - 1


@triton.jit
def wait_state(err_ptr, deadline, ticks):
    """One step of a bounded wait. err_ptr: the flag word of this rank's error record;
    deadline: -1 before the first step; ticks: the time limit in 100 MHz ticks. Returns
    failed (0 waiting, 1 timed out, 2 a rank recorded an error) and the deadline."""
    t = now(ticks)
    deadline = tl.where(deadline < 0, t + ticks.to(tl.int64), deadline)
    err = tl.load(err_ptr, cache_modifier=".cv")
    failed = tl.where(err != 0, 2, tl.where(t >= deadline, 1, 0))
    return failed, deadline


@triton.jit
def fail_record(err_bases, rank, colour, site, failed):
    """If failed is 1 (this wait timed out): writes [1, rank, colour, site] into the
    error record of each rank (err_bases: an int64 vector of the buffer starts). The
    high pair goes first: waiters read the low word."""
    if failed == 1:
        rec = err_bases.to(tl.pointer_type(tl.int64))
        z = err_bases * 0  # int64; rank and site may be constexpr ints
        hi = ((z + site) << 32) | (z + colour)
        lo = ((z + rank) << 32) | 1
        tl.store(rec + 1, hi, cache_modifier=".wt")
        tl.store(rec, lo, cache_modifier=".wt")
