# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Device helper that waits for arrival counters, which a remote put (SDMA or RDMA) increments
after its data lands.
"""

import triton
import triton.language as tl

# The value that a timed-out wait writes to its error flag.
ARRIVAL_WAIT_TIMEOUT = 2
_TIMEOUT = tl.constexpr(ARRIVAL_WAIT_TIMEOUT)
# About 20 s of spinning. Then the wait gives up and flags a timeout instead of hanging.
_MAX_SPINS = tl.constexpr(20_000_000)


@triton.jit
def wait_counters(addr_ptr, count, target, err_ptr, BLOCK: tl.constexpr):
    """
    Spin until each of the `count` int32 counters, whose addresses are at addr_ptr (int64),
    reaches `target`. The comparison wraps at 2^32. The system-scope acquire also invalidates
    the caches of this compute unit, so later loads see the data that the puts wrote. On a
    timeout, write ARRIVAL_WAIT_TIMEOUT to err_ptr and continue.
    """
    index = tl.arange(0, BLOCK)
    mask = index < count
    counters = tl.load(addr_ptr + index, mask=mask, other=0).to(
        tl.pointer_type(tl.int32)
    )
    done = 0
    spins = 0
    while done == 0:
        value = tl.atomic_add(counters, 0, mask=mask, sem="acquire", scope="sys")
        done = tl.min(tl.where(mask, (value - target) >= 0, 1).to(tl.int32), axis=0)
        spins += 1
        if spins > _MAX_SPINS:
            tl.store(err_ptr, _TIMEOUT)
            done = 1
