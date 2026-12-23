# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Frozen helpers for the retained receive route+pack configuration.

Only the fixed public route_pack factory selects these helpers.
Function bodies retain the validated constexpr branches, memory
completion waits and publication protocol.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load as load,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_store as store,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    ptr_buf_tensor as view,
)

from .route_pack_barriers import stage_barrier
from .route_pack_protocol import CPOL_DEV, _dev_acquire


@flyc.jit
def await_histograms(
    state: fx.Pointer,
    ticket: fx.Int32,
    flags: fx.Constexpr[int],
    producers: fx.Constexpr[int],
    prefix_begin: fx.Constexpr[int],
    prefix_workers: fx.Constexpr[int],
    unused_gate: fx.Constexpr[int],
    sleep: fx.Constexpr[int],
):
    tid, bid = fx.thread_idx.x, fx.block_idx.x
    sb = view(state)
    if (bid == 0) & (tid == 0):
        # Retain the serial-replay state ABI. Payload consumers never read
        # this gate; they wait on the later combined completion gate.
        store(sb, unused_gate, ticket, cache_modifier=CPOL_DEV)
    if (bid >= prefix_begin) & (bid < prefix_begin + prefix_workers):
        if tid < 32:
            pending = fx.Int32(1)
            while pending != 0:
                _dev_acquire()
                values = []
                for part in range_constexpr((producers + 31) // 32):
                    values.append(
                        load(sb, flags + part * 32 + tid, cache_modifier=CPOL_DEV)
                    )
                pending = fx.Int32(0)
                for part in range_constexpr(len(values)):
                    if part * 32 + tid < producers:
                        pending = pending | fx.Int32(fx.Int32(values[part]) != ticket)
                for shift in range_constexpr(5):
                    pending = pending | fx.gpu.shuffle_xor(pending, 1 << shift, 32)
                # FlyDSL 0.5 has no typed readfirstlane/sleep. All producers
                # and this prefix cohort are resident by launch contract.
                pending = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, pending))
                if pending != 0:
                    fx.rocdl.s_sleep(sleep)
        stage_barrier(True)
        _dev_acquire()
