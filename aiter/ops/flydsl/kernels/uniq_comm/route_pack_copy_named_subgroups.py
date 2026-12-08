# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Frozen helpers for the retained receive route+pack configuration.

Only the fixed public route_pack factory selects these helpers.
Function bodies retain the validated constexpr branches, memory
completion waits and publication protocol.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl import __version__
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm, rocdl

from .route_pack_barriers import compiler_barrier

# FlyDSL 0.5.5 uses LLVM address space 15 for native barrier handles.
# The validated 0.5.0 toolchain used 3; allocation and integer IDs are unchanged.
BARRIER_POINTER_TYPE = (
    "!llvm.ptr<3>" if __version__.startswith("0.5.0") else "!llvm.ptr<15>"
)


def allocate_named_barrier(members):
    # FlyDSL 0.5 has no typed split named-barrier API. The GPU allocation
    # creates the real amdgcn.named.barrier global and dispatch descriptor;
    # a hand-written numeric barrier ID would not allocate hardware state.
    # CDNA5 ISA 5.6.2-5.6.3 requires allocation and a join before a wait.
    handle = gpu.initialize_named_barrier(
        fx.Int32(members).ir_value(), results=[ir.Type.parse("!gpu.named_barrier")]
    )
    cast = ir.Operation.create(
        "builtin.unrealized_conversion_cast",
        operands=[handle],
        results=[ir.Type.parse(BARRIER_POINTER_TYPE)],
    )
    return fx.Int32(llvm.PtrToIntOp(fx.Int32.ir_type, cast.results[0]).result)


@flyc.jit
def named_lds_barrier(barrier: fx.Int32):
    # No typed named LDS-only fence is available in the pinned FlyDSL.
    # Complete this wave's LDS accesses before signaling; explicit memory
    # clobbers preserve compiler ordering without draining STOREcnt.
    llvm.InlineAsmOp(
        res=None,
        operands_=[],
        asm_string="s_wait_dscnt 0",
        constraints="~{memory}",
        has_side_effects=True,
        is_align_stack=False,
    )
    pointer = llvm.IntToPtrOp(
        ir.Type.parse(BARRIER_POINTER_TYPE), barrier.ir_value()
    ).result
    rocdl.s_barrier_signal_var(pointer, 0)
    rocdl.s_barrier_wait(1)
    compiler_barrier()
