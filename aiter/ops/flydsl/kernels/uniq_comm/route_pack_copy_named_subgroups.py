# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Frozen helpers for the retained receive route+pack configuration.

Only the fixed public route_pack factory selects these helpers.
Function bodies retain the validated constexpr branches, memory
completion waits and publication protocol.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm, rocdl
from aiter.ops.flydsl.kernels.tensor_shim import buf_base_i64
from .route_pack_barriers import compiler_barrier, stage_barrier
from .route_pack_copy_blocks import store_scale_vectors
from .route_pack_output_banks import store_banked_payload


def allocate_named_barrier(members):
    # FlyDSL 0.5 has no typed split named-barrier API. The GPU allocation
    # creates the real amdgcn.named.barrier global and dispatch descriptor;
    # a hand-written numeric barrier ID would not allocate hardware state.
    # CDNA5 ISA 5.6.2-5.6.3 requires allocation and a join before a wait.
    handle = gpu.initialize_named_barrier(
        fx.Int32(members).ir_value(), results=[ir.Type.parse("!gpu.named_barrier")])
    cast = ir.Operation.create("builtin.unrealized_conversion_cast",
        operands=[handle], results=[ir.Type.parse("!llvm.ptr<3>")])
    return fx.Int32(llvm.PtrToIntOp(fx.Int32.ir_type, cast.results[0]).result)


@flyc.jit
def named_lds_barrier(barrier: fx.Int32):
    # No typed named LDS-only fence is available in the pinned FlyDSL.
    # Complete this wave's LDS accesses before signaling; explicit memory
    # clobbers preserve compiler ordering without draining STOREcnt.
    llvm.InlineAsmOp(res=None, operands_=[], asm_string="s_wait_dscnt 0",
        constraints="~{memory}", has_side_effects=True, is_align_stack=False)
    pointer = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), barrier.ir_value()).result
    rocdl.s_barrier_signal_var(pointer, 0)
    rocdl.s_barrier_wait(1)
    compiler_barrier()
