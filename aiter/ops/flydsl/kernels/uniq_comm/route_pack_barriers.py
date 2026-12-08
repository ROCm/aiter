# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Frozen helpers for the retained receive route+pack configuration.

Only the fixed public route_pack factory selects these helpers.
Function bodies retain the validated constexpr branches, memory
completion waits and publication protocol.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr


@flyc.jit
def compiler_barrier():
    # FlyDSL 0.5 has no compiler-only memory barrier. In the frozen
    # isa_boundtdm_vmem_m32_191.s LLVM hoists all fourteen LDS B128 reads
    # before output, despite the source's four-vector groups. This empty
    # memory clobber keeps the next group's reads after the preceding
    # stores without imposing hardware completion or visibility semantics.
    llvm.InlineAsmOp(
        res=None,
        operands_=[],
        asm_string="",
        constraints="~{memory}",
        has_side_effects=True,
        is_align_stack=False,
    )


@flyc.jit
def stage_barrier(lds_only: fx.Constexpr[bool] = False):
    if const_expr(lds_only):
        # fx.gpu.barrier() has global-memory visibility semantics and emits
        # s_wait_storecnt 0 at the pack epilogue (isa_blocks_091). FlyDSL 0.5
        # lacks an LDS-only barrier/fence. Shader Guide 4.3.6 pp. 74-77 defines
        # the -1 WG barrier; explicit DScnt waits cover shared reads/writes.
        # The memory clobber prevents compiler motion. Callers still drain
        # DEV stores at publication/kernel completion with _dev_release().
        llvm.InlineAsmOp(
            res=None,
            operands_=[],
            asm_string="s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1",
            constraints="~{memory}",
            has_side_effects=True,
            is_align_stack=False,
        )
    else:
        fx.gpu.barrier()
