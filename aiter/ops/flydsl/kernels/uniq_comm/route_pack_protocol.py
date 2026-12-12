# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Frozen helpers for the retained receive route+pack configuration.

Only the fixed public route_pack factory selects these helpers.
Function bodies retain the validated constexpr branches, memory
completion waits and publication protocol.
"""

import flydsl.compiler as flyc
from flydsl._mlir.dialects import llvm as llvm_dialect

CPOL_DEV = 16


@flyc.jit
def _dev_release():
    # Every published buffer store explicitly uses DEV scope. Its STOREcnt
    # acknowledgement therefore comes from that coherence domain (MI400
    # Shader Programming Guide, section 4.2.1, pp. 60-61). Wait for those
    # acknowledgements instead of flushing the entire private cache again.
    # FlyDSL has no compiler-only memory fence: the memory clobber also
    # prevents LLVM from moving stores or the later counter publication.
    llvm_dialect.InlineAsmOp(
        res=None,
        operands_=[],
        asm_string="s_wait_storecnt 0",
        constraints="~{memory}",
        has_side_effects=True,
        is_align_stack=False,
    )


@flyc.jit
def _dev_acquire():
    # Consumers issue DEV-scope loads after the ready counter was observed;
    # they do not consult the private metadata cache. The empty asm is a
    # compiler memory barrier, not a hardware cache invalidation. The typed
    # Agent acquire emits global_inv in the inspected gfx1250 ISA.
    llvm_dialect.InlineAsmOp(
        res=None,
        operands_=[],
        asm_string="",
        constraints="~{memory}",
        has_side_effects=True,
        is_align_stack=False,
    )
