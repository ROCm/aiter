# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Device helpers of the kernels that read IOD-placed weights (gfx1250)."""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr.typing import T

#: hwreg(HW_REG_HW_ID2, offset 0, size 6): QUEUE_ID [3:0], PIPE_ID [5:4].
_HW_ID2_QUEUE_PIPE = 24 | (0 << 6) | ((6 - 1) << 11)


def launch_rotation():
    """Rotation c of the running launch: workgroup b is on IOD domain ((b + c) & 7) >= 4.

    The dispatch of a launch starts on the XCC its hardware queue slot selects:
    c = 4 - PIPE_ID - 4 QUEUE_ID mod 8. Domain d runs on home d ^ 1
    on the reference allocation. Read from HW_ID2, it is the same for every
    workgroup of a launch.
    """
    # Raw: neither fx nor the ROCDL dialect of the pinned FlyDSL has s_getreg.
    imm = fx.Int32(_HW_ID2_QUEUE_PIPE).ir_value()
    v = fx.Int32(_llvm.call_intrinsic(T.i32, "llvm.amdgcn.s.getreg", [imm], [], []))
    return (fx.Int32(4) - (v >> 4) - (v << 2)) & 7
