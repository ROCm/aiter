# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Frozen helpers for the retained receive route+pack configuration.

Only the fixed public route_pack factory selects these helpers.
Function bodies retain the validated constexpr branches, memory
completion waits and publication protocol.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr


@flyc.jit
def copy_task_number(physical: fx.Int32, order: fx.Constexpr[int]):
    if const_expr(order == 1):
        return physical % 64 * 8 + physical // 64
    elif const_expr(order == 2):
        others = physical - 64
        return (physical < 64).select(physical * 8 + 7,
                                      others % 64 * 8 + others // 64)
    elif const_expr(order == 3):
        others = physical - 64
        return (physical < 64).select(physical * 8 + 7,
                                      others // 7 * 8 + others % 7)
    elif const_expr(order in (4, 5, 6)):
        group = {4: 32, 5: 16, 6: 8}[order]
        expert = physical % group + physical // (8 * group) * group
        worker = physical // group % 8
        return expert * 8 + worker
    else:
        return physical
