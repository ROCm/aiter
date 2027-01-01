# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch


def _ff_fused_output(y, accumulate, one_program_n, shape, dtype, device):
    """Returns (y, atomic_y) for the fused FF kernels.

    With one program along N, each element of y gets one partial product, so
    the kernel can store it (atomic_y False) instead of adding it to y. That
    is not possible when the result must be added to a given y (accumulate).
    Otherwise the kernel adds to y, which is zero-filled first unless the
    caller gave it to be added to.
    """
    if y is not None and accumulate:
        return y, True
    if one_program_n:
        if y is None:
            y = torch.empty(shape, dtype=dtype, device=device)
        return y, False
    if y is None:
        return torch.zeros(shape, dtype=dtype, device=device), True
    return y.zero_(), True
