# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch


def _ff_fused_output(y, accumulate, n_programs, shape, dtype, device):
    """Returns (out, partials) for the fused FF kernels.

    With one program along N and no add to a given y, the kernel stores into
    out and partials is None. Otherwise each program along N stores its
    partial product (in dtype) in partials[pid_n], and _ff_fused_reduce sums them.
    """
    if n_programs == 1 and (y is None or not accumulate):
        if y is None:
            y = torch.empty(shape, dtype=dtype, device=device)
        return y, None
    return y, torch.empty((n_programs, *shape), dtype=dtype, device=device)


def _ff_fused_reduce(y, partials, accumulate):
    """Sums the partials along N in a fixed order and writes the result.

    The sum accumulates in fp32 and is rounded once to the output dtype. With y
    None, returns a new tensor. Otherwise adds the sum to y (accumulate) or
    overwrites y with it, and returns y.
    """
    if y is None:
        return partials.sum(dim=0)
    if accumulate:
        return y.add_(partials.sum(dim=0))
    return torch.sum(partials, dim=0, dtype=y.dtype, out=y)
