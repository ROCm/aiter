# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import torch.distributed as dist


def ranks_differ(out: torch.Tensor, res_out: torch.Tensor) -> bool:
    """Check whether any output or residual bits differ across the Gloo group."""
    mine = torch.cat(
        [
            out.view(torch.uint8).flatten().int(),
            res_out.view(torch.uint8).flatten().int(),
        ]
    ).cpu()
    parts = [torch.empty_like(mine) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, mine)  # gloo: CPU tensors
    return not all(torch.equal(parts[0], p) for p in parts)
