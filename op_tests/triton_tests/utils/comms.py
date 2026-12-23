# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import torch.distributed as dist


def _digest(tensor: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Compute two position-sensitive checksums over the raw bytes on the GPU."""
    data = tensor.contiguous().view(torch.uint8).flatten()
    # A byte times a 23-bit weight fits in int32. Accumulate in int64.
    weights = torch.randint(
        1,
        1 << 23,
        (2, data.numel()),
        dtype=torch.int32,
        device=data.device,
        generator=generator,
    )
    return weights.mul_(data).sum(dim=1, dtype=torch.int64)


def ranks_differ(out: torch.Tensor, res_out: torch.Tensor) -> bool:
    """Compare output and residual digests across Gloo ranks. Collisions are possible."""
    # A private generator gives each rank the same weights without changing test inputs.
    gen = torch.Generator(device=out.device).manual_seed(0)
    mine = torch.cat((_digest(out, gen), _digest(res_out, gen))).cpu()
    parts = [torch.empty_like(mine) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, mine)
    return any(not torch.equal(mine, other) for other in parts)
