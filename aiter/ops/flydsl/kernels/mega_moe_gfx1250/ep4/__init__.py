# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Opt-in single-launch compact dispatch, expert GEMMs and combine on gfx1250.

Set AITER_MEGA_EP4_STREAM=1 on all peers before sizing the communicator.
The choice is collective: it uses the model and the common receive bound,
never the local token count, a host readback or a prediction of the routing.
The normal compact pipeline remains available for other steps.
"""

import os

from ..recipe import ExpertComputeConfig

WORLD, HIDDEN, INTER, EXPERTS, TOPK = 4, 5120, 2304, 384, 6
LOCAL = EXPERTS // WORLD
TILE_M = 128
FLAG_ROWS = 64
FLAG_BYTES = 256
WIRE = (HIDDEN // 2 + HIDDEN // 32 + 127) // 128 * 128
WORKERS = 512
PRODUCERS = 128
# Per-rank symmetric control, in bytes. The exchange is 4 * 384 dwords;
# then 128 replicated dispatch-complete lines and one close flag per peer.
SENT_OFFSET = 32 << 10
CLOSE_OFFSET = 72 << 10
FLAGS_OFFSET = 84 << 10

# W1, W1 scales, W2, W2 scales. One transient physical expert, never a
# mutation of the caller's logical weights. The first line holds its tag.
_ELEMENTS = HIDDEN * INTER
PLANES = (_ELEMENTS, _ELEMENTS // 16, _ELEMENTS // 2, _ELEMENTS // 32)
SHARD_BYTES = FLAG_BYTES + sum(PLANES)


def regions(config, *, legacy=False):
    """Additional symmetric storage. The keyword VMM bound omits inter_dim."""
    if os.environ.get("AITER_MEGA_EP4_STREAM", "0") != "1":
        return {}
    g = config.geometry
    if (
        not config.stage1_fused
        or not config.stage2_fused
        or config.dispatch_wire != "fp4"
        or config.recipe.post_expert_norm
        or config.recipe.compute != ExpertComputeConfig()
        or (g.world_size, g.model_dim, g.experts, g.topk)
        != (WORLD, HIDDEN, EXPERTS, TOPK)
        or (not legacy and g.inter_dim != INTER)
        or g.max_tokens_per_rank not in (1024, 2048, 4096, 8192, 16384, 32768)
    ):
        return {}
    from ..compact_plan import compact_row_capacity

    # The helper takes a suffix only when its *padded* load afterwards is
    # smaller than the previous maximum. The same row bound still suffices.
    rows = compact_row_capacity(
        max_recv=config.max_recv, topk=TOPK, experts_per_rank=LOCAL, tile_m=TILE_M
    )
    return {
        "disp_out": rows * WIRE,
        "ep_rowmap": (rows + 1) * 8,
        "ep4_stream": FLAGS_OFFSET + rows // FLAG_ROWS * FLAG_BYTES + SHARD_BYTES,
    }


def build(config, res, device):
    """Create the queue only where all workers can be resident together."""
    if "ep4_stream" not in res.arena.layout.offsets:
        return None
    from aiter.jit.utils.chip_info import get_cu_num_device, get_gfx_runtime

    if (
        get_gfx_runtime() != "gfx1250"
        or get_cu_num_device(device.index) != WORKERS // 2
    ):
        return None
    from .launch import Stream

    return Stream(config, res, device)
