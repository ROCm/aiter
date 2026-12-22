# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Admission and workspace layout of the native compact STREAM kernel."""

from __future__ import annotations

import os

from .protocol import ctl_arena_bytes

COMPACT_TILE = dict(  # noqa: C408 - GEMM builder keyword names
    tile_m=128,
    tile_n=256,
    tile_k=256,
    num_buffers=3,
    tile_n2=256,
    tile_k2=128,
    num_buffers2=3,
)
STREAM_PRODUCERS = 128
STREAM_RUN_ROWS = 8
STREAM_FLAG_M = 64
# Bound each launch's 16-bit gather indices/counts and tally LDS. Larger
# requests reuse this profile in equal, rank-synchronized token chunks.
STREAM_MAX_TOKENS = 16384


def compact_reason(config) -> str | None:
    """Decline unvalidated geometries and features before allocating workspace."""
    from aiter import ActivationType, QuantType
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

    from ..recipe import CombineKind, DispatchKind

    if os.environ.get("AITER_MEGAKERNEL", "0").strip() not in ("1", "true", "True"):
        return "AITER_MEGAKERNEL is off"
    geo, recipe = config.geometry, config.recipe
    if (
        config.world_size,
        config.hidden_dim,
        geo.inter_dim,
        config.experts_per_rank,
        config.topk,
    ) != (4, 7168, 2048, 65, 9) or geo.max_tokens_per_rank < 4096:
        return "native STREAM requires EP4 / H7168 / I2048 / E260 / topk9 / T>=4096"
    if get_gfx_runtime() != "gfx1250" or get_cu_num() != 256:
        return "native STREAM requires a 512-WG resident grid on gfx1250"
    if recipe.dispatch is not DispatchKind.COMPACT or config.dispatch_wire != "fp4":
        return "native STREAM needs compact FP4 dispatch"
    if recipe.combine is not CombineKind.FUSED_SCATTER or recipe.post_expert_norm:
        return "native STREAM needs fused scatter without post-expert RMSNorm"
    comp = recipe.compute
    if (
        comp.activation != ActivationType.Silu
        or comp.quant_type != QuantType.per_1x32
        or comp.hidden_pad
        or comp.intermediate_pad
        or comp.swiglu_limit
    ):
        return "native STREAM needs unpadded, unclamped per_1x32 FP4 SiLU GEMMs"
    return None


def wire_row(config) -> int:
    h = config.hidden_dim
    return (h // 2 + h // 32 + 127) // 128 * 128


def compact_caps(config, recv_bound: int, tile_m: int = 128) -> int:
    """The staged plan's worst-case padded row capacity at this alignment."""
    from ..compact_plan import compact_row_capacity

    return compact_row_capacity(
        max_recv=int(recv_bound),
        topk=config.topk,
        experts_per_rank=config.experts_per_rank,
        tile_m=int(tile_m),
    )


def stream_tile_cap(rows: int, tile_m: int = 128) -> int:
    return (int(rows) + STREAM_FLAG_M - 1) // STREAM_FLAG_M


def stream_flag_rel(*, npes, experts_per_rank) -> int:
    b = ctl_arena_bytes(npes=npes, experts_per_rank=experts_per_rank)
    return (b + 4095) // 4096 * 4096


def stream_layout(
    *, npes, experts_per_rank, max_tok_per_rank, row, tile_cap, inverse_rows
):
    """Send lists, run table, source masks, wire rows and the inverse return map.

    Each destination expert reserves max_tok_per_rank send-list entries. Return
    slots are contiguous in numeric segment order; inv restores token/top-k order.
    """
    nseg = int(npes) * int(experts_per_rank)
    npos = 128
    while npos < nseg:
        npos *= 2

    def al(x):
        return (x + 255) // 256 * 256

    send = 0
    segt = al(send + nseg * int(max_tok_per_rank) * 4)
    tsrc = al(segt + (4 * npos + 32) * 4)
    wire = al(tsrc + int(tile_cap) * 4)
    rbase = al(wire + int(max_tok_per_rank) * int(row))
    inv = al(rbase + nseg * 4)
    end = al(inv + int(inverse_rows) * 4)
    return {
        "send": send,
        "send_n": nseg * int(max_tok_per_rank),
        "segt": segt,
        "npos": npos,
        "tsrc": tsrc,
        "wire": wire,
        "rbase": rbase,
        "inv": inv,
        "inverse_rows": int(inverse_rows),
        "bytes": end,
    }


def compact_regions(config) -> dict:
    """Merge native row capacity with staged regions; keep separate control state."""
    if compact_reason(config) is not None:
        return {}
    chunk_tokens = min(config.max_tokens_per_rank, STREAM_MAX_TOKENS)
    caps = compact_caps(config, config.world_size * chunk_tokens)
    ctl = stream_flag_rel(
        npes=config.world_size, experts_per_rank=config.experts_per_rank
    ) + 256 * stream_tile_cap(caps)
    return {
        "disp_out": caps * wire_row(config),
        "ep_rowmap": (caps + 1) * 8,
        "compact_ctl": ctl,
    }
