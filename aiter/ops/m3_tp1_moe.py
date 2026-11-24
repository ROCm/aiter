# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3.1 TP1 MoE kernels for gfx950, byte for byte the aiter ops they
replace (op_tests/test_m3_tp1_moe_g2.py).

``moe_g2_p6``: the MXMOE a4w4 GEMM2 (H 6144, I 3072, sort block 128) into
per-route bf16 rows, as aiter's v2 "reduce" GEMM2 with ``per_slot_out`` writes
them, on ragged 256-row expert tiles; ``relayout_w2`` makes its W2 copy at load.
``moe_g2_w8``: the same bytes from 8 waves per CU and per-XCD work queues, for up
to ``MOE_G2_W8_MAX_ROUTES`` route rows (``moe_g2_w8_serves``).
Launches run on the current stream. The entry points raise off gfx950;
``is_supported()`` tells callers in advance.
"""

import torch
from torch import Tensor

from ..jit.core import compile_ops
from ..jit.utils.chip_info import get_gfx_runtime

__all__ = [
    "MOE_G2_W8_MAX_ROUTES",
    "moe_g2_p6",
    "moe_g2_w8",
    "moe_g2_w8_serves",
    "relayout_w2",
]


def _runtime_gfx() -> str:
    """The live arch, or why none was detected (no GPU, or an arch outside GFX_MAP)."""
    try:
        return get_gfx_runtime()
    except (RuntimeError, KeyError) as e:
        return f"no supported GPU ({e})"


def is_supported() -> bool:
    """True when this device runs these kernels (False on a host without a GPU)."""
    return _runtime_gfx() == "gfx950"


def _require_gfx950(what: str) -> None:
    gfx = _runtime_gfx()
    if gfx != "gfx950":
        raise RuntimeError(f"{what} requires gfx950, got {gfx}")


@compile_ops("module_m3_tp1_moe_g2", fc_name="m3_tp1_moe_g2", develop=True)
def _m3_tp1_moe_g2(
    a2: Tensor,
    a2_scale: Tensor,
    w2_b: Tensor,
    w2_bs: Tensor,
    sorted_ids: Tensor,
    sorted_weights: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    cnt: Tensor,
    tiles: Tensor,
    ntiles: Tensor,
    out: Tensor,
    m: int,
    topk: int,
) -> None: ...


def moe_g2_p6(
    a2: Tensor,  # [sorted rows, 1536] uint8: GEMM1's MXFP4 output
    a2_scale: Tensor,  # its sorted, shuffled e8m0 scale bytes
    w2_b: Tensor,  # relayout_w2(...)[0]
    w2_bs: Tensor,  # relayout_w2(...)[1]
    sorted_ids: Tensor,  # moe_sorting, block 128: int32 token | slot << 24
    sorted_weights: Tensor,  # fp32
    sorted_expert_ids: Tensor,  # int32, one per sort block
    num_valid_ids: Tensor,  # int32
    out: Tensor,  # [m, topk, 6144] bf16 route rows
    m: int,
    topk: int,
) -> None:
    """GEMM2 of the MXMOE a4w4 MoE into per-route bf16 rows; at most 4096 sort
    blocks (``sorted_ids.numel() // 128``, about 127K tokens at top-4)."""
    _require_gfx950("moe_g2_p6")
    blocks = sorted_ids.numel() // 128
    cnt = torch.empty(blocks, dtype=torch.int32, device=out.device)
    tiles = torch.empty((blocks, 4), dtype=torch.int32, device=out.device)
    ntiles = torch.empty(1, dtype=torch.int32, device=out.device)
    meta = (sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids)
    _m3_tp1_moe_g2(
        a2, a2_scale, w2_b, w2_bs, *meta, cnt, tiles, ntiles, out, int(m), int(topk)
    )


# moe_g2_w8 stores route rows through 32-bit buffer offsets (0xFFFF0000 marks padding)
MOE_G2_W8_MAX_ROUTES = 0xFFFF0000 // (6144 * 2)


@compile_ops("module_m3_tp1_moe_g2", fc_name="m3_tp1_moe_g2_w8", develop=True)
def _m3_tp1_moe_g2_w8(
    a2: Tensor,
    a2_scale: Tensor,
    w2_b: Tensor,
    w2_bs: Tensor,
    sorted_ids: Tensor,
    sorted_weights: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    cnt: Tensor,
    tiles: Tensor,
    ctl: Tensor,
    out: Tensor,
    m: int,
    topk: int,
) -> None: ...


def moe_g2_w8_serves(m: int, topk: int) -> bool:
    """Whether ``moe_g2_w8`` takes ``m`` tokens at ``topk`` (87380 at top-4)."""
    return m * topk <= MOE_G2_W8_MAX_ROUTES


def moe_g2_w8(
    a2: Tensor,
    a2_scale: Tensor,
    w2_b: Tensor,
    w2_bs: Tensor,
    sorted_ids: Tensor,
    sorted_weights: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    out: Tensor,
    m: int,
    topk: int,
) -> None:
    """``moe_g2_p6``'s route rows, byte for byte, from 8 waves per CU (2 per SIMD)
    taking tiles from per-XCD work queues; same arguments, and ``moe_g2_w8_serves``."""
    _require_gfx950("moe_g2_w8")
    blocks = sorted_ids.numel() // 128
    cnt = torch.empty(blocks, dtype=torch.int32, device=out.device)
    tiles = torch.empty((blocks, 4), dtype=torch.int32, device=out.device)
    ctl = torch.empty(9, dtype=torch.int32, device=out.device)
    meta = (sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids)
    _m3_tp1_moe_g2_w8(
        a2, a2_scale, w2_b, w2_bs, *meta, cnt, tiles, ctl, out, int(m), int(topk)
    )


def relayout_w2(w2_q: Tensor, w2_s: Tensor) -> tuple[Tensor, Tensor]:
    """The W2 copy ``moe_g2_p6`` reads, from the raw (unshuffled) MXFP4 weight
    ``[E, H, I / 2]`` and its e8m0 scales ``[E, H, I / 32]``: a column-interleaved
    MFMA preshuffle in which lane ``kb * 16 + q`` of MFMA ``J`` holds column
    ``64 * wb + 4 * q + J``, so a lane ends with 4 adjacent output columns.
    B ``[E, H / 64, I / 256, J4, h2, kb4, q16, 16 B]``, scales ``[E, H / 64,
    I / 256, kb4, q16, d2, (h2, jl2)]``; flat uint8 tensors."""
    e, h, ib = w2_q.shape
    kt = (ib * 2) // 256
    q = w2_q.contiguous().view(torch.uint8).view(e, h // 64, 16, 4, kt, 2, 4, 16)
    bm = q.permute(0, 1, 4, 3, 5, 6, 2, 7).contiguous()
    s = w2_s.contiguous().view(torch.uint8).view(e, h // 64, 16, 2, 2, kt, 2, 4)
    bs = s.permute(0, 1, 5, 7, 2, 3, 6, 4).contiguous()
    return bm.view(-1), bs.view(-1)
