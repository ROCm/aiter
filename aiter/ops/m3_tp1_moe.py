# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3.1 TP1 MoE kernels for gfx950, byte for byte the aiter ops they
replace (op_tests/test_m3_tp1_moe_g2.py, test_m3_tp1_moe_sort.py).

``moe_g2_p6``: the MXMOE a4w4 GEMM2 (H 6144, I 3072, sort block 128) into
per-route bf16 rows, as aiter's v2 "reduce" GEMM2 with ``per_slot_out`` writes
them, on ragged 256-row expert tiles; ``relayout_w2`` makes its W2 copy at load.
``moe_g2_w8``: the same bytes from 8 waves per CU and per-XCD work queues, for up
to ``MOE_G2_W8_MAX_ROUTES`` route rows (``moe_g2_w8_serves``).
``moe_sort``: the MoE sort of the MXMOE pipeline (128 experts, top-4, 128-row
blocks) and ``moe_g2_w8``'s tile list in one launch, as a presort for
``aiter.fused_moe.register_presorted_moe``; ``moe_g2_w8_tiles`` runs the GEMM2
on that tile list.
Launches run on the current stream. The entry points raise off gfx950;
``is_supported()`` tells callers in advance.
"""

import torch
from torch import Tensor

from ..jit.core import compile_ops
from ..jit.utils.chip_info import get_gfx_runtime

__all__ = [
    "MOE_G2_W8_MAX_ROUTES",
    "MOE_SORT_MAX_TOKENS",
    "moe_g2_p6",
    "moe_g2_w8",
    "moe_g2_w8_serves",
    "moe_g2_w8_tiles",
    "moe_sort",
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
    ctl = torch.empty(10, dtype=torch.int32, device=out.device)
    meta = (sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids)
    _m3_tp1_moe_g2_w8(
        a2, a2_scale, w2_b, w2_bs, *meta, cnt, tiles, ctl, out, int(m), int(topk)
    )


@compile_ops("module_m3_tp1_moe_g2", fc_name="m3_tp1_moe_g2_w8_tiles", develop=True)
def _m3_tp1_moe_g2_w8_tiles(
    a2: Tensor,
    a2_scale: Tensor,
    w2_b: Tensor,
    w2_bs: Tensor,
    sorted_ids: Tensor,
    sorted_weights: Tensor,
    tiles: Tensor,
    ctl: Tensor,
    out: Tensor,
    m: int,
    topk: int,
) -> None: ...


def moe_g2_w8_tiles(
    a2: Tensor,
    a2_scale: Tensor,
    w2_b: Tensor,
    w2_bs: Tensor,
    sorted_ids: Tensor,
    sorted_weights: Tensor,
    tiles: Tensor,
    ctl: Tensor,
    out: Tensor,
    m: int,
    topk: int,
) -> None:
    """``moe_g2_w8`` on the tile list and work-queue state ``moe_sort`` wrote
    (``g2_tiles`` / ``g2_ctl``) for this sort: no tile prepass. The kernel re-zeroes
    the work queues when it finishes, so a later call on the same tile list runs
    them all again; two calls must not run concurrently on one ``g2_ctl``."""
    _require_gfx950("moe_g2_w8_tiles")
    meta = (sorted_ids, sorted_weights, tiles, ctl)
    _m3_tp1_moe_g2_w8_tiles(a2, a2_scale, w2_b, w2_bs, *meta, out, int(m), int(topk))


MOE_SORT_MAX_TOKENS = 32768  # one WG per expert holds 64 tokens per thread


@compile_ops("module_m3_tp1_moe_g2", fc_name="m3_tp1_moe_sort", develop=True)
def _m3_tp1_moe_sort(
    topk_ids: Tensor,
    topk_weights: Tensor,
    num_local_tokens: Tensor | None,
    sorted_ids: Tensor,
    sorted_weights: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    m_indices: Tensor,
    reverse_sorted: Tensor,
    tiles: Tensor,
    ctl: Tensor,
) -> None: ...


def moe_sort(
    topk_ids: Tensor, topk_weights: Tensor, num_local_tokens: Tensor | None = None
) -> dict:
    """Sort a top-4 routing over 128 experts into 128-row blocks in one launch: the
    arrays aiter's moe_sorting writes for the MXMOE pipeline (same bytes where it
    writes them; a token that names an expert twice routes there once), as a dict
    ``register_presorted_moe`` takes, plus ``g2_tiles`` / ``g2_ctl`` for
    ``moe_g2_w8_tiles``. ``topk_ids`` int32 / ``topk_weights`` fp32 ``[M, 4]``, M at
    most ``MOE_SORT_MAX_TOKENS``; ``num_local_tokens``: an int32 tensor of one count."""
    _require_gfx950("moe_sort")
    m = topk_ids.shape[0]
    dev = topk_ids.device
    rows = (m * 4 + 128 * 128 - 4 + 127) // 128 * 128
    i32 = torch.int32
    aux = {
        "sorted_token_ids": torch.empty(rows, dtype=i32, device=dev),
        "sorted_weights": torch.empty(rows, dtype=torch.float32, device=dev),
        "sorted_expert_ids": torch.empty(rows // 128, dtype=i32, device=dev),
        "num_valid_ids": torch.empty(2, dtype=i32, device=dev),
        "m_indices": torch.empty(rows, dtype=i32, device=dev),
        "reverse_sorted": torch.empty(m * 4, dtype=i32, device=dev),
        "g2_tiles": torch.empty((rows // 128, 4), dtype=i32, device=dev),
        "g2_ctl": torch.empty(10, dtype=i32, device=dev),
    }
    _m3_tp1_moe_sort(
        topk_ids,
        topk_weights,
        num_local_tokens,
        aux["sorted_token_ids"],
        aux["sorted_weights"],
        aux["sorted_expert_ids"],
        aux["num_valid_ids"],
        aux["m_indices"],
        aux["reverse_sorted"],
        aux["g2_tiles"],
        aux["g2_ctl"],
    )
    aux.update(
        topk_ids_ptr=topk_ids.data_ptr(),
        topk_weights_ptr=topk_weights.data_ptr(),
        M=m,
        block_m=128,
        num_experts=128,
        topk=4,
    )
    if num_local_tokens is not None:
        aux["num_local_tokens_ptr"] = num_local_tokens.data_ptr()
    return aux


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
