# SPDX-License-Identifier: MIT

"""Host side of `_gluon_kernels/gfx1250/moe/moe_down_stay_a8w4.py`: checks the operands and
launches the kernel."""

import torch

from aiter.ops.triton._gluon_kernels.gfx1250.moe import moe_down_stay_a8w4 as kernels
from aiter.ops.triton._gluon_kernels.gfx1250.moe.moe_op_gemm_a8w4 import (
    get_moe_a8w4_layouts,
)
from aiter.ops.triton.utils import first_chiplet as placement

GROUPS = 256
COUNTER_WORDS = 192
FORMS = {128: (2, 64, 8), 64: (3, 32, 8)}
_LAYOUTS = (
    "WMMA_LAYOUT",
    "DOT_LAYOUT_X",
    "DOT_LAYOUT_W",
    "DOT_LAYOUT_X_SCALES",
    "DOT_LAYOUT_X_SCALES_HALF",
    "DOT_LAYOUT_W_SCALES",
    "SHARED_LAYOUT_X",
    "SHARED_LAYOUT_X_SCALES",
    "SHARED_LAYOUT_W_SCALES",
    "X_SCALES_LOAD_LAYOUT",
)


MOST_EXPERTS = 127


def serves(x, w, hist, block_m: int, *, near: bool, w_by_input: bool, split_scales: bool = False) -> bool:
    experts = w.shape[0]
    whole = w.numel() == experts << 24 and hist.numel() == experts and experts <= MOST_EXPERTS
    return near and w_by_input and not split_scales and whole and block_m in FORMS and x.shape[1] == 4096


def moe_down_stay(
    x, w, x_scales, w_scales, hist, first_rows, tiles, counters, block_m: int,
    *, near: bool, w_by_input: bool, ahead: bool = True, halves: bool = True,
) -> torch.Tensor:
    if not serves(x, w, hist, block_m, near=near, w_by_input=w_by_input):
        raise ValueError("the staying kernel does not take this tile, these weights or this many experts")
    assert x.is_contiguous() and x_scales.is_contiguous() and first_rows.numel() >= hist.numel()
    assert counters.numel() >= COUNTER_WORDS and counters.dtype == torch.int32
    full, half = (
        get_moe_a8w4_layouts(
            num_warps=4,
            BLOCK_M=rows,
            BLOCK_N=512,
            BLOCK_K=256,
            ctas_per_cga=[1, 1],
            ACTIVATION_REDUCTION_N=1,
            PRESHUFFLED=False,
            SWIZZLE_MX_SCALE="GFX1250_SCALE",
            is_x_microscaled=True,
            has_quant_static_scale=False,
            apply_swiglu=False,
            GatherIndx=None,
            is_prefill=True,
            w_by_input=True,
        )
        for rows in (block_m, block_m // 2)
    )
    full["DOT_LAYOUT_X_SCALES_HALF"] = half["DOT_LAYOUT_X_SCALES"]
    buffers, piece, claim = FORMS[block_m]
    y = torch.empty((x.shape[0], 8192), dtype=torch.bfloat16, device=x.device)
    kernels.moe_down_stay[(GROUPS,)](
        y,
        x,
        x_scales,
        w,
        w_scales,
        hist,
        first_rows,
        tiles,
        counters,
        tiles.numel(),
        placement.FIRST_CHIPLET,
        N=8192,
        K=4096,
        BLOCK_M=block_m,
        BLOCK_N=512,
        BLOCK_K=256,
        NUM_BUFFERS=buffers,
        PIECE=piece,
        AHEAD=ahead,
        CLAIM=claim,
        GROUPS=GROUPS,
        EXPERTS=w.shape[0],
        HALVES=halves,
        num_warps=4,
        waves_per_eu=0,
        **{name: full.get(name) for name in _LAYOUTS},
    )
    return y
