# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The W4A4 expert host on 128-row blocks with the MXFP8 shared expert in the same launch (449-704 rows): one
routing-sort launch writes the tile map and the sorted scale tiles (``common/sort_scales_all.py``), then the routed
GEMM1 + GEMM2 and the shared GEMM1 + GEMM2 run in one persistent launch (``gemm12_a4w4_shared_a8w8``).

Ported from amd-kernels' ``moe/mxfp4_h6144_i768_e128_top4/experts_a4w4_bm128.py`` (Apache-2.0, "Copyright
contributors to the amd-kernels project"): only its shared-expert path at the adaptive-GEMM2 rows is kept, and the
routed W13 is read in place in aiter's GGUU (16, 16) preshuffle.
"""

import functools

import torch

from .a16w4_utils import READY_STRIDE
from .common.launch import _run_compiled
from .common.sort import SortBuffers
from .common.sort_scales_all import moe_sort_scales_all
from .common.tile_map import tile_map_grid
from .prefill_h6144_i768 import GEMM2_N_SPLIT, gemm2_grid

H, I, BM, E, TOPK = 6144, 768, 128, 128, 4
# the rows this host serves: the shared expert in the persistent launch from 449 rows (bit-equal from 385), the
# adaptive-chunk GEMM2 to 704
MIN_TOKENS, MAX_TOKENS = 449, 704

# m-block ready counters (ready + consumer count per block, 256 B apart), zeroed once per (device, stream); every
# call leaves them at zero. The persistent launch's GEMM1 -> GEMM2 and shared-expert handshakes count on them, so
# launches that may run concurrently (other streams) take their own set. The shared expert borrows the last slot.
_MAX_BLOCKS = 2048
_ready: dict = {}


def ready_counters(device: torch.device) -> torch.Tensor:
    key = (torch.device(device).index, torch.cuda.current_stream(device).cuda_stream)
    if key not in _ready:
        _ready[key] = torch.zeros(
            (_MAX_BLOCKS * READY_STRIDE // 4,), dtype=torch.int32, device=device
        )
    return _ready[key]


@functools.cache
def _gemm12_shared(n_tokens: int):
    from .gemm12_a4w4_shared_a8w8 import (
        compile_moe_gemm12_mxfp4_shared_mxfp8_h6144_i768,
    )

    return compile_moe_gemm12_mxfp4_shared_mxfp8_h6144_i768(
        n_tokens=n_tokens, adaptive=True, shared_nt=False, w13_gguu=True
    )


def a4w4_experts_shared(
    x_quant: tuple[torch.Tensor, torch.Tensor],
    shared_quant: tuple[torch.Tensor, torch.Tensor],
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    shared_w13: torch.Tensor,
    shared_s13: torch.Tensor,
    shared_w2: torch.Tensor,
    shared_s2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (the slots ``topk_weights[:, k] * expert_{topk_ids[:, k]}(x)`` bf16 [n, 4, H], the shared expert bf16
    [n, H]); deterministic (no atomics into outputs).

    Args:
        x_quant: MXFP4 input (e2m1 codes [n, H/2], e8m0 [n, H/32]) row-major.
        shared_quant: MXFP8 input (e4m3 codes [n, H], e8m0 in the tiled layout [ceil32(n), H/32]).
        w13: routed gate/up MXFP4 [E, 2I, H/2] in aiter's GGUU (16, 16) preshuffle (read in place).
        w13_scale: routed gate/up e8m0 in the gate/up interleaved shuffle (``routed_w13_scale_layout``).
        w2, w2_scale: routed down MXFP4 [E, H, I/2] (16, 16) preshuffled and its ``e8m0_shuffle``'d scales.
        shared_*: the shared expert's MXFP8 weights in aiter's (16, 16) preshuffle and its scales in the tile layouts
            (``fused_moe_m3_decode.shared_scale_layouts``).
    """
    xq, xs = x_quant
    q8, s8 = shared_quant
    n = xq.shape[0]
    assert MIN_TOKENS <= n <= MAX_TOKENS
    dev = xq.device
    stream = torch.cuda.current_stream()
    # canonical rows dedupe the probe and padding-epilogue variants
    probe_rows = 513
    b = SortBuffers.allocate(n, E, TOPK, BM, dev)
    nmb = b.max_sorted // BM
    assert nmb < _MAX_BLOCKS
    rows = nmb * BM
    grid1 = tile_map_grid(nmb, I)
    tile_map = torch.empty((grid1 + 1,), dtype=torch.int32, device=dev)
    ids32 = topk_ids.to(torch.int32).contiguous()
    w32 = topk_weights.to(torch.float32).contiguous()
    a_s = torch.empty(
        ((b.sorted_ids.shape[0] + 31) // 32 * 32, H // 32),
        dtype=torch.uint8,
        device=dev,
    )
    moe_sort_scales_all(b, ids32, w32, xs, a_s, tile_map, grid1, n, E=E, I=I)
    hq = torch.empty((rows, I // 2), dtype=torch.uint8, device=dev)
    hs = torch.empty((rows * (I // 32),), dtype=torch.uint8, device=dev)
    partials = torch.empty((n * TOPK, H), dtype=torch.bfloat16, device=dev)
    hq8 = torch.empty((n, I), device=dev, dtype=torch.uint8)
    hs8 = torch.empty(((n + 31) // 32 * 32, I // 32), device=dev, dtype=torch.uint8)
    shared_out = torch.empty((n, H), device=dev, dtype=torch.bfloat16)
    p1 = ((n + 255) // 256) * 6
    if n <= 1536:
        p1 = ((p1 + 7) // 8 * 8) * 2
    ready = ready_counters(dev)
    i8 = lambda t: t.view(torch.int8).view(-1)
    _run_compiled(
        _gemm12_shared(probe_rows),
        xq.view(-1),
        w13.view(torch.uint8).view(torch.int64).view(-1),
        hq.view(-1),
        a_s.view(-1),
        w13_scale.view(torch.uint8).view(-1),
        hs,
        b.sorted_ids,
        b.sorted_expert_ids,
        n,
        nmb,
        int(a_s.numel()),
        tile_map,
        grid1,
        w2.view(torch.uint8).view(torch.int64).view(-1),
        partials.view(-1),
        w2_scale.view(torch.uint8).view(-1),
        b.sorted_weights,
        b.num_valid_ids,
        ready.data_ptr(),
        i8(q8),
        s8.view(torch.uint8).view(-1),
        i8(shared_w13),
        shared_s13.view(torch.uint8).view(-1),
        hq8.view(-1),
        hs8.view(-1),
        i8(shared_w2),
        shared_s2.view(torch.uint8).view(-1),
        shared_out.view(-1),
        ready.data_ptr() + (_MAX_BLOCKS - 1) * 256,
        (p1 + 7) // 8 * 8,
        min(((n + 255) // 256) * 24, 256),
        gemm2_grid(nmb, GEMM2_N_SPLIT),
        stream,
    )
    return partials.view(n, TOPK, H), shared_out
