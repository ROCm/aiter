# SPDX-License-Identifier: MIT
"""MegaMoE whose expert compute is the naive grouped MXFP4 GEMM.

Step 0: MegaMoEGfx1250's separated recipe (``stage1_fused=False,
stage2_fused=False``) moves the tokens with mori's dispatch and combine, and
only the expert compute between them -- ``MegaMoEGfx1250._compute``, which calls
``fused_moe`` there -- is replaced by ``naive_moe_experts``:

    recv rows: token-major, fp4 wire payload + e8m0 rows, global topk ids / weights
    1. route map (torch, static shapes): every (row, k) on a local expert gets a
       contiguous row; experts start on a tile boundary, psum[e] = start[e] + rows[e]
    2. A rows and their scale rows -> contiguous order (flydsl_moe_scatter_copy_token),
       A scales grouped per (M tile, K tile) (preshuffle_act_scale)
    3. GEMM1, naive kernel: bf16 [rows, 2 * inter], gate columns before up columns
    4. SiLU(gate) * up -> MXFP4 (act_mul_and_mxfp4_quant), scales grouped again
    5. GEMM2, naive kernel: bf16 [rows, hidden]
    6. per recv row, the weighted sum of its local routes (flydsl_moe_gather_reduce),
       written into the combine's staging rows

Every launch keeps a static grid, sized for the worst case the way production
sizes it, so the whole layer can be captured into a CUDA graph; tiles past psum
exit early in the GEMMs. Steps 1, 2, 4 and 6 run over that worst case.

Tiles come from the same tuned-CSV row production looks up for this step
(``expert = experts per rank, topk = -1, token = recv rows rounded up to a power
of two``); the naive kernel takes its tile / wave grid / buffer count and ignores
the rest (split-K, clusters, persistent workers, ...).
"""

import dataclasses
import functools
import os
import sys

import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.ops.flydsl.grouped_moe_gfx1250 import (
    _as_int,
    _find_grouped_config,
    _get_padded_m,
    flydsl_moe_gather_reduce,
    flydsl_moe_scatter_copy_token,
)
from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import MegaMoEGfx1250
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages.base import BatchLayout
from aiter.ops.flydsl.kernels.moe_route_maps import DROPPED_ROUTE_ROW
from aiter.ops.triton.fusions.activation import act_mul_and_mxfp4_quant

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from naive_grouped_gemm_mxfp4 import (
    WMMA_K,
    naive_grouped_gemm_mxfp4,
    preshuffle_act_scale,
    preshuffle_weights,
)


@dataclasses.dataclass(frozen=True)
class GemmTile:
    tile_m: int
    tile_n: int
    tile_k: int
    m_warp: int
    n_warp: int
    num_buffers: int

    def kwargs(self):
        return dataclasses.asdict(self)

    def __str__(self):
        return (
            f"{self.tile_m}x{self.tile_n}x{self.tile_k} "
            f"w{self.m_warp}x{self.n_warp} b{self.num_buffers}"
        )


@functools.cache
def naive_tiles(recv_rows, experts, model_dim, inter_dim):
    """(gemm1, gemm2) tiles: the CSV row production's grouped MoE picks for this
    step, or its defaults on a miss (64x256x128, 1x4 waves, 2 buffers)."""
    row = (
        _find_grouped_config(
            token_num=_get_padded_m(recv_rows),
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=experts,
            topk=-1,
            activation=ActivationType.Silu,
            dtype=dtypes.bf16,
            q_dtype_a=dtypes.fp4x2,
            q_dtype_w=dtypes.fp4x2,
            quant_type=QuantType.per_1x32,
            ep_fused=False,
        )
        or {}
    )

    def g(key, default):
        return _as_int(row.get(key), default)

    t1 = GemmTile(
        g("tile_m", 64), g("tile_n", 256), g("tile_k", 128),
        g("m_warp", 1), g("n_warp", 4), g("num_buffers", 2),
    )  # fmt: skip
    t2 = GemmTile(
        g("tile_m2", t1.tile_m), g("tile_n2", t1.tile_n), g("tile_k2", t1.tile_k),
        g("m_warp2", t1.m_warp), g("n_warp2", t1.n_warp),
        g("num_buffer_stage2", t1.num_buffers),
    )  # fmt: skip
    return t1, t2


def contiguous_rows(routes, experts, topk, align):
    """Worst-case contiguous-M rows, as production sizes them: at most
    min(experts, routes) experts pad their last tile."""
    bound = min(
        routes + experts * align - topk, routes + min(experts, routes) * (align - 1)
    )
    return max(align, (bound + align - 1) // align * align)


def route_map(topk_ids, num_valid, first_expert, experts, align, m_rows):
    """Contiguous-M layout of this rank's routes, with static shapes only.

    topk_ids  [R, K] global expert ids; rows >= num_valid ([1] int32) are dead
    Returns
      route_rows   [R, K] int32 contiguous row of each route, DROPPED_ROUTE_ROW
                   for routes on other ranks and dead rows
      row_to_token [m_rows] int32 recv row of each contiguous row, -1 for padding
      psum         [experts] int32, expert e owns rows [start[e], psum[e]),
                   start[e] a multiple of align
    """
    R, K = topk_ids.shape
    dev = topk_ids.device
    local = topk_ids.long() - first_expert
    live = torch.arange(R, device=dev).unsqueeze(1) < num_valid.reshape(1, 1)
    keep = live & (local >= 0) & (local < experts)
    key = torch.where(keep, local, experts).reshape(-1)  # `experts` = dropped
    counts = torch.zeros(experts + 1, dtype=torch.long, device=dev)
    counts.scatter_add_(0, key, torch.ones_like(key))
    rows = counts[:experts]
    padded = (rows + align - 1) // align * align
    starts = torch.cumsum(padded, 0) - padded
    psum = (starts + rows).to(torch.int32)

    # A stable sort keeps each expert's routes in (row, k) order.
    sorted_key, order = torch.sort(key, stable=True)
    first_slot = torch.cumsum(counts, 0) - counts
    rank_in_expert = torch.arange(key.numel(), device=dev) - first_slot[sorted_key]
    starts_ext = torch.cat((starts, starts.new_zeros(1)))
    row_sorted = torch.where(
        sorted_key < experts, starts_ext[sorted_key] + rank_in_expert, DROPPED_ROUTE_ROW
    )
    route_rows = torch.empty_like(key).scatter_(0, order, row_sorted)
    # Dropped routes all land on the extra slot past m_rows.
    row_to_token = torch.full((m_rows + 1,), -1, dtype=torch.int32, device=dev)
    row_to_token.scatter_(
        0,
        torch.where(row_sorted >= 0, row_sorted, m_rows),
        torch.div(order, K, rounding_mode="floor").to(torch.int32),
    )
    return route_rows.view(R, K).to(torch.int32), row_to_token[:m_rows], psum


def naive_moe_experts(
    x,
    x_scale,
    topk_ids,
    topk_weights,
    num_valid,
    *,
    first_expert,
    w1,
    w1_scale,
    w2,
    w2_scale,
    tiles,
    out,
):
    """Expert compute over token-major recv rows.

    x            [R, hidden/2] fp4 payload, x_scale [R, >= hidden/32] e8m0 rows
    topk_ids     [R, K] int32 global ids, topk_weights [R, K] fp32
    num_valid    [1] int32, rows past it are left out (and out keeps them as is)
    w1 / w2      naive layouts from naive_expert_weights, [E, 2*inter, hidden/2] /
                 [E, hidden, inter/2]; experts [first_expert, first_expert + E)
    tiles        (gemm1, gemm2) GemmTile
    out          [R, hidden] bf16: sum over the row's local routes of w * expert(x)
    """
    x, x_scale = x.view(torch.uint8), x_scale.view(torch.uint8)
    E, _, hidden_half = w1.shape
    hidden = 2 * hidden_half
    R, K = topk_ids.shape
    t1, t2 = tiles
    align = max(t1.tile_m, t2.tile_m)
    assert (
        align % t1.tile_m == 0 and align % t2.tile_m == 0
    ), f"tile_m {t1.tile_m} / {t2.tile_m}: both must divide the larger one"
    m_rows = contiguous_rows(R * K, E, K, align)

    route_rows, row_to_token, psum = route_map(
        topk_ids, num_valid, first_expert, E, align, m_rows
    )
    a = torch.empty((m_rows, hidden // 2), dtype=torch.uint8, device=x.device)
    a_scale = torch.empty((m_rows, hidden // 32), dtype=torch.uint8, device=x.device)
    flydsl_moe_scatter_copy_token(
        x, x_scale[:, : hidden // 32], row_to_token, 1, m_rows,
        grouped_a1=a.view(1, m_rows, -1), a1_scale_raw=a_scale.view(1, m_rows, -1),
    )  # fmt: skip

    h = naive_grouped_gemm_mxfp4(
        a, preshuffle_act_scale(a_scale, t1.tile_m, t1.tile_k), w1, w1_scale, psum,
        **t1.kwargs(),
    )  # fmt: skip
    a2, a2_scale = act_mul_and_mxfp4_quant(h, "silu", scaling_mode="roundup")
    y = naive_grouped_gemm_mxfp4(
        a2, preshuffle_act_scale(a2_scale, t2.tile_m, t2.tile_k), w2, w2_scale, psum,
        **t2.kwargs(),
    )  # fmt: skip
    flydsl_moe_gather_reduce(
        y.view(1, m_rows, hidden), route_rows, topk_weights, out=out,
        num_valid_tokens=num_valid,
    )  # fmt: skip
    return out


def naive_expert_weights(w1_qt, w1_scale, w2_qt, w2_scale):
    """Quantized experts -> the naive kernel's layouts.

    w1_qt [E, 2*inter, hidden/2] fp4 with its gate rows before its up rows (what
    act_mul_and_mxfp4_quant splits), w2_qt [E, hidden, inter/2]; the scales are
    one e8m0 per 32 K, any shape that views as [E, N, K/32]. K is padded to a
    multiple of 128, so every tile_k dividing the padded K reads the same layout.
    Returns (w1, w2, w1_scale, w2_scale), the order bench_mega_moe's
    shuffle_group returns them in.
    """

    def one(w, s):
        E, N, _ = w.shape
        return preshuffle_weights(w, s.view(torch.uint8).reshape(E, N, -1), WMMA_K)

    w1, w1s = one(w1_qt, w1_scale)
    w2, w2s = one(w2_qt, w2_scale)
    return w1, w2, w1s, w2s


class NaiveMegaMoE(MegaMoEGfx1250):
    """MegaMoEGfx1250 with ``naive_moe_experts`` as its expert compute.

    Only the separated recipe on a quantizing (fp4) dispatch wire: mori dispatch
    hands token-major rows over, mori combine takes the rows back from its
    staging buffer. Weights must come from ``naive_expert_weights``.
    """

    def _compute(self, batch, target, *, w1, w2, w1_scale, w2_scale, bias1, bias2,
                 a1_scale, a2_scale):  # fmt: skip
        if batch.layout != BatchLayout.TOKEN_MAJOR or target.output is None:
            raise NotImplementedError(
                "NaiveMegaMoE runs mori dispatch + mori combine only "
                "(stage1_fused=False, stage2_fused=False)"
            )
        if batch.scales is None:
            raise NotImplementedError("NaiveMegaMoE needs the fp4 dispatch wire")
        if bias1 is not None or bias2 is not None:
            raise NotImplementedError("NaiveMegaMoE has no bias")
        geo = self.geometry
        tiles = naive_tiles(
            int(batch.x.shape[0]), geo.experts_per_rank, geo.model_dim, geo.inter_dim
        )
        return naive_moe_experts(
            batch.x,
            batch.scales,
            batch.topk_ids,
            batch.topk_weights,
            batch.num_local_tokens,
            first_expert=geo.rank * geo.experts_per_rank,
            w1=w1,
            w1_scale=w1_scale,
            w2=w2,
            w2_scale=w2_scale,
            tiles=tiles,
            out=target.output,
        )
