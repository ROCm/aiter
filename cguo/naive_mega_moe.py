# SPDX-License-Identifier: MIT
"""MegaMoE whose expert compute is the naive grouped MXFP4 GEMM.

No mori: NaiveMegaMoE moves the tokens with naive_moe_p2p over its own cco
arena, and one layer is

    sender quant (dynamic_per_group_scaled_quant, production's) -> plan (every
    rank's route counts exchanged, a barrier, each route's row on its expert's
    rank) -> dispatch (each route's row and scales straight into GEMM1's A
    there) -> naive_moe_experts -> combine_pull (per token: tell every rank
    this rank's results are ready, wait for the ranks the token went to, read
    its rows there and sum them)

The plan lays GEMM1's A out the way the naive GEMM reads it (experts start on
an ``align`` boundary, psum[e] = start[e] + rows[e]), so the expert compute is

    1. GEMM1, naive kernel, waiting per M tile for its rows to arrive, SiLU(gate)
       * up -> MXFP4 in its epilogue: fp4 [rows, inter / 2], scales straight into
       GEMM2's (M tile, K tile) layout (w1's gate / up rows are paired in 16-row
       blocks, interleave_gate_up)
    2. GEMM2, naive kernel: bf16 [rows, hidden]
    3. per recv row, the weighted sum of its local routes (flydsl_moe_gather_reduce)
       into the arena's y region, the row its source rank pulls

Every launch keeps a static grid, sized for the worst case the way production
sizes it, so the whole layer can be captured into a CUDA graph; tiles past psum
exit early in the GEMMs.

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
)
from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import MegaMoEGfx1250
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.arena import (
    _CCO_VMM_GRANULARITY,
    SymmetricArena,
    _cco_alloc_bytes,
)
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import _from_gpu_ptr
from aiter.ops.quant import dynamic_per_group_scaled_quant

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from naive_grouped_gemm_mxfp4 import (
    WMMA_K,
    interleave_gate_up,
    naive_grouped_gemm_mxfp4,
    preshuffle_weights,
)
from naive_moe_p2p import arena_layout, combine_pull, dispatch, peer_table, plan, region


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


def naive_moe_experts(
    a,
    a_scale,
    route_rows,
    topk_weights,
    psum,
    num_valid,
    *,
    w1,
    w1_scale,
    w2,
    w2_scale,
    tiles,
    out,
    a_ready=None,
):
    """Expert compute over GEMM1's A, grouped by expert.

    a            [M, hidden/2] fp4 rows, a_scale their e8m0 in GEMM1's (M tile,
                 K tile) layout (preshuffle_act_scale's)
    route_rows   [R, K] int32 row of a of each (recv row, k), -1: none
    topk_weights [R, K] fp32
    psum         [E] int32, expert e owns rows [start[e], psum[e]) of a, starts
                 on multiples of both tiles' tile_m
    num_valid    [1] int32, recv rows past it are left out (and out keeps them as is)
    w1 / w2      naive layouts from naive_expert_weights, [E, 2*inter, hidden/2]
                 (gate / up interleaved) / [E, hidden, inter/2]
    tiles        (gemm1, gemm2) GemmTile
    out          [R, hidden] bf16: sum over the row's local routes of w * expert(x)
    a_ready      (starts [E] int32, tile_rows [M / tile_m] int32): GEMM1 waits for
                 each M tile's rows of a to be counted in tile_rows
    """
    t1, t2 = tiles
    M, hidden = a.shape[0], 2 * a.shape[1]
    a2, a2_scale = naive_grouped_gemm_mxfp4(
        a, a_scale, w1, w1_scale, psum, **t1.kwargs(),
        silu_mxfp4=(t2.tile_m, t2.tile_k), a_ready=a_ready,
    )  # fmt: skip
    y = naive_grouped_gemm_mxfp4(a2, a2_scale, w2, w2_scale, psum, **t2.kwargs())
    flydsl_moe_gather_reduce(
        y.view(1, M, hidden), route_rows, topk_weights, out=out,
        num_valid_tokens=num_valid,
    )  # fmt: skip
    return out


def naive_expert_weights(w1_qt, w1_scale, w2_qt, w2_scale):
    """Quantized experts -> the naive kernel's layouts.

    w1_qt [E, 2*inter, hidden/2] fp4 with its gate rows before its up rows,
    w2_qt [E, hidden, inter/2]; the scales are one e8m0 per 32 K, any shape that
    views as [E, N, K/32]. w1's rows (and scales) are then paired into 16 gate +
    16 up rows (interleave_gate_up) for GEMM1's SiLU epilogue. K is padded to a
    multiple of 128, so every tile_k dividing the padded K reads the same layout.
    Returns (w1, w2, w1_scale, w2_scale), the order bench_mega_moe's
    shuffle_group returns them in.
    """

    def one(w, s, gate_up=False):
        w = w.view(torch.uint8)
        E, N, _ = w.shape
        s = s.view(torch.uint8).reshape(E, N, -1)
        if gate_up:
            w, s = interleave_gate_up(w), interleave_gate_up(s)
        return preshuffle_weights(w, s, WMMA_K)

    w1, w1s = one(w1_qt, w1_scale, gate_up=True)
    w2, w2s = one(w2_qt, w2_scale)
    return w1, w2, w1s, w2s


def expert_rows(geometry):
    """(tiles, align, m_rows): the GEMM tiles, what expert starts are multiples
    of, and the worst-case rows of GEMM1's A."""
    g = geometry
    recv = g.world_size * g.max_tokens_per_rank
    tiles = naive_tiles(recv, g.experts_per_rank, g.model_dim, g.inter_dim)
    align = max(t.tile_m for t in tiles)
    assert all(
        align % t.tile_m == 0 for t in tiles
    ), f"tile_m {tiles[0].tile_m} / {tiles[1].tile_m}: both must divide the larger one"
    return tiles, align, contiguous_rows(recv * g.topk, g.experts_per_rank, g.topk, align)


def _arena_layout(geometry):
    g = geometry
    tiles, _, m_rows = expert_rows(g)
    return arena_layout(
        world=g.world_size, max_tokens=g.max_tokens_per_rank, hidden=g.model_dim,
        topk=g.topk, experts_per_rank=g.experts_per_rank, m_rows=m_rows,
        tile_m=tiles[0].tile_m,
    )  # fmt: skip


class NaiveMegaMoE(MegaMoEGfx1250):
    """MegaMoEGfx1250's interface over the naive layer of the module docstring:
    its own cco arena, no mori, no stages. Only SiLU on the fp4 dispatch wire, no
    bias, a bf16 combine. Weights must come from ``naive_expert_weights``.
    """

    @classmethod
    def required_vmm_bytes(cls, recipe=None, geometry=None, *, granularity=_CCO_VMM_GRANULARITY):
        return _cco_alloc_bytes(_arena_layout(geometry).total_bytes, granularity)

    def _build(self, recipe, geometry, communicator, situ_beta, situ_linear_beta):
        if recipe.dispatch_wire != "fp4" or recipe.compute.activation != ActivationType.Silu:
            raise NotImplementedError("NaiveMegaMoE runs SiLU on the fp4 dispatch wire only")
        self.recipe, self.geometry = recipe, geometry
        g = geometry
        world, tokens, hidden, topk = g.world_size, g.max_tokens_per_rank, g.model_dim, g.topk
        E, rows = g.experts_per_rank, world * tokens  # rows: recv rows
        dev = torch.device("cuda", torch.cuda.current_device())
        self.layout = lay = _arena_layout(g)
        self.tiles, self._align, m_rows = expert_rows(g)
        t1 = self.tiles[0]
        # Not _arena: MegaMoEGfx1250 keeps that name for its transport's arena.
        self._symm = SymmetricArena(communicator, lay)
        try:
            self._symm.zero()
            base = self._symm.local_ptr("a") - lay.offsets["a"]
            mem = _from_gpu_ptr(base, (lay.total_bytes,), torch.uint8)
            self.peers = peer_table(self._symm.handle, world, dev)
            self._a = (
                region(mem, lay, "a", torch.uint8, (m_rows, hidden // 2)),
                region(mem, lay, "a_scale", torch.uint8,
                       (m_rows // t1.tile_m, hidden // t1.tile_k, t1.tile_m, t1.tile_k // 32)),
                region(mem, lay, "route_rows", torch.int32, (rows, topk)),
                region(mem, lay, "recv_wts", torch.float32, (rows, topk)),
            )  # fmt: skip
            self._tile_rows = region(mem, lay, "tile_rows", torch.int32, (m_rows // t1.tile_m,))
            self._x = torch.empty(tokens, hidden // 2, dtype=torch.uint8, device=dev)
            self._x_scale = torch.empty(tokens, hidden // 32, dtype=torch.uint8, device=dev)
            self._plan_rows = torch.empty(tokens, topk, dtype=torch.int32, device=dev)
            self._starts = torch.empty(E, dtype=torch.int32, device=dev)
            self._psum = torch.empty(E, dtype=torch.int32, device=dev)
            # Every recv row is live; one no local expert hit has only dropped routes.
            self._num_valid = torch.full((1,), rows, dtype=torch.int32, device=dev)
            # gather_reduce's output, in the arena: a source rank can read its rows
            self._expert_out = region(mem, lay, "y", torch.bfloat16, (rows, hidden))
            self._out = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=dev)
            self._phase = torch.ones(1, dtype=torch.int64, device=dev)
            torch.cuda.synchronize()
        except BaseException:
            self._symm.close()
            raise

    def forward(
        self,
        hidden_states,
        topk_weights,
        topk_ids,
        *,
        w1,
        w2,
        w1_scale,
        w2_scale,
        bias1=None,
        bias2=None,
        a1_scale=None,
        a2_scale=None,
        recv_token_bound=None,
        next_topk_ids=None,
        next_recv_token_bound=None,
        combine_quant=None,
        combine_wire=None,
        recv_counter_is_zero=False,
        shared_add=None,
        shared_ready=None,
    ):
        """One layer (the module docstring's); returns [tokens, hidden] bf16.
        The bounds and the next layer's ids are only hints, ignored here."""
        if bias1 is not None or bias2 is not None or a1_scale is not None:
            raise NotImplementedError("NaiveMegaMoE has no bias and quantizes its own A")
        if combine_quant not in (None, "none") or combine_wire not in (None, "bf16"):
            raise NotImplementedError("NaiveMegaMoE combines on bf16 only")
        if shared_add is not None or shared_ready is not None:
            raise NotImplementedError("NaiveMegaMoE adds no shared expert output")
        g, rank = self.geometry, self.geometry.rank
        tokens = hidden_states.shape[0]
        if hidden_states.dtype != torch.bfloat16 or not hidden_states.is_contiguous():
            raise ValueError("hidden_states must be contiguous bfloat16")
        if not 0 < tokens <= g.max_tokens_per_rank:
            raise ValueError(f"tokens={tokens} must be in (0, {g.max_tokens_per_rank}]")
        if topk_ids.dtype != torch.int32 or topk_weights.dtype != torch.float32:
            raise ValueError("topk_ids must be int32 and topk_weights float32")
        if tuple(topk_ids.shape) != (tokens, g.topk) or topk_weights.shape != topk_ids.shape:
            raise ValueError(f"topk_ids / topk_weights must be [{tokens}, {g.topk}]")
        exp = dict(max_tokens=g.max_tokens_per_rank, experts_per_rank=g.experts_per_rank)

        dynamic_per_group_scaled_quant(
            self._x[:tokens].view(dtypes.fp4x2), hidden_states,
            self._x_scale[:tokens].view(dtypes.fp8_e8m0), 32, shuffle_scale=False,
        )  # fmt: skip
        t1 = self.tiles[0]
        plan(self.peers, self.layout, self._phase, topk_ids, self._plan_rows, self._starts,
             self._psum, rank=rank, align=self._align, **exp)  # fmt: skip
        dispatch(self.peers, self.layout, self._x, self._x_scale, topk_ids, topk_weights,
                 self._plan_rows, rank=rank, tile_m=t1.tile_m, tile_k=t1.tile_k, **exp)  # fmt: skip
        naive_moe_experts(
            *self._a, self._psum, self._num_valid, w1=w1, w1_scale=w1_scale, w2=w2,
            w2_scale=w2_scale, tiles=self.tiles, out=self._expert_out,
            a_ready=None if "noatomic" in os.environ.get("NAIVE_DX", "") else (self._starts, self._tile_rows),  # EXP
        )  # fmt: skip
        return combine_pull(
            self.peers, self.layout, self._phase, topk_ids, self._out, rank=rank, **exp
        )

    __call__ = forward

    def prefetch_compact_plan(self, topk_ids, recv_token_bound=None):
        """No plan to prefetch: the transport plans nothing ahead."""

    def warmup_compact_plan(self, recv_token_bound=None, token_count=None):
        """Nothing to warm: forward compiles its kernels on first use."""

    def close(self):
        arena, self._symm = getattr(self, "_symm", None), None
        if arena is not None:
            torch.cuda.synchronize()
            arena.close()
