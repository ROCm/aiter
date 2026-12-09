# SPDX-License-Identifier: MIT
"""MegaMoE whose expert compute is the naive grouped MXFP4 GEMM.

Step 3: no mori. NaiveMegaMoE moves the tokens with naive_moe_p2p over its own
cco arena, and one layer is

    sender quant (dynamic_per_group_scaled_quant, production's) -> dispatch
    (each token's row to the ranks owning its experts) -> barrier ->
    naive_moe_experts -> combine_pull (per token: tell every rank this rank's
    results are ready, wait for the ranks the token went to, read its rows there
    and sum them)

NAIVE_MEGA_COMBINE=push (read at construction) combines as step 3 first did
instead: combine (each recv row's result pushed back to its source rank) ->
barrier -> reduce (per token, the sum over the ranks it went to). Both sum the
same rows in the same order, so the two give the same bits.
NAIVE_PULL_READ=tdm (read at construction): combine_pull moves each row with one
TDM into LDS instead of per-lane global loads; the same bits again.

The recv rows keep mori's token-major layout, so the expert compute is the one
the mori recipe of steps 0-2 ran:

    recv rows: token-major, fp4 wire payload + e8m0 rows, global topk ids / weights
    1. route map (naive_moe_route: route + psum kernels): every (row, k) on a local
       expert gets a contiguous row; experts start on a tile boundary,
       psum[e] = start[e] + rows[e]
    2. A rows -> contiguous order and their scales straight into GEMM1's
       (M tile, K tile) layout (naive_moe_route: gather kernel)
    3. GEMM1, naive kernel, SiLU(gate) * up -> MXFP4 in its epilogue: fp4
       [rows, inter / 2], scales straight into GEMM2's (M tile, K tile) layout
       (w1's gate / up rows are paired in 16-row blocks, interleave_gate_up)
    4. GEMM2, naive kernel: bf16 [rows, hidden]
    5. per recv row, the weighted sum of its local routes (flydsl_moe_gather_reduce)
       into the arena's y region, the row the combine pushes back

Every launch keeps a static grid, sized for the worst case the way production
sizes it, so the whole layer can be captured into a CUDA graph; tiles past psum
exit early in the GEMMs. Steps 1 and 2 run over every recv route (dead and
remote ones exit at once), step 5 over the recv rows.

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
from naive_moe_p2p import (
    STAMP_FIELDS,
    STAMP_SLOTS,
    arena_layout,
    barrier,
    combine,
    combine_pull,
    dispatch,
    peer_table,
    reduce,
    region,
)
from naive_moe_route import naive_route_gather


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
    w1 / w2      naive layouts from naive_expert_weights, [E, 2*inter, hidden/2]
                 (gate / up interleaved) / [E, hidden, inter/2]; experts
                 [first_expert, first_expert + E)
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

    route_rows, psum, a, a_scale = naive_route_gather(
        x, x_scale, topk_ids, num_valid, first_expert=first_expert, experts=E,
        align=align, m_rows=m_rows, tile_m=t1.tile_m, tile_k=t1.tile_k,
    )  # fmt: skip
    a2, a2_scale = naive_grouped_gemm_mxfp4(
        a, a_scale, w1, w1_scale, psum, **t1.kwargs(),
        silu_mxfp4=(t2.tile_m, t2.tile_k),
    )  # fmt: skip
    y = naive_grouped_gemm_mxfp4(a2, a2_scale, w2, w2_scale, psum, **t2.kwargs())
    flydsl_moe_gather_reduce(
        y.view(1, m_rows, hidden), route_rows, topk_weights, out=out,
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


def _arena_layout(geometry):
    return arena_layout(
        world=geometry.world_size, max_tokens=geometry.max_tokens_per_rank,
        hidden=geometry.model_dim, topk=geometry.topk,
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
        self.combine_mode = os.environ.get("NAIVE_MEGA_COMBINE", "pull")
        if self.combine_mode not in ("pull", "push"):
            raise ValueError(f"NAIVE_MEGA_COMBINE={self.combine_mode!r}: pull or push")
        # NAIVE_PULL_READ=tdm: combine_pull moves each row with one TDM into LDS
        # instead of per-lane global loads (vgpr); the same bits either way
        self.pull_read = os.environ.get("NAIVE_PULL_READ", "vgpr")
        if self.pull_read not in ("vgpr", "tdm"):
            raise ValueError(f"NAIVE_PULL_READ={self.pull_read!r}: vgpr or tdm")
        g = geometry
        world, tokens, hidden, topk = g.world_size, g.max_tokens_per_rank, g.model_dim, g.topk
        rows = world * tokens  # recv rows
        dev = torch.device("cuda", torch.cuda.current_device())
        self.layout = lay = _arena_layout(g)
        self.tiles = naive_tiles(rows, g.experts_per_rank, hidden, g.inter_dim)
        # Not _arena: MegaMoEGfx1250 keeps that name for its transport's arena.
        self._symm = SymmetricArena(communicator, lay)
        try:
            self._symm.zero()
            base = self._symm.local_ptr("recv_x") - lay.offsets["recv_x"]
            mem = _from_gpu_ptr(base, (lay.total_bytes,), torch.uint8)
            self.peers = peer_table(self._symm.handle, world, dev)
            self._recv = (
                region(mem, lay, "recv_x", torch.uint8, (rows, hidden // 2)),
                region(mem, lay, "recv_scale", torch.uint8, (rows, hidden // 32)),
                region(mem, lay, "recv_ids", torch.int32, (rows, topk)),
                region(mem, lay, "recv_wts", torch.float32, (rows, topk)),
            )
            self._comb = region(mem, lay, "comb", torch.bfloat16, (world, tokens, hidden))
            self._x = torch.empty(tokens, hidden // 2, dtype=torch.uint8, device=dev)
            self._x_scale = torch.empty(tokens, hidden // 32, dtype=torch.uint8, device=dev)
            # Every recv row is live; one no local expert hit has only dropped routes.
            self._num_valid = torch.full((1,), rows, dtype=torch.int32, device=dev)
            # gather_reduce's output, in the arena: a source rank can read its rows
            self._expert_out = region(mem, lay, "y", torch.bfloat16, (rows, hidden))
            self._out = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=dev)
            self._phase = torch.ones(1, dtype=torch.int64, device=dev)
            # NAIVE_PULL_STAMPS=<prefix> (diagnostics): combine_pull's per-workgroup
            # timestamps of the last STAMP_SLOTS layers, saved by close() to
            # <prefix>_r<rank>.pt
            self._stamp_path = os.environ.get("NAIVE_PULL_STAMPS")
            self._stamps = None
            if self._stamp_path and self.combine_mode == "pull":
                self._stamps = torch.zeros(
                    STAMP_SLOTS, tokens, STAMP_FIELDS, dtype=torch.int64, device=dev
                )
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
        dispatch(self.peers, self.layout, self._x, self._x_scale, topk_ids, topk_weights,
                 rank=rank, **exp)  # fmt: skip
        barrier(self.peers, self.layout, self._phase, rank)
        naive_moe_experts(
            *self._recv, self._num_valid, first_expert=rank * g.experts_per_rank,
            w1=w1, w1_scale=w1_scale, w2=w2, w2_scale=w2_scale, tiles=self.tiles,
            out=self._expert_out,
        )  # fmt: skip
        if self.combine_mode == "pull":
            return combine_pull(
                self.peers, self.layout, self._phase, topk_ids, self._out, rank=rank,
                stamps=self._stamps, read=self.pull_read, **exp,
            )  # fmt: skip
        combine(self.peers, self.layout, self._recv[2], self._expert_out, rank=rank, **exp)
        barrier(self.peers, self.layout, self._phase, rank)
        return reduce(self._comb, topk_ids, self._out, experts_per_rank=g.experts_per_rank)

    __call__ = forward

    def prefetch_compact_plan(self, topk_ids, recv_token_bound=None):
        """No plan to prefetch: the transport plans nothing ahead."""

    def warmup_compact_plan(self, recv_token_bound=None, token_count=None):
        """Nothing to warm: forward compiles its kernels on first use."""

    def close(self):
        arena, self._symm = getattr(self, "_symm", None), None
        if arena is not None:
            torch.cuda.synchronize()
            if getattr(self, "_stamps", None) is not None:
                torch.save(self._stamps.cpu(), f"{self._stamp_path}_r{self.geometry.rank}.pt")
            arena.close()
