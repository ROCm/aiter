# SPDX-License-Identifier: MIT
"""MegaMoE whose expert compute is the naive grouped MXFP4 GEMM.

No mori: NaiveMegaMoE moves the tokens over its own cco arena, and one layer is
(step 4.4)

    plan (naive_moe_plan: every rank's route counts, so this rank knows the row
    of each of its routes on its expert's rank; also the layer barrier; its
    other workgroups quantize the tokens, production's sender quant) -> GEMM1,
    one kernel: its first SendCfg.producers workgroups send (each route's fp4 /
    e8m0 row straight into that row of GEMM1's A there, its row-map entry, one
    flag per piece; pieces in the order the receivers start their tiles), its
    tiles each wait for the flags of their source ranks (the fused shared
    expert's tiles first: only this rank's rows) -> GEMM2
    (writes every route's weighted row into its source rank's comb) -> combine
    (per token: tell every rank this rank's GEMM2 is done, wait for the ranks
    the token went to, sum its comb rows)

naive_moe_experts is the step-3 expert compute over mori-style token-major recv
rows (kept until step 4 is done, for its single-GPU test):

    recv rows: token-major, fp4 wire payload + e8m0 rows, global topk ids / weights
    1. route map (naive_moe_route: route + psum kernels): every (row, k) on a local
       expert gets a contiguous row; experts start on a tile boundary,
       psum[e] = start[e] + rows[e]
    2. A rows and their e8m0 rows -> contiguous order, row-major (naive_moe_route:
       gather kernel)
    3. GEMM1, naive kernel, SiLU(gate) * up -> MXFP4 in its epilogue: fp4
       [rows, inter / 2] and its e8m0 rows, GEMM2's A
       (w1's gate / up rows are paired in 16-row blocks, interleave_gate_up)
    4. GEMM2, naive kernel, production's EP scatter epilogue: each row times its
       route weight, bf16, TDM gather-stored into comb[t, k] of its source rank
       (the gather of step 2 writes the row map: destination row, weight)

Every launch keeps a static grid, sized for the worst case the way production
sizes it, so the whole layer can be captured into a CUDA graph; tiles past psum
exit early in the GEMMs. Steps 1 and 2 run over every recv route (dead and
remote ones exit at once).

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
)
from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import MegaMoEGfx1250
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.arena import (
    _CCO_VMM_GRANULARITY,
    SymmetricArena,
    _cco_alloc_bytes,
)
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import _from_gpu_ptr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from naive_grouped_gemm_mxfp4 import (
    WMMA_K,
    interleave_gate_up,
    naive_grouped_gemm_mxfp4,
    preshuffle_weights,
)
from naive_moe_p2p import (
    arena_layout,
    comb_scatter,
    combine,
    peer_table,
    region,
)
from naive_moe_plan import plan, plan_buffers, producer, producer_args, send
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
    comb,
):
    """Expert compute over token-major recv rows.

    x            [R, hidden/2] fp4 payload, x_scale [R, >= hidden/32] e8m0 rows;
                 recv row r is source rank r // comb.max_tokens's token
                 r % comb.max_tokens
    topk_ids     [R, K] int32 global ids, topk_weights [R, K] fp32
    num_valid    [1] int32, rows past it are left out
    w1 / w2      naive layouts from naive_expert_weights, [E, 2*inter, hidden/2]
                 (gate / up interleaved) / [E, hidden, inter/2]; experts
                 [first_expert, first_expert + E)
    tiles        (gemm1, gemm2) GemmTile
    comb         naive_moe_p2p.CombScatter: route (r, k) on a local expert writes
                 bf16(w * expert(x)) into comb[t, k] of source rank s; the other
                 routes' slots are left as is
    """
    x, x_scale = x.view(torch.uint8), x_scale.view(torch.uint8)
    E = w1.shape[0]
    R, K = topk_ids.shape
    t1, t2 = tiles
    align = max(t1.tile_m, t2.tile_m)
    assert (
        align % t1.tile_m == 0 and align % t2.tile_m == 0
    ), f"tile_m {t1.tile_m} / {t2.tile_m}: both must divide the larger one"
    m_rows = contiguous_rows(R * K, E, K, align)

    _, psum, a, a_scale, row_map = naive_route_gather(
        x, x_scale, topk_ids, num_valid, first_expert=first_expert, experts=E,
        align=align, m_rows=m_rows, scatter=(topk_weights, comb.row0, comb.max_tokens, comb.row_units),
    )  # fmt: skip
    a2, a2_scale = naive_grouped_gemm_mxfp4(
        a, a_scale, w1, w1_scale, psum, **t1.kwargs(),
        silu_mxfp4=True,
    )  # fmt: skip
    naive_grouped_gemm_mxfp4(
        a2, a2_scale, w2, w2_scale, psum, **t2.kwargs(),
        scatter=(row_map, comb.base, comb.stride, comb.rows),
    )  # fmt: skip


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


@dataclasses.dataclass(frozen=True)
class SendCfg:
    """How the rows get to GEMM1 (step 4.4), from the environment for A/B runs:

    NAIVE_PRODUCERS      GEMM1's producer workgroups (default 64, production's
                         S1F_PRODUCERS; a multiple of 8, so every tile keeps
                         its id % 8, its XCD); 0: step 4.3's send kernel before GEMM1
    NAIVE_SHARED_FIRST   1 (default): the pieces of every rank's last expert,
                         the fused shared one, go first and GEMM1 starts at its
                         tiles (they only need this rank's rows); the layout
                         stays (production S1F's shared-first order)
    NAIVE_INTERLEAVE     1 (default): pieces in (position, receiver) order, the
                         order the receivers' GEMM1s start their tiles in
    NAIVE_WAIT_TRAP      > 0 (debug): a GEMM1 flag wait traps after that many polls
    NAIVE_G1_BUFFERS     > 0: GEMM1's num_buffers instead of the CSV's (S1F: 4)
    NAIVE_G1_GROUP_M     GEMM1's M tiles per swizzle sweep (default 8, S1F's; GEMM2 16)
    NAIVE_WAIT_SLEEP     s_sleep between GEMM1's flag polls (default 1, S1F 64)
    NAIVE_B_FIRST        1 (default): GEMM1 loads K tile 0's weights before the flag
                         wait (S1F: the B waves do not wait)
    """

    producers: int = 64
    shared_first: bool = True
    interleave: bool = True
    wait_max_iters: int = 0
    g1_buffers: int = 0
    group_m: int = 8
    wait_sleep: int = 1
    b_first: bool = True

    def __post_init__(self):
        assert self.producers >= 0 and self.producers % 8 == 0, f"producers={self.producers}"
        assert self.group_m > 0 and self.group_m % 8 == 0, f"group_m={self.group_m}: keep id % 8"

    @classmethod
    def from_env(cls):
        env = os.environ.get
        return cls(
            producers=int(env("NAIVE_PRODUCERS", "64")),
            shared_first=env("NAIVE_SHARED_FIRST", "1") != "0",
            interleave=env("NAIVE_INTERLEAVE", "1") != "0",
            wait_max_iters=int(env("NAIVE_WAIT_TRAP", "0")),
            g1_buffers=int(env("NAIVE_G1_BUFFERS", "0")),
            group_m=int(env("NAIVE_G1_GROUP_M", "8")),
            wait_sleep=int(env("NAIVE_WAIT_SLEEP", "1")),
            b_first=env("NAIVE_B_FIRST", "1") != "0",
        )

    def __str__(self):
        how = f"producers {self.producers}" if self.producers else "send kernel"
        return (
            f"{how}, shared first {int(self.shared_first)}, interleave {int(self.interleave)}, "
            f"GEMM1 buffers {self.g1_buffers or 'CSV'} group_m {self.group_m} "
            f"wait sleep {self.wait_sleep} B first {int(self.b_first)}"
        )


def _expert_rows(geometry):
    """(tiles, align, m_rows): the GEMM tiles, the expert start alignment and
    GEMM1's worst-case rows (every rank's every route on this rank)."""
    g = geometry
    tiles = naive_tiles(g.world_size * g.max_tokens_per_rank, g.experts_per_rank, g.model_dim, g.inter_dim)
    align = max(tiles[0].tile_m, tiles[1].tile_m)
    assert align % tiles[0].tile_m == 0 and align % tiles[1].tile_m == 0
    routes = g.world_size * g.max_tokens_per_rank * g.topk
    return tiles, align, contiguous_rows(routes, g.experts_per_rank, g.topk, align)


def _arena_layout(geometry):
    tiles, _, m_rows = _expert_rows(geometry)
    return arena_layout(
        world=geometry.world_size, max_tokens=geometry.max_tokens_per_rank,
        hidden=geometry.model_dim, topk=geometry.topk,
        experts_per_rank=geometry.experts_per_rank, m_rows=m_rows, tile_m=tiles[0].tile_m,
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
        dev = torch.device("cuda", torch.cuda.current_device())
        self.layout = lay = _arena_layout(g)
        self.tiles, self.align, m_rows = _expert_rows(g)
        tile_m = self.tiles[0].tile_m
        # Not _arena: MegaMoEGfx1250 keeps that name for its transport's arena.
        self._symm = SymmetricArena(communicator, lay)
        try:
            self._symm.zero()
            base = self._symm.local_ptr("recv_x") - lay.offsets["recv_x"]
            mem = _from_gpu_ptr(base, (lay.total_bytes,), torch.uint8)
            self.peers = peer_table(self._symm.handle, world, dev)
            self.comb = comb_scatter(
                self.peers, lay, max_tokens=tokens, hidden=hidden, topk=topk
            )
            self._a = region(mem, lay, "a", torch.uint8, (m_rows, hidden // 2))
            self._a_scale = region(mem, lay, "a_scale", torch.uint8, (m_rows, hidden // 32))
            self._row_map = region(mem, lay, "row_map", torch.int32, (m_rows, 2))
            self._flags = region(mem, lay, "flags", torch.int64, (m_rows // tile_m, world))
            self._plan = plan_buffers(
                world=world, max_tokens=tokens, topk=topk, experts_per_rank=g.experts_per_rank,
                tile_m=tile_m, m_rows=m_rows, device=dev,
            )  # fmt: skip
            self._x = torch.empty(tokens, hidden // 2, dtype=torch.uint8, device=dev)
            self._x_scale = torch.empty(tokens, hidden // 32, dtype=torch.uint8, device=dev)
            self._out = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=dev)
            self._phase = torch.ones(1, dtype=torch.int64, device=dev)
            self.send_cfg = cfg = SendCfg.from_env()
            self._producer = None
            if cfg.producers:
                self._producer = producer(
                    lay, self.comb, world=world, max_tokens=tokens, hidden=hidden, topk=topk,
                    experts_per_rank=g.experts_per_rank, tile_m=tile_m, blocks=cfg.producers,
                )  # fmt: skip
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

        t1, t2 = self.tiles
        cfg = self.send_cfg
        plan(self.peers, self.layout, self._phase, hidden_states, self._x, self._x_scale,
             topk_ids, self._plan, rank=rank, align=self.align, tile_m=t1.tile_m,
             shared_first=cfg.shared_first, interleave=cfg.interleave, **exp)  # fmt: skip
        produce = None
        if self._producer is None:
            send(self.peers, self.layout, self._phase, self._x, self._x_scale, topk_weights,
                 self._plan, self.comb, rank=rank, tile_m=t1.tile_m, **exp)  # fmt: skip
        else:
            produce = (self._producer, producer_args(
                self.peers, self._phase, self._x, self._x_scale, topk_weights, self._plan,
                self.comb, rank=rank,
            ))  # fmt: skip
        k1 = t1.kwargs()
        if cfg.g1_buffers:
            k1["num_buffers"] = cfg.g1_buffers
        a2, a2_scale = naive_grouped_gemm_mxfp4(
            self._a, self._a_scale, w1, w1_scale, self._plan.psum, **k1,
            silu_mxfp4=True, wait=(self._flags, self._plan.src_mask, self._phase),
            produce=produce, last_first=cfg.shared_first, wait_max_iters=cfg.wait_max_iters,
            group_m=cfg.group_m, wait_sleep=cfg.wait_sleep, b_first=cfg.b_first,
        )  # fmt: skip
        naive_grouped_gemm_mxfp4(
            a2, a2_scale, w2, w2_scale, self._plan.psum, **t2.kwargs(),
            scatter=(self._row_map, self.comb.base, self.comb.stride, self.comb.rows),
        )  # fmt: skip
        return combine(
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
