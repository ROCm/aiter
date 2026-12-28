# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The FlyDSL compact plan and its TDM dispatch as a dispatch stage."""

import os
from dataclasses import dataclass

import flydsl.expr as fx
import torch

from aiter import dtypes, logger

from ...tensor_shim import _preload_compiled, _run_compiled, preload_launches
from ..arena import _align_up
from ..config import (
    _COMPACT_ROUTE_SPEC,
    _COMPACT_ROUTE_UPTO,
    _DISPATCH_COMPACT,
    _WAVE_SIZE,
    _compact_dispatch_schedule,
)
from ..dispatch_tdm import _make_dispatch_tdm, tdm_max_warps, tdm_stage_capacity
from ..recipe import MegaMoEConfig
from ..s1f_ctl import (
    _QUANT_FUSE_BLOCKS,
    _Stage1Fusion,
    allocates_flags,
    tile_flag_nbytes,
)
from ..types import _from_gpu_ptr
from .base import (
    BatchLayout,
    ExpertGrouping,
    _check_recv_token_bound,
    _Dispatch,
    _DispatchBatch,
    _EpResources,
    _pick,
)


def _compact_gemm_align_m(
    config: "MegaMoEConfig", recv_bound: int | None = None
) -> int:
    """Tile alignment for compact dest rows; must match GEMM ``max(tile_m, tile_m2)``.

    Arena size is fixed at MegaMoE init. Honour ``AITER_TDM_TILE_M{,2}``, otherwise
    use the same grouped-GEMM CSV row fused_moe will pick for this recv-token
    bucket. No floor at 64: the CSV tile can be 16 or 32, and padding every
    expert to 64 rows would run a 3-4x GEMM grid at small batches.

    ``recv_bound`` is this step's recv-token bound; it defaults to the arena's
    full capacity, which is the bucket to size the arena against but not the one
    a decode step runs at. Alignment is per-expert padding, so holding it at the
    capacity tile costs ``experts_per_rank * (tile - used)`` dead rows that the
    GEMM still computes.

    This pipeline always fuses the EP scatter into gemm2, and ``fused_moe``
    looks that shape up with ``ep_fused=True``. The compact plan has to use
    the same mode: the default ``False`` skips rows tuned for the scatter
    path and falls back to a 64 tile, so the plan alignment and the GEMM
    tile disagree.
    """

    tile_m, tile_m2, _, _, _ = _compact_gemm_tiles(config, recv_bound)
    return max(tile_m, tile_m2)


def _env_int(name: str) -> int | None:
    v = os.environ.get(name)
    if v is None or v == "":
        return None
    return int(v)


def _compact_gemm_tiles(
    config: "MegaMoEConfig", recv_bound: int | None = None, lds_cap: bool = True
) -> tuple[int, int, int, int, int]:
    """``(tile_m, tile_m2, m_warp2, tdm_b_th, tdm_as_in_prologue)`` fused_moe
    resolves for this recv bound, before it clamps both tiles to the plan
    alignment. ``tdm_b_th`` is the row's weight TDM temporal hint after
    ``AITER_TDM_B_TH`` and ``tdm_as_in_prologue`` its A-scale prologue flag
    after ``AITER_GROUPED_GEMM_AS_PROLOGUE``, which the stage-1 kernel's
    embedded GEMM1 takes too.

    A thin caller of ``resolve_tdm_tiles``, the same CSV row + ``AITER_TDM_*``
    env overrides ``grouped_gemm_gfx1250_a8w4`` resolves (off this recv bound,
    EP-agnostic ``topk=-1``, and a ``q_dtype_a`` fixed by the wire -- compact
    never carries the bf16 one, where that function instead leaves it to
    ``resolve_activation_dtype``), with a default per missing key matching
    ``_grouped_a8w4_tdm_moe``'s own (64 / 1 / tile_m / m_warp). Then this
    dispatch's own step: the fp4 wire's stage-1 kernel widens GEMM1 (and so the
    plan alignment) to its S1F prefill tile, unless the caller already asked for
    a tile_m with ``AITER_TDM_TILE_M``. The stage-1 kernel's verdict and its
    launcher key are computed from this, so it has to name the tiles GEMM1
    later receives; the GEMM1 hook rejects a launch where it does not.
    """
    from aiter.ops.flydsl.grouped_gemm_mxfp4 import _select_bool_env, _select_tdm_b_th
    from aiter.ops.flydsl.grouped_moe_gfx1250 import resolve_tdm_tiles

    tile_m, m_warp, tile_m2, m_warp2, b_th, as_pro = 64, 1, None, None, 0, 0
    if config.dispatch_wire in ("fp4", "fp8"):
        csv_m = config.max_recv if recv_bound is None else int(recv_bound)
        _, tdm_kw = resolve_tdm_tiles(
            csv_token_count=csv_m,
            split_m=csv_m,
            model_dim=config.hidden_dim,
            inter_dim=config.geometry.inter_dim,
            experts=config.experts_per_rank,
            topk=-1,
            activation=config.recipe.compute.activation,
            dtype=dtypes.bf16,
            q_dtype_a=dtypes.fp4x2 if config.dispatch_wire == "fp4" else dtypes.fp8,
            q_dtype_w=dtypes.fp4x2,
            quant_type=config.recipe.compute.quant_type,
            ep_fused=True,
        )
        tile_m = tdm_kw.get("tile_m", tile_m)
        m_warp = tdm_kw.get("m_warp", m_warp)
        tile_m2 = tdm_kw.get("tile_m2", tile_m)
        m_warp2 = tdm_kw.get("m_warp2", m_warp)
        b_th = tdm_kw.get("tdm_b_th", b_th)
        as_pro = int(bool(tdm_kw.get("tdm_as_in_prologue", 0)))
    tile_m2 = tile_m if tile_m2 is None else tile_m2
    m_warp2 = m_warp if m_warp2 is None else m_warp2
    ov_m, ov_m2 = _env_int("AITER_TDM_TILE_M"), _env_int("AITER_TDM_TILE_M2")
    if ov_m is not None or ov_m2 is not None:
        sig = (ov_m, ov_m2, tile_m, tile_m2)
        if sig not in _OVERRIDE_LOGGED:
            _OVERRIDE_LOGGED.add(sig)
            logger.info(
                "compact tiles overridden by AITER_TDM_TILE_M=%s "
                "AITER_TDM_TILE_M2=%s -> %d / %d",
                *sig,
            )
    if ov_m is None and config.dispatch_wire == "fp4":
        from ..s1f_ctl import s1f_prefill_tile

        # The stage-1 kernel widens GEMM1 (and so the plan alignment) to its
        # prefill tile; fused_moe's own GEMM1 tile is then clamped below it.
        bound = config.max_recv if recv_bound is None else int(recv_bound)
        tile_m = max(tile_m, s1f_prefill_tile(config, bound))
        if lds_cap:
            tile_m = _s1f_plan_lds_tile(config, tile_m, tile_m2, bound)
    as_pro = int(_select_bool_env("AITER_GROUPED_GEMM_AS_PROLOGUE", as_pro))
    return int(tile_m), int(tile_m2), int(m_warp2), _select_tdm_b_th(b_th), as_pro


_OVERRIDE_LOGGED: set = set()

_LDS_WARNED: set = set()


def _lds_raise_candidates(tile_m: int, tile_m2: int, variants) -> tuple:
    """GEMM1 tiles the LDS cap may resolve a step to, in the order it tries them.

    The step's own tile comes first and is never dropped: a tile whose plan fits
    stays as the CSV row (or the prefill widening) gave it, whether or not it is
    a stage-1 variant. After it come the stage-1 tiles above it, and only those
    that keep the step consistent: fused_moe clamps the row's ``tile_m`` /
    ``tile_m2`` to the plan alignment ``max(GEMM1 tile, tile_m2)`` and rejects
    an alignment either does not divide, so a candidate has to leave that
    alignment a multiple of both.
    """
    tile_m, tile_m2 = int(tile_m), int(tile_m2)
    out = [tile_m]
    for cand in sorted(int(v) for v in variants):
        align = max(cand, tile_m2)
        if cand > tile_m and align % tile_m == 0 and align % tile_m2 == 0:
            out.append(cand)
    return tuple(out)


def _s1f_plan_lds_tile(
    config: "MegaMoEConfig", tile_m: int, tile_m2: int, bound: int
) -> int:
    """``tile_m``, or the smallest stage-1 tile above it (see
    ``_lds_raise_candidates``) whose ``tdm_compact_plan`` fits in LDS.

    The S1F plan keeps one t2e entry per flag tile (``s1f_flag_m`` rows) of the
    arena, so at EP16 decode (arena 16 x 16384 rows) a 16-row tile needs ~420 KiB
    and the launch fails with hipErrorInvalidValue; 32 rows fit. The estimate
    mirrors what ``_plan_for`` compiles: the plan's flag tile, the arena cap
    (bounded by the widest tile), the sparse layout, and every workgroup count
    the step can launch (the LDS is not monotonic in it). Only the S1F plan
    allocates t2e, so with S1F off the tile is left alone.
    """
    from ..compact_plan import (
        compact_hist_layout,
        compact_plan_blocks,
        compact_plan_lds_bytes,
        compact_plan_lds_limit,
        compact_row_capacity,
    )
    from ..s1f_ctl import _S1F_VARIANTS, read_s1f_mode
    from ..s1f_stage1 import s1f_flag_m

    if not read_s1f_mode():
        return tile_m
    npes = int(config.world_size)
    epr = int(config.experts_per_rank)
    topk = int(config.topk)
    max_routes = int(config.max_tokens_per_rank) * topk
    _, _, use_sparse = compact_hist_layout(
        npes=npes, experts_per_rank=epr, max_routes=max_routes
    )
    # A rank sends at most its own tokens, which the step's recv bound and the
    # rank capacity both bound; the plan runs compact_plan_blocks(routes) groups.
    step_tokens = max(1, min(int(config.max_tokens_per_rank), int(bound)))
    max_blocks = compact_plan_blocks(step_tokens * topk)
    cap = compact_row_capacity(
        max_recv=config.max_recv,
        topk=topk,
        experts_per_rank=epr,
        tile_m=max(_S1F_VARIANTS),
    )
    limit = compact_plan_lds_limit()
    need = 0
    tile_m = int(tile_m)
    for cand in _lds_raise_candidates(tile_m, tile_m2, _S1F_VARIANTS):
        need = max(
            compact_plan_lds_bytes(
                npes=npes,
                experts_per_rank=epr,
                compact_cap=cap,
                max_routes=max_routes,
                tile_m=s1f_flag_m(cand),
                plan_blocks=blocks,
                emit_runs=True,
                s1f=True,
                use_sparse=use_sparse,
            )
            for blocks in range(1, max_blocks + 1)
        )
        if need <= limit:
            return cand
    key = (npes, epr, int(config.max_recv), int(tile_m), max_blocks)
    if need and key not in _LDS_WARNED:
        _LDS_WARNED.add(key)
        logger.warning(
            "MegaMoE S1F compact plan needs %d B LDS at every tile >= %d "
            "(limit %d B, %d ranks x %d experts, max_recv %d, %d plan blocks); "
            "its launch will fail",
            need,
            tile_m,
            limit,
            npes,
            epr,
            int(config.max_recv),
            max_blocks,
        )
    return tile_m


# The widest compact tile a grouped-GEMM CSV row names; bounds the compact
# rows when the tile cannot be looked up (inter_dim unknown).
_MAX_COMPACT_TILE_M = 256
# The compact plan's limits: its LDS histogram's (rank, expert) segments, and
# the lanes of its one block, which runs a wave per peer.
_MAX_PLAN_SEGMENTS = 1024
_MAX_PLAN_THREADS = 1024


@dataclass(frozen=True)
class _CompactGeometry:
    """The compact dispatch's row geometry, sized for the arena's capacity bucket."""

    tile_m: int  # the capacity bucket's GEMM tile; each step clamps to it
    cap: int  # recv rows the arena holds
    wire_row: int  # payload, then its e8m0 row, 128 B aligned
    hist_stride: int
    max_routes: int

    @classmethod
    def of(cls, config: MegaMoEConfig, tile_m: int | None = None):
        from ..compact_plan import compact_hist_stride, compact_row_capacity

        tile = _compact_gemm_align_m(config) if tile_m is None else tile_m
        max_routes = config.max_tokens_per_rank * config.topk
        return cls(
            tile_m=tile,
            cap=compact_row_capacity(
                max_recv=config.max_recv,
                topk=config.topk,
                experts_per_rank=config.experts_per_rank,
                tile_m=tile,
            ),
            wire_row=_align_up(
                config.dispatch_token_nbytes + config.dispatch_scale_nbytes, 128
            ),
            hist_stride=compact_hist_stride(
                npes=config.world_size,
                experts_per_rank=config.experts_per_rank,
                max_routes=max_routes,
            ),
            max_routes=max_routes,
        )


@dataclass(frozen=True)
class _CompactStep:
    """One step's compact geometry, fixed from the caller's recv bound. Python
    ints, so a captured graph keeps a static grid and each captured batch size
    gets the geometry tuned for its own bucket."""

    recv_bound: int  # the CSV token bucket
    align_m: int  # per-expert row alignment the plan writes
    rows: int  # row upper bound, bounding the GEMM grid
    # GEMM1's tile_m and GEMM2's WMMA M-repeat once fused_moe clamps them to
    # align_m; 0 when not resolved (the arena-capacity placeholder step).
    g1_tile_m: int = 0
    quant_wmma_rep: int = 0
    g1_tdm_b_th: int = 0  # GEMM1's weight TDM temporal hint
    g1_tdm_as_in_prologue: int = 0  # GEMM1's A-scale prologue


class _CompactDispatch(_Dispatch):
    """The FlyDSL compact plan, then its TDM dispatch: recv rows grouped per
    expert and padded to the GEMM tile, the layout the grouped GEMM reads in
    place.

    The plan runs on the caller's stream, in order. Two hist/done slots and
    local tok_map/psum buffers let the next layer's plan be issued before this
    layer's expert GEMM.

    Recv slots are reserved one atomic per (block, peer) and handed out
    block-local. The TDM staging arrays stand in for the HIP kernel's
    ``__device__`` BSS: FINALIZE gathers idx / weights / srcmap into a peer-major
    destTokId SoA so META can ship each block's reserved run as contiguous TDM
    copies.
    """

    wires = ("fp8", "fp4")
    output_layout = BatchLayout.EXPERT_GROUPED
    uses_mori = False
    # The plan reserves the recv slots itself.
    provides_aggregated_reservation = False
    _PLAN_SLOTS = 2

    def __init__(self, config: MegaMoEConfig, caps=None):
        # Decode walks routes, prefill tokens (see _DISPATCH_COMPACT).
        blocks_env = os.environ.get("AITER_TDM_COMPACT_BLOCKS")
        warps_env = os.environ.get("AITER_TDM_COMPACT_WARPS")
        if blocks_env is not None or warps_env is not None:
            route_parallel = os.environ.get(
                "AITER_TDM_COMPACT_ROUTE_PARALLEL", "0"
            ) in ("1", "true", "True")
            schedule = (
                (
                    None,
                    int(blocks_env or "64"),
                    int(warps_env or "8"),
                    route_parallel,
                ),
            )
        else:
            # EP2 top-6 and EP4 top-9 have their own tables. The generic table
            # still gets the mid-size route overlay from config.py.
            table = _compact_dispatch_schedule(config.world_size, config.topk)
            if table is _DISPATCH_COMPACT:
                upto = _COMPACT_ROUTE_UPTO
                rb, rw = _COMPACT_ROUTE_SPEC
                head = tuple(
                    e for e in table if e[0] is not None and e[0] < min(upto, 512)
                )
                schedule = head + ((upto, rb, rw, True), table[-1])
            else:
                schedule = table
        super().__init__(config, schedule)
        self.compact = _CompactGeometry.of(config)
        self.scale_stride = _align_up(config.dispatch_scale_nbytes, 128)
        self._step = _CompactStep(
            recv_bound=config.max_recv,
            align_m=self.compact.tile_m,
            rows=self.compact.cap,
        )
        self._slot = 0
        self._plan_pending = False
        self._pending_align = None  # the alignment the pending plan writes
        self._plan_launches = {}
        self.fusion = _Stage1Fusion(self)

    @classmethod
    def check(cls, config: MegaMoEConfig) -> None:
        from ..compact_plan import compact_plan_waves

        segs = config.world_size * config.experts_per_rank
        if segs > _MAX_PLAN_SEGMENTS:
            raise ValueError(
                f"the compact plan holds at most {_MAX_PLAN_SEGMENTS} (rank, "
                f"expert) segments, got world_size * experts_per_rank = {segs}"
            )
        waves = compact_plan_waves(
            npes=config.world_size,
            max_routes=config.max_tokens_per_rank * config.topk,
        )
        if waves * _WAVE_SIZE > _MAX_PLAN_THREADS:
            raise ValueError(
                "the compact plan runs a wave per peer in one block of at most "
                f"{_MAX_PLAN_THREADS // _WAVE_SIZE} waves, got {waves} for "
                f"world_size={config.world_size}"
            )

    @classmethod
    def regions(cls, config: MegaMoEConfig, caps=None) -> dict:
        return cls.regions_for_tile(config, _compact_gemm_align_m(config))

    @staticmethod
    def regions_for_tile(
        config: MegaMoEConfig, tile_m: int, *, s1f: bool | None = None
    ) -> dict:
        """The arena regions at GEMM tile ``tile_m``, which pads every expert's
        rows and so sizes the recv rows and their map.

        ``s1f=True`` adds the stage-1 flag region even when this config would
        not build the kernel, which is how the keyword VMM bound stays an
        upper bound. ``None`` follows ``AITER_MEGA_S1F`` and the shape gate,
        the same decision the instance allocates with.
        """
        from ..compact_plan import compact_done_nbytes

        geo = _CompactGeometry.of(config, tile_m)
        max_recv, topk = config.max_recv, config.topk
        regions = {
            "tok_off": 4,
            # 8 bytes a source, as mori's dispatch signals.
            "recv_num": 2 * config.world_size * 4,
            "recv_to_src_token": max_recv * 4,
            "out_idx": max_recv * topk * 4,
            "out_wts": max_recv * topk * 4,
            "disp_out": geo.cap * geo.wire_row,
            "ep_rowmap": (geo.cap + 1) * 8,
            "compact_hist": 2 * geo.hist_stride * 4,
            "compact_done": compact_done_nbytes(),
        }
        if s1f is None:
            s1f = allocates_flags(config)
        if s1f:
            from ..s1f_stage1 import FLAG_STRIDE

            # The keyword VMM bound forces the region on for every compact
            # wire. A world the flag word cannot hold never builds the kernel,
            # so it does not take the bytes either.
            if config.world_size * 4 <= FLAG_STRIDE:
                regions["tile_flag"] = tile_flag_nbytes(
                    compact_rows=geo.cap, world_size=config.world_size
                )
        return regions

    def build(self, res: _EpResources) -> None:
        super().build(res)
        from ..compact_plan import compact_plan_blocks

        config, geo, arena = self.config, self.compact, res.arena
        device = res.total_recv.device
        epr = config.experts_per_rank
        segs = config.world_size * epr
        slots = range(self._PLAN_SLOTS)
        # Slot 0 writes the shared map, slot 1 its own.
        self._tok_maps = [res.token_destination_map] + [
            torch.full_like(res.token_destination_map, -1) for _ in slots[1:]
        ]
        self._masked_ms = [
            torch.zeros(epr, dtype=torch.int32, device=device) for _ in slots
        ]
        self._psums = [
            torch.zeros(epr, dtype=torch.int32, device=device) for _ in slots
        ]
        self._block_hists = [
            torch.empty(
                compact_plan_blocks(geo.max_routes) * segs,
                dtype=torch.int32,
                device=device,
            )
            for _ in slots
        ]
        self._send_bases = [
            torch.empty(segs, dtype=torch.int32, device=device) for _ in slots
        ]
        self._barriers = [
            torch.zeros(4, dtype=torch.int32, device=device) for _ in slots
        ]
        # The grouped GEMM reads the compact rows' experts off the plan, so it
        # is handed placeholders for the per-row routing.
        self._dummy_ids = torch.zeros(
            (1, config.topk), dtype=torch.int32, device=device
        )
        self._dummy_wts = torch.zeros(
            (1, config.topk), dtype=torch.float32, device=device
        )
        # Buffers the stage-1 plan variants capture, before any of them compile.
        self.fusion.arm()
        # Warm both hist/done slots and the capacity bucket: compiling inside
        # graph capture is not allowed.
        for slot in slots:
            self._plan_for(geo.tile_m, slot)
            if self.fusion.plan_mode(geo.tile_m):
                self._plan_for(geo.tile_m, slot, tok_map=False)
                if _QUANT_FUSE_BLOCKS:
                    self._plan_for(
                        geo.tile_m,
                        slot,
                        tok_map=False,
                        quant_blocks=_QUANT_FUSE_BLOCKS,
                    )
        self._precompile_plans()
        self._kernels = self._build_kernels()
        # Width in whatever recv_dtype counts: bytes on both quantizing wires.
        width = (
            config.dispatch_token_nbytes
            // config.dispatch_wire_spec.recv_dtype.itemsize
        )
        storage = _from_gpu_ptr(
            arena.local_ptr("disp_out"),
            (geo.cap * geo.wire_row,),
            config.dispatch_wire_spec.recv_dtype,
        )
        self.recv_x = torch.as_strided(storage, (geo.cap, width), (geo.wire_row, 1))
        # Each row's e8m0 scales follow its payload inside the wire row.
        scale_row = config.dispatch_scale_nbytes
        storage = _from_gpu_ptr(
            arena.local_ptr("disp_out") + config.dispatch_token_nbytes,
            ((geo.cap - 1) * geo.wire_row + scale_row,),
            torch.uint8,
        )
        self.recv_scales = torch.as_strided(
            storage, (geo.cap, scale_row), (geo.wire_row, 1)
        )
        self._ep_rowmap = _from_gpu_ptr(
            arena.local_ptr("ep_rowmap"), (geo.cap + 1, 2), torch.int32
        )

    def _build_kernels(self) -> dict:
        """The TDM dispatch kernels, keyed by (block, warp, route_parallel) spec."""
        config, geo, arena = self.config, self.compact, self.res.arena
        device = self.res.total_recv.device
        payload_dim = config.dispatch_wire_elem_count
        elem_size = config.dispatch_wire_spec.recv_dtype.itemsize
        _, slots = tdm_stage_capacity(npes=config.world_size, max_recv=config.max_recv)
        self._stage = (
            torch.empty(slots * config.topk, dtype=torch.int32, device=device),
            torch.empty(slots * config.topk, dtype=torch.int32, device=device),
            torch.empty(slots, dtype=torch.int32, device=device),
            torch.empty(
                slots * self.scale_stride,
                dtype=torch.uint8,
                device=device,
            ),
        )
        for buf in self._stage:
            if buf.data_ptr() % 128:
                raise RuntimeError(
                    "TDM staging allocations must be 128-byte aligned, got "
                    f"0x{buf.data_ptr():x}"
                )
        self._stage_ptrs = tuple(buf.data_ptr() for buf in self._stage)
        # Compact compiles the metadata batch away, so its LDS tile is one wire
        # row.
        slab_bytes = geo.wire_row
        # Clamp warp count to the LDS tile budget but keep the tuned block
        # count, which is what paces the grid barrier, and keep the caller's
        # spec as the key so the runtime pick still resolves.
        max_warps = tdm_max_warps(
            hidden_dim=payload_dim,
            hidden_elem_size=elem_size,
            npes=config.world_size,
            slab_bytes=slab_bytes,
        )
        built = {}
        kernels = {}
        for spec in self.specs:
            route_parallel = len(spec) > 2 and bool(spec[2])
            geom = (spec[0], min(spec[1], max_warps), route_parallel)
            if geom not in built:
                built[geom] = _make_dispatch_tdm(
                    rank=config.rank,
                    npes=config.world_size,
                    experts_per_rank=config.experts_per_rank,
                    experts_per_token=config.topk,
                    hidden_dim=payload_dim,
                    hidden_elem_size=elem_size,
                    slab_bytes=slab_bytes,
                    max_tok_per_rank=config.max_tokens_per_rank,
                    max_recv=geo.cap,
                    compact_row_stride=geo.wire_row,
                    enable_signal=True,
                    off_tok_off=arena.offset("tok_off"),
                    off_recv_num=arena.offset("recv_num"),
                    off_tis=arena.offset("recv_to_src_token"),
                    off_out_idx=arena.offset("out_idx"),
                    off_out_wts=arena.offset("out_wts"),
                    off_out_tok=arena.offset("disp_out"),
                    off_out_scales=(
                        arena.offset("disp_out") + config.dispatch_token_nbytes
                    ),
                    scale_bytes=config.dispatch_scale_nbytes,
                    scale_stride=self.scale_stride,
                    block_num=geom[0],
                    warp_num_per_block=geom[1],
                    clear_route_counter=False,
                    compact_plan=True,
                    off_ep_rowmap=arena.offset("ep_rowmap"),
                    # One payload per token per peer. The grouped GEMM scatters
                    # those rows into expert order. The stage-1 kernel does not
                    # launch this dispatch, so the flag stays off on that path.
                    row_gather=True,
                    max_tok_slot_stride=config.max_tokens_per_rank * config.topk,
                    route_parallel=route_parallel,
                )
            kernels[spec] = built[geom]
        # The schedule picks a different dispatch for prefill. Its only
        # runtime inputs are addresses, integers and a stream.
        from aiter.aot.flydsl.call_warm_up import _enabled

        from ..warmup import try_preload

        def preload():
            with preload_launches():
                for kernel in built.values():
                    _run_compiled(
                        kernel,
                        arena.handle,
                        *(0,) * 13,
                        config.rank,
                        1,
                        fx.Stream(torch.cuda.current_stream()),
                    )

        if _enabled():
            try_preload("the gfx1250 MegaMoE dispatch", preload)
        return kernels

    def prepare_step(self, recv_token_bound: int | None) -> None:
        """Fix this step's geometry before the stage-1 verdict, which is per tile."""
        _check_recv_token_bound(self.config, "recv_token_bound", recv_token_bound)
        self._step = self._step_for(self._recv_bound(recv_token_bound))

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        recv_token_bound: int | None = None,
        next_topk_ids: torch.Tensor | None = None,
        next_recv_token_bound: int | None = None,
        begin_step: bool = True,
        s1f: bool = False,
    ) -> _DispatchBatch:
        """Compact cannot slice recv_x -- the rows are grouped per expert, not
        token-major -- so ``recv_token_bound`` is spent on the step's geometry
        instead: it picks the plan's alignment, the GEMM's tile and the GEMM's
        grid. ``next_topk_ids`` starts the next layer's plan once this dispatch
        is issued.

        ``s1f`` skips the dispatch kernel: the stage-1 kernel, launched in place
        of GEMM1, ships the rows off the plan's run table.
        """
        config, res = self.config, self.res
        token_count = int(hidden_states.shape[0])
        _check_recv_token_bound(config, "recv_token_bound", recv_token_bound)
        _check_recv_token_bound(config, "next_recv_token_bound", next_recv_token_bound)
        if begin_step:
            self.prepare_step(recv_token_bound)
        if self._plan_pending and self._pending_align != self._step.align_m:
            raise ValueError(
                "the compact plan already started for this step aligns each "
                f"expert's rows to {self._pending_align}, but "
                f"recv_token_bound={recv_token_bound} needs {self._step.align_m}; "
                "pass the bound the plan was started with"
            )
        kernel = self._kernels[_pick(self.schedule, token_count)]
        # The plan quantizes the payload itself when the fused quant is on;
        # otherwise the standalone quant follows it.
        fused_quant = self.fusion.wants_fused_quant(s1f)
        if not self._plan_pending:
            self._launch_plan(
                topk_ids,
                token_count,
                self._slot,
                self._step.align_m,
                tok_map=not s1f,
                quant_src=hidden_states if fused_quant else None,
            )
        if fused_quant:
            payload = self._quant_payload[:token_count]
            scales_ptr = (
                self.fusion.wire[:token_count].data_ptr() + config.dispatch_token_nbytes
            )
        else:
            payload, scales_ptr, _ = self.fusion.quantize(
                hidden_states, token_count, s1f
            )
        self._plan_pending = False
        slot, step = self._slot, self._step
        if s1f:
            self.fusion.stash(
                slot=slot,
                token_count=token_count,
                payload=payload,
                scales_ptr=scales_ptr,
                wts_ptr=topk_weights.data_ptr(),
            )
        else:
            stream = fx.Stream(torch.cuda.current_stream())
            _run_compiled(
                kernel,
                res.arena.handle,
                payload.data_ptr(),
                topk_ids.data_ptr(),
                topk_weights.data_ptr(),
                self._tok_maps[slot].data_ptr(),
                res.destination_peer_counter.data_ptr(),
                res.dispatch_barrier.data_ptr(),
                res.total_recv.data_ptr(),
                *self._stage_ptrs,
                scales_ptr,
                res.route_counter.data_ptr(),
                config.rank,
                token_count,
                stream,
            )
        batch = _DispatchBatch(
            x=self.recv_x,
            topk_weights=self._dummy_wts,
            topk_ids=self._dummy_ids,
            scales=self.recv_scales,
            num_local_tokens=None,
            routing=self._routing(token_count),
            layout=BatchLayout.EXPERT_GROUPED,
            grouping=ExpertGrouping(
                masked_m=self._masked_ms[slot],
                psum=self._psums[slot],
                ep_rowmap=self._ep_rowmap,
                wire_row_stride=self.compact.wire_row,
                recv_bound=step.recv_bound,
                align_m=step.align_m,
                rows=step.rows,
                # The stage-1 kernel ships rows itself. Scattering the wire
                # first would drop the stride that kernel requires.
                row_gather=not s1f,
            ),
        )
        if next_topk_ids is not None and int(next_topk_ids.shape[0]) > 0:
            # Dispatch of this layer is queued, so tok_map[slot] is free once
            # it finishes. GEMM still reads psum/masked_m of this slot; the
            # next plan writes the other slot.
            nxt = 1 - slot
            count = int(next_topk_ids.shape[0])
            ahead = self._step_for(self._recv_bound(next_recv_token_bound))
            # tok_map follows the NEXT step's tile, then this step is restored:
            # GEMM1 still reads the alignment just dispatched.
            saved = self._step
            self._step = ahead
            drop_tok_map = self.fusion.step_will_run()
            self._step = saved
            self._launch_plan(
                next_topk_ids,
                count,
                nxt,
                ahead.align_m,
                tok_map=not drop_tok_map,
            )
            self._slot = nxt
        return batch

    def prefetch(self, topk_ids, recv_token_bound=None) -> None:
        """Launch the plan for ``topk_ids`` into this step, in stream order."""
        _check_recv_token_bound(self.config, "recv_token_bound", recv_token_bound)
        token_count = int(topk_ids.shape[0])
        self._step = self._step_for(self._recv_bound(recv_token_bound))
        self._launch_plan(
            topk_ids,
            token_count,
            self._slot,
            self._step.align_m,
            tok_map=not self.fusion.step_will_run(),
        )

    def warmup(self, recv_token_bound=None, token_count=None) -> None:
        """Compile the plan this bound's tile needs, in both slots.

        ``token_count`` selects the launch width. A captured batch whose width
        never ran eagerly would otherwise reach the JIT inside the capture.
        """
        _check_recv_token_bound(self.config, "recv_token_bound", recv_token_bound)
        self._step = self._step_for(self._recv_bound(recv_token_bound))
        tok = (
            int(self.config.max_tokens_per_rank)
            if token_count is None
            else int(token_count)
        )
        for slot in range(self._PLAN_SLOTS):
            self._plan_for(self._step.align_m, slot, tok)
            if self.fusion.plan_mode(self._step.align_m):
                self._plan_for(self._step.align_m, slot, tok, tok_map=False)
                if _QUANT_FUSE_BLOCKS:
                    self._plan_for(
                        self._step.align_m,
                        slot,
                        tok,
                        tok_map=False,
                        quant_blocks=_QUANT_FUSE_BLOCKS,
                    )

    def _recv_bound(self, recv_token_bound: int | None) -> int:
        """This step's recv bound: the caller's, already checked, else the
        arena's capacity. What a rank receives depends on its peers' token
        counts, so nothing smaller can be inferred from its own."""
        if recv_token_bound is None:
            return int(self.config.max_recv)
        return int(recv_token_bound)

    def _step_for(self, recv_bound: int) -> _CompactStep:
        from ..compact_plan import compact_row_capacity

        config, geo = self.config, self.compact
        bound = max(1, min(int(recv_bound), config.max_recv))
        tile_m, tile_m2, m_warp2, b_th, as_pro = _compact_gemm_tiles(
            config, recv_bound=bound
        )
        # The arena holds rows for the capacity tile, and the CSV tiles are not
        # monotonic in the token bucket, so a smaller bound can still name a
        # wider tile. Clamping keeps every step inside the allocated rows.
        align_m = min(max(tile_m, tile_m2), geo.tile_m)
        rows = compact_row_capacity(
            max_recv=bound,
            topk=config.topk,
            experts_per_rank=config.experts_per_rank,
            tile_m=align_m,
        )
        # fused_moe clamps both GEMM tiles to the plan alignment.
        tile_m2 = min(tile_m2, align_m)
        return _CompactStep(
            recv_bound=bound,
            align_m=align_m,
            rows=min(rows, geo.cap),
            g1_tile_m=min(tile_m, align_m),
            quant_wmma_rep=max(1, tile_m2 // max(1, m_warp2) // 16),
            g1_tdm_b_th=b_th,
            g1_tdm_as_in_prologue=as_pro,
        )

    def step_geometry(self, recv_token_bound: int | None) -> _CompactStep:
        """The step geometry ``forward(recv_token_bound=recv_token_bound)`` runs,
        without touching this dispatch's own step state."""
        return self._step_for(self._recv_bound(recv_token_bound))

    def align_m_for(self, recv_token_bound: int | None) -> int:
        """The per-expert row alignment ``forward(recv_token_bound=recv_token_bound)``
        writes (``step_geometry``'s ``align_m``)."""
        return self.step_geometry(recv_token_bound).align_m

    def _precompile_plans(self) -> None:
        """The S1F plans, required before graph capture as on main, then,
        with the warm-up on, the plain plans of the recv bounds above the S1F
        cutoff (or of every bound with S1F off). The latter only save a
        first-launch compile: a failure there is logged once and its plans
        compile at their first launch; ``AITER_FLYDSL_AOT_STRICT=1`` raises.
        """
        from aiter.aot.flydsl.call_warm_up import _enabled

        self._precompile_s1f_plans(fused=True)
        if _enabled():
            from ..warmup import try_preload

            try_preload(
                "the gfx1250 MegaMoE dispatch plans",
                self._precompile_s1f_plans,
                False,
            )

    def _precompile_s1f_plans(self, fused: bool = True) -> None:
        """Compile the plans of one side of the S1F cutoff, even at alignments
        the other side shares.

        ``fused``: the recv bounds a fused step can have (S1F on only); else
        the bounds above them. A plain plan uses (alignment, slot). Below the
        cutoff even a tile ineligible for S1F has a width-dependent plan.
        Resolve widths with the corresponding step installed, never the arena
        capacity step.
        """
        from ..compact_plan import compact_plan_blocks
        from ..warmup import recv_bounds

        if fused and not self.fusion.enabled:
            return
        config = self.config
        saved = self._step
        steps = {}
        limit = self.fusion.max_recv() if self.fusion.enabled else 0
        for b in recv_bounds(config):
            if (b <= limit) != fused:
                continue
            st = self._step_for(b)
            steps.setdefault(st.align_m, st)
            if fused and not self.fusion.step_reasons(st):
                self.fusion.launch_keys.add(
                    (
                        int(st.align_m),
                        int(st.quant_wmma_rep),
                        int(st.g1_tdm_b_th),
                        int(st.g1_tdm_as_in_prologue),
                    )
                )
        widths = {}
        if fused and steps:
            for tok in range(1, int(config.max_tokens_per_rank) + 1):
                wb = (
                    self._plan_waves_for(tok),
                    compact_plan_blocks(tok * int(config.topk)),
                )
                widths.setdefault(wb, tok)
        try:
            for align_m, st in steps.items():
                self._step = st
                for tok in widths.values() if fused else (None,):
                    for slot in range(self._PLAN_SLOTS):
                        self._plan_for(align_m, slot, tok)
                        if not fused or not self.fusion.plan_mode(align_m):
                            continue
                        self._plan_for(align_m, slot, tok, tok_map=False)
                        if _QUANT_FUSE_BLOCKS:
                            self._plan_for(
                                align_m,
                                slot,
                                tok,
                                tok_map=False,
                                quant_blocks=_QUANT_FUSE_BLOCKS,
                            )
        finally:
            self._step = saved

    def _plan_waves_for(self, token_count: int | None) -> int:
        """Wave count for this step's route count.

        The histogram layout stays on the arena capacity so every rank agrees
        on the stride. Only the launch width follows the step.
        """
        from ..compact_plan import compact_plan_waves

        routes = self.compact.max_routes
        if token_count is not None:
            routes = min(routes, max(1, int(token_count) * int(self.config.topk)))
        waves = compact_plan_waves(npes=self.config.world_size, max_routes=routes)
        if self.fusion.enabled and not self.fusion.step_off():
            # The stage-1 plan runs alone between the quant and the kernel,
            # and its tables want the wide scan.
            waves = max(waves, 16)
        return waves

    def _slot_bufs(self, slot: int) -> dict:
        bufs = {
            "tok_map": self._tok_maps[slot],
            "block_hist": self._block_hists[slot],
            "send_base": self._send_bases[slot],
            "masked_m": self._masked_ms[slot],
            "psum": self._psums[slot],
            "barrier": self._barriers[slot],
        }
        bufs.update(self.fusion.extra_bufs(slot))
        return bufs

    def _plan_route_cap(self, blocks: int, align_m: int, plan_s1f: bool) -> int | None:
        """The route cap a compact-plan launch of ``blocks`` workgroups is built
        with (``config.compact_plan_route_cap``), or None.

        None where the cap binds nothing (``max_routes`` already sizes the
        table), and where the LDS route table and send list it adds would put
        the plan past the device's LDS (``compact_plan_lds_bytes``, with the
        tables this launch compiles): that launch keeps the global route path,
        as a build without a cap does. The step's tile was chosen for the plan
        without a cap (``_s1f_plan_lds_tile``), so the cap never costs a tile.
        """
        from ..compact_plan import (
            compact_hist_layout,
            compact_plan_lds_bytes,
            compact_plan_lds_limit,
        )
        from ..config import compact_plan_route_cap

        config, geo = self.config, self.compact
        route_cap = compact_plan_route_cap(blocks)
        if route_cap is None or route_cap >= geo.max_routes:
            return None
        tile_m = int(align_m)
        if plan_s1f:
            from ..s1f_stage1 import s1f_flag_m

            tile_m = s1f_flag_m(tile_m)
        _, _, use_sparse = compact_hist_layout(
            npes=config.world_size,
            experts_per_rank=config.experts_per_rank,
            max_routes=geo.max_routes,
        )
        need = compact_plan_lds_bytes(
            npes=config.world_size,
            experts_per_rank=config.experts_per_rank,
            compact_cap=geo.cap,
            max_routes=geo.max_routes,
            tile_m=tile_m,
            plan_blocks=blocks,
            emit_runs=plan_s1f,  # as compile_tdm_compact_plan: s1f implies it
            s1f=plan_s1f,
            use_sparse=use_sparse,
            route_cap=route_cap,
        )
        return route_cap if need <= compact_plan_lds_limit() else None

    def _plan_for(
        self,
        align_m: int,
        slot: int,
        token_count: int | None = None,
        tok_map: bool = True,
        quant_blocks: int = 0,
    ):
        """The compact-plan launch that aligns each expert's rows to ``align_m``.

        Compiled per alignment, hist/done slot, launch width and, on the
        stage-1 path, whether it rewrites tok_map or quantizes in the same
        launch. The plan and the expert GEMM must agree on the tile, and
        double-buffered plans must not share a done counter.
        """
        from ..compact_plan import (
            compact_plan_blocks,
            compact_plan_waves,
            compile_tdm_compact_plan,
        )

        align_m = int(align_m)
        slot = int(slot)
        # A step over the S1F max recv keeps the S1F=0 plan.
        fused = self.fusion.enabled and not self.fusion.step_off()
        plan_s1f = fused and self.fusion.plan_mode(align_m)
        write_tok_map = (not plan_s1f) or bool(tok_map)
        qb = int(quant_blocks) if plan_s1f else 0
        # With the stage-1 kernel off, one launch per alignment and slot, as
        # before: the width is the plan's own default. On, the width follows
        # the step, and tok_map / the fused quant are their own kernels.
        if fused:
            waves = self._plan_waves_for(token_count)
            routes = (
                self.compact.max_routes
                if token_count is None
                else int(token_count) * int(self.config.topk)
            )
            blocks = compact_plan_blocks(routes)
            # A launch of b < _PLAN_MAX_BLOCKS blocks carries at most
            # b * _LDS_ROUTE_CAP routes, so each block's routes and send list
            # stay in LDS even when the arena was sized for far more (decode at
            # max_tokens_per_rank 32768: max_routes 131072).
            route_cap = self._plan_route_cap(blocks, align_m, plan_s1f)
            if route_cap is not None and routes > route_cap:
                raise RuntimeError(
                    f"compact plan: {routes} routes in a launch built for at "
                    f"most {route_cap} (blocks={blocks})"
                )
            key = (align_m, slot, waves, blocks, write_tok_map, plan_s1f, qb, route_cap)
        else:
            waves, blocks, route_cap = None, None, None
            key = (align_m, slot)
        launch = self._plan_launches.get(key)
        if launch is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"compact plan for align_m={align_m} slot={slot} "
                    f"waves={waves} blocks={blocks} was not compiled before "
                    "graph capture; warm this token bucket eagerly first"
                )
            config, geo, arena = self.config, self.compact, self.res.arena
            extra = {}
            if fused:
                full_waves = compact_plan_waves(
                    npes=config.world_size, max_routes=geo.max_routes
                )
                extra = {
                    "plan_waves": None if waves == full_waves else waves,
                    "plan_blocks": blocks,
                    "quant_blocks": qb,
                    "quant_model_dim": config.hidden_dim if qb else 0,
                    "quant_row_stride": geo.wire_row if qb else 0,
                    "quant_payload_bytes": (config.dispatch_token_nbytes if qb else 0),
                }
                if plan_s1f:
                    extra.update(s1f=True, write_tok_map=write_tok_map, align_m=align_m)
                if route_cap is not None:
                    extra["route_cap"] = route_cap
            # Stage-1: runs and tile_info per producer flag tile; experts are
            # still padded to the step's GEMM1 tile (align_m).
            tile_m = align_m
            if plan_s1f:
                from ..s1f_stage1 import s1f_flag_m

                tile_m = s1f_flag_m(align_m)
            launch = compile_tdm_compact_plan(
                rank=config.rank,
                npes=config.world_size,
                experts_per_rank=config.experts_per_rank,
                topk=config.topk,
                tile_m=tile_m,
                # The arena's row count, not this step's: the plan bounds what
                # it may write against the region it writes into.
                compact_cap=geo.cap,
                off_hist=arena.offset("compact_hist") + slot * geo.hist_stride * 4,
                off_done=arena.offset("compact_done") + slot * 4,
                hist_stride=geo.hist_stride,
                max_routes=geo.max_routes,
                hist_pingpong=False,
                **extra,
            )
            # Compiled now, without a launch, so a graph capture never has to.
            _preload_compiled(
                launch,
                *self._plan_args(
                    0, 0, slot, plan_s1f=plan_s1f, quant_src_ptr=0, wire_ptr=0
                ),
            )
            self._plan_launches[key] = launch
        return launch

    def _plan_args(
        self,
        topk_ids_ptr: int,
        token_count: int,
        slot: int,
        *,
        plan_s1f: bool = False,
        quant_src_ptr: int = 0,
        wire_ptr: int = 0,
    ) -> tuple:
        bufs = self._slot_bufs(slot)
        args = (
            self.res.arena.handle,
            topk_ids_ptr,
            bufs["tok_map"].data_ptr(),
            bufs["block_hist"].data_ptr(),
            bufs["send_base"].data_ptr(),
            bufs["masked_m"].data_ptr(),
            bufs["psum"].data_ptr(),
            bufs["barrier"].data_ptr(),
            self.config.rank,
            token_count,
        )
        if plan_s1f:
            args += (
                bufs["send_list"].data_ptr(),
                bufs["runs"].data_ptr(),
                bufs["tile_src"].data_ptr(),
                int(quant_src_ptr),
                int(wire_ptr),
            )
        return args + (fx.Stream(torch.cuda.current_stream()),)

    def _launch_plan(
        self,
        topk_ids: torch.Tensor,
        token_count: int,
        slot: int,
        align_m: int,
        *,
        tok_map: bool = True,
        quant_src: torch.Tensor | None = None,
    ) -> None:
        plan_s1f = self.fusion.plan_mode(align_m) and not self.fusion.step_off()
        qb = _QUANT_FUSE_BLOCKS if plan_s1f and quant_src is not None else 0
        quant_ptr = 0 if quant_src is None else quant_src.data_ptr()
        wire_ptr = 0 if self.fusion.wire is None else self.fusion.wire.data_ptr()
        _run_compiled(
            self._plan_for(
                align_m,
                slot,
                token_count,
                tok_map=tok_map,
                quant_blocks=qb,
            ),
            *self._plan_args(
                topk_ids.data_ptr(),
                token_count,
                slot,
                plan_s1f=plan_s1f,
                quant_src_ptr=quant_ptr,
                wire_ptr=wire_ptr,
            ),
        )
        self._plan_pending = True
        self._pending_align = align_m

    def close(self) -> None:
        """Nothing to release: its kernels and buffers are not held by mori."""
