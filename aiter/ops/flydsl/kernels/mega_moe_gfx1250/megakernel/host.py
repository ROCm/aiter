# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The megakernel's host side: MegaKernel (one compiled kernel bound to
a MegaMoE's arena and combine), SlotsMega, CompactMega and
CompactMegaSet."""

from __future__ import annotations

import warnings

from aiter.ops.flydsl.moe_common import DEFAULT_SITUV2_BETA, DEFAULT_SITUV2_LINEAR_BETA

from .config import (
    SLOTS_CTAS_PER_CU,
    STREAM_PRODUCERS,
    compact_caps,
    compact_ctl_region,
    compact_row_regions,
    compact_variants,
    slots_arrival_layout,
    slots_cap,
    slots_ctl_region,
    slots_variants,
    stream_layout,
    stream_reason,
    stream_seg_cols,
    stream_tile_cap,
    wire_row,
)
from .kernel import make_megakernel
from .norm import HIDDEN as NORM_HIDDEN
from .protocol import (
    CTL_ERR,
    CTL_FAIL,
    ctl_words,
)
from .router import EXPERTS as ROUTER_EXPERTS
from .router import MAX_TOKENS as ROUTER_MAX_TOKENS
from .router import ROUTER_WORDS
from .router import SENT as ROUTER_SENT
from .shared import (
    SH_CTAS,
    SH_FALLBACK_TILES,
    SH_MAX_EXPERTS,
    shared_ctl_words,
    shared_set,
    shared_tile,
)

#: Most tokens per rank (the step's bound over the world) for which the
#: megakernel routes itself. M3.1 EP8 (four
#: GPUs, 16 experts each, shared expert on, us a layer), the caller's router ->
#: this one: 16 tokens 63.6 -> 61.2, 48 71.9 -> 69.6, 80 79.8 -> 78.6; past it
#: the caller's wins, 96 85.9 -> 86.7, 120 89.3 -> 91.9.
ROUTER_SERVE_TOKENS = 80


def mxfp8_rows(x):
    """Unwritten MXFP8 rows of x's shape: E4M3 values, row-major E8M0 per 32."""
    import torch

    from aiter.utility import dtypes

    values = torch.empty(x.shape, dtype=dtypes.fp8, device=x.device)
    shape = (x.shape[0], x.shape[1] // 32)
    return values, torch.empty(shape, dtype=dtypes.fp8_e8m0, device=x.device)


class MegaKernel:
    """A single-kernel MegaMoE bound to one MegaMoE's arena and combine:
    ``layout="slots"`` keeps fixed expert slots, ``layout="compact"`` the
    staged compact layout.
    Each has its own control block, so they share no protocol state."""

    def __init__(
        self,
        config,
        res,
        device,
        layout="slots",
        variant=None,
        ctl=None,
        *,
        slots_workspace=None,
    ):
        """``variant``: compact's (recv_lo, recv_hi, tile, CTAs per CU), one
        of compact_variants(config), or slots' (recv_lo, recv_hi, tile), one
        of slots_variants(config); ``ctl``: its arena control region."""
        import torch

        from aiter.jit.utils.chip_info import get_cu_num

        self.config = config
        self.res = res
        self.layout = layout
        compact = layout == "compact"
        geo = config.geometry
        arena = res.arena
        epr = config.experts_per_rank
        self.row = wire_row(config)
        # Where this kernel's rows start in regions[0] and regions[1].
        self.first_row = 0
        if compact:
            self.recv_lo, self.recv_hi, t, compact_ctas = variant
            self.tile = t
            rows = compact_caps(config, self.recv_hi, t["tile_m"])
            self.cap = rows
            self.mt_cap = rows // t["tile_m"]
            self.regions = (*compact_row_regions(), ctl)
            self.stream_why = stream_reason(config, t, compact_ctas)
            self.stream = self.stream_why is None
            if self.stream:
                lay = stream_layout(
                    npes=config.world_size,
                    experts_per_rank=epr,
                    max_tok_per_rank=geo.max_tokens_per_rank,
                    row=self.row,
                    tile_cap=stream_tile_cap(rows, t["tile_m"]),
                )
                if t.get("m31_prefill") and epr == 16:
                    # EP8 IOD decode may only use slots for the lifetime of
                    # the model. Keep remote flags and other controls eager,
                    # but defer the large local STREAM buffers until needed.
                    self.route = None
                    self._route_words = lay["bytes"] // 4
                else:
                    self.route = torch.zeros(
                        lay["bytes"] // 4, dtype=torch.int32, device=device
                    )
            else:
                self.route = torch.empty(
                    geo.max_tokens_per_rank * config.topk,
                    dtype=torch.int32,
                    device=device,
                )
        else:
            if variant is None:
                variant = slots_variants(config)[0]
            self.recv_lo, self.recv_cap, t = variant
            self.tile = t
            cap = slots_cap(config)
            arrival = slots_arrival_layout(config)
            if arrival is not None:
                kernels = [slots_ctl_region(i) for i in range(len(arrival))]
                cap, self.first_row = arrival[kernels.index(ctl or "slots_ctl")]
            self.cap = cap
            rows = epr * cap
            self.mt_cap = epr * (cap // t["tile_m"])
            self.regions = ("slots_rows", "slots_rowmap", ctl or "slots_ctl")
            self.route = None
            self.stream = False
        self.rows = rows
        from aiter.ops.flydsl.grouped_moe_gfx1250 import get_wmma_m_rep

        rep2 = get_wmma_m_rep(t["tile_m"], t["tile_n2"], 1, 4, "gemm2")
        inter = geo.inter_dim
        # Zeroed once: the control region's counters, parity words and
        # generation flags. Done before construction returns: the peers' first
        # writes may land as soon as every rank is past its construction barrier.
        arena.zero(self.regions[2])
        if self.tile.get("arrival"):
            arena.fill("slots_comb", -1)
        torch.cuda.synchronize(device)
        scale_shape = (rows // rep2, inter // 32 * rep2)
        if compact and self.route is None:
            self.a2 = self.a2_scale = None
            self._scale_shape = scale_shape
        elif slots_workspace is None:
            self.a2 = torch.empty((rows, inter // 2), dtype=torch.uint8, device=device)
            self.a2_scale = torch.empty(scale_shape, dtype=torch.uint8, device=device)
        else:
            # The largest kernel's rows: this one takes the first of them. The
            # scales' WMMA row grouping differs per tile, their bytes do not.
            a2, scales = slots_workspace
            self.a2 = a2[:rows]
            self.a2_scale = scales[: rows * (inter // 32)].view(scale_shape)
        self.ctas_per_cu = compact_ctas if compact else SLOTS_CTAS_PER_CU
        self.workers = int(get_cu_num()) * self.ctas_per_cu
        self._m31_iod = False
        if t.get("m31_decode"):
            from ..s1f_ctl import iod_placement_reason

            self._m31_iod = iod_placement_reason() is not None
            # The shared projections use the last CTAs of the grid.
            # At 448 CTAs a concurrent attention/FFN stream could delay
            # some of them past the shared and reduce waits. Leave two
            # 64-CTA ticket groups free on the 256-CU part.
            self.workers = min(self.workers, 384)
        # Per-call switch for in-process A/B against the staged path. All
        # ranks must flip it together (the paths share no protocol state).
        self.enabled = True
        words = ctl_words(
            experts_per_rank=epr,
            mt_cap=self.mt_cap,
            workers=self.workers,
            npes=config.world_size,
            compact=compact,
        )
        # Control words, then the shared experts' counters.
        self.ctl = torch.zeros(
            words + shared_ctl_words(max_tok_per_rank=geo.max_tokens_per_rank),
            dtype=torch.int32,
            device=device,
        )
        # One launcher per (activation, placed-B constants): the layers of a
        # model can differ in placement, and a dropped launcher unloads its
        # module, which a graph capture in progress cannot take.
        self._launches = {}
        # The in-kernel router's scratch, from the first step that routes here.
        self._router_ws = None
        # Whether the ranks lined up for this kernel's first launch. Once per
        # kernel, not per launcher: the placed-B constants are a rank's own
        # (a weight can stay unplaced on one rank alone), so a barrier taken
        # per launcher could be entered by some ranks only.
        self._lined_up = False
        # Which entry of ``_pipeline_ladder`` the kernel is built with: 0 is the
        # configured tile, a later one a shallower pipeline that fits the CU's
        # LDS (see ``_line_up``).
        self._rung = 0
        self._ladder = None

    def _ensure_stream_workspace(self):
        """Materialize EP8 IOD scratch at warmup or the first compact call.

        The launch reads no peer's private scratch. Keep these allocations
        alive across all later launches and graph replays, like eager ones.
        """
        if self.a2 is not None:
            return
        import torch

        device = self.ctl.device
        shape = (self.rows, self.config.geometry.inter_dim // 2)
        a2 = torch.empty(shape, dtype=torch.uint8, device=device)
        scales = torch.empty(self._scale_shape, dtype=torch.uint8, device=device)
        route = torch.zeros(self._route_words, dtype=torch.int32, device=device)
        self.a2, self.a2_scale, self.route = a2, scales, route

    def serves(self, recv_token_bound) -> bool:
        """Whether a step with this receive bound runs the megakernel: the
        same answer on every rank, since every rank passes the same bound."""
        if not self.enabled:
            return False
        bound = self._bound(recv_token_bound)
        if self.layout == "compact":
            return self.recv_lo < bound <= self.recv_hi
        return self.recv_lo < bound <= self.recv_cap

    def serves_shared(self, shared_experts, tokens) -> bool:
        """Whether this kernel can run ``shared_experts`` (SharedExperts) over
        a step of ``tokens`` local tokens."""
        n_sh, m_sh, hidden = shared_experts.output.shape
        inter = shared_experts.a2.shape[-1]
        tn = self._shared_tile(hidden, inter, tokens, n_sh)[1]
        return (
            1 <= n_sh <= SH_MAX_EXPERTS
            and m_sh == tokens
            and hidden == self.config.hidden_dim
            and tokens <= self.config.geometry.max_tokens_per_rank
            and (2 * inter) % tn == 0
            and hidden % tn == 0
        )

    def serves_router(self, tokens, recv_token_bound=None) -> bool:
        """Whether this kernel routes a step of ``tokens`` local tokens itself:
        M3.1 decode on slots, at the bounds where that wins. The bound decides,
        so a warmup compiles the variant its steps run; ranks need not agree
        (the router is local)."""
        return bool(
            self.layout == "slots"
            and self.tile.get("m31_decode")
            and self.config.geometry.experts == ROUTER_EXPERTS
            and self.config.topk == 4
            and tokens <= ROUTER_MAX_TOKENS
            and self._bound(recv_token_bound)
            <= ROUTER_SERVE_TOKENS * self.config.world_size
        )

    def _on_arrival(self, shared) -> bool:
        """Whether the reduce takes each token as it lands; ``shared``: this
        kernel runs the shared experts too."""
        if shared and not (self.tile.get("m31_decode") and self.tile["tile_m"] < 64):
            # In-kernel shared experts keep the gated reduce (and comb_inp), but
            # for EP8 decode's short steps. With its 64-row tile (120 tokens a
            # rank) reducing on arrival took 86.2 us a layer against 82.8.
            return False
        return bool(self.tile.get("arrival"))

    def serves_norm(self, shared, tokens) -> bool:
        """Whether the reduce can run the next layer's RMSNorm over ``tokens``
        local tokens: where it takes them as they land, a CTA each. ``shared``:
        see _on_arrival."""
        return (
            self._on_arrival(shared)
            and self.config.hidden_dim == NORM_HIDDEN
            and tokens <= self.workers
        )

    def _router_scratch(self):
        """Filled once: each launch leaves it as it found it."""
        if self._router_ws is None:
            import torch

            self._router_ws = torch.full(
                (ROUTER_WORDS,), ROUTER_SENT, dtype=torch.int32, device=self.ctl.device
            )
        return self._router_ws

    def _shared_tile(self, hidden, inter, tokens, experts) -> tuple:
        """The shared GEMMs' tile for a step of ``tokens`` local tokens."""
        slots_tokens = 0 if self.layout == "compact" else max(1, int(tokens))
        return shared_tile(
            int(hidden),
            int(inter),
            slots_tokens,
            self.config.experts_per_rank,
            m31_decode=bool(self.tile.get("m31_decode") and experts == 1),
            m31_iod=self._m31_iod,
        )

    def _bound(self, recv_token_bound) -> int:
        return (
            self.config.max_recv if recv_token_bound is None else int(recv_token_bound)
        )

    def _placement(self, w1, w1_scale, w2, w2_scale):
        """The IOD phase tables of W1 / W2 and the builder's placed-B
        constants (``b_placed1``, ``loc_group1``, ``b_placed2``,
        ``loc_group2``): zeros for a weight left unplaced. The EP4 launcher
        also keys on whether both tables have predecoded helper rows."""
        from aiter.ops.flydsl.iod_locality import is_placed
        from aiter.ops.flydsl.mega_iod_locality import lookup

        if is_placed(w1) or is_placed(w2):
            raise ValueError(
                "The megakernel requires moe_shuffle_weight_iod or unplaced weights. "
                "Use allow_relayout=False with moe_shuffle_weight_scale."
            )
        geo, t = self.config.geometry, self.tile
        h, i = self.config.hidden_dim, geo.inter_dim
        tab1, bp1, g1 = lookup(w1, w1_scale, 2 * i, h, t["tile_n"], t["tile_k"])
        tab2, bp2, g2 = lookup(w2, w2_scale, h, i, t["tile_n2"], t["tile_k2"])
        placed = (bp1, g1 or 1, bp2, g2 or 1)
        if t.get("ep4") == "iod" and bp1 and bp2:
            # A model loaded before enabling the megakernel can still use
            # the native placed reader. X1 vetoes a move from/to such a rank.
            epr = self.config.experts_per_rank
            ready = tab1.numel() == epr * 9 * 16 and tab2.numel() == epr * 10 * 16
            placed = (*placed, ready)
        return (tab1, tab2), placed

    def _shared_spec(self, se, tokens):
        if se is None:
            return ()
        n_sh, m_sh, _ = se.output.shape
        if not self.serves_shared(se, tokens):
            raise ValueError(
                f"the megakernel takes 1..{SH_MAX_EXPERTS} shared experts "
                f"over this step's {tokens} tokens, got {n_sh} over {m_sh}"
            )
        inter = int(se.a2.shape[-1])
        sh_limit, sh_oai = self.config.recipe.compute.shared_gate_up()
        tile = self._shared_tile(self.config.hidden_dim, inter, tokens, n_sh)
        return (
            int(n_sh),
            inter,
            sh_limit,
            tile,
            sh_oai,
            *shared_set(
                self.config.hidden_dim,
                inter,
                self.config.world_size,
                0 if self.layout == "compact" else max(1, int(tokens)),
                int(n_sh),
                tile,
                m31_decode=bool(self.tile.get("m31_decode")),
            ),
            bool(getattr(se, "w_scale_1x32", False)),
        )

    def _launcher(
        self,
        stage1_act,
        placed,
        shared,
        args,
        routed_scale=1.0,
        external_add=False,
        route=(),
        norm=(),
    ):
        """``shared``: the shared experts' (experts, inter_dim, swiglu_limit,
        tile, swiglu_oai, set CTAs, by place, 1x32 weight scales), or ().
        ``routed_scale``: the reduce's compile-time routed scale. A tile that does not
        fit the CU's LDS beside this kernel's arena falls back to the first of
        ``SH_FALLBACK_TILES`` that does, on the plain shared set (the set was
        sized for the tuned tile's items)."""
        key = (
            stage1_act,
            placed,
            shared,
            self._rung,
            float(routed_scale),
            external_add,
            route,
            norm,
        )
        if key not in self._launches:
            from ...tensor_shim import _preload_compiled

            tiles = [tuple(shared[3])] if shared else [None]
            tiles += [t for t in SH_FALLBACK_TILES if shared and t != tiles[0]]
            for i, tile in enumerate(tiles):
                spec = (
                    shared
                    if i == 0
                    else (*shared[:3], tile, shared[4], SH_CTAS, False, *shared[7:])
                )
                try:
                    launch = self._build(
                        stage1_act,
                        placed,
                        spec,
                        routed_scale,
                        external_add,
                        route,
                        norm,
                    )
                    # LDS is checked when FlyDSL traces the launcher, not when
                    # the factory returns it. Never cache or execute a failed tile.
                    _preload_compiled(launch, *args)
                except ValueError as err:
                    if i + 1 == len(tiles) or "do not fit one CU" not in str(err):
                        raise
                    continue
                self._launches[key] = launch
                break
        return self._launches[key]

    def _build(
        self,
        stage1_act,
        placed,
        shared,
        routed_scale=1.0,
        external_add=False,
        route=(),
        norm=(),
    ):
        config, arena = self.config, self.res.arena
        geo = config.geometry
        on_arrival = self._on_arrival(bool(shared))
        return make_megakernel(
            rank=config.rank,
            npes=config.world_size,
            experts=geo.experts,
            experts_per_rank=config.experts_per_rank,
            topk=config.topk,
            model_dim=config.hidden_dim,
            inter_dim=geo.inter_dim,
            max_tok_per_rank=geo.max_tokens_per_rank,
            cap=self.cap,
            row_stride=self.row,
            off_disp=arena.offset(self.regions[0]) + self.first_row * self.row,
            off_rowmap=arena.offset(self.regions[1]) + self.first_row * 8,
            off_ctl=arena.offset(self.regions[2]),
            ctl_capacity=arena.size(self.regions[2]) if self.tile.get("ep4") else 0,
            off_comb_inp=arena.offset("slots_comb" if on_arrival else "comb_inp"),
            comb_slot_stride=config.combine_slot_stride_for(0),
            arena_handle=arena.handle,
            stage1_act=stage1_act,
            workers=self.workers,
            ctas_per_cu=self.ctas_per_cu,
            layout=self.layout,
            mt_cap=self.mt_cap,
            stream=self.stream,
            b_placed1=placed[0],
            loc_group1=placed[1],
            b_placed2=placed[2],
            loc_group2=placed[3],
            ep4_predecoded=len(placed) == 5 and placed[4],
            shared_experts=shared,
            external_add=external_add,
            route=route,
            next_norm=norm,
            routed_scale=float(routed_scale),
            seg_cols=stream_seg_cols(config) if self.stream else 4,
            **{
                "producers": STREAM_PRODUCERS,
                **self.pipeline_tile(),
                "arrival": 2 if on_arrival else int(bool(self.tile.get("arrival"))),
            },
        )

    def _pipeline_ladder(self) -> list:
        """This kernel's tile, then the same tile with shallower GEMM
        pipelines, deepest first; then, for a GEMM2 k-tile past 128, the same
        with 128-deep GEMM2 k-tiles, deepest first (a tile whose LDS is
        GEMM2's at its shallowest pipeline). The pipeline's depth and the
        k-tile only set how much of K is in flight, not the order K is summed
        in, so every entry computes the same bits."""
        if self._ladder is None:
            t = self.tile

            def rungs(tile, nb2_top):
                nb = int(tile["num_buffers"])
                ab = sorted(
                    ((a, b) for a in range(nb, 1, -1) for b in range(nb2_top, 1, -1)),
                    key=lambda ab: (-(ab[0] + ab[1]), -ab[0]),
                )
                return [dict(tile, num_buffers=a, num_buffers2=b) for a, b in ab]

            from ..s1f_ctl import iod_placement_reason

            nb2 = int(t["num_buffers2"])
            ladder = [t] + rungs(t, nb2)[1:]
            k2 = int(t["tile_k2"])
            # A placed W2 is read only by the GEMM2 tile its layout serves.
            if k2 > 128 and k2 % 128 == 0 and iod_placement_reason() is None:
                ladder += rungs(dict(t, tile_k2=128), nb2 * k2 // 128)
            self._ladder = ladder
        return self._ladder

    def pipeline_tile(self) -> dict:
        """The tile this kernel is built with now (see ``_line_up``)."""
        return self._pipeline_ladder()[self._rung]

    def _activation(self):
        """(the builder's stage-1 epilogue code: 1 silu, 2 swiglu, 3 SiTUv2;
        the swiglu limit)."""
        from aiter import ActivationType

        comp = self.config.recipe.compute
        swiglu = comp.activation == ActivationType.Swiglu
        stage1_act = (
            3 if comp.activation == ActivationType.Situv2 else (2 if swiglu else 1)
        )
        sl = (
            float(comp.swiglu_limit)
            if comp.swiglu_limit
            else (7.0 if swiglu else float("inf"))
        )
        return stage1_act, sl

    def _line_up(
        self,
        stage1_act,
        args,
        placed=(0, 1, 0, 1),
        shared=(),
        routed_scale=1.0,
        external_add=False,
        route=(),
        norm=(),
    ):
        """Every rank compiles its own kernel (the rank is baked in), seconds
        apart: line the ranks up before the first launch, so its waits do not
        start long before a peer's kernel does. Once per kernel, at its first
        forward or its warmup -- a point every rank reaches together. A
        launcher for another placement compiles at its own first launch.

        The CU's LDS (GEMM arena plus control words, 2 CTAs a CU or 4) is checked when
        the kernel is traced, here. The control words grow with the experts a
        rank holds (EPR_PAD: Kimi-K3 at EP4 holds 226, padded to 256) and the
        deepest tiles are sized to just fit a rank with fewer, so a kernel
        that does not fit takes the next, shallower entry of
        ``_pipeline_ladder``. Every rank has the same geometry, so every rank
        takes the same rung. Raises the LDS error when the last one does not
        fit either. Returns the launcher that compiled."""
        if self._lined_up:
            # A later layer may use another placement or shared tile on
            # this rank alone. Compile it locally, without a second barrier.
            return self._launcher(
                stage1_act,
                placed,
                shared,
                args,
                routed_scale,
                external_add,
                route,
                norm,
            )

        ladder = self._pipeline_ladder()
        while True:
            try:
                launch = self._launcher(
                    stage1_act,
                    placed,
                    shared,
                    args,
                    routed_scale,
                    external_add,
                    route,
                    norm,
                )
                break
            except ValueError as err:
                if "do not fit one CU" not in str(err) or self._rung + 1 >= len(ladder):
                    raise
                t, nxt = ladder[self._rung], ladder[self._rung + 1]
                warnings.warn(
                    f"megakernel {self.layout} (tile_m={t['tile_m']}, "
                    f"{self.config.experts_per_rank} experts a rank): GEMM "
                    f"pipelines {t['num_buffers']}/{t['num_buffers2']} do not "
                    f"fit the CU's LDS; trying "
                    f"{nxt['num_buffers']}/{nxt['num_buffers2']}",
                    stacklevel=2,
                )
                self._rung += 1
        self.res.arena._communicator.barrier()
        self._lined_up = True
        return launch

    def warmup(
        self,
        recv_token_bound=None,
        *,
        weights=None,
        shared_experts=None,
        shared_add=False,
        routed_scale=1.0,
        route=(),
        norm=(),
    ) -> None:
        """Compile the requested layer variant and line the ranks up for
        its first launch, before any graph capture: a forward that reaches
        this kernel first inside a capture would do both there. Every rank
        warms the same bounds. Nothing is launched: the arguments stand in."""
        import flydsl.compiler as flyc
        import flydsl.expr as fx
        import torch

        if torch.cuda.is_current_stream_capturing():
            return
        stage1_act, sl = self._activation()
        placed = (0, 1, 0, 1)
        if weights is not None:
            from aiter.ops.flydsl.grouped_moe_gfx1250 import _grouped_weight_uint8

            w1, w2, w1_scale, w2_scale = weights
            _, placed = self._placement(
                _grouped_weight_uint8(w1), w1_scale, _grouped_weight_uint8(w2), w2_scale
            )
        tokens = int(shared_experts.x.shape[0]) if shared_experts is not None else 0
        shared = self._shared_spec(shared_experts, tokens)
        if shared and shared_add:
            raise ValueError("shared_add and shared_experts are mutually exclusive")
        key = (
            stage1_act,
            placed,
            shared,
            self._rung,
            float(routed_scale),
            shared_add,
            route,
            norm,
        )
        if key in self._launches:
            return
        self._ensure_stream_workspace()
        if route:
            self._router_scratch()
        buf = self.ctl.data_ptr()

        def ptr(addr):
            return flyc.from_c_void_p(fx.Uint8, int(addr), assumed_align=16)

        # forward()'s arguments, in its order.
        args = (
            ptr(self.a2.data_ptr()),
            ptr(buf),
            ptr(buf),
            ptr(buf),
            ptr(buf),
            ptr(self.a2_scale.data_ptr()),
            ptr(buf),
            ptr(buf),
            ptr(buf),
            ptr(buf),
            ptr(buf),
            self.res.arena.handle,
            buf,
            buf,
            buf,
            buf,
            buf,
            0,
            self.rows,
            self.route.data_ptr() if self.layout == "compact" else 0,
            sl,
            1.0,
            1.0,
            *(ptr(buf) for _ in range(9)),
            *(buf for _ in range(7)),
            fx.Stream(torch.cuda.current_stream()),
        )
        try:
            self._line_up(
                stage1_act,
                args,
                placed,
                shared,
                routed_scale,
                shared_add,
                route,
                norm,
            )
        except ValueError as err:
            if self._lined_up or shared or "do not fit one CU" not in str(err):
                raise
            # No pipeline depth fits: every rank got here alike, so every rank
            # runs this kernel's steps on the staged path.
            self.enabled = False
            warnings.warn(
                f"megakernel {self.layout} (tile_m={self.tile['tile_m']}) is off, "
                f"its steps run the staged path: {err}",
                stacklevel=2,
            )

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
        recv_token_bound=None,
        situ=(DEFAULT_SITUV2_BETA, DEFAULT_SITUV2_LINEAR_BETA),
        shared_experts=None,
        shared_add=None,
        routed_scale=1.0,
        router=None,
        next_norm=None,
    ):
        """``shared_experts``: a SharedExperts over this step's hidden_states
        (its prepared FP8 input), which the kernel runs and adds to the
        output with the staged combine's rounding (megakernel.shared).
        ``routed_scale`` multiplies the routed sum in the reduce (a
        compile-time constant of the kernel).
        ``router``: ``(weight, bias or None, renorm, row count or None)``; the
        kernel then routes hidden_states itself and writes topk_weights /
        topk_ids.
        ``next_norm``: ``(weight, epsilon, gemma, mxfp8, residual, residual_out)``;
        the reduce then adds the residual and returns the sum's RMSNorm, with
        mxfp8 as mxfp8_rows."""
        import flydsl.compiler as flyc
        import flydsl.expr as fx
        import torch

        from aiter.ops.flydsl.grouped_moe_gfx1250 import _grouped_weight_uint8

        from ...tensor_shim import _run_compiled

        stage1_act, sl = self._activation()
        tokens = int(hidden_states.shape[0])
        arena = self.res.arena
        out = self.res.combine_output

        def ptr(addr):
            # Every buffer here is at least 16 B aligned (torch, arena regions,
            # and the e8m0 plane one 3584 B payload into the wire row).
            return flyc.from_c_void_p(fx.Uint8, int(addr), assumed_align=16)

        disp = arena.local_ptr(self.regions[0]) + self.first_row * self.row
        if self.layout == "compact":
            self._ensure_stream_workspace()
            # The GEMMs see the rows this step's bound can fill; senders and
            # receiver drop anything past it alike.
            rows = min(
                compact_caps(
                    self.config, self._bound(recv_token_bound), self.tile["tile_m"]
                ),
                self.rows,
            )
            route = self.route.data_ptr()
        else:
            rows, route = self.rows, 0
        spec, rt_ptrs = (), [0, 0, 0]
        if router is not None:
            weight, bias, renorm, count = router
            spec = (bool(renorm), bias is not None, count is not None)
            route = self._router_scratch().data_ptr()
            rt_ptrs = [0 if t is None else t.data_ptr() for t in (weight, bias, count)]
        norm, norm_ptrs, normed = (), [0, 0, 0, 0], None
        if next_norm is not None:
            weight, eps, gemma, mxfp8, *residuals = next_norm
            norm = (float(eps), bool(gemma), bool(mxfp8))
            norm_ptrs = [*(t.data_ptr() for t in (weight, *residuals)), 0]
            if mxfp8:
                normed = mxfp8_rows(hidden_states)
                out, norm_ptrs[3] = normed[0], normed[1].data_ptr()
        w1_u8 = _grouped_weight_uint8(w1)
        w2_u8 = _grouped_weight_uint8(w2)
        (tab1, tab2), placed = self._placement(w1_u8, w1_scale, w2_u8, w2_scale)
        shared = self._shared_spec(shared_experts, tokens)
        if shared_experts is None:
            sh_ptrs = [self.ctl.data_ptr()] * 9
            if shared_add is not None:
                if (
                    shared_add.dtype != torch.bfloat16
                    or shared_add.device != hidden_states.device
                    or shared_add.dim() != 2
                    or shared_add.shape[0] < tokens
                    or shared_add.shape[1] != self.config.hidden_dim
                    or not shared_add.is_contiguous()
                    or shared_add.data_ptr() % 16
                ):
                    raise ValueError(
                        "shared_add must be contiguous, 16-byte aligned bf16 "
                        f"[>={tokens}, {self.config.hidden_dim}] on the input device"
                    )
                if tokens:
                    sh_ptrs[-1] = shared_add.data_ptr()
        else:
            se = shared_experts
            sh_ptrs = [
                t.data_ptr()
                for t in (
                    se.x,
                    se.x_scale,
                    se.w1,
                    se.w1_scale,
                    se.w2,
                    se.w2_scale,
                    se.a2,
                    se.a2_scale,
                    se.output,
                )
            ]
        args = (
            ptr(self.a2.data_ptr()),
            ptr(disp),
            ptr(disp + self.config.hidden_dim // 2),
            ptr(w1_u8.data_ptr()),
            ptr(w1_scale.data_ptr()),
            ptr(self.a2_scale.data_ptr()),
            ptr(w2_u8.data_ptr()),
            ptr(w2_scale.data_ptr()),
            ptr(arena.local_ptr(self.regions[1]) + self.first_row * 8),
            ptr((self.ctl if tab1 is None else tab1).data_ptr()),
            ptr((self.ctl if tab2 is None else tab2).data_ptr()),
            arena.handle,
            hidden_states.data_ptr(),
            topk_ids.data_ptr(),
            topk_weights.data_ptr(),
            out.data_ptr(),
            self.ctl.data_ptr(),
            tokens,
            rows,
            route,
            sl,
            float(situ[0]),
            float(situ[1]),
            *(ptr(p) for p in sh_ptrs),
            *rt_ptrs,
            *norm_ptrs,
            fx.Stream(torch.cuda.current_stream()),
        )
        launch = self._line_up(
            stage1_act,
            args,
            placed,
            shared,
            routed_scale,
            shared_add is not None,
            spec,
            norm,
        )
        _run_compiled(launch, *args)
        return self.res.output(tokens) if normed is None else normed

    def errors(self) -> int:
        """Routes dropped for a full expert slot since construction."""
        return int(self.ctl[CTL_ERR].item())

    def fails(self) -> list:
        """AITER_DMK_NOTRAP: timed-out waits per site (X1, send gate, source
        flags, plan gate, g1_ready, combine flags, reduce gate, rows gate)."""
        return self.ctl[CTL_FAIL : CTL_FAIL + 8].tolist()


class SlotsMega(MegaKernel):
    """The slots megakernel: fixed per-expert slots, for small steps.
    ``variant``: a row of slots_variants(config), ``ctl`` its arena control
    region; the instance's first row by default."""

    def __init__(
        self, config, res, device, variant=None, ctl=None, *, slots_workspace=None
    ):
        super().__init__(
            config,
            res,
            device,
            layout="slots",
            variant=variant,
            ctl=ctl,
            slots_workspace=slots_workspace,
        )


class CompactMega(MegaKernel):
    """One compact megakernel: ``variant`` is a row of compact_variants(config),
    ``ctl`` its arena control region."""

    def __init__(self, config, res, device, variant, ctl):
        super().__init__(
            config, res, device, layout="compact", variant=variant, ctl=ctl
        )


class CompactMegaSet:
    """One CompactMega per row of COMPACT_TILES, each over its own
    receive bounds (compact_variants) with its own control region; a step runs
    the one its bound falls in. They share the staged path's rows, rowmap and
    comb_inp the way compact and the staged path do: a rank writes a peer's
    copy only after a message from that peer's current launch.
    Attributes not defined here are those of the kernel for the largest steps."""

    def __init__(self, config, res, device):
        self.variants = [
            CompactMega(config, res, device, v, compact_ctl_region(i))
            for i, v in enumerate(compact_variants(config))
        ]

    @property
    def enabled(self) -> bool:
        return all(v.enabled for v in self.variants)

    @enabled.setter
    def enabled(self, on: bool) -> None:
        for v in self.variants:
            v.enabled = on

    def for_bound(self, recv_token_bound):
        """The kernel that runs a step with this receive bound, or None."""
        for v in self.variants:
            if v.serves(recv_token_bound):
                return v
        return None

    def serves(self, recv_token_bound) -> bool:
        return self.for_bound(recv_token_bound) is not None

    def warmup(self, recv_token_bound=None, **variant) -> None:
        mk = self.for_bound(recv_token_bound)
        if mk is not None:
            mk.warmup(recv_token_bound, **variant)

    def forward(self, hidden_states, topk_weights, topk_ids, **kw):
        mk = self.for_bound(kw.get("recv_token_bound"))
        return mk.forward(hidden_states, topk_weights, topk_ids, **kw)

    def errors(self) -> int:
        return sum(v.errors() for v in self.variants)

    def fails(self) -> list:
        return [sum(site) for site in zip(*(v.fails() for v in self.variants))]

    def __getattr__(self, name):
        if name == "variants":
            raise AttributeError(name)
        return getattr(self.variants[-1], name)


class SlotsMegaSet(CompactMegaSet):
    """One SlotsMega per row of slots_variants, each over its own receive
    bounds with its own control region; a step runs the one its bound falls
    in. They share the slots, rowmap and comb_inp, so a rank writes a peer's
    copy only after a message from that peer's current launch, as compact's
    kernels do. Kernels that reduce on arrival have slots and a rowmap each
    (slots_arrival_layout)."""

    def __init__(self, config, res, device):
        import torch

        # M3.1 decode splits the same slots capacity across up to four
        # kernels. Only one runs per step on this arena. Its local GEMM1
        # rewrites the active rows before GEMM2 reads them via g1_ready.
        # Share only this scratch, keeping every control block independent.
        self.variants = []
        workspace = None
        variants = slots_variants(config)
        if variants[0][2].get("m31_decode"):
            arrival = slots_arrival_layout(config)
            cap = max(c for c, _ in arrival) if arrival else slots_cap(config)
            rows, inter = config.experts_per_rank * cap, config.geometry.inter_dim
            workspace = tuple(
                torch.empty(shape, dtype=torch.uint8, device=device)
                for shape in ((rows, inter // 2), (rows * (inter // 32),))
            )
        for i, v in enumerate(variants):
            mk = SlotsMega(
                config, res, device, v, slots_ctl_region(i), slots_workspace=workspace
            )
            self.variants.append(mk)
