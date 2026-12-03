# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host side of the gfx1250 stage-1 kernel (on by default, ``AITER_MEGA_S1F=0``
turns it off).

The compact dispatch owns one ``_Stage1Fusion``. When the switch is on and the
shape fits, the compact plan emits the run table the kernel gathers from, and
GEMM1 is replaced by that kernel. Anything else keeps dispatch and GEMM1 as
separate launches.
"""

from __future__ import annotations

import logging
import math
import os

import flydsl.expr as fx
import torch

from aiter import ActivationType

from ..tensor_shim import _run_compiled, ptr_arg
from .arena import _align_up
from .config import _WAVE_SIZE

_log = logging.getLogger("aiter")

#: Workgroups the plan kernel adds for the dispatch quant, which otherwise
#: costs its own launch. The plan holds 1-7 of 256 CUs for its whole
#: cross-rank wait, so the quant rides along on idle ones.
#:
#: The kernel ends when its last block does, so the plan's measured time
#: becomes max(plan, quant) and the count has to be large enough to keep the
#: quant under it. A step at tpr 1536 streams ~28 MB, which is HBM traffic,
#: not the L2-resident kind a GEMM sees: 32 blocks pushed the plan from 22 to
#: 66-86 us, and it takes 128 to bring it back to 41-54.
#:
#: 0 keeps the standalone HIP quant, which a step also falls back to when its
#: plan was prefetched (that runs before this step's hidden states exist).
_QUANT_FUSE_BLOCKS = int(os.environ.get("AITER_MEGA_QUANT_FUSE", "128"))

# Smallest m-tile the flag region is sized for (one flag per tile/source).
_S1F_MIN_TILE_M = 16
#: The GEMM1 tile n / k every stage-1 variant embeds (M256 uses 2x2 waves;
#: smaller M tiles use 1x4).
_S1F_TILE_N, _S1F_TILE_K = 256, 256
#: Stage-1 variants by GEMM1 tile_m: (pipeline buffers, CTAs per CU).
#:
#: * 16 rows (decode): its own flag tile. Even 3 buffers take 112,384 B, so
#:   three CTAs do not fit a CU; 4 buffers edge out 3 at tpr 8 / 64.
#: * 32 rows (EP2 tpr 256 / 512): its own flag tile too, with the 16-row
#:   layout; the tuned GEMM1 picks tile 32 there.
#: * 64 rows: ~230 VGPRs, 133,632 B of arena, two CTAs per CU.
#: * 128 rows: twice the accumulators (398 VGPRs, no spills) in 162,816 B.
#:   Two still fit: 2 x 163,840 B is exactly the 320 KB of LDS and two waves
#:   of 398 VGPRs a SIMD.
#: * 256 rows: ~800 VGPRs leave one wave per SIMD, so the CTA has the CU to
#:   itself; 3 buffers (221,184 B) beat 4 at tpr 1536.
#:
#: Every worker CTA has to be resident at once -- the producers hand tiles to
#: consumers inside one launch -- so a variant whose CTAs per CU exceeds what
#: VGPRs and LDS allow would hang, not just run slow.
_S1F_VARIANTS = {16: (4, 2), 32: (4, 2), 64: (3, 2), 128: (3, 2), 256: (3, 1)}
#: GEMM1 LDS arena of each tile_m variant (``lay["arena"]`` in make_s1f_stage1:
#: 1x4 warps, the same for every model_dim). The producer's slot ring aliases
#: it, so a variant whose arena is smaller than the ring cannot be built.
#: Pinned EP4 prefill (tile 256) grows its arena to fit and is not bound by it.
_S1F_ARENA_BYTES = {16: 149504, 32: 159744, 64: 133632, 128: 162816, 256: 221184}
#: Producer LDS beside the slot ring: run records, summaries, control words and
#: the per-CTA counters (MB_END - ring_bytes in make_s1f_stage1).
_S1F_PRODUCER_META_BYTES = 5248
#: GEMM1 (m_warp, n_warp) per tile_m (default 1x4). 2x2 at 256 rows takes the
#: GEMM body's pinned-VGPR / wmma_2x4 prefill schedule (waves_per_eu=1, which
#: the one-CTA-per-CU 256 variant already implies). Only with packed A (see
#: _s1f_gemm_opts); without it the 256 variant keeps 1x4.
_S1F_WARPS = {256: (2, 2)}
#: The grouped-MoE prefill GEMM1 options, by tile_m. Packed A (the storers
#: write disp_out as M16 x K32 slabs) is what lets the others pay off: on
#: DSV4.1-Flash EP4 tpr 16384 the stage-1 kernel takes 606 us with all three
#: against 686 without packed A and 676 with none.
_S1F_GEMM_OPTS = {256: {"a_preshuffled": 1, "lds_soa": 1, "next_stage_prefetch": 1}}
#: The smallest recv bound whose step widens GEMM1 to the 256-row prefill tile,
#: by (world_size, topk, hidden_dim); the 256 alignment costs GEMM2 more than it
#: saves below it. DSV4.1 Flash EP4 per layer, 128 tile vs 256 prefill tile:
#: tpr 8192 894 vs 907 us, 16384 1704 vs 1646, 32768 3264 vs 3168. Other
#: hidden sizes (DeepSeek-V4-Pro: 7168) are not measured and do not widen.
_S1F_PREFILL_MIN_RECV_BY_SHAPE: dict = {(4, 6, 5120): 65536}
#: Rows per producer run; make_s1f_stage1 lays the producer out for 8.
_S1F_RUN_ROWS = 8
#: Largest count s_wait_storecnt encodes (6 bits), and so the most VMEM stores a
#: wave can have outstanding.
_S1F_STORECNT_MAX = 63
#: m-tiles per group in the GEMM1 work order.
_S1F_GROUP_M = 8
# The S1F settings below (with S1F_BLOCK_RUNS in s1f_stage1.py and the compact
# route schedule in config.py) come from DSV4.1-Flash DEP4 on MI455X, MLPerf
# Endpoints agentic c512: +2.1% gen tok/s/GPU over S1F off.
#: Automatic steps over this bound keep dispatch + GEMM1.
_S1F_MAX_RECV = 4096
#: Receive caps that differ from _S1F_MAX_RECV, by (world_size, topk).
#: DSV4.1 Flash (top-6) runs stage-1 fused at every width on EP2 to EP16. At
#: 8192 tokens/rank: 886 vs 959 us/layer on EP2, 900 vs 1063 on EP4. Top-7 is
#: the same model with its shared expert fused: 1200 vs 1405 on EP2. Past
#: 4096 tokens this compiles a few more plan widths (7 instead of 4 at 8192).
#: DSR1 EP4 with its shared expert fused (top-9) runs the 256-tile S1F past
#: 4096 as well: 798 vs 899 us/layer at 4096 tokens/rank, 384 vs 422 at 1536.
#: EP8 and EP16 run fused 8-16% faster than unfused from 1024 tokens/rank up
#: to a 131072 bound (EP8 1014 vs 1207 us/layer at 8192, EP16 1174 vs 1405).
_S1F_MAX_RECV_BY_SHAPE: dict = {
    (2, 6): 1 << 30,
    (4, 6): 1 << 30,
    (8, 6): 1 << 30,
    # EP8 top-16 (K3 decode c1024): bucket 8192 runs stage-1 fused (tile 128).
    (8, 16): 8192,
    (16, 6): 1 << 30,
    (2, 7): 1 << 30,
    (4, 7): 1 << 30,
    (4, 9): 1 << 30,
}
#: Receive caps under ``AITER_MEGA_S1F_FALLBACK=mori``, where a step past the
#: cap runs mori's dispatch and its A-preshuffled GEMM1 instead of the compact
#: S1F=0 path. The stage-1 kernel reads A at the wire's row-major pitch, which
#: at tile 256 costs GEMM1 ~36% (DSR1 EP4 tpr 8192: 554 vs 408 us), but the
#: fusion still pays at tpr 8192 (recv 32768), 1507 vs 1514 us/layer. Tpr 16384
#: (recv 65536) runs mori only with the pinned EP4 prefill off
#: (``AITER_FLYDSL_EXPLICIT_VGPR_PARTITION=0``); with it on (the default) S1F
#: beats mori there too: 2665 vs 2781 us/layer.
_S1F_MORI_MAX_RECV_BY_SHAPE: dict = {
    (4, 9): 32768,
}


def s1f_max_recv(world_size: int, topk: int) -> int:
    """Widest receive bound a step can have and still run the stage-1 kernel.

    ``AITER_S1F_MAX_RECV`` overrides it for every shape; 0 removes the cap.
    """
    env = os.environ.get("AITER_S1F_MAX_RECV", "").strip()
    if env:
        cap = int(env)
        return cap if cap > 0 else 1 << 30
    shape = (int(world_size), int(topk))
    if (
        shape in _S1F_MORI_MAX_RECV_BY_SHAPE
        and read_s1f_fallback() == "mori"
        and os.environ.get("AITER_FLYDSL_EXPLICIT_VGPR_PARTITION", "1") != "1"
    ):
        return _S1F_MORI_MAX_RECV_BY_SHAPE[shape]
    return _S1F_MAX_RECV_BY_SHAPE.get(shape, _S1F_MAX_RECV)


def s1f_packed_a_op_stores(payload_bytes: int, scale_bytes: int) -> int:
    """VMEM stores one packed-A storer op issues in make_s1f_stage1: the
    payload slabs, the e8m0 rows, then the rowmap store."""
    lanes_per_row = _WAVE_SIZE // _S1F_RUN_ROWS
    pay_iters = (int(payload_bytes) // 16) // lanes_per_row
    sc_iters = (_S1F_RUN_ROWS * (int(scale_bytes) // 16) + _WAVE_SIZE - 1) // _WAVE_SIZE
    return pay_iters + sc_iters + 1


def s1f_packed_a_fits(payload_bytes: int, scale_bytes: int) -> bool:
    """Whether packed A is supported for this wire row: one storer op must not
    issue more VMEM stores than a wave can have outstanding (the storecnt
    maximum). That is 44 for DSV4.1 Flash (hidden 5120, fp4 wire) and 61 for
    DeepSeek-V4-Pro / DSR1 (hidden 7168). A retiring storer's wait (an op's
    stores plus up to 3 flag stores) can then reach 64, which make_s1f_stage1
    caps at the 6-bit s_wait_storecnt limit; see WAIT_STEPS there. Wider rows
    run without packed A."""
    return s1f_packed_a_op_stores(payload_bytes, scale_bytes) <= _S1F_STORECNT_MAX


def s1f_producer_lds(wire_row: int) -> int:
    """LDS the stage-1 producer needs for a wire row of ``wire_row`` bytes."""
    from .compact_plan import PLAN_RUN_ROWS
    from .s1f_stage1 import S1F_SLOTS

    return S1F_SLOTS * PLAN_RUN_ROWS * int(wire_row) + _S1F_PRODUCER_META_BYTES


def s1f_ring_fits(tile_m: int, wire_row: int) -> bool:
    """Whether the producer's slot ring fits the GEMM arena of ``tile_m``.

    A wide wire row (hidden 7680 fp4 is 4096 B) overflows the smaller arenas:
    producer LDS 136320 B against 133632 B at tile 64. Such a tile is not
    offered, so a step that aligns to it keeps dispatch and GEMM1 separate.
    """
    return s1f_producer_lds(wire_row) <= _S1F_ARENA_BYTES[int(tile_m)]


def _s1f_packed_a_ok(config) -> bool:
    return s1f_packed_a_fits(config.dispatch_token_nbytes, config.dispatch_scale_nbytes)


def _s1f_gemm_opts(config, tile_m: int) -> dict:
    """_S1F_GEMM_OPTS for tile_m, or none of them where packed A does not fit
    (the others pay off only with it)."""
    opts = _S1F_GEMM_OPTS.get(int(tile_m), {})
    if opts.get("a_preshuffled") and not _s1f_packed_a_ok(config):
        return {}
    return opts


def s1f_prefill_tile(config, recv_bound: int) -> int:
    """GEMM1 tile_m the stage-1 kernel runs for this recv bound instead of the
    CSV's, or 0. ``AITER_MEGA_S1F_PREFILL_RECV`` overrides the bound (0: off).
    Never widens a shape whose packed A does not fit."""
    if not read_s1f_mode() or not _s1f_packed_a_ok(config):
        return 0
    env = os.environ.get("AITER_MEGA_S1F_PREFILL_RECV", "").strip()
    shape = (int(config.world_size), int(config.topk), int(config.hidden_dim))
    lo = int(env) if env else _S1F_PREFILL_MIN_RECV_BY_SHAPE.get(shape, 0)
    return 256 if lo > 0 and int(recv_bound) >= lo else 0


def _s1f_warps(config, tile_m: int) -> tuple:
    """GEMM1 (m_warp, n_warp); ``AITER_MEGA_S1F_WARPS=MxN`` forces one grid."""
    env = os.environ.get("AITER_MEGA_S1F_WARPS", "").strip().lower()
    if env:
        m, n = (int(v) for v in env.split("x"))
        if m * n != 4:
            raise ValueError(f"AITER_MEGA_S1F_WARPS={env!r} must be a 4-wave grid")
        return m, n
    if not _s1f_packed_a_ok(config):
        return 1, 4
    return _S1F_WARPS.get(int(tile_m), (1, 4))


def read_s1f_mode() -> bool:
    """Dispatch and GEMM1 as one persistent stage-1 kernel; on by default.

    Compact flydsl path on the fp4 wire only: a config or step that does not
    fit keeps dispatch and GEMM1 as separate launches. ``AITER_MEGA_S1F=0``
    turns it off.
    """
    mode = os.environ.get("AITER_MEGA_S1F", "1").strip() or "1"
    if mode not in ("0", "1"):
        raise ValueError(f"AITER_MEGA_S1F must be 0 or 1, got {mode!r}")
    return mode == "1"


def read_s1f_fallback() -> str:
    """Where a compact-recipe step that cannot run the stage-1 kernel goes.

    ``AITER_MEGA_S1F_FALLBACK``: ``compact`` (default) keeps the compact plan,
    its TDM dispatch and a separate GEMM1; ``mori`` sends the step through
    mori's token-major dispatch instead, built beside the compact one over the
    same arena and combine.
    """
    mode = os.environ.get("AITER_MEGA_S1F_FALLBACK", "compact").strip() or "compact"
    if mode not in ("compact", "mori"):
        raise ValueError(
            f"AITER_MEGA_S1F_FALLBACK must be compact or mori, got {mode!r}"
        )
    return mode


def s1f_prefill_config(
    *,
    hidden_dim: int,
    inter_dim: int,
    experts_per_rank: int,
    topk: int,
    world_size: int,
    recv_bound: int,
    dispatch_wire: str,
    stage1_fused: bool,
    activation,
) -> dict | None:
    """Shared plan/GEMM defaults for pinned Flash and DSR1 EP4 prefill.

    This uses host metadata only, including the unrounded receive bound. A
    manual tile or APRE selection keeps the existing CSV/env path. Buffer,
    input-layout and copy settings remain independently overridable.
    """
    if (
        not stage1_fused
        or not read_s1f_mode()
        or dispatch_wire != "fp4"
        or activation != ActivationType.Silu
        or (hidden_dim, inter_dim, experts_per_rank, topk, world_size)
        not in ((5120, 2304, 96, 6, 4), (7168, 2048, 65, 9, 4))
        or int(recv_bound) < 16384
        or os.environ.get("AITER_FLYDSL_EXPLICIT_VGPR_PARTITION", "1") != "1"
    ):
        return None
    manual = (
        "AITER_TDM_A_PRESHUFFLE",
        "AITER_GROUPED_A4W4_A_PRESHUFFLE",
        "AITER_TDM_TILE_M",
        "AITER_TDM_TILE_N",
        "AITER_TDM_TILE_K",
        "AITER_TDM_TILE_M2",
        "AITER_TDM_TILE_N2",
        "AITER_TDM_TILE_K2",
        "AITER_TDM_M_WARP",
        "AITER_TDM_N_WARP",
        "AITER_TDM_M_WARP2",
        "AITER_TDM_N_WARP2",
    )
    if any(os.environ.get(name) not in (None, "") for name in manual):
        return None
    return {
        "tile_m": 256,
        "tile_n": 256,
        "tile_k": 256,
        "m_warp": 2,
        "n_warp": 2,
        "num_buffers": 3,
        "tile_m2": 256,
        "tile_n2": 256,
        "tile_k2": 256,
        "m_warp2": 2,
        "n_warp2": 2,
        "num_buffer_stage2": 4,
        "a_preshuffle": 1,
        "cluster_m": 1,
        "cluster_n": 1,
        "cluster_m2": 1,
        "cluster_n2": 1,
        "waves_per_tensor_tdm2": (
            4 if os.environ.get("AITER_FLYDSL_NUM_WAVES_PER_TENSOR_TDM") is None else -1
        ),
        "next_stage_prefetch": 1,
        "tdm_as_in_prologue": 0,
        "tdm_b_th": 0,
        "lds_soa_load_interleave": 0,
    }


def _s1f_cu_num() -> int:
    from aiter.jit.utils.chip_info import get_cu_num

    return int(get_cu_num())


def _fallback_warn(owner, reasons) -> None:
    """Warn once per instance that this configuration keeps the default path."""
    if not reasons or getattr(owner, "_warned", False):
        return
    owner._warned = True
    # S1F is on by default, so a config that does not fit is not a warning.
    _log.info("S1F falls back to dispatch + GEMM1: %s", "; ".join(reasons))


def tile_flag_nbytes(*, compact_rows: int, world_size: int) -> int:
    from .s1f_stage1 import FLAG_STRIDE

    tiles = (int(compact_rows) + _S1F_MIN_TILE_M - 1) // _S1F_MIN_TILE_M
    assert int(world_size) * 4 <= FLAG_STRIDE
    return tiles * FLAG_STRIDE


def _wire_row(config) -> int:
    return _align_up(config.dispatch_token_nbytes + config.dispatch_scale_nbytes, 128)


def blocking_reasons(config) -> list:
    """Why this compact config cannot build the stage-1 kernel.

    Empty means it can. The env switch is the caller's to check: this is the
    shape gate only, shared by the arena (so ``required_vmm_bytes`` matches
    what the instance allocates) and by ``_Stage1Fusion.arm``.
    """
    reasons = []
    if config.dispatch_wire != "fp4":
        reasons.append(f"needs the fp4 dispatch wire, got {config.dispatch_wire}")
    if config.world_size > 16:
        reasons.append(f"world_size {config.world_size} > 16 (16-bit source mask)")
    if config.experts_per_rank > 255:
        reasons.append(f"{config.experts_per_rank} experts per rank > 255")
    if config.max_tokens_per_rank > 0xFFFF:
        reasons.append(f"max_tokens_per_rank {config.max_tokens_per_rank} > 65535")
    wire = _wire_row(config)
    if wire > 0xFFFF:
        reasons.append(f"wire row {wire} B > 65535")
    from .s1f_stage1 import _ITEM_N_BITS

    max_n_tiles = 1 << _ITEM_N_BITS
    inter = int(config.geometry.inter_dim)
    if 2 * inter > max_n_tiles * _S1F_TILE_N:
        reasons.append(f"inter_dim {inter} needs more than {max_n_tiles} n-tiles")
    from .s1f_stage1 import _SCALE_PIECE, N_XCC, S1F_PRODUCERS

    if config.dispatch_scale_nbytes % _SCALE_PIECE:
        reasons.append(
            f"e8m0 row {config.dispatch_scale_nbytes} B is not a "
            f"{_SCALE_PIECE} B multiple"
        )
    try:
        cu = _s1f_cu_num()
    except Exception as exc:  # noqa: BLE001 -- sizing may run with no GPU
        reasons.append(f"CU count unavailable ({exc})")
        return reasons
    model_dim = int(config.hidden_dim)
    tiles = {
        t
        for t, (nb, cpc) in _S1F_VARIANTS.items()
        if model_dim // _S1F_TILE_K >= nb
        and (cpc * cu) % N_XCC == 0
        and max(S1F_PRODUCERS) < cpc * cu
        and s1f_ring_fits(t, wire)
    }
    if not tiles:
        reasons.append(f"no stage-1 variant for model_dim {model_dim} on {cu} CUs")
    return reasons


def allocates_flags(config) -> bool:
    """Whether the arena for ``config`` carries the stage-1 flag region."""
    if not config.stage1_fused or not read_s1f_mode():
        return False
    return not blocking_reasons(config)


class _Stage1Fusion:
    """The stage-1 kernel's buffers and the GEMM1 stand-in, on one dispatch."""

    def __init__(self, dispatch):
        self.d = dispatch
        self.enabled = False
        self._warned = False
        self.other_ok = False
        self.cu = 0
        self.tiles: set[int] = set()
        self.tile_cap = 0
        # (align_m, quant_wmma_rep, tdm_b_th, a2_preshuffled) of every step
        # bound that runs the kernel.
        self.launch_keys: set = set()
        self.step = None
        self.wire = None
        self.send_lists = ()
        self.run_bufs = ()
        self.tile_srcs = ()
        self.ctl = None
        self.ticket_span = 0
        self.launches: dict = {}
        self.precompiled: set = set()
        self._packed_sc = None

    def arm(self) -> None:
        """Allocate the stage-1 buffers, or record why this instance cannot.

        The arena was sized by ``allocates_flags``, so a config that arms asks
        for a flag region that is already there.
        """
        self.enabled = False
        self._packed_sc = None
        if not read_s1f_mode():
            return
        config = self.d.config
        reasons = []
        if not config.stage1_fused:
            reasons.append("needs stage1_fused (the compact plan)")
        reasons += blocking_reasons(config)
        if reasons:
            _fallback_warn(self, reasons)
            return
        from .compact_plan import compact_run_buffer_dwords
        from .s1f_stage1 import N_XCC, S1F_PRODUCERS, s1f_ctl_words

        device = self.d.res.total_recv.device
        self.cu = _s1f_cu_num()
        model_dim = int(config.hidden_dim)
        self.tiles = {
            t
            for t, (nb, cpc) in _S1F_VARIANTS.items()
            if model_dim // _S1F_TILE_K >= nb
            and (cpc * self.cu) % N_XCC == 0
            and max(S1F_PRODUCERS) < cpc * self.cu
            and s1f_ring_fits(t, self.d.compact.wire_row)
        }
        rows = int(self.d.compact.cap)
        self.tile_cap = (rows + _S1F_MIN_TILE_M - 1) // _S1F_MIN_TILE_M
        slots = self.d._PLAN_SLOTS
        max_routes = int(self.d.compact.max_routes)
        self.send_lists = tuple(
            torch.zeros(max_routes, dtype=torch.int32, device=device)
            for _ in range(slots)
        )
        run_words = compact_run_buffer_dwords(
            npes=config.world_size,
            experts_per_rank=config.experts_per_rank,
            max_routes=max_routes,
            s1f=True,
        )
        self.run_bufs = tuple(
            torch.zeros(run_words, dtype=torch.int32, device=device)
            for _ in range(slots)
        )
        self.tile_srcs = tuple(
            torch.zeros(self.tile_cap, dtype=torch.int32, device=device)
            for _ in range(slots)
        )
        self.ctl = torch.zeros(
            s1f_ctl_words(npes=config.world_size, tile_cap=self.tile_cap),
            dtype=torch.int32,
            device=device,
        )
        self.ticket_span = self.cu * math.lcm(*(c for _, c in _S1F_VARIANTS.values()))
        # The producer gathers whole wire rows, so the sender quant writes
        # payload | e8m0 | pad at the compact wire pitch.
        self.wire = torch.empty(
            (config.max_tokens_per_rank, self.d.compact.wire_row),
            dtype=torch.uint8,
            device=device,
        )
        self.enabled = True

    def extra_bufs(self, slot: int) -> dict:
        if not self.enabled:
            return {}
        return {
            "send_list": self.send_lists[slot],
            "runs": self.run_bufs[slot],
            "tile_src": self.tile_srcs[slot],
        }

    def tile_reasons(self, align_m: int) -> list:
        """Why a step aligned to ``align_m`` cannot run the stage-1 kernel."""
        from .s1f_stage1 import s1f_flag_m

        reasons = []
        if int(align_m) not in _S1F_VARIANTS:
            reasons.append(f"step tile_m {align_m} not in {sorted(_S1F_VARIANTS)}")
        elif int(align_m) not in self.tiles:
            reasons.append(
                f"stage-1 tile {align_m} does not fit model_dim "
                f"{self.d.config.hidden_dim} on {self.cu} CUs or its wire row "
                f"{self.d.compact.wire_row} B in the GEMM arena"
            )
        elif int(align_m) > s1f_flag_m(align_m) and self.d.config.world_size > 8:
            # An m-tile of several flag tiles keeps its flags in one lane per
            # flag tile, up to two b128s (8 sources); tile_info's 16-bit mask
            # (npes > 8) is not joined across flag tiles.
            reasons.append(
                f"step tile_m {align_m} with {self.d.config.world_size} ranks > 8"
            )
        if int(self.d.config.experts_per_rank) > 255:
            reasons.append(f"{self.d.config.experts_per_rank} experts per rank > 255")
        return reasons

    def plan_mode(self, align_m: int) -> bool:
        """Whether the plan for ``align_m`` emits the stage-1 kernel's inputs."""
        return self.enabled and not self.tile_reasons(align_m)

    def step_reasons(self, step) -> list:
        """Why ``step`` cannot run the stage-1 kernel, bias and activation aside.

        GEMM1's tile_m is resolved with the step (``_compact_gemm_tiles``), so
        the verdict is known before the step runs, captured or not.
        """
        reasons = self.tile_reasons(step.align_m)
        if int(step.recv_bound) > self.max_recv():
            reasons.append(f"recv_bound {int(step.recv_bound)} > {self.max_recv()}")
        if int(step.g1_tile_m) != int(step.align_m):
            reasons.append(f"GEMM1 tile_m {step.g1_tile_m} != {step.align_m}")
        if int(step.a2_preshuffled) and int(step.align_m) != 256:
            reasons.append(f"APRE A2 output needs tile_m 256, got {step.align_m}")
        return reasons

    def _recv_too_big(self) -> bool:
        # The receive bound and selected alignment are identical on all ranks.
        step = getattr(self.d, "_step", None)
        return step is not None and int(step.recv_bound) > self.max_recv()

    def max_recv(self) -> int:
        config = self.d.config
        return s1f_max_recv(config.world_size, config.topk)

    def step_off(self) -> bool:
        """A step over ``max_recv()`` runs exactly the S1F=0 path.

        Not only GEMM1: its compact plan keeps the S1F=0 key and width (one
        kernel per alignment and slot, instead of one per launch width, block
        count, tok_map and fused-quant choice). Before,
        every new prefill width JIT-compiled a stage-1 plan inside the serving
        loop (first ~100 s of a c512 run: 250-470 ms prefill steps), and the
        wide stage-1 plan left the remaining prefill steps ~6% slower.
        """
        return self.enabled and self._recv_too_big()

    def eligible(self, bias1, bias2) -> bool:
        """Whether this step runs the stage-1 kernel (else: today's path)."""
        if not self.enabled:
            return False
        reasons = []
        for bias in (bias1, bias2):
            if bias is not None and bias.numel() > 0:
                reasons.append("bias is not supported")
        act = self.d.config.recipe.compute.activation
        if act not in (ActivationType.Silu, ActivationType.Swiglu):
            reasons.append(f"activation {act} is not supported")
        if os.environ.get("AITER_FLYDSL_DISABLE_GEMM1_REQUANT", "0") not in (
            "",
            "0",
            "false",
            "False",
        ):
            reasons.append("needs the fused GEMM1 requant epilogue")
        self.other_ok = not reasons
        reasons += self.step_reasons(self.d._step)
        if reasons:
            _fallback_warn(self, reasons)
            return False
        return True

    def step_will_run(self) -> bool:
        """Whether the step whose geometry is current will run the stage-1 kernel.

        Used to drop the tok_map rewrite from a plan launched ahead of the
        step. Anything unknown answers False, so the plan keeps tok_map and
        the default dispatch stays possible.
        """
        if not (self.enabled and self.other_ok):
            return False
        return not self.step_reasons(self.d._step)

    def wants_fused_quant(self, run: bool) -> bool:
        """The plan can quantize only when it is launched with the hidden states."""
        d = self.d
        return bool(
            _QUANT_FUSE_BLOCKS
            and run
            and self.wire is not None
            and not d._plan_pending
            and self.plan_mode(d._step.align_m)
            and not self.step_off()
        )

    def quantize(self, hidden, token_count: int, run: bool):
        """``(payload, scales_ptr, quant_src)`` for this step.

        ``quant_src`` is the hidden states when the plan's own quant partition
        writes the wire rows; None means the quant already ran here.
        """
        d = self.d
        if d._quant_payload is None:
            return hidden, 0, None
        from aiter.ops.quant import dynamic_per_group_scaled_quant

        config = d.config
        payload = d._quant_payload[:token_count]
        scale_rows = d._quant_scales[:token_count]
        wire = self.wire if run else None
        if self.wants_fused_quant(run):
            return (
                payload,
                wire[:token_count].data_ptr() + config.dispatch_token_nbytes,
                hidden,
            )
        if wire is not None:
            pb = config.dispatch_token_nbytes
            sb = config.dispatch_scale_nbytes
            rows = wire[:token_count]
            dynamic_per_group_scaled_quant(
                rows[:, :pb].view(payload.dtype),
                hidden,
                rows[:, pb : pb + sb].view(scale_rows.dtype),
                32,
                shuffle_scale=False,
            )
            return payload, rows.data_ptr() + pb, None
        out, scales_ptr = d._quantize(hidden, token_count)
        return out, scales_ptr, None

    def stash(self, *, slot, token_count, payload, scales_ptr, wts_ptr) -> None:
        wire = self.wire
        self.step = {
            "slot": int(slot),
            "token_count": int(token_count),
            "payload_ptr": payload.data_ptr() if wire is None else wire.data_ptr(),
            "scale_ptr": int(scales_ptr),
            "wts_ptr": int(wts_ptr),
        }

    def finish(self, ran: bool) -> None:
        if ran and self.step is not None:
            self.step = None
            raise RuntimeError(
                "AITER_MEGA_S1F: the GEMM1 launch never reached the stage-1 "
                "hook, so this layer's rows were never dispatched"
            )

    def _variant(self, tokens: int):
        from .s1f_stage1 import s1f_block_runs, s1f_producers

        return s1f_producers(tokens), s1f_block_runs(tokens)

    def _apre_buffers(self) -> int:
        """Resolve GEMM1 buffers once for its validator and launcher."""
        config = self.d.config
        step = getattr(self.d, "_step", None)
        tuned = (
            s1f_prefill_config(
                hidden_dim=config.hidden_dim,
                inter_dim=config.geometry.inter_dim,
                experts_per_rank=config.experts_per_rank,
                topk=config.topk,
                world_size=config.world_size,
                recv_bound=config.max_recv if step is None else step.recv_bound,
                dispatch_wire=config.dispatch_wire,
                stage1_fused=config.stage1_fused,
                activation=config.recipe.compute.activation,
            )
            is not None
        )
        num_buffers = int(
            os.environ.get("AITER_TDM_NUM_BUFFERS", "3" if tuned else "4")
        )
        if num_buffers not in (3, 4):
            raise ValueError("APRE S1F needs three or four input buffers")
        return num_buffers

    def _launcher(
        self,
        *,
        tile_m,
        producers,
        group_m,
        stage1_act,
        quant_wmma_rep,
        block_runs,
        tdm_b_th,
        a2_preshuffled=0,
    ):
        from .s1f_stage1 import make_s1f_stage1

        a2_preshuffled = int(bool(a2_preshuffled))
        num_buffers, ctas_per_cu = _S1F_VARIANTS[tile_m]
        config = self.d.config
        if a2_preshuffled:
            # Pinned EP4 prefill: row-major wire in, APRE A2 out, 2x2 waves.
            m_warp, n_warp = 2, 2
            num_buffers = self._apre_buffers()
            gemm_opts = {}
        else:
            m_warp, n_warp = _s1f_warps(config, tile_m)
            gemm_opts = _s1f_gemm_opts(config, tile_m)
        step = getattr(self.d, "_step", None)
        recv_bound = config.max_recv if step is None else step.recv_bound
        # The instance's dense BF16 pitch already applies the shared pin,
        # geometry and manual-override gate. Keep small steps on CN1 and
        # include the paired policy in this owner's compiled-launcher cache.
        pair_cluster_n = (
            2
            if (
                a2_preshuffled
                and num_buffers == 3
                and int(recv_bound) >= 16384
                and config.combine_slot_stride_for(0) in (10240, 14336)
            )
            else 1
        )
        key = (
            tile_m,
            producers,
            group_m,
            stage1_act,
            quant_wmma_rep,
            block_runs,
            tdm_b_th,
            a2_preshuffled,
            num_buffers,
            pair_cluster_n,
        )
        launch = self.launches.get(key)
        if launch is None:
            d, config = self.d, self.d.config
            launch = make_s1f_stage1(
                rank=config.rank,
                npes=config.world_size,
                experts_per_rank=config.experts_per_rank,
                topk=config.topk,
                payload_bytes=config.dispatch_token_nbytes,
                scale_bytes=config.dispatch_scale_nbytes,
                row_stride=d.compact.wire_row,
                compact_cap=d.compact.cap,
                max_tok_per_rank=config.max_tokens_per_rank,
                max_routes=d.compact.max_routes,
                off_out_tok=d.res.arena.offset("disp_out"),
                off_ep_rowmap=d.res.arena.offset("ep_rowmap"),
                off_tile_flag=d.res.arena.offset("tile_flag"),
                model_dim=config.hidden_dim,
                inter_dim=config.geometry.inter_dim,
                stage1_act=stage1_act,
                quant_wmma_rep=quant_wmma_rep,
                workers=ctas_per_cu * self.cu,
                producers=producers,
                group_m=group_m,
                tile_m=tile_m,
                num_buffers=num_buffers,
                m_warp=m_warp,
                n_warp=n_warp,
                block_runs=block_runs,
                ticket_span=self.ticket_span,
                ctas_per_cu=ctas_per_cu,
                pair_cluster_n=pair_cluster_n,
                tdm_b_th=tdm_b_th,
                out_preshuffled=a2_preshuffled,
                **gemm_opts,
            )
            self.launches[key] = launch
        return launch

    def _packed_scales(self) -> torch.Tensor:
        """The e8m0 rows behind the packed A in disp_out (see make_s1f_stage1)."""
        if self._packed_sc is None:
            from .types import _from_gpu_ptr

            config, geo = self.d.config, self.d.compact
            sb = int(config.dispatch_scale_nbytes)
            base = self.d.res.arena.local_ptr("disp_out")
            self._packed_sc = _from_gpu_ptr(
                base + int(geo.cap) * int(config.dispatch_token_nbytes),
                (int(geo.cap), sb),
                torch.uint8,
            ).view(torch.int32)
        return self._packed_sc

    @staticmethod
    def _run(launch, args) -> None:
        spec = tuple(
            (
                str(a.device),
                a.dtype,
                a.dim(),
                tuple(i for i, s in enumerate(a.stride()) if s == 1),
            )
            for a in args
            if isinstance(a, torch.Tensor)
        )
        _run_compiled(launch, *args, specialization_key=spec)

    def _precompile(
        self,
        launch_args,
        *,
        tile_m,
        group_m,
        stage1_act,
        quant_wmma_rep,
        tdm_b_th,
        a2_preshuffled=0,
    ):
        from .compact_plan import compact_run_buffer_dwords

        config, d = self.d.config, self.d
        dev = self.ctl.device
        runs = torch.zeros(
            compact_run_buffer_dwords(
                npes=config.world_size,
                experts_per_rank=config.experts_per_rank,
                max_routes=d.compact.max_routes,
                s1f=True,
            ),
            dtype=torch.int32,
            device=dev,
        )
        send = torch.zeros(d.compact.max_routes, dtype=torch.int32, device=dev)
        tsrc = torch.zeros(max(1, self.tile_cap), dtype=torch.int32, device=dev)
        psum = torch.zeros(
            max(1, config.experts_per_rank), dtype=torch.int32, device=dev
        )
        seen = set()
        for tok in (1, 129, 1025, 2049):
            producers, block_runs = self._variant(tok)
            launch = self._launcher(
                tile_m=tile_m,
                producers=producers,
                group_m=group_m,
                stage1_act=stage1_act,
                quant_wmma_rep=quant_wmma_rep,
                block_runs=block_runs,
                tdm_b_th=tdm_b_th,
                a2_preshuffled=a2_preshuffled,
            )
            if id(launch) not in seen:
                seen.add(id(launch))
                self._run(
                    launch,
                    launch_args(psum, send, runs, tsrc, 0, tile_m, a2_preshuffled),
                )
        torch.cuda.synchronize()
        d.res.arena._communicator.barrier()

    def gemm1(
        self,
        out,
        a,
        w,
        a_scales,
        w_scales,
        m_tile_map,
        *,
        n_experts,
        contiguous_m,
        N,
        K,
        tile_m=64,
        tile_n=256,
        tile_k=256,
        m_warp=1,
        n_warp=4,
        num_buffers=3,
        out_is_f16=0,
        a_is_fp4=0,
        a_preshuffled=0,
        stage1_act=0,
        bias=None,
        swiglu_limit=7.0,
        stream=None,
        stage1_quant_out=0,
        quant_payload_preshuffled=0,
        quant_scale=None,
        quant_wmma_rep=1,
        cluster_m=-1,
        cluster_n=-1,
        waves_per_tensor_tdm=-1,
        next_stage_prefetch=0,
        tdm_as_in_prologue=0,
        tdm_b_th=0,
        lds_soa_load_interleave=0,
        row_major_ascale=0,
        a_row_stride_bytes=0,
        a_scale_row_stride_bytes=0,
        situ_beta=1.0,
        situ_linear_beta=1.0,
        persistent_workers=0,
        rolled_drain=0,
        **_unused,
    ):
        """GEMM1 launch stand-in: runs this layer's dispatch and GEMM1."""
        # This hook consumes row-major wire; the flag selects APRE A2 output.
        a2_hook = bool(quant_payload_preshuffled)
        step = self.step
        if step is None:
            raise RuntimeError("AITER_MEGA_S1F: stage-1 hook called without a step")
        self.step = None
        align_m = int(self.d._step.align_m)
        a2_pre = int(self.d._step.a2_preshuffled)
        wire_row = int(self.d.compact.wire_row)
        got = {
            "tile": (tile_m, tile_n, tile_k),
            "out_is_f16": int(out_is_f16),
            "a_is_fp4": int(a_is_fp4),
            "bias": bias is not None,
            "stage1_quant_out": int(stage1_quant_out),
            "row_major_ascale": int(row_major_ascale),
            "a_strides": (int(a_row_stride_bytes), int(a_scale_row_stride_bytes)),
            "variant": align_m,
            # APRE A2 output, as the step resolved it for its launcher key.
            "a_preshuffled": int(a2_hook),
        }
        want = {
            "tile": (align_m, _S1F_TILE_N, _S1F_TILE_K),
            "out_is_f16": 0,
            "a_is_fp4": 1,
            "bias": False,
            "stage1_quant_out": 1,
            "row_major_ascale": 1,
            "a_strides": (wire_row, wire_row),
            "variant": align_m if align_m in _S1F_VARIANTS else sorted(_S1F_VARIANTS),
            "a_preshuffled": a2_pre,
        }
        config = self.d.config
        if a2_hook:
            apre_buffers = self._apre_buffers()
            got.update(m_warp=m_warp, n_warp=n_warp, num_buffers=num_buffers)
            want.update(
                m_warp=2,
                n_warp=2,
                num_buffers=apre_buffers,
                variant=256,
            )
        else:
            # The row-major stage-1 kernel runs its own 256x256 n/k tiles.
            got["tile"], want["tile"] = got["tile"][:1], want["tile"][:1]
            prefill = s1f_prefill_tile(config, self.d._step.recv_bound)
            if prefill == align_m and int(tile_m) <= align_m:
                # fused_moe keeps the CSV GEMM1 tile; this step widened it.
                got["tile"] = (align_m,)
        bad = {k: (got[k], want[k]) for k in want if got[k] != want[k]}
        if bad or stage1_act not in (1, 2) or quant_scale is None:
            raise RuntimeError(
                "AITER_MEGA_S1F: the stage-1 kernel embeds only its variants' "
                f"GEMM1; mismatches (got, want): {bad}, stage1_act={stage1_act}. "
                "A tile mismatch means _compact_gemm_tiles no longer resolves "
                "the tiles fused_moe does"
            )
        tokens = int(step["token_count"])
        producers, block_runs = self._variant(tokens)
        group_m = _S1F_GROUP_M
        bufs = {**self.d._slot_bufs(step["slot"])}
        if stream is None:
            stream = torch.cuda.current_stream()

        def launch_args(psum_t, send_t, runs_t, tsrc_t, n_tok, tile=align_m, a2=a2_pre):
            # The pinned APRE-A2 variant reads the wire row-major; otherwise the
            # tile's GEMM options decide whether the storers pack A.
            packed = (not a2) and _s1f_gemm_opts(config, tile).get("a_preshuffled", 0)
            return (
                out,
                ptr_arg(a),
                ptr_arg(w),
                self._packed_scales() if packed else a_scales.view(torch.int32),
                w_scales.view(torch.int32),
                quant_scale.view(torch.uint8),
                ptr_arg(psum_t),
                self.d.res.arena.handle,
                step["payload_ptr"],
                step["scale_ptr"],
                step["wts_ptr"],
                send_t.data_ptr(),
                runs_t.data_ptr(),
                tsrc_t.data_ptr(),
                self.ctl.data_ptr(),
                int(contiguous_m),
                n_tok,
                float(swiglu_limit),
                fx.Stream(stream),
            )

        # The first eager launch builds the launcher of every step bound that
        # can run the kernel, so a bucket first seen in a graph capture does
        # not JIT-compile there. The precompile launches are collective. A step
        # bound whose GEMM1 writes APRE A2 runs the pinned 2x2-wave M256 variant.
        b_th = int(self.d._step.g1_tdm_b_th)
        keys = {(t, int(stage1_act), q, b, int(a2)) for t, q, b, a2 in self.launch_keys}
        keys.add((align_m, int(stage1_act), int(quant_wmma_rep), b_th, a2_pre))
        if (
            not keys <= self.precompiled
            and not torch.cuda.is_current_stream_capturing()
        ):
            for t, act, q, b, a2 in sorted(keys - self.precompiled):
                self._precompile(
                    launch_args,
                    tile_m=t,
                    group_m=group_m,
                    stage1_act=act,
                    quant_wmma_rep=q,
                    tdm_b_th=b,
                    a2_preshuffled=a2,
                )
                self.precompiled.add((t, act, q, b, a2))
        launch = self._launcher(
            tile_m=align_m,
            producers=producers,
            group_m=group_m,
            stage1_act=int(stage1_act),
            quant_wmma_rep=int(quant_wmma_rep),
            block_runs=block_runs,
            tdm_b_th=b_th,
            a2_preshuffled=a2_pre,
        )
        self._run(
            launch,
            launch_args(
                m_tile_map, bufs["send_list"], bufs["runs"], bufs["tile_src"], tokens
            ),
        )
