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
#: smaller M tiles use 1x4). The CSV row's tile_n / tile_k / num_buffers only
#: tune the unfused GEMM1, so the stage-1 kernel keeps its own; only the row's
#: tile_m has to match.
_S1F_TILE_N, _S1F_TILE_K = 256, 256
#: Stage-1 variants by GEMM1 tile_m: (pipeline buffers, CTAs per CU).
#:
#: * 16 rows (decode): its own flag tile. Even 3 buffers take 112,384 B, so
#:   three CTAs do not fit a CU; 4 buffers edge out 3 at tpr 8 / 64.
#: * 32 rows (EP2 tpr 256 / 512): its own flag tile too, with the 16-row
#:   layout; the tuned GEMM1 picks tile 32 there.
#: * 64 rows: ~230 VGPRs, 133,632 B of arena, two CTAs per CU.
#: * 96 rows: between the 64 and 128 variants, two CTAs per CU; its flag
#:   tiles are 32 rows (``s1f_flag_m``).
#: * 128 rows: twice the accumulators (398 VGPRs, no spills) in 162,816 B.
#:   Two still fit: 2 x 163,840 B is exactly the 320 KB of LDS and two waves
#:   of 398 VGPRs a SIMD.
#: * 256 rows: ~800 VGPRs leave one wave per SIMD, so the CTA has the CU to
#:   itself; 3 buffers (221,184 B) beat 4 at tpr 1536.
#:
#: Every worker CTA has to be resident at once -- the producers hand tiles to
#: consumers inside one launch -- so a variant whose CTAs per CU exceeds what
#: VGPRs and LDS allow would hang, not just run slow.
_S1F_VARIANTS = {
    16: (4, 2),
    32: (4, 2),
    64: (3, 2),
    96: (3, 2),
    128: (3, 2),
    256: (3, 1),
}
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
#: Largest count s_wait_storecnt encodes (6 bits).
_S1F_STORECNT_MAX = 63
#: m-tiles per group in the GEMM1 work order.
_S1F_GROUP_M = 8
# (GEMM1 tile, CSV B hint, A-scale prologue) for placed-W13 decode rows
# (1..128 on tile_m=16 and 288/336/384 on tile_m=32). Other steps retain the
# default queue and GEMM order.
_DEP4_S1F_ROWS = {
    **dict.fromkeys(range(1, 33), (16, 0, 0)),
    **dict.fromkeys(range(33, 129), (16, 1, 0)),
    **dict.fromkeys((288, 336, 384), (32, 1, 0)),
}
# The S1F settings below (with S1F_BLOCK_RUNS in s1f_stage1.py and the compact
# route schedule in config.py) come from DSV4.1-Flash DEP4 on MI455X, MLPerf
# Endpoints agentic c512: +2.1% gen tok/s/GPU over S1F off.
#: A step whose receive bound exceeds this runs the whole S1F=0 path (see
#: _Stage1Fusion.step_off), so the widest prefill steps keep dispatch + GEMM1.
_S1F_MAX_RECV = 4096
#: Receive caps that differ from _S1F_MAX_RECV, by (world_size, topk).
#: DSV4.1 Flash (top-6) runs stage-1 fused at every width on EP2 to EP16. At
#: 8192 tokens/rank: 886 vs 959 us/layer on EP2, 900 vs 1063 on EP4. Top-7 is
#: the same model with its shared expert fused: 1200 vs 1405 on EP2. Past
#: 4096 tokens this compiles a few more plan widths (7 instead of 4 at 8192).
#: EP8 and EP16 run fused 8-16% faster than unfused from 1024 tokens/rank up
#: to a 131072 bound (EP8 1014 vs 1207 us/layer at 8192, EP16 1174 vs 1405).
#: DSR1 EP4 with its shared expert fused (top-9) runs the 256-tile S1F past
#: 4096 as well: 798 vs 899 us/layer at 4096 tokens/rank, 384 vs 422 at 1536.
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


def s1f_max_recv(world_size: int, topk: int) -> int:
    """Widest receive bound a step can have and still run the stage-1 kernel.

    ``AITER_S1F_MAX_RECV`` overrides it for every shape; 0 removes the cap.
    """
    env = os.environ.get("AITER_S1F_MAX_RECV", "").strip()
    if env:
        cap = int(env)
        return cap if cap > 0 else 1 << 30
    return _S1F_MAX_RECV_BY_SHAPE.get((int(world_size), int(topk)), _S1F_MAX_RECV)


def s1f_packed_a_op_stores(payload_bytes: int, scale_bytes: int) -> int:
    """VMEM stores one packed-A storer op issues in make_s1f_stage1: the
    payload slabs, the e8m0 rows, then the rowmap store."""
    lanes_per_row = _WAVE_SIZE // _S1F_RUN_ROWS
    pay_iters = (int(payload_bytes) // 16) // lanes_per_row
    sc_iters = (_S1F_RUN_ROWS * (int(scale_bytes) // 16) + _WAVE_SIZE - 1) // _WAVE_SIZE
    return pay_iters + sc_iters + 1


def s1f_packed_a_fits(payload_bytes: int, scale_bytes: int) -> bool:
    """Whether a retiring storer's waits (an op's stores plus its up to 3 flag
    stores) fit s_wait_storecnt: 47 for DSV4.1 Flash (hidden 5120, fp4 wire),
    64 for DeepSeek-V4-Pro (hidden 7168), which then runs without packed A."""
    return s1f_packed_a_op_stores(payload_bytes, scale_bytes) + 3 <= _S1F_STORECNT_MAX


def _s1f_packed_a_ok(config) -> bool:
    return s1f_packed_a_fits(config.dispatch_token_nbytes, config.dispatch_scale_nbytes)


def _s1f_gemm_opts(config, tile_m: int) -> dict:
    """_S1F_GEMM_OPTS for tile_m, or none of them where packed A does not fit
    (the others pay off only with it)."""
    opts = _S1F_GEMM_OPTS.get(int(tile_m), {})
    if opts.get("a_preshuffled") and not _s1f_packed_a_ok(config):
        return {}
    return opts


def s1f_prefill_min_recv(config) -> int:
    env = os.environ.get("AITER_MEGA_S1F_PREFILL_RECV", "").strip()
    shape = (int(config.world_size), int(config.topk), int(config.hidden_dim))
    return int(env) if env else _S1F_PREFILL_MIN_RECV_BY_SHAPE.get(shape, 0)


def s1f_prefill_tile(config, recv_bound: int) -> int:
    """GEMM1 tile_m the stage-1 kernel runs for this recv bound instead of the
    CSV's, or 0. ``AITER_MEGA_S1F_PREFILL_RECV`` overrides the bound (0: off).
    Never widens a shape whose packed A does not fit."""
    if not read_s1f_mode() or not _s1f_packed_a_ok(config):
        return 0
    lo = s1f_prefill_min_recv(config)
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


#: Per-XCC GEMM1 queues (``make_s1f_stage1(xcc_queues=1)``) up to this tile_m;
#: 0 keeps them off. They cut the XCCs reading each decode m-tile's A, yet the
#: stage-1 kernel ran 5-9 us slower with them at tile_m 32-96 (EP4, DSV4.1
#: Flash and DeepSeek-R1) on unplaced weights.
_S1F_XCC_QUEUE_MAX_TILE_M = 0
#: Placed W1: per-IOD-domain GEMM1 queues from this tile_m on. At tile_m 32
#: they ran the stage-1 kernel ~7% slower than the global order on unplaced
#: weights, so smaller tiles keep the global order.
_S1F_LOC_QUEUE_MIN_TILE_M = 128
#: Placed W1 below _S1F_LOC_QUEUE_MIN_TILE_M without the fixed-stride walk
#: (``_s1f_loc_static``) takes the per-XCC queues, kept domain-aware: DSV4.1
#: Flash EP4 stage 1 at tpr 192 (tile_m 32) 83.4 vs 90.3 us and tpr 384
#: (tile_m 64) 90.1 vs 95.0 against the global order.


def _s1f_mode(name: str) -> str:
    mode = os.environ.get(name, "auto").strip() or "auto"
    if mode not in ("auto", "0", "1"):
        raise ValueError(f"{name} must be auto, 0 or 1, got {mode!r}")
    return mode


def _s1f_xcc_queues(tile_m: int, iod_loc: int = 0) -> int:
    """``AITER_MEGA_S1F_XCC_QUEUE``: auto (default), 0 or 1."""
    mode = _s1f_mode("AITER_MEGA_S1F_XCC_QUEUE")
    if mode == "auto":
        t = int(tile_m)
        if iod_loc and t < _S1F_LOC_QUEUE_MIN_TILE_M:
            return 1
        return int(t <= _S1F_XCC_QUEUE_MAX_TILE_M)
    return int(mode)


def _s1f_loc_queues(tile_m: int, xcc_queues: int) -> int:
    """``AITER_MEGA_S1F_LOC_QUEUE``: auto (default), 0 or 1. Auto keeps the
    per-XCC queues domain-aware."""
    mode = _s1f_mode("AITER_MEGA_S1F_LOC_QUEUE")
    if mode == "auto":
        return int(bool(xcc_queues) or int(tile_m) >= _S1F_LOC_QUEUE_MIN_TILE_M)
    return int(mode)


#: Placed W1: the domain queues walked with a fixed stride instead of claims
#: up to these tokens per rank (a producer bucket edge) and tile_m. EP4, LOC1,
#: stage-1 kernel: DSR1 (top-9) 87.7 -> 80.5 us at 192 tokens/rank (tile_m
#: 128), DSV4.1 Flash 86.3 -> 78.2 at 192 (32) and 98.2 -> 89.7 at 768 (96);
#: at 4096 it ran 12% slower on both, at 1536 12% slower with tile_m 256.
_S1F_LOC_STATIC_MAX_TOKENS = 1024
_S1F_LOC_STATIC_MAX_TILE_M = 128


def _s1f_loc_static(tile_m: int, tokens: int, xcc_queues: int) -> int:
    """``AITER_MEGA_S1F_LOC_STATIC``: auto (default), 0 or 1."""
    if xcc_queues:
        return 0
    mode = _s1f_mode("AITER_MEGA_S1F_LOC_STATIC")
    if mode == "auto":
        return int(
            int(tokens) <= _S1F_LOC_STATIC_MAX_TOKENS
            and int(tile_m) <= _S1F_LOC_STATIC_MAX_TILE_M
        )
    return int(mode)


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


def gemm1_requant_disabled() -> bool:
    """``AITER_FLYDSL_DISABLE_GEMM1_REQUANT``: the stage-1 kernel needs that epilogue."""
    return os.environ.get("AITER_FLYDSL_DISABLE_GEMM1_REQUANT", "0") not in (
        "",
        "0",
        "false",
        "False",
    )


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


def iod_placement_reason() -> str | None:
    """All ranks choose the same tiles, even if a local placement probe failed."""
    from aiter.ops.flydsl import mega_iod_locality

    if mega_iod_locality.mode():
        return "AITER_MOE_LOC requires tiles compatible with the MegaMoE IOD layout"
    return None


def _s1f_expected_placement(config) -> tuple:
    """The (b_placed, loc_group) ``_w1_placement`` finds for a W1 this run
    placed, for a preload that has no weights yet; (0, 1) without placement."""
    from aiter.ops.flydsl import mega_iod_locality

    if not mega_iod_locality.mode():
        return 0, 1
    layout = mega_iod_locality.w13_tile(
        2 * config.geometry.inter_dim, config.hidden_dim
    )
    ratio = mega_iod_locality.placed_ratio(layout, _S1F_TILE_N, _S1F_TILE_K)
    return (ratio, mega_iod_locality.W13_GROUP) if ratio else (0, 1)


def blocking_reasons(config) -> list:
    """Why this compact config cannot build the stage-1 kernel.

    Empty means it can. The env switch is the caller's to check: this is the
    shape gate only, shared by the arena (so ``required_vmm_bytes`` matches
    what the instance allocates) and by ``_Stage1Fusion.arm``.
    """
    reasons = []
    iod = iod_placement_reason()
    if iod and not _s1f_expected_placement(config)[0]:
        reasons.append(iod)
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
    }
    if not tiles:
        reasons.append(f"no stage-1 variant for model_dim {model_dim} on {cu} CUs")
    return reasons


def allocates_flags(config) -> bool:
    """Whether the arena for ``config`` carries the stage-1 flag region."""
    if not config.stage1_fused or not read_s1f_mode():
        return False
    return not blocking_reasons(config)


def _s1f_layout_groups(mask, world_size, gather=None):
    """Agree before the first eager collective. Never infer EP from WORLD."""
    from aiter.ops.flydsl.iod_locality import GROUP

    if world_size > 1:
        if gather is None:
            return (0, GROUP, -GROUP)
        masks = gather(mask)
        if len(masks) != world_size or any(m not in (0, 1, 2, 3) for m in masks):
            raise ValueError("Invalid S1F layout masks for this EP group")
        for peer in masks:
            mask |= peer
    return (0,) + ((GROUP,) if mask & 1 else ()) + ((-GROUP,) if mask & 2 else ())


def _live_s1f_groups(config, comm, weight, n, k, loc):
    from aiter.ops.flydsl.iod_locality import live_layout_mask

    world = config.geometry.world_size
    mask = live_layout_mask(weight.device, config.experts_per_rank, n, k)
    mask |= 1 if loc > 0 else 2 if loc < 0 else 0
    group = getattr(comm, "_aiter_ep_cpu_group", None)

    def gather(value):
        import torch.distributed as dist

        values = [None] * world
        dist.all_gather_object(values, value, group=group)
        return values

    groups = _s1f_layout_groups(mask, world, gather if group is not None else None)
    _log.info(
        "[S1F] W13 rank=%s E=%s N=%s K=%s local_mask=%d groups=%s ep_group=%s",
        config.geometry.rank,
        config.experts_per_rank,
        n,
        k,
        mask,
        groups,
        group is not None,
    )
    return groups


class _Stage1Fusion:
    """The stage-1 kernel's buffers and the GEMM1 stand-in, on one dispatch."""

    def __init__(self, dispatch):
        self.d = dispatch
        self.dep4_profile = False
        self.enabled = False
        self._warned = False
        self.other_ok = False
        self.cu = 0
        self.tiles: set[int] = set()
        self.tile_cap = 0
        # (align_m, quant_wmma_rep, tdm_b_th, tdm_as_in_prologue) of every step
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
        self.layout_groups = None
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
        reasons = []
        if int(align_m) not in _S1F_VARIANTS:
            reasons.append(f"step tile_m {align_m} not in {sorted(_S1F_VARIANTS)}")
        elif int(align_m) not in self.tiles:
            reasons.append(
                f"stage-1 tile {align_m} does not fit model_dim "
                f"{self.d.config.hidden_dim} on {self.cu} CUs"
            )
        elif int(align_m) > 128 and self.d.config.world_size > 8:
            # tile_info of more than 8 sources keeps a tile's rows in 8 bits,
            # which holds an m-tile of two flag tiles (128 rows) and no more.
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
        return reasons

    def _recv_too_big(self) -> bool:
        # The receive bound is identical on every rank.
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
        if gemm1_requant_disabled():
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

    def _dep4_phase2(self):
        return self.dep4_profile and os.environ.get("AITER_DEP4_PHASE2", "1") == "1"

    def _dep4_row(self, tokens):
        """The same tile and TDM hints partition warm-up and decode."""
        config = self.d.config
        shape = (config.topk, config.experts_per_rank)
        if shape == (6, 96):
            return _DEP4_S1F_ROWS.get(tokens)
        if shape == (3, 32) and 0 < tokens <= 512:
            return (16 if tokens <= 128 else 32, 1, 0)
        return None

    def _launcher(
        self,
        *,
        tile_m,
        tokens,
        group_m,
        stage1_act,
        quant_wmma_rep,
        tdm_b_th,
        tdm_as_in_prologue=0,
        iod_loc=0,
        placed=(0, 1),
        shared_up=(),
        warm_decode=None,
    ):
        from .s1f_stage1 import make_s1f_stage1, s1f_domain_queues_fit

        producers, block_runs = self._variant(tokens)
        # The domain queues hand each IOD domain half the n-tiles; with an odd
        # count a placed W1 is still read placed, in the global order.
        # They follow the grouped layout's domain order (iod_locality); the
        # megakernels' layout keeps the global order.
        if iod_loc:
            # The sign distinguishes grouped table and formula readers. It is
            # not a tile ratio as it would be in the MegaMoE layout.
            placed = (2 if iod_loc < 0 else 1, abs(iod_loc))
        config = self.d.config
        inter = config.geometry.inter_dim
        loc_q = abs(iod_loc) if s1f_domain_queues_fit(inter, _S1F_TILE_N) else 0
        xcc_queues = _s1f_xcc_queues(tile_m)
        loc_static = _s1f_loc_static(tile_m, tokens, xcc_queues) if loc_q else 0
        if loc_q and not loc_static:
            xcc_queues = _s1f_xcc_queues(tile_m, loc_q)
        loc_queues = (
            int(loc_static or _s1f_loc_queues(tile_m, xcc_queues)) if loc_q else 0
        )
        phase2 = self._dep4_phase2()
        if (
            phase2
            and loc_q
            and loc_queues
            and not shared_up
            and self._dep4_row(tokens) == (tile_m, tdm_b_th, tdm_as_in_prologue)
            and stage1_act == 1
            and quant_wmma_rep == tile_m // 16
            and self.cu == 256
            and config.world_size == 4
            and config.hidden_dim == 5120
            and inter == 2304
            and getattr(config, "dispatch_wire", None) == "fp4"
            and _s1f_mode("AITER_MEGA_S1F_XCC_QUEUE") == "auto"
            and "AITER_TDM_B_TH" not in os.environ
            and not os.environ.get("AITER_MEGA_S1F_WARPS", "").strip()
        ):
            if warm_decode is None:
                from aiter.ops.flydsl import dep4

                warm_decode = dep4.active()
            if warm_decode:
                xcc_queues, group_m, block_runs, loc_static = 0, 16, 2, 0
                tdm_b_th, tdm_as_in_prologue = 1, 0
        key = (
            tile_m,
            producers,
            group_m,
            stage1_act,
            quant_wmma_rep,
            block_runs,
            tdm_b_th,
            tdm_as_in_prologue,
            iod_loc,
            placed,
            shared_up,
            xcc_queues,
            loc_queues,
            loc_static,
            phase2,
        )
        launch = self.launches.get(key)
        if launch is None:
            d = self.d
            num_buffers, ctas_per_cu = _S1F_VARIANTS[tile_m]
            m_warp, n_warp = _s1f_warps(config, tile_m)
            limit, oai = (
                config.recipe.compute.shared_gate_up() if shared_up else (0.0, False)
            )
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
                block_runs=block_runs,
                ticket_span=self.ticket_span,
                ctas_per_cu=ctas_per_cu,
                tdm_b_th=tdm_b_th,
                m_warp=m_warp,
                n_warp=n_warp,
                tdm_as_in_prologue=tdm_as_in_prologue,
                grouped_layout=bool(iod_loc),
                b_placed=placed[0],
                loc_group=placed[1],
                xcc_queues=xcc_queues,
                loc_queues=loc_queues,
                loc_static=loc_static,
                shared_up=shared_up,
                shared_swiglu_limit=limit,
                shared_swiglu_oai=oai,
                dep4_wait=phase2,
                **_s1f_gemm_opts(config, tile_m),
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

    def _variant_tokens(self):
        """One token count per distinct launch, in the same order for startup
        and the first collective: the producer variant and, for a placed W1,
        the fixed-stride walk's token bound and any DEP4 decode override."""
        reps = {}
        phase2 = self._dep4_phase2()
        for n in range(self.d.config.max_tokens_per_rank + 1):
            row_tag = self._dep4_row(n) if phase2 else None
            key = (self._variant(n), n <= _S1F_LOC_STATIC_MAX_TOKENS, row_tag)
            reps.setdefault(key, n)
        return sorted(reps.values())

    def _w1_layouts(self, groups):
        """Grouped layouts agreed by the EP group, plus the opt-in MegaMoE one."""
        layouts = {(g, (0, 1)) for g in groups}
        layouts.add((0, _s1f_expected_placement(self.d.config)))
        return layouts

    def preload(self):
        """Compile each reachable launch locally, without touching peer memory.

        The first eager collective still runs on every rank. Keeping it separate
        prevents a local compilation failure from changing the barrier order.
        """
        act = self.d.config.recipe.compute.activation
        if (
            not self.enabled
            or not self.launch_keys
            or gemm1_requant_disabled()
            or act not in (ActivationType.Silu, ActivationType.Swiglu)
        ):
            return
        # The launcher only takes the iterators of its layout-dynamic tensors.
        # Use the actual scale view and small buffers of matching rank and dtype.
        data = torch.empty((2, 2, 16), device=self.ctl.device, dtype=torch.uint8)
        scales = self.d.recv_scales.view(torch.int32)
        groups = self.layout_groups
        if groups is None:
            # The constructor can run before weight loading. Only stock is
            # unconditional. Leave every placed variant to the first
            # collective eager call, where the EP-wide layout set is known.
            groups = (0,)

        args = (
            data,
            ptr_arg(self.d.recv_x),
            ptr_arg(data),
            scales,
            data.view(torch.int32).flatten(),
            data,
            # The placed W1's phase table (int32), else quant_scale again.
            data,
            ptr_arg(self.ctl),
            self.d.res.arena.handle,
            0,
            0,
            0,
            0,
            0,
            0,
            self.ctl.data_ptr(),
            1,
            0,
            7.0,
            fx.Stream(torch.cuda.current_stream()),
        )
        stage1_act = 2 if act == ActivationType.Swiglu else 1
        layouts = self._w1_layouts(groups)
        placed_args = (*args[:6], self.ctl, *args[7:])
        self._precompile(
            {
                (t, stage1_act, q, b, ap, layout)
                for t, q, b, ap in self.launch_keys
                for layout in layouts
            },
            lambda tile, placed: placed_args if placed else args,
        )

    def _precompile(self, keys, launch_args, shared_up=()):
        """Compile locally. Even a zero-token S1F launch advances the peer
        generation, so a rank-local cache miss must never launch or barrier."""
        from ..tensor_shim import _compile_only, _current_device, _launcher_on

        device = _current_device()
        tokens = self._variant_tokens()
        decode_modes = (False, True) if self._dep4_phase2() else (False,)
        for tile, act, q, b, ap, (loc, placed) in sorted(keys):
            args = launch_args(tile, bool(loc or placed[0]))
            spec = self._spec(args)
            for tok in tokens:
                for warm_dec in decode_modes:
                    launch = self._launcher(
                        tile_m=tile,
                        tokens=tok,
                        group_m=_S1F_GROUP_M,
                        stage1_act=act,
                        quant_wmma_rep=q,
                        tdm_b_th=b,
                        tdm_as_in_prologue=ap,
                        iod_loc=loc,
                        placed=placed,
                        shared_up=shared_up,
                        warm_decode=warm_dec,
                    )
                    # Populate the exact device cache that _run_compiled reads.
                    launch = _launcher_on(launch, device)
                    cache = vars(launch).setdefault("_cf_by_specialization", {})
                    if spec not in cache:
                        compiled = _compile_only(launch, *args)
                        if compiled is not None:
                            cache[spec] = compiled

    @staticmethod
    def _spec(args):
        # FlyDSL keeps the first unit-stride axis static even on a dynamic layout.
        return tuple(
            (a.dtype, len(strides), strides.index(1) if 1 in strides else -1)
            for a in args
            if isinstance(a, torch.Tensor)
            for strides in (a.stride(),)
        )

    @staticmethod
    def _run(launch, args) -> None:
        # Calling the @flyc.jit launcher rebuilds its cache key on every launch
        # (~110 us/layer of host time in eager prefill).
        spec = _Stage1Fusion._spec(args)
        _run_compiled(launch, *args, specialization_key=spec)

    @staticmethod
    def _w1_placement(w, w_scales, N, K):
        """Return W1's table, signed grouped backend and MegaMoE layout."""
        from aiter.ops.flydsl import iod_locality, mega_iod_locality

        backend, group = iod_locality.lookup(
            w, w_scales, int(N), int(K), _S1F_TILE_N, _S1F_TILE_K
        )
        if backend:
            table = iod_locality.phase_table(w) if backend == 2 else None
            return table, -group if backend == 2 else group, (0, 1)
        table, bp, group = mega_iod_locality.lookup(
            w, w_scales, int(N), int(K), _S1F_TILE_N, _S1F_TILE_K
        )
        return table, 0, (bp, group or 1)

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
        stage1_act=0,
        bias=None,
        swiglu_limit=7.0,
        stream=None,
        stage1_quant_out=0,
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
        shared_experts=None,
        **_unused,
    ):
        """GEMM1 launch stand-in: runs this layer's dispatch and GEMM1."""
        step = self.step
        if step is None:
            raise RuntimeError("AITER_MEGA_S1F: stage-1 hook called without a step")
        self.step = None
        align_m = int(self.d._step.align_m)
        wire_row = int(self.d.compact.wire_row)
        got = {
            "tile_m": int(tile_m),
            "out_is_f16": int(out_is_f16),
            "a_is_fp4": int(a_is_fp4),
            "bias": bias is not None,
            "stage1_quant_out": int(stage1_quant_out),
            "row_major_ascale": int(row_major_ascale),
            "a_strides": (int(a_row_stride_bytes), int(a_scale_row_stride_bytes)),
            "variant": align_m,
        }
        want = {
            "tile_m": align_m,
            "out_is_f16": 0,
            "a_is_fp4": 1,
            "bias": False,
            "stage1_quant_out": 1,
            "row_major_ascale": 1,
            "a_strides": (wire_row, wire_row),
            "variant": align_m if align_m in _S1F_VARIANTS else sorted(_S1F_VARIANTS),
        }
        config = self.d.config
        prefill = s1f_prefill_tile(config, self.d._step.recv_bound)
        if prefill == align_m and int(tile_m) <= align_m:
            # fused_moe keeps the CSV GEMM1 tile; this step widened it.
            got["tile_m"] = align_m
        elif int(tile_m) < align_m:
            # _compact_gemm_tiles also raises GEMM1 when the compact plan's LDS
            # would not fit (EP16 decode); fused_moe then still holds the tile
            # resolved before that raise. Accept exactly that case.
            from .stages.dispatch_compact import _compact_gemm_tiles

            bound = self.d._step.recv_bound
            pre = _compact_gemm_tiles(config, bound, lds_cap=False)[0]
            post = _compact_gemm_tiles(config, bound)[0]
            if int(tile_m) == pre and post == align_m:
                got["tile_m"] = align_m
        bad = {k: (got[k], want[k]) for k in want if got[k] != want[k]}
        if bad or stage1_act not in (1, 2) or quant_scale is None:
            raise RuntimeError(
                "AITER_MEGA_S1F: the stage-1 kernel embeds only its variants' "
                f"GEMM1; mismatches (got, want): {bad}, stage1_act={stage1_act}. "
                "A tile mismatch means _compact_gemm_tiles no longer resolves "
                "the tiles fused_moe does"
            )
        tokens = int(step["token_count"])
        group_m = _S1F_GROUP_M
        bufs = {**self.d._slot_bufs(step["slot"])}
        if stream is None:
            stream = torch.cuda.current_stream()
        loc_table, loc, placed = self._w1_placement(w, w_scales, N, K)
        shared_up = shared_experts.spec(1) if shared_experts is not None else ()
        shared_args = (
            tuple(map(ptr_arg, shared_experts.buffers(1))) if shared_up else ()
        )

        def launch_args(tile, is_placed):
            packed = _s1f_gemm_opts(config, tile).get("a_preshuffled", 0)
            phase = (
                self.ctl if loc_table is None else loc_table.view(torch.int32).flatten()
            )
            return (
                out,
                ptr_arg(a),
                ptr_arg(w),
                self._packed_scales() if packed else a_scales.view(torch.int32),
                w_scales.view(torch.int32),
                quant_scale.view(torch.uint8),
                phase if is_placed else quant_scale.view(torch.uint8),
                ptr_arg(m_tile_map),
                self.d.res.arena.handle,
                step["payload_ptr"],
                step["scale_ptr"],
                step["wts_ptr"],
                bufs["send_list"].data_ptr(),
                bufs["runs"].data_ptr(),
                bufs["tile_src"].data_ptr(),
                self.ctl.data_ptr(),
                int(contiguous_m),
                tokens,
                float(swiglu_limit),
                fx.Stream(stream),
                *shared_args,
            )

        if self.layout_groups is not None and loc not in self.layout_groups:
            raise RuntimeError(
                "Unplanned S1F W13 layout. Rebuild with all layers on all EP ranks."
            )

        # The first eager launch builds the launcher of every step bound that
        # can run the kernel, so a bucket first seen in a graph capture does
        # not JIT-compile there. A failed probe can change the layout on one
        # rank between layers. Track readiness by the shared step keys, not by
        # the layout: warm every layout before any rank enters the kernel's
        # bounded spin.
        b_th = int(self.d._step.g1_tdm_b_th)
        asp = int(self.d._step.g1_tdm_as_in_prologue)
        keys = {(t, int(stage1_act), q, b, ap) for t, q, b, ap in self.launch_keys}
        keys.add((align_m, int(stage1_act), int(quant_wmma_rep), b_th, asp))
        # Shared projections and the DEP4 wait policy specialize the launcher.
        # Both decode modes are warmed together. Never key on rank-local M.
        mode = (shared_up, self._dep4_phase2())
        missing = {key for key in keys if (key, mode) not in self.precompiled}
        if missing and not torch.cuda.is_current_stream_capturing():
            # Setup can precede weight loading. Resolve once, after all layers
            # have been placed, on first eager use (never during capture).
            if self.layout_groups is None:
                self.layout_groups = _live_s1f_groups(
                    config, self.d.res.arena._communicator, w, N, K, loc
                )
            layouts = self._w1_layouts(self.layout_groups)
            layouts.add((loc, placed))
            self._precompile(
                {(*key, layout) for key in missing for layout in layouts},
                launch_args,
                shared_up,
            )
            self.d.res.arena._communicator.barrier()
            self.precompiled.update((key, mode) for key in missing)
        launch = self._launcher(
            tile_m=align_m,
            tokens=tokens,
            group_m=group_m,
            stage1_act=int(stage1_act),
            quant_wmma_rep=int(quant_wmma_rep),
            tdm_b_th=b_th,
            iod_loc=loc,
            placed=placed,
            tdm_as_in_prologue=asp,
            shared_up=shared_up,
        )
        self._run(launch, launch_args(align_m, bool(loc or placed[0])))
        # The compact plan owns this slot through the subsequent GEMM2.
        return bufs["tile_src"] if self.dep4_profile else None
