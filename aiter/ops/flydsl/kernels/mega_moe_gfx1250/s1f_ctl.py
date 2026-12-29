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
from .config import _WAVE_SIZE, early_rows_limit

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
_S1F_MAX_RECV_BY_SHAPE: dict = {
    (2, 6): 1 << 30,
    (4, 6): 1 << 30,
    (8, 6): 1 << 30,
    # EP8 top-16 (K3 decode c1024): bucket 8192 runs stage-1 fused (tile 128).
    (8, 16): 8192,
    (16, 6): 1 << 30,
    (2, 7): 1 << 30,
    (4, 7): 1 << 30,
}


#: One token count per s1f_stage1._tpr_bucket: the widths _precompile builds.
_S1F_PRECOMPILE_TOKENS = (1, 129, 1025, 2049)


def s1f_block_runs_override(tokens_per_rank: int) -> int | None:
    """``AITER_S1F_BLOCK_RUNS``: runs a producer claims at a time for steps of
    at most 128 tokens a rank (the decode bucket of ``S1F_BLOCK_RUNS``, 4 by
    default), or None (unset, or a wider step). At MiniMax-M3.1-Flash decode a
    rank sends ~30-100 runs of 1-2 rows, so 4 a claim leaves 8-25 of the 64
    producers busy and each ships its runs in sequence; 1 or 2 spreads them.
    Read on every launch (part of the launcher key)."""
    env = os.environ.get("AITER_S1F_BLOCK_RUNS", "").strip()
    if not env or int(tokens_per_rank) > 128:
        return None
    runs = int(env)
    if not 1 <= runs <= 16:
        raise ValueError(f"AITER_S1F_BLOCK_RUNS must be in [1, 16], got {runs}")
    return runs


def s1f_poll_sleep(tokens_per_rank: int) -> int:
    """``AITER_S1F_POLL_SLEEP``: s_sleep units (64 clk each) between a GEMM1
    consumer's polls of its tile's source flags, past the first four, for
    steps of at most 128 tokens a rank (the decode bucket, as
    ``AITER_S1F_BLOCK_RUNS``); unset, or a wider step: ``POLL_SLEEP`` (64,
    ~1.7 us). The wait for the last source's rows is the stage's cross-rank
    critical path at decode, and a 64-unit sleep sees that flag up to one sleep
    late; the default stays for wide steps, where faster polling measured
    slower (s1f_stage1.POLL_SLEEP). Changes only when a waiting item sees its
    flags, not what it reads (bit-exact). Read on every launch (part of the
    launcher key)."""
    from .s1f_stage1 import POLL_SLEEP

    env = os.environ.get("AITER_S1F_POLL_SLEEP", "").strip()
    if not env or int(tokens_per_rank) > 128:
        return POLL_SLEEP
    sleep = int(env)
    if not 1 <= sleep <= 127:
        raise ValueError(f"AITER_S1F_POLL_SLEEP must be in [1, 127], got {sleep}")
    return sleep


def s1f_stripe(tokens_per_rank: int) -> int:
    """``M3F_B_STRIPE=1`` (off by default): deal the static GEMM1 items one per
    XCC per round, for steps of at most 128 tokens a rank. Read on every launch
    (part of the launcher key)."""
    on = os.environ.get("M3F_B_STRIPE", "0").strip() == "1"
    return int(on and int(tokens_per_rank) <= 128)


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
    """Why the stage-1 kernel and the megakernels cannot read this run's MoE
    weights, or None.

    IOD placement (``AITER_MOE_LOC``, aiter.ops.flydsl.iod_locality) re-lays
    the weights at load time in a layout only the grouped GEMM reads. The env
    decides, not whether a rank's weights were placed: a placement can fail on
    one rank only, and every rank has to take the same path.
    """
    try:
        from aiter.ops.flydsl import iod_locality
    except ImportError:
        return None
    if not iod_locality.mode():
        return None
    why = "AITER_MOE_LOC lays the MoE weights out for the grouped GEMM only"
    global _iod_warned
    if not _iod_warned:
        _iod_warned = True
        _log.warning("MegaMoE: what cannot read placed weights stays off: %s", why)
    return why


_iod_warned = False
#: aiter.ops.flydsl.iod_locality.lookup, False without that module, None
#: before the first look. Resolved once: a failed import is not cached by
#: Python, and _w1_placement runs on every stage-1 launch.
_iod_lookup_fn = None


def _iod_lookup():
    global _iod_lookup_fn
    if _iod_lookup_fn is None:
        try:
            from aiter.ops.flydsl.iod_locality import lookup
        except ImportError:
            lookup = False
        _iod_lookup_fn = lookup
    return _iod_lookup_fn


def _s1f_reads_placed() -> bool:
    """Whether the stage-1 GEMM1 reads an IOD-placed W1: its 256 x 256 n/k
    tiles serve the placed layout when the builder reads placed weights."""
    from aiter.ops.flydsl import iod_locality

    from .s1f_stage1 import BUILDER_LOC

    return bool(
        BUILDER_LOC
        and iod_locality.placed_ratio(iod_locality.W13_TILE, _S1F_TILE_N, _S1F_TILE_K)
    )


def blocking_reasons(config) -> list:
    """Why this compact config cannot build the stage-1 kernel.

    Empty means it can. The env switch is the caller's to check: this is the
    shape gate only, shared by the arena (so ``required_vmm_bytes`` matches
    what the instance allocates) and by ``_Stage1Fusion.arm``.
    """
    reasons = []
    iod = iod_placement_reason()
    if iod and not _s1f_reads_placed():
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


def ea_mode() -> str | None:
    """AITER_FLYDSL_S1F_EARLY: "1" on, "2" on with the senders as their own
    launch (``early_send``, queued before the MoE), "3" / "4" on with the plan
    and the senders in one launch, each route stored as soon as it is known
    ("4" through the TDM: the mode tested), "0" allocated but off, unset:
    absent."""
    v = os.environ.get("AITER_FLYDSL_S1F_EARLY")
    return None if v in (None, "") else v


def ea_rmax() -> int:
    """Rows a rank may send early (every rank's row buffer holds world * this)."""
    return int(os.environ.get("AITER_FLYDSL_S1F_EARLY_ROWS", "80"))


def ea_rows_check(topk: int) -> None:
    """Refuse an AITER_FLYDSL_S1F_EARLY_ROWS the one-launch early sends ("3", "4")
    cannot carry (``early_rows_limit``): the step would wait for good."""
    rmax, limit = ea_rmax(), early_rows_limit(topk)
    if ea_mode() in ("3", "4") and rmax > limit:
        raise ValueError(
            f"AITER_FLYDSL_S1F_EARLY_ROWS={rmax}: at most {limit} rows a rank can be "
            "sent early (AITER_TDM_COMPACT_PLAN_WAVES=32 doubles that of 16 waves)"
        )


#: Rows of the step's widest rank: the caller sets it before each layer from the
#: table every rank shares, ``dispatch`` takes it. None (nobody set it): no early sends.
EA_STEP_ROWS_MAX: int | None = None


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
        # (align_m, quant_wmma_rep, tdm_b_th) for each fused step bound.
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
        self.ea_now = False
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
        ea_rows_check(config.topk)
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

    def early(
        self,
        align_m: int,
        recv_bound: int,
        tokens: int | None,
        widest: int | None = None,
    ) -> bool:
        """Whether this step sends its rows before the plan (every rank must
        agree: the step's tile and recv bound are the same on all of them)."""
        d = self.d
        if ea_mode() not in ("1", "2", "3", "4") or not self.enabled or not d._ea_tabs:
            return False
        config, rmax = d.config, ea_rmax()
        ea_rows_check(config.topk)
        # recv_bound is every rank's rows; the EP4 bench passes an EP8 one.
        if (
            int(align_m) not in (32, 64)
            or int(recv_bound) > max(8, config.world_size) * rmax
        ):
            return False
        # A step with a prefilling rank is uneven: its sum can fit while one rank
        # does not. ``widest`` is that rank's rows, the same number on every rank,
        # so all of them decide alike. Unknown: no early sends.
        if widest is None or int(widest) > rmax:
            return False
        if tokens is not None and int(tokens) > rmax:
            raise RuntimeError(
                f"AITER_FLYDSL_S1F_EARLY: {tokens} local rows > {rmax} under a "
                f"recv bound of {recv_bound}: ranks could disagree on the path"
            )
        return True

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
                f"{self.d.config.hidden_dim} on {self.cu} CUs"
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

    def stash(
        self, *, slot, token_count, payload, scales_ptr, wts_ptr, ea=False
    ) -> None:
        wire = self.wire
        self.step = {
            "slot": int(slot),
            "token_count": int(token_count),
            "payload_ptr": payload.data_ptr() if wire is None else wire.data_ptr(),
            "scale_ptr": int(scales_ptr),
            "wts_ptr": int(wts_ptr),
            "ea": bool(ea),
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

        runs = s1f_block_runs_override(tokens)
        return s1f_producers(tokens), (s1f_block_runs(tokens) if runs is None else runs)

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
        placed=(0, 1),
        shared_up=(),
        shared_swiglu_limit=0.0,
        poll_sleep=None,
        stripe=0,
    ):
        from .s1f_stage1 import POLL_SLEEP, make_s1f_stage1

        poll_sleep = POLL_SLEEP if poll_sleep is None else int(poll_sleep)
        key = (
            tile_m,
            producers,
            group_m,
            stage1_act,
            quant_wmma_rep,
            block_runs,
            tdm_b_th,
            placed,
            shared_up,
            shared_swiglu_limit,
            poll_sleep,
            stripe,
            self.ea_now if int(tile_m) in (32, 64) else 0,
        )
        launch = self.launches.get(key)
        if launch is None:
            d, config = self.d, self.d.config
            num_buffers, ctas_per_cu = _S1F_VARIANTS[tile_m]
            m_warp, n_warp = _s1f_warps(config, tile_m)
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
                b_placed=placed[0],
                loc_group=placed[1],
                shared_up=shared_up,
                shared_swiglu_limit=shared_swiglu_limit,
                poll_sleep=poll_sleep,
                stripe=stripe,
                ea=(
                    (d.res.arena.offset("ea_flag"), ea_rmax(), self.ea_now)
                    if self.ea_now and int(tile_m) in (32, 64)
                    else None
                ),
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

    @staticmethod
    def _run(launch, args) -> None:
        # Calling the @flyc.jit launcher rebuilds its cache key on every launch
        # (~110 us/layer of host time in eager prefill). Its tensor arguments
        # are layout-dynamic, so only their dtype and rank pick the artifact.
        spec = tuple((a.dtype, a.dim()) for a in args if isinstance(a, torch.Tensor))
        _run_compiled(launch, *args, specialization_key=spec)

    @staticmethod
    def _w1_placement(w, w_scales, N, K):
        """W1's IOD phase table and (b_placed, loc_group); (None, (0, 1))
        when it stayed unplaced."""
        lookup = _iod_lookup()
        if not lookup:
            return None, (0, 1)
        table, bp, group = lookup(w, w_scales, int(N), int(K), _S1F_TILE_N, _S1F_TILE_K)
        return (None, (0, 1)) if table is None else (table, (bp, group or 1))

    def _precompile(
        self,
        launch_args,
        *,
        tile_m,
        group_m,
        stage1_act,
        quant_wmma_rep,
        tdm_b_th,
        placed,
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
        for tok in _S1F_PRECOMPILE_TOKENS:
            producers, block_runs = self._variant(tok)
            launch = self._launcher(
                tile_m=tile_m,
                producers=producers,
                group_m=group_m,
                stage1_act=stage1_act,
                quant_wmma_rep=quant_wmma_rep,
                block_runs=block_runs,
                tdm_b_th=tdm_b_th,
                placed=placed,
                poll_sleep=s1f_poll_sleep(tok),
                stripe=s1f_stripe(tok),
            )
            if id(launch) not in seen:
                seen.add(id(launch))
                self._run(launch, launch_args(psum, send, runs, tsrc, 0, tile_m))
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
        shared_swiglu_limit=0.0,
        **_unused,
    ):
        """GEMM1 launch stand-in: runs this layer's dispatch and GEMM1."""
        step = self.step
        if step is None:
            raise RuntimeError("AITER_MEGA_S1F: stage-1 hook called without a step")
        self.step = None
        # The stride of the row flags (0: no early sends in this step).
        self.ea_now = (128 if ea_mode() == "4" else 4) if step["ea"] else 0
        align_m = int(self.d._step.align_m)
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
        }
        # The stage-1 kernel runs its own 256x256 n/k tiles.
        got["tile"], want["tile"] = got["tile"][:1], want["tile"][:1]
        config = self.d.config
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

        loc_table, placed = self._w1_placement(w, w_scales, N, K)

        def launch_args(psum_t, send_t, runs_t, tsrc_t, n_tok, tile=align_m):
            packed = _s1f_gemm_opts(config, tile).get("a_preshuffled", 0)
            ea = self.ea_now and int(tile) in (32, 64)
            return (
                out,
                ptr_arg(self.d._ea_x if ea else a),
                ptr_arg(w),
                (
                    self.d._ea_sc
                    if ea
                    else self._packed_scales() if packed else a_scales.view(torch.int32)
                ),
                w_scales.view(torch.int32),
                quant_scale.view(torch.uint8),
                ptr_arg(psum_t),
                ptr_arg(self.ctl if loc_table is None else loc_table),
                self.d.res.arena.handle,
                step["payload_ptr"],
                step["scale_ptr"],
                step["wts_ptr"],
                (self.d._ea_tabs[step["slot"]] if ea else send_t).data_ptr(),
                runs_t.data_ptr(),
                tsrc_t.data_ptr(),
                self.ctl.data_ptr(),
                int(contiguous_m),
                n_tok,
                float(swiglu_limit),
                *(
                    ptr_arg(t)
                    for t in (
                        shared_experts.buffers(1)
                        if shared_experts is not None
                        else (out,) * 6
                    )
                ),
                fx.Stream(stream),
            )

        # The first eager launch builds the launcher of every step bound that
        # can run the kernel, so a bucket first seen in a graph capture does
        # not JIT-compile there. The precompile launches are collective.
        b_th = int(self.d._step.g1_tdm_b_th)
        # The per-launch settings are launcher keys too, so a changed one
        # precompiles here, not inside a graph capture. Every token width's are in
        # the key, not this rank's own: _precompile builds all widths and ends in
        # a group barrier, so every rank must miss the same keys.
        poll = s1f_poll_sleep(tokens)
        strp = s1f_stripe(tokens)
        act = int(stage1_act)
        knobs = tuple(
            (s1f_block_runs_override(t), s1f_poll_sleep(t), s1f_stripe(t))
            for t in _S1F_PRECOMPILE_TOKENS
        )
        keys = {
            (t, act, q, b, placed, knobs, self.ea_now) for t, q, b in self.launch_keys
        }
        keys.add((align_m, act, int(quant_wmma_rep), b_th, placed, knobs, self.ea_now))
        if not keys <= self.precompiled and (
            not torch.cuda.is_current_stream_capturing()
        ):
            for key in sorted(keys - self.precompiled, key=repr):
                t, _, q, b, pl = key[:5]
                self.precompiled.add(key)
                self._precompile(
                    launch_args,
                    tile_m=t,
                    group_m=group_m,
                    stage1_act=act,
                    quant_wmma_rep=q,
                    tdm_b_th=b,
                    placed=pl,
                )
        launch = self._launcher(
            tile_m=align_m,
            producers=producers,
            group_m=group_m,
            stage1_act=int(stage1_act),
            quant_wmma_rep=int(quant_wmma_rep),
            block_runs=block_runs,
            tdm_b_th=b_th,
            placed=placed,
            shared_up=(
                shared_experts.spec(1, _S1F_VARIANTS[align_m][1])
                if shared_experts is not None
                else ()
            ),
            shared_swiglu_limit=(
                float(shared_swiglu_limit) if shared_experts is not None else 0.0
            ),
            poll_sleep=poll,
            stripe=strp,
        )
        self._run(
            launch,
            launch_args(
                m_tile_map, bufs["send_list"], bufs["runs"], bufs["tile_src"], tokens
            ),
        )
