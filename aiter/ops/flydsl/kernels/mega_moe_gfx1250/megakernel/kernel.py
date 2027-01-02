# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""make_megakernel: the build constants, the GEMM builders, the LDS and the
kernel body, which runs one layout's dispatch (dispatch_slots or
dispatch_compact) and then the shared protocol."""

from __future__ import annotations

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import arith, const_expr
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.buffer_ops import (
    create_buffer_resource_from_addr,
)
from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import (
    INST_PREFETCH,
    prefetch_kernel_code,
)
from aiter.ops.flydsl.kernels.mxfp4_preshuffle_gfx1250_tdm import (
    PLANAR_LDS,
    build_gemm_a8w4_tdm_task,
    launch_gemm_a8w4_tdm,
)


def _placed_kw(b_placed, loc_group):
    """The builder's placed-B keywords for one GEMM (none when unplaced)."""
    if not b_placed:
        return {}
    return {"b_placed": b_placed, "loc_group": loc_group}


from ..config import _WAVE_SIZE as WAVE
from ..s1f_stage1 import (
    SCOPE_DEV,
    SCOPE_SYS,
    _uniform,
)
from . import dispatch_compact, dispatch_slots, norm, protocol, router, shared
from .protocol import (
    FLAG_SPAN,
    N_TICKET,
    NOTRAP_TIMEOUT_S,
    NOW_HZ,
    POLL_SLEEP,
    RED_ELEMS,
    SEG_BITS,
    TALLY_CHUNK,
    TALLY_MAX,
    TALLY_MAXR,
    TIMEOUT_S,
    KCtx,
    compact_scratch_bytes,
    ctl_arena_bytes,
    ctl_layout,
    epr_pad,
    segs_pad,
    src_off,
)


def make_megakernel(
    *,
    rank,
    npes,
    experts,
    experts_per_rank,
    topk,
    model_dim,
    inter_dim,
    max_tok_per_rank,
    cap,
    row_stride,
    off_disp,
    off_rowmap,
    off_ctl,
    off_comb_inp,
    comb_slot_stride,
    arena_handle,
    stage1_act,
    workers,
    tile_m=16,
    tile_n=512,
    tile_k=128,
    num_buffers=2,
    tile_n2=512,
    tile_k2=128,
    num_buffers2=2,
    ctas_per_cu=2,
    layout="slots",
    mt_cap=None,
    stream=False,
    producers=64,
    b_placed1=0,
    loc_group1=1,
    b_placed2=0,
    loc_group2=1,
    g2_early=0,
    g2_early_after=1,
    lds_interleave2=0,
    weight_th=None,
    short_rows=None,
    shared_experts=(),
    seg_cols=4,
    ep4=None,
    ep4_predecoded=False,
    m31_prefill=False,
    m31_wide=False,
    m31_decode=False,
    ctl_capacity=0,
    routed_scale=1.0,
    external_add=False,
    arrival=0,
    route=(),
    next_norm=(),
):
    """Build a megakernel; returns a ``@flyc.jit`` launcher.

    ``layout="slots"``: expert ``e`` owns rows ``[e*cap, (e+1)*cap)``
    and a route reserves its slot with a remote atomic.
    ``layout="compact"``: the staged compact layout (expert-major, each expert padded to
    ``tile_m``, sources in rank order inside it), laid out from one tagged
    count exchange (X1); ``mt_cap`` m-tiles at most.

    Launcher arguments (positional): ``arg_a2``, ``arg_disp``,
    ``arg_disp_scale``, ``arg_w1``, ``arg_w1_scale``, ``arg_a2_scale``,
    ``arg_w2``, ``arg_w2_scale``, ``arg_rowmap``, ``arg_loc1``, ``arg_loc2``
    (pointers; the last two the IOD phase tables of W1 / W2 when
    ``b_placed1`` / ``b_placed2`` read them placed), then i64
    ``arena`` (window handle), ``x``, ``ids``, ``wts``, ``out``, ``ctl``, then
    ``i32_tok`` (this rank's tokens), ``i32_rows`` (rows the GEMMs may see),
    ``addr_route`` (compact: the route slots, i32 per route; STREAM: its
    scratch, config.stream_layout), ``f32_swiglu_limit``, ``f32_situ_beta``,
    ``f32_situ_linear_beta``, then the shared experts' pointers ``sh_x``,
    ``sh_x_scale``, ``sh_w1``, ``sh_w1_scale``, ``sh_w2``, ``sh_w2_scale``,
    ``sh_a2``, ``sh_a2_scale``, ``sh_out`` (any pointer without them), i64
    ``router_w``, ``router_bias`` and ``router_rows`` (with ``route``), ``norm_w``,
    ``residual``, ``residual_out`` and ``norm_scale`` (with ``next_norm``), and
    ``stream``.

    ``shared_experts``: ``(experts, inter_dim[, swiglu_limit[, tile[, swiglu_oai]]])``
    of local MXFP8 SiLU (or SwiGLU-OAI) shared FFNs (SharedExperts' layout, ``tokens`` rows each)
    the kernel runs and adds to its output (megakernel.shared); ``()`` for none.
    ``external_add``: read one already-ready BF16 plane from ``sh_out``.
    It participates only in the reduce, never in shared task scheduling.
    ``arrival`` (slots): the rows are two sets, by launch parity; its value 2
    also has the reduce take each token chunk as it lands in ``off_comb_inp``
    instead of waiting for every peer's close.
    ``route`` (slots): ``(renorm, has bias, has a row count)`` of the
    in-kernel router (megakernel.router). ``ids`` and ``wts`` are then outputs and ``addr_route``
    is its scratch, router.ROUTER_WORDS i32.
    ``next_norm`` (slots, ``arrival`` 2): ``(epsilon, gemma, mxfp8)`` of the next
    layer's residual add and RMSNorm, run by the reduce (megakernel.norm). ``out``
    is then the normalized row, as E4M3 with its E8M0 in ``norm_scale`` for mxfp8.
    ``routed_scale`` (compile-time) multiplies each token's routed sum in the
    reduce, before the shared outputs are added.
    A positive ``swiglu_limit`` clamps the shared gate/up (compile-time) and
    ``swiglu_oai`` makes its activation SwiGLU-OAI (limit required); ``tile``
    is the shared GEMMs' (tile_m, tile_n, tile_k, num_buffers, m_warp),
    shared.shared_tile by default. The host's control tensor then holds
    shared.shared_ctl_words past the control words.

    ``g2_early`` (compact STREAM with the XQ queue only; 0 = off): one CTA in
    ``g2_early`` of each XCC group leaves GEMM1 for GEMM2 after
    ``g2_early_after`` GEMM1 items (protocol.gemm_queue). config.compact_variants
    sets it per step size from G2_EARLY_TILES.

    ``stream`` (compact only): the dispatch is S1F's producer pipeline
    (config.stream_reason).

    ``lds_interleave2``: GEMM2's builder ``lds_soa_load_interleave`` (config.STREAM_TILES
    sets it per shape).

    ``seg_cols`` (STREAM): columns of the segment table, 4 or 3 (the row
    count and segment packed into one word, config.stream_seg_cols).

    ``ep4``: DSV4.1 Flash's helper schedule ("iod" or "plain"). The receive
    bound and geometry select the schedule, not a rank's local placement.
    ``ep4_predecoded`` is local: both weights have the appended IOD tables.
    ``ctl_capacity`` bounds its optional helper scratch after the STREAM flags.

    ``weight_th``: the weight TDM loads' (GEMM1, GEMM2) temporal hint; None
    takes config.WEIGHT_TDM_TH's by shape (config.slots_tile sets it per step
    size).
    ``short_rows``: override GEMM_SHORT_ROWS for this step's tile only.
    """
    COMPACT = layout == "compact"
    if layout not in ("slots", "compact"):
        raise ValueError(f"layout must be slots or compact, got {layout!r}")
    if WAVE != 32:
        raise ValueError("the megakernel requires gfx1250 wave32")
    H, I = int(model_dim), int(inter_dim)
    E, EPR, K = int(experts), int(experts_per_rank), int(topk)
    TM, G = int(tile_m), int(workers)
    CAP, ROW = int(cap), int(row_stride)
    PAYLOAD = H // 2
    SCALE_B = H // 32
    # 32-column groups per lane; the last slab may hold NGL < WAVE of them
    # (hidden a multiple of RED_ELEMS = 512, e.g. 3584).
    NG = -(-(H // 32) // WAVE)
    NGL = H // 32 - (NG - 1) * WAVE
    if H % RED_ELEMS or NGL % 4:
        raise ValueError(f"model_dim={H} must be a multiple of {RED_ELEMS}")
    if PAYLOAD + SCALE_B > ROW or ROW % 16:
        raise ValueError("wire row must hold the payload and its e8m0 row")
    if CAP % TM:
        raise ValueError(f"cap={CAP} must be a multiple of tile_m={TM}")
    if COMPACT and int(max_tok_per_rank) > 0xFFFF:
        raise ValueError("X1 holds a source's rows of an expert in 16 bits")
    if G % WAVE or G % N_TICKET:
        raise ValueError(f"workers={G} must be a multiple of {WAVE} and {N_TICKET}")
    if npes > WAVE or E != npes * EPR:
        raise ValueError("experts must split evenly over at most 32 ranks")
    EPR_PAD = epr_pad(EPR)
    EPR_CH = EPR_PAD // WAVE
    SRC_OFF = src_off(EPR)
    CF_OFF = SRC_OFF + FLAG_SPAN
    RS_OFF = SRC_OFF + 2 * FLAG_SPAN
    MT_PER_E = CAP // TM
    MT_CAP = int(mt_cap) if COMPACT else EPR * MT_PER_E
    N1 = 2 * I
    NT1 = N1 // int(tile_n)
    NT2 = H // int(tile_n2)
    if N1 % int(tile_n) or H % int(tile_n2):
        raise ValueError("tile_n / tile_n2 must divide 2*inter_dim / model_dim")
    DEST_STRIDE = int(max_tok_per_rank) * K
    RED_CH = H // RED_ELEMS
    _lay = ctl_layout(
        experts_per_rank=EPR, mt_cap=MT_CAP, workers=G, npes=npes, compact=COMPACT
    )
    CTL_WORDS = _lay["words"]
    PLAN_W, PLAN_SLOT = _lay["plan"], _lay["plan_slot"]
    GATE_P, GATE_C, GATE_S = _lay["gate_p"], _lay["gate_c"], _lay["gate_s"]
    GATE_R = _lay["gate_r"]
    if not COMPACT and CAP > 0xFFFF:
        raise ValueError(
            "the slots layout's plan replicas hold an expert's rows in 16 bits"
        )
    # Plan replica dwords per lane: slots packs two 16-bit counts a dword,
    # compact stores one count a dword (an expert may receive past 65535 rows).
    REP_W = EPR_CH if COMPACT else max(1, EPR_CH // 2)
    SEGS_PAD = segs_pad(npes=npes, experts_per_rank=EPR)
    SEG_CNT_W = SREP_W = MAXR = T_MAX = None
    if COMPACT:
        SEG_CNT_W, SREP_W = _lay["seg_cnt"], _lay["srep"]
        if npes * SEGS_PAD * 4 > src_off(EPR) or SEGS_PAD > (1 << SEG_BITS):
            raise ValueError("the X1 rows do not fit the control region")
        MAXR = int(max_tok_per_rank) * K
        T_MAX = min(TALLY_MAX, G - 1)
        if MAXR > T_MAX * TALLY_MAXR:
            raise ValueError("more routes per rank than the tally CTAs count")
    STREAM = bool(stream) and COMPACT
    st_kw = {}
    if STREAM:
        from ..compact_plan import S1F_SHARED_FIRST
        from ..s1f_stage1 import s1f_block_runs, s1f_flag_m, s1f_producer_lds
        from .config import (
            STREAM_RUN_ROWS,
            stream_flag_rel,
            stream_layout,
        )

        FM = s1f_flag_m(TM)
        SUB = TM // FM
        P = int(producers)
        if not 1 <= P < G - 1:
            raise ValueError(f"producers={P} must leave consumers of workers={G}")
        TILE_CAP = (CAP + FM - 1) // FM
        lay_s = stream_layout(
            npes=npes,
            experts_per_rank=EPR,
            max_tok_per_rank=max_tok_per_rank,
            row=ROW,
            tile_cap=TILE_CAP,
        )
        mb = s1f_producer_lds(run_rows=STREAM_RUN_ROWS, row_stride=ROW)
        TBL_OFF = (mb["end"] + 127) // 128 * 128
        NPOS2 = lay_s["npos"]
        SEG_COLS = int(seg_cols)
        if SEG_COLS not in (3, 4) or (
            SEG_COLS == 3 and (3 * NPOS2 % (16 * WAVE) or npes * EPR >= 1 << 15)
        ):
            raise ValueError(f"seg_cols={SEG_COLS} does not fit {npes * EPR} positions")
        RBK = s1f_block_runs(max_tok_per_rank)
        # GEMM1 claimed per XCC (protocol.gemm_queue): faster with two
        # n-tiles an XCC (DSR1 4096 tpr -12 us); three (Pro) read a little
        # slower, so they keep the one queue.
        NXCC = 8
        # config.GEMM1_XCC_BY_MTILE: the XCC queues carry whole m-tiles
        # instead (unplaced weights only: the IOD-placed order is by n-tile).
        from .config import GEMM1_XCC_BY_MTILE, by_shape

        XM = int(
            not m31_wide
            and by_shape(GEMM1_XCC_BY_MTILE, H, I, npes)
            and NT1 % NXCC == 0
            and not (b_placed1 or b_placed2)
        )
        # On M3.1 full prefill, give a weight column to one XCC and
        # process up to 16 consecutive M tiles before switching columns.
        # The EP8 M3.1 shard has 24 columns per projection. The 4 XCCs
        # on each IOD take 3 local W1 columns each, including with shared
        # experts. Keep the normal group size and GEMM2 handoff here.
        XQ = int(NT1 == 2 * NXCC or XM or m31_wide or (m31_prefill and EPR == 16))
        # IOD-placed W1 and W2: n-tiles come in runs of R alternating IOD
        # domains (an odd last run split in halves). Under XQ, each CTA then
        # takes the n-tiles of its own domain (protocol.gemm_queue).
        R1, R2 = loc_group1 * b_placed1, loc_group2 * b_placed2
        LOC = int(
            XQ
            and b_placed1
            and b_placed2
            and R1 % 2 == 0
            and R2 % 2 == 0
            and NT1 % R1 == 0
            and NT2 % R2 == 0
        )
        st_kw = dict(  # noqa: C408 - KCtx fields
            XQ=XQ,
            XM=XM,
            NXCC=NXCC,
            LOC=LOC,
            R1=R1 or 1,
            R2=R2 or 1,
            GMX=16 if m31_wide else 32,
            GM1=32,
            GM2=16 if m31_wide else 32,
            FM=FM,
            FSH=FM.bit_length() - 1,
            SUB=SUB,
            P=P,
            RBK=RBK,
            R_RUN=STREAM_RUN_ROWS,
            TILE_CAP=TILE_CAP,
            FLAG_OFF=off_ctl + stream_flag_rel(npes=npes, experts_per_rank=EPR),
            SEGCAP=int(max_tok_per_rank),
            SEND_N=lay_s["send_n"],
            NPOS=npes * EPR,
            NPOS2=NPOS2,
            SEG_COLS=SEG_COLS,
            SF=S1F_SHARED_FIRST if S1F_SHARED_FIRST < EPR else 0,
            TBL_OFF=TBL_OFF,
            WIRE_B=int(max_tok_per_rank) * ROW,
            ST_LAY=lay_s,
        )
        PROD_LDS = TBL_OFF + (SEG_COLS * NPOS2 + 32) * 4
    # Shared experts' counters (megakernel.shared) past the control words.
    SE, SI = (int(v) for v in shared_experts[:2]) if shared_experts else (0, 0)
    SH_LIMIT = float(shared_experts[2]) if len(shared_experts or ()) > 2 else 0.0
    SH_OAI = bool(shared_experts[4]) if len(shared_experts or ()) > 4 else False
    # The shared CTA set and whether it claims by place (shared.shared_set).
    SH_NCTA = (
        int(shared_experts[5]) if len(shared_experts or ()) > 5 else shared.SH_CTAS
    )
    SH_PLACE = bool(shared_experts[6]) if len(shared_experts or ()) > 6 else False
    SH_W1X32 = bool(shared_experts[7]) if len(shared_experts or ()) > 7 else False
    SH_TILE = (
        tuple(int(v) for v in shared_experts[3])
        if len(shared_experts or ()) > 3
        else shared.shared_tile(H, SI)
    )
    if arrival and (COMPACT or K != 4):
        raise ValueError("arrival is for slots at top-4")
    if route and (
        COMPACT
        or H != 6144
        or E > router.EXPERTS
        or K != 4
        or ep4
        or G < max(router.MAX_TOKENS, router.SPREAD)
    ):
        raise ValueError("the in-kernel router is MiniMax-M3.1's, on slots")
    if next_norm and (int(arrival) != 2 or H != norm.HIDDEN):
        raise ValueError("next_norm is the arrival reduce's, at 6144 columns")
    if external_add and SE:
        raise ValueError("external_add and shared_experts are mutually exclusive")
    # A single M3.1 shared expert has the same number of gate/up and
    # down columns. shared_set reserves a resident CTA per gate/up tile.
    # Keep its matching down tile on the same CTA and skip both claim loops.
    SH_PAIRED = bool(m31_decode and SE == 1 and SH_PLACE and SH_NCTA and H == 2 * SI)
    sh_kw = {"SE": SE, "RED_SHARED": SE + int(external_add)}
    if SE:
        SH_TM, SH_TN = SH_TILE[0], SH_TILE[1]
        sh_kw.update(
            SI=SI,
            SH_TM=SH_TM,
            SH_NTU=2 * SI // SH_TN,
            SH_NTD=H // SH_TN,
            SH_MTS=-(-int(max_tok_per_rank) // SH_TM),
            SH_BASE=CTL_WORDS,
            SH_WORDS=shared.shared_ctl_words(
                max_tok_per_rank=max_tok_per_rank, tile_m=SH_TM
            ),
            SH_CTAS=SH_NCTA,
            SH_PLACE=SH_PLACE,
        )
        P_ = int(producers) if (bool(stream) and COMPACT) else 0
        if SH_NCTA % shared.NXCC or SH_NCTA > G - P_ - 2:
            raise ValueError(
                f"SH_CTAS={SH_NCTA} must be a multiple of {shared.NXCC} "
                "leaving CTA 0 and the producers out"
            )
        if SE * int(max_tok_per_rank) * H * 2 >= 1 << 31:
            raise ValueError("the shared outputs outgrow the reduce's i32 offsets")
    CTL_ARENA_B = ctl_arena_bytes(npes=npes, experts_per_rank=EPR)

    from aiter.ops.flydsl.grouped_moe_gfx1250 import get_wmma_m_rep

    rep2 = get_wmma_m_rep(TM, int(tile_n2), 1, 4, "gemm2")
    # Debug: AITER_DMK_NOTRAP=1 counts a timed-out wait in ctl[CTL_FAIL + site]
    # and goes on instead of trapping.
    NOTRAP = int(os.environ.get("AITER_DMK_NOTRAP", "0"))
    TIMEOUT_TICKS = int((NOTRAP_TIMEOUT_S if NOTRAP else TIMEOUT_S) * NOW_HZ)
    # Plan replica dwords carry the launch's generation in the same 64-bit
    # store, so a CTA polls its replica instead of a gate CTA 0 opens after
    # them; faster for 16-row tiles only.
    PLAN_TAG = int(not COMPACT and TM <= 16)
    if REP_W * WAVE * (2 if PLAN_TAG else 1) > PLAN_SLOT:
        raise ValueError("a plan replica does not fit its slot")
    # slots: a GEMM2 item does not wait for its EP-scatter stores; they retire
    # under the next item, and the queue's end drains them before the close.
    # Its separate C stage does not fit next to 64-row tiles at 2 CTAs per CU.
    DEFER_SC = int(not COMPACT and TM < 64)
    # slots: a source signals "reserved" once its slot atomics returned, before
    # its rows retire; CTA 0 plans from the counters then, and GEMM items start
    # and stream weights while their A owners wait for the rows-landed gate.
    EARLY = int(not COMPACT)
    # slots on IOD-placed W1 / W2 claims its items by IOD domain
    # (protocol.gemm_queue, SLOC): a domain's CTAs take the n-tiles in its
    # runs of R alternating domains, then steal the other domain's.
    R1S, R2S = loc_group1 * b_placed1, loc_group2 * b_placed2
    # An odd count of W1 layout n-tiles: an expert's last one (X1 n-tiles)
    # is on domain e % 2; the queue hands it to domain m % 2 for m-tile m.
    X1S = b_placed1 if b_placed1 and (NT1 // b_placed1) % 2 else 0
    SLOC = int(
        not COMPACT
        and b_placed1
        and b_placed2
        and R1S % 2 == 0
        and R2S % 2 == 0
        and NT1 > X1S
        and (NT1 - X1S) % R1S == 0
        and NT2 % R2S == 0
        and (not X1S or EPR % 2 == 0)
        and G % 8 == 0
    )
    # Early GEMM2 CTAs (see the docstring). Only the XQ queue has a GEMM2
    # head of its own; elsewhere it is off and stays out of the kernel name.
    G2E = int(g2_early)
    G2E_AFTER = max(1, int(g2_early_after))
    if G2E == 1 or G2E < 0:
        raise ValueError("g2_early must be 0 (off) or >= 2")
    if G2E_AFTER >= 1000:
        raise ValueError("g2_early_after must be < 1000")
    if not (STREAM and st_kw["XQ"]):
        G2E = 0
    # compact STREAM (not XQ) on IOD-placed W1 / W2 claims by IOD domain as
    # SLOC does, GEMM1 in its groups of GM1 m-tiles (protocol.gemm_queue,
    # CLOC). Its CTAs past the producers' 8-CTA blocks take static items.
    CLOC = int(
        STREAM
        and not st_kw["XQ"]
        and b_placed1
        and b_placed2
        and not (ep4 and npes == 8 and int(max_tok_per_rank) >= 4096)
        and not SE
        and not G2E
        and R1S % 2 == 0
        and R2S % 2 == 0
        and NT1 > X1S
        and (NT1 - X1S) % R1S == 0
        and NT2 % R2S == 0
        and (not X1S or (EPR % 2 == 0 and st_kw["GM1"] % 2 == 0))
        and G % 8 == 0
        and G // 8 > (st_kw["P"] + 8) // 8
    )
    # Config selects this protocol collectively. A shared FFN keeps its
    # existing queue and close barrier; a placement miss on one rank is
    # communicated in X1 and suppresses only the cross-rank weight move.
    from .config import EP4_MAX_TOKENS, EP4_PREFILL_TOKENS, EP4_SLOTS_TOKENS

    EP4 = bool(ep4 and not SE)
    IS_EP4 = EP4 and npes == 4
    IS_EP8 = EP4 and npes == 8
    IS_EP16 = EP4 and npes == 16
    if ep4 and (
        ep4 not in ("iod", "plain")
        or (npes, H, I, E, EPR, K, EPR_PAD)
        not in (
            (4, 5120, 2304, 384, 96, 6, 128),
            (8, 5120, 2304, 384, 48, 6, 64),
            (16, 5120, 2304, 384, 24, 6, 32),
        )
        or (npes == 16 and (not STREAM or TM != 128))
        or stage1_act != 1
        or int(max_tok_per_rank) > EP4_MAX_TOKENS
        or int(comb_slot_stride) < H * 2
        or int(comb_slot_stride) % 16
        or (
            COMPACT
            and (
                not STREAM
                or st_kw["XQ"]
                or st_kw["P"] not in (64, 128)
                or TM not in (64, 128)
                or (NT1, NT2, SEG_COLS) != (18, 20, 4)
            )
        )
        or (
            not COMPACT
            and IS_EP4
            and (TM not in (16, 32) or int(max_tok_per_rank) > EP4_SLOTS_TOKENS)
        )
        or (not COMPACT and IS_EP8 and TM not in (16, 32, 64))
    ):
        raise ValueError("unexpected DSV4.1 EP4/EP8/EP16 geometry")
    GROUP_RESERVE = IS_EP4 and not COMPACT and TM == 32 and G > 256
    # Aggregate slots atomics for DSV4.1. EP4's shorter M32 decode stays
    # on its existing path; the independent small-instance protocol above
    # owns the same send gates. The E=96 case has 24 experts per rank.
    BATCH_RESERVE = (
        not COMPACT
        and not GROUP_RESERVE
        and not SE
        and (H, I, K, stage1_act) == (5120, 2304, 6, 1)
        and (npes, E) in ((2, 384), (4, 384), (4, 96), (8, 384))
        and (TM == 64 or (TM == 32 and npes in (2, 8)))
        and G == 512
    )
    # The 24-expert batched plan fits in one wave. Its narrow W1 tile
    # uses peer close with two 512-wide chunks per reducing wave. Select
    # this collectively from the tile, never from local IOD placement.
    SLOT_DECODE = not COMPACT and (m31_decode or EP4 or (BATCH_RESERVE and EPR == 24))
    NARROW_24 = BATCH_RESERVE and EPR == 24 and NT1 == 18
    if SLOT_DECODE and MT_CAP >= 1 << 15:
        raise ValueError("slots register decoder needs signed 16-bit m-tile ends")
    if GROUP_RESERVE and (
        2 + (DEST_STRIDE + 3) // 4 > min(256, G)
        or GATE_S + 256 * protocol.GATE_STRIDE + DEST_STRIDE > GATE_R
    ):
        raise ValueError("EP4 reservations exceed the unused slots send gates")
    PHASE = bool(
        EP4
        and ep4_predecoded
        and b_placed1
        and b_placed2
        and loc_group1 == loc_group2 == 2
    )
    # EP16 retains the ordinary full-height GEMMs, single-chunk LDS decoder
    # and all-peer close. Its helper is the 25th packed endpoint.
    HALF = EP4 and STREAM and not IS_EP16
    # Pack each 16-row by K32 slab once in GEMM1 so GEMM2 can read it
    # directly. MiniMax keeps the full-height tasks and the ordinary queues.
    PREPACK_A2 = HALF or m31_prefill
    EP8_OPT = int(os.environ.get("AITER_EP8_OPT", "2")) if IS_EP8 else 0
    SPLIT = (IS_EP4 or IS_EP16 or (IS_EP8 and EP8_OPT >= 1)) and STREAM and TM == 128
    SPLIT_EPLB = IS_EP4 or IS_EP16 or (IS_EP8 and EP8_OPT >= 2)
    # The source vetoes and moved counts are LDS-only, not plan replicas.
    # At EP16 they need 24+1+16 words per array, beyond the 32 native
    # entries. plan_split also needs two scratch words per destination.
    table_words = max(EPR_PAD, EPR + 1 + npes) if SPLIT else EPR_PAD
    scan_bytes = max(64, 8 * npes) if SPLIT else 64
    split_extra = 8 * (table_words - EPR_PAD) + scan_bytes - 64
    # No rank may hand a plain plane to a placed reader or vice versa.
    # In particular a failed placement on just one rank must not change
    # the scratch layout or cause different ranks to take different cuts.
    COPY_OK = PHASE if ep4 == "iod" else not (b_placed1 or b_placed2)
    HANDOFF = (
        HALF
        and STREAM
        and TM == 128
        and not PLANAR_LDS
        and not lds_interleave2
        and num_buffers == num_buffers2 == 3
        and tile_k == tile_k2 == 256
    )
    DEFER_SC = int(DEFER_SC or HANDOFF)
    SHORT = IS_EP4 and STREAM and npes * int(max_tok_per_rank) <= 65535
    SEND_PREFIX = 128 if IS_EP4 and STREAM and max_tok_per_rank <= 2048 else 0
    if SEND_PREFIX and (
        CAP >= 65536 or MAXR >= 32768 or MAXR > SEND_PREFIX * TALLY_CHUNK
    ):
        raise ValueError("EP4 compact segment fields overflow")
    # Up to 511 writers vote before dispatch, then 512 CTAs close.
    # STREAM opens GATE_R only for the first P (64 or 128) producers.
    # Use the last 32 local lines for (writer votes, packed close votes).
    # Select on the shared maximum, never on a rank's tokens or COPY_OK.
    VOTE_W = (
        GATE_R + (G - WAVE) * protocol.GATE_STRIDE
        if SPLIT and G == 512 and st_kw["P"] < G - WAVE
        else 0
    )
    if HALF:
        st_kw.update(
            RBK=8 if max_tok_per_rank >= EP4_PREFILL_TOKENS else 4, GM1=16, GM2=16
        )
    shard = None
    if SPLIT:
        from .config import ep4_shard

        # Only the helper count and copy command travel with the plan.
        if min(PLAN_SLOT, EPR_PAD) < EPR + 2 or CAP >= 1 << 24 or G <= st_kw["P"]:
            raise ValueError("EP4 helper plan does not fit")
        shard = ep4_shard(ep4)
        extra = st_kw["FLAG_OFF"] + st_kw["TILE_CAP"] * protocol.FLAG_STRIDE
        if extra % 256 or extra + shard["size"] > off_ctl + ctl_capacity:
            raise ValueError("EP4 helper scratch exceeds the compact control region")
        shard["base"] = extra
        # The helper runs last. Eight monotone queues own BOTH GEMMs.
        st_kw["SF"] = 0
        CLOC = 0
    if (EP4 or NARROW_24) and (
        protocol.PEER_OFFSET + protocol.PEER_LINES * 128 > SRC_OFF
        or protocol.SENT_OFFSET + 128 * 128 > protocol.PEER_OFFSET
    ):
        raise ValueError("completion flags overlap the peer control region")
    # slots: while the plan is pending, a step of at least PREF_MIN_TOK tokens
    # (SLOTS_PREFETCH_MIN_TOK) has every CTA but 0 read up to 256 KiB of
    # its likely first W1 slice. With 18 rather than 9 CTAs per expert,
    # limit speculative traffic so loads do not delay the first GEMM.
    # (Off on a placed W1, whose slice is not at the unplaced address.)
    from .config import SLOTS_PREFETCH_MIN_TOK, by_shape

    PREF_MIN_TOK = by_shape(SLOTS_PREFETCH_MIN_TOK, H, I, npes)
    pref_limit = (96 if NARROW_24 or m31_decode else 256) * 1024
    if m31_decode:
        # HBM is idle for the first 15 us or so, until the rows land. 160 KiB
        # a CTA gave the same times as 96.
        PREF_MIN_TOK = 0
    PREF_B = 0 if (COMPACT or b_placed1) else min(pref_limit, int(tile_n) * (H // 2))
    # Every CTA of the grid must be resident: a 4-wave CTA puts one wave on
    # each SIMD, so ctas_per_cu CTAs need that many waves per EU, which caps
    # the VGPRs.
    WPE = int(ctas_per_cu)
    # (token, chunk) items a reduce wave loads at once (config.REDUCE_ITEMS,
    # by shape, for compact).
    from .config import REDUCE_ITEMS

    RED_UN = by_shape(REDUCE_ITEMS, H, I, npes) if COMPACT else 1
    from .config import WEIGHT_TDM_TH

    if weight_th is None:
        weight_th = by_shape(WEIGHT_TDM_TH, H, I, npes)
    TH1, TH2 = (int(t) for t in weight_th)
    from .config import GEMM_SHORT_ROWS

    # The short mainloop keeps the first half of the tile's row groups.
    MV1, MV2 = (
        int(r) // 16 if 0 < int(r) < TM and int(r) % 16 == 0 and 2 * int(r) > TM else 0
        for r in (short_rows or by_shape(GEMM_SHORT_ROWS, H, I, npes))
    )
    # The reduce reads comb_inp through one resource and i32 offsets while the
    # region fits them, else through a 64-bit base per token.
    RED_B64 = int(int(max_tok_per_rank) * K * int(comb_slot_stride) >= 1 << 31)
    RED_SCALE = float(routed_scale)
    knob_sfx = f"_wpe{WPE}" + "".join(
        f"_{name}{val}"
        for name, val, default in (
            ("st", (st_kw["P"] * 100 + st_kw["RBK"]) if STREAM else 0, 0),
            ("gm", (st_kw["GM1"] * 100 + st_kw["GM2"]) if STREAM else 3232, 3232),
            ("xq", st_kw["XQ"] * st_kw["GMX"] if STREAM else 32, 32),
            ("xm", st_kw["XM"] if STREAM else 0, 0),
            ("bp", b_placed1 * 10 + b_placed2, 0),
            ("lc", st_kw["LOC"] if STREAM else 0, 0),
            ("ds", DEFER_SC, 1),
            ("ep4", int(max_tok_per_rank) if EP4 else 0, 0),
            ("fan", WAVE if VOTE_W else 0, 0),
            ("plain", int(ep4 == "plain"), 0),
            ("veto", int(SPLIT and not COPY_OK), 0),
            ("e8o", EP8_OPT, 0),
            ("batch", int(BATCH_RESERVE), 0),
            ("n24", int(NARROW_24), 0),
            ("m31p", int(m31_prefill), 0),
            ("m31d", int(m31_decode), 0),
            ("arr", int(arrival), 0),
            (
                "rt",
                1 + sum(int(v) << i for i, v in enumerate(route)) if route else 0,
                0,
            ),
            ("shpair", int(SH_PAIRED), 0),
            ("ge", G2E * 1000 + G2E_AFTER if G2E else 0, 0),
            ("sl", SLOC, 0),
            ("cl", CLOC, 0),
            ("ep", EARLY, 1),
            ("pf", PREF_B // 1024, min(256 * 1024, int(tile_n) * (H // 2)) // 1024),
            ("pt", PREF_MIN_TOK if PREF_B else 32, 32),
            ("li", int(lds_interleave2), 0),
            ("sc", st_kw["SEG_COLS"] if STREAM else 4, 4),
            ("ru", RED_UN, 2 if COMPACT else 1),
        )
        if val != default
    )
    if RED_SCALE != 1.0:
        knob_sfx += f"_rs{RED_SCALE:g}".replace(".", "p")
    if next_norm:
        knob_sfx += f"_nn{int(next_norm[1])}{'q' * bool(next_norm[2])}e{float(next_norm[0]).hex()}"
        knob_sfx += "_ipf" * INST_PREFETCH
        knob_sfx = knob_sfx.replace(".", "p").replace("-", "m").replace("+", "")

    # In M3.1 IOD decode a CTA runs only a few tiles. A long sleep after
    # the last readiness check is then visible in the critical path.
    short_poll = m31_decode and SLOC
    # The kernel's build constants, for the protocol and the dispatch phases.
    static = KCtx(
        GROUP_RESERVE=GROUP_RESERVE,
        BATCH_RESERVE=BATCH_RESERVE,
        M31_DECODE=m31_decode,
        M31_PREFILL=m31_prefill,
        SLOT_DECODE=SLOT_DECODE,
        PHASE=PHASE,
        HALF=HALF,
        SHORT=SHORT,
        EP4_RING=bool(ep4 and STREAM),
        SEND_PREFIX=SEND_PREFIX,
        VOTE_W=VOTE_W,
        COPY_OK=COPY_OK,
        SPLIT=SPLIT,
        SPLIT_EPLB=SPLIT_EPLB,
        SPLIT_SPEC=shard,
        PLAN_EPR=EPR + int(SPLIT),
        PEER_CLOSE=(2 if SPLIT else 1) if (EP4 and not IS_EP16) or NARROW_24 else 0,
        RED_GROUP=2 if COMPACT else (5 if NARROW_24 else 10),
        PARITY_ROWS=bool(arrival),
        ARRIVAL=int(arrival) == 2,
        ROUTER=tuple(bool(v) for v in route),
        SH_NCTA=SH_NCTA,
        NORM=tuple(next_norm),
        CAP=CAP,
        CF_OFF=CF_OFF,
        COMPACT=COMPACT,
        DEFER_SC=DEFER_SC,
        G2E=G2E,
        G2E_AFTER=G2E_AFTER,
        SLOC=SLOC,
        CLOC=CLOC,
        R1S=R1S or 1,
        R2S=R2S or 1,
        X1S=X1S,
        DEST_STRIDE=DEST_STRIDE,
        E=E,
        EARLY=EARLY,
        EPR=EPR,
        EPR_CH=EPR_CH,
        EPR_PAD=EPR_PAD,
        G=G,
        GATE_C=GATE_C,
        GATE_P=GATE_P,
        GATE_R=GATE_R,
        GATE_S=GATE_S,
        H=H,
        K=K,
        MAXR=MAXR,
        MT_PER_E=MT_PER_E,
        N1=N1,
        NG=NG,
        NGL=NGL,
        NOTRAP=NOTRAP,
        NT1=NT1,
        NT2=NT2,
        PAYLOAD=PAYLOAD,
        PLAN_SLOT=PLAN_SLOT,
        PLAN_TAG=PLAN_TAG,
        PLAN_W=PLAN_W,
        POLL_SL=4 if short_poll else POLL_SLEEP,
        GATE_SL=4 if short_poll else protocol.GATE_SLEEP,
        PREF_B=PREF_B,
        PREF_MIN_TOK=PREF_MIN_TOK,
        RED_CH=RED_CH,
        RED_UN=RED_UN,
        RED_B64=RED_B64,
        RED_SCALE=RED_SCALE,
        REP_W=REP_W,
        ROW=ROW,
        RS_OFF=RS_OFF,
        SEGS_PAD=SEGS_PAD,
        SEG_CNT_W=SEG_CNT_W,
        SRC_OFF=SRC_OFF,
        SREP_W=SREP_W,
        STREAM=STREAM,
        TIMEOUT_TICKS=TIMEOUT_TICKS,
        TM=TM,
        T_CHUNK=TALLY_CHUNK,
        T_MAX=T_MAX,
        comb_slot_stride=comb_slot_stride,
        npes=npes,
        off_comb_inp=off_comb_inp,
        off_ctl=off_ctl,
        off_disp=off_disp,
        off_rowmap=off_rowmap,
        rank=rank,
        tile_n=tile_n,
        **st_kw,
        **sh_kw,
    )

    @flyc.jit
    def launch(
        arg_a2: fx.Pointer,
        arg_disp: fx.Pointer,
        arg_disp_scale: fx.Pointer,
        arg_w1: fx.Pointer,
        arg_w1_scale: fx.Pointer,
        arg_a2_scale: fx.Pointer,
        arg_w2: fx.Pointer,
        arg_w2_scale: fx.Pointer,
        arg_rowmap: fx.Pointer,
        arg_loc1: fx.Pointer,
        arg_loc2: fx.Pointer,
        arena: fx.Int64,
        addr_x: fx.Int64,
        addr_ids: fx.Int64,
        addr_wts: fx.Int64,
        addr_out: fx.Int64,
        addr_ctl: fx.Int64,
        i32_tok: fx.Int32,
        i32_rows: fx.Int32,
        addr_route: fx.Int64,
        f32_swiglu_limit: fx.Float32,
        f32_situ_beta: fx.Float32,
        f32_situ_linear_beta: fx.Float32,
        arg_sh_x: fx.Pointer,
        arg_sh_xs: fx.Pointer,
        arg_sh_w1: fx.Pointer,
        arg_sh_w1s: fx.Pointer,
        arg_sh_w2: fx.Pointer,
        arg_sh_w2s: fx.Pointer,
        arg_sh_a2: fx.Pointer,
        arg_sh_a2s: fx.Pointer,
        arg_sh_out: fx.Pointer,
        addr_router_w: fx.Int64,
        addr_router_b: fx.Int64,
        addr_router_n: fx.Int64,
        addr_norm_w: fx.Int64,
        addr_res_in: fx.Int64,
        addr_res_out: fx.Int64,
        addr_norm_s: fx.Int64,
        stream: fx.Stream,
    ):
        lds_holder = [None]
        meta1_holder = [None]
        ready1_holder = [None]
        meta2_holder = [None]
        ready2_holder = [None]
        common = dict(  # noqa: C408 - the builder's keyword names
            m_warp=1,
            n_warp=4,
            out_is_f16=0,
            a_is_fp4=1,
            n_experts=EPR,
            has_bias=0,
            cluster_n=1,
            cluster_m=1,
            next_stage_prefetch=0,
            num_waves_per_tensor_tdm=2,
            tdm_as_in_prologue=0,
            tdm_b_th=0,
            lds_soa_load_interleave=0,
            persistent_workers=G,
            rolled_drain=int(bool(MV1 or MV2)),
            a_preshuffled=0,
            m_align=0,
            explicit_tile=1,
            lds_base=lds_holder,
            raw_drain=True,
            defer_c_wait=False,
            tdm_snop=True,
            megakernel=True,
        )

        def pair(height, rep, mv1, mv2):
            # Both projections use the same height decision, hence the same
            # packed M16 intermediate and scale layout on every n-tile.
            first = build_gemm_a8w4_tdm_task(
                K=H,
                tile_m=height,
                tile_n=tile_n,
                tile_k=tile_k,
                num_buffers=min(num_buffers, max(1, H // tile_k)),
                stage1_act=stage1_act,
                stage1_quant_out=1,
                quant_wmma_rep=rep,
                enable_ep_scatter=0,
                ep_arena_handle=0,
                ep_combine_input_offset=0,
                ep_slot_stride_bytes=0,
                ep_destination_stride=0,
                ep_world_size=0,
                ep_quant_bits=0,
                row_major_ascale=1,
                a_row_stride_bytes=ROW,
                a_scale_row_stride_bytes=ROW,
                tile_meta=meta1_holder,
                a_ready=ready1_holder if (COMPACT or EARLY) else None,
                a_cache_modifier=0,
                c_cache_modifier=SCOPE_DEV,
                **_placed_kw(b_placed1, loc_group1),
                ep4_phase=2 if PHASE and SPLIT else int(PHASE),
                out_preshuffled=int(PREPACK_A2),
                **dict(common, tdm_b_th=TH1, mma_m_groups=mv1),
            )
            second = build_gemm_a8w4_tdm_task(
                K=I,
                tile_m=height,
                tile_n=tile_n2,
                tile_k=tile_k2,
                num_buffers=min(num_buffers2, max(1, I // tile_k2)),
                stage1_act=0,
                stage1_quant_out=0,
                quant_wmma_rep=1,
                enable_ep_scatter=1,
                ep_arena_handle=arena_handle,
                ep_combine_input_offset=off_comb_inp,
                ep_slot_stride_bytes=comb_slot_stride,
                ep_destination_stride=DEST_STRIDE,
                ep_world_size=npes,
                ep_quant_bits=0,
                row_major_ascale=0,
                a_row_stride_bytes=0,
                a_scale_row_stride_bytes=0,
                tile_meta=meta2_holder,
                a_ready=ready2_holder,
                # A at the default policy: only the m-tile's own GEMM2 units read
                # its a2 rows, after g1_ready, and the launch started with no line
                # of them cached.
                a_cache_modifier=0,
                scatter_cache_policy=SCOPE_SYS,
                defer_ep_wait=DEFER_SC,
                ep4_handoff=HANDOFF,
                ep4_phase=2 if PHASE and SPLIT else int(PHASE),
                **_placed_kw(b_placed2, loc_group2),
                **dict(
                    common,
                    lds_soa_load_interleave=int(lds_interleave2),
                    tdm_b_th=TH2,
                    mma_m_groups=mv2,
                    a_preshuffled=int(PREPACK_A2),
                ),
            )
            return first, second

        (g1_task, block, g1_name, _, lay1), (g2_task, block2, g2_name, _, lay2) = pair(
            TM, rep2, MV1, MV2
        )
        if block != 4 * WAVE or block2 != block:
            raise ValueError(f"expected 4-wave GEMM blocks, got {block}/{block2}")
        ARENA = max(int(lay1["arena"]), int(lay2["arena"]))
        g1h_task = g2h_task = None
        if HALF:
            rep_h = get_wmma_m_rep(TM // 2, int(tile_n2), 1, 4, "gemm2")
            (g1h_task, bh1, _, _, lh1), (g2h_task, bh2, _, _, lh2) = pair(
                TM // 2, rep_h, 0, 0
            )
            if bh1 != block or bh2 != block:
                raise ValueError("EP4 half-height GEMMs need the same CTA")
            ARENA = max(ARENA, lh1["arena"], lh2["arena"])
            if HANDOFF:
                for lay in (lay1, lay2, lh1, lh2):
                    if lay["prologue_stages"] != 2 or 2 * lay["pitch"] > 108544:
                        raise ValueError("GEMM prologue overlaps the live EP scatter")
                if lay2["c_ep_off"] + 32 * 528 < 108544 or lh2["c_ep_off"] < 108544:
                    raise ValueError("EP scatter hand-off starts below the prologue")
        # LDS beyond the GEMM arena: broadcast words, then per expert the
        # plan's inclusive m-tile end, CTA 0's replica counts and the plan's
        # row count, a dword each.
        BC_B = 64
        # STREAM packs the row counts into the m-tile ends and keeps CTA 0's
        # replica counts in its dispatch scratch.
        PLAN_B = (1 if STREAM else 3) * EPR_PAD * 4
        CTRL_B = BC_B + PLAN_B
        if (
            COMPACT
            and compact_scratch_bytes(npes=npes, experts_per_rank=EPR) + split_extra
            > ARENA
        ):
            raise ValueError("compact's dispatch LDS does not fit the GEMM arena")
        # STREAM: a producer's ring, mailboxes and segment table share the
        # GEMM arena, which grows to hold them.
        ARENA_LDS = max(ARENA, PROD_LDS) if STREAM else ARENA
        if SPLIT:
            ARENA_LDS = max(ARENA_LDS, shard["lds"])
        sh_up = sh_down = None
        sh_sfx = "_shadd" if external_add else ""
        if SE:
            sh_up, sh_down, sh_sfx, sh_arena = shared.build_shared_tasks(
                experts=SE,
                hidden=H,
                inter=SI,
                lds_holder=lds_holder,
                tile=SH_TILE,
                swiglu_limit=SH_LIMIT,
                swiglu_oai=SH_OAI,
                w_scale_1x32=SH_W1X32,
            )
            sh_sfx += f"c{SH_NCTA}" + ("p" if SH_PLACE else "")
            ARENA_LDS = max(ARENA_LDS, sh_arena)
        if int(ctas_per_cu) * (((ARENA_LDS + CTRL_B) + 2047) // 2048 * 2048) > 327680:
            raise ValueError(
                f"{ctas_per_cu} CTAs of {ARENA_LDS + CTRL_B} B LDS do not fit one CU"
            )
        kname = (
            ("mega_compact" if COMPACT else "mega_slots")
            + f"_w{G}_r{rank}of{npes}_c{CAP if not COMPACT else MT_CAP * TM}"
            + knob_sfx
            + sh_sfx
            + f"__{g1_name}__{g2_name}"
        )
        # Keep the separate-kernel launcher in this cache key's dependency set.
        _ = launch_gemm_a8w4_tdm

        lctx = KCtx(
            static,
            g1_task=g1_task,
            g2_task=g2_task,
            g1h_task=g1h_task,
            g2h_task=g2h_task,
            meta1_holder=meta1_holder,
            ready1_holder=ready1_holder,
            meta2_holder=meta2_holder,
            ready2_holder=ready2_holder,
            sh_up=sh_up,
            sh_down=sh_down,
        )

        @flyc.kernel(name=kname, known_block_size=[block, 1, 1])
        def kernel(
            arg_a2: fx.Pointer,
            arg_disp: fx.Pointer,
            arg_disp_scale: fx.Pointer,
            arg_w1: fx.Pointer,
            arg_w1_scale: fx.Pointer,
            arg_a2_scale: fx.Pointer,
            arg_w2: fx.Pointer,
            arg_w2_scale: fx.Pointer,
            arg_rowmap: fx.Pointer,
            arg_loc1: fx.Pointer,
            arg_loc2: fx.Pointer,
            arena: fx.Int64,
            addr_x: fx.Int64,
            addr_ids: fx.Int64,
            addr_wts: fx.Int64,
            addr_out: fx.Int64,
            addr_ctl: fx.Int64,
            i32_tok: fx.Int32,
            i32_rows: fx.Int32,
            addr_route: fx.Int64,
            f32_swiglu_limit: fx.Float32,
            f32_situ_beta: fx.Float32,
            f32_situ_linear_beta: fx.Float32,
            arg_sh_x: fx.Pointer,
            arg_sh_xs: fx.Pointer,
            arg_sh_w1: fx.Pointer,
            arg_sh_w1s: fx.Pointer,
            arg_sh_w2: fx.Pointer,
            arg_sh_w2s: fx.Pointer,
            arg_sh_a2: fx.Pointer,
            arg_sh_a2s: fx.Pointer,
            arg_sh_out: fx.Pointer,
            addr_router_w: fx.Int64,
            addr_router_b: fx.Int64,
            addr_router_n: fx.Int64,
            addr_norm_w: fx.Int64,
            addr_res_in: fx.Int64,
            addr_res_out: fx.Int64,
            addr_norm_s: fx.Int64,
        ):
            tid = fx.Int32(fx.thread_idx.x)
            lane = tid & fx.Int32(WAVE - 1)
            wave = _uniform(tid >> fx.Int32(5))
            bid = fx.Int32(fx.block_idx.x)
            is_t0 = tid == fx.Int32(0)

            if const_expr(EP4):
                # The inlined persistent GEMMs skip their own entry prefetch.
                if const_expr(INST_PREFETCH):
                    prefetch_kernel_code(block // WAVE)
                fx.rocdl.disable_xdl_arb_stall()
            smem = fx.SharedAllocator(static=False)
            arena_ptr = smem.allocate(ARENA_LDS, 128)._ptr
            lds_holder[0] = arena_ptr
            ctrl_ptr = smem.allocate(CTRL_B, 16)._ptr
            bc = fx.Int32(
                arith.index_cast(T.i32, fx.index_cast(T.index, fx.ptrtoint(ctrl_ptr)))
            )
            lds_end = bc + fx.Int32(BC_B)
            lds_cnt = lds_end + fx.Int32(EPR_PAD * 4)
            lds_rows = lds_cnt + fx.Int32(EPR_PAD * 4)
            # compact's dispatch scratch in the GEMM arena (CTA 0's X1 matrix,
            # send table and receive counts), unused once GEMM items start.
            ar = fx.Int32(
                arith.index_cast(T.i32, fx.index_cast(T.index, fx.ptrtoint(arena_ptr)))
            )
            l_m = ar
            l_sb = ar + fx.Int32(npes * SEGS_PAD * 4)
            l_rc = l_sb + fx.Int32(SEGS_PAD * 4)
            l_st = l_rc + fx.Int32(table_words * 4)
            l_scan = l_st + fx.Int32(table_words * 4)
            if const_expr(STREAM):
                lds_cnt = l_scan + fx.Int32(scan_bytes)

            win = cco.CachedWindow(arena)
            win_base = win.base
            win_stride = win.stride
            kc = KCtx(
                lctx,
                tid=tid,
                lane=lane,
                wave=wave,
                bid=bid,
                is_t0=is_t0,
                bc=bc,
                lds_end=lds_end,
                lds_cnt=lds_cnt,
                lds_rows=lds_rows,
                ar=ar,
                l_m=l_m,
                l_sb=l_sb,
                l_rc=l_rc,
                l_st=l_st,
                l_scan=l_scan,
                win_base=win_base,
                win_stride=win_stride,
                arg_a2=arg_a2,
                arg_disp=arg_disp,
                arg_disp_scale=arg_disp_scale,
                arg_w1=arg_w1,
                arg_w1_scale=arg_w1_scale,
                arg_a2_scale=arg_a2_scale,
                arg_w2=arg_w2,
                arg_w2_scale=arg_w2_scale,
                arg_rowmap=arg_rowmap,
                loc1=(arg_loc1,),
                loc2=(arg_loc2,),
                arena=arena,
                addr_x=addr_x,
                addr_ids=addr_ids,
                addr_wts=addr_wts,
                addr_out=addr_out,
                addr_ctl=addr_ctl,
                i32_tok=i32_tok,
                i32_rows=i32_rows,
                addr_route=addr_route,
                addr_router=(addr_router_w, addr_router_b, addr_router_n),
                addr_norm=(addr_norm_w, addr_res_in, addr_res_out, addr_norm_s),
                f32_swiglu_limit=f32_swiglu_limit,
                f32_situ_beta=f32_situ_beta,
                f32_situ_linear_beta=f32_situ_linear_beta,
                sh_args=(
                    arg_sh_x,
                    arg_sh_xs,
                    arg_sh_w1,
                    arg_sh_w1s,
                    arg_sh_w2,
                    arg_sh_w2s,
                    arg_sh_a2,
                    arg_sh_a2s,
                    arg_sh_out,
                ),
            )
            if const_expr(PHASE):
                # Skip the ordinary table. The two compact tables following
                # it have one 16-byte entry per layout column and expert.
                kc.phase1 = fx.Int64(fx.ptrtoint(arg_loc1)) + fx.Int64(EPR * 9 * 32)
                kc.phase2 = fx.Int64(fx.ptrtoint(arg_loc2)) + fx.Int64(EPR * 10 * 32)
            protocol.bind_base(kc)
            peer_va = kc.peer_va

            my_ctl = peer_va(rank, off_ctl)
            rsrc_ctl = create_buffer_resource_from_addr(
                addr_ctl, num_records_bytes=4 * CTL_WORDS
            )
            rsrc_actl = create_buffer_resource_from_addr(
                my_ctl, num_records_bytes=CTL_ARENA_B
            )
            tok = fx.Int32(i32_tok)
            kc.rsrc_ctl, kc.rsrc_actl, kc.tok = rsrc_ctl, rsrc_actl, tok
            kc.gen, kc.par, kc.tag16 = protocol.start(kc)
            protocol.bind_protocol(kc)
            if const_expr(SE):
                shared.bind(kc)

            # ======================== 1. DISPATCH ========================
            rsrc_x = create_buffer_resource_from_addr(addr_x)
            rsrc_ids = create_buffer_resource_from_addr(addr_ids)
            rsrc_wts = create_buffer_resource_from_addr(addr_wts)
            wave_gid = bid * fx.Int32(4) + wave
            n_mine = fx.Int32(0)
            n_routes = tok * fx.Int32(K)
            kc.rsrc_x, kc.rsrc_ids, kc.rsrc_wts = rsrc_x, rsrc_ids, rsrc_wts
            kc.wave_gid = wave_gid
            if const_expr(STREAM):
                lay_s = st_kw["ST_LAY"]
                kc.addr_send = addr_route + fx.Int64(lay_s["send"])
                kc.addr_segt = addr_route + fx.Int64(lay_s["segt"])
                kc.addr_tsrc = addr_route + fx.Int64(lay_s["tsrc"])
                kc.addr_wire = addr_route + fx.Int64(lay_s["wire"])
                kc.is_prod = (bid >= fx.Int32(1)) & (bid <= fx.Int32(st_kw["P"]))
            if const_expr(COMPACT):
                n_mine = dispatch_compact.produce(kc, n_mine, n_routes)
            else:
                if const_expr(bool(route)):
                    router.partials(kc)
                if const_expr(GROUP_RESERVE):
                    dispatch_slots.reserve_grouped(kc, n_routes)
                elif const_expr(BATCH_RESERVE):
                    dispatch_slots.reserve_batches(kc, n_routes)
                n_mine, n_routes = dispatch_slots.produce(kc, n_mine)
            if const_expr(BATCH_RESERVE):
                # Nonempty batches already signalled from their histogram
                # CTAs. Idle and oversized sources use the ordinary fence.
                if (n_routes == fx.Int32(0)) | (
                    n_routes > fx.Int32(G * protocol.GATE_STRIDE)
                ):
                    dispatch_slots.signal_reserved(kc, n_mine, n_routes)
            elif const_expr(EARLY and not GROUP_RESERVE):
                dispatch_slots.signal_reserved(kc, n_mine, n_routes)
            if const_expr(not STREAM):
                protocol.publish_produced(kc, n_mine, n_routes)
                if const_expr(bool(route)):
                    router.rearm(kc)
            if const_expr(SE):
                sh_work, sh_pair = kc.sh_work, kc.sh_pair
                planned = fx.Int32(0)
                if const_expr(SH_NCTA):
                    # The shared CTA set runs them first, beside the GEMM
                    # items of the others.
                    if bid >= fx.Int32(G - SH_NCTA):
                        if const_expr(SH_PAIRED):
                            sh_pair()
                        else:
                            sh_work(False)
                        planned = fx.Int32(1)
                else:
                    # Every CTA but 0 (it lays the plan out) while the plan
                    # is pending.
                    if bid != fx.Int32(0):
                        planned = sh_work(True)
                kc.sh_planned = planned
            if const_expr(GROUP_RESERVE and PHASE and G == 512):
                dispatch_slots.prefetch_iod_w1(kc, n_routes, 2)
            elif const_expr(PREF_B):
                dispatch_slots.prefetch_w1(kc)
            n_mt = protocol.plan(kc)
            if const_expr(SPLIT and COPY_OK):
                dispatch_compact.copy_shard(kc)
            n2_done, total_units = protocol.gemm_queue(kc, n_mt)
            protocol.close(kc, n2_done, total_units)
            if const_expr(SE and not SH_PAIRED):
                # The shared items left once this CTA's GEMM units closed.
                sh_work(False)
            if const_expr(bool(next_norm)):
                norm.reduce_norm(kc)
            else:
                protocol.reduce(kc)

        kernel(
            arg_a2,
            arg_disp,
            arg_disp_scale,
            arg_w1,
            arg_w1_scale,
            arg_a2_scale,
            arg_w2,
            arg_w2_scale,
            arg_rowmap,
            arg_loc1,
            arg_loc2,
            arena,
            addr_x,
            addr_ids,
            addr_wts,
            addr_out,
            addr_ctl,
            i32_tok,
            i32_rows,
            addr_route,
            f32_swiglu_limit,
            f32_situ_beta,
            f32_situ_linear_beta,
            arg_sh_x,
            arg_sh_xs,
            arg_sh_w1,
            arg_sh_w1s,
            arg_sh_w2,
            arg_sh_w2s,
            arg_sh_a2,
            arg_sh_a2s,
            arg_sh_out,
            addr_router_w,
            addr_router_b,
            addr_router_n,
            addr_norm_w,
            addr_res_in,
            addr_res_out,
            addr_norm_s,
            value_attrs={"rocdl.waves_per_eu": str(WPE)} if WPE else {},
        ).launch(grid=(G, 1, 1), block=(block, 1, 1), stream=stream)

    launch.compile_hints = dict(launch_gemm_a8w4_tdm.compile_hints)
    return launch
