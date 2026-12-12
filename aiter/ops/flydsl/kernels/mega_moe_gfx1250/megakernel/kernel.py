# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Build one resident kernel for compact dispatch, both GEMMs and P2P scatter."""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import arith
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.buffer_ops import (
    create_buffer_resource_from_addr,
)
from aiter.ops.flydsl.kernels.mxfp4_preshuffle_gfx1250_tdm import (
    build_gemm_a8w4_tdm_task,
    launch_gemm_a8w4_tdm,
)

from ..config import _WAVE_SIZE as WAVE
from ..s1f_stage1 import (
    _uniform,
)
from . import dispatch_compact, protocol
from .protocol import (
    FLAG_SPAN,
    NOW_HZ,
    POLL_SLEEP,
    RED_ELEMS,
    TALLY_CHUNK,
    TALLY_MAX,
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
    tile_m=128,
    tile_n=256,
    tile_k=256,
    num_buffers=3,
    tile_n2=256,
    tile_k2=128,
    num_buffers2=3,
    ctas_per_cu=2,
    mt_cap=None,
    producers=128,
):
    """One resident kernel: compact dispatch, both GEMMs, P2P scatter and reduce."""
    from .config import STREAM_MAX_TOKENS

    if WAVE != 32:
        raise ValueError("the native STREAM kernel requires gfx1250 wave32")
    H, I = int(model_dim), int(inter_dim)
    E, EPR, K = int(experts), int(experts_per_rank), int(topk)
    TM, G = int(tile_m), int(workers)
    CAP, ROW = int(cap), int(row_stride)
    assert (npes, H, I, EPR, K) == (4, 7168, 2048, 65, 9)
    assert 4096 <= int(max_tok_per_rank) <= STREAM_MAX_TOKENS
    assert (TM, G, ctas_per_cu, stage1_act) == (128, 512, 2, 1)
    assert (tile_n, tile_k, num_buffers, tile_n2, tile_k2, num_buffers2) == (
        256,
        256,
        3,
        256,
        128,
        3,
    )
    assert CAP % TM == 0 and E == npes * EPR and ROW % 16 == 0
    COMPACT = STREAM = APRE = NATIVE_TDM_DEFAULTS = True
    EARLY = SCATTER_ASYNC = 0
    DEFER_SC = 1
    RED_B64 = int(int(max_tok_per_rank) * K * int(comb_slot_stride) > (1 << 31))
    RED_UN = 2
    PAYLOAD, NG = H // 2, H // 32 // WAVE
    EPR_PAD = epr_pad(EPR)
    EPR_CH = EPR_PAD // WAVE
    SRC_OFF = src_off(EPR)
    CF_OFF = SRC_OFF + FLAG_SPAN
    MT_PER_E = CAP // TM
    MT_CAP = int(mt_cap)
    N1, NT1, NT2 = 2 * I, 2 * I // tile_n, H // tile_n2
    DEST_STRIDE = int(max_tok_per_rank) * K
    RED_CH = H // RED_ELEMS
    _lay = ctl_layout(
        experts_per_rank=EPR, mt_cap=MT_CAP, workers=G, npes=npes, compact=True
    )
    CTL_WORDS = _lay["words"]
    PLAN_W, PLAN_SLOT = _lay["plan"], _lay["plan_slot"]
    GATE_P, GATE_C, GATE_S, GATE_R = (
        _lay[n] for n in ("gate_p", "gate_c", "gate_s", "gate_r")
    )
    REP_W = EPR_CH
    SEGS_PAD = segs_pad(npes=npes, experts_per_rank=EPR)
    SEG_CNT_W = _lay["seg_cnt"]
    MAXR = int(max_tok_per_rank) * K
    T_MAX = min(TALLY_MAX, G - 1)
    ROLE_G2_PER_XCC, ROLE_G1_HELP_G2 = 32, 1
    from .config import STREAM_FLAG_M, STREAM_RUN_ROWS, stream_flag_rel, stream_layout
    from .stream_producer import s1f_producer_lds

    FM, P = STREAM_FLAG_M, int(producers)
    SUB = TM // FM
    TILE_CAP = (CAP + FM - 1) // FM
    lay_s = stream_layout(
        npes=npes,
        experts_per_rank=EPR,
        max_tok_per_rank=max_tok_per_rank,
        row=ROW,
        tile_cap=TILE_CAP,
        inverse_rows=int(max_tok_per_rank) * K,
    )
    mb = s1f_producer_lds(run_rows=STREAM_RUN_ROWS, row_stride=ROW)
    TBL_OFF = (mb["end"] + 127) // 128 * 128
    NPOS2 = lay_s["npos"]
    st_kw = dict(  # noqa: C408 - KCtx fields
        ROLE_G2_PER_XCC=ROLE_G2_PER_XCC,
        ROLE_G1_HELP_G2=ROLE_G1_HELP_G2,
        READY_MIX=0,
        XQ=1,
        NXCC=8,
        GMX=32,
        GM2=32,
        FM=FM,
        FSH=6,
        SUB=SUB,
        P=P,
        RBK=8,
        R_RUN=STREAM_RUN_ROWS,
        TILE_CAP=TILE_CAP,
        FLAG_OFF=off_ctl + stream_flag_rel(npes=npes, experts_per_rank=EPR),
        SEGCAP=int(max_tok_per_rank),
        SEND_N=lay_s["send_n"],
        NPOS=npes * EPR,
        NPOS2=NPOS2,
        SF=1,
        TBL_OFF=TBL_OFF,
        WIRE_B=int(max_tok_per_rank) * ROW,
        ST_LAY=lay_s,
    )
    PROD_LDS = TBL_OFF + (4 * NPOS2 + 32) * 4
    CTL_ARENA_B = ctl_arena_bytes(npes=npes, experts_per_rank=EPR)
    from aiter.ops.flydsl.grouped_moe_gfx1250 import get_wmma_m_rep

    rep2 = get_wmma_m_rep(TM, tile_n2, 1, 4, "gemm2")
    TIMEOUT_TICKS = int(TIMEOUT_S * NOW_HZ)
    WPE = int(ctas_per_cu)

    # The kernel's build constants, for the protocol and the dispatch phases.
    static = KCtx(
        CAP=CAP,
        CF_OFF=CF_OFF,
        COMPACT=COMPACT,
        CONTIG_R=NATIVE_TDM_DEFAULTS,
        SCATTER_ASYNC=SCATTER_ASYNC,
        DEFER_SC=DEFER_SC,
        DEST_STRIDE=DEST_STRIDE,
        E=E,
        EARLY=EARLY,
        EPR=EPR,
        EPR_CH=EPR_CH,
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
        NT1=NT1,
        NT2=NT2,
        PAYLOAD=PAYLOAD,
        PLAN_SLOT=PLAN_SLOT,
        PLAN_W=PLAN_W,
        POLL_SL=POLL_SLEEP,
        RED_CH=RED_CH,
        RED_UN=RED_UN,
        RED_B64=RED_B64,
        REP_W=REP_W,
        ROW=ROW,
        SEGS_PAD=SEGS_PAD,
        SEG_CNT_W=SEG_CNT_W,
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
        **st_kw,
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
        stream: fx.Stream,
    ):
        lds_holder = [None]
        meta1_holder = [None]
        ready1_holder = [None]
        meta2_holder = [None]
        ready2_holder = [None]
        g2_queue_tail_holder = [None]
        common = dict(  # noqa: C408 - the builder's keyword names
            native_stream=1,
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
            rolled_drain=0,
            m_align=0,
            explicit_tile=1,
            # Independent three-round acceptance retained the TDM address
            # preparation for this native APRE profile. Other layouts opt out.
            lds_base=lds_holder,
            raw_drain=True,
            defer_c_wait=False,
            tdm_snop=True,
        )
        g1_task, block, _, _, lay1 = build_gemm_a8w4_tdm_task(
            K=H,
            tile_m=TM,
            tile_n=tile_n,
            tile_k=tile_k,
            num_buffers=min(num_buffers, max(1, H // tile_k)),
            stage1_act=stage1_act,
            # The accepted first-use schedule belongs to this native TDM
            # profile. Explicit serpentine/reuse opt-outs keep it off.
            stage1_quant_out=1,
            quant_wmma_rep=rep2,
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
            a_preshuffled=0,
            out_preshuffled=int(APRE),
            **common,
        )
        g2_task, block2, _, _, lay2 = build_gemm_a8w4_tdm_task(
            K=I,
            tile_m=TM,
            tile_n=tile_n2,
            tile_k=tile_k2,
            num_buffers=min(num_buffers2, max(1, I // tile_k2)),
            stage1_act=0,
            native_task_join_ready=(
                g2_queue_tail_holder if NATIVE_TDM_DEFAULTS else None
            ),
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
            a_preshuffled=int(APRE),
            **common,
        )
        if block != 4 * WAVE or block2 != block:
            raise ValueError(f"expected 4-wave GEMM blocks, got {block}/{block2}")
        ARENA = max(int(lay1["arena"]), int(lay2["arena"]))
        # LDS beyond the GEMM arena: broadcast words, then per expert the
        # plan's inclusive m-tile end, CTA 0's replica counts and the plan's
        # row count, a dword each.
        BC_B = 64
        # STREAM packs the row counts into the m-tile ends and keeps CTA 0's
        # replica counts in its dispatch scratch.
        PLAN_B = (1 if STREAM else 3) * EPR_PAD * 4
        CTRL_B = BC_B + PLAN_B
        if COMPACT and compact_scratch_bytes(npes=npes, experts_per_rank=EPR) > ARENA:
            raise ValueError("compact's dispatch LDS does not fit the GEMM arena")
        # STREAM: a producer's ring, mailboxes and segment table share the
        # GEMM arena, which grows to hold them.
        ARENA_LDS = max(ARENA, PROD_LDS) if STREAM else ARENA
        if int(ctas_per_cu) * (((ARENA_LDS + CTRL_B) + 2047) // 2048 * 2048) > 327680:
            raise ValueError(
                f"{ctas_per_cu} CTAs of {ARENA_LDS + CTRL_B} B LDS do not fit one CU"
            )
        kname = (
            f"mega_compact_stream_r{rank}of{npes}_h{H}_i{I}_m{TM}_w{G}_c{MT_CAP * TM}"
        )
        # Keep the separate-kernel launcher in this cache key's dependency set.

        lctx = KCtx(
            static,
            G2_BOOTSTRAP_G1=NATIVE_TDM_DEFAULTS,
            G2_NQUEUES=4 if NATIVE_TDM_DEFAULTS else 1,
            G2_QUEUE_JOIN_FUSED=NATIVE_TDM_DEFAULTS,
            g2_queue_tail_holder=g2_queue_tail_holder,
            g1_task=g1_task,
            g2_task=g2_task,
            meta1_holder=meta1_holder,
            ready1_holder=ready1_holder,
            meta2_holder=meta2_holder,
            ready2_holder=ready2_holder,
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
        ):
            tid = fx.Int32(fx.thread_idx.x)
            lane = tid & fx.Int32(WAVE - 1)
            wave = _uniform(tid >> fx.Int32(5))
            bid = fx.Int32(fx.block_idx.x)
            is_t0 = tid == fx.Int32(0)

            smem = fx.SharedAllocator(static=False)
            arena_ptr = smem.allocate(ARENA_LDS, 128)._ptr
            lds_holder[0] = arena_ptr
            ctrl_ptr = smem.allocate(CTRL_B, 16)._ptr
            bc = fx.Int32(
                arith.index_cast(T.i32, fx.index_cast(T.index, fx.ptrtoint(ctrl_ptr)))
            )
            lds_end = bc + fx.Int32(BC_B)
            lds_cnt = lds_end + fx.Int32(EPR_PAD * 4)
            # compact's dispatch scratch in the GEMM arena (CTA 0's X1 matrix,
            # send table and receive counts), unused once GEMM items start.
            ar = fx.Int32(
                arith.index_cast(T.i32, fx.index_cast(T.index, fx.ptrtoint(arena_ptr)))
            )
            l_m = ar
            l_sb = ar + fx.Int32(npes * SEGS_PAD * 4)
            l_rc = l_sb + fx.Int32(SEGS_PAD * 4)
            l_st = l_rc + fx.Int32(EPR_PAD * 4)
            l_scan = l_st + fx.Int32(EPR_PAD * 4)
            lds_cnt = l_scan + fx.Int32(64)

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
                addr_wts=addr_wts,
                addr_out=addr_out,
                addr_ctl=addr_ctl,
                i32_rows=i32_rows,
                addr_route=addr_route,
                f32_swiglu_limit=f32_swiglu_limit,
            )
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

            # ======================== 1. DISPATCH ========================
            rsrc_x = create_buffer_resource_from_addr(addr_x)
            rsrc_ids = create_buffer_resource_from_addr(addr_ids)
            rsrc_wts = create_buffer_resource_from_addr(addr_wts)
            wave_gid = bid * fx.Int32(4) + wave
            n_routes = tok * fx.Int32(K)
            kc.rsrc_x, kc.rsrc_ids, kc.rsrc_wts = rsrc_x, rsrc_ids, rsrc_wts
            kc.wave_gid = wave_gid
            lay_s = st_kw["ST_LAY"]
            kc.addr_send = addr_route + fx.Int64(lay_s["send"])
            kc.addr_segt = addr_route + fx.Int64(lay_s["segt"])
            kc.addr_tsrc = addr_route + fx.Int64(lay_s["tsrc"])
            kc.addr_wire = addr_route + fx.Int64(lay_s["wire"])
            from ...tensor_shim import ptr_buf_tensor

            kc.compactr_inv = ptr_buf_tensor(
                addr_route + fx.Int64(lay_s["inv"]),
                fx.Int32,
                n=lay_s["inverse_rows"],
                num_records_bytes=lay_s["inverse_rows"] * 4,
            )
            kc.compactr_rbase = ptr_buf_tensor(
                addr_route + fx.Int64(lay_s["rbase"]),
                fx.Int32,
                n=npes * EPR,
                num_records_bytes=npes * EPR * 4,
            )
            kc.is_prod = (bid >= fx.Int32(1)) & (bid <= fx.Int32(st_kw["P"]))
            dispatch_compact.produce(kc, n_routes)
            n_mt = protocol.plan(kc)
            n2_done, total_units = protocol.gemm_queue(kc, n_mt)
            protocol.close(kc, n2_done, total_units)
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
            value_attrs={"rocdl.waves_per_eu": str(WPE)} if WPE else {},
        ).launch(grid=(G, 1, 1), block=(block, 1, 1), stream=stream)

    launch.compile_hints = dict(launch_gemm_a8w4_tdm.compile_hints)
    return launch
