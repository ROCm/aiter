# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Bind the EP4 stream to a symmetric window and one launch device."""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
import torch
from flydsl.expr import const_expr

from ...buffer_ops import create_buffer_resource_from_addr
from ...gemm_common_gfx1250 import INST_PREFETCH, prefetch_kernel_code
from ...mxfp4_preshuffle_gfx1250_tdm import (
    build_gemm_a8w4_tdm_task,
    launch_gemm_a8w4_tdm,
)
from ...tensor_shim import _preload_compiled, _run_compiled, ptr_arg
from ..compact_plan import compact_row_capacity
from ..config import _WAVE_SIZE
from ..s1f_stage1 import _uniform, s1f_producer_lds
from . import (
    EXPERTS,
    FLAG_BYTES,
    FLAG_ROWS,
    FLAGS_OFFSET,
    HIDDEN,
    INTER,
    LOCAL,
    PLANES,
    PRODUCERS,
    TILE_M,
    TOPK,
    WIRE,
    WORKERS,
    WORLD,
    dispatch,
    protocol,
)
from .protocol import KCtx


def _aligned(size):
    return (size + 255) // 256 * 256


def _storage(config, arena):
    """Local counter offsets are dwords; data-plane offsets are bytes."""
    rows = compact_row_capacity(
        max_recv=config.max_recv, topk=TOPK, experts_per_rank=LOCAL, tile_m=TILE_M
    )
    tokens = config.max_tokens_per_rank
    max_routes = tokens * TOPK
    flags = rows // FLAG_ROWS
    stride = config.combine_slot_stride_for(0)
    # Every 16-byte masked access has a bounded descriptor. A segment
    # may hold every route, including repeated ids in a token's list.
    send_capacity = EXPERTS * max_routes
    assert send_capacity * 16 < 1 << 31 and rows < 1 << 24
    assert arena.size("disp_out") >= rows * WIRE
    assert arena.size("ep_rowmap") >= (rows + 1) * 8
    assert arena.size("comb_inp") >= stride * max_routes
    flag_offset = arena.offset("ep4_stream") + FLAGS_OFFSET
    base = flag_offset + FLAG_BYTES * flags
    assert base % 256 == 0
    assert base + FLAG_BYTES + sum(PLANES) <= arena.offset("ep4_stream") + arena.size(
        "ep4_stream"
    )
    chunks = tuple(size // (30 * 4 * 4) for size in PLANES)
    widths = (3072, 768, 3072, 384)
    assert all(
        chunk % width == 0 and chunk * 480 == size
        for chunk, width, size in zip(chunks, widths, PLANES)
    )
    shard = {
        "base": base,
        "sizes": PLANES,
        "chunks": chunks,
        "widths": widths,
        "offsets": tuple(FLAG_BYTES + sum(PLANES[:i]) for i in range(4)),
        "positions": tuple(sum(chunks[:i]) for i in range(4)),
        "lds": 4 * sum(chunks),
    }
    plan = protocol.CTL_G1 + rows // TILE_M * protocol.G1_STRIDE
    gate = plan + protocol.PLAN_REPS * protocol.PLAN_SLOT
    gate_words = WORKERS * protocol.GATE_STRIDE
    hist = gate + 3 * gate_words
    words = hist + EXPERTS * protocol.SEG_STRIDE
    seg = _aligned(send_capacity * 4)
    table_bytes = (dispatch.NPOS2 * 4 + 32) * 4
    masks = _aligned(seg + table_bytes)
    wire = _aligned(masks + flags * 4)
    ring = s1f_producer_lds(run_rows=dispatch.R, row_stride=WIRE)
    table_lds = _aligned(ring["end"])
    return KCtx(
        rank=config.rank,
        rows=rows,
        max_routes=max_routes,
        send_capacity=send_capacity,
        packed_reps=64 if max_routes * WORLD <= 65535 else 0,
        wide_combine=max_routes * stride >= 1 << 31,
        comb_slot_stride=stride,
        off_ctl=arena.offset("ep4_stream"),
        off_disp=arena.offset("disp_out"),
        off_rowmap=arena.offset("ep_rowmap"),
        off_comb_inp=arena.offset("comb_inp"),
        flag_offset=flag_offset,
        flag_count=flags,
        shard=shard,
        plan_offset=plan,
        combine_gate=gate,
        plan_gate=gate + gate_words,
        producer_gate=gate + 2 * gate_words,
        hist_offset=hist,
        words=words,
        segment_table=seg,
        source_masks=masks,
        wire=wire,
        wire_bytes=tokens * WIRE,
        table_lds=table_lds,
        producer_lds=table_lds + table_bytes,
    )


def _make_launch(cfg, handle):
    """Inline the existing grouped GEMM's two projections at M128 and M64."""
    rank, rows = cfg.rank, cfg.rows
    off_ctl, off_combine = cfg.off_ctl, cfg.off_comb_inp
    max_routes, stride = cfg.max_routes, cfg.comb_slot_stride
    segment_table, source_masks, wire = cfg.segment_table, cfg.source_masks, cfg.wire
    ctrl_bytes = cfg.words * 4
    scratch = max(cfg.producer_lds, cfg.shard["lds"])

    @flyc.jit
    def launch(
        a2: fx.Pointer,
        a1: fx.Pointer,
        s1: fx.Pointer,
        w1: fx.Pointer,
        sw1: fx.Pointer,
        s2: fx.Pointer,
        w2: fx.Pointer,
        sw2: fx.Pointer,
        rowmap: fx.Pointer,
        window: fx.Int64,
        x: fx.Int64,
        ids: fx.Int64,
        weights: fx.Int64,
        out: fx.Int64,
        ctl: fx.Int64,
        tokens: fx.Int32,
        routing: fx.Int64,
        stream: fx.Stream,
    ):
        holder, m1, m2, a_ready, g1_ready = [None], [None], [None], [None], [None]

        def build(m, second):
            # W1 consumes the dispatch wire. W2 consumes packed A2, with
            # the M16 e8m0 grouping produced by this same tile height.
            return build_gemm_a8w4_tdm_task(
                K=INTER if second else HIDDEN,
                tile_m=m,
                tile_n=256,
                tile_k=256,
                m_warp=1,
                n_warp=4,
                out_is_f16=0,
                num_buffers=3,
                a_is_fp4=1,
                n_experts=LOCAL,
                stage1_act=0 if second else 1,
                has_bias=0,
                stage1_quant_out=0 if second else 1,
                quant_wmma_rep=1 if second else m // 16,
                cluster_n=1,
                cluster_m=1,
                next_stage_prefetch=0,
                num_waves_per_tensor_tdm=2,
                tdm_as_in_prologue=0,
                tdm_b_th=0,
                enable_ep_scatter=int(second),
                ep_arena_handle=handle if second else 0,
                ep_combine_input_offset=off_combine if second else 0,
                ep_slot_stride_bytes=stride if second else 0,
                ep_destination_stride=max_routes if second else 0,
                ep_world_size=WORLD if second else 0,
                ep_quant_bits=0,
                row_major_ascale=0 if second else 1,
                a_row_stride_bytes=0 if second else WIRE,
                a_scale_row_stride_bytes=0 if second else WIRE,
                lds_soa_load_interleave=0,
                persistent_workers=WORKERS,
                rolled_drain=0,
                a_preshuffled=int(second),
                out_preshuffled=not second,
                m_align=0,
                explicit_tile=1,
                lds_base=holder,
                a_ready=g1_ready if second else a_ready,
                tile_meta=m2 if second else m1,
                raw_drain=True,
                tdm_snop=True,
                ep4_stream=True,
            )

        g1, block, name1, _, one = build(TILE_M, False)
        g2, b2, name2, _, two = build(TILE_M, True)
        g1h, bh1, _, _, half1 = build(TILE_M // 2, False)
        g2h, bh2, _, _, half2 = build(TILE_M // 2, True)
        if block != 4 * _WAVE_SIZE or (b2, bh1, bh2) != (block, block, block):
            raise ValueError("EP4 stream requires four wave32 waves per block")
        lds_bytes = max(
            scratch, one["arena"], two["arena"], half1["arena"], half2["arena"]
        )
        # Every CTA must be resident: 4 waves, 2 CTAs/CU. The 64-byte
        # broadcast header and 128 inclusive endpoints survive every task.
        private = 64 + 128 * 4
        if 2 * ((lds_bytes + private + 2047) // 2048 * 2048) > 327680:
            raise ValueError("EP4 stream exceeds its two-CTA residency budget")
        ctx = KCtx(
            cfg,
            g1_task=g1,
            g2_task=g2,
            g1h_task=g1h,
            g2h_task=g2h,
            meta1_holder=m1,
            meta2_holder=m2,
            ready1_holder=a_ready,
            ready2_holder=g1_ready,
        )
        name = f"mega_ep4_stream_r{rank}_t{max_routes // TOPK}__{name1}__{name2}"
        _ = launch_gemm_a8w4_tdm

        @flyc.kernel(name=name, known_block_size=[block, 1, 1])
        def kernel(
            a2: fx.Pointer,
            a1: fx.Pointer,
            s1: fx.Pointer,
            w1: fx.Pointer,
            sw1: fx.Pointer,
            s2: fx.Pointer,
            w2: fx.Pointer,
            sw2: fx.Pointer,
            rowmap: fx.Pointer,
            window: fx.Int64,
            x: fx.Int64,
            ids: fx.Int64,
            weights: fx.Int64,
            out: fx.Int64,
            ctl: fx.Int64,
            tokens: fx.Int32,
            routing: fx.Int64,
        ):
            tid, bid = fx.Int32(fx.thread_idx.x), fx.Int32(fx.block_idx.x)
            lane = tid & fx.Int32(_WAVE_SIZE - 1)
            wave = _uniform(tid >> fx.Int32(5))
            if const_expr(INST_PREFETCH):
                prefetch_kernel_code(block // _WAVE_SIZE)
            smem = fx.SharedAllocator(static=False)
            holder[0] = smem.allocate(lds_bytes, 128)._ptr
            bc = fx.Int32(fx.ptrtoint(smem.allocate(private, 16)._ptr))
            ar = fx.Int32(fx.ptrtoint(holder[0]))
            win = cco.CachedWindow(window)
            # X1 matrix, per-destination bases, local receive counts,
            # starts and wave scan scratch alias the subsequent GEMM.
            sb = ar + fx.Int32(WORLD * EXPERTS * 4)
            counts = sb + fx.Int32(EXPERTS * 4)
            starts = counts + fx.Int32(128 * 4)
            scan = starts + fx.Int32(128 * 4)
            kc = KCtx(
                ctx,
                tid=tid,
                bid=bid,
                lane=lane,
                wave=wave,
                is_t0=tid == fx.Int32(0),
                wave_gid=bid * fx.Int32(4) + wave,
                is_prod=(bid >= fx.Int32(1)) & (bid <= fx.Int32(PRODUCERS)),
                bc=bc,
                ar=ar,
                lds_end=bc + fx.Int32(64),
                lds_cnt=scan + fx.Int32(64),
                l_m=ar,
                l_sb=sb,
                l_rc=counts,
                l_st=starts,
                l_scan=scan,
                win_base=win.base,
                win_stride=win.stride,
                arg_a2=a2,
                arg_disp=a1,
                arg_disp_scale=s1,
                arg_w1=w1,
                arg_w1_scale=sw1,
                arg_a2_scale=s2,
                arg_w2=w2,
                arg_w2_scale=sw2,
                arg_rowmap=rowmap,
                addr_out=out,
                addr_wts=weights,
                addr_ctl=ctl,
                tok=tokens,
                addr_send=routing,
                addr_segt=routing + fx.Int64(segment_table),
                addr_tsrc=routing + fx.Int64(source_masks),
                addr_wire=routing + fx.Int64(wire),
                i32_rows=fx.Int32(rows),
                # Recipe limit=0 means unbounded SiLU. The GEMM takes a
                # literal clamp bound: passing zero would zero the up branch.
                f32_swiglu_limit=fx.Float32(float("inf")),
            )
            protocol.bind_base(kc)
            kc.rsrc_ctl = create_buffer_resource_from_addr(
                ctl, num_records_bytes=ctrl_bytes
            )
            kc.rsrc_actl = create_buffer_resource_from_addr(
                kc.peer_va(rank, off_ctl), num_records_bytes=FLAGS_OFFSET
            )
            kc.gen, kc.par, kc.tag = protocol.start(kc)
            protocol.bind_protocol(kc)
            kc.rsrc_x = create_buffer_resource_from_addr(x)
            kc.rsrc_ids = create_buffer_resource_from_addr(ids)
            dispatch.produce(kc, tokens * fx.Int32(TOPK))
            tiles = protocol.plan(kc)
            dispatch.copy_shard(kc)
            done, total = protocol.gemm_queue(kc, tiles)
            protocol.close(kc, done, total)
            protocol.reduce(kc)

        kernel(
            a2,
            a1,
            s1,
            w1,
            sw1,
            s2,
            w2,
            sw2,
            rowmap,
            window,
            x,
            ids,
            weights,
            out,
            ctl,
            tokens,
            routing,
            value_attrs={"rocdl.waves_per_eu": "2"},
        ).launch(grid=(WORKERS, 1, 1), block=(block, 1, 1), stream=stream)

    launch.compile_hints = dict(launch_gemm_a8w4_tdm.compile_hints)
    return launch


class Stream:
    """One independent stream protocol per instance. No per-step device allocation."""

    def __init__(self, config, res, device):
        self.device, self.res = device, res
        self.cfg = cfg = _storage(config, res.arena)
        self.ctl = torch.zeros(cfg.words, dtype=torch.int32, device=device)
        self.routing = torch.empty(
            cfg.wire + cfg.wire_bytes, dtype=torch.uint8, device=device
        )
        self.a2 = torch.empty((cfg.rows, INTER // 2), dtype=torch.uint8, device=device)
        self.scales = torch.empty(
            (cfg.rows, INTER // 32), dtype=torch.uint8, device=device
        )
        self.launch = _make_launch(cfg, res.arena.handle)
        self.ready = False

    def __call__(self, hidden, ids, weights, w1, s1, w2, s2):
        count = int(hidden.shape[0])
        if (
            tuple(hidden.shape) != (count, HIDDEN)
            or torch.cuda.current_device() != self.device.index
        ):
            raise ValueError(
                "EP4 stream requires [tokens, hidden] on the launch device"
            )
        for t in (hidden, ids, weights, w1, s1, w2, s2):
            if t.device != self.device or not t.is_contiguous() or t.data_ptr() % 16:
                raise ValueError(
                    "EP4 stream expects local contiguous, 16-byte aligned tensors"
                )
        for plane, size in zip((w1, s1, w2, s2), PLANES):
            if plane.element_size() != 1 or plane.numel() != LOCAL * size:
                raise ValueError(
                    "EP4 stream requires complete packed weight and scale planes"
                )
        arena = self.res.arena
        disp = arena.local_ptr("disp_out")

        def ptr(addr):
            return flyc.from_c_void_p(fx.Uint8, addr, assumed_align=16)

        args = (
            ptr_arg(self.a2),
            ptr(disp),
            ptr(disp + HIDDEN // 2),
            ptr_arg(w1),
            ptr(s1.data_ptr()),
            # This buffer is written as bytes by GEMM1 but GEMM2
            # reinterprets it as dwords. Preserve its actual alignment.
            ptr(self.scales.data_ptr()),
            ptr_arg(w2),
            ptr(s2.data_ptr()),
            ptr(arena.local_ptr("ep_rowmap")),
            arena.handle,
            hidden.data_ptr(),
            ids.data_ptr(),
            weights.data_ptr(),
            self.res.combine_output.data_ptr(),
            self.ctl.data_ptr(),
            count,
            self.routing.data_ptr(),
            fx.Stream(torch.cuda.current_stream(self.device)),
        )
        if not self.ready:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Warm up the EP4 stream eagerly before graph capture"
                )
            # Rank-specific compilation can finish seconds apart. No
            # peer starts polling while another still compiles.
            _preload_compiled(self.launch, *args)
            arena._communicator.barrier()
            self.ready = True
        _run_compiled(self.launch, *args)
        return self.res.output(count)
