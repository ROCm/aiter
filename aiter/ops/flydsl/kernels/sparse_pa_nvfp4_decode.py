# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3 NVFP4 sparse paged attention, decode (FlyDSL, gfx950).

Takes what the index selector emits: ``topk_idx [Hkv, rows, topk]`` logical 128-token
block ids (-1 padded, any order) and the request-level ``block_table``; the logical
block -> physical page lookup happens inside the kernel, so no sparse block table is
built between the selector and this kernel. A row's tail block (the one holding its
position) is masked positionally, so a partial tail needs no special placement.

One workgroup = one query row x the (<= 16) query heads of one kv head x one share of
the row's top-k slots. A row never has more than ``topk`` x 128 keys, so lane = top-k
slot: one ballot gives the valid slots and their order, and splitting a row over
workgroups is a static partition of those slots merged in split order (the last
workgroup to arrive merges, so the result does not depend on arrival order).

K and V are the exact e2m1 x e4m3 products in f16 (see the _common file), Q and P are
f16, scores / softmax / accumulation are fp32, the output is bf16.
"""

import functools
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.jit.utils.chip_info import get_gfx_runtime, get_num_xcds
from aiter.ops.flydsl.kernels.minimax_m3_index_score import _cu_count
from aiter.ops.flydsl.kernels.quant_utils import emit_f32_to_fp8, emit_mx_e8m0_scale
from aiter.ops.flydsl.kernels.sparse_pa_nvfp4_common import (
    BLK,
    DATA_B,
    HEAD_B,
    KPW,
    NDT,
    NKS,
    NW,
    OOB_DWORD,
    PRELOAD_HINTS,
    RAW,
    SC1,
    SCALE_B,
    D,
    as_f32,
    bf16x8_to_f16,
    bits,
    check_operands,
    cvt_fp4x2_f16,
    cvt_fp8x2_f16,
    exp2,
    global_f32_ptr,
    global_i32_ptr,
    host_scales,
    maxf_nn,
    mfma_f16,
    pk_bf16,
    pk_f16,
    refuse_alloc_in_capture,
    require,
    scales_up_to,
    unit_scale,
    xlane4,
)
from aiter.ops.flydsl.kernels.sparse_pa_nvfp4_select import (
    CAND_DWORDS,
    SEL_DWORDS,
    TMP_DWORDS,
    first_window,
    row_top16_prologue,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)
from aiter.utility.mx_types import MxDtypeInt, MxScaleRoundModeInt

# Cache-policy bit of buffer loads: non-temporal (streaming). The K data is read once, so it
# streams; V stays cacheable (measured faster than streaming both).
NT = 0x2
PREFETCH = 1  # pages in flight while one is consumed; deeper rings measured slower
PART_F = 36  # fp32 per (row, kv head, split, lane) partial: O (NDT x 4), max, sum, pad
MAX_SPLITS = 16
MAX_SPLIT_ROWS = 1024  # (row, kv head) pairs a split launch can hold


def _atomic_add(addr_i64, value):
    """Relaxed agent-scope atomic add on a global i32; returns the old value."""
    # llvm atomicrmw, not a copy atom: FlyDSL 0.5.0's UniversalAtomicAdd / BufferAtomicAdd
    # accumulate into memory but return nothing, and the merge needs the old value (ticket).
    return fx.llvm.atomic_add(
        global_i32_ptr(addr_i64),
        fx.Int32(value),
        syncscope=fx.rocdl.SyncScope.Agent,
        ordering=fx.AtomicOrdering.Monotonic,
    )


def _page_loader(arg_cache, page_bytes, kvh, hkv, w, n, g, k_cache=NT):
    """``(open_page, load_k, load_v)``: ``open_page(page, valid)`` returns a page as three
    buffer tensors (4-, 2- and 1-dword units) and ``load_k`` / ``load_v`` read this lane's
    share of its K / V side as raw dwords:

      K: raw[0:4], raw[4:8]  K data of key rows st = 0, 1 (dims 32 g .. 32 g + 31)
         raw[8]              K scale bytes [st][group] of those rows
      V: raw[9:17]           V data, dword dt = 8 keys (8 g .. 8 g + 7) of dim 8 n + dt
         raw[17:19]          V scale bytes of keys 8 g .. 8 g + 7, dim group n // 2

    An invalid page is read through a zero-size buffer: no memory traffic, zeros back.
    """
    side_b = hkv * HEAD_B
    k_data = kvh * DATA_B
    k_scl = hkv * DATA_B + kvh * SCALE_B
    v_data = side_b + kvh * DATA_B
    v_scl = side_b + hkv * DATA_B + kvh * SCALE_B
    k_rows = [w * KPW + 8 * (n // 4) + 4 * st + n % 4 for st in range_constexpr(2)]
    k_load = [(k_data + r * (D // 2) + g * 16) // 4 for r in k_rows]
    k_scale_load = (k_scl + ((w * 4 + g) * 16 + n) * 4) // 4
    v_load = (v_data + ((w * 4 + g) * BLK + 8 * n) * 4) // 4
    v_scale_load = (v_scl + (n // 2) * BLK + w * KPW + 8 * g) // 4

    def open_page(page, valid):
        """The page as buffer tensors of 4-, 2- and 1-dword units, indexed by dword."""
        base = arg_cache + fx.Int64(page) * fx.Int64(page_bytes)
        nbytes = valid.select(fx.Int32(page_bytes), fx.Int32(0))
        return tuple(
            ptr_buf_tensor(
                base,
                fx.Int32,
                unit_elems=u,
                unit_stride=1,
                num_records_bytes=nbytes,
            )
            for u in (4, 2, 1)
        )

    def load_k(pr):
        raw = []
        for st in range_constexpr(2):
            kd = buf_copy_load(pr[0], k_load[st], unit_elems=4, cache_modifier=k_cache)
            raw += [kd[i] for i in range_constexpr(4)]
        raw.append(fx.Int32(buf_copy_load(pr[2], k_scale_load)))
        return raw

    def load_v(pr):
        raw = []
        for h in range_constexpr(2):
            vd = buf_copy_load(pr[0], v_load + 4 * h, unit_elems=4)
            raw += [vd[i] for i in range_constexpr(4)]
        vs = buf_copy_load(pr[1], v_scale_load, unit_elems=2)
        raw += [vs[i] for i in range_constexpr(2)]
        return raw

    return open_page, load_k, load_v


def _dq4(word, scales):
    """4 dwords of 8 exact f16 products: e2m1 pair i of ``word`` times ``scales[i]`` (an f16 pair)."""
    return Vec.from_elements(
        [
            (cvt_fp4x2_f16(word, i) * scales[i]).bitcast(fx.Int32)[0]
            for i in range_constexpr(4)
        ],
        fx.Int32,
    )


def compile_decode(
    splits: int = 1,
    topk: int = 16,
    xcds: int = 0,
    late_v: bool = False,
    select: bool = False,
    pins: bool = False,
    quant: bool = False,
):
    """Build the decode kernel for ``splits`` workgroups per (row, kv head). ``late_v`` issues
    the next page's V loads after the QK of the page in hand instead of together with its K
    loads: fewer bytes in flight, which pays when several
    workgroups share a CU.

    ``select`` makes every workgroup pick its row's top-``topk`` (16) blocks from the fp32
    index scores ``arg_score`` first (``sparse_pa_nvfp4_select``), store them to
    ``topk_idx`` (every split of a row stores the same bytes) and attend over them: the
    scorer -> selector -> attention chain loses its selector launch. ``pins`` also forces
    the ``init_blocks`` leading / ``local_blocks`` trailing blocks in, as
    ``topk_per_row_small_k`` does.

    ``quant`` emits the output as o_proj's MXFP8 GEMM input instead of bf16 (row-major e4m3 codes
    ``[rows, Hq * 128]`` and one e8m0 scale per 32 values ``[rows, Hq * 4]``): each wave of the final
    merge owns one 32-value group of a head, the group max is one cross-lane max, so the separate
    activation-quantize launch of the o_proj disappears. Same bytes as quantizing the bf16 output
    with ATOM's ``quantize_fp8`` (group 32, E8M0 ceil scale, E4M3). Technique source: amd-kernels'
    MXFP8-output attention decode (``..._mxfp8_select16``); no code shared."""
    require(1 <= topk <= 64, f"topk must be in [1, 64], got {topk}")
    require(1 <= splits <= topk, f"splits must be in [1, topk = {topk}], got {splits}")
    SPLITS, TOPK, XCDS, LATE_V = splits, topk, xcds, late_v
    SELECT, PINS, QUANT = select, pins, quant
    require(
        not quant or NW == 4,
        "the fused MXFP8 output needs one wave per 32 of the 128 dims",
    )
    K_CACHE = 0 if select else NT
    require(not select or topk == 16, "the in-kernel selection picks the top 16")
    # Split partials need sc1 unless all splits of a row run on one XCD.
    PART_SCOPE = 0 if XCDS else SC1
    name = (
        f"m3_nvfp4_sparse_pa_decode_k{TOPK}_s{SPLITS}"
        + (f"_x{XCDS}" if XCDS else "")
        + ("_lv" if late_v else "")
        + (("_selp" if pins else "_sel") if select else "")
        + ("_q8" if quant else "")
    )

    @fx.struct
    class Shared:
        o: fx.Array[fx.Int32, NW * NDT * 64 * 4, 16]
        ml: fx.Array[fx.Float32, NW * 2 * 64]
        ticket: fx.Array[fx.Int32, 4]
        if SELECT:
            # the selection's candidates, running top 16 and scratch
            cand: fx.Array[fx.Int32, CAND_DWORDS, 16]
            sel: fx.Array[fx.Int32, SEL_DWORDS, 16]
            tmp: fx.Array[fx.Int32, TMP_DWORDS, 16]

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_rows: fx.Int32,
        i32_ql: fx.Int32,  # rows per request
        i32_topk_hs: fx.Int32,  # topk_idx stride over kv heads (elements)
        i32_topk_rs: fx.Int32,  # topk_idx stride over rows (elements)
        i32_bt_s: fx.Int32,
        i32_H: fx.Int32,
        i32_hkv: fx.Int32,
        i32_group: fx.Int32,
        arg_seq: fx.Int64,  # [reqs] int32
        arg_topk: fx.Int64,  # [Hkv, >= rows, TOPK] int32 logical blocks, -1 = none
        arg_bt: fx.Int64,  # [reqs, stride] int32
        arg_q: fx.Int64,  # [rows, H, 128] bf16
        arg_cache: fx.Int64,  # K/V pages, see the _common file
        arg_ks: fx.Int64,  # fp32 global K scale
        arg_vs: fx.Int64,  # fp32 global V scale
        arg_out: fx.Int64,  # [rows, H, 128] bf16
        arg_part: fx.Int64,  # [(row * Hkv + kvh) * S + split, 64, PART_F] fp32
        arg_cnt: fx.Int64,  # [row * Hkv + kvh] int32 tickets, zero
        i64_part_bytes: fx.Int64,
        i32_page_byte: fx.Int32,
        f32_c: fx.Float32,  # sm_scale * log2(e)
        arg_score: fx.Int64,  # select: [Hkv, rows, width] fp32 index scores
        i64_s_head: fx.Int64,  # their strides over kv heads and rows (elements)
        i64_s_row: fx.Int64,
        i32_width: fx.Int32,  # their readable columns per row
        i32_init: fx.Int32,  # pins: leading / trailing blocks forced in
        i32_local: fx.Int32,
        arg_qc: fx.Int64,  # quant: [rows, H * 128] e4m3 codes
        arg_qs: fx.Int64,  # quant: [rows, H * 4] e8m0 scale bytes
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        lane = tx % 64
        # The wave-uniform / SGPR primitives of this kernel are raw rocdl ops: FlyDSL 0.5.0
        # has no typed spelling (fx.gpu offers only the shuffle family, whose result is a
        # VGPR): readfirstlane (here), ballot, readlane, sched_barrier and s_waitcnt.
        w = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        n, g = lane % 16, lane // 16
        topk = global_i32_ptr(arg_topk)
        seq_p = global_i32_ptr(arg_seq)
        c = f32_c * fx.Float32(global_f32_ptr(arg_ks)[0])
        v_scale = fx.Float32(global_f32_ptr(arg_vs)[0])
        neg_inf = fx.Float32(float("-inf"))

        if const_expr(XCDS > 0):
            # 1-D grid; workgroup b runs on XCD b % XCDS. Unit u = (row, kv head); all
            # splits of a unit sit on XCD u % XCDS, so split partials only cross CUs of
            # one L2.
            xcd = fx.block_idx.x % XCDS
            slot = fx.block_idx.x // XCDS
            zz = slot % SPLITS
            unit = (slot // SPLITS) * XCDS + xcd
            row_ok = unit < i32_rows * i32_hkv
            unit = row_ok.select(unit, fx.Int32(0))
            kvh = unit % i32_hkv
            row = unit // i32_hkv
        else:
            row, kvh, zz = fx.block_idx.x, fx.block_idx.y, fx.block_idx.z
            row_ok = row < i32_rows
        if const_expr(SELECT):
            # The row's first window of scores goes out before its length is known.
            pre = first_window(
                tx,
                arg_score
                + (fx.Int64(kvh) * i64_s_head + fx.Int64(row) * i64_s_row) * 4,
                i32_width,
            )
        req = row // i32_ql
        pos = fx.Int32(seq_p[req]) - i32_ql + row % i32_ql
        live_blocks = (
            (pos >= 0).select(pos, fx.Int32(-1)) + BLK
        ) // BLK  # before row_ok
        pos = row_ok.select(pos, fx.Int32(-1))
        pos = (pos >= 0).select(pos, fx.Int32(-1))  # padding row: sees nothing
        pos = fx.Int32(fx.rocdl.readfirstlane(T.i32, pos))
        req = fx.Int32(fx.rocdl.readfirstlane(T.i32, req))
        self_blk = (pos >= 0).select(pos // BLK, fx.Int32(-1))

        def load_q():
            # Q does not wait for the ids: the selecting variant loads it under the selection.
            qr = ptr_buf_tensor(
                arg_q,
                fx.Int32,
                unit_elems=4,
                unit_stride=1,
                num_records_bytes=i32_rows * i32_H * (D * 2),
            )
            head = (n < i32_group).select(n, fx.Int32(0))  # masked heads read head 0
            q_row = (row * i32_H + kvh * i32_group + head) * (D // 2) + g * 16
            qf = [
                bf16x8_to_f16(buf_copy_load(qr, q_row + ks * 4, unit_elems=4))
                for ks in range_constexpr(NKS)
            ]
            return qf

        if const_expr(SELECT):
            qf = load_q()

        # Lane = top-k slot: its block id, the page behind it, and validity.
        slot_ok = lane < TOPK
        if const_expr(SELECT):
            # The row's top 16 from its scores, stored where the unfused chain's selector
            # stores them (padding units redo row 0's: the same bytes).
            id_row = arg_topk + fx.Int64(kvh * i32_topk_hs + row * i32_topk_rs) * 4
            row_top16_prologue(
                tx,
                arg_score
                + (fx.Int64(kvh) * i64_s_head + fx.Int64(row) * i64_s_row) * 4,
                i32_width,
                pre,
                live_blocks,
                i32_init,
                i32_local,
                PINS,
                smem.cand.ptr,
                smem.sel.ptr,
                smem.tmp.ptr,
                id_row,
            )
            blk = fx.Int32(smem.tmp.ptr[lane % TOPK])
        else:
            blk = fx.Int32(
                topk[
                    kvh * i32_topk_hs
                    + row * i32_topk_rs
                    + slot_ok.select(lane, fx.Int32(0))
                ]
            )
        ok = slot_ok & (blk >= 0) & (blk <= self_blk)
        # A slot that is not valid does not read the table (it may have no columns): its
        # lane loads the first request length instead, which is discarded.
        bt_at = arg_bt + fx.Int64(req * i32_bt_s + ok.select(blk, fx.Int32(0))) * 4
        page = fx.Int32(global_i32_ptr(ok.select(bt_at, arg_seq))[0])
        page = ok.select(page, fx.Int32(-1))
        blk = ok.select(blk, fx.Int32(-1))
        vmask = fx.Int64(fx.rocdl.ballot(T.i64, ok))
        n_v = fx.Int32(fx.math.ctpop(vmask).to(fx.Int32))
        if const_expr(SPLITS > 1):
            below = (fx.Int64(1) << fx.Int64(lane)) - fx.Int64(1)
            rank = fx.Int32(fx.math.ctpop(vmask & below).to(fx.Int32))
            chunk = (n_v + (SPLITS - 1)) // SPLITS
            lo = zz * chunk
            vmask = fx.Int64(
                fx.rocdl.ballot(T.i64, ok & (rank >= lo) & (rank < lo + chunk))
            )
            n_v = fx.Int32(fx.math.ctpop(vmask).to(fx.Int32))

        # The row's offset inside its tail block, relative to this wave's first key: the keys
        # of the tail block past it are masked.
        lim = pos % BLK - w * KPW
        if const_expr(not SELECT):
            qf = load_q()

        # The selecting variant leaves K cacheable: measured faster with the selection's
        # latency chain in front (the plain variant keeps streaming K).
        open_page, load_k, load_v = _page_loader(
            arg_cache, i32_page_byte, kvh, i32_hkv, w, n, g, K_CACHE
        )
        zero4 = Vec.filled(4, 0.0, fx.Float32)
        key_off = [
            8 * g + 4 * st + e for st in range_constexpr(2) for e in range_constexpr(4)
        ]
        first = (n_v > 0).select(
            fx.Int32(fx.math.cttz(vmask).to(fx.Int32)), fx.Int32(0)
        )

        def slot_at(mask):
            """The lowest slot left in ``mask``, the first one when empty."""
            return (mask != fx.Int64(0)).select(
                fx.Int32(fx.math.cttz(mask).to(fx.Int32)), first
            )

        def page_of(slot):
            pg = fx.Int32(fx.rocdl.readlane(T.i32, page, slot))
            return (pg >= 0).select(pg, fx.Int32(0))

        def attend(raw, cur_blk, m_t, l_t, o_t, after_qk=None):
            """Folds one block into the running (max, sum, O^T). Each K / V fragment is
            dequantized right before the MFMA that consumes it, so few are live."""
            a = []
            for st in range_constexpr(2):
                ksc = cvt_fp8x2_f16(
                    raw[8], st == 1
                )  # [group 2g, group 2g + 1] of row st
                acc = zero4
                for ks in range_constexpr(NKS):
                    sv = Vec.from_elements([ksc[ks // 2], ksc[ks // 2]], fx.Float16)
                    acc = mfma_f16(_dq4(raw[st * 4 + ks], [sv] * 4), qf[ks], acc)
                a += [acc[e] for e in range_constexpr(4)]
            if after_qk is not None:
                after_qk()
            diag = cur_blk == self_blk
            v_scl = [raw[17], raw[18]]
            # Only the tail block and the empty slots of the unrolled tail need masking.
            if diag | (cur_blk < 0):
                a = [
                    ((cur_blk < 0) | (diag & (key_off[i] > lim))).select(neg_inf, a[i])
                    for i in range_constexpr(8)
                ]
                # Masking P is not enough: the keys past the row's position may be unwritten
                # and hold a NaN V scale (e4m3 0x7f), and 0 * NaN is NaN in the PV MFMA.
                # Zero the scale bytes of those keys (byte b of dword h is key 8 g + 4 h + b).
                v_scl = [
                    scales_up_to(raw[17 + h], h, g, lim) for h in range_constexpr(2)
                ]
            mx = a[0]
            for i in range_constexpr(1, 8):
                mx = maxf_nn(mx, a[i])
            # The running max is in scaled units (c > 0).
            m_new = maxf_nn(m_t, xlane4(mx, maxf_nn) * c)
            m_use = (m_new == neg_inf).select(fx.Float32(0.0), m_new)
            p = [exp2(fx.math.fma(x, c, -m_use)) for x in a]
            ps = p[0]
            for i in range_constexpr(1, 8):
                ps = ps + p[i]
            alpha = exp2(m_t - m_use)
            l_t = l_t * alpha + ps
            pf = Vec.from_elements(
                [pk_f16(p[2 * j], p[2 * j + 1]) for j in range_constexpr(4)], fx.Int32
            )
            # alpha is exactly 1 unless some head's max grew.
            if fx.Int64(fx.rocdl.ballot(T.i64, m_new != m_t)) != fx.Int64(0):
                av = Vec.filled(4, alpha, fx.Float32)
                o_t = [x * av for x in o_t]
            vs = []
            for h in range_constexpr(2):
                vs += [
                    cvt_fp8x2_f16(v_scl[h], False),
                    cvt_fp8x2_f16(v_scl[h], True),
                ]
            o_t = [
                mfma_f16(_dq4(raw[9 + dt], vs), pf, o_t[dt])
                for dt in range_constexpr(NDT)
            ]
            return m_new, l_t, o_t

        def open_next(mask):
            """The page of the lowest slot left in ``mask``; nothing is read when empty."""
            return open_page(page_of(slot_at(mask)), mask != fx.Int64(0))

        def load_next(mask):
            pr = open_next(mask)
            return load_k(pr) + load_v(pr)

        # PREFETCH pages are in flight while one is consumed. The body is unrolled
        # PREFETCH + 1 times so the page buffers rotate by renaming, not by register
        # copies (a copy would wait for the data of every load in flight).
        U = PREFETCH + 1
        ahead = vmask
        ring = []
        for _ in range_constexpr(PREFETCH):
            ring += load_next(ahead)
            ahead = ahead & (ahead - fx.Int64(1))
        init = [vmask, ahead, neg_inf, fx.Float32(0.0)]
        init += [zero4 for _ in range_constexpr(NDT)]
        init += ring
        n_st = 4 + NDT
        results = init
        for u, st_ in range(  # type: ignore[call-overload]
            fx.Index(0),
            fx.Index((n_v + (U - 1)) // U),
            fx.Index(1),
            init=[fx.as_ir_value(x) for x in init],
        ):
            rem = fx.Int64(st_[0])
            ahead = fx.Int64(st_[1])
            m_t = fx.Float32(st_[2])
            l_t = fx.Float32(st_[3])
            o_t = [Vec(st_[4 + dt]) for dt in range_constexpr(NDT)]
            bufs = [
                [fx.Int32(st_[n_st + j * RAW + i]) for i in range_constexpr(RAW)]
                for j in range_constexpr(PREFETCH)
            ]
            for _ in range_constexpr(U):
                if const_expr(LATE_V):
                    cur = bufs.pop(0)
                    nxt_pr = open_next(ahead)
                else:
                    bufs.append(load_next(ahead))
                    cur = bufs.pop(0)
                ahead = ahead & (ahead - fx.Int64(1))
                cur_blk = (rem != fx.Int64(0)).select(
                    fx.Int32(fx.rocdl.readlane(T.i32, blk, slot_at(rem))), fx.Int32(-1)
                )
                rem = rem & (rem - fx.Int64(1))
                fx.rocdl.sched_barrier(0)
                if const_expr(LATE_V):
                    # K of the next page now, its V after the QK of this one.
                    nxt = load_k(nxt_pr)

                    def after_qk(nxt=nxt, nxt_pr=nxt_pr):
                        nxt.extend(load_v(nxt_pr))

                    bufs.append(nxt)
                else:
                    after_qk = None
                m_t, l_t, o_t = attend(cur, cur_blk, m_t, l_t, o_t, after_qk)
            state = [rem, ahead, m_t, l_t] + o_t
            for b_ in bufs:
                state += b_
            results = yield [fx.as_ir_value(x) for x in state]

        # The waves' partials meet in LDS, then ALL four waves combine them: wave w merges the
        # original lanes (n, g = w), and its lane L takes element e = L // 16 of every d-tile of
        # that lane (16 w + L % 16). Merging in wave 0 alone left three waves idle behind a
        # barrier for ~3 us, the longest serial stretch after the page loop. Every sum keeps
        # the order of the single-wave merge, so the output is bit-identical to it.
        ml = smem.ml.ptr
        o_i32 = smem.o.ptr
        o_lds = fx.logical_divide(
            fx.make_view(
                fx.recast_iter(fx.Int32, o_i32),
                fx.make_layout(NW * NDT * 64 * 4, 1),
            ),
            fx.make_layout(4, 1),
        )
        lds_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        ml[(w * 2) * 64 + lane] = fx.Float32(results[2])
        ml[(w * 2 + 1) * 64 + lane] = fx.Float32(results[3])
        for dt in range_constexpr(NDT):
            r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
            r.store(Vec(results[4 + dt]).bitcast(fx.Int32))
            fx.copy(lds_atom, r, fx.slice(o_lds, (None, (w * NDT + dt) * 64 + lane)))
        fx.gpu.barrier()
        ol = w * 16 + n  # the original lane (n, g = w) this lane merges
        e_ = g  # ... and the element of its d-tiles
        ms = [fx.Float32(ml[(ww * 2) * 64 + ol]) for ww in range_constexpr(NW)]
        big = ms[0]
        for ww in range_constexpr(1, NW):
            big = maxf_nn(big, ms[ww])
        big_raw = big
        big = (big == neg_inf).select(fx.Float32(0.0), big)
        wt = [fx.Float32(fx.math.exp2(ms[ww] - big)) for ww in range_constexpr(NW)]
        # The row sum over the four g lanes, in xlane4's order (g0 + g2) + (g1 + g3).
        xs = []
        for gg in range_constexpr(4):
            xg = fx.Float32(0.0)
            for ww in range_constexpr(NW):
                xg = xg + fx.Float32(ml[(ww * 2 + 1) * 64 + gg * 16 + n]) * wt[ww]
            xs.append(xg)
        l_tot = (xs[0] + xs[2]) + (xs[1] + xs[3])
        acc = []
        for dt in range_constexpr(NDT):
            a_ = fx.Float32(0.0)
            for ww in range_constexpr(NW):
                a_ = (
                    a_
                    + as_f32(fx.Int32(o_i32[((ww * NDT + dt) * 64 + ol) * 4 + e_]))
                    * wt[ww]
                )
            acc.append(a_)

        outr = ptr_buf_tensor(
            arg_out,
            fx.Int32,
            unit_elems=4,
            unit_stride=1,
            num_records_bytes=i32_rows * i32_H * (D * 2),
        )
        # Head n's dims [32 w, 32 w + 32) are four dwords groups; this lane owns group e.
        o_row = (row * i32_H + kvh * i32_group + n) * (D // 2) + w * 16 + e_ * 4
        # Masked heads and padding rows store at an offset past the buffer end, which drops
        # the write.
        keep = (n < i32_group) & row_ok

        if const_expr(QUANT):
            head = kvh * i32_group + n
            qcr = ptr_buf_tensor(
                arg_qc,
                fx.Int32,
                unit_elems=2,
                unit_stride=1,
                num_records_bytes=i32_rows * i32_H * D,
            )
            off = (row * i32_H + head) * (D // 4) + w * 8 + e_ * 2
            qsr = ptr_buf_tensor(
                arg_qs,
                fx.Int8,
                unit_elems=1,
                num_records_bytes=i32_rows * i32_H * (D // 32),
            )
            soff = (row * i32_H + head) * (D // 32) + w

        def store_quant(total, inv):
            # bf16-rounded values: what the unfused path hands its quantizer
            words = [
                pk_bf16(total[2 * j] * inv, total[2 * j + 1] * inv)
                for j in range_constexpr(4)
            ]
            vals = []
            for j in range_constexpr(4):
                vals.append(fx.Int32(words[j] << 16).bitcast(fx.Float32))
                vals.append(fx.Int32(words[j] & fx.Int32(-65536)).bitcast(fx.Float32))
            amax = fx.Float32(0.0)
            for v in vals:
                amax = maxf_nn(amax, fx.Int32(bits(v) & 0x7FFFFFFF).bitcast(fx.Float32))
            amax = xlane4(amax, maxf_nn)
            amax = maxf_nn(amax, fx.Float32(1e-10))
            code = fx.Int32(
                emit_mx_e8m0_scale(
                    amax, mode=MxScaleRoundModeInt.RoundUp, dtype=MxDtypeInt.FP8_E4M3
                )
            )
            rcp = fx.Int32(fx.max(fx.Int32(254) - code, 0) << 23).bitcast(fx.Float32)
            lim = fx.Float32(448.0)
            q = []
            for v in vals:
                x = v * rcp
                x = fx.arith.minnumf(x, lim, fastmath=fx.arith.FastMathFlags.nnan)
                x = maxf_nn(x, fx.Float32(-448.0))
                q.append(x)
            w0 = emit_f32_to_fp8(q[0], q[1]) | (emit_f32_to_fp8(q[2], q[3]) << 16)
            w1 = emit_f32_to_fp8(q[4], q[5]) | (emit_f32_to_fp8(q[6], q[7]) << 16)
            buf_copy_store(
                qcr,
                keep.select(off, fx.Int32(OOB_DWORD)),
                Vec.from_elements([w0, w1], fx.Int32),
                unit_elems=2,
            )
            buf_copy_store(
                qsr,
                (keep & (e_ == 0)).select(soff, fx.Int32(OOB_DWORD)),
                fx.Int8(code),
                elem=fx.Int8,
            )

        def store_out(total, inv):
            if const_expr(QUANT):
                store_quant(total, inv)
                return
            val = Vec.from_elements(
                [
                    pk_bf16(total[2 * j] * inv, total[2 * j + 1] * inv)
                    for j in range_constexpr(4)
                ],
                fx.Int32,
            )
            buf_copy_store(
                outr,
                keep.select(o_row, fx.Int32(OOB_DWORD)),
                val,
                unit_elems=4,
            )

        if const_expr(SPLITS > 1):
            # Padding workgroups (row_ok false) work on a spare unit, never a real one.
            tid = row_ok.select(row * i32_hkv + kvh, fx.Int32(MAX_SPLIT_ROWS))
            pr = [
                ptr_buf_tensor(
                    arg_part,
                    fx.Int32,
                    unit_elems=u,
                    unit_stride=1,
                    num_records_bytes=i64_part_bytes,
                )
                for u in (4, 2)
            ]
            # This split's partial of one (row, kv head): O as [e][lane][d-tile] fp32, then
            # (max, sum) per lane.
            blk0 = (tid * SPLITS + zz) * (64 * PART_F)
            ml_off = blk0 + 4 * 64 * NDT + ol * 2
            for h in range_constexpr(2):
                buf_copy_store(
                    pr[0],
                    blk0 + (e_ * 64 + ol) * NDT + 4 * h,
                    Vec.from_elements(
                        [bits(acc[4 * h + i]) for i in range_constexpr(4)], fx.Int32
                    ),
                    unit_elems=4,
                    cache_modifier=PART_SCOPE,
                )
            if e_ == 0:
                buf_copy_store(
                    pr[1],
                    ml_off,
                    Vec.from_elements([bits(big_raw), bits(l_tot)], fx.Int32),
                    unit_elems=2,
                    cache_modifier=PART_SCOPE,
                )
            # Every wave's partial is stored before wave 0 takes the ticket.
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            if w == 0:
                if lane == 0:
                    smem.ticket.ptr[0] = _atomic_add(arg_cnt + fx.Int64(tid) * 4, 1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            if (
                fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(smem.ticket.ptr[0])))
                == SPLITS - 1
            ):
                part_ml = [
                    buf_copy_load(
                        pr[1],
                        (tid * SPLITS + sp) * (64 * PART_F) + 4 * 64 * NDT + ol * 2,
                        unit_elems=2,
                        cache_modifier=PART_SCOPE,
                    )
                    for sp in range_constexpr(SPLITS)
                ]
                bigs = [as_f32(x[0]) for x in part_ml]
                top = bigs[0]
                for sp in range_constexpr(1, SPLITS):
                    top = maxf_nn(top, bigs[sp])
                top = (top == neg_inf).select(fx.Float32(0.0), top)
                ws = [fx.Float32(fx.math.exp2(b - top)) for b in bigs]
                l_all = fx.Float32(0.0)
                for sp in range_constexpr(SPLITS):
                    l_all = l_all + as_f32(part_ml[sp][1]) * ws[sp]
                inv_all = (l_all > fx.Float32(0.0)).select(
                    v_scale / l_all, fx.Float32(0.0)
                )
                acc_all = [fx.Float32(0.0) for _ in range_constexpr(NDT)]
                for sp in range_constexpr(SPLITS):
                    for h in range_constexpr(2):
                        part = buf_copy_load(
                            pr[0],
                            (tid * SPLITS + sp) * (64 * PART_F)
                            + (e_ * 64 + ol) * NDT
                            + 4 * h,
                            unit_elems=4,
                            cache_modifier=PART_SCOPE,
                        ).bitcast(fx.Float32)
                        for i in range_constexpr(4):
                            acc_all[4 * h + i] = acc_all[4 * h + i] + part[i] * ws[sp]
                store_out(acc_all, inv_all)
                if (w == 0) & (lane == 0):
                    global_i32_ptr(arg_cnt + fx.Int64(tid) * 4)[0] = fx.Int32(0)
        else:
            inv = (l_tot > fx.Float32(0.0)).select(v_scale / l_tot, fx.Float32(0.0))
            store_out(acc, inv)

    @flyc.jit
    def launch(
        arg_q: fx.Int64,
        arg_cache: fx.Int64,
        arg_topk: fx.Int64,
        arg_bt: fx.Int64,
        arg_seq: fx.Int64,
        arg_out: fx.Int64,
        arg_ks: fx.Int64,
        arg_vs: fx.Int64,
        arg_part: fx.Int64,
        arg_cnt: fx.Int64,
        i64_part_bytes: fx.Int64,
        i32_rows: fx.Int32,
        i32_ql: fx.Int32,
        i32_H: fx.Int32,
        i32_hkv: fx.Int32,
        i32_group: fx.Int32,
        i32_grid_x: fx.Int32,
        i32_topk_hs: fx.Int32,
        i32_topk_rs: fx.Int32,
        i32_bt_s: fx.Int32,
        i32_page_b: fx.Int32,
        f32_c: fx.Float32,
        arg_score: fx.Int64,
        i64_s_head: fx.Int64,
        i64_s_row: fx.Int64,
        i32_width: fx.Int32,
        i32_init: fx.Int32,
        i32_local: fx.Int32,
        arg_qc: fx.Int64,
        arg_qs: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(
            i32_rows,
            i32_ql,
            i32_topk_hs,
            i32_topk_rs,
            i32_bt_s,
            i32_H,
            i32_hkv,
            i32_group,
            arg_seq,
            arg_topk,
            arg_bt,
            arg_q,
            arg_cache,
            arg_ks,
            arg_vs,
            arg_out,
            arg_part,
            arg_cnt,
            i64_part_bytes,
            i32_page_b,
            f32_c,
            arg_score,
            i64_s_head,
            i64_s_row,
            i32_width,
            i32_init,
            i32_local,
            arg_qc,
            arg_qs,
        ).launch(
            grid=(i32_grid_x, 1 if XCDS else i32_hkv, 1 if XCDS else SPLITS),
            block=(64 * NW, 1, 1),
            stream=stream,
        )

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch


# ---------------------------------------------------------------------------
# host side
# ---------------------------------------------------------------------------
@functools.cache
def _get_kernel(
    splits: int,
    topk: int,
    xcds: int,
    late_v: bool,
    select: bool,
    pins: bool,
    quant: bool,
    device_index: int,
):
    # device_index only keys the cache: the launcher memoises its compiled handle, which
    # is bound to the device it was compiled on.
    return compile_decode(splits, topk, xcds, late_v, select, pins, quant)


class DecodeWorkspace(NamedTuple):
    """Scratch of the split launches: ``partials`` fp32 (uninitialised is fine) and ``tickets``
    int32 (zero when no launch is running; the kernel leaves them zero)."""

    partials: torch.Tensor
    tickets: torch.Tensor


_PART_NUMEL = (MAX_SPLIT_ROWS + 1) * MAX_SPLITS * 64 * PART_F
_TICKETS_NUMEL = MAX_SPLIT_ROWS + 1


def sparse_pa_nvfp4_decode_alloc(device) -> DecodeWorkspace:
    """Allocate a ``workspace`` for ``sparse_pa_nvfp4_decode`` (~150 MiB) on ``device`` and
    the device's scale placeholder. Call it outside graph capture; the launches that use
    one workspace must not overlap (give each stream its own)."""
    refuse_alloc_in_capture("split scratch")
    device = (
        torch.device("cuda", device)
        if isinstance(device, int)
        else torch.device(device)
    )
    require(device.type == "cuda", f"device must be a CUDA device, got {device}")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    unit_scale(device.index)
    return DecodeWorkspace(
        torch.empty(_PART_NUMEL, dtype=torch.float32, device=device),
        torch.zeros(_TICKETS_NUMEL, dtype=torch.int32, device=device),
    )


@functools.cache
def _split_buffers(device_index: int) -> DecodeWorkspace:
    """The default workspace, one per device, allocated on first use (refused during graph
    capture). Launches that split a row share it, so on one device they must not overlap
    on different streams: pass a ``workspace`` per stream instead."""
    return sparse_pa_nvfp4_decode_alloc(device_index)


def decode_splits(units: int, topk: int, cus: int) -> int:
    """Splits of a row's top-k slots for ``units`` = rows x kv heads workgroup rows.

    Measured on MI355X (rows 1..256, Hkv 1 and 4, 16 valid blocks): one workgroup walks
    its blocks serially (~0.6 us each), so splitting pays until the grid reaches the CU
    count, and the best split is the largest power of two with units * S <= CUs, at
    most 8 (4 from 16 units up: the merge's fixed cost grows with S). Each split keeps
    at least 2 slots.
    """
    cap = 8 if units < 16 else 4
    s = 1
    while s * 2 <= cap and units * s * 2 <= cus and topk // (s * 2) >= 2:
        s *= 2
    return s


_WG_PER_CU = 4  # resident workgroups per CU at 122 VGPR and 34.8 KB of LDS


def decode_late_v(workgroups: int, cus: int) -> bool:
    """Whether the V loads should trail the K loads (``late_v``).

    Measured on MI355X (cold 8 GB pool, 16 valid blocks per row): with 1.5 or more
    workgroups per CU and a single round of workgroups (<= 4 per CU) the kernel is 1-3.5%
    faster with fewer bytes in flight; with 1 per CU it needs the bytes in flight (-6..-10%
    when late), and a partial second round (e.g. 1280 workgroups) is slowed the same way
    by the straggler workgroups (-1..-6%).
    """
    return 3 * cus <= 2 * workgroups <= 2 * _WG_PER_CU * cus


def sparse_pa_nvfp4_decode(
    q: torch.Tensor,  # [rows, Hq, 128] bf16
    kv_cache: torch.Tensor,  # uint8 pages, [pages, 2 * Hkv * 9216] (any view with page stride)
    topk_idx: torch.Tensor,  # [Hkv, >= rows, topk] int32 logical blocks, -1 = none
    block_table: torch.Tensor,  # [reqs, max_blocks] int32, logical block -> page
    seq_lens: torch.Tensor,  # [reqs] int32 kv length including this step's query tokens
    sm_scale: float,
    out: torch.Tensor | None = None,  # [rows, Hq, 128] bf16
    k_scale: torch.Tensor | None = None,  # [1] fp32 global K scale (default 1)
    v_scale: torch.Tensor | None = None,  # [1] fp32 global V scale (default 1)
    query_len: int = 1,
    splits: int | None = None,
    xcds: int | None = None,
    late_v: bool | None = None,
    workspace: DecodeWorkspace | None = None,  # from sparse_pa_nvfp4_decode_alloc
    index_score: torch.Tensor | None = None,  # [Hkv, >= rows, width] fp32 block scores
    index_max_seq_len: (
        int | None
    ) = None,  # bound of seq_lens when ``index_score`` is given
    init_blocks: int = 0,  # ``index_score``: leading blocks forced into the selection
    local_blocks: int = 0,  # ``index_score``: trailing blocks forced in (outrank the leading)
    quant_out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor | None:
    """Row i is query token i % query_len of request i // query_len and attends to
    the keys of its ``topk_idx`` blocks up to its position. Block ids within a row must
    be distinct (a selector emits every block once): the kernel attends once per slot,
    so a repeated id would be counted twice.

    With ``index_score`` (the fp32 score rows of an index scorer; only the columns of a
    row's live blocks are read) the kernel selects each row's top-16 blocks itself
    (``sparse_pa_nvfp4_select``: descending score, ties to the larger block, NaN on top,
    pins as ``topk_per_row_small_k``) and ``topk_idx`` is its OUTPUT, written with those ids
    (-1 past the live count) for a later layer that reuses them. This replaces a selector
    launch between the scorer and this kernel; ``decode_select_supported`` says where it
    pays. ``index_max_seq_len`` bounds every ``seq_lens`` entry (``index_score`` must hold
    that many blocks per row) and ``topk`` must be 16. Rows of up to ``SELECT_BLOCKS`` live
    blocks (229K tokens) take the one-window selection, longer ones a windowed loop.

    ``quant_out = (codes, scales)`` writes the output as o_proj's MXFP8 GEMM input instead of
    bf16 (``out`` is then neither read nor written and may be None): ``codes`` fp8 e4m3 / uint8
    ``[rows, Hq * 128]`` and ``scales`` uint8 / e8m0 ``[rows, Hq * 4]``, contiguous, one E8M0
    scale per 32 values (ceil of amax / 448, E4M3, RNE, clamp to +-448), the bytes
    ``quantize_fp8`` of ATOM gives for the bf16 output (finite outputs; NaN / inf are not byte-matched).
    Returns None then.

    gfx950 only. Every operand must be on ``q``'s device and ``sm_scale`` must be finite
    and positive.

    Device values the wrapper cannot check (that needs a device sync, which a capture
    cannot do) and the kernel reads through raw pointers: ``k_scale`` / ``v_scale``
    positive; ``seq_lens[r] <= block_table.shape[1] * 128`` (every selected block id up to
    the row's tail is looked up in ``block_table[r]``); every page id behind a selected
    block in ``[0, kv_cache.shape[0])``. Ids that are negative or past the row's tail are
    ignored.

    Split launches (``splits > 1``) keep their partials and arrival tickets in a
    workspace, by default one per device (~150 MiB, allocated on the first such call).
    Two launches that use the same workspace must not overlap, so on several streams of
    one device give each stream its own ``workspace=sparse_pa_nvfp4_decode_alloc(device)``;
    sharing one is the caller's error and corrupts the results silently (launches on one
    stream, and graph replays, are serialized). A ``workspace`` is checked for device,
    dtype, size and contiguity; its tickets must be zero between launches (the kernel
    leaves them so).

    Graph capture: the scale placeholder and the default workspace are allocated on the
    first call that needs them, which a capture would record instead of run, so a first
    call inside a capture is refused: call ``sparse_pa_nvfp4_decode_alloc`` first (it does
    both), or make one eager call (with ``splits > 1`` for the workspace). The first call
    of each variant (``splits``, ``topk``, ``xcds``, ``late_v``) also JIT-compiles and
    loads its module; that worked inside a capture in a test on gfx950 (FlyDSL 0.5.0) but
    some other FlyDSL ops refuse it, so call each variant a capture uses once eagerly.
    """
    if q.device.type != "cuda":
        raise ValueError(f"q must be a CUDA tensor, got {q.device}")
    arch = get_gfx_runtime()
    if arch != "gfx950":
        raise ValueError(f"NVFP4 sparse PA decode requires gfx950, got {arch}")
    require(q.dim() == 3 and topk_idx.dim() == 3, "q and topk_idx must be 3-D")
    rows = q.shape[0]
    hkv = topk_idx.shape[0]
    topk = topk_idx.shape[-1]
    select = index_score is not None
    if select:
        require(
            topk == 16,
            "the in-kernel selection picks 16 blocks: topk_idx [Hkv, rows, 16]",
        )
        require(
            index_max_seq_len is not None and index_max_seq_len > 0,
            "index_max_seq_len (the bound of seq_lens) is required with index_score",
        )
        require(
            index_score.dtype == torch.float32
            and index_score.dim() == 3
            and index_score.shape[0] == hkv
            and index_score.shape[1] >= rows
            and index_score.stride(2) == 1
            and index_score.device == q.device
            and index_score.data_ptr() % 4 == 0,
            "index_score must be fp32 [Hkv, >= rows, width] with a unit last stride, on q's device",
        )
        require(
            index_score.shape[2] >= -(-index_max_seq_len // BLK)
            and (hkv - 1) * index_score.stride(0) + rows * index_score.stride(1)
            < 2**31,
            "index_score must cover every live block and keep its offsets below 2**31",
        )
        require(init_blocks >= 0 and local_blocks >= 0, "pins must be >= 0")
        # topk_idx is written here: an expanded (stride 0) or otherwise overlapping layout would make
        # distinct rows / heads store into the same 16 ids (without index_score it is only read, and a
        # broadcast view is fine)
        n_rows = topk_idx.shape[1]
        require(
            topk_idx.stride(2) == 1
            and (n_rows <= 1 or topk_idx.stride(1) >= topk)
            and (
                hkv <= 1
                or topk_idx.stride(0) >= (n_rows - 1) * topk_idx.stride(1) + topk
            ),
            "with index_score, topk_idx is written and must not overlap: "
            "unit last stride, row stride >= 16, head stride past a head's rows",
        )
    else:
        require(
            index_max_seq_len is None and not init_blocks and not local_blocks,
            "index_max_seq_len and the pins are for index_score",
        )
    quant = quant_out is not None
    if quant:
        qc, qs = quant_out
        require(
            q.shape[2] == D
            and qc.element_size() == 1
            and qs.element_size() == 1
            and qc.is_contiguous()
            and qs.is_contiguous()
            and qc.device == q.device
            and qs.device == q.device
            and qc.numel() >= q.shape[0] * q.shape[1] * D
            and qs.numel() >= q.shape[0] * q.shape[1] * (D // 32)
            and qc.data_ptr() % 8 == 0,
            "quant_out needs contiguous one-byte codes [rows, Hq * 128] (8-byte aligned) and scales "
            "[rows, Hq * 4] on q's device",
        )
        if out is None:
            out = q  # placeholder: the fused-quant kernel never touches the bf16 output
    if out is None:
        out = torch.empty_like(q)
    if rows == 0:
        return None if quant else out
    num_heads = q.shape[1]
    group = check_operands(q, out, kv_cache, topk_idx, block_table)
    require(
        seq_lens.dtype == torch.int32 and seq_lens.stride(-1) == 1,
        "seq_lens must be int32 with a unit last stride",
    )
    require(
        seq_lens.dim() == 1 and block_table.dim() == 2,
        "seq_lens 1-D, block_table 2-D",
    )
    require(rows == seq_lens.shape[0] * query_len, "rows must be reqs * query_len")
    require(
        block_table.shape[0] >= seq_lens.shape[0],
        "block_table needs a row per request",
    )
    require(seq_lens.device == q.device, "all operands must be on q's device")
    dev = q.device.index
    if splits is None:
        splits = 1
        if rows * hkv <= MAX_SPLIT_ROWS:
            splits = decode_splits(rows * hkv, topk, _cu_count(dev))
            if select:
                # every split repeats the selection, and 4 reproduces amd-kernels' schedule bit for bit
                splits = min(splits, 4)
    require(1 <= splits <= MAX_SPLITS, f"splits must be in [1, {MAX_SPLITS}]")
    require(
        splits == 1 or rows * hkv <= MAX_SPLIT_ROWS,
        f"splits > 1 needs rows * Hkv <= {MAX_SPLIT_ROWS}",
    )
    require(
        xcds in (None, 0, 8), "xcds must be 0 (plain grid) or 8 (gfx950's XCD count)"
    )
    if xcds is None:
        # The XCD-aware 1-D grid only pays when splits of a row must share an L2; with one
        # workgroup per unit the plain (row, kv head) grid skips its runtime divisions.
        xcds = 0
        if splits > 1:
            # The grid assumes workgroup b runs on XCD b % 8 (gfx950), so any other count,
            # or a failed query (get_num_xcds logs it), leaves the plain grid.
            with torch.cuda.device(q.device):
                xcds = 8 if get_num_xcds(default=0) == 8 else 0
    if late_v is None:
        late_v = decode_late_v(rows * hkv * splits, _cu_count(dev))
    if workspace is not None:
        require(
            isinstance(workspace, tuple)
            and len(workspace) == 2
            and all(isinstance(t, torch.Tensor) for t in workspace),
            "workspace must be the (partials, tickets) tensors of sparse_pa_nvfp4_decode_alloc",
        )
        wp, wt = workspace
        require(
            wp.device == q.device and wt.device == q.device,
            "workspace must be on q's device",
        )
        require(
            wp.dtype == torch.float32 and wt.dtype == torch.int32,
            "workspace partials must be float32 and tickets int32",
        )
        require(
            wp.is_contiguous() and wt.is_contiguous(),
            "workspace tensors must be contiguous",
        )
        require(
            wp.numel() >= _PART_NUMEL and wt.numel() >= _TICKETS_NUMEL,
            f"workspace needs {_PART_NUMEL} partials and {_TICKETS_NUMEL} tickets",
        )
        require(
            wp.data_ptr() % 16 == 0 and wt.data_ptr() % 4 == 0,
            "workspace partials must be 16-byte and tickets 4-byte aligned",
        )
    ks, vs, c = host_scales(q, k_scale, v_scale, sm_scale)
    # An unsplit launch never touches the split scratch (~150 MiB): pass placeholders.
    unit = unit_scale(dev)
    part, cnt = (workspace or _split_buffers(dev)) if splits > 1 else (unit, unit)
    if xcds:
        grid_x = -(-(rows * hkv) // xcds) * xcds * splits
    else:
        grid_x = rows
    pins = bool(init_blocks or local_blocks)
    if select:
        score, s_head, s_row, width = (
            index_score.data_ptr(),
            index_score.stride(0),
            index_score.stride(1),
            index_score.shape[2],
        )
    else:  # placeholders the unfused kernel never reads
        score, s_head, s_row, width = topk_idx.data_ptr(), 0, 0, 0
    with torch.cuda.device(q.device):
        _run_compiled(
            _get_kernel(splits, topk, xcds, late_v, select, pins, quant, dev),
            q.data_ptr(),
            kv_cache.data_ptr(),
            topk_idx.data_ptr(),
            block_table.data_ptr(),
            seq_lens.data_ptr(),
            out.data_ptr(),
            ks.data_ptr(),
            vs.data_ptr(),
            part.data_ptr(),
            cnt.data_ptr(),
            part.numel() * part.element_size(),
            rows,
            query_len,
            num_heads,
            hkv,
            group,
            grid_x,
            topk_idx.stride(0),
            topk_idx.stride(1),
            block_table.stride(0),
            kv_cache.stride(0),
            c,
            score,
            s_head,
            s_row,
            width,
            init_blocks,
            local_blocks,
            qc.data_ptr() if quant else q.data_ptr(),
            qs.data_ptr() if quant else q.data_ptr(),
            torch.cuda.current_stream(q.device),
        )
    return None if quant else out


# decode rows the in-kernel selection was measured to pay at: 8..256 rows (#8575), and 512 rows
# (64 requests x 8 query rows, MiniMax-M3.1 TP4 k7 verify, 142K context: -2.6 us a layer)
SELECT_MAX_ROWS = 512


def decode_select_supported(rows: int, topk: int = 16) -> bool:
    """Whether ``sparse_pa_nvfp4_decode(index_score=...)`` should replace a selector launch
    for ``rows`` decode rows: the row counts it was measured to pay at."""
    return topk == 16 and 1 <= rows <= SELECT_MAX_ROWS
