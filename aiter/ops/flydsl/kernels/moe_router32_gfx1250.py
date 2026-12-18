# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MoE router GEMM + biased sigmoid top-k (+ MXFP4 token rows) for small decode batches (gfx1250, FlyDSL).

The bytes of ``moe_router_topk_gfx1250`` at ``split_k`` 8 with ``quant_rows`` 0 or 1: the same chains (K split ``s``
covers ``[s*K/8, (s+1)*K/8)`` in 32-wide WMMA steps from a zero accumulator, router weight as operand A, activation
as operand B, the same fragment slots), the same split-order sum and bf16 rounding of the logits, the same gate
arithmetic and the same MX helpers (block amax as an fp32 max of |x|, the A1 e8m0 rule, the pk8 convert). The
split-k kernel's grid too -- one cluster of 16 workgroups per 16-row token tile, workgroup ``c`` = (K split
``c // 2``, expert group ``c % 2``), wave ``w`` running the 24-step chain of 16-expert slice ``4 * (c % 2) + w`` --
with the 8-row layout's data movement (``moe_router8_gfx1250``) for a full 16-row tile:

* the tile's x rows of the split are loaded once per workgroup and staged in LDS as WMMA B fragments (the split-k
  kernel loads them per wave and step, the same lines four times); each workgroup quantizes half of the split's
  MXFP4 blocks while staging (the split-k kernel quantizes after the cluster barrier, before gating);
* all 24 K steps of a wave's weights are issued at entry (the split-k kernel keeps 8 in flight);
* the gate's bias / num_valid_rows loads are issued before the cluster barrier; after it, wave 0 of workgroup
  ``c`` gates row ``c`` of the tile.

``wfrag``: ``w`` is the router weight in WMMA-fragment order (``router32_weight_frag``: the same bf16 values, each
wave's 24 K steps of A fragments contiguous), so each weight load reads 512 contiguous bytes instead of 32 bytes of
16 rows 12 KB apart. ``gdpp``: the gate's wave maxima by DPP / permlanex16 instead of LDS shuffles. ``gpk``: the
partials stored lane-packed (experts l, l+32, l+64, l+96 adjacent), the gate reading each split with one 16-byte
load. None of the three changes a value or an order of arithmetic.

Benchmark-only knobs (wrong outputs where noted): ``ablate`` bit 1 no gate, 2 no quant, 4 no weight loads / WMMA,
8 empty kernel; ``stamp`` writes per-wave steady-counter stamps after ``ws``'s workspace (``STAMP_OFFSET`` fp32
words in, ``STAMP_SLOTS`` per wave).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.rocdl import cluster
from flydsl.expr.typing import Int32, T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.buffer_ops import buffer_load, buffer_store, create_buffer_resource_from_addr
from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import make_lds_copy_ops

EXPERTS = 128
WAVE = 32
TILE = 16  # token rows of a cluster
MAX_ROWS = 32  # rows the dispatcher sends here (the grid takes any m: one cluster per 16 rows)
SPLIT = 8
GROUPS = 2
CSIZE = SPLIT * GROUPS
WAVES = 4
LOG2E = 1.4426950408889634
RENORM_SUM_FLOOR = 1e-20
FLT_MIN = 1.1754943508222875e-38
SLICES = EXPERTS // TILE  # 16-expert slices
_XOR16_LO = 0x76543210  # permlanex16 selectors: lane l <-> l ^ 16
_XOR16_HI = 0xFEDCBA98 - (1 << 32)
STAMP_OFFSET = 65536
STAMP_SLOTS = 8
STAMP_WORDS = 64 * WAVES * STAMP_SLOTS  # up to 4 tiles


def _rsrc(addr, nbytes=None):
    return create_buffer_resource_from_addr(fx.Int64(addr), num_records_bytes=nbytes)


def _ld(rsrc, idx, words, cpol=0):
    return buffer_load(rsrc, fx.Int32(idx), vec_width=words, dtype=T.i32, cache_modifier=cpol)


def _uni(v):
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.as_ir_value(fx.Int32(v))))


def _rmem(v, n, dtype):
    t = fx.make_rmem_tensor(n, dtype)
    t.store(v if isinstance(v, fx.Vector) else fx.Vector(v))
    return t


def _cat2(lo, hi):
    return Vec(lo).shuffle(Vec(hi), list(range(8)))


def _now32():
    from flydsl._mlir.dialects import llvm as _llvm

    return fx.Int32(fx.Int64(_llvm.call_intrinsic(T.i64, "llvm.readsteadycounter", [], [], [])) & fx.Int64(0x7FFFFFFF))


def router32_weight_frag(w):
    """The router weight ``w`` (bf16 ``[128, K]``) in WMMA-fragment order, for ``wfrag``: ``[s][slice][j][h][kgrp]
    [r][8]`` = ``w[16 slice + r, s K/8 + 32 j + 16 h + 8 kgrp + (0..8)]`` -- wave (split ``s``, slice) reads its 24
    steps as 48 contiguous 512-byte loads, lane ``16 kgrp + r`` the 16 bytes its A fragment holds."""
    e, k = w.shape
    steps = k // SPLIT // 32
    assert e == EXPERTS and steps * 32 * SPLIT == k
    return w.view(SLICES, TILE, SPLIT, steps, 2, 2, 8).permute(2, 0, 3, 4, 5, 1, 6).contiguous()


def _wave_max_dpp(v):
    """max of ``v`` over the wave, in every lane: quad xor 1, quad xor 2, row_ror 4, row_ror 8 (the 16-lane row's
    max), then permlanex16 (the other row). Same value as the xor-shuffle butterfly (max is exact)."""
    for ctrl in (0xB1, 0x4E, 0x124, 0x128):
        iv = fx.as_ir_value(v.bitcast(fx.Int32))
        o = fx.Int32(rocdl.update_dpp(T.i32, iv, iv, ctrl, 0xF, 0xF, False)).bitcast(fx.Float32)
        v = fx.maxnumf(v, o)
    vi = fx.as_ir_value(v)
    x16 = fx.Float32(
        rocdl.permlanex16(T.f32, vi, vi, fx.as_ir_value(fx.Int32(_XOR16_LO)), fx.as_ir_value(fx.Int32(_XOR16_HI)),
                          False, False)
    )
    return fx.maxnumf(v, x16)


def build_router32_module(
    K: int = 6144,
    topk: int = 4,
    need_renorm: bool = True,
    routed_scaling_factor: float = 1.0,
    quant: int = 1,
    w_cpol: int = 0,
    xpf: int = 3,
    ablate: int = 0,
    stamp: bool = False,
    wlds: bool = False,
    swz: bool = True,
    wfrag: bool = False,
    gdpp: bool = False,
    gpk: bool = False,
):
    """Launcher ``(x, w, bias, num_valid_rows, ws, topk_weights, topk_ids, m, lda, has_nvr, xq, xs, stream)``;
    ``ws`` holds ``ceil(m/16) * 8 * 16 * 128`` fp32 (the split-k kernel's), ``xq`` / ``xs`` receive the MXFP4 rows
    (``quant`` 1; unread at 0); ``w``: ``router32_weight_frag`` of the weight with ``wfrag``, else the weight."""
    from aiter.ops.flydsl.kernels.moe_fused_route_quant_scatter import _ROUND_MODE, _cvt_scalef32_pk8_fp4_bf16
    from aiter.ops.flydsl.kernels.quant_utils import emit_mx_e8m0_scale
    from aiter.utility.mx_types import MxDtypeInt

    if quant not in (0, 1):
        raise ValueError(f"quant must be 0 or 1, got {quant}")
    if wlds and wfrag:
        raise ValueError("wlds and wfrag are alternatives")
    if wlds and (K // SPLIT // 32) % 8:
        raise ValueError("wlds needs a multiple of 8 K steps per split")
    if not 1 <= topk <= 4:
        raise ValueError("topk must be in [1, 4]")
    chunk = K // SPLIT
    steps = chunk // 32
    if chunk * SPLIT != K or steps * 32 != chunk:
        raise ValueError(f"K {K} is not a multiple of 256")
    blocks = TILE * steps  # MX blocks (32 values, 64 B) of the tile's split of x
    xr = -(-blocks // (WAVES * WAVE))  # blocks per thread
    q_own = -(-xr // 2)  # expert group 0 quantizes the blocks of r < q_own, group 1 the rest
    lds_bytes = steps * 4 * TILE * 16
    # wlds: each wave's 16 weight rows of the split also go through LDS (coalesced 512 B loads, then the A fragment
    # from LDS), a private region per wave
    w_lds_wave = steps * 4 * TILE * 16
    lds_total = lds_bytes + (WAVES * w_lds_wave if wlds else 0)
    ws_tile = SPLIT * TILE * EXPERTS  # fp32 words of a tile's partials
    scale = float(routed_scaling_factor)
    neg_inf = float("-inf")
    name = (
        f"moe_router16c_topk_k{K}_t{topk}_r{int(need_renorm)}_q{quant}_w{w_cpol}_xp{xpf}"
        f"{'' if scale == 1.0 else '_sc'}{f'_ab{ablate}' if ablate else ''}{'_st' if stamp else ''}"
        f"{'_wl' if wlds else ''}{'' if swz else '_nsw'}{'_wf' if wfrag else ''}{'_gd' if gdpp else ''}"
        f"{'_gp' if gpk else ''}"
    )

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.Int32, lds_total // 4, 16]

    def lds_slot(j, half, kgrp, tok):
        """Byte offset of the 16 B B-fragment chunk (K step j, half, kgrp) of tile row tok. ``swz``: the row's
        position in its 256 B line rotated by j, so the staging stores (consecutive lanes: consecutive j, one row)
        spread over the banks; the fragment reads (16 rows of one j) stay a permutation of the line."""
        if swz:
            return (((j * 2 + half) * 2 + kgrp) * TILE + ((tok + j) % TILE)) * 16
        return (((j * 2 + half) * 2 + kgrp) * TILE + tok) * 16

    def w_slot_store(g, lane, rr):
        """wlds: byte offset (in the wave's region) of the 16 B lane ``lane`` loads for row rr, segment g: step
        8 g + lane // 4, piece (half, kgrp) = ((lane % 4) // 2, lane % 2), i.e. line 32 g + lane; ``swz`` puts the
        row at position (rr + lane) % 16 of that line (one row's 32 lanes: 32 lines, 2 lanes per bank group)."""
        if swz:
            return ((32 * g + lane) * TILE + ((rr + lane) % TILE)) * 16
        return ((32 * g + lane) * TILE + rr) * 16

    def w_slot_load(j, half, kgrp, r):
        """wlds: the A fragment's 16 B of step j, half, kgrp, row r (w_slot_store's line 4 j + 2 half + kgrp)."""
        line = (j * 2 + half) * 2 + kgrp
        if swz:
            return (line * TILE + ((r + 4 * (j % 8) + 2 * half + kgrp) % TILE)) * 16
        return (line * TILE + r) * 16

    def gate_row(ws_rs, ws_base, row_local, row, lane, bias_v, has_nvr, nvr):
        """(weight, id) of top-k slot ``lane`` (lanes < topk) of token ``row``: moe_router_topk's _gate_row."""
        ept = EXPERTS // WAVE
        if gpk:
            pv = [Vec(buffer_load(ws_rs, ws_base + (sidx * TILE + row_local) * EXPERTS + lane * ept,
                                  vec_width=ept, dtype=T.f32))
                  for sidx in range_constexpr(SPLIT)]
            parts = [[fx.Float32(pv[sidx][i]) for i in range_constexpr(ept)] for sidx in range_constexpr(SPLIT)]
        else:
            parts = [
                [fx.Float32(buffer_load(ws_rs, ws_base + (sidx * TILE + row_local) * EXPERTS + lane + WAVE * i,
                                        vec_width=1, dtype=T.f32))
                 for i in range_constexpr(ept)]
                for sidx in range_constexpr(SPLIT)
            ]
        vals, orig, idxs = [], [], []
        for i in range_constexpr(ept):
            total = parts[0][i]
            for sidx in range_constexpr(1, SPLIT):
                total = total + parts[sidx][i]
            logit = total.to(fx.BFloat16).to(fx.Float32)
            e2 = fx.exp2((-logit) * fx.Float32(LOG2E))
            score = fx.Float32(rocdl.rcp(T.f32, fx.Float32(1.0) + e2))
            score = (score < fx.Float32(FLT_MIN)).select(fx.Float32(0.0), score)
            is_nan = score != score  # noqa: PLR0124 -- traced value: the NaN test
            orig.append(is_nan.select(fx.Float32(0.0), score))
            v = score + bias_v[i]
            v = (v != v).select(fx.Float32(neg_inf), v)  # noqa: PLR0124
            vals.append(v)
            idxs.append(lane + WAVE * i)

        def cas(a, b):
            sw = vals[a] < vals[b]
            vals[a], vals[b] = sw.select(vals[b], vals[a]), sw.select(vals[a], vals[b])
            orig[a], orig[b] = sw.select(orig[b], orig[a]), sw.select(orig[a], orig[b])
            idxs[a], idxs[b] = sw.select(idxs[b], idxs[a]), sw.select(idxs[a], idxs[b])

        for a, b in ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2)):
            cas(a, b)

        cursor = fx.Int32(0)
        wsum = fx.Float32(0.0)
        my_id = fx.Int32(0)
        my_w = fx.Float32(0.0)
        for k in range_constexpr(topk):
            head_v = fx.Float32(neg_inf)
            head_i = fx.Int32(0)
            head_o = fx.Float32(0.0)
            for i in range_constexpr(ept - 1, -1, -1):
                at = cursor == i
                head_v = at.select(vals[i], head_v)
                head_i = at.select(idxs[i], head_i)
                head_o = at.select(orig[i], head_o)
            if gdpp:
                mx = _wave_max_dpp(head_v)
            else:
                mx = head_v
                for off in (16, 8, 4, 2, 1):
                    mx = fx.maxnumf(mx, mx.shuffle_xor(fx.Int32(off), fx.Int32(WAVE)))
            mask = fx.Int32(rocdl.ballot(T.i32, head_v == mx))
            win = (mask != 0).select(fx.Int32(fx.cttz(mask)), fx.Int32(0))
            win_id = fx.Int32(rocdl.readlane(T.i32, head_i, win))
            won = (cursor < ept) & (head_i == win_id)
            mine = won.select(head_o, fx.Float32(0.0))
            cursor = cursor + won.select(fx.Int32(1), fx.Int32(0))
            weight = fx.Int32(rocdl.readlane(T.i32, mine.bitcast(fx.Int32), win_id & (WAVE - 1))).bitcast(fx.Float32)
            is_k = lane == k
            my_id = is_k.select(win_id, my_id)
            my_w = is_k.select(weight, my_w)
            if const_expr(need_renorm):
                wsum = wsum + weight
        if const_expr(need_renorm):
            inv = fx.Float32(scale) / fx.maxnumf(wsum, fx.Float32(RENORM_SUM_FLOOR))
        else:
            inv = fx.Float32(scale)
        out_w = my_w * inv
        pad = (has_nvr != 0) & (row >= nvr)
        out_w = pad.select(fx.Float32(0.0), out_w)
        out_id = pad.select(fx.Int32(-1), my_id)
        return out_w, out_id

    def quant_block(ch, tok, blk, xq_rs, xs_rs, valid):
        """MXFP4 bytes + E8M0 of MX block ``blk`` of token ``tok`` from its 32 bf16 (4 chunks of 8, K order): the
        split-k kernel's _quant_step on one thread (amax: fp32 max of |x| over the block, order-free). Stores
        masked by ``valid`` (the descriptors' bounds drop the others)."""
        bfs = [Vec(ch[cc]).bitcast(fx.BFloat16) for cc in range(4)]
        amax = fx.Float32(0.0)
        for cc in range_constexpr(4):
            f32x8 = bfs[cc].to(fx.Float32)
            for i in range_constexpr(8):
                amax = fx.max(amax, abs(f32x8[i]))
        e8m0 = fx.Int32(emit_mx_e8m0_scale(amax, mode=_ROUND_MODE, dtype=MxDtypeInt.FP4_E2M1))
        sc = (e8m0 << fx.Int32(23)).bitcast(fx.Float32)
        pq = [fx.Int32(_cvt_scalef32_pk8_fp4_bf16(bfs[cc], sc, i32_ty=T.i32)) for cc in range(4)]
        buffer_store(Vec.from_elements(pq, fx.Int32), xq_rs, tok * (K // 2) + blk * 16, mask=valid,
                     offset_is_bytes=True)
        buffer_store(fx.Uint8(e8m0), xs_rs, tok * (K // 32) + blk, mask=valid, offset_is_bytes=True)

    def stage_block(ch, j, tok_local, tok, s, own, m, lds_idx, lds_store_b128, xq_rs, xs_rs):
        for cc in range_constexpr(4):
            lds_store_b128(lds_idx, lds_slot(j, cc // 2, cc % 2, tok_local), ch[cc])
        if quant and not (ablate & 2):
            quant_block(ch, tok, s * steps + j, xq_rs, xs_rs, own & (tok < m))

    def store_partials(acc, ws_rs, ws_base, s, slc, lane16, kgrp):
        av = Vec(acc)
        if gpk:
            # expert e at lane-packed position (e % 32) * 4 + e // 32; acc[i] is expert 16 slc + 8 kgrp + i
            e_lo = (slc % 2) * TILE + kgrp * 8
            rowb = ws_base + (s * TILE + lane16) * EXPERTS + slc // 2
            for i in range_constexpr(8):
                buffer_store(fx.Float32(av[i]), ws_rs, rowb + (e_lo + i) * (EXPERTS // WAVE))
            return
        for half in range_constexpr(2):
            part = Vec.from_elements([av[half * 4 + i] for i in range_constexpr(4)], fx.Float32)
            buffer_store(part, ws_rs, ws_base + (s * TILE + lane16) * EXPERTS + slc * TILE + kgrp * 8 + half * 4)

    def store_gate(ws_rs, ws_base, row_local, row, lane, bias_v, has_nvr, nvr, tw_rs, ti_rs):
        out_w, out_id = gate_row(ws_rs, ws_base, row_local, row, lane, bias_v, has_nvr, nvr)
        buffer_store(out_w, tw_rs, row * topk + lane, mask=lane < topk)
        buffer_store(out_id, ti_rs, row * topk + lane, mask=lane < topk)

    @flyc.kernel(name=name, known_block_size=[WAVES * WAVE, 1, 1])
    def router16c_kernel(
        x: fx.Pointer,
        w: fx.Pointer,
        bias: fx.Pointer,
        num_valid_rows: fx.Pointer,
        ws: fx.Pointer,
        topk_weights: fx.Pointer,
        topk_ids: fx.Pointer,
        m: Int32,
        lda: Int32,
        has_nvr: Int32,
        xq_p: fx.Pointer,
        xs_p: fx.Pointer,
    ):
        if const_expr(not (ablate & 8)):
            tid = fx.Int32(fx.thread_idx.x)
            bid = fx.Int32(fx.block_idx.x)
            wave = _uni(tid // WAVE)
            lane = tid % WAVE
            lane16 = lane % TILE
            kgrp = lane // TILE
            mt = bid // CSIZE
            c = bid % CSIZE
            s = c // GROUPS
            ng = c % GROUPS
            row0 = mt * TILE
            ws_base = mt * ws_tile
            ws_rs = _rsrc(fx.Int64(fx.ptrtoint(ws)))

            # stamps: a tight descriptor, so the masked lanes' stores fall outside it
            st_rs = _rsrc(fx.Int64(fx.ptrtoint(ws)) + fx.Int64(STAMP_OFFSET * 4), STAMP_WORDS * 4)

            def stamp_at(slot):
                if const_expr(stamp):
                    buffer_store(_now32(), st_rs, (bid * WAVES + wave) * STAMP_SLOTS + slot, mask=lane == 0)

            stamp_at(0)
            lds_all = fx.SharedAllocator().allocate(SharedStorage).peek()
            lds_idx = fx.Int64(fx.ptrtoint(fx.recast_iter(fx.Uint8, lds_all.buf.ptr)))
            lds_load_b128, lds_store_b128 = make_lds_copy_ops(128)

            # x first (L2-resident: the previous launch wrote it): MX block b = tok_local * steps + j of the
            # tile's split -> thread tid + 128 r. Rows >= m (and blocks past the split) fall outside the
            # descriptor: no memory traffic, zeros in LDS (their WMMA columns are never read).
            x_rs = _rsrc(fx.Int64(fx.ptrtoint(x)), m * lda * 2)
            rb = [tid + WAVES * WAVE * r for r in range(xr)]
            rlive = [rb[r] < blocks for r in range(xr)]
            rtl = [rlive[r].select(rb[r], fx.Int32(0)) // steps for r in range(xr)]
            rj = [rlive[r].select(rb[r], fx.Int32(0)) % steps for r in range(xr)]
            rtok = [row0 + rtl[r] for r in range(xr)]
            rrow = [rlive[r].select(rtok[r], m) for r in range(xr)]
            rdw = [(rrow[r] * lda + s * chunk + rj[r] * 32) // 2 for r in range(xr)]
            xc = [[Vec(_ld(x_rs, rdw[r] + cc * 4, 4)) for cc in range_constexpr(4)] for r in range_constexpr(xr)]
            rocdl.sched_barrier(0)
            # this wave's 24 K steps of weights, all in flight at once (the split-k kernel's A fragment: K
            # [32 j + 8 kgrp, +8) and [32 j + 16 + 8 kgrp, +8) of expert row 16 slice + lane16)
            w_rs = _rsrc(fx.Int64(fx.ptrtoint(w)), EXPERTS * K * 2)
            slc = ng * WAVES + wave
            a_dw = ((slc * TILE + lane16) * K + s * chunk + kgrp * 8) // 2
            wa = None
            if const_expr(not (ablate & 4) and not wlds):
                if const_expr(wfrag):
                    # router32_weight_frag: wave (s, slc)'s block of 24 steps x 2 halves x 32 lanes x 16 B
                    f_dw = (s * SLICES + slc) * (steps * 256) + lane * 4
                    wa = [[Vec(_ld(w_rs, f_dw + (j * 2 + h) * 128, 4, w_cpol)) for h in range_constexpr(2)]
                          for j in range_constexpr(steps)]
                elif const_expr(ablate & 16):
                    a_co = ((slc * TILE) * K + s * chunk) // 2 + lane * 4
                    wa = [[Vec(_ld(w_rs, a_co + (j * 2 + h) * 128, 4, w_cpol)) for h in range_constexpr(2)]
                          for j in range_constexpr(steps)]
                else:
                    wa = [[Vec(_ld(w_rs, a_dw + j * 16 + h * 8, 4, w_cpol)) for h in range_constexpr(2)]
                          for j in range_constexpr(steps)]
            wl = None
            nseg = steps // 8  # 256-element (512 B) segments of a row's split
            if const_expr(not (ablate & 4) and wlds):
                # row rr of the slice, segment g: lane l holds K [g*256 + 8 l, +8) of the split = step 8 g + l // 4,
                # piece (half, kgrp) = ((l % 4) // 2, l % 2)
                w_row_dw = ((slc * TILE) * K + s * chunk) // 2 + lane * 4
                wl = [[Vec(_ld(w_rs, w_row_dw + rr * (K // 2) + g * 128, 4, w_cpol)) for rr in range_constexpr(TILE)]
                      for g in range_constexpr(nseg)]
            rocdl.sched_barrier(0)
            bias_rs = _rsrc(fx.Int64(fx.ptrtoint(bias)))
            bias_v = [fx.Float32(buffer_load(bias_rs, lane + WAVE * i, vec_width=1, dtype=T.f32))
                      for i in range_constexpr(EXPERTS // WAVE)]
            nvr = fx.Int32(buffer_load(_rsrc(fx.Int64(fx.ptrtoint(num_valid_rows))), fx.Int32(0), vec_width=1,
                                       dtype=T.i32))
            xq_rs = _rsrc(fx.Int64(fx.ptrtoint(xq_p)), m * (K // 2))
            xs_rs = _rsrc(fx.Int64(fx.ptrtoint(xs_p)), m * (K // 32))
            for r in range_constexpr(xr):
                rocdl.sched_barrier(0)
                if rlive[r]:
                    stage_block(xc[r], rj[r], rtl[r], rtok[r], s, (ng == 0) == (r < q_own), m, lds_idx,
                                lds_store_b128, xq_rs, xs_rs)
            rocdl.s_wait_dscnt(0)
            stamp_at(1)
            rocdl.s_barrier_signal(-1)
            rocdl.s_barrier_wait(-1)
            stamp_at(2)

            def x_frag(j):
                return _cat2(
                    lds_load_b128(lds_idx, lds_slot(j, 0, kgrp, lane16)),
                    lds_load_b128(lds_idx, lds_slot(j, 1, kgrp, lane16)),
                ).bitcast(fx.BFloat16)

            w_lds0 = lds_bytes + wave * w_lds_wave

            def w_store_seg(g):
                for rr in range_constexpr(TILE):
                    lds_store_b128(lds_idx, w_lds0 + w_slot_store(g, lane, rr), wl[g][rr])
                    wl[g][rr] = None

            def w_frag(j):
                return _cat2(
                    lds_load_b128(lds_idx, w_lds0 + w_slot_load(j, 0, kgrp, lane16)),
                    lds_load_b128(lds_idx, w_lds0 + w_slot_load(j, 1, kgrp, lane16)),
                ).bitcast(fx.BFloat16)

            acc = fx.full(8, 0.0, fx.Float32)
            if const_expr(not (ablate & 4) and wlds):
                wmma = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
                for g in range_constexpr(nseg):
                    rocdl.sched_barrier(0)
                    w_store_seg(g)
                    rocdl.sched_barrier(0)
                    for jj in range_constexpr(8):
                        j = g * 8 + jj
                        ta = _rmem(acc, 8, fx.Float32)
                        fx.gemm(wmma, ta, _rmem(w_frag(j), 16, fx.BFloat16), _rmem(x_frag(j), 16, fx.BFloat16), ta)
                        acc = ta.load()
            if const_expr(not (ablate & 4) and not wlds):
                wmma = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
                pend = [x_frag(j) for j in range_constexpr(min(xpf, steps))]
                for j in range_constexpr(steps):
                    if const_expr(j + xpf < steps):
                        pend.append(x_frag(j + xpf))
                    rocdl.sched_barrier(0)
                    ta = _rmem(acc, 8, fx.Float32)
                    fx.gemm(wmma, ta, _rmem(_cat2(wa[j][0], wa[j][1]).bitcast(fx.BFloat16), 16, fx.BFloat16),
                            _rmem(pend[j], 16, fx.BFloat16), ta)
                    acc = ta.load()
                    pend[j] = None
                    wa[j] = None
                    rocdl.sched_barrier(0)
            stamp_at(3)
            # acc[i]: expert 16 slc + 8 kgrp + i of tile row lane16 -> ws [tile][split][row][expert]
            if row0 + lane16 < m:
                store_partials(acc, ws_rs, ws_base, s, slc, lane16, kgrp)
            fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Release)
            cluster.cluster_barrier()
            fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Acquire)
            stamp_at(4)
            if const_expr(not (ablate & 1)):
                tw_rs = _rsrc(fx.Int64(fx.ptrtoint(topk_weights)), m * (topk * 4))
                ti_rs = _rsrc(fx.Int64(fx.ptrtoint(topk_ids)), m * (topk * 4))
                if (wave == 0) & (row0 + c < m):
                    store_gate(ws_rs, ws_base, c, row0 + c, lane, bias_v, has_nvr, nvr, tw_rs, ti_rs)
            stamp_at(5)

    @flyc.jit
    def launch(
        x: fx.Pointer,
        w: fx.Pointer,
        bias: fx.Pointer,
        num_valid_rows: fx.Pointer,
        ws: fx.Pointer,
        topk_weights: fx.Pointer,
        topk_ids: fx.Pointer,
        m: fx.Int32,
        lda: fx.Int32,
        has_nvr: fx.Int32,
        xq: fx.Pointer,
        xs: fx.Pointer,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        tiles = (m + (TILE - 1)) // TILE
        router16c_kernel(x, w, bias, num_valid_rows, ws, topk_weights, topk_ids, m, lda, has_nvr, xq, xs).launch(
            grid=(fx.Int64(tiles * CSIZE), 1, 1),
            block=(WAVES * WAVE, 1, 1),
            cluster=(CSIZE, 1, 1),
            stream=stream,
        )

    return launch


__all__ = ["build_router32_module", "router32_weight_frag", "MAX_ROWS", "STAMP_OFFSET", "STAMP_SLOTS", "STAMP_WORDS"]
