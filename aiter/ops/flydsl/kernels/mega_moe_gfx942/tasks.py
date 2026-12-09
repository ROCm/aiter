# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The GEMM tasks of the main and the small kernel on ``kloop._make_core``: gemm1 (128
inter cols of gate + up, SiLU(gate) * up quantized to fp8 a2 per (row, 128 cols)) and
gemm2 (NO out cols times the route weight, a bf16 tile in LDS for the caller's scatter);
the accumulators rescale at each 128-K group by the ratio of consecutive scales (LDS
tables from ``RATIO``; a zero scale acts as 1).
"""

from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..act import silu_clamped_mul_batch, silu_mul_batch
from .cvt import _abs_bits, _amax_floor, _channel_factor, _fp8x4_pack
from .hw import CM_SC1
from .kloop import _dispatch_rows, _make_core
from .mem import (
    _global_i32_at,
    _ld,
    _lds_f32_store_masked,
    _rsrc,
    buffer_store,
    lds_typed_ptr,
    lds_vec_load,
)

NW = 8  # waves per workgroup
NT = 64 * NW
NI = 128  # gemm1 inter cols per task
NIW, NC1 = NI // NW, NI // NW // 16  # gemm1 cols per wave, its 16-col blocks
WT_AUX = CM_SC1  # a2 written through (a gemm2 task on another XCD may read it)


def task_context(lds_ptr, H, I, E_LOCAL, BM, ARB, PF, NO, ROWV, LIMIT, LDS_BYTES):
    """The trace-time constants and LDS views of a kernel's GEMM tasks."""
    k = SimpleNamespace(**locals())
    k.NOW, k.NC2 = NO // NW, NO // NW // 16
    k.RATIO, k.G1N, k.G2N = 2 * BM * ARB, H // 128, I // 128
    k.lds_i32 = fx.Int32(fx.ptrtoint(lds_ptr))
    k.lds = lds_typed_ptr(k.lds_i32, T.i32)
    k.lds_f32 = lds_typed_ptr(k.lds_i32, T.f32)
    return k


def _ratio_store(k, item, G, raw=False):
    """LDS ratio[g][r] and fin[r] of one pass's scale loads (visible after the K loop's
    first barrier). ``raw``: only the divisor's zero acts as 1, prv and fin stay as
    loaded (the a2 scales of valid rows are never 0): no wait for prv before the
    division, which would also wait for the W prefetch in flight."""
    one = fx.Float32(1.0)
    rr, g, ok, cur, prv = item
    cur = cur.bitcast(fx.Float32)
    prv = prv.bitcast(fx.Float32)
    cur_ok = (cur == fx.Float32(0.0)).select(one, cur)
    if const_expr(not raw):
        cur = cur_ok
        prv = (prv == fx.Float32(0.0)).select(one, prv)
    ratio = (g == 0).select(one, prv / cur_ok)
    _lds_f32_store_masked(k.lds_f32, k.RATIO // 4 + g * k.BM + rr, ratio, ok)
    _lds_f32_store_masked(
        k.lds_f32, k.RATIO // 4 + G * k.BM + rr, cur, ok & (g == G - 1)
    )


def _ratios(k, split, scale_src, G, R, srow_of, tx, raw=False):
    """-> (pre_a, post_a) of the K loop that build the ratio tables of rows [0, R) from
    the scales ``scale_src()`` -> (address, bytes) (row r's first at i32 ``srow_of(r)``).
    ``split``: every load in pre_a, the stores in post_a (after the first A tile's
    loads); else load and store pass by pass in pre_a. ``raw``: as _ratio_store's."""
    loaded = []

    def pre_a():
        rsrc = _rsrc(*scale_src())
        for p in range_constexpr(-(-(R * G) // NT)):
            idx = tx + p * NT
            r = idx // G
            g = idx % G
            ok = r < R
            rr = ok.select(r, fx.Int32(0))
            srow = srow_of(rr)
            item = (
                rr,
                g,
                ok,
                fx.Int32(_ld(rsrc, srow + g)),
                fx.Int32(_ld(rsrc, srow + fx.max(g - 1, fx.Int32(0)))),
            )
            if const_expr(split):
                loaded.append(item)
            else:
                _ratio_store(k, item, G, raw)

    def post_a():
        for item in loaded:
            _ratio_store(k, item, G, raw)

    return pre_a, (post_a if split else None)


def _group_hook(k, acc_rows):
    """The K loop's hook: at every 128-K group g, acc *= the rows' ratios[g]."""

    def hook(acc, kt, s):
        kk = s * 32  # K offset of MFMA step s in the ARB-K tile
        if const_expr(kk % 128 != 0):
            return
        gidx = kt * (k.ARB // 128) + fx.Int32(kk // 128)
        acc_rows(acc, gidx * k.BM)

    return hook


def _row_scales(k, scale_src, G, R, srow_of, tx):
    """-> (pre_a, post_a) of the K loop that put row r's one scale (i32 ``srow_of(r)``
    of ``scale_src()``) in fin[r] (after G ratio tables, as ``_ratios``), a padding
    row's 0 as 1: loads in pre_a, stores in post_a."""
    loaded = []

    def pre_a():
        rsrc = _rsrc(*scale_src())
        for p in range_constexpr(-(-R // NT)):
            r = tx + p * NT
            ok = r < R
            rr = ok.select(r, fx.Int32(0))
            loaded.append((rr, ok, fx.Int32(_ld(rsrc, srow_of(rr)))))

    def post_a():
        for rr, ok, cur in loaded:
            cur = cur.bitcast(fx.Float32)
            cur = (cur == fx.Float32(0.0)).select(fx.Float32(1.0), cur)
            _lds_f32_store_masked(k.lds_f32, k.RATIO // 4 + G * k.BM + rr, cur, ok)

    return pre_a, post_a


def _x_scales(k, per_row, split, scale_src, G, R, srow_of, tx, acc_rows):
    """(pre_a, post_a, hook) of gemm1's K loop for the x scales: per (row, 128-K
    group) the ratio tables and the group hook, ``per_row`` fin only."""
    if per_row:
        return (*_row_scales(k, scale_src, G, R, srow_of, tx), None)
    pre_a, post_a = _ratios(k, split, scale_src, G, R, srow_of, tx)
    return pre_a, post_a, _group_hook(k, acc_rows)


def _w_factor(bits, fp8w):
    """An output channel's W factor from its i32: fd2's exponent, or fp8 W's f32
    scale."""
    return bits.bitcast(fx.Float32) if fp8w else _channel_factor(bits)


def task_thread(tx, lane, wave):
    """(tx, lane, wave, lane // 16, lane % 16): a GEMM task's view of its thread."""
    return tx, lane, wave, lane // 16, lane % 16


@flyc.jit
def gemm1_task(
    k,
    a,
    e,
    n_valid,
    nb,
    row0,
    thread,
    *,
    bcm,
    a_src,
    row_base16,
    scale_src,
    srow_of,
    wait,
    split,
    done,
    wide=False,
    after_k=None,
    per_row=False,
    fp8w=False,
):
    """gemm1 of rows [row0, row0 + n_valid) on expert ``e``, inter cols [nb NI, (nb + 1)
    NI) (``wide``: a2 from row0's 64-bit base). A: ``a_src()`` -> (address, bytes), row
    r's 16 B units at ``row_base16(r)``; x scales: ``scale_src()``, row r's at
    ``srow_of(r)`` (one per 128-K group, ``per_row`` one). ``wait()``: before the A
    loads; ``split``: ratio loads before, their stores after the first A tile's loads;
    ``done()``: wave 0 once a2 is written; ``after_k()``: right after the K loop (the
    task waits for nothing more). ``fp8w``: fp8 W, ``a["w1e"]`` its f32 per-channel
    scales."""
    tx, lane, wave, lane_div_16, lane_mod_16 = thread
    H, I, BM, G1N, G2N = k.H, k.I, k.BM, k.G1N, k.G2N
    N2 = 2 * I
    col0 = nb * NI + wave * NIW
    cols = []
    for gu in range_constexpr(2):
        for c in range_constexpr(NC1):
            n0 = e * N2 + gu * I + col0 + c * 16
            cols.append(((gu, c), n0, (gu, c // 2)))
    exps = {
        (gu, c, v): fx.Int32(
            _global_i32_at(
                a["w1e"], e * N2 + gu * I + col0 + c * 16 + lane_div_16 * 4 + v
            )
        )
        for gu in range(2)
        for c in range(NC1)
        for v in range(4)
    }
    arg_a, a_num_bytes = a_src()
    core = _make_core(
        k,
        K=H,
        W_ROWS=k.E_LOCAL * N2,
        bcm=bcm,
        cols=cols,
        lane=lane,
        tx=tx,
        NT=NT,
        arg_w=a["w1"],
        arg_ws=a["w1s"],
        arg_a=arg_a,
        a_num_bytes=a_num_bytes,
        TR=True,
        FP8W=fp8w,
    )

    def acc_rows(acc, goff):
        for key in acc:
            for mi in range_constexpr(len(acc[key])):  # TR: lane = row mi*16 + L%16
                rt = k.lds_f32[k.RATIO // 4 + mi * 16 + goff + lane_mod_16]
                a4 = Vec(acc[key][mi].load())
                acc[key][mi].store(
                    Vec.from_elements([a4[v] * rt for v in range(4)], fx.Float32)
                )

    def epilogue(R, acc):
        """dequant -> act(gate)*up -> row amax over the lane's columns, lane groups and
        waves (LDS [row][NW]) -> fp8 a2 + f32 scale per (row, 128 cols), written
        through.
        """
        GPW = NI // 128  # quant groups per row of the task, waves per group
        WPG = NW // GPW
        MR = R // 16
        rows = [mi * 16 + lane_mod_16 for mi in range(MR)]
        valid = [r < n_valid for r in rows]
        fac = {key: _w_factor(v, fp8w) for key, v in exps.items()}
        rsc = [fx.Float32(k.lds_f32[k.RATIO // 4 + G1N * BM + r]) for r in rows]
        ys = {}
        for mi in range_constexpr(MR):
            for c in range_constexpr(NC1):
                g4 = acc[0, c][mi].load()
                u4 = acc[1, c][mi].load()
                gv = [fx.Float32(g4[v]) * (rsc[mi] * fac[0, c, v]) for v in range(4)]
                uv = [fx.Float32(u4[v]) * (rsc[mi] * fac[1, c, v]) for v in range(4)]
                if const_expr(k.LIMIT > 0):
                    ys[mi, c] = silu_clamped_mul_batch(gv, uv, fx.Float32(-k.LIMIT))
                else:
                    ys[mi, c] = silu_mul_batch(gv, uv)
        col = nb * NI + wave * NIW + lane_div_16 * 4
        for mi in range_constexpr(MR):
            am = fx.Int32(0)
            for c in range_constexpr(NC1):
                for v in range_constexpr(4):
                    am = fx.max(am, _abs_bits(ys[mi, c][v]))
            am = fx.max(am, am.shuffle_xor(16, 64))
            am = fx.max(am, am.shuffle_xor(32, 64))
            k.lds[rows[mi] * NW + wave] = am  # 4 lanes, same value
        gpu.barrier()
        if const_expr(wide):  # a2's descriptor starts at the block
            out_rs = _rsrc(a["a2"] + fx.Int64(row0) * I, BM * I)
        else:
            out_rs = _rsrc(a["a2"], fx.Int64(row0 + BM) * I)
        os_rs = _rsrc(a["a2s"], fx.Int64(row0 + BM) * (G2N * 4))
        grp = wave // WPG
        for mi in range_constexpr(MR):
            pv = Vec(
                lds_vec_load(
                    k.lds_i32,
                    (rows[mi] * NW + grp * WPG) * 4,
                    Vec.make_type(WPG, fx.Int32),
                    fx.Int32,
                    align=4 * WPG,
                )
            )
            am = fx.Int32(pv[0])
            for j in range_constexpr(1, WPG):
                am = fx.max(am, fx.Int32(pv[j]))
            s = (am == 0).select(
                fx.Float32(1.0), _amax_floor(am) * fx.Float32(1.0 / 240.0)
            )
            with fx.fastmath("afn"):  # v_rcp_f32, not an IEEE division
                inv = fx.Float32(1.0) / s
            srow = row0 + rows[mi]
            arow = rows[mi] if wide else srow
            for c in range_constexpr(NC1):
                q = _fp8x4_pack(*[ys[mi, c][v] * inv for v in range(4)])
                buffer_store(
                    q,
                    out_rs,
                    (arow * I + col + c * 16) // 4,
                    mask=valid[mi],
                    cache_modifier=WT_AUX,
                )
            buffer_store(
                s,
                os_rs,
                srow * G2N + nb * GPW + grp,
                mask=valid[mi] & (lane_div_16 == 0) & (wave % WPG == 0),
                cache_modifier=WT_AUX,
            )

    def run_rows(R):
        scales_pre, scales_post, hook = _x_scales(
            k, per_row, split, scale_src, G1N, R, srow_of, tx, acc_rows
        )

        def pre_a():  # the W prefetch is in flight
            if const_expr(wait is not None):
                wait()
            scales_pre()

        acc = core(R, row_base16, hook, pre_a=pre_a, post_a=scales_post)
        if const_expr(after_k is not None):
            after_k()
        epilogue(R, acc)
        rocdl.s_waitcnt(vmcnt=0)  # a2 written through
        gpu.barrier()
        if wave == 0:
            done()

    _dispatch_rows(k.ROWV, [n_valid <= fx.Int32(r) for r in k.ROWV[:-1]], run_rows)


@flyc.jit
def gemm2_task(
    k,
    a,
    e,
    n_valid,
    nb,
    row0,
    thread,
    *,
    bcm,
    a_src,
    row_base16,
    a2s_bytes,
    before,
    wait,
    split,
    weights,
    scatter,
    lgkm_wait=False,
    raw_scales=False,
    after_k=None,
    fp8w=False,
):
    """gemm2 of a2 rows [row0, row0 + n_valid) on expert ``e``, out cols [nb NO, (nb +
    1) NO): A as gemm1_task's, scales ``a["a2s"]``. ``before(R)``: first in pre_a, ->
    data for ``weights(R, data, mi)`` (the route weights of this lane's rows of 16-row
    block mi) and ``scatter(R, data)`` (sends the bf16 LDS tile [R, NO]); ``wait`` /
    ``split``: as gemm1_task's; ``raw_scales``: _ratio_store's ``raw``; ``after_k()``:
    right after the K loop; ``fp8w``: as gemm1_task's (``a["w2e"]``)."""
    tx, lane, wave, lane_div_16, lane_mod_16 = thread
    H, I, BM, G2N, NO, NOW, NC2 = k.H, k.I, k.BM, k.G2N, k.NO, k.NOW, k.NC2
    col0 = nb * NO + wave * NOW
    cols = [((0, c), e * H + col0 + c * 16, (0, c // 2)) for c in range(NC2)]
    exps = [
        fx.Int32(_global_i32_at(a["w2e"], e * H + col0 + c * 16 + lane_mod_16))
        for c in range(NC2)
    ]
    arg_a, a_num_bytes = a_src()
    core = _make_core(
        k,
        K=I,
        W_ROWS=k.E_LOCAL * H,
        bcm=bcm,
        cols=cols,
        lane=lane,
        tx=tx,
        NT=NT,
        arg_w=a["w2"],
        arg_ws=a["w2s"],
        arg_a=arg_a,
        a_num_bytes=a_num_bytes,
        TR=False,
        FP8W=fp8w,
    )

    def ratio4(base_f32, mi):
        """this lane's 4 rows (L//16)*4 + v of 16-row block mi from an f32 [BM] row."""
        off = (base_f32 + mi * 16 + lane_div_16 * 4) * 4
        return Vec(
            lds_vec_load(
                k.lds_i32, off, Vec.make_type(4, fx.Float32), fx.Float32, align=16
            )
        )

    def acc_rows(acc, goff):
        for mi in range_constexpr(len(acc[0, 0])):
            rt = ratio4(k.RATIO // 4 + goff, mi)
            for c in range_constexpr(NC2):
                a4 = Vec(acc[0, c][mi].load())
                acc[0, c][mi].store(
                    Vec.from_elements([a4[v] * rt[v] for v in range(4)], fx.Float32)
                )

    def epilogue(R, acc, data):
        """acc * fin * channel factor * route weight -> bf16 LDS tile [R, NO] -> scatter."""
        MR = R // 16
        fac = [_w_factor(x, fp8w) for x in exps]
        lds_bf16 = lds_typed_ptr(k.lds_i32, T.bf16)
        vals = {}
        for mi in range_constexpr(MR):
            wts = weights(R, data, mi)
            fin = ratio4(fx.Int32(k.RATIO // 4 + G2N * BM), mi)
            wts = [wts[v] * fin[v] for v in range(4)]
            for c in range_constexpr(NC2):
                a4 = Vec(acc[0, c][mi].load())
                vals[mi, c] = [a4[v] * (wts[v] * fac[c]) for v in range(4)]
        gpu.barrier()  # ratio table / A region free for the staging tile
        for mi in range_constexpr(MR):
            rows4 = mi * 16 + lane_div_16 * 4
            for c in range_constexpr(NC2):
                col = wave * NOW + c * 16 + lane_mod_16
                bf4 = Vec.from_elements(vals[mi, c], fx.Float32).to(fx.BFloat16)
                for v in range_constexpr(4):
                    lds_bf16[(rows4 + v) * NO + col] = bf4[v]
        if const_expr(lgkm_wait):
            rocdl.s_waitcnt(lgkmcnt=0)
        gpu.barrier()
        scatter(R, data)

    def run_rows(R):
        data = []
        ratios_pre, ratios_post = _ratios(
            k,
            split,
            lambda: (a["a2s"], a2s_bytes()),
            G2N,
            R,
            lambda rr: (row0 + rr) * G2N,
            tx,
            raw_scales,
        )

        def pre_a():  # the W prefetch is in flight
            data.append(before(R))
            wait()
            ratios_pre()

        acc = core(
            R, row_base16, _group_hook(k, acc_rows), pre_a=pre_a, post_a=ratios_post
        )
        if const_expr(after_k is not None):
            after_k()
        epilogue(R, acc, data[0])

    _dispatch_rows(k.ROWV, [n_valid <= fx.Int32(r) for r in k.ROWV[:-1]], run_rows)
