# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The GEMM tasks of the main and the small kernel, on ``kloop._make_core``'s K loop.

gemm1 (``TR`` MFMA layout: lane L holds row L % 16 of a 16-row block): 128 inter cols
(gate + up = 256 W rows) of a block's received fp8 rows, the accumulator rescaled at
every 128-K group by the ratio of the row's consecutive x scales; then SiLU(gate) * up
(with a swiglu limit: SiLU(min(gate, limit)) * clamp(up, -limit, limit)), quantized to
fp8 a2 with one f32 scale per (row, 128 cols), written through.
gemm2: NO out cols of a block's a2 rows, rescaled the same way by the a2 scales; then
times the route weight, staged as a bf16 tile [R, NO] in LDS for the caller's scatter.

Ratio tables in LDS (bytes from ``RATIO``, after the A double buffer): ratio[g][r] =
s[r][g-1] / s[r][g] (ratio[0] = 1) and fin[r] = s[r][G-1]; a zero scale acts as 1.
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
    _buffer_i32_scalar_read,
    _global_i32_at,
    _global_i32_buffer_tiles,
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


def task_context(*, H, I, E_LOCAL, BM, ARB, PF, NO, ROWV, LIMIT, LDS_BYTES, lds_ptr):
    """The trace-time constants and LDS views of a kernel's GEMM tasks (``LIMIT``: the
    swiglu limit, 0 for none)."""
    lds_i32 = fx.Int32(fx.ptrtoint(lds_ptr))
    return SimpleNamespace(
        H=H,
        I=I,
        E_LOCAL=E_LOCAL,
        BM=BM,
        ARB=ARB,
        PF=PF,
        NO=NO,
        NOW=NO // NW,
        NC2=NO // NW // 16,
        ROWV=ROWV,
        LIMIT=LIMIT,
        LDS_BYTES=LDS_BYTES,
        RATIO=2 * BM * ARB,
        G1N=H // 128,
        G2N=I // 128,
        lds_ptr=lds_ptr,
        lds_i32=lds_i32,
        lds=lds_typed_ptr(lds_i32, T.i32),
        lds_f32=lds_typed_ptr(lds_i32, T.f32),
    )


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
    ratio = (g == fx.Int32(0)).select(one, prv / cur_ok)
    _lds_f32_store_masked(
        k.lds_f32, fx.Int32(k.RATIO // 4) + g * fx.Int32(k.BM) + rr, ratio, ok
    )
    _lds_f32_store_masked(
        k.lds_f32,
        fx.Int32(k.RATIO // 4 + G * k.BM) + rr,
        cur,
        ok & (g == fx.Int32(G - 1)),
    )


def _ratios(k, split, scale_src, G, R, srow_of, tx, raw=False):
    """-> (pre_a, post_a) of the K loop that build the ratio tables of rows [0, R) from
    the scales ``scale_src()`` -> (address, bytes) (row r's first at i32 ``srow_of(r)``).
    ``split``: every load in pre_a, the stores in post_a (after the first A tile's
    loads); else load and store pass by pass in pre_a. ``raw``: as _ratio_store's."""
    loaded = []

    def pre_a():
        tiles = _global_i32_buffer_tiles(*scale_src(), 1)
        atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
        for p in range_constexpr(-(-(R * G) // NT)):
            idx = tx + fx.Int32(p * NT)
            r = idx // fx.Int32(G)
            g = idx % fx.Int32(G)
            ok = r < fx.Int32(R)
            rr = ok.select(r, fx.Int32(0))
            srow = srow_of(rr)
            item = (
                rr,
                g,
                ok,
                _buffer_i32_scalar_read(tiles, srow + g, atom),
                _buffer_i32_scalar_read(
                    tiles, srow + fx.max(g - fx.Int32(1), fx.Int32(0)), atom
                ),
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
    """The K loop's hook: at every 128-K group g, acc *= the rows' ratios
    (``acc_rows(acc, g * BM)`` rescales acc by ratio[g])."""

    def hook(acc, kt, s):
        kk = s * 32  # K offset of MFMA step s in the ARB-K tile
        if const_expr(kk % 128 != 0):
            return
        gidx = kt * fx.Int32(k.ARB // 128) + fx.Int32(kk // 128)
        acc_rows(acc, gidx * fx.Int32(k.BM))

    return hook


def task_thread(tx, lane, wave):
    """(tx, lane, wave, lane // 16, lane % 16): a GEMM task's view of its thread."""
    return tx, lane, wave, lane // fx.Int32(16), lane % fx.Int32(16)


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
):
    """gemm1 of rows [row0, row0 + n_valid) (a2 / its scales at the same rows; ``wide``:
    ``a["a2"]`` addressed from row0's 64-bit base) on expert ``e``, inter cols [nb NI,
    (nb + 1) NI), by ``thread`` (``task_thread``). A: ``a_src()`` -> (address, bytes),
    row r's 16 B units from ``row_base16(r)``; x scales: ``scale_src()`` -> (address,
    bytes), row r's from ``srow_of(r)``. ``wait()``: before the A loads (the W prefetch
    in flight); ``split``: the ratio loads go before and their stores after the first A
    tile's loads. ``done()``: wave 0 once a2 is written through."""
    tx, lane, wave, lane_div_16, lane_mod_16 = thread
    H, I, BM, G1N, G2N = k.H, k.I, k.BM, k.G1N, k.G2N
    N2 = 2 * I
    col0 = nb * fx.Int32(NI) + wave * fx.Int32(NIW)
    cols = []
    for gu in range_constexpr(2):
        for c in range_constexpr(NC1):
            n0 = e * fx.Int32(N2) + fx.Int32(gu * I) + col0 + fx.Int32(c * 16)
            cols.append(((gu, c), n0, (gu, c // 2)))
    exps = {
        (gu, c, v): fx.Int32(
            _global_i32_at(
                a["w1e"],
                e * fx.Int32(N2)
                + fx.Int32(gu * I)
                + col0
                + fx.Int32(c * 16)
                + lane_div_16 * fx.Int32(4)
                + fx.Int32(v),
            )
        )
        for gu in range(2)
        for c in range(NC1)
        for v in range(4)
    }
    arg_a, a_num_bytes = a_src()
    core = _make_core(
        K=H,
        W_ROWS=k.E_LOCAL * N2,
        BM=BM,
        PF=k.PF,
        bcm=bcm,
        cols=cols,
        lds_ptr=k.lds_ptr,
        LDS_BYTES=k.LDS_BYTES,
        lane=lane,
        tx=tx,
        NT=NT,
        arg_w=a["w1"],
        arg_ws=a["w1s"],
        arg_a=arg_a,
        a_num_bytes=a_num_bytes,
        ARB=k.ARB,
        TR=True,
    )

    def acc_rows(acc, goff):
        for key in acc:
            for mi in range_constexpr(len(acc[key])):  # TR: lane = row mi*16 + L%16
                rt = k.lds_f32[fx.Int32(k.RATIO // 4 + mi * 16) + goff + lane_mod_16]
                a4 = Vec(acc[key][mi].load())
                acc[key][mi].store(
                    Vec.from_elements([a4[v] * rt for v in range(4)], fx.Float32)
                )

    def epilogue(R, acc):
        """dequant -> act(gate)*up in registers -> row amax over the lane's columns, the
        4 lane groups and the NW waves (LDS [row][NW]) -> fp8 a2 + f32 scale per (row,
        128 cols), written through."""
        GPW = NI // 128  # quant groups per row of the task, waves per group
        WPG = NW // GPW
        MR = R // 16
        rows = [fx.Int32(mi * 16) + lane_mod_16 for mi in range(MR)]
        valid = [r < n_valid for r in rows]
        fac = {key: _channel_factor(v) for key, v in exps.items()}
        rsc = [
            fx.Float32(k.lds_f32[fx.Int32(k.RATIO // 4 + G1N * BM) + r]) for r in rows
        ]
        ys = {}
        for mi in range_constexpr(MR):
            for c in range_constexpr(NC1):
                g4 = Vec(fx.memref_load_vec(acc[0, c][mi]))
                u4 = Vec(fx.memref_load_vec(acc[1, c][mi]))
                gv = [fx.Float32(g4[v]) * (rsc[mi] * fac[0, c, v]) for v in range(4)]
                uv = [fx.Float32(u4[v]) * (rsc[mi] * fac[1, c, v]) for v in range(4)]
                if const_expr(k.LIMIT > 0):
                    ys[mi, c] = silu_clamped_mul_batch(gv, uv, fx.Float32(-k.LIMIT))
                else:
                    ys[mi, c] = silu_mul_batch(gv, uv)
        col = nb * fx.Int32(NI) + wave * fx.Int32(NIW) + lane_div_16 * fx.Int32(4)
        for mi in range_constexpr(MR):
            am = fx.Int32(0)
            for c in range_constexpr(NC1):
                for v in range_constexpr(4):
                    am = fx.max(am, _abs_bits(ys[mi, c][v]))
            am = fx.max(am, am.shuffle_xor(16, 64))
            am = fx.max(am, am.shuffle_xor(32, 64))
            k.lds[rows[mi] * fx.Int32(NW) + wave] = am  # 4 lanes, same value
        gpu.barrier()
        if const_expr(wide):  # a2's descriptor starts at the block
            out_rs = _rsrc(a["a2"] + fx.Int64(row0) * fx.Int64(I), BM * I)
        else:
            out_rs = _rsrc(a["a2"], fx.Int64(row0 + fx.Int32(BM)) * fx.Int64(I))
        os_rs = _rsrc(a["a2s"], fx.Int64(row0 + fx.Int32(BM)) * fx.Int64(G2N * 4))
        grp = wave // fx.Int32(WPG)
        for mi in range_constexpr(MR):
            pv = Vec(
                lds_vec_load(
                    k.lds_i32,
                    (rows[mi] * fx.Int32(NW) + grp * fx.Int32(WPG)) * fx.Int32(4),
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
                    (arow * fx.Int32(I) + col + fx.Int32(c * 16)) // fx.Int32(4),
                    mask=valid[mi],
                    cache_modifier=WT_AUX,
                )
            buffer_store(
                s,
                os_rs,
                srow * fx.Int32(G2N) + nb * fx.Int32(GPW) + grp,
                mask=valid[mi]
                & (lane_div_16 == fx.Int32(0))
                & (wave % fx.Int32(WPG) == fx.Int32(0)),
                cache_modifier=WT_AUX,
            )

    def run_rows(R):
        ratios_pre, ratios_post = _ratios(k, split, scale_src, G1N, R, srow_of, tx)

        def pre_a():  # the W prefetch is in flight
            if const_expr(wait is not None):
                wait()
            ratios_pre()

        acc = core(
            R, row_base16, _group_hook(k, acc_rows), pre_a=pre_a, post_a=ratios_post
        )
        epilogue(R, acc)
        rocdl.s_waitcnt(vmcnt=0)  # a2 written through
        gpu.barrier()
        if wave == fx.Int32(0):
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
):
    """gemm2 of a2 rows [row0, row0 + n_valid) on expert ``e``, out cols [nb NO, (nb + 1)
    NO), by ``thread``: A ``a_src()`` -> (address, bytes) (row r's 16 B units from
    ``row_base16(r)``), scales ``a["a2s"]`` (``a2s_bytes()`` bytes). ``before(R)``: first
    in pre_a, -> data for ``weights`` / ``scatter``; ``wait()``: then (the W prefetch in
    flight); ``split``: as gemm1_task's. ``weights(R, data, mi)``: the route weights of
    this lane's rows (L//16)*4 + v of 16-row block mi; ``scatter(R, data)``: sends the
    bf16 LDS tile [R, NO] (after a barrier; ``lgkm_wait``: an LDS wait before it).
    ``raw_scales``: _ratio_store's ``raw``."""
    tx, lane, wave, lane_div_16, lane_mod_16 = thread
    H, I, BM, G2N, NO, NOW, NC2 = k.H, k.I, k.BM, k.G2N, k.NO, k.NOW, k.NC2
    col0 = nb * fx.Int32(NO) + wave * fx.Int32(NOW)
    cols = [
        ((0, c), e * fx.Int32(H) + col0 + fx.Int32(c * 16), (0, c // 2))
        for c in range(NC2)
    ]
    exps = [
        fx.Int32(
            _global_i32_at(
                a["w2e"], e * fx.Int32(H) + col0 + fx.Int32(c * 16) + lane_mod_16
            )
        )
        for c in range(NC2)
    ]
    arg_a, a_num_bytes = a_src()
    core = _make_core(
        K=I,
        W_ROWS=k.E_LOCAL * H,
        BM=BM,
        PF=k.PF,
        bcm=bcm,
        cols=cols,
        lds_ptr=k.lds_ptr,
        LDS_BYTES=k.LDS_BYTES,
        lane=lane,
        tx=tx,
        NT=NT,
        arg_w=a["w2"],
        arg_ws=a["w2s"],
        arg_a=arg_a,
        a_num_bytes=a_num_bytes,
        ARB=k.ARB,
        TR=False,
    )

    def ratio4(base_f32, mi):
        """this lane's 4 rows (L//16)*4 + v of 16-row block mi from an f32 [BM] row."""
        off = (base_f32 + fx.Int32(mi * 16) + lane_div_16 * fx.Int32(4)) * fx.Int32(4)
        return Vec(
            lds_vec_load(
                k.lds_i32, off, Vec.make_type(4, fx.Float32), fx.Float32, align=16
            )
        )

    def acc_rows(acc, goff):
        for mi in range_constexpr(len(acc[0, 0])):
            rt = ratio4(fx.Int32(k.RATIO // 4) + goff, mi)
            for c in range_constexpr(NC2):
                a4 = Vec(acc[0, c][mi].load())
                acc[0, c][mi].store(
                    Vec.from_elements([a4[v] * rt[v] for v in range(4)], fx.Float32)
                )

    def epilogue(R, acc, data):
        """acc * fin * channel factor * route weight -> bf16 LDS tile [R, NO] -> scatter."""
        MR = R // 16
        fac = [_channel_factor(x) for x in exps]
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
            rows4 = fx.Int32(mi * 16) + lane_div_16 * fx.Int32(4)
            for c in range_constexpr(NC2):
                col = wave * fx.Int32(NOW) + fx.Int32(c * 16) + lane_mod_16
                bf4 = Vec.from_elements(vals[mi, c], fx.Float32).to(fx.BFloat16)
                for v in range_constexpr(4):
                    lds_bf16[(rows4 + fx.Int32(v)) * fx.Int32(NO) + col] = bf4[v]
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
            lambda rr: (row0 + rr) * fx.Int32(G2N),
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
        epilogue(R, acc, data[0])

    _dispatch_rows(k.ROWV, [n_valid <= fx.Int32(r) for r in k.ROWV[:-1]], run_rows)
