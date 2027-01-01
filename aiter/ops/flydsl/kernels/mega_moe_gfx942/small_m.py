# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""small_M (gfx942): the a8w4 MoE layer for decode-sized batches as ONE launch (quant +
dispatch, gemm1, gemm2, combine), MegaMoEV2's small-input design on ``tasks.py``'s
GEMMs. Every local expert owns TMAX fixed rows; a route takes one with a system-scope
atomic on ``run[expert]`` (no count exchange, plan or sort). Producers send rows and add
to ``done``; every workgroup derives the m-tiles from ``run``; XCD x takes its eighth of
the gemm1, then gemm2 units, which write into ``cin`` of the source rank; the last
workgroup sets ``cflag`` on every rank, and the combine sums each token's rows in slot
order. The epoch is ``ctl[SC_EPOCH] + 1``; the grid (``NUM_CU`` x ``WPC``) must be
resident at once.
"""

import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .atomic import (
    SPIN_TIMEOUT_ITERS,
    _atomic_add_at,
    _device_trap,
    _home_queue,
    _sys_load_at,
    _sys_store_at,
    lane0_add,
    load_i32_global_agent,
    spin_ge,
)
from .cvt import _quant_fp8
from .hw import (
    CM_NT,
    CM_SYS,
    LDS_BYTES_MAX,
    NO_PACKED_FP32,
    _opaque_tx,
    _readlane,
    _sleep,
    _u,
    kernel_launcher,
    reload_kernargs,
)
from .mem import (
    _ld,
    _raw,
    _rsrc,
    _store,
    buffer_load,
    buffer_store,
    global_typed_ptr,
    lds_vec_load,
)
from .protocol import (
    BUFFER_BYTES_MAX,
    SC_EPOCH,
    SC_HEAD,
    SC_SUB,
    SC_TILE,
    SC_TOP,
    SMALL_LINE,
    small_max_tiles,
    small_sym_layout,
)
from .tasks import NI, NW, gemm1_task, gemm2_task, task_context, task_thread

P2P = CM_SYS | CM_NT  # stores into a rank's (uncached) heap: written through
NO = 256  # gemm2 output cols per unit
P = 16  # producer workgroups
BCM = 2  # W load cache modifier (nt)
# The small kernel's arguments, in kernarg order.
SMALL_PARAMS = [
    (n, fx.Int64)
    for n in ("x", "ids", "tw", "out", "sym", "stab", "ctl", "a2", "a2s", "w1", "w1s")
    + ("w1e", "w2", "w2s", "w2e")
] + [(n, fx.Int32) for n in ("n", "me")]


def _bcast_lane(v, src_lane):
    """i32 ``v`` of lane ``src_lane`` (per lane) -> every lane (ds_bpermute)."""
    return fx.Int32(fx.gpu.shuffle_idx(fx.Int32(v), src_lane, 64))


def _addr(lo, hi):
    return fx.Int64(
        (fx.Uint64(fx.Uint32(hi)) << fx.Uint64(32)) | fx.Uint64(fx.Uint32(lo))
    )


def ep_mega_small_kernel(
    *,
    H,
    I,
    TOPK,
    E_LOCAL,
    TMAX,
    NUM_CU,
    XCDS,
    NPES,
    BM=64,
    ARB=256,
    PF=2,
    WPC=1,
    LIMIT=0.0,
    A1_TOKEN=False,
):
    """The small kernel for (H, I, top-k), ``E_LOCAL`` experts on each of ``NPES``
    ranks, batches of <= TMAX tokens over all ranks. ``NUM_CU`` / ``XCDS``: 304 / 8 or
    80 / 4; ``BM``: m-tile rows; ``ARB`` / ``PF``: K bytes per A tile / W prefetch
    distance; ``WPC``: workgroups per CU; ``LIMIT``: the swiglu limit (0: none);
    ``A1_TOKEN``: x quantized with one scale per token (else per 1x128)."""
    NT = 64 * NW
    NG, ND = I // NI, H // NO  # gemm1 / gemm2 units per m-tile
    G1N, G2N = H // 128, I // 128  # 128-K scale groups of gemm1 / gemm2
    G1X = 1 if A1_TOKEN else G1N  # x scales per row (in rs, sized for G1N)
    GRID = NUM_CU * WPC
    E_GLOBAL = NPES * E_LOCAL
    CAP = TMAX
    ROWS = E_LOCAL * CAP  # fixed-slot rows of a rank
    # row variants of a unit (the smallest one its rows fit): 48 for the experts just
    # past 32 rows (DeepSeek-V4.1-Flash on 8 ranks, uniform routing, 256 / 384 rows per
    # rank on MI300X: 7-8% faster than 16 / 32 / 64)
    ROWV = tuple(r for r in (16, 32, 48, 64) if r <= BM)
    MAXT = small_max_tiles(TOPK, TMAX, BM, E_LOCAL)
    A2_ROWS = MAXT * BM
    CH = H // 1024  # producer: 1 KB fp8 chunks of a row, 16 B per lane
    VW = NO // 128  # gemm2 scatter: i32 per lane of a row's NO bf16
    UNITS = H // 8  # combine: a bf16 row in 16 B units, NT per pass
    LINE = SMALL_LINE
    off, _ = small_sym_layout(H, TOPK, TMAX, E_LOCAL, NPES)
    O_RX, O_RS, O_RW, O_RID = off["rx"], off["rs"], off["rw"], off["rid"]
    O_RUN, O_DONE, O_CIN, O_CFLAG = off["run"], off["done"], off["cin"], off["cflag"]
    assert BM in (16, 32, 64) and CAP % BM == 0 and TMAX <= 1 << 16, (BM, TMAX)
    assert H % 1024 == 0 and G1N == 8 * CH and I % NI == 0 and H % NO == 0
    # a lane per row scale (producers); the plan takes 64 local experts at a time
    assert G1N <= 64, G1N
    PLAN_PASSES = -(-E_LOCAL // 64)
    assert 1 <= TOPK <= 8 and WPC in (1, 2), (TOPK, WPC)
    # done[s]: each of source s's P producers adds DONE_UNIT / P (epoch k: k DONE_UNIT)
    DONE_UNIT = 64
    RATIO = (
        2 * BM * ARB
    )  # f32 ratio tables [G][BM] + fin [BM] after the A double buffer
    LDS_GEMM = max(
        RATIO + (G1N + 1) * BM * 4, RATIO + (G2N + 1) * BM * 4, BM * NO * 2, BM * NW * 4
    )
    L_CNT = LDS_GEMM // 4  # i32: rows per local expert [E_LOCAL]
    L_TB = (
        L_CNT + E_LOCAL
    )  # first m-tile of each expert [E_LOCAL], then the m-tiles [1]
    L_BC = L_TB + E_LOCAL + 1  # broadcast words [4]
    L_PEER = -(-(L_BC + 4) // 2) * 2  # every rank's heap base (i64 [NPES])
    LDS_BYTES = -(-(L_PEER + 2 * NPES) * 4 // 16) * 16
    assert LDS_BYTES <= LDS_BYTES_MAX // WPC, LDS_BYTES
    kname = (
        f"a8w4_megamoe_small_h{H}_i{I}_k{TOPK}_e{E_LOCAL}_t{TMAX}_bm{BM}_no{NO}"
        f"_a{ARB}_pf{PF}_p{P}_w{WPC}"
        + (f"_lim{LIMIT:g}".replace(".", "p") if LIMIT else "")
        + ("" if (NUM_CU, XCDS) == (304, 8) else f"_cu{NUM_CU}_x{XCDS}")
        + ("" if NPES == 8 else f"_n{NPES}")
        + ("_a1t" if A1_TOKEN else "")
    )

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, LDS_BYTES, 16]

    def kernel(**args):
        lds_ptr = fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr
        ctx = task_context(
            lds_ptr, H, I, E_LOCAL, BM, ARB, PF, NO, ROWV, LIMIT, LDS_GEMM
        )
        lds = ctx.lds
        tx0 = fx.Int32(fx.thread_idx.x)
        lane0 = tx0 % 64
        wave0 = _u(tx0 // 64)
        bid = fx.Int32(fx.block_idx.x)
        ctl0 = fx.Int64(args["ctl"])
        sym0 = fx.Int64(args["sym"])
        epoch = _u(_sys_load_at(ctl0 + SC_EPOCH * 4)) + 1

        def ctl_at(i):
            return ctl0 + fx.Int64(fx.Int32(i) * fx.Int32(4))

        def to_all(v, slot):
            """wave 0's uniform ``v`` -> every wave (LDS word ``slot``)."""
            if wave0 == 0:
                _store(lds, fx.Int32(L_BC + slot), v)
            rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()
            r = _u(lds[fx.Int32(L_BC + slot)])
            rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()
            return r

        def wait_flags(base, target):
            """wave 0: until the NPES i32 words at base + s * LINE all hold ``target``."""
            if wave0 == 0:
                addr = base + fx.Int64(fx.min(lane0, fx.Int32(NPES - 1)) * LINE)
                seen = _sys_load_at(addr)
                # ballot is unstable (not in fx.rocdl.__all__) and FlyDSL 0.5.3 has no
                # stable wave vote: one scalar compare ends the spin of the whole wave.
                pending = fx.Int64(rocdl.ballot(T.i64, _raw(seen != target))) != 0
                if const_expr(SPIN_TIMEOUT_ITERS > 0):
                    polls = fx.Int32(0)
                    while pending:
                        polls = polls + fx.Int32(1)
                        if polls >= fx.Int32(SPIN_TIMEOUT_ITERS):
                            _device_trap()
                        _sleep(2)
                        seen = _sys_load_at(addr)
                        pending = (
                            fx.Int64(rocdl.ballot(T.i64, _raw(seen != target))) != 0
                        )
                else:
                    while pending:
                        _sleep(2)
                        seen = _sys_load_at(addr)
                        pending = (
                            fx.Int64(rocdl.ballot(T.i64, _raw(seen != target))) != 0
                        )
            gpu.barrier()

        def reload():
            return reload_kernargs(SMALL_PARAMS)

        # -------------------------------------------------------------- producers
        def load_row(x_rs, t, lane):
            """bf16 x row t: per lane CH x 2 x 16 B (elements c*1024 + lane*16 .. + 16)."""
            return [
                [
                    Vec(_ld(x_rs, t * (H // 2) + (c * 512 + h * 4) + lane * 8, 4))
                    for h in range(2)
                ]
                for c in range(CH)
            ]

        def quant_row(raw, lane):
            """``load_row``'s chunks -> per lane CH x 16 fp8 (i32x4) and, in lanes [0,
            H/128), the f32 scale of 128-col group ``lane`` (as mega_quant_kernel)."""
            qs, ss = [], []
            for c in range_constexpr(CH):
                vals = []
                for h in range_constexpr(2):
                    f = Vec(raw[c][h].bitcast(fx.BFloat16)).to(fx.Float32)
                    vals.extend(fx.Float32(f[i]) for i in range(8))
                # 8 lanes x 16 columns: one 128-column group
                words, sc = _quant_fp8(vals, 8)
                qs.append(Vec.from_elements(words, fx.Int32))
                ss.append(sc.bitcast(fx.Int32))
            src = (lane % 8) * 8  # group g: chunk g // 8, lane (g % 8) * 8
            sv = fx.Int32(0)
            for c in range_constexpr(CH):
                sv = (lane // 8 == c).select(_bcast_lane(ss[c], src), sv)
            return qs, sv

        def quant_row_token(raw, lane):
            """``load_row``'s chunks -> per lane CH x 16 fp8 (i32x4) and the row's f32
            scale (as mega_quant_kernel per token)."""
            vals = []
            for c in range_constexpr(CH):
                for h in range_constexpr(2):
                    f = Vec(raw[c][h].bitcast(fx.BFloat16)).to(fx.Float32)
                    vals.extend(f[i] for i in range(8))
            words, sc = _quant_fp8(vals, 64)
            qs = [
                Vec.from_elements(words[c * 4 : c * 4 + 4], fx.Int32) for c in range(CH)
            ]
            return qs, sc.bitcast(fx.Int32)

        def produce(a, lane, wave):
            """Wave ``wave`` of producer ``bid``: tokens bid + P wave, + 8 P, ... (a small
            batch spreads over the producers: one CU's remote stores are slow)."""
            n_ = a["n"]
            tab_rs = _rsrc(a["stab"], NPES * 8)
            peer = (lane & (NPES - 1)) * 2
            base_lo = fx.Int32(_ld(tab_rs, peer))  # lane: rank lane % 8's heap base
            base_hi = fx.Int32(_ld(tab_rs, peer + 1))
            x_rs = _rsrc(a["x"], fx.Int64(n_) * (H * 2))
            ids_rs = _rsrc(a["ids"], fx.Int64(n_) * (TOPK * 4))
            tw_rs = _rsrc(a["tw"], fx.Int64(n_) * (TOPK * 4))
            kl = lane < TOPK
            t = bid + wave * P
            while t < n_:
                ri = t * TOPK + lane
                g = kl.select(fx.Int32(_ld(ids_rs, ri, mask=kl)), fx.Int32(-1))
                wbits = fx.Int32(_ld(tw_rs, ri, mask=kl))
                raw = load_row(
                    x_rs, t, lane
                )  # in flight during the atomic's round trip
                valid = (g >= 0) & (g < E_GLOBAL)
                gs = valid.select(g, fx.Int32(0))
                dest = gs // E_LOCAL
                e = gs % E_LOCAL
                lo = _bcast_lane(base_lo, dest)
                hi = _bcast_lane(base_hi, dest)
                slot = fx.Int32(0)
                if valid:
                    slot = _atomic_add_at(
                        _addr(lo, hi) + fx.Int64(O_RUN) + fx.Int64(e * LINE),
                        1,
                        "one-as",
                    )
                ok = (valid & (slot < CAP)).select(fx.Int32(1), fx.Int32(0))
                row = e * CAP + slot
                qs, sv = (quant_row_token if A1_TOKEN else quant_row)(raw, lane)
                for k in range_constexpr(TOPK):
                    if _readlane(ok, k) != 0:
                        rk = fx.Int64(_readlane(row, k))
                        db = _addr(_readlane(lo, k), _readlane(hi, k))
                        rx_rs = _rsrc(db + fx.Int64(O_RX) + rk * H, H)
                        for c in range_constexpr(CH):
                            buffer_store(
                                qs[c], rx_rs, c * 256 + lane * 4, cache_modifier=P2P
                            )
                        buffer_store(
                            sv,
                            _rsrc(db + fx.Int64(O_RS) + rk * (G1X * 4), G1X * 4),
                            lane,
                            mask=lane < G1X,
                            cache_modifier=P2P,
                        )
                        sid = (k << 24) | (a["me"] << 16) | t
                        first = lane == 0
                        buffer_store(
                            _readlane(wbits, k),
                            _rsrc(db + fx.Int64(O_RW) + rk * 4, 4),
                            fx.Int32(0),
                            mask=first,
                            cache_modifier=P2P,
                        )
                        buffer_store(
                            sid,
                            _rsrc(db + fx.Int64(O_RID) + rk * 4, 4),
                            fx.Int32(0),
                            mask=first,
                            cache_modifier=P2P,
                        )
                t = t + P * NW

        # -------------------------------------------------------------- plan
        def plan():
            """wave 0: rows of each local expert -> LDS cnt[e], tb[e] (its first m-tile),
            tb[E_LOCAL] (m-tiles in all). Lane l takes experts l, l + 64, ...: a scan per
            64 experts, each pass offset by the m-tiles of the passes before."""
            if wave0 == 0:
                before = fx.Int32(0)
                for p in range_constexpr(PLAN_PASSES):
                    le = lane0 + p * 64
                    e = fx.min(le, fx.Int32(E_LOCAL - 1))
                    c = _sys_load_at(sym0 + O_RUN + fx.Int64(e * LINE))
                    c = (le < E_LOCAL).select(fx.min(c, fx.Int32(CAP)), fx.Int32(0))
                    nt = (c + fx.Int32(BM - 1)) // BM
                    inc = nt
                    for bit in range_constexpr(6):
                        d = 1 << bit
                        other = _bcast_lane(
                            inc, fx.max(lane0 - fx.Int32(d), fx.Int32(0))
                        )
                        inc = inc + (lane0 >= fx.Int32(d)).select(other, fx.Int32(0))
                    if le < E_LOCAL:
                        _store(lds, L_CNT + le, c)
                        _store(lds, L_TB + le, before + inc - nt)
                    if le == E_LOCAL - 1:
                        _store(lds, fx.Int32(L_TB + E_LOCAL), before + inc)
                    if const_expr(p + 1 < PLAN_PASSES):
                        before = before + _readlane(inc, 63)
            rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()

        def locate(tile):
            """m-tile -> (local expert, valid rows, its first fixed-slot row)."""
            e = fx.Int32(0)
            for k in range_constexpr(1, E_LOCAL):
                e = e + (lds[fx.Int32(L_TB + k)] <= tile).select(
                    fx.Int32(1), fx.Int32(0)
                )
            e = _u(e)
            j = tile - _u(lds[L_TB + e])
            rows = fx.min(_u(lds[L_CNT + e]) - j * BM, fx.Int32(BM))
            return e, rows, e * CAP + j * BM

        # -------------------------------------------------------------- gemm1
        def gemm1_unit(a, u, tx, lane, wave):
            th = task_thread(tx, lane, wave)
            tile = u // NG
            nb = u - tile * NG
            e, n_valid, row0 = locate(tile)
            arow = tile * BM

            def row_base16(row):  # rows past the m-tile's valid ones read past the end
                return (row < n_valid).select(
                    (row0 + row) * (H // 16), fx.Int32(ROWS * (H // 16))
                )

            def srow_of(rr):  # padding rows read past the end: 0 (acts as 1)
                return (rr < n_valid).select((row0 + rr) * G1X, fx.Int32(ROWS * G1X))

            def done():
                lane0_add(lane0, ctl_at(SC_TILE + tile * 16), 1)

            gemm1_task(
                ctx,
                a,
                e,
                n_valid,
                nb,
                arow,
                th,
                bcm=BCM,
                a_src=lambda: (a["sym"] + fx.Int64(O_RX), fx.Int64(ROWS * H)),
                row_base16=row_base16,
                scale_src=lambda: (a["sym"] + fx.Int64(O_RS), ROWS * G1X * 4),
                srow_of=srow_of,
                wait=None,
                split=True,
                done=done,
                per_row=A1_TOKEN,
            )

        # -------------------------------------------------------------- gemm2
        def gemm2_unit(a, u, tx, lane, wave):
            th = task_thread(tx, lane, wave)
            lane_div_16 = th[3]
            tile = u // ND
            nb = u - tile * ND
            e, n_valid, row0 = locate(tile)
            arow = tile * BM

            def row_base16(row):
                return (arow + row) * (I // 16)

            def wait():  # every gemm1 unit of the m-tile done
                if wave == 0:
                    spin_ge(ctl_at(SC_TILE + tile * 16), fx.Int32(NG), "agent-one-as")
                gpu.barrier()

            def weights(R, data, mi):
                return [data[0][mi][v].bitcast(fx.Float32) for v in range(4)]

            def route_loads(R):
                """Before the m-tile wait: the route weights of this lane's epilogue
                rows and the source ids of this wave's scatter rows (w, w + NW, ...)."""
                sw_rs = _rsrc(a["sym"] + fx.Int64(O_RW), ROWS * 4)
                wts = [
                    Vec(_ld(sw_rs, row0 + mi * 16 + lane_div_16 * 4, 4))
                    for mi in range(R // 16)
                ]
                rid_rs = _rsrc(a["sym"] + fx.Int64(O_RID), ROWS * 4)
                sids = [
                    fx.Int32(_ld(rid_rs, row0 + p * NW + wave))
                    for p in range(-(-R // NW))
                ]
                return wts, sids

            def scatter(R, data):
                """bf16 LDS tile [R, NO] -> row r into cin[token, slot] of its source
                rank, wave w sending rows w, w + NW, ... (padding rows store out of
                range)."""
                sids = data[1]
                for p in range_constexpr(-(-R // NW)):
                    r = p * NW + wave
                    sid = _u(sids[p])
                    src = (sid >> 16) & (NPES - 1)
                    slot = (sid & 0xFFFF) * TOPK + ((sid >> 24) & 0xFF)
                    base = _addr(lds[L_PEER + src * 2], lds[L_PEER + 1 + src * 2])
                    dst = (
                        base
                        + fx.Int64(O_CIN)
                        + (fx.Int64(slot) * H + fx.Int64(nb * NO)) * 2
                    )
                    pk = lds_vec_load(
                        ctx.lds_i32,
                        (r * NO + lane * (2 * VW)) * 2,
                        Vec.make_type(VW, fx.Int32) if VW > 1 else T.i32,
                        fx.Int32,
                        align=4 * VW,
                    )
                    buffer_store(
                        pk,
                        _rsrc(dst, (r < n_valid).select(fx.Int32(NO * 2), fx.Int32(0))),
                        lane * VW,
                        cache_modifier=P2P,
                    )

            gemm2_task(
                ctx,
                a,
                e,
                n_valid,
                nb,
                arow,
                th,
                bcm=BCM,
                a_src=lambda: (a["a2"], fx.Int64(A2_ROWS * I)),
                row_base16=row_base16,
                a2s_bytes=lambda: A2_ROWS * G2N * 4,
                before=route_loads,
                wait=wait,
                split=True,
                weights=weights,
                scatter=scatter,
                lgkm_wait=True,
            )

        # -------------------------------------------------------------- units
        def run_unit(a, i, n1, b1, b2):
            tx, lane, wave = _opaque_tx(tx0)
            if i < n1:
                gemm1_unit(a, b1 + i, tx, lane, wave)
            else:
                gemm2_unit(a, b2 + i - n1, tx, lane, wave)

        def produce_if(a):
            if bid < P:
                _tx, lane, wave = _opaque_tx(tx0)
                produce(a, lane, wave)
                rocdl.s_waitcnt(vmcnt=0)  # this wave's P2P stores landed
                gpu.barrier()
                # this producer's share of done[me] on every rank (nested runtime ifs:
                # FlyDSL lowers each to its own branch, as the kernel was validated)
                if wave0 == 0:  # noqa: SIM102
                    if lane0 < NPES:
                        tab = global_typed_ptr(a["stab"], T.i64, align=8)
                        _atomic_add_at(
                            fx.Int64(tab[lane0]) + O_DONE + fx.Int64(a["me"] * LINE),
                            DONE_UNIT // P,
                            "one-as",
                        )

        def finish(a, units_t):
            """count this workgroup out; the last one resets the counters and tells every
            rank that its rows are sent."""
            top = fx.Int32(-1)
            if wave0 == 0:
                g = bid % 8
                n_in_g = (GRID + 7 - g) // 8
                old = _u(lane0_add(lane0, ctl_at(SC_SUB + g * 16), 1))
                if old == n_in_g - 1:
                    top = _u(lane0_add(lane0, ctl_at(SC_TOP), 1))
            if to_all(top, 2) == 7:
                for i in range(tx0, units_t, NT):
                    _sys_store_at(ctl_at(SC_TILE + i * fx.Int32(16)), fx.Int32(0))
                if tx0 < 8:
                    _sys_store_at(ctl_at(SC_HEAD + tx0 * 16), fx.Int32(0))
                    _sys_store_at(ctl_at(SC_SUB + tx0 * 16), fx.Int32(0))
                if tx0 < E_LOCAL:
                    _sys_store_at(sym0 + O_RUN + fx.Int64(tx0 * LINE), fx.Int32(0))
                if tx0 == 0:
                    _sys_store_at(ctl_at(SC_TOP), fx.Int32(0))
                    _sys_store_at(ctl_at(SC_EPOCH), epoch)
                rocdl.s_waitcnt(vmcnt=0)
                gpu.barrier()
                if tx0 < NPES:
                    tab = global_typed_ptr(a["stab"], T.i64, align=8)
                    _sys_store_at(
                        fx.Int64(tab[tx0]) + O_CFLAG + fx.Int64(a["me"] * LINE), epoch
                    )

        def combine(a):
            """out[t] = the sum of token t's valid slots (tokens b, b + GRID, ...);
            workgroup 0 waits for every rank's flag even without tokens."""
            if bid < fx.max(a["n"], fx.Int32(1)):
                wait_flags(sym0 + O_CFLAG, epoch)
                cin_rs = _rsrc(sym0 + O_CIN, TMAX * TOPK * H * 2)
                out_rs = _rsrc(a["out"], fx.Int64(a["n"]) * (H * 2))
                ids_p = global_typed_ptr(a["ids"], T.i32)
                t = bid
                while t < a["n"]:
                    for p in range_constexpr(-(-UNITS // NT)):
                        # this thread's 16 B of the row; a pass past its end is masked
                        u = tx0 if p == 0 else tx0 + p * NT
                        full = (p + 1) * NT <= UNITS
                        acc = Vec.filled(8, 0.0, fx.Float32)
                        for k in range_constexpr(TOPK):
                            g = _u(fx.Int32(ids_p[t * TOPK + k]))
                            ok = (g >= 0) & (g < E_GLOBAL)
                            if const_expr(not full):
                                ok = ok & (u < UNITS)
                            v = Vec(
                                buffer_load(
                                    cin_rs,
                                    (t * TOPK + k) * (H // 2) + u * 4,
                                    vec_width=4,
                                    dtype=T.i32,
                                    mask=ok,
                                    cache_modifier=CM_SYS,
                                )
                            )
                            acc = acc + v.bitcast(fx.BFloat16).to(fx.Float32)
                        if const_expr(full):
                            buffer_store(
                                acc.to(fx.BFloat16).bitcast(fx.Int32),
                                out_rs,
                                t * (H // 2) + u * 4,
                            )
                        else:
                            buffer_store(
                                acc.to(fx.BFloat16).bitcast(fx.Int32),
                                out_rs,
                                t * (H // 2) + u * 4,
                                mask=u < UNITS,
                            )
                    t = t + GRID

        a0 = reload()
        if tx0 < 2 * NPES:  # every rank's heap base -> LDS (gemm2's scatter)
            _store(lds, L_PEER + tx0, fx.Int32(_ld(_rsrc(a0["stab"], NPES * 8), tx0)))
        produce_if(a0)
        wait_flags(sym0 + O_DONE, epoch * DONE_UNIT)
        plan()
        tiles = _u(lds[fx.Int32(L_TB + E_LOCAL)])
        home = _u(_home_queue(XCDS))
        u1 = tiles * NG
        u2 = tiles * ND
        # slice c: gemm1 units [c u1 / 8, (c + 1) u1 / 8), then gemm2's, on its counter;
        # the own slice first, then the others' (a plain load first: atomics slow).
        q = fx.Int32(0)
        while q < 8:
            cand = (home + q) & 7
            b1 = cand * u1 // 8
            n1 = (cand + 1) * u1 // 8 - b1
            b2 = cand * u2 // 8
            nall = n1 + (cand + 1) * u2 // 8 - b2
            head = ctl_at(SC_HEAD + cand * 16)
            got = nall
            if wave0 == 0:
                take = q == 0  # the own slice: no probe
                if q != 0:
                    take = _u(load_i32_global_agent(head)) < nall
                if take:
                    got = _u(lane0_add(lane0, head, 1))
            i = to_all(got, 0)
            if i < nall:
                run_unit(reload(), i, n1, b1, b2)
                gpu.barrier()  # the unit's LDS reads are done
            else:
                q = q + 1
        rocdl.s_waitcnt(vmcnt=0)  # this workgroup's rows are sent
        gpu.barrier()
        a1 = reload()
        finish(a1, tiles)
        combine(a1)

    return kernel_launcher(
        kernel,
        params=SMALL_PARAMS,
        name=kname,
        threads=NT,
        grid=GRID,
        attrs={"rocdl.waves_per_eu": 2 * WPC, **NO_PACKED_FP32},
    )


# Kernel keys: m-tile rows, A bytes per K tile, W prefetch depth, workgroups per CU.
# Only BM moves the time beyond +-2% (8x MI300X sweep of each key, NO, P and the W cache
# modifiers).
SMALL_KEY = {"BM": 64, "ARB": 256, "PF": 2, "WPC": 1}
# MI308X (a CU streams ~4x an MI300X CU's W bytes): two workgroups per CU, smaller
# m-tiles and A K tiles, prefetch 1 (EP4 DeepSeek-V4.1-Flash, 2 .. 1024 rows per rank:
# -4 .. -20% vs SMALL_KEY); up to SMALL_TINY_ROWS rows per rank BM 16. The variants
# share the buffers (TMAX only) and the grid, so ranks may pick different ones.
SMALL_KEY_CU80 = dict(SMALL_KEY, BM=32, ARB=128, PF=1, WPC=2)
SMALL_KEY_CU80_TINY = dict(SMALL_KEY, BM=16, PF=1, WPC=2)
SMALL_TINY_ROWS = 64


class SmallMRuntime:
    """The small path of one rank: ONE kernel per call for batches of at most ``tmax``
    tokens over all ranks (~196 MB of the MORI heap at tmax 1024, H 4096, top-8)."""

    @staticmethod
    def check_capacity(layer, tmax):
        """Refuses a ``tmax`` past 2^16 or whose fixed slots, combine rows or gemm2 A
        reach 2 GiB (i32 byte offsets; a masked lane's 0x7FFFFFFF must be out of range).
        """
        bm = SMALL_KEY["BM"]
        H, I = layer.model_dim, layer.inter_dim
        topk, e_local = layer.topk, layer.e_local

        def too_big(tmax):
            a2_rows = max(
                small_max_tiles(topk, tmax, b, e_local) * b for b in (16, 32, 64)
            )
            sizes = {
                "rx": e_local * tmax * H,
                "cin": tmax * topk * H * 2,
                "a2": a2_rows * I,
            }
            return {k: v for k, v in sizes.items() if v >= BUFFER_BYTES_MAX}

        tmax = -(-int(tmax) // bm) * bm
        big = too_big(tmax)
        if big or tmax > 1 << 16:
            fits = min(tmax, 1 << 16)
            while fits and too_big(fits):
                fits -= bm
            ranks = layer.world_size
            raise ValueError(
                f"small_M at {tmax // ranks} tokens per rank: "
                + ", ".join(f"{k} {v / 2**30:.2f} GiB" for k, v in big.items())
                + f"; the kernel addresses buffers below 2 GiB, at most "
                f"{fits // ranks} tokens per rank here"
            )

    def __init__(self, layer, tmax):
        from . import host
        from .protocol import SC_TILE

        self.check_capacity(layer, tmax)
        # An expert's fixed slots are whole m-tiles (the call limit stays tmax).
        bm = SMALL_KEY["BM"]
        tmax = -(-int(tmax) // bm) * bm
        self.rank, self.topk, self.tmax = layer.rank, layer.topk, tmax
        H, I = layer.model_dim, layer.inter_dim
        topk, e_local = layer.topk, layer.e_local
        npes = layer.world_size
        dev = torch.device("cuda", torch.cuda.current_device())
        self.sym = host.symmetric(
            (small_sym_layout(H, topk, tmax, e_local, npes)[1],), torch.uint8
        )
        host.barrier_all()
        self.stab = host.peer_table(self.sym, self.rank, npes)
        bms = (16, 32, 64)  # a2 rows / tile counters for every m-tile size
        rows = max(small_max_tiles(topk, tmax, bm, e_local) * bm for bm in bms)
        tiles = max(small_max_tiles(topk, tmax, bm, e_local) for bm in bms)
        self.ctl = torch.zeros(SC_TILE + 16 * tiles, dtype=torch.int32, device=dev)
        self.a2 = torch.empty((rows, I), dtype=torch.uint8, device=dev)
        self.a2s = torch.empty((rows, I // 128), dtype=torch.float32, device=dev)
        self.out = torch.empty((tmax, H), dtype=torch.bfloat16, device=dev)
        # the kernel's buffer arguments (SMALL_PARAMS order)
        self.bufs = (self.out, self.sym, self.stab, self.ctl, self.a2, self.a2s)
        build = {
            "H": H,
            "I": I,
            "TOPK": topk,
            "E_LOCAL": e_local,
            "TMAX": tmax,
            "NUM_CU": layer.cus,
            "XCDS": layer.xcds,
            "NPES": npes,
            "LIMIT": float(layer.swiglu_limit),
            "A1_TOKEN": layer.a1_token,
        }
        mi308x = layer.cus == 80
        self.kernel = host.launcher(
            ep_mega_small_kernel,
            dev.index,
            **build,
            **(SMALL_KEY_CU80 if mi308x else SMALL_KEY),
        )
        self.kernel_tiny = (
            host.launcher(
                ep_mega_small_kernel, dev.index, **build, **SMALL_KEY_CU80_TINY
            )
            if mi308x
            else self.kernel
        )

    def forward(self, x, ids, wts, W, max_tokens=None):
        """x bf16 [T, H], ids int32 / wts f32 [T, topk]; ``max_tokens`` (the most rows
        on any rank, None: the capacity) picks the kernel variant -> bf16 [T, H] (a
        view).
        """
        from . import host

        T = x.shape[0]
        tiny = max_tokens is not None and int(max_tokens) <= SMALL_TINY_ROWS
        kernel = self.kernel_tiny if tiny else self.kernel
        w = [W[n] for n in ("w1", "w1_scale", "w1_exp", "w2", "w2_scale", "w2_exp")]
        host.launch(kernel, x.contiguous(), ids, wts, *self.bufs, *w, T, self.rank)
        return self.out[:T]
