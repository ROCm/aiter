# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The small path's kernel (gfx942): the EP4 / EP8 a8w4 MoE layer for decode-sized
batches as ONE kernel launch per call: x quant + dispatch, gemm1, gemm2 and the combine.

Design: aiter ``ops/flydsl/kernels/mega_moe/mega_moe_small_m.py`` (the MegaMoEV2
small-input path, gfx950), on the GEMM tiles of ``kloop._make_core`` (fd2 mxfp4 W
streamed into VGPRs, fp8 A through LDS):

- Fixed slots: every local expert owns TMAX rows on its rank (TMAX >= the batch over all
  ranks; a token sends at most one route to an expert), so a source writes a route
  straight into its expert's next row on the destination: one system-scope atomic on the
  destination's ``run[expert]`` gives the row. No count exchange, no plan kernel, no sort.
- Producers (workgroups [0, P)): one wave per token (tokens striped over the producers
  first): the bf16 row -> fp8 + one f32 scale per 128 columns in registers while the
  token's routes take their rows (lanes [0, topk), one round trip), then the row,
  scales, weight and source id go to each destination (written through). Each producer,
  once its stores completed, adds DONE_UNIT / P to ``done[me]`` on every rank.
- Plan: every workgroup waits for ``done`` of all ranks (epoch x DONE_UNIT), reads the
  ``run`` counts of its E_LOCAL experts and derives the same tile list (BM-row m-tiles,
  expert order); nothing is published.
- Units: XCD x takes, from its own counter, its eighth of the gemm1 units (m-tile x 128
  inter cols, m-major) and then its eighth of the gemm2 units (m-tile x NO out cols): the
  same m-tiles, so gemm2 mostly reads a2 rows its own XCD wrote (a2 is written through:
  at the slice ends, and for units taken from another XCD's counter once the own one is
  empty, another XCD reads them). On MI308X's 4 XCDs each XCD takes two of the eight
  slices (``atomic._home_queue``). gemm1 = the main kernel's (TR epilogue: act, fp8 a2 +
  one scale per (row, 128 cols), the accumulator rescaled at every 128-K group); a gemm2
  unit waits for the I/128 gemm1 units of its m-tile (W prefetch already in flight), then
  writes every row (times the route weight, bf16) into ``cin[token, slot]`` of the
  route's source rank: one wave per row.
- Combine: the last workgroup to finish (two-level count) resets the counters and sets
  ``cflag[me]`` = epoch on every rank; workgroup b < max(n, 1) (n: this rank's tokens)
  waits for ``cflag`` of all ranks and sums the topk rows of tokens b, b + GRID, ... into
  ``out`` (f32, slot order; a negative id contributes nothing).

Epoch: ``ctl[SC_EPOCH] + 1``, stored back by the last workgroup: the same on every rank
as long as every rank makes the same calls, right in CUDA graph replays. A rank enters
call N + 1 only after all ranks' rows of call N reached it, i.e. after every rank finished
reading its slots and reset its ``run`` counts. Everything a peer reads lives in the
uncached MORI heap and is written with system-scope stores; a flag is stored only after
the data stores completed (``s_waitcnt vmcnt(0)``): no L2 write-back or invalidation.

Needs the whole GPU: the grid (``NUM_CU`` x ``WPC`` workgroups, ``NUM_CU`` the GPU's CUs)
must be resident at once (the plan wait and the combine wait spin).
"""

import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .atomic import (
    _atomic_add_at,
    _atomic_load_at,
    _home_queue,
    _sys_load_at,
    _sys_store_at,
    lane0_add,
    spin_ge,
)
from .cvt import _quant_fp8
from .hw import (
    CM_NT,
    CM_SYS,
    LDS_BYTES_MAX,
    _opaque_tx,
    _readlane,
    _sleep,
    _u,
    kernel_launcher,
    reload_kernargs,
)
from .mem import (
    _buffer_i32_scalar_read,
    _global_i32_buffer_tiles,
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
    for n in (
        "x",
        "ids",
        "tw",
        "out",
        "sym",
        "stab",
        "ctl",
        "a2",
        "a2s",
        "w1",
        "w1s",
        "w1e",
        "w2",
        "w2s",
        "w2e",
    )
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
):
    """The small megamoe kernel for (H, I, top-k), ``E_LOCAL`` experts on each of ``NPES``
    ranks (4 or 8) and batches of <= TMAX tokens over all ranks (fixed slots of TMAX
    rows per expert). ``NUM_CU`` / ``XCDS``: CUs and XCDs of the GPU, 304 / 8 (MI300X)
    or 80 / 4 (MI308X). ``BM``: rows of an m-tile (row variants 16 .. BM); ``ARB`` /
    ``PF``: K bytes per A tile / W prefetch distance of both GEMMs; ``WPC``: workgroups
    per CU; ``LIMIT``: the swiglu limit (0: none)."""
    NT = 64 * NW
    NG, ND = I // NI, H // NO  # gemm1 / gemm2 units per m-tile
    G1N, G2N = H // 128, I // 128  # 128-K scale groups of gemm1 / gemm2
    GRID = NUM_CU * WPC
    E_GLOBAL = NPES * E_LOCAL
    CAP = TMAX
    ROWS = E_LOCAL * CAP  # fixed-slot rows of a rank
    ROWV = tuple(r for r in (16, 32, 64) if r <= BM)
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
    # a lane per row scale (producers) in one wave; the plan takes the local experts 64
    # (a wave) at a time
    assert G1N <= 64, G1N
    PLAN_PASSES = -(-E_LOCAL // 64)
    assert 1 <= TOPK <= 8 and WPC in (1, 2), (TOPK, WPC)
    # done[s] on every rank: each of source s's P producers adds DONE_UNIT / P, so a call
    # adds DONE_UNIT whatever P (the call with epoch k is complete at k DONE_UNIT)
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
    )

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, LDS_BYTES, 16]

    def kernel(**args):
        lds_ptr = fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr
        ctx = task_context(
            H=H,
            I=I,
            E_LOCAL=E_LOCAL,
            BM=BM,
            ARB=ARB,
            PF=PF,
            NO=NO,
            ROWV=ROWV,
            LIMIT=LIMIT,
            LDS_BYTES=LDS_GEMM,
            lds_ptr=lds_ptr,
        )
        lds = ctx.lds
        tx0 = fx.Int32(fx.thread_idx.x)
        lane0 = tx0 % fx.Int32(64)
        wave0 = _u(tx0 // fx.Int32(64))
        bid = fx.Int32(fx.block_idx.x)
        ctl0 = fx.Int64(args["ctl"])
        sym0 = fx.Int64(args["sym"])
        epoch = _u(_sys_load_at(ctl0 + fx.Int64(SC_EPOCH * 4))) + fx.Int32(1)

        def ctl_at(i):
            return ctl0 + fx.Int64(fx.Int32(i) * fx.Int32(4))

        def to_all(v, slot):
            """wave 0's uniform ``v`` -> every wave (LDS word ``slot``)."""
            if wave0 == fx.Int32(0):
                _store(lds, fx.Int32(L_BC + slot), v)
            rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()
            r = _u(lds[fx.Int32(L_BC + slot)])
            rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()
            return r

        def wait_flags(base, target):
            """wave 0: until the NPES i32 words at base + s * LINE all hold ``target``."""
            if wave0 == fx.Int32(0):
                addr = base + fx.Int64(
                    fx.min(lane0, fx.Int32(NPES - 1)) * fx.Int32(LINE)
                )
                seen = _sys_load_at(addr)
                # ballot is unstable (not in fx.rocdl.__all__) and FlyDSL 0.5.3 has no
                # stable wave vote: one scalar compare ends the spin of the whole wave.
                pending = fx.Int64(
                    rocdl.ballot(T.i64, _raw(seen != target))
                ) != fx.Int64(0)
                while pending:
                    _sleep(2)
                    seen = _sys_load_at(addr)
                    pending = fx.Int64(
                        rocdl.ballot(T.i64, _raw(seen != target))
                    ) != fx.Int64(0)
            gpu.barrier()

        def reload():
            return reload_kernargs(SMALL_PARAMS)

        # -------------------------------------------------------------- producers
        def load_row(x_rs, t, lane):
            """bf16 x row t: per lane CH x 2 x 16 B (elements c*1024 + lane*16 .. + 16)."""
            return [
                [
                    Vec(
                        _ld(
                            x_rs,
                            t * fx.Int32(H // 2)
                            + fx.Int32(c * 512 + h * 4)
                            + lane * fx.Int32(8),
                            4,
                        )
                    )
                    for h in range(2)
                ]
                for c in range(CH)
            ]

        def quant_row(raw, lane):
            """``load_row``'s chunks -> per lane: CH x 16 fp8 (i32x4) and, in lanes
            [0, H/128), the f32 scale of 128-col group ``lane`` (max(amax, 2^-117) / 240,
            1 for an all-zero group; as mega_quant_kernel)."""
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
            src = (lane % fx.Int32(8)) * fx.Int32(
                8
            )  # group g: chunk g // 8, lane (g % 8) * 8
            sv = fx.Int32(0)
            for c in range_constexpr(CH):
                sv = (lane // fx.Int32(8) == fx.Int32(c)).select(
                    _bcast_lane(ss[c], src), sv
                )
            return qs, sv

        def produce(a, lane, wave):
            """Wave ``wave`` of producer ``bid``: tokens bid + P wave, + 8 P, ... (a small
            batch spreads over the producers: one CU's remote stores are slow)."""
            n_ = a["n"]
            tab_rs = _rsrc(a["stab"], NPES * 8)
            peer = (lane & fx.Int32(NPES - 1)) * fx.Int32(2)
            base_lo = fx.Int32(_ld(tab_rs, peer))  # lane: rank lane % 8's heap base
            base_hi = fx.Int32(_ld(tab_rs, peer + fx.Int32(1)))
            x_rs = _rsrc(a["x"], fx.Int64(n_) * fx.Int64(H * 2))
            ids_rs = _rsrc(a["ids"], fx.Int64(n_) * fx.Int64(TOPK * 4))
            tw_rs = _rsrc(a["tw"], fx.Int64(n_) * fx.Int64(TOPK * 4))
            kl = lane < fx.Int32(TOPK)
            t = bid + wave * fx.Int32(P)
            while t < n_:
                ri = t * fx.Int32(TOPK) + lane
                g = kl.select(fx.Int32(_ld(ids_rs, ri, mask=kl)), fx.Int32(-1))
                wbits = fx.Int32(_ld(tw_rs, ri, mask=kl))
                raw = load_row(
                    x_rs, t, lane
                )  # in flight during the atomic's round trip
                valid = (g >= fx.Int32(0)) & (g < fx.Int32(E_GLOBAL))
                gs = valid.select(g, fx.Int32(0))
                dest = gs // fx.Int32(E_LOCAL)
                e = gs % fx.Int32(E_LOCAL)
                lo = _bcast_lane(base_lo, dest)
                hi = _bcast_lane(base_hi, dest)
                slot = fx.Int32(0)
                if valid:
                    slot = _atomic_add_at(
                        _addr(lo, hi) + fx.Int64(O_RUN) + fx.Int64(e * fx.Int32(LINE)),
                        1,
                        "one-as",
                    )
                ok = (valid & (slot < fx.Int32(CAP))).select(fx.Int32(1), fx.Int32(0))
                row = e * fx.Int32(CAP) + slot
                qs, sv = quant_row(raw, lane)
                for k in range_constexpr(TOPK):
                    if _readlane(ok, k) != fx.Int32(0):
                        rk = fx.Int64(_readlane(row, k))
                        db = _addr(_readlane(lo, k), _readlane(hi, k))
                        rx_rs = _rsrc(db + fx.Int64(O_RX) + rk * fx.Int64(H), H)
                        for c in range_constexpr(CH):
                            buffer_store(
                                qs[c],
                                rx_rs,
                                fx.Int32(c * 256) + lane * fx.Int32(4),
                                cache_modifier=P2P,
                            )
                        buffer_store(
                            sv,
                            _rsrc(
                                db + fx.Int64(O_RS) + rk * fx.Int64(G1N * 4), G1N * 4
                            ),
                            lane,
                            mask=lane < fx.Int32(G1N),
                            cache_modifier=P2P,
                        )
                        sid = fx.Int32(k << 24) | (a["me"] << fx.Int32(16)) | t
                        first = lane == fx.Int32(0)
                        buffer_store(
                            _readlane(wbits, k),
                            _rsrc(db + fx.Int64(O_RW) + rk * fx.Int64(4), 4),
                            fx.Int32(0),
                            mask=first,
                            cache_modifier=P2P,
                        )
                        buffer_store(
                            sid,
                            _rsrc(db + fx.Int64(O_RID) + rk * fx.Int64(4), 4),
                            fx.Int32(0),
                            mask=first,
                            cache_modifier=P2P,
                        )
                t = t + fx.Int32(P * NW)

        # -------------------------------------------------------------- plan
        def plan():
            """wave 0: rows of each local expert -> LDS cnt[e], tb[e] (its first m-tile),
            tb[E_LOCAL] (m-tiles in all). Lane l takes experts l, l + 64, ...: a scan per
            64 experts, each pass offset by the m-tiles of the passes before."""
            if wave0 == fx.Int32(0):
                before = fx.Int32(0)
                for p in range_constexpr(PLAN_PASSES):
                    le = lane0 + fx.Int32(p * 64)
                    e = fx.min(le, fx.Int32(E_LOCAL - 1))
                    c = _sys_load_at(
                        sym0 + fx.Int64(O_RUN) + fx.Int64(e * fx.Int32(LINE))
                    )
                    c = (le < fx.Int32(E_LOCAL)).select(
                        fx.min(c, fx.Int32(CAP)), fx.Int32(0)
                    )
                    nt = (c + fx.Int32(BM - 1)) // fx.Int32(BM)
                    inc = nt
                    for bit in range_constexpr(6):
                        d = 1 << bit
                        other = _bcast_lane(
                            inc, fx.max(lane0 - fx.Int32(d), fx.Int32(0))
                        )
                        inc = inc + (lane0 >= fx.Int32(d)).select(other, fx.Int32(0))
                    if le < fx.Int32(E_LOCAL):
                        _store(lds, fx.Int32(L_CNT) + le, c)
                        _store(lds, fx.Int32(L_TB) + le, before + inc - nt)
                    if le == fx.Int32(E_LOCAL - 1):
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
            j = tile - _u(lds[fx.Int32(L_TB) + e])
            rows = fx.min(_u(lds[fx.Int32(L_CNT) + e]) - j * fx.Int32(BM), fx.Int32(BM))
            return e, rows, e * fx.Int32(CAP) + j * fx.Int32(BM)

        # -------------------------------------------------------------- gemm1
        def gemm1_unit(a, u, tx, lane, wave):
            th = task_thread(tx, lane, wave)
            tile = u // fx.Int32(NG)
            nb = u - tile * fx.Int32(NG)
            e, n_valid, row0 = locate(tile)
            arow = tile * fx.Int32(BM)

            def row_base16(row):  # rows past the m-tile's valid ones read past the end
                return (row < n_valid).select(
                    (row0 + row) * fx.Int32(H // 16), fx.Int32(ROWS * (H // 16))
                )

            def srow_of(rr):  # padding rows read past the end: 0 (acts as 1)
                return (rr < n_valid).select(
                    (row0 + rr) * fx.Int32(G1N), fx.Int32(ROWS * G1N)
                )

            def done():
                lane0_add(lane0, ctl_at(fx.Int32(SC_TILE) + tile * fx.Int32(16)), 1)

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
                scale_src=lambda: (a["sym"] + fx.Int64(O_RS), ROWS * G1N * 4),
                srow_of=srow_of,
                wait=None,
                split=True,
                done=done,
            )

        # -------------------------------------------------------------- gemm2
        def gemm2_unit(a, u, tx, lane, wave):
            th = task_thread(tx, lane, wave)
            lane_div_16 = th[3]
            tile = u // fx.Int32(ND)
            nb = u - tile * fx.Int32(ND)
            e, n_valid, row0 = locate(tile)
            arow = tile * fx.Int32(BM)

            def row_base16(row):
                return (arow + row) * fx.Int32(I // 16)

            def wait():  # every gemm1 unit of the m-tile done
                if wave == fx.Int32(0):
                    spin_ge(
                        ctl_at(fx.Int32(SC_TILE) + tile * fx.Int32(16)),
                        fx.Int32(NG),
                        "agent-one-as",
                    )
                gpu.barrier()

            def weights(R, data, mi):
                return [data[0][mi][v].bitcast(fx.Float32) for v in range(4)]

            def route_loads(R):
                """Issued before the m-tile wait: the weights of this lane's epilogue rows
                (L//16)*4 + v of each 16-row block, the source ids of this wave's scatter rows
                (w, w + NW, ...); producers wrote them before the plan."""
                sw_tiles = _global_i32_buffer_tiles(
                    a["sym"] + fx.Int64(O_RW), ROWS * 4, 1
                )
                sw_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
                wts = [
                    [
                        _buffer_i32_scalar_read(
                            sw_tiles,
                            row0 + fx.Int32(mi * 16 + v) + lane_div_16 * fx.Int32(4),
                            sw_atom,
                        )
                        for v in range(4)
                    ]
                    for mi in range(R // 16)
                ]
                rid_rs = _rsrc(a["sym"] + fx.Int64(O_RID), ROWS * 4)
                sids = [
                    fx.Int32(_ld(rid_rs, row0 + fx.Int32(p * NW) + wave))
                    for p in range(-(-R // NW))
                ]
                return wts, sids

            def scatter(R, data):
                """bf16 LDS tile [R, NO] -> row r into cin[token, slot] of its source rank:
                wave w sends rows w, w + NW, ... (64 lanes x VW i32 per row; a padding row's
                stores fall outside an empty range)."""
                sids = data[1]
                for p in range_constexpr(-(-R // NW)):
                    r = fx.Int32(p * NW) + wave
                    sid = _u(sids[p])
                    src = (sid >> fx.Int32(16)) & fx.Int32(NPES - 1)
                    slot = (sid & fx.Int32(0xFFFF)) * fx.Int32(TOPK) + (
                        (sid >> fx.Int32(24)) & fx.Int32(0xFF)
                    )
                    base = _addr(
                        lds[fx.Int32(L_PEER) + src * fx.Int32(2)],
                        lds[fx.Int32(L_PEER + 1) + src * fx.Int32(2)],
                    )
                    dst = (
                        base
                        + fx.Int64(O_CIN)
                        + (fx.Int64(slot) * fx.Int64(H) + fx.Int64(nb * fx.Int32(NO)))
                        * fx.Int64(2)
                    )
                    pk = lds_vec_load(
                        ctx.lds_i32,
                        (r * fx.Int32(NO) + lane * fx.Int32(2 * VW)) * fx.Int32(2),
                        Vec.make_type(VW, fx.Int32) if VW > 1 else T.i32,
                        fx.Int32,
                        align=4 * VW,
                    )
                    buffer_store(
                        pk,
                        _rsrc(dst, (r < n_valid).select(fx.Int32(NO * 2), fx.Int32(0))),
                        lane * fx.Int32(VW),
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
            if bid < fx.Int32(P):
                _tx, lane, wave = _opaque_tx(tx0)
                produce(a, lane, wave)
                rocdl.s_waitcnt(vmcnt=0)  # this wave's P2P stores landed
                gpu.barrier()
                # this producer's share of done[me] on every rank (nested runtime ifs:
                # FlyDSL lowers each to its own branch, as the kernel was validated)
                if wave0 == fx.Int32(0):  # noqa: SIM102
                    if lane0 < fx.Int32(NPES):
                        tab = global_typed_ptr(a["stab"], T.i64, align=8)
                        _atomic_add_at(
                            fx.Int64(tab[lane0])
                            + fx.Int64(O_DONE)
                            + fx.Int64(a["me"] * fx.Int32(LINE)),
                            DONE_UNIT // P,
                            "one-as",
                        )

        def finish(a, units_t):
            """count this workgroup out; the last one resets the counters and tells every
            rank that its rows are sent."""
            top = fx.Int32(-1)
            if wave0 == fx.Int32(0):
                g = bid % fx.Int32(8)
                n_in_g = (fx.Int32(GRID + 7) - g) // fx.Int32(8)
                old = _u(
                    lane0_add(lane0, ctl_at(fx.Int32(SC_SUB) + g * fx.Int32(16)), 1)
                )
                if old == n_in_g - fx.Int32(1):
                    top = _u(lane0_add(lane0, ctl_at(SC_TOP), 1))
            if to_all(top, 2) == fx.Int32(7):
                for i in range(tx0, units_t, NT):
                    _sys_store_at(
                        ctl_at(fx.Int32(SC_TILE) + i * fx.Int32(16)), fx.Int32(0)
                    )
                if tx0 < fx.Int32(8):
                    _sys_store_at(
                        ctl_at(fx.Int32(SC_HEAD) + tx0 * fx.Int32(16)), fx.Int32(0)
                    )
                    _sys_store_at(
                        ctl_at(fx.Int32(SC_SUB) + tx0 * fx.Int32(16)), fx.Int32(0)
                    )
                if tx0 < fx.Int32(E_LOCAL):
                    _sys_store_at(
                        sym0 + fx.Int64(O_RUN) + fx.Int64(tx0 * fx.Int32(LINE)),
                        fx.Int32(0),
                    )
                if tx0 == fx.Int32(0):
                    _sys_store_at(ctl_at(SC_TOP), fx.Int32(0))
                    _sys_store_at(ctl_at(SC_EPOCH), epoch)
                rocdl.s_waitcnt(vmcnt=0)
                gpu.barrier()
                if tx0 < fx.Int32(NPES):
                    tab = global_typed_ptr(a["stab"], T.i64, align=8)
                    _sys_store_at(
                        fx.Int64(tab[tx0])
                        + fx.Int64(O_CFLAG)
                        + fx.Int64(a["me"] * fx.Int32(LINE)),
                        epoch,
                    )

        def combine(a):
            """this rank's tokens b, b + GRID, ...: out[t] = sum of its valid slots' rows.
            Workgroup 0 waits for every rank's flag even without tokens: a call must not
            end before all ranks finished it, or this rank's next call adds to ``done``
            on a rank whose plan still waits for this call's count."""
            if bid < fx.max(a["n"], fx.Int32(1)):
                wait_flags(sym0 + fx.Int64(O_CFLAG), epoch)
                cin_rs = _rsrc(sym0 + fx.Int64(O_CIN), TMAX * TOPK * H * 2)
                out_rs = _rsrc(a["out"], fx.Int64(a["n"]) * fx.Int64(H * 2))
                ids_p = global_typed_ptr(a["ids"], T.i32)
                t = bid
                while t < a["n"]:
                    for p in range_constexpr(-(-UNITS // NT)):
                        # this thread's 16 B of the row; a pass past its end is masked
                        u = tx0 if p == 0 else tx0 + fx.Int32(p * NT)
                        full = (p + 1) * NT <= UNITS
                        acc = Vec.filled(8, 0.0, fx.Float32)
                        for k in range_constexpr(TOPK):
                            g = _u(fx.Int32(ids_p[t * fx.Int32(TOPK) + fx.Int32(k)]))
                            ok = (g >= fx.Int32(0)) & (g < fx.Int32(E_GLOBAL))
                            if const_expr(not full):
                                ok = ok & (u < fx.Int32(UNITS))
                            v = Vec(
                                buffer_load(
                                    cin_rs,
                                    (t * fx.Int32(TOPK) + fx.Int32(k))
                                    * fx.Int32(H // 2)
                                    + u * fx.Int32(4),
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
                                t * fx.Int32(H // 2) + u * fx.Int32(4),
                            )
                        else:
                            buffer_store(
                                acc.to(fx.BFloat16).bitcast(fx.Int32),
                                out_rs,
                                t * fx.Int32(H // 2) + u * fx.Int32(4),
                                mask=u < fx.Int32(UNITS),
                            )
                    t = t + fx.Int32(GRID)

        a0 = reload()
        if tx0 < fx.Int32(2 * NPES):  # every rank's heap base -> LDS (gemm2's scatter)
            _store(
                lds,
                fx.Int32(L_PEER) + tx0,
                fx.Int32(_ld(_rsrc(a0["stab"], NPES * 8), tx0)),
            )
        produce_if(a0)
        wait_flags(sym0 + fx.Int64(O_DONE), epoch * fx.Int32(DONE_UNIT))
        plan()
        tiles = _u(lds[fx.Int32(L_TB + E_LOCAL)])
        home = _u(_home_queue(XCDS))
        u1 = tiles * fx.Int32(NG)
        u2 = tiles * fx.Int32(ND)
        # slice c (XCD c's on 8 XCDs): gemm1 units [c u1 / 8, (c + 1) u1 / 8), then gemm2
        # units [c u2 / 8, (c + 1) u2 / 8) on its counter; the own slice first, then the
        # others' leftovers (a plain load first: an atomic per leftover workgroup slows the
        # units still running)
        q = fx.Int32(0)
        while q < fx.Int32(8):
            cand = (home + q) & fx.Int32(7)
            b1 = cand * u1 // fx.Int32(8)
            n1 = (cand + fx.Int32(1)) * u1 // fx.Int32(8) - b1
            b2 = cand * u2 // fx.Int32(8)
            nall = n1 + (cand + fx.Int32(1)) * u2 // fx.Int32(8) - b2
            head = ctl_at(fx.Int32(SC_HEAD) + cand * fx.Int32(16))
            got = nall
            if wave0 == fx.Int32(0):
                take = q == fx.Int32(0)  # the own slice: no probe
                if q != fx.Int32(0):
                    take = _u(_atomic_load_at(head, "agent-one-as")) < nall
                if take:
                    got = _u(lane0_add(lane0, head, 1))
            i = to_all(got, 0)
            if i < nall:
                run_unit(reload(), i, n1, b1, b2)
                gpu.barrier()  # the unit's LDS reads are done
            else:
                q = q + fx.Int32(1)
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
        attrs={"rocdl.waves_per_eu": 2 * WPC},
    )


# =============================================================================
# host
# =============================================================================

# Kernel keys: m-tile rows, A bytes per K tile, W prefetch depth, workgroups per CU.
# Only BM moves the time beyond +-2% (8x MI300X sweep of each key, and of NO, P and the
# W cache modifiers).
SMALL_KEY = {"BM": 64, "ARB": 256, "PF": 2, "WPC": 1}
# MI308X (80 CUs on the HBM of MI300X): a CU streams ~4x the W bytes of an MI300X CU, so
# more loads in flight win: two workgroups per CU, smaller m-tiles and A K tiles, prefetch
# 1 (EP4 DeepSeek-V4.1-Flash, 2 .. 1024 rows per rank, round-robin and random routing:
# -4 .. -20% vs SMALL_KEY). Batches of up to SMALL_TINY_ROWS rows per rank (decode) run
# BM 16. The variants share the buffers: they depend on TMAX only. BM only changes how
# a rank tiles its own experts' rows (both have the same GRID and producers), so the
# protocol holds even if ranks picked different variants.
SMALL_KEY_CU80 = dict(SMALL_KEY, BM=32, ARB=128, PF=1, WPC=2)
SMALL_KEY_CU80_TINY = dict(SMALL_KEY, BM=16, PF=1, WPC=2)
SMALL_TINY_ROWS = 64


class SmallMRuntime:
    """The small path of one rank: ONE kernel per call for batches of at most ``tmax``
    tokens over all ranks (``tmax`` rows of fixed slots per local expert, the combine
    ``tmax`` x ``topk`` rows: ~196 MB of the MORI heap at tmax 1024, H 4096, top-8).
    Negative ids are no routes (their rows stay 0). ``num_cu`` / ``xcds``: CUs and XCDs
    of the GPU (the kernel's grid has ``WPC`` workgroups per CU)."""

    @staticmethod
    def check_capacity(*, world_size, model_dim, inter_dim, experts, topk, tmax):
        """Refuses a ``tmax`` whose buffers the kernel cannot address: its fixed slots
        (``rx``, gemm1's A through one buffer descriptor), the combine rows (``cin``) and
        gemm2's A (``a2``) each stay below 2 GiB (i32 byte offsets, and a masked lane's
        offset 0x7FFFFFFF must be out of range), and tmax <= 2^16."""
        bm = SMALL_KEY["BM"]
        H, I, topk = int(model_dim), int(inter_dim), int(topk)
        e_local = int(experts) // int(world_size)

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
            raise ValueError(
                f"small_M at {tmax // world_size} tokens per rank: "
                + ", ".join(f"{k} {v / 2**30:.2f} GiB" for k, v in big.items())
                + f"; the kernel addresses buffers below 2 GiB, at most "
                f"{fits // world_size} tokens per rank here"
            )

    def __init__(
        self,
        *,
        rank,
        world_size,
        model_dim,
        inter_dim,
        experts,
        topk,
        tmax,
        swiglu_limit,
        num_cu,
        xcds,
    ):
        from . import host
        from .protocol import SC_TILE

        self.check_capacity(
            world_size=world_size,
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=experts,
            topk=topk,
            tmax=tmax,
        )
        # An expert's fixed slots are whole m-tiles of BM rows: tmax rounds up to them
        # (the caller's limit on the tokens of a call stays tmax).
        bm = SMALL_KEY["BM"]
        tmax = -(-int(tmax) // bm) * bm
        self.rank, self.topk, self.tmax = int(rank), int(topk), tmax
        H, I = int(model_dim), int(inter_dim)
        e_local = int(experts) // int(world_size)
        dev = torch.device("cuda", torch.cuda.current_device())
        self.sym = host.symmetric(
            (small_sym_layout(H, topk, tmax, e_local, int(world_size))[1],), torch.uint8
        )
        torch.cuda.synchronize()
        import mori.shmem as ms

        ms.shmem_barrier_all()
        self.stab = host.peer_table(self.sym, self.rank, world_size)
        bms = (16, 32, 64)  # a2 rows / tile counters for every m-tile size
        rows = max(small_max_tiles(topk, tmax, bm, e_local) * bm for bm in bms)
        tiles = max(small_max_tiles(topk, tmax, bm, e_local) for bm in bms)
        self.ctl = torch.zeros(SC_TILE + 16 * tiles, dtype=torch.int32, device=dev)
        self.a2 = torch.empty((rows, I), dtype=torch.uint8, device=dev)
        self.a2s = torch.empty((rows, I // 128), dtype=torch.float32, device=dev)
        self.out = torch.empty((tmax, H), dtype=torch.bfloat16, device=dev)
        build = {
            "H": H,
            "I": I,
            "TOPK": self.topk,
            "E_LOCAL": e_local,
            "TMAX": self.tmax,
            "NUM_CU": int(num_cu),
            "XCDS": int(xcds),
            "NPES": int(world_size),
            "LIMIT": float(swiglu_limit),
        }
        mi308x = int(num_cu) == 80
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
        """x bf16 [T, H], ids int32 [T, topk], wts f32 [T, topk]; ``W`` the weights
        dict; ``max_tokens``: the most rows of this call on any rank (None: the
        capacity), which picks the kernel variant. Returns bf16 [T, H], a view of the
        output buffer (valid until the next call)."""
        from . import host

        T = x.shape[0]
        tiny = max_tokens is not None and int(max_tokens) <= SMALL_TINY_ROWS
        host.launch(
            self.kernel_tiny if tiny else self.kernel,
            x.contiguous(),
            ids,
            wts,
            self.out,
            self.sym,
            self.stab,
            self.ctl,
            self.a2,
            self.a2s,
            W["w1"],
            W["w1_scale"],
            W["w1_exp"],
            W["w2"],
            W["w2_scale"],
            W["w2_exp"],
            T,
            self.rank,
        )
        return self.out[:T]
