# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

# ruff: noqa: B023, SIM102 -- FlyDSL trace-time code: the lambdas handed to pick() run inside the same loop
# iteration (no late binding), and every `if` on a traced value lowers to its own scf.if (not foldable into `and`).
"""FlyDSL device code for the Qwen3.5 routed-expert MoE layers (EP8; 32 / 64 local experts, top-8 / top-10):
the whole layer as ONE persistent kernel per rank (8 XCD x 38 blocks x 256 threads), generic over
(hidden H, intermediate INTER, local experts NL, top-k TOPK, experts E) at compile time.

Same phases as mega_fly.py (front / plan / pool / combine), with:
  * GEMM1 units of 64 gate + 64 up features (NC1 = INTER / 64 slices), act scale per (row, 64 features);
  * GEMM2 units of 256 output features, k-loop in groups of 4 k-steps of 64 (any INTER % 256 == 0);
  * an 8 x NL count matrix, [token][TOPK] combine slots, 4-bit k in the entry code;
  * the plan built with one wave-wide scan (NL <= 64), units claimed XCD-major then from one ticket counter.
Every unit's output region and k order are fixed by the counts, so results never depend on claim order.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .mega_moe_gfx942_fp8 import (
    ACT_MIN,
    L_HDR,
    L_PEER,
    L_PLAN,
    L_SCAN,
    L_STG,
    L_SW1,
    L_SW2,
    L_SW2R,
    L_SXS,
    L_WAM,
    NB,
    OROW,
    SAS_LD,
    SC1,
    STG_LD,
    STG_SZ,
    SXS_LD,
    VOL,
    acq_xcd,
    add_agt,
    aperm,
    bf_hi,
    bf_lo,
    bld,
    f32,
    gld,
    gst,
    i8_to_f,
    ld64_sys,
    ld_agt,
    ld_sys,
    mfma,
    mkrs,
    pack4_fp8,
    pack_bf2,
    peer,
    pick,
    rel_xcd,
    rint_i8,
    silu,
    sink,
    sld,
    slot_ok,
    sp,
    spin_agt,
    spin_sys,
    sst,
    st64_sys,
    st_agt,
    st_sys,
    tag64,
    zero4,
)

MAXT = 128  # default tokens-per-rank capacity (build argument; 128 or 512)
HMAX = 4096
IMAX = 1536
NLMAX = 256
KMAX = 10
NBLK = 8 * NB  # default grid (build argument NB = CUs per XCD)
BH = NBLK - 1


class Layout:
    """heap (mori shmem, symmetric) and local scratch of one build: offsets / sizes in bytes, the max row tiles MT
    and the pool-counter words S_*"""

    def __init__(self, H, INTER, NL, TOPK, E, W=8, MAXT=128, NB=NB):
        self.NBLK = 8 * NB
        rpe = W * MAXT  # rows one expert can receive (every source rank's tokens once)
        # max row tiles per call: 128-row tiles; 64-row tiles only when the 128-row ones give fewer GEMM1 units than
        # blocks, and 32-row tiles only when the 64-row ones do too, i.e. at most (NBLK - 1) // NC1 of them. An
        # expert's 32-row tiles are at most 4x its 64-row ones (97-127 rows: 1 tile of 64, 4 of 32), so at most
        # 4 ((NBLK - 1) // NC1); a 64-row plan has at most 2x its 128-row tiles, below the same bound
        self.MT = max(
            NL + (W * MAXT * TOPK + 127) // 128,
            4 * ((self.NBLK - 1) // (INTER // 64)),
        )
        self._SIZES = {
            "recv_x": 2 * W * MAXT * H,
            "recv_s": 2 * W * MAXT * 32 * 4,
            "ent": 2 * NL * W * MAXT * 8,
            "ewt": 2 * NL * W * MAXT * 4,
            "cntw": 2 * W * NL * 8,
            "comb": 2 * MAXT * TOPK * H * 2,
            "cflag": MAXT * TOPK * 4,
        }
        self.S_RDY = 0
        self.S_DONE = 2 * self.MT * 32
        self.S_TK = 4 * self.MT * 32
        self._LSIZES = {
            "act": NL * rpe * INTER,
            "acts": NL * rpe * (16 if INTER <= 1024 else 32) * 4,
            "list": self.NBLK * rpe * 4,
            "lw": self.NBLK * rpe * 4,
            "sync": (self.S_TK + 64) * 4,
            "st": self.NBLK * 4,
        }
        self.HEAP_OFF, self.HEAP_BYTES = _offsets(self._SIZES)
        self.LOC_OFF, self.LOC_BYTES = _offsets(self._LSIZES)


def _offsets(sizes):
    off, t = {}, 0
    for k, v in sizes.items():
        off[k] = t
        t += (v + 4095) // 4096 * 4096
    return off, t


# plan in LDS (after the two staging buffers): packed counts [e][W / 2] (2 x u16), per expert (tile prefix | rows
# << 16) [NL + 1], claimed unit
P_CNT = L_PLAN
P_TR = L_PLAN + 1024
P_CL = L_PLAN + 1024 + 4 * (NLMAX + 2)
LDS_BYTES = P_CL + 8
assert LDS_BYTES <= 65536


@fx.struct
class Smem35:
    pool: fx.Array[fx.Int8, LDS_BYTES, 16]


D1 = 4  # GEMM1 register ring depth (k-blocks of 128)
D2 = 2  # GEMM2 register ring depth (k-steps of 64), divides GS
GS = 4  # GEMM2 k-steps per loop group
PWA = 2  # weight loads: nt (streamed once per call under uniform routing)
NGS = (1, 2, 4, 8)

_BUILT = {}


def supports(H, INTER, NL, TOPK, E, W=8, MAXT=128, NB=NB):
    """compile-time limits of this kernel family (64 gate + 64 up GEMM1 slices, 256-output GEMM2 slices)"""
    return (
        W in (2, 4, 8)
        and E == W * NL
        and NL & (NL - 1) == 0
        and 1 <= NL <= NLMAX
        and E % 64 == 0
        and TOPK % 2 == 0
        and TOPK <= KMAX
        and H % 512 == 0
        and H <= HMAX
        and INTER % 256 == 0
        and 512 <= INTER <= IMAX
        and INTER // 64 <= 24
        # packed per-expert counts [NL][W / 2]: one P_CNT word (and thread) each
        and W * NL // 2 <= 256
        and MAXT in (128, 512)
        and 1 <= NB <= 38
    )


def g2_rescale(acc, NG, cp, nblk, n4, L, l16, NKB2, SAS=SAS_LD):
    """running rescale of the unscaled GEMM2 accumulators before 32-k chunk c = 8 n4 + cp: at a w2 block boundary
    (c % 4 == 0) by w2s[blk-1]/w2s[blk], at an act-scale boundary (c % 2 == 0, 64 features) by acts[i-1]/acts[i]
    """
    if cp % 2 != 0:
        return acc
    wr = (
        sld(L + L_SW2R + (nblk * NKB2 + n4 * 2 + cp // 4) * 4, fx.Float32)
        if cp % 4 == 0
        else None
    )
    out = list(acc)
    for g in range(NG):
        rg = sld(L + L_SXS + ((g * 16 + l16) * SAS + n4 * 4 + cp // 2) * 4, fx.Float32)
        if wr is not None:
            rg = rg * wr
        for t in range(4):
            out[t * NG + g] = out[t * NG + g] * rg
    return out


def build(H, INTER, NL, TOPK, E, W=8, MAXT=128, NB=NB):
    key = (H, INTER, NL, TOPK, E, W, MAXT, NB)
    if key in _BUILT:
        return _BUILT[key]
    assert supports(*key), key
    lay = Layout(*key)
    HEAP_OFF, LOC_OFF = lay.HEAP_OFF, lay.LOC_OFF
    MT, S_RDY, S_DONE, S_TK = lay.MT, lay.S_RDY, lay.S_DONE, lay.S_TK
    NBLK = lay.NBLK
    BH = NBLK - 1
    RPE = W * MAXT  # act / list rows per expert
    NTB = (MAXT + NBLK - 1) // NBLK  # tokens per block in front / combine
    TOKM = (
        255 if MAXT <= 256 else 4095
    )  # token bits of an entry code (code = token << 4 | k)
    PB = 8 if MAXT < 256 else 16  # bits per earlier-token position counter
    NCH = MAXT // 64  # 64-token chunks scanned for earlier tokens
    NLC = (NL + 63) // 64  # experts per lane in the plan scan / decode
    K1 = H // 128
    NC1 = INTER // 64  # GEMM1 slices (64 gate + 64 up features) = act scales per row
    NC2 = H // 256  # GEMM2 slices (256 output features)
    NKB2 = INTER // 128
    NKS = INTER // 64  # GEMM2 k-steps
    NG4 = NKS // GS
    NSW1 = 2 * NKB2 * K1
    NSW2 = K1 * NKB2
    W1C = K1 * 16384  # shuffled w1 bytes per (expert, GEMM1 slice)
    W2C = NKS * 16384  # shuffled w2 bytes per (expert, GEMM2 slice)
    HT = H // 16
    LNL = NL.bit_length() - 1
    NPW = (TOPK * PB + 31) // 32  # position counters packed per word
    PPW = 32 // PB  # position counters per word
    WH = W // 2  # count words per expert (two 16-bit source counts each)
    LWH = WH.bit_length() - 1
    CS = H * 2  # combine slot bytes
    AST = 16 if NC1 <= 16 else 32  # act-scale floats per row (one per GEMM1 slice)
    SAS = (
        SAS_LD if NC1 <= 16 else NC1 + 1
    )  # LDS row stride of the act-scale ratios (<= SXS_LD)
    assert K1 % D1 == 0 and NKS % GS == 0 and NG4 >= 2 and NC1 <= 24 and SAS <= 33
    assert lay.MT < 65536 and RPE < 65536  # 16-bit tile prefix / rows in P_TR

    @flyc.kernel(
        name=f"mega_moe_ag35_{H}_{INTER}_{NL}_{TOPK}_w{W}_t{MAXT}_n{NB}",
        known_block_size=[256, 1, 1],
    )
    def mega_moe_fly35(
        a_x: fx.Int64,
        a_ids: fx.Int64,
        a_tw: fx.Int64,
        a_out: fx.Int64,
        a_w1: fx.Int64,
        a_w1s: fx.Int64,
        a_w2: fx.Int64,
        a_w2s: fx.Int64,
        M: fx.Int32,
        rank: fx.Int32,
        a_peers: fx.Int64,
        a_loc: fx.Int64,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        b = fx.Int32(fx.block_idx.x)
        lane = tid & fx.Int32(63)
        wave = tid >> fx.Int32(6)
        l16 = lane & fx.Int32(15)
        q4 = lane >> fx.Int32(4)
        lds = fx.SharedAllocator().allocate(Smem35).peek()
        L = fx.Int32(fx.ptrtoint(lds.pool.ptr))

        my = gld(a_peers + fx.Int64(rank) * 8, fx.Int64)
        a_st = a_loc + LOC_OFF["st"]
        a_sync = a_loc + LOC_OFF["sync"]
        a_list = a_loc + LOC_OFF["list"]
        a_lw = a_loc + LOC_OFF["lw"]
        a_act = a_loc + LOC_OFF["act"]
        a_acts = a_loc + LOC_OFF["acts"]

        if tid == fx.Int32(0):
            sst(L + L_HDR, gld(a_st + fx.Int64(b) * 4))
            sst(L + L_HDR + 20, fx.Int32(-1))
            sst(L + L_HDR + 24, fx.Int32(-1))
        if tid < fx.Int32(W):
            sst(
                L + L_PEER + tid * 8,
                gld(a_peers + fx.Int64(tid) * 8, fx.Int64),
                fx.Int64,
                None,
                8,
            )
        fx.barrier()
        ep = sld(L + L_HDR)
        tgt = ep + fx.Int32(1)
        par = ep & fx.Int32(1)
        opar = fx.Int32(1) - par
        fx.barrier()

        # ---------------------------------------------------------------- zero the other parity's pool counters
        if b == fx.Int32(0):
            for i_z in range_constexpr((2 * MT + 255) // 256):
                iz = tid + 256 * i_z
                if iz < fx.Int32(2 * MT):
                    hi_z = (iz >= fx.Int32(MT)).select(fx.Int32(1), fx.Int32(0))
                    tz = iz - hi_z * fx.Int32(MT)
                    gst(
                        a_sync + fx.Int64(hi_z * S_DONE + (opar * MT + tz) * 32) * 4,
                        fx.Int32(0),
                    )
            if tid == fx.Int32(0):
                gst(a_sync + fx.Int64(S_TK + opar * 32) * 4, fx.Int32(0))
        # ---------------------------------------------------------------- per-expert row counts -> every rank
        if b == fx.Int32(BH):
            for c_h in range_constexpr((E + 255) // 256):
                sst(L + L_STG + (tid + 256 * c_h) * 4, fx.Int32(0))
            fx.barrier()
            for u_h in range_constexpr((MAXT * TOPK + 255) // 256):
                i_h = tid + 256 * u_h
                if i_h < M * fx.Int32(TOPK):
                    id_h = gld(a_ids + fx.Int64(i_h) * 4)
                    t_h = i_h // fx.Int32(TOPK)
                    k_h = i_h - t_h * fx.Int32(TOPK)
                    nd_h = fx.Int32(0) == fx.Int32(
                        0
                    )  # not a repeat of an earlier slot's expert
                    for j_h in range_constexpr(TOPK - 1):
                        idj_h = gld(a_ids + fx.Int64(t_h * TOPK + j_h) * 4)
                        nd_h = nd_h & ((fx.Int32(j_h) >= k_h) | (idj_h != id_h))
                    if (id_h >= fx.Int32(0)) & (id_h < fx.Int32(E)) & nd_h:
                        fx.atomic_add(
                            sp(L + L_STG + id_h * 4),
                            fx.Int32(1),
                            syncscope=fx.rocdl.SyncScope.Workgroup,
                        )
            fx.barrier()

            def publish(ex_h):
                cnt_h = sld(L + L_STG + ex_h * 4)
                pd_h = peer(L, ex_h >> fx.Int32(LNL))
                st64_sys(
                    pd_h
                    + HEAP_OFF["cntw"]
                    + fx.Int64((par * W + rank) * NL + (ex_h & fx.Int32(NL - 1))) * 8,
                    tag64(cnt_h, tgt),
                )

            for c_h in range_constexpr((E + 255) // 256):
                if E % 256 == 0:
                    publish(tid + 256 * c_h)
                else:
                    if tid + 256 * c_h < fx.Int32(E):
                        publish(tid + 256 * c_h)
            fx.barrier()

        def front(t):
            """token t: 1x128 fp8 quant, P2P push of the row to every rank owning one of its experts, entries"""
            ids = []
            tws_f = []
            for k2 in range_constexpr(TOPK // 2):
                iv_f = Vec(gld(a_ids + fx.Int64(t * TOPK + 2 * k2) * 4, fx.Int32, 2))
                tv_f = Vec(gld(a_tw + fx.Int64(t * TOPK + 2 * k2) * 4, fx.Int32, 2))
                ids += [iv_f[0], iv_f[1]]
                tws_f += [tv_f[0], tv_f[1]]
            hon = tid < fx.Int32(HT)
            tx = hon.select(tid, fx.Int32(0))
            xa = a_x + (fx.Int64(t) * H + fx.Int64(tx) * 16) * 2
            r0 = Vec(gld(xa, fx.Int32, 4))
            r1 = Vec(gld(xa + 16, fx.Int32, 4))
            # earlier tokens of this rank, 64 per chunk (lane + 64 c): their ids give this token's per-expert position
            tv_c = []
            id_c = []
            for c in range_constexpr(NCH):
                tok_c = lane + fx.Int32(64 * c)
                tv = tok_c < t
                ta = a_ids + fx.Int64(tv.select(tok_c, fx.Int32(0)) * TOPK) * 4
                idl = []
                for k2 in range_constexpr(TOPK // 2):
                    q = Vec(gld(ta + 8 * k2, fx.Int32, 2))
                    idl += [q[0], q[1]]
                tv_c.append(tv)
                id_c.append(idl)
            oks = slot_ok(ids, TOPK, E)
            mask = fx.Int32(0)
            for k in range_constexpr(TOPK):
                mask = mask | oks[k].select(
                    fx.Int32(1) << (ids[k] >> fx.Int32(LNL)), fx.Int32(0)
                )
            ws = [r0[i] for i in range(4)] + [r1[i] for i in range(4)]
            f = []
            for i in range_constexpr(8):
                f.append(bf_lo(ws[i]))
                f.append(bf_hi(ws[i]))
            am = f32(0.0)
            for i in range_constexpr(16):
                am = am.maximumf(f[i].maximumf(f32(0.0) - f[i]))
            am = am.maximumf(am.shuffle_xor(fx.Int32(1), fx.Int32(64)))
            am = am.maximumf(am.shuffle_xor(fx.Int32(2), fx.Int32(64)))
            am = am.maximumf(am.shuffle_xor(fx.Int32(4), fx.Int32(64)))
            scale = am.maximumf(f32(1e-10)) / f32(240.0)
            inv = f32(1.0) / scale
            qv = Vec.from_elements(
                [
                    pack4_fp8(
                        f[4 * i] * inv,
                        f[4 * i + 1] * inv,
                        f[4 * i + 2] * inv,
                        f[4 * i + 3] * inv,
                    )
                    for i in range(4)
                ],
                dtype=fx.Int32,
            )
            pk_p = [fx.Int32(0) for _ in range(NPW)]
            for k in range_constexpr(TOPK):
                sh_p = fx.Int32(1 << (PB * (k % PPW)))
                for c in range_constexpr(NCH):
                    h_p = id_c[c][0] == ids[k]
                    for jj in range_constexpr(1, TOPK):
                        h_p = h_p | (id_c[c][jj] == ids[k])
                    h_p = h_p & tv_c[c] & oks[k]
                    pk_p[k // PPW] = pk_p[k // PPW] + h_p.select(sh_p, fx.Int32(0))
            for o in range_constexpr(6):
                for w_ in range_constexpr(NPW):
                    pk_p[w_] = pk_p[w_] + pk_p[w_].shuffle_xor(
                        fx.Int32(1 << o), fx.Int32(64)
                    )
            okt = fx.Int32(0) != fx.Int32(0)
            idt = fx.Int32(0)
            post = fx.Int32(0)
            wk_f = fx.Int32(0)
            for k in range_constexpr(TOPK):
                pk_k = (pk_p[k // PPW] >> fx.Int32(PB * (k % PPW))) & fx.Int32(
                    (1 << PB) - 1
                )
                okt = (tid == fx.Int32(k)).select(oks[k], okt)
                idt = (tid == fx.Int32(k)).select(ids[k], idt)
                post = (tid == fx.Int32(k)).select(pk_k, post)
                wk_f = (tid == fx.Int32(k)).select(tws_f[k], wk_f)
            sink([wk_f])
            segi = ((par * NL + (idt & fx.Int32(NL - 1))) * W + rank) * MAXT + post
            pde = peer(L, okt.select(idt >> fx.Int32(LNL), fx.Int32(0)))
            if okt:
                gst(pde + HEAP_OFF["ewt"] + fx.Int64(segi) * 4, wk_f)
            slot = (par * W + rank) * MAXT + t
            for d in range_constexpr(W):
                dd = (fx.Int32(d) + rank + t) & fx.Int32(W - 1)
                if (((mask >> dd) & fx.Int32(1)) != fx.Int32(0)) & hon:
                    pdx = peer(L, dd)
                    gst(
                        pdx
                        + HEAP_OFF["recv_x"]
                        + fx.Int64(slot) * H
                        + fx.Int64(tid) * 16,
                        qv,
                        fx.Int32,
                        4,
                    )
                    if (tid & fx.Int32(7)) == fx.Int32(0):
                        gst(
                            pdx
                            + HEAP_OFF["recv_s"]
                            + (fx.Int64(slot) * 32 + fx.Int64(tid >> fx.Int32(3))) * 4,
                            scale,
                            fx.Float32,
                        )
            rel_xcd()
            fx.barrier()
            if okt:
                st64_sys(
                    pde + HEAP_OFF["ent"] + fx.Int64(segi) * 8,
                    tag64((t << fx.Int32(4)) | tid, tgt),
                )

        # ---------------------------------------------------------------- front (token t = b + NBLK j)
        for j_t in range_constexpr(NTB):
            t = b + fx.Int32(NBLK * j_t)
            if t < M:
                front(t)

        # ---------------------------------------------------------------- expert block scales -> LDS (cached)
        def ld_sw1(e):
            for i_s in range_constexpr((NSW1 + 255) // 256):
                ii_s = tid + 256 * i_s
                if ii_s < fx.Int32(NSW1):
                    sst(
                        L + L_SW1 + ii_s * 4, gld(a_w1s + fx.Int64(e * NSW1 + ii_s) * 4)
                    )

        def ld_sw2(e):
            for i_s in range_constexpr((NSW2 + 255) // 256):
                ii_s = tid + 256 * i_s
                if ii_s < fx.Int32(NSW2):
                    m12_s = ii_s - (ii_s // fx.Int32(NKB2)) * fx.Int32(NKB2)
                    cw_s = gld(a_w2s + fx.Int64(e * NSW2 + ii_s) * 4, fx.Float32)
                    pw_s = gld(
                        a_w2s
                        + fx.Int64(
                            e * NSW2
                            + (m12_s == fx.Int32(0)).select(ii_s, ii_s - fx.Int32(1))
                        )
                        * 4,
                        fx.Float32,
                    )
                    sst(L + L_SW2 + ii_s * 4, cw_s, fx.Float32)
                    sst(
                        L + L_SW2R + ii_s * 4,
                        (m12_s == fx.Int32(0)).select(f32(1.0), pw_s / cw_s),
                        fx.Float32,
                    )

        # ---------------------------------------------------------------- plan from the 8 x NL count matrix
        def rfl(v):
            return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v)))

        if tid < fx.Int32(WH * NL):
            e_p = tid >> fx.Int32(LWH)
            rp_p = tid & fx.Int32(WH - 1)
            ca_p = my + HEAP_OFF["cntw"] + fx.Int64((par * W + rp_p * 2) * NL + e_p) * 8
            cb_p = ca_p + fx.Int64(NL * 8)
            cv_p = ld64_sys(ca_p)
            while (fx.Int32(cv_p) - tgt) < fx.Int32(0):
                rocdl.s_sleep(1)
                cv_p = ld64_sys(ca_p)
            dv_p = ld64_sys(cb_p)
            while (fx.Int32(dv_p) - tgt) < fx.Int32(0):
                rocdl.s_sleep(1)
                dv_p = ld64_sys(cb_p)
            sst(
                L + P_CNT + tid * 4,
                (fx.Int32(cv_p >> fx.Int64(32)) & fx.Int32(0xFFFF))
                | ((fx.Int32(dv_p >> fx.Int64(32)) & fx.Int32(0xFFFF)) << fx.Int32(16)),
            )
        fx.barrier()

        def tiles(r, sh):
            """row tiles of an expert with r rows at tile rows 2^sh (sh 7 / 6 / 5): ceil(r / 2^sh) when that gives at
            least two full tiles, else ceil(r / 128) (smaller tiles of a small expert only re-read its weights)
            """
            big = r >= (fx.Int32(2) << sh)
            return big.select(
                (r + (fx.Int32(1) << sh) - fx.Int32(1)) >> sh,
                (r + fx.Int32(127)) >> fx.Int32(7),
            )

        if wave == fx.Int32(0):
            # lane owns experts NLC lane .. NLC lane + NLC - 1: rows R, tiles ceil(R / tile rows), tile prefix
            rs_s = []
            t7 = fx.Int32(0)
            t6 = fx.Int32(0)
            for j_c in range_constexpr(NLC):
                e_s = lane * fx.Int32(NLC) + fx.Int32(j_c)
                okl = e_s < fx.Int32(NL)
                r_s = fx.Int32(0)
                for j_s in range_constexpr(WH):
                    wd_s = sld(
                        L + P_CNT + (okl.select(e_s, fx.Int32(0)) * WH + j_s) * 4
                    )
                    r_s = r_s + (wd_s & fx.Int32(0xFFFF)) + (wd_s >> fx.Int32(16))
                r_s = okl.select(r_s, fx.Int32(0))
                rs_s.append(r_s)
                t7 = t7 + ((r_s + fx.Int32(127)) >> fx.Int32(7))
                t6 = t6 + tiles(r_s, fx.Int32(6))
            for o_s in range_constexpr(6):
                t7 = t7 + t7.shuffle_xor(fx.Int32(1 << o_s), fx.Int32(64))
                t6 = t6 + t6.shuffle_xor(fx.Int32(1 << o_s), fx.Int32(64))
            # tile rows 128; 64 / 32 when the 128 / 64-row tiles give fewer GEMM1 units than blocks (few hot experts)
            sh_s = (t7 * fx.Int32(NC1) >= fx.Int32(NBLK)).select(
                fx.Int32(7),
                (t6 * fx.Int32(NC1) >= fx.Int32(NBLK)).select(fx.Int32(6), fx.Int32(5)),
            )
            nts_s = []
            tot_s = fx.Int32(0)
            for j_c in range_constexpr(NLC):
                nt_s = tiles(rs_s[j_c], sh_s)
                nts_s.append(nt_s)
                tot_s = tot_s + nt_s
            pre_s = fx.Int32(0)
            for o_s in range_constexpr(6):
                ot_s = tot_s.shuffle_xor(fx.Int32(1 << o_s), fx.Int32(64))
                up_s = (lane & fx.Int32(1 << o_s)) != fx.Int32(0)
                pre_s = up_s.select(pre_s + ot_s, pre_s)
                tot_s = tot_s + ot_s
            for j_c in range_constexpr(NLC):
                sst(
                    L + P_TR + (lane * fx.Int32(NLC) + fx.Int32(j_c)) * 4,
                    pre_s | (rs_s[j_c] << fx.Int32(16)),
                )
                pre_s = pre_s + nts_s[j_c]
            if lane == fx.Int32(0):
                sst(L + P_TR + NL * 4, tot_s)
        fx.barrier()

        lst = a_list + fx.Int64(b * RPE) * 4
        lwb = a_lw + fx.Int64(b * RPE) * 4
        c4 = tid & fx.Int32(3)
        rq4 = tid >> fx.Int32(2)
        c8 = tid & fx.Int32(7)
        rq8 = tid >> fx.Int32(3)
        lba = l16 * STG_LD + q4 * 16

        class _TP:
            def __getitem__(self, i):
                return rfl(sld(L + P_TR + 4 * i)) & fx.Int32(0xFFFF)

        tp = _TP()
        NT = tp[NL]
        U1 = NT * fx.Int32(NC1)
        UT = U1 + NT * fx.Int32(NC2)
        q1 = (
            (U1 < fx.Int32(NBLK)).select(U1, fx.Int32(NBLK)) + fx.Int32(7)
        ) >> fx.Int32(3)
        q1 = (q1 < fx.Int32(1)).select(fx.Int32(1), q1)
        a_tk = a_sync + fx.Int64(S_TK + par * 32) * 4
        # static first units cover [0, min(8 q1, U1)); tickets continue from there (when U1 < 8 q1 the GEMM2 units
        # right after U1 must still be claimed by tickets)
        tkb = (q1 * fx.Int32(8) < U1).select(q1 * fx.Int32(8), U1)

        def cnt_of(e, r):
            wd = rfl(sld(L + P_CNT + (e * WH + r // 2) * 4))
            return (wd >> fx.Int32(16 * (r % 2))) & fx.Int32(0xFFFF)

        def build_list(e, pb, nrow):
            """rows [pb, pb + nrow) of expert e's list (source rank, token order = deterministic) -> lst / lwb"""
            cn = [cnt_of(e, r) for r in range(W)]
            offs = [fx.Int32(0)]
            for r in range_constexpr(W):
                offs.append(offs[r] + cn[r])
            if tid < nrow:
                i_l = pb + tid
                s_l = fx.Int32(0)
                for r in range_constexpr(1, W):
                    s_l = s_l + (i_l >= offs[r]).select(fx.Int32(1), fx.Int32(0))
                ofs_l = fx.Int32(0)
                for r in range_constexpr(1, W):
                    ofs_l = (s_l == fx.Int32(r)).select(offs[r], ofs_l)
                sg_l = ((par * NL + e) * W + s_l) * MAXT + (i_l - ofs_l)
                ea_l = my + HEAP_OFF["ent"] + fx.Int64(sg_l) * 8
                ev_l = ld64_sys(ea_l)
                while (fx.Int32(ev_l) - tgt) < fx.Int32(0):
                    rocdl.s_sleep(1)
                    ev_l = ld64_sys(ea_l)
                acq_xcd()
                cd_l = fx.Int32(ev_l >> fx.Int64(32))
                gst(lst + fx.Int64(i_l) * 4, (s_l << fx.Int32(16)) | cd_l)
                gst(
                    lwb + fx.Int64(i_l) * 4,
                    ld_sys(my + HEAP_OFF["ewt"] + fx.Int64(sg_l) * 4),
                )
            rel_xcd()
            fx.barrier()
            acq_xcd()

        def g1_unit(e, s, pb, nrow, ti):
            w1_base = a_w1 + fx.Int64(e * NC1 + s) * W1C
            vw1 = (wave * 4 * 64 + lane) * 16
            rw1 = mkrs(w1_base)
            pw1v = [
                bld(rw1, vw1, 4, PWA, d_ * 16384 + i * 1024)
                for d_ in range(D1)
                for i in range(4)
            ]
            if rfl(sld(L + L_HDR + 20)) != e:
                ld_sw1(e)
            build_list(e, pb, nrow)
            if tid == fx.Int32(0):
                sst(L + L_HDR + 20, e)
            rrx = mkrs(
                my + HEAP_OFF["recv_x"] + fx.Int64(par * W * MAXT) * H, W * MAXT * H
            )
            rrs = mkrs(
                my + HEAP_OFF["recv_s"] + fx.Int64(par * W * MAXT * 32) * 4,
                W * MAXT * 128,
            )
            fq = s * 64 + wave * 16 + q4 * 4
            rb0 = fq >> fx.Int32(7)
            rb1 = rb0 + fx.Int32(NKB2)
            pq0 = aperm(fq)
            lbx = l16 * STG_LD + q4 * 32

            def g1_kb(acc, wsl_d, sb, kb, NG, GC):
                sws = [
                    sld(L + L_SW1 + (rb * K1 + kb) * 4, fx.Float32) for rb in (rb0, rb1)
                ]
                wa = []
                for t in range_constexpr(2):
                    w0 = wsl_d[2 * t].bitcast(fx.Int64)
                    w1_ = wsl_d[2 * t + 1].bitcast(fx.Int64)
                    wa.append([w0[0], w0[1], w1_[0], w1_[1]])
                out = list(acc)
                for g0 in range_constexpr(0, NG, GC):
                    GCc = min(GC, NG - g0)
                    bb = []
                    scx = []
                    for gi in range_constexpr(GCc):
                        ra = sb + lbx + (g0 + gi) * 16 * STG_LD
                        b0 = Vec(sld(ra, fx.Int32, 4)).bitcast(fx.Int64)
                        b1 = Vec(sld(ra + 16, fx.Int32, 4)).bitcast(fx.Int64)
                        bb.append([b0[0], b0[1], b1[0], b1[1]])
                        scx.append(
                            sld(
                                L + L_SXS + (((g0 + gi) * 16 + l16) * SXS_LD + kb) * 4,
                                fx.Float32,
                            )
                        )
                    tmp = [[zero4() for _ in range(GCc)] for _ in range(2)]
                    for m in range_constexpr(4):
                        for gi in range_constexpr(GCc):
                            for t in range_constexpr(2):
                                tmp[t][gi] = mfma(wa[t][m], bb[gi][m], tmp[t][gi])
                    for gi in range_constexpr(GCc):
                        for t in range_constexpr(2):
                            out[t * NG + g0 + gi] = out[t * NG + g0 + gi] + tmp[t][
                                gi
                            ] * (scx[gi] * sws[t])
                return out

            def g1_epi(acc, NG):
                ev = []
                for g in range_constexpr(NG):
                    gt = acc[g]
                    up = acc[NG + g]
                    a0 = []
                    mx = f32(0.0)
                    for r in range_constexpr(4):
                        v0 = silu(gt[r]) * up[r]
                        a0.append(v0)
                        mx = mx.maximumf(v0.maximumf(f32(0.0) - v0))
                    mx = mx.maximumf(mx.shuffle_xor(fx.Int32(16), fx.Int32(64)))
                    mx = mx.maximumf(mx.shuffle_xor(fx.Int32(32), fx.Int32(64)))
                    sst(L + L_WAM + (wave * 128 + g * 16 + l16) * 4, mx, fx.Float32)
                    ev.append(a0)
                fx.barrier()
                for g in range_constexpr(NG):
                    lr = g * 16 + l16
                    mxr = sld(L + L_WAM + lr * 4, fx.Float32)
                    for w_ in range_constexpr(1, 4):
                        mxr = mxr.maximumf(
                            sld(L + L_WAM + (w_ * 128 + lr) * 4, fx.Float32)
                        )
                    # rows below ACT_MIN quantize to 0 with scale 1: keeps the GEMM2 act-scale ratios bounded (no fp32 overflow)
                    pos = mxr > f32(ACT_MIN)
                    inv = pos.select(f32(240.0) / mxr, f32(0.0))
                    a0 = ev[g]
                    arow = a_act + fx.Int64(e * RPE + pb + lr) * INTER
                    av0 = pack4_fp8(a0[0] * inv, a0[1] * inv, a0[2] * inv, a0[3] * inv)
                    asc = pos.select(mxr * f32(1.0 / 240.0), f32(1.0)).bitcast(fx.Int32)
                    if lr < nrow:  # rows past the tile belong to the next tile / expert
                        st_agt(arow + pq0, av0)
                        if (wave == fx.Int32(0)) & (q4 == fx.Int32(0)):
                            st_agt(
                                a_acts
                                + (fx.Int64(e * RPE + pb + lr) * AST + fx.Int64(s)) * 4,
                                asc,
                            )

            def g1_ldx(vxi, NLI, kbv):
                return [bld(rrx, vxi[i], 4, 0, kbv * 128) for i in range(NLI)]

            def g1_ldw(kbv):
                return [bld(rw1, vw1, 4, PWA, kbv * 16384 + i * 1024) for i in range(4)]

            def g1_sxs(scv):
                for i in range_constexpr(4):
                    for u in range_constexpr(4):
                        sst(
                            L + L_SXS + ((32 * i + rq8) * SXS_LD + c8 * 4 + u) * 4,
                            scv[i][u],
                        )

            def g1_pass(NG, vxi, xlo, scv):
                NLI = (NG * 16 + 31) // 32
                GC = min(NG, 4)
                NA = 2 * NG
                SL = NLI + 4

                def g1_steps(acc, xsl, wsl, kbp):
                    for d_ in range_constexpr(D1):
                        kb = kbp + fx.Int32(d_)
                        kn = kb + fx.Int32(D1)
                        sb = L + L_STG + (d_ & 1) * STG_SZ
                        for i in range_constexpr(NLI):
                            sst(sb + xlo[i], xsl[d_][i], fx.Int32, 4)
                        rocdl.sched_barrier(0)
                        xsl[d_] = g1_ldx(vxi, NLI, kn)
                        rocdl.sched_barrier(0)
                        fx.barrier()
                        acc = g1_kb(acc, wsl[d_], sb, kb, NG, GC)
                        rocdl.sched_barrier(0)
                        wsl[d_] = g1_ldw(kn)
                    return acc

                xsl = []
                for d_ in range_constexpr(D1):
                    rocdl.sched_barrier(0)
                    xsl.append(g1_ldx(vxi, NLI, fx.Int32(d_)))
                rocdl.sched_barrier(0)
                g1_sxs(scv)
                wsl = [pw1v[4 * d_ : 4 * d_ + 4] for d_ in range(D1)]
                acc = g1_steps([zero4() for _ in range(NA)], xsl, wsl, fx.Int32(0))
                init = list(acc)
                for d_ in range_constexpr(D1):
                    init += xsl[d_] + wsl[d_]
                for kbp_i, state in range(D1, K1 - D1, D1, init=init):
                    kbp = fx.Int32(kbp_i)
                    acc = [Vec(a) for a in state[:NA]]
                    xsl = [
                        [Vec(a) for a in state[NA + d_ * SL : NA + d_ * SL + NLI]]
                        for d_ in range(D1)
                    ]
                    wsl = [
                        [Vec(a) for a in state[NA + d_ * SL + NLI : NA + (d_ + 1) * SL]]
                        for d_ in range(D1)
                    ]
                    acc = g1_steps(acc, xsl, wsl, kbp)
                    nst = list(acc)
                    for d_ in range_constexpr(D1):
                        nst += xsl[d_] + wsl[d_]
                    state = yield nst
                acc = [Vec(a) for a in state[:NA]]
                xsl = [
                    [Vec(a) for a in state[NA + d_ * SL : NA + d_ * SL + NLI]]
                    for d_ in range(D1)
                ]
                wsl = [
                    [Vec(a) for a in state[NA + d_ * SL + NLI : NA + (d_ + 1) * SL]]
                    for d_ in range(D1)
                ]
                for d_ in range_constexpr(D1):
                    kb = fx.Int32(K1 - D1 + d_)
                    sb = L + L_STG + (d_ & 1) * STG_SZ
                    for i in range_constexpr(NLI):
                        sst(sb + xlo[i], xsl[d_][i], fx.Int32, 4)
                    rocdl.sched_barrier(0)
                    fx.barrier()
                    acc = g1_kb(acc, wsl[d_], sb, kb, NG, GC)
                    rocdl.sched_barrier(0)
                g1_epi(acc, NG)

            vxi = []
            xlo = []
            scv = []
            for i_1 in range_constexpr(4):
                ri_1 = rq8 + 32 * i_1
                ok_1 = ri_1 < nrow
                cd_1 = gld(lst + fx.Int64(ok_1.select(pb + ri_1, pb)) * 4)
                sl_1 = (cd_1 >> fx.Int32(16)) * MAXT + (
                    (cd_1 >> fx.Int32(4)) & fx.Int32(TOKM)
                )
                vxi.append(ok_1.select(sl_1 * H + c8 * 16, fx.Int32(W * MAXT * H)))
                xlo.append(ri_1 * STG_LD + c8 * 16)
                scv.append(
                    bld(
                        rrs, ok_1.select(sl_1 * 128 + c8 * 16, fx.Int32(W * MAXT * 128))
                    )
                )
            ng_1 = (nrow + fx.Int32(15)) >> fx.Int32(4)

            def chain1(k):
                if k == len(NGS) - 1:
                    g1_pass(NGS[k], vxi, xlo, scv)
                else:
                    if ng_1 <= fx.Int32(NGS[k]):
                        g1_pass(NGS[k], vxi, xlo, scv)
                    else:
                        chain1(k + 1)

            chain1(0)
            rel_xcd()
            fx.barrier()
            if tid == fx.Int32(0):
                add_agt(a_sync + fx.Int64(S_RDY + (par * MT + ti) * 32) * 4, 1)

        def g2_unit(e, s, pb, nrow, ti):
            if rfl(sld(L + L_HDR + 24)) != e:
                ld_sw2(e)
            nblk = (s * 256 + wave * 64) >> fx.Int32(7)
            rw2 = mkrs(a_w2 + fx.Int64(e * NC2 + s) * W2C)
            vw2 = (wave * 4 * 64 + lane) * 16
            pw2v = [
                bld(rw2, vw2, 4, PWA, d_ * 16384 + i * 1024)
                for d_ in range(D2)
                for i in range(4)
            ]
            build_list(e, pb, nrow)
            a_rdy = a_sync + fx.Int64(S_RDY + (par * MT + ti) * 32) * 4
            if tid == fx.Int32(0):
                sst(L + L_HDR + 12, ld_agt(a_rdy))
            fx.barrier()
            if tid == fx.Int32(0):
                sst(L + L_HDR + 24, e)
            if sld(L + L_HDR + 12) != fx.Int32(NC1):
                for i_t in range_constexpr((W2C - D2 * 16384) // (256 * 128)):
                    snk_t = [bld(rw2, tid * 128, 1, VOL, D2 * 16384 + i_t * 256 * 128)]
                    sink(snk_t)
            if tid == fx.Int32(0):
                spin_agt(a_rdy, fx.Int32(NC1))
            fx.barrier()
            acq_xcd()
            ract = mkrs(a_act + fx.Int64(e * RPE) * INTER)
            esc = sld(L + L_SW2 + (nblk * NKB2 + (NKB2 - 1)) * 4, fx.Float32)

            def g2_pass(NG):
                NLA = (NG * 16 + 63) // 64
                vai = [(pb + rq4 + 64 * i) * INTER + c4 * 16 for i in range(NLA)]
                alo = [(rq4 + 64 * i) * STG_LD + c4 * 16 for i in range(NLA)]

                def lda(ksv):
                    return [bld(ract, vai[i], 4, SC1, ksv * 64) for i in range(NLA)]

                def ldw2(ksv):
                    return [
                        bld(rw2, vw2, 4, PWA, ksv * 16384 + i * 1024) for i in range(4)
                    ]

                NA = 4 * NG
                SL = NLA + 4
                init = [zero4() for _ in range(NA)]
                for d_ in range_constexpr(D2):
                    rocdl.sched_barrier(0)
                    init += lda(fx.Int32(d_)) + pw2v[4 * d_ : 4 * d_ + 4]
                rocdl.sched_barrier(0)

                def g2_grp(acc, asl, wsl, n4, last):
                    for ph in range_constexpr(GS):
                        d_ = ph % D2
                        ks = n4 * GS + fx.Int32(ph)
                        kn = ks + fx.Int32(D2)
                        ld = not (last and ph + D2 >= GS)
                        sb = L + L_STG + (ph & 1) * STG_SZ
                        for i in range_constexpr(NLA):
                            sst(sb + alo[i], asl[d_][i], fx.Int32, 4)
                        rocdl.sched_barrier(0)
                        asl[d_] = pick(ld, lambda: lda(kn), asl[d_])
                        rocdl.sched_barrier(0)
                        fx.barrier()
                        bq = [
                            Vec(sld(sb + lba + g * 16 * STG_LD, fx.Int32, 4)).bitcast(
                                fx.Int64
                            )
                            for g in range(NG)
                        ]
                        wv = [wsl[d_][t].bitcast(fx.Int64) for t in range(4)]
                        for hh in range_constexpr(2):
                            cp = 2 * ph + hh
                            acc = g2_rescale(acc, NG, cp, nblk, n4, L, l16, NKB2, SAS)
                            for g in range_constexpr(NG):
                                for t in range_constexpr(4):
                                    acc[t * NG + g] = mfma(
                                        wv[t][hh], bq[g][hh], acc[t * NG + g]
                                    )
                        rocdl.sched_barrier(0)
                        wsl[d_] = pick(ld, lambda: ldw2(kn), wsl[d_])
                    return acc

                for n4_i, state in range(0, NG4 - 1, 1, init=init):
                    n4 = fx.Int32(n4_i)
                    acc = [Vec(a) for a in state[:NA]]
                    asl = [
                        [Vec(a) for a in state[NA + d_ * SL : NA + d_ * SL + NLA]]
                        for d_ in range(D2)
                    ]
                    wsl = [
                        [Vec(a) for a in state[NA + d_ * SL + NLA : NA + (d_ + 1) * SL]]
                        for d_ in range(D2)
                    ]
                    acc = g2_grp(acc, asl, wsl, n4, False)
                    nst = list(acc)
                    for d_ in range_constexpr(D2):
                        nst += asl[d_] + wsl[d_]
                    state = yield nst
                acc = [Vec(a) for a in state[:NA]]
                asl = [
                    [Vec(a) for a in state[NA + d_ * SL : NA + d_ * SL + NLA]]
                    for d_ in range(D2)
                ]
                wsl = [
                    [Vec(a) for a in state[NA + d_ * SL + NLA : NA + (d_ + 1) * SL]]
                    for d_ in range(D2)
                ]
                acc = g2_grp(acc, asl, wsl, fx.Int32(NG4 - 1), True)
                fx.barrier()
                for gh in range_constexpr(0, NG, 4):
                    for gg in range_constexpr(min(4, NG - gh)):
                        g = gh + gg
                        wt = (
                            sld(L + L_SCAN + 512 + (g * 16 + l16) * 4, fx.Float32) * esc
                        )
                        for t in range_constexpr(4):
                            v = acc[t * NG + g]
                            sst(
                                L
                                + L_STG
                                + (gg * 16 + l16) * OROW
                                + (wave * 64 + t * 16 + q4 * 4) * 2,
                                Vec.from_elements(
                                    [
                                        pack_bf2(v[0] * wt, v[1] * wt),
                                        pack_bf2(v[2] * wt, v[3] * wt),
                                    ],
                                    dtype=fx.Int32,
                                ),
                                fx.Int32,
                                2,
                            )
                    fx.barrier()
                    rem_e = nrow - fx.Int32(gh * 16)
                    nr = (rem_e < fx.Int32(64)).select(rem_e, fx.Int32(64))
                    rot = (s * nr) >> fx.Int32(4)
                    for ie in range(tid, nr * 16, fx.Int32(256)):
                        r0 = (ie >> fx.Int32(4)) + rot
                        rr = (r0 >= nr).select(r0 - nr, r0)
                        cc = ie & fx.Int32(15)
                        ob = L + L_STG + rr * OROW + cc * 32
                        p0 = Vec(sld(ob, fx.Int32, 4))
                        p1 = Vec(sld(ob + 16, fx.Int32, 4))
                        pw = [p0[i] for i in range(4)] + [p1[i] for i in range(4)]
                        fl = []
                        for i in range_constexpr(8):
                            fl.append(bf_lo(pw[i]))
                            fl.append(bf_hi(pw[i]))
                        am = f32(0.0)
                        for i in range_constexpr(16):
                            am = am.maximumf(fl[i].maximumf(f32(0.0) - fl[i]))
                        inv = (am > f32(0.0)).select(f32(127.0) / am, f32(0.0))
                        qw = []
                        for u in range_constexpr(4):
                            wd = fx.Int32(0)
                            for vv in range_constexpr(4):
                                wd = wd | (
                                    rint_i8(fl[4 * u + vv] * inv) << fx.Int32(8 * vv)
                                )
                            qw.append(wd)
                        dst = sld(L + L_WAM + (gh * 16 + rr) * 8, fx.Int64, None, 8)
                        gst(
                            dst + fx.Int64(s * 256 + cc * 16),
                            Vec.from_elements(qw, dtype=fx.Int32),
                            fx.Int32,
                            4,
                        )
                        gst(
                            dst + fx.Int64(H + (s * 16 + cc) * 4),
                            am * f32(1.0 / 127.0),
                            fx.Float32,
                        )
                    fx.barrier()

            if tid < fx.Int32(128):
                ok_2 = tid < nrow
                rw_2 = ok_2.select(pb + tid, pb)
                ras_2 = mkrs(a_acts)
                sv_2 = []
                for u_2 in range_constexpr((NC1 + 3) // 4):
                    vv_2 = bld(ras_2, (e * RPE + rw_2) * (AST * 4) + 16 * u_2, 4, SC1)
                    sv_2 += [fx.Int32(vv_2[i]).bitcast(fx.Float32) for i in range(4)]
                sa_2 = L + L_SXS + tid * (SAS * 4)
                sst(sa_2, f32(1.0), fx.Float32)
                for i_2 in range_constexpr(1, NC1):
                    sst(
                        sa_2 + 4 * i_2,
                        ok_2.select(sv_2[i_2 - 1] / sv_2[i_2], f32(1.0)),
                        fx.Float32,
                    )
                cd_2 = gld(lst + fx.Int64(rw_2) * 4)
                sst(
                    L + L_SCAN + 512 + tid * 4,
                    gld(lwb + fx.Int64(rw_2) * 4, fx.Float32) * sv_2[NC1 - 1],
                    fx.Float32,
                )
                pd_2 = peer(L, cd_2 >> fx.Int32(16))
                dst_2 = (
                    pd_2
                    + HEAP_OFF["comb"]
                    + fx.Int64(
                        (par * MAXT + ((cd_2 >> fx.Int32(4)) & fx.Int32(TOKM))) * TOPK
                        + (cd_2 & fx.Int32(15))
                    )
                    * CS
                )
                sst(L + L_WAM + tid * 8, dst_2, fx.Int64, None, 8)
            ng_2 = (nrow + fx.Int32(15)) >> fx.Int32(4)

            def chain2(k):
                if k == len(NGS) - 1:
                    g2_pass(NGS[k])
                else:
                    if ng_2 <= fx.Int32(NGS[k]):
                        g2_pass(NGS[k])
                    else:
                        chain2(k + 1)

            chain2(0)
            rel_xcd()
            fx.barrier()
            if tid == fx.Int32(0):
                old_2 = add_agt(a_sync + fx.Int64(S_DONE + (par * MT + ti) * 32) * 4, 1)
                sst(
                    L + L_HDR + 8,
                    (old_2 + fx.Int32(1) == fx.Int32(NC2)).select(
                        fx.Int32(1), fx.Int32(0)
                    ),
                )
            fx.barrier()
            if sld(L + L_HDR + 8) != fx.Int32(0):
                if tid < nrow:
                    cd_3 = gld(lst + fx.Int64(pb + tid) * 4)
                    pd_3 = peer(L, cd_3 >> fx.Int32(16))
                    st_sys(
                        pd_3
                        + HEAP_OFF["cflag"]
                        + fx.Int64(
                            ((cd_3 >> fx.Int32(4)) & fx.Int32(TOKM)) * TOPK
                            + (cd_3 & fx.Int32(15))
                        )
                        * 4,
                        tgt,
                    )

        def decode(u):
            """unit u -> (expert, slice, first row, rows, tile) from the LDS plan"""
            g1u = u < U1
            v = g1u.select(u, u - U1)
            ncx = g1u.select(fx.Int32(NC1), fx.Int32(NC2))
            cnt = fx.Int32(0)
            for c_d in range_constexpr(NLC):
                ie = lane + fx.Int32(64 * c_d)
                lv = (ie >= fx.Int32(1)) & (ie < fx.Int32(NL))
                tpl = sld(L + P_TR + lv.select(ie, fx.Int32(0)) * 4) & fx.Int32(0xFFFF)
                cnt = cnt + (lv & ((tpl * ncx) <= v)).select(fx.Int32(1), fx.Int32(0))
            for o in range_constexpr(6):
                cnt = cnt + cnt.shuffle_xor(fx.Int32(1 << o), fx.Int32(64))
            e = rfl(cnt)
            tre = rfl(sld(L + P_TR + e * 4))
            tpe = tre & fx.Int32(0xFFFF)
            tpn = rfl(sld(L + P_TR + 4 + e * 4)) & fx.Int32(0xFFFF)
            te = tpn - tpe
            te = (te < fx.Int32(1)).select(fx.Int32(1), te)
            r = v - tpe * ncx
            s = r // te
            t = r - s * te
            ti = tpe + t
            re_ = tre >> fx.Int32(16)
            trow = ((re_ + te - fx.Int32(1)) // te + fx.Int32(15)) & fx.Int32(-16)
            pb = t * trow
            rem = re_ - pb
            nrow = (rem < trow).select(rem, trow)
            return [e, s, pb, nrow, ti]

        if tid == fx.Int32(0):
            jb = b >> fx.Int32(3)
            u0 = (b & fx.Int32(7)) * q1 + jb
            if (jb < q1) & (u0 < U1):
                sst(L + P_CL, u0)
            else:
                sst(L + P_CL, add_agt(a_tk, 1) + tkb)
        fx.barrier()
        u_c = rfl(sld(L + P_CL))
        d_c = decode(u_c)
        e_c = d_c[0]
        s_c = d_c[1]
        pb_c = d_c[2]
        nrow_c = d_c[3]
        ti_c = d_c[4]
        while u_c < UT:
            g1u = u_c < U1
            if nrow_c > fx.Int32(0):
                if g1u:
                    g1_unit(e_c, s_c, pb_c, nrow_c, ti_c)
                else:
                    g2_unit(e_c, s_c, pb_c, nrow_c, ti_c)
            fx.barrier()
            if tid == fx.Int32(0):
                sst(L + P_CL, add_agt(a_tk, 1) + tkb)
            fx.barrier()
            u_c = rfl(sld(L + P_CL))
            d_n = decode(u_c)
            e_c = d_n[0]
            s_c = d_n[1]
            pb_c = d_n[2]
            nrow_c = d_n[3]
            ti_c = d_n[4]

        # ---------------------------------------------------------------- combine (int8 slots, k order)
        def combine(t):
            """token t: wait for its valid (token, k) slots, sum them in k order -> bf16 out"""
            idt_4 = [gld(a_ids + fx.Int64(t * TOPK + k_4) * 4) for k_4 in range(TOPK)]
            okt_4 = slot_ok(idt_4, TOPK, E)
            if tid < fx.Int32(TOPK):
                okw = okt_4[0]
                for k_4 in range_constexpr(1, TOPK):
                    okw = (tid == fx.Int32(k_4)).select(okt_4[k_4], okw)
                if okw:
                    spin_sys(my + HEAP_OFF["cflag"] + fx.Int64(t * TOPK + tid) * 4, tgt)
            fx.barrier()
            acq_xcd()
            if tid < fx.Int32(HT):
                acc_4 = [f32(0.0) for _ in range(16)]
                cb_4 = my + HEAP_OFF["comb"] + fx.Int64((par * MAXT + t) * TOPK) * CS
                qv_4 = []
                qs_4 = []
                for k_4 in range_constexpr(TOPK):
                    okk_4 = okt_4[k_4]
                    qv_4.append(
                        Vec(gld(cb_4 + k_4 * CS + fx.Int64(tid) * 16, fx.Int32, 4))
                    )
                    qs_4.append(
                        okk_4.select(
                            gld(cb_4 + k_4 * CS + H + fx.Int64(tid) * 4, fx.Float32),
                            f32(0.0),
                        )
                    )
                for k_4 in range_constexpr(TOPK):
                    for i_4 in range_constexpr(16):
                        acc_4[i_4] = (
                            acc_4[i_4]
                            + i8_to_f(qv_4[k_4][i_4 >> 2], i_4 & 3) * qs_4[k_4]
                        )
                o_4 = [pack_bf2(acc_4[2 * i_4], acc_4[2 * i_4 + 1]) for i_4 in range(8)]
                oa_4 = a_out + (fx.Int64(t) * H + fx.Int64(tid) * 16) * 2
                gst(oa_4, Vec.from_elements(o_4[:4], dtype=fx.Int32), fx.Int32, 4)
                gst(oa_4 + 16, Vec.from_elements(o_4[4:], dtype=fx.Int32), fx.Int32, 4)

        for j_t in range_constexpr(NTB):
            t = b + fx.Int32(NBLK * j_t)
            if j_t > 0:
                fx.barrier()
            if t < M:
                combine(t)

        fx.barrier()
        if tid == fx.Int32(0):
            gst(a_st + fx.Int64(b) * 4, tgt)

    @flyc.jit
    def mega_moe_launch35(
        a_x: fx.Int64,
        a_ids: fx.Int64,
        a_tw: fx.Int64,
        a_out: fx.Int64,
        a_w1: fx.Int64,
        a_w1s: fx.Int64,
        a_w2: fx.Int64,
        a_w2s: fx.Int64,
        M: fx.Int32,
        rank: fx.Int32,
        a_peers: fx.Int64,
        a_loc: fx.Int64,
        stream: fx.Stream,
    ):
        mega_moe_fly35(
            a_x, a_ids, a_tw, a_out, a_w1, a_w1s, a_w2, a_w2s, M, rank, a_peers, a_loc
        ).launch(grid=(NBLK, 1, 1), block=(256, 1, 1), stream=stream)

    mega_moe_launch35.compile_hints = {
        **mega_moe_launch35.compile_hints,
        "fastmath": "contract",
    }
    _BUILT[key] = mega_moe_launch35
    return mega_moe_launch35
