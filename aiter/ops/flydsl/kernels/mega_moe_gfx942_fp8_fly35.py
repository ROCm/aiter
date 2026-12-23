# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

# ruff: noqa: B023, SIM102 -- FlyDSL trace-time code: the lambdas handed to pick() run inside the same loop
# iteration (no late binding), and every `if` on a traced value lowers to its own scf.if (not foldable into `and`).
"""FlyDSL device code for the many-expert MoE family (Qwen3.5: 256 / 512 experts, 32 / 64 per rank, top-8 / top-10)
as ONE persistent kernel per rank (8 XCD x 38 blocks x 256 threads). Same phase structure and GEMM code as
mega_fly.py (front -> plan -> unit pool -> combine), generalised over NL (local experts), TK (top-k) and E:
  - counts: block BH counts its M x TK ids into E LDS counters, publishes [src][NL] count words to every rank;
  - front: token b quantises its row (1x128 fp8), pushes it to every owning rank, entry code (token << 4) | k;
  - plan: 8 x NL count matrix -> R[e], ceil(R / 128) tiles per expert, tile prefix (deterministic);
  - pool: GEMM1 units (expert, 96-feature gate/up slice, tile), GEMM2 units (expert, 256-output slice, tile);
    static first unit, dynamic tickets after; chain mode (GEMM1 unit u -> GEMM2 unit U1 + u on the same CTA)
    when NC1 == NC2 and every GEMM1 unit has its own CTA;
  - combine: [token][TK] int8 slots summed in k order.
INTER is padded on the host to IP (a multiple of 384) with zero weights / unit scales: the GEMM1 slicing (96) and
the GEMM2 k-loop (groups of 384) of mega_fly.py apply unchanged; padded features give act = 0. In pool mode (no
chain) GEMM1 slices made only of padding are not units (NC1U per tile).
Streaming: weight loads are nt (read once per call); <= 16-row tiles (one MFMA row group) keep the x tile (GEMM1,
two LDS halves) / the act tile (GEMM2) resident in LDS, so their k-loops have no per-step staging or barrier and a
deeper weight ring (D1G / D2L); at each k-loop end the CTA claims its next ticket and pulls the next unit's first
XPN x 32 KB of weights into L2 while the epilogue's stores drain (cross-unit pre-touch).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from . import mega_moe_gfx942_fp8 as mf
from .mega_moe_gfx942_fp8 import (
    ACT_MIN,
    D1,
    L_HDR,
    L_PLAN,
    L_SCAN,
    L_STG,
    L_SW1,
    L_SW2,
    L_SW2R,
    L_SXS,
    L_WAM,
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
    g2_rescale,
    gld,
    gst,
    i8_to_f,
    ld64_sys,
    ld_agt,
    ld_sys,
    mfma,
    mkrs,
    mkrs_n,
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
    spin_agt,
    spin_sys,
    sst,
    st64_sys,
    st_agt,
    st_sys,
    tag64,
    zero4,
)

NB = mf.NB
NBLK = 8 * NB
BH = NBLK - 1
MAXT = mf.MAXT
HMAX = 4096
IMAX = 1536
NLM = 64  # largest local expert count
TKM = 10  # largest top-k
MAXTILE = 8 * NLM  # <= 8 tiles of 128 rows per expert (<= 1024 rows)

_SIZES = {
    "recv_x": 2 * 8 * MAXT * HMAX,
    "recv_s": 2 * 8 * MAXT * 32 * 4,
    "ent": 2 * NLM * 8 * MAXT * 8,
    "ewt": 2 * NLM * 8 * MAXT * 4,
    "cntw": 2 * 8 * NLM * 8,
    "comb": 2 * MAXT * TKM * HMAX * 2,
    "cflag": MAXT * TKM * 4,
}
HEAP_OFF = {}
_t = 0
for _k, _v in _SIZES.items():
    HEAP_OFF[_k] = _t
    _t += (_v + 4095) // 4096 * 4096
HEAP_BYTES = _t

S_RDY = 0
S_DONE = 2 * MAXTILE * 32
S_TK = 4 * MAXTILE * 32
_LSIZES = {
    "act": NLM * 1024 * IMAX,
    "acts": NLM * 1024 * 16 * 4,
    "list": NBLK * 1024 * 4,
    "lw": NBLK * 1024 * 4,
    "sync": (S_TK + 64) * 4,
    "st": NBLK * 4,
}
LOC_OFF = {}
_t = 0
for _k, _v in _LSIZES.items():
    LOC_OFF[_k] = _t
    _t += (_v + 4095) // 4096 * 4096
LOC_BYTES = _t

# plan block (bytes from L_PLAN): packed counts [NL][2] ints (4 sources x 8 bit each), R[NL], tile prefix[NL + 1],
# claimed unit
P_CNT = 0
P_R = 512
P_TP = 768
P_U = 1040
LDS_BYTES = L_PLAN + 1056


@fx.struct
class Smem35:
    pool: fx.Array[fx.Int8, LDS_BYTES, 16]


# Qwen3.5 routed-expert geometries: (hidden, inter, experts, topk) -> padded inter
SUPPORTED = {
    (2048, 512, 256, 8): 768,
    (3072, 1024, 256, 8): 1152,
    (4096, 1024, 512, 10): 1152,
}
_BUILT = {}


def pick2(c, f, g):
    """python-static choice outside the kernel's AST rewrite: f() if c else g()."""
    return f() if c else g()


XPN = 2  # cross-unit pre-touch: 32 KB chunks of the next unit's weights
D1G = 4  # GEMM1 register ring depth (k-blocks) for single-group (<= 16 rows) tiles
D2L = 3  # GEMM2 register ring depth (k-steps of 64), divides 6


def padded_inter(H, INTER, E, TK):
    key = (H, INTER, E, TK)
    if key not in SUPPORTED:
        raise NotImplementedError(f"mega_fly35: unsupported geometry {key}")
    return SUPPORTED[key]


def build(H, INTER, E, TK):
    key = (H, INTER, E, TK)
    if key in _BUILT:
        return _BUILT[key]
    IP = padded_inter(H, INTER, E, TK)
    NL = E // 8
    LNL = NL.bit_length() - 1
    assert (1 << LNL) == NL and NL <= NLM and TK <= TKM
    IREAL = INTER
    INTER = IP
    K1 = H // 128
    NC1 = INTER // 96
    NC2 = H // 256
    NKB2 = INTER // 128
    NN6 = INTER // 384
    NSW1 = 2 * NKB2 * K1
    NSW2 = K1 * NKB2
    W1C = K1 * 24576
    W2C = (INTER // 64) * 16384
    HT = H // 16
    NS = NC1
    ST = False
    PWA = 2
    CH = 1 if NC1 == NC2 else 0
    NC1U = NC1 if CH else (IREAL + 95) // 96  # GEMM1 units per row tile
    NS = NC1U
    NPW = (TK + 3) // 4
    assert K1 % 4 == 0 and NN6 >= 2 and NC1 <= 16 and HT <= 256

    @flyc.kernel(
        name=f"mega_moe_fly35_{H}_{INTER}_{E}_{TK}",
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
            sst(L + L_HDR + 16, fx.Int32(0))
        if tid < fx.Int32(8):
            sst(
                L + mf.L_PEER + tid * 8,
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
            for j_z in range_constexpr(2 * MAXTILE // 256):
                i_z = tid + fx.Int32(256 * j_z)
                gst(
                    a_sync
                    + fx.Int64(
                        (i_z >> fx.Int32(9)) * S_DONE
                        + (opar * MAXTILE + (i_z & fx.Int32(MAXTILE - 1))) * 32
                    )
                    * 4,
                    fx.Int32(0),
                )
            if tid == fx.Int32(0):
                gst(a_sync + fx.Int64(S_TK + opar * 32) * 4, fx.Int32(0))
        # ---------------------------------------------------------------- per-expert row counts of this rank -> every rank
        if b == fx.Int32(BH):
            for j_h in range_constexpr(E // 256):
                sst(L + L_STG + (tid + fx.Int32(256 * j_h)) * 4, fx.Int32(0))
            fx.barrier()
            for u_h in range_constexpr((MAXT * TK + 255) // 256):
                i_h = tid + 256 * u_h
                if i_h < M * fx.Int32(TK):
                    id_h = gld(a_ids + fx.Int64(i_h) * 4)
                    t_h = i_h // fx.Int32(TK)
                    k_h = i_h - t_h * fx.Int32(TK)
                    nd_h = fx.Int32(0) == fx.Int32(
                        0
                    )  # not a repeat of an earlier slot's expert
                    for j_h in range_constexpr(TK - 1):
                        idj_h = gld(a_ids + fx.Int64(t_h * TK + j_h) * 4)
                        nd_h = nd_h & ((fx.Int32(j_h) >= k_h) | (idj_h != id_h))
                    if (id_h >= fx.Int32(0)) & (id_h < fx.Int32(E)) & nd_h:
                        fx.atomic_add(
                            mf.sp(L + L_STG + id_h * 4),
                            fx.Int32(1),
                            syncscope=fx.rocdl.SyncScope.Workgroup,
                        )
            fx.barrier()
            for j_h in range_constexpr(E // 256):
                e_h = tid + fx.Int32(256 * j_h)
                c_h = sld(L + L_STG + e_h * 4)
                pd_h = peer(L, e_h >> fx.Int32(LNL))
                st64_sys(
                    pd_h
                    + HEAP_OFF["cntw"]
                    + fx.Int64((par * 8 + rank) * NL + (e_h & fx.Int32(NL - 1))) * 8,
                    tag64(c_h, tgt),
                )
            fx.barrier()

        # ---------------------------------------------------------------- front
        if b < M:
            ids = [gld(a_ids + fx.Int64(b * TK + k) * 4) for k in range(TK)]
            tws_f = [gld(a_tw + fx.Int64(b * TK + k) * 4) for k in range(TK)]
            hon = tid < fx.Int32(HT)
            tx = hon.select(tid, fx.Int32(0))
            xa = a_x + (fx.Int64(b) * H + fx.Int64(tx) * 16) * 2
            r0 = Vec(gld(xa, fx.Int32, 4))
            r1 = Vec(gld(xa + 16, fx.Int32, 4))
            tva_p = lane < b
            tvb_p = (lane + fx.Int32(64)) < b
            taa_p = a_ids + fx.Int64(tva_p.select(lane, fx.Int32(0)) * TK) * 4
            tab_p = (
                a_ids
                + fx.Int64(tvb_p.select(lane + fx.Int32(64), fx.Int32(0)) * TK) * 4
            )
            ida_p = [gld(taa_p + 4 * jj) for jj in range(TK)]
            idb_p = [gld(tab_p + 4 * jj) for jj in range(TK)]
            oks = slot_ok(ids, TK, E)
            mask = fx.Int32(0)
            for k in range_constexpr(TK):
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
            for k in range_constexpr(TK):
                ha_p = ida_p[0] == ids[k]
                hb_p = idb_p[0] == ids[k]
                for jj in range_constexpr(1, TK):
                    ha_p = ha_p | (ida_p[jj] == ids[k])
                    hb_p = hb_p | (idb_p[jj] == ids[k])
                ha_p = ha_p & tva_p & oks[k]
                hb_p = hb_p & tvb_p & oks[k]
                sh_p = fx.Int32(1 << (8 * (k % 4)))
                pk_p[k // 4] = (
                    pk_p[k // 4]
                    + ha_p.select(sh_p, fx.Int32(0))
                    + hb_p.select(sh_p, fx.Int32(0))
                )
            for o in range_constexpr(6):
                for w_p in range_constexpr(NPW):
                    pk_p[w_p] = pk_p[w_p] + pk_p[w_p].shuffle_xor(
                        fx.Int32(1 << o), fx.Int32(64)
                    )
            okt = fx.Int32(0) != fx.Int32(0)
            idt = fx.Int32(0)
            post = fx.Int32(0)
            wk_f = fx.Int32(0)
            for k in range_constexpr(TK):
                pk_k = (pk_p[k // 4] >> fx.Int32(8 * (k % 4))) & fx.Int32(255)
                okt = (tid == fx.Int32(k)).select(oks[k], okt)
                idt = (tid == fx.Int32(k)).select(ids[k], idt)
                post = (tid == fx.Int32(k)).select(pk_k, post)
                wk_f = (tid == fx.Int32(k)).select(tws_f[k], wk_f)
            sink([wk_f])
            segi = ((par * NL + (idt & fx.Int32(NL - 1))) * 8 + rank) * MAXT + post
            pde = peer(L, okt.select(idt >> fx.Int32(LNL), fx.Int32(0)))
            if okt:
                gst(pde + HEAP_OFF["ewt"] + fx.Int64(segi) * 4, wk_f)
            slot = (par * 8 + rank) * MAXT + b
            for d in range_constexpr(8):
                dd = (fx.Int32(d) + rank + b) & fx.Int32(7)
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
                    tag64((b << fx.Int32(4)) | tid, tgt),
                )

        # ---------------------------------------------------------------- expert block scales -> LDS (cached per expert:
        # LDS words L_HDR + 20 / + 24 name the expert whose w1 / w2 scales are staged)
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

        def rfl(v):
            return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v)))

        lst = a_list + fx.Int64(b * 1024) * 4
        lwb = a_lw + fx.Int64(b * 1024) * 4

        # ---------------------------------------------------------------- work plan from the 8 x NL count matrix
        for j_p in range_constexpr((8 * NL + 255) // 256):
            i_p = tid + fx.Int32(256 * j_p)
            if i_p < fx.Int32(8 * NL):
                src_p = i_p >> fx.Int32(LNL)
                e_p = i_p & fx.Int32(NL - 1)
                ca_p = (
                    my + HEAP_OFF["cntw"] + fx.Int64((par * 8 + src_p) * NL + e_p) * 8
                )
                cv_p = ld64_sys(ca_p)
                while (fx.Int32(cv_p) - tgt) < fx.Int32(0):
                    rocdl.s_sleep(1)
                    cv_p = ld64_sys(ca_p)
                sst(
                    L + L_STG + (e_p * 8 + src_p) * 4,
                    fx.Int32(cv_p >> fx.Int64(32)) & fx.Int32(0xFFFF),
                )
        fx.barrier()
        if tid < fx.Int32(NL):
            cs_p = [sld(L + L_STG + (tid * 8 + r) * 4) for r in range(8)]
            r_p = cs_p[0]
            for r in range_constexpr(1, 8):
                r_p = r_p + cs_p[r]
            w0_p = (
                cs_p[0]
                | (cs_p[1] << fx.Int32(8))
                | (cs_p[2] << fx.Int32(16))
                | (cs_p[3] << fx.Int32(24))
            )
            w1_p = (
                cs_p[4]
                | (cs_p[5] << fx.Int32(8))
                | (cs_p[6] << fx.Int32(16))
                | (cs_p[7] << fx.Int32(24))
            )
            sst(L + L_PLAN + P_CNT + tid * 8, w0_p)
            sst(L + L_PLAN + P_CNT + tid * 8 + 4, w1_p)
            sst(L + L_PLAN + P_R + tid * 4, r_p)
            sst(L + L_STG + 4096 + tid * 4, (r_p + fx.Int32(127)) >> fx.Int32(7))
        fx.barrier()
        if tid == fx.Int32(0):
            acc_p = fx.Int32(0)
            sst(L + L_PLAN + P_TP, acc_p)
            for e_q in range_constexpr(NL):
                acc_p = acc_p + sld(L + L_STG + 4096 + e_q * 4)
                sst(L + L_PLAN + P_TP + (e_q + 1) * 4, acc_p)
        fx.barrier()

        class _TP:
            def __getitem__(self, i):
                return rfl(sld(L + L_PLAN + P_TP + 4 * i))

        tp = _TP()
        NT = tp[NL]
        U1 = NT * fx.Int32(NC1U)
        UT = U1 + NT * fx.Int32(NC2)
        q1 = (
            (U1 < fx.Int32(NBLK)).select(U1, fx.Int32(NBLK)) + fx.Int32(7)
        ) >> fx.Int32(3)
        q1 = (q1 < fx.Int32(1)).select(fx.Int32(1), q1)
        a_tk = a_sync + fx.Int64(S_TK + par * 32) * 4
        chain = (U1 <= fx.Int32(NBLK)) & (fx.Int32(CH) != fx.Int32(0))
        q8 = q1 * fx.Int32(8)
        tkb = chain.select(UT, (q8 < U1).select(q8, U1))
        nch = chain.select(fx.Int32(0), fx.Int32(1))

        def xp_claim():
            if (tid == fx.Int32(0)) & (nch != fx.Int32(0)):
                sst(L + L_PLAN + P_U, add_agt(a_tk, 1) + tkb)
                sst(L + L_HDR + 16, fx.Int32(1))

        def xp_touch():
            # after a barrier that follows xp_claim
            if nch != fx.Int32(0):
                u_n = rfl(sld(L + L_PLAN + P_U))
                if u_n < UT:
                    d_n = decode(u_n)
                    e_n = d_n[0]
                    s_n = d_n[1]
                    if d_n[3] > fx.Int32(0):
                        if u_n < U1:
                            if s_n * fx.Int32(96) < fx.Int32(IREAL):
                                r_n = mkrs(a_w1 + fx.Int64(e_n * NC1 + s_n) * W1C)
                                sink(
                                    [
                                        bld(r_n, tid * 128, 1, 0, j_n * 32768)
                                        for j_n in range(XPN)
                                    ]
                                )
                        else:
                            r_n = mkrs(a_w2 + fx.Int64(e_n * NC2 + s_n) * W2C)
                            sink(
                                [
                                    bld(r_n, tid * 128, 1, 0, j_n * 32768)
                                    for j_n in range(XPN)
                                ]
                            )

        def build_list(e, pb, nrow):
            """rows [pb, pb + nrow) of expert e's list (source rank, token order = deterministic) -> lst / lwb"""
            cw0 = rfl(sld(L + L_PLAN + P_CNT + e * 8))
            cw1 = rfl(sld(L + L_PLAN + P_CNT + e * 8 + 4))
            cn = [(cw0 >> fx.Int32(8 * r)) & fx.Int32(255) for r in range(4)] + [
                (cw1 >> fx.Int32(8 * r)) & fx.Int32(255) for r in range(4)
            ]
            offs = [fx.Int32(0)]
            for r in range_constexpr(8):
                offs.append(offs[r] + cn[r])
            if tid < nrow:
                i_l = pb + tid
                s_l = fx.Int32(0)
                for r in range_constexpr(1, 8):
                    s_l = s_l + (i_l >= offs[r]).select(fx.Int32(1), fx.Int32(0))
                ofs_l = fx.Int32(0)
                for r in range_constexpr(1, 8):
                    ofs_l = (s_l == fx.Int32(r)).select(offs[r], ofs_l)
                sg_l = ((par * NL + e) * 8 + s_l) * MAXT + (i_l - ofs_l)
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

        def g1_unit(e, s, pb, nrow, ti, xl):
            # HIP: the first two w1 k-blocks go to registers before the list is ready
            w1_base = a_w1 + fx.Int64(e * NC1 + s) * W1C
            vw1 = (wave * 6 * 64 + lane) * 16
            # a slice made only of padded features (s * 96 >= IREAL) streams nothing: out-of-range loads return 0
            rw1 = mkrs_n(
                w1_base,
                (s * fx.Int32(96) < fx.Int32(IREAL)).select(
                    fx.Int32(0x7FFFFFFF), fx.Int32(0)
                ),
            )
            pw1v = [
                bld(rw1, vw1, 4, PWA, d_ * 24576 + i * 1024)
                for d_ in range(2)
                for i in range(6)
            ]
            if rfl(sld(L + L_HDR + 20)) != e:
                ld_sw1(e)
            build_list(e, pb, nrow)
            if tid == fx.Int32(0):
                sst(L + L_HDR + 20, e)
            rrx = mkrs(
                my + HEAP_OFF["recv_x"] + fx.Int64(par * 8 * MAXT) * H, 8 * MAXT * H
            )
            rrs = mkrs(
                my + HEAP_OFF["recv_s"] + fx.Int64(par * 8 * MAXT * 32) * 4,
                8 * MAXT * 128,
            )
            fb = s * 96 + wave * 24
            fq = fb + q4 * 4
            rb0 = fq >> fx.Int32(7)
            rb1 = rb0 + fx.Int32(NKB2)
            f2 = fb + fx.Int32(16) + (q4 & fx.Int32(1)) * 4
            rb2 = (q4 < fx.Int32(2)).select(fx.Int32(0), fx.Int32(NKB2)) + (
                f2 >> fx.Int32(7)
            )
            pq0 = aperm(fq)
            pq2 = aperm(f2)
            lbx = l16 * STG_LD + q4 * 32
            c8 = tid & fx.Int32(7)
            rq8 = tid >> fx.Int32(3)

            def g1_kb(acc, wsl_d, sb, kb, NG, GC):
                sws = [
                    sld(L + L_SW1 + (rb * K1 + kb) * 4, fx.Float32)
                    for rb in (rb0, rb1, rb2)
                ]
                wa = []
                for t in range_constexpr(3):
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
                    tmp = [[zero4() for _ in range(GCc)] for _ in range(3)]
                    for m in range_constexpr(4):
                        for gi in range_constexpr(GCc):
                            for t in range_constexpr(3):
                                tmp[t][gi] = mfma(wa[t][m], bb[gi][m], tmp[t][gi])
                    for gi in range_constexpr(GCc):
                        for t in range_constexpr(3):
                            out[t * NG + g0 + gi] = out[t * NG + g0 + gi] + tmp[t][
                                gi
                            ] * (scx[gi] * sws[t])
                return out

            def g1_epi(acc, NG):
                xp_claim()
                ev = []
                for g in range_constexpr(NG):
                    gt = acc[g]
                    up = acc[NG + g]
                    t2 = acc[2 * NG + g]
                    a0 = []
                    a2 = []
                    mx = f32(0.0)
                    for r in range_constexpr(4):
                        o2 = t2[r].shuffle_xor(fx.Int32(32), fx.Int32(64))
                        gg2 = (q4 < fx.Int32(2)).select(t2[r], o2)
                        uu2 = (q4 < fx.Int32(2)).select(o2, t2[r])
                        v0 = silu(gt[r]) * up[r]
                        v2 = silu(gg2) * uu2
                        a0.append(v0)
                        a2.append(v2)
                        mx = mx.maximumf(v0.maximumf(f32(0.0) - v0)).maximumf(
                            v2.maximumf(f32(0.0) - v2)
                        )
                    mx = mx.maximumf(mx.shuffle_xor(fx.Int32(16), fx.Int32(64)))
                    mx = mx.maximumf(mx.shuffle_xor(fx.Int32(32), fx.Int32(64)))
                    sst(L + L_WAM + (wave * 128 + g * 16 + l16) * 4, mx, fx.Float32)
                    ev.append((a0, a2))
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
                    a0, a2 = ev[g]
                    arow = a_act + fx.Int64(e * 1024 + pb + lr) * INTER
                    av0 = pack4_fp8(a0[0] * inv, a0[1] * inv, a0[2] * inv, a0[3] * inv)
                    av2 = pack4_fp8(a2[0] * inv, a2[1] * inv, a2[2] * inv, a2[3] * inv)
                    asc = pos.select(mxr * f32(1.0 / 240.0), f32(1.0)).bitcast(fx.Int32)
                    aas = a_acts + (fx.Int64(e * 1024 + pb + lr) * 16 + fx.Int64(s)) * 4
                    if (xl & fx.Int32(1)) != fx.Int32(0):
                        # XCD-local tile (chain mode): plain stores, GEMM2 reads them from this XCD's L2
                        gst(arow + pq0, av0)
                        gst(arow + pq2, av2)
                        gst(aas, asc)
                    else:
                        # device-scope (sc1) stores: GEMM2 units on any XCD read them with sc1 loads, so the
                        # handoff needs no L2 writeback / invalidate
                        st_agt(arow + pq0, av0)
                        st_agt(arow + pq2, av2)
                        st_agt(aas, asc)
                xp_touch()

            def g1_ldx(vxi, NLI, kbv):
                return [bld(rrx, vxi[i], 4, 0, kbv * 128) for i in range(NLI)]

            def g1_ldw(kbv, wa=PWA):
                return [bld(rw1, vw1, 4, wa, kbv * 24576 + i * 1024) for i in range(6)]

            def g1_sxs(scv):
                for i in range_constexpr(4):
                    for u in range_constexpr(4):
                        sst(
                            L + L_SXS + ((32 * i + rq8) * SXS_LD + c8 * 4 + u) * 4,
                            scv[i][u],
                        )

            def g1_pass(NG, vxi, xlo, scv):
                DD = D1G if NG == 1 else D1
                NLI = (NG * 16 + 31) // 32
                GC = 4 if NG == 4 else (NG if NG <= 4 else (4 if NG % 4 == 0 else 3))
                NA = 3 * NG
                SL = NLI + 6

                def g1_steps(acc, xsl, wsl, kbp):
                    for d_ in range_constexpr(DD):
                        kb = kbp + fx.Int32(d_)
                        kn = kb + fx.Int32(DD)
                        sb = L + L_STG + (d_ & 1) * STG_SZ
                        for i in range_constexpr(NLI):
                            sst(sb + xlo[i], xsl[d_][i], fx.Int32, 4)
                        rocdl.sched_barrier(0)
                        xsl[d_] = g1_ldx(vxi, NLI, kn)
                        rocdl.sched_barrier(0)
                        fx.barrier()
                        acc = g1_kb(acc, wsl[d_], sb, kb, NG, GC)
                        rocdl.sched_barrier(0)
                        wsl[d_] = g1_ldw(kn, 0 if NG > 4 else PWA)
                    return acc

                xsl = []
                for d_ in range_constexpr(DD):
                    rocdl.sched_barrier(0)
                    xsl.append(g1_ldx(vxi, NLI, fx.Int32(d_)))
                rocdl.sched_barrier(0)
                g1_sxs(scv)
                wsl = [
                    pw1v[6 * d_ : 6 * d_ + 6] if d_ < 2 else g1_ldw(fx.Int32(d_))
                    for d_ in range(DD)
                ]
                acc = g1_steps([zero4() for _ in range(NA)], xsl, wsl, fx.Int32(0))
                init = list(acc)
                for d_ in range_constexpr(DD):
                    init += xsl[d_] + wsl[d_]
                for kbp_i, state in range(DD, K1 - DD, DD, init=init):
                    kbp = fx.Int32(kbp_i)
                    acc = [Vec(a) for a in state[:NA]]
                    xsl = [
                        [Vec(a) for a in state[NA + d_ * SL : NA + d_ * SL + NLI]]
                        for d_ in range(DD)
                    ]
                    wsl = [
                        [Vec(a) for a in state[NA + d_ * SL + NLI : NA + (d_ + 1) * SL]]
                        for d_ in range(DD)
                    ]
                    acc = g1_steps(acc, xsl, wsl, kbp)
                    nst = list(acc)
                    for d_ in range_constexpr(DD):
                        nst += xsl[d_] + wsl[d_]
                    state = yield nst
                acc = [Vec(a) for a in state[:NA]]
                xsl = [
                    [Vec(a) for a in state[NA + d_ * SL : NA + d_ * SL + NLI]]
                    for d_ in range(DD)
                ]
                wsl = [
                    [Vec(a) for a in state[NA + d_ * SL + NLI : NA + (d_ + 1) * SL]]
                    for d_ in range(DD)
                ]
                for d_ in range_constexpr(DD):
                    kb = fx.Int32(K1 - DD + d_)
                    sb = L + L_STG + (d_ & 1) * STG_SZ
                    for i in range_constexpr(NLI):
                        sst(sb + xlo[i], xsl[d_][i], fx.Int32, 4)
                    rocdl.sched_barrier(0)
                    fx.barrier()
                    acc = g1_kb(acc, wsl[d_], sb, kb, NG, GC)
                    rocdl.sched_barrier(0)
                g1_epi(acc, NG)

            def g1_pass_ss(NG, vxi, xlo, scv):
                NLI = (NG * 16 + 31) // 32
                GC = NG
                NA = 3 * NG
                SX = 2 * NLI

                def g1_four(acc, xs2, wsl, kbp):
                    for st_ in range_constexpr(2):
                        stg = L + L_STG + st_ * STG_SZ
                        kb0 = kbp + fx.Int32(2 * st_)
                        for i in range_constexpr(NLI):
                            sst(stg + xlo[i], xs2[i], fx.Int32, 4)
                            sst(stg + 64 * STG_LD + xlo[i], xs2[NLI + i], fx.Int32, 4)
                        rocdl.sched_barrier(0)
                        xs2 = g1_ldx(vxi, NLI, kb0 + fx.Int32(2)) + g1_ldx(
                            vxi, NLI, kb0 + fx.Int32(3)
                        )
                        rocdl.sched_barrier(0)
                        fx.barrier()
                        for h in range_constexpr(2):
                            kb = kb0 + fx.Int32(h)
                            acc = g1_kb(acc, wsl[h], stg + h * 64 * STG_LD, kb, NG, GC)
                            rocdl.sched_barrier(0)
                            wsl[h] = g1_ldw(kb + fx.Int32(2))
                    return acc, xs2

                rocdl.sched_barrier(0)
                xs2 = g1_ldx(vxi, NLI, fx.Int32(0)) + g1_ldx(vxi, NLI, fx.Int32(1))
                rocdl.sched_barrier(0)
                g1_sxs(scv)
                wsl = [pw1v[0:6], pw1v[6:12]]
                acc, xs2 = g1_four([zero4() for _ in range(NA)], xs2, wsl, fx.Int32(0))
                init = list(acc) + xs2 + wsl[0] + wsl[1]
                for kbp_i, state in range(4, K1 - 4, 4, init=init):
                    kbp = fx.Int32(kbp_i)
                    acc = [Vec(a) for a in state[:NA]]
                    xs2 = [Vec(a) for a in state[NA : NA + SX]]
                    wsl = [
                        [
                            Vec(a)
                            for a in state[NA + SX + d_ * 6 : NA + SX + (d_ + 1) * 6]
                        ]
                        for d_ in range(2)
                    ]
                    acc, xs2 = g1_four(acc, xs2, wsl, kbp)
                    nst = list(acc) + xs2
                    for d_ in range_constexpr(2):
                        nst += wsl[d_]
                    state = yield nst
                acc = [Vec(a) for a in state[:NA]]
                xs2 = [Vec(a) for a in state[NA : NA + SX]]
                wsl = [
                    [Vec(a) for a in state[NA + SX + d_ * 6 : NA + SX + (d_ + 1) * 6]]
                    for d_ in range(2)
                ]
                stg = L + L_STG
                for i in range_constexpr(NLI):
                    sst(stg + xlo[i], xs2[i], fx.Int32, 4)
                    sst(stg + 64 * STG_LD + xlo[i], xs2[NLI + i], fx.Int32, 4)
                rocdl.sched_barrier(0)
                xs2 = g1_ldx(vxi, NLI, fx.Int32(K1 - 2)) + g1_ldx(
                    vxi, NLI, fx.Int32(K1 - 1)
                )
                rocdl.sched_barrier(0)
                fx.barrier()
                for h in range_constexpr(2):
                    acc = g1_kb(
                        acc, wsl[h], stg + h * 64 * STG_LD, fx.Int32(K1 - 4 + h), NG, GC
                    )
                    rocdl.sched_barrier(0)
                    wsl[h] = g1_ldw(fx.Int32(K1 - 2 + h))
                stg = L + L_STG + STG_SZ
                for i in range_constexpr(NLI):
                    sst(stg + xlo[i], xs2[i], fx.Int32, 4)
                    sst(stg + 64 * STG_LD + xlo[i], xs2[NLI + i], fx.Int32, 4)
                rocdl.sched_barrier(0)
                fx.barrier()
                for h in range_constexpr(2):
                    acc = g1_kb(
                        acc, wsl[h], stg + h * 64 * STG_LD, fx.Int32(K1 - 2 + h), NG, GC
                    )
                    rocdl.sched_barrier(0)
                g1_epi(acc, NG)

            KH = H // 2  # x half (bytes per row) staged in LDS
            KB2 = K1 // 2  # k-blocks per half
            XS = KH + 16  # LDS row stride
            NCH = KH // 16  # 16-byte chunks per row half

            def g1_pass_l1(scv):
                DD = D1G

                def kb_l(acc, wr, kb, kb0):
                    sws = [
                        sld(L + L_SW1 + (rb * K1 + kb) * 4, fx.Float32)
                        for rb in (rb0, rb1, rb2)
                    ]
                    scx = sld(L + L_SXS + (l16 * SXS_LD + kb) * 4, fx.Float32)
                    xa = L + L_STG + l16 * XS + (kb - fx.Int32(kb0)) * 128 + q4 * 32
                    b0 = Vec(sld(xa, fx.Int32, 4)).bitcast(fx.Int64)
                    b1 = Vec(sld(xa + 16, fx.Int32, 4)).bitcast(fx.Int64)
                    bb = [b0[0], b0[1], b1[0], b1[1]]
                    tmp = [zero4() for _ in range(3)]
                    for m in range_constexpr(4):
                        for t in range_constexpr(3):
                            w0 = wr[2 * t + (m >> 1)].bitcast(fx.Int64)
                            tmp[t] = mfma(w0[m & 1], bb[m], tmp[t])
                    return [acc[t] + tmp[t] * (scx * sws[t]) for t in range(3)]

                def steps(acc, ws, kbp, kb0, ld):
                    for d_ in range_constexpr(DD):
                        kb = kbp + fx.Int32(d_)
                        acc = kb_l(acc, ws[d_], kb, kb0)
                        rocdl.sched_barrier(0)
                        ws[d_] = pick(ld, lambda: g1_ldw(kb + fx.Int32(DD)), ws[d_])
                    return acc

                def xcopy(h):
                    xv = [
                        bld(
                            rrx, vrow + fx.Int32(h * KH) + (cbx + fx.Int32(16 * j)) * 16
                        )
                        for j in range(NCH // 16)
                    ]
                    for j in range_constexpr(NCH // 16):
                        sst(
                            L + L_STG + rowx * XS + (cbx + fx.Int32(16 * j)) * 16,
                            xv[j],
                            fx.Int32,
                            4,
                        )

                ws = [
                    pw1v[6 * d_ : 6 * d_ + 6] if d_ < 2 else g1_ldw(fx.Int32(d_))
                    for d_ in range(DD)
                ]
                g1_sxs(scv)
                acc = [zero4() for _ in range(3)]
                for h in range_constexpr(2):
                    kb0 = h * KB2
                    pick(h == 1, lambda: fx.barrier(), None)
                    xcopy(h)
                    fx.barrier()
                    kend = KB2 + h * (K1 - DD - KB2)
                    init = list(acc)
                    for d_ in range_constexpr(DD):
                        init += ws[d_]
                    for kbp_i, state in range(kb0, kend, DD, init=init):
                        acc = [Vec(a) for a in state[:3]]
                        ws = [
                            [Vec(a) for a in state[3 + d_ * 6 : 3 + (d_ + 1) * 6]]
                            for d_ in range(DD)
                        ]
                        acc = steps(acc, ws, fx.Int32(kbp_i), kb0, True)
                        nst = list(acc)
                        for d_ in range_constexpr(DD):
                            nst += ws[d_]
                        state = yield nst
                    acc = [Vec(a) for a in state[:3]]
                    ws = [
                        [Vec(a) for a in state[3 + d_ * 6 : 3 + (d_ + 1) * 6]]
                        for d_ in range(DD)
                    ]
                acc = steps(acc, ws, fx.Int32(K1 - DD), KB2, False)
                g1_epi(acc, 1)

            rowx = tid & fx.Int32(15)
            cbx = tid >> fx.Int32(4)
            okx = rowx < nrow
            cdx = gld(lst + fx.Int64(okx.select(pb + rowx, pb)) * 4)
            slx = (cdx >> fx.Int32(16)) * MAXT + ((cdx >> fx.Int32(4)) & fx.Int32(255))
            vrow = okx.select(slx * H, fx.Int32(8 * MAXT * H))
            vxi = []
            xlo = []
            scv = []
            for i_1 in range_constexpr(4):
                ri_1 = rq8 + 32 * i_1
                ok_1 = ri_1 < nrow
                cd_1 = gld(lst + fx.Int64(ok_1.select(pb + ri_1, pb)) * 4)
                sl_1 = (cd_1 >> fx.Int32(16)) * MAXT + (
                    (cd_1 >> fx.Int32(4)) & fx.Int32(255)
                )
                vxi.append(ok_1.select(sl_1 * H + c8 * 16, fx.Int32(8 * MAXT * H)))
                xlo.append(ri_1 * STG_LD + c8 * 16)
                scv.append(
                    bld(
                        rrs, ok_1.select(sl_1 * 128 + c8 * 16, fx.Int32(8 * MAXT * 128))
                    )
                )
            ng_1 = (nrow + fx.Int32(15)) >> fx.Int32(4)
            if ng_1 <= fx.Int32(1):
                g1_pass_l1(scv)
            else:
                if ng_1 <= fx.Int32(2):
                    g1_pass_ss(2, vxi, xlo, scv)
                else:
                    if ng_1 <= fx.Int32(3):
                        g1_pass_ss(3, vxi, xlo, scv)
                    else:
                        if ng_1 <= fx.Int32(4):
                            g1_pass_ss(4, vxi, xlo, scv)
                        else:
                            if ng_1 <= fx.Int32(5):
                                g1_pass(5, vxi, xlo, scv)
                            else:
                                if ng_1 <= fx.Int32(6):
                                    g1_pass(6, vxi, xlo, scv)
                                else:
                                    if ng_1 <= fx.Int32(7):
                                        g1_pass(7, vxi, xlo, scv)
                                    else:
                                        g1_pass(8, vxi, xlo, scv)
            # act + act scales of this (tile, slice) visible device-wide (GEMM2 units may run on any XCD), then count
            rel_xcd()
            fx.barrier()
            if tid == fx.Int32(0):
                add_agt(a_sync + fx.Int64(S_RDY + (par * MAXTILE + ti) * 32) * 4, 1)

        def g2_unit(e, s, pb, nrow, ti, xl):
            if rfl(sld(L + L_HDR + 24)) != e:
                ld_sw2(e)
            nblk = (s * 256 + wave * 64) >> fx.Int32(7)
            # padded k-steps (>= IREAL / 64) are out of range: no HBM traffic, zero weights
            rw2 = mkrs_n(
                a_w2 + fx.Int64(e * NC2 + s) * W2C, fx.Int32((IREAL // 64) * 16384)
            )
            vw2 = (wave * 4 * 64 + lane) * 16
            pw2v = [
                bld(rw2, vw2 + fx.Int32(d_ * 16384 + i * 1024), 4, PWA)
                for d_ in range(D2L)
                for i in range(4)
            ]
            if xl < fx.Int32(2):
                # chain mode (xl 2/3): this CTA ran the tile's GEMM1 slice s and its list is already in lst / lwb
                build_list(e, pb, nrow)
            a_rdy = a_sync + fx.Int64(S_RDY + (par * MAXTILE + ti) * 32) * 4
            if (tid == fx.Int32(0)) & (xl < fx.Int32(2)):
                sst(L + L_HDR + 12, ld_agt(a_rdy))
            fx.barrier()
            if tid == fx.Int32(0):
                sst(
                    L + L_HDR + 24, e
                )  # every thread read the cached expert before the barrier above
            if (sld(L + L_HDR + 12) != fx.Int32(NC1U)) & (xl < fx.Int32(2)):
                # pool tile whose GEMM1 is still running: pull the rest of this slice's w2 into L2 meanwhile (not in
                # chain mode: there the tile's slices finish together and the pre-touch only delays GEMM2 / competes
                # with the GEMM1 stragglers for HBM)
                for i_t in range_constexpr((W2C - D2L * 16384) // (256 * 128)):
                    snk_t = [
                        bld(
                            rw2,
                            tid * 128 + fx.Int32(D2L * 16384 + i_t * 256 * 128),
                            1,
                            VOL,
                        )
                    ]
                    sink(snk_t)
            # wait for the tile's NC1 GEMM1 slices (count reset every call through the parity scheme)
            if tid == fx.Int32(0):
                spin_agt(a_rdy, fx.Int32(NC1U))
            fx.barrier()
            acq_xcd()
            ract = mkrs(a_act + fx.Int64(e * 1024) * INTER)
            esc = sld(L + L_SW2 + (nblk * NKB2 + (NKB2 - 1)) * 4, fx.Float32)
            lba = l16 * STG_LD + q4 * 16
            c4 = tid & fx.Int32(3)
            rq4 = tid >> fx.Int32(2)
            pb2 = pb
            nrow2 = nrow

            def g2_pass(NG, aux):
                LA = NG == 1
                NLA = 0 if LA else (NG * 16 + 63) // 64
                AS = INTER + 16
                NCA = INTER // 16
                vai = [(pb2 + rq4 + 64 * i) * INTER + c4 * 16 for i in range(NLA)]
                alo = [(rq4 + 64 * i) * STG_LD + c4 * 16 for i in range(NLA)]

                def lda(ksv):
                    return [bld(ract, vai[i], 4, aux, ksv * 64) for i in range(NLA)]

                def ldw2(ksv):
                    return [
                        bld(rw2, vw2 + ksv * 16384 + i * 1024, 4, 0 if NG > 4 else PWA)
                        for i in range(4)
                    ]

                NA = 4 * NG
                SL = NLA + 4
                init = [zero4() for _ in range(NA)]

                def acopy():
                    rowa = tid & fx.Int32(15)
                    cba = tid >> fx.Int32(4)
                    cols = [cba + fx.Int32(16 * j) for j in range((NCA + 15) // 16)]
                    cols = [(c < fx.Int32(NCA)).select(c, fx.Int32(0)) for c in cols]
                    av = [
                        bld(ract, (pb2 + rowa) * INTER + c * 16, 4, aux) for c in cols
                    ]
                    for j in range_constexpr(len(cols)):
                        sst(L + L_STG + rowa * AS + cols[j] * 16, av[j], fx.Int32, 4)
                    fx.barrier()

                pick(LA, lambda: acopy(), None)
                for d_ in range_constexpr(D2L):
                    rocdl.sched_barrier(0)
                    init += lda(fx.Int32(d_)) + pw2v[4 * d_ : 4 * d_ + 4]
                rocdl.sched_barrier(0)

                def g2_six(acc, asl, wsl, n6, last):
                    for ph in range_constexpr(6):
                        d_ = ph % D2L
                        ks = n6 * 6 + fx.Int32(ph)
                        kn = ks + fx.Int32(D2L)
                        ld = not (last and ph + D2L >= 6)
                        sb = L + L_STG + (ph & 1) * STG_SZ
                        for i in range_constexpr(NLA):
                            sst(sb + alo[i], asl[d_][i], fx.Int32, 4)
                        rocdl.sched_barrier(0)
                        asl[d_] = pick(ld and not LA, lambda: lda(kn), asl[d_])
                        rocdl.sched_barrier(0)
                        pick(not LA, lambda: fx.barrier(), None)
                        bq = pick2(
                            LA,
                            lambda: [
                                Vec(
                                    sld(
                                        L + L_STG + l16 * AS + ks * 64 + q4 * 16,
                                        fx.Int32,
                                        4,
                                    )
                                ).bitcast(fx.Int64)
                            ],
                            lambda: [
                                Vec(
                                    sld(sb + lba + g * 16 * STG_LD, fx.Int32, 4)
                                ).bitcast(fx.Int64)
                                for g in range(NG)
                            ],
                        )
                        wv = [wsl[d_][t].bitcast(fx.Int64) for t in range(4)]
                        for hh in range_constexpr(2):
                            cp = 2 * ph + hh
                            acc = g2_rescale(acc, NG, cp, L, nblk, n6, l16, NKB2)
                            for g in range_constexpr(NG):
                                for t in range_constexpr(4):
                                    acc[t * NG + g] = mfma(
                                        wv[t][hh], bq[g][hh], acc[t * NG + g]
                                    )
                        rocdl.sched_barrier(0)
                        wsl[d_] = pick(ld, lambda: ldw2(kn), wsl[d_])
                    return acc

                for n6_i, state in range(0, NN6 - 1, 1, init=init):
                    n6 = fx.Int32(n6_i)
                    acc = [Vec(a) for a in state[:NA]]
                    asl = [
                        [Vec(a) for a in state[NA + d_ * SL : NA + d_ * SL + NLA]]
                        for d_ in range(D2L)
                    ]
                    wsl = [
                        [Vec(a) for a in state[NA + d_ * SL + NLA : NA + (d_ + 1) * SL]]
                        for d_ in range(D2L)
                    ]
                    acc = g2_six(acc, asl, wsl, n6, False)
                    nst = list(acc)
                    for d_ in range_constexpr(D2L):
                        nst += asl[d_] + wsl[d_]
                    state = yield nst
                acc = [Vec(a) for a in state[:NA]]
                asl = [
                    [Vec(a) for a in state[NA + d_ * SL : NA + d_ * SL + NLA]]
                    for d_ in range(D2L)
                ]
                wsl = [
                    [Vec(a) for a in state[NA + d_ * SL + NLA : NA + (d_ + 1) * SL]]
                    for d_ in range(D2L)
                ]
                acc = g2_six(acc, asl, wsl, fx.Int32(NN6 - 1), True)
                xp_claim()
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
                    rem_e = nrow2 - fx.Int32(gh * 16)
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
                xp_touch()

            def g2_body(aux):
                if tid < fx.Int32(128):
                    ok_2 = tid < nrow2
                    rw_2 = ok_2.select(pb2 + tid, pb2)
                    ras_2 = mkrs(a_acts)
                    sv_2 = []
                    for u_2 in range_constexpr((NS + 3) // 4):
                        vv_2 = bld(ras_2, (e * 1024 + rw_2) * 64 + 16 * u_2, 4, aux)
                        sv_2 += [
                            fx.Int32(vv_2[i]).bitcast(fx.Float32) for i in range(4)
                        ]
                    sa_2 = L + L_SXS + tid * (SAS_LD * 4)
                    sst(sa_2, f32(1.0), fx.Float32)
                    for i_2 in range_constexpr(1, NC1):
                        sst(
                            sa_2 + 4 * i_2,
                            pick(
                                i_2 < NS,
                                lambda: ok_2.select(
                                    sv_2[i_2 - 1] / sv_2[i_2], f32(1.0)
                                ),
                                f32(1.0),
                            ),
                            fx.Float32,
                        )
                    cd_2 = gld(lst + fx.Int64(rw_2) * 4)
                    sst(
                        L + L_SCAN + 512 + tid * 4,
                        gld(lwb + fx.Int64(rw_2) * 4, fx.Float32) * sv_2[NS - 1],
                        fx.Float32,
                    )
                    pd_2 = peer(L, cd_2 >> fx.Int32(16))
                    dst_2 = (
                        pd_2
                        + HEAP_OFF["comb"]
                        + fx.Int64(
                            (par * MAXT + ((cd_2 >> fx.Int32(4)) & fx.Int32(255))) * TK
                            + (cd_2 & fx.Int32(15))
                        )
                        * (H * 2)
                    )
                    sst(L + L_WAM + tid * 8, dst_2, fx.Int64, None, 8)
                ng_2 = (nrow2 + fx.Int32(15)) >> fx.Int32(4)
                if ng_2 <= fx.Int32(1):
                    g2_pass(1, aux)
                else:
                    if ng_2 <= fx.Int32(2):
                        g2_pass(2, aux)
                    else:
                        if ng_2 <= fx.Int32(3):
                            g2_pass(3, aux)
                        else:
                            if ng_2 <= fx.Int32(4):
                                g2_pass(4, aux)
                            else:
                                if ng_2 <= fx.Int32(5):
                                    g2_pass(5, aux)
                                else:
                                    if ng_2 <= fx.Int32(6):
                                        g2_pass(6, aux)
                                    else:
                                        g2_pass(8, aux)

            # act loads: plain (this XCD's L2) for an XCD-local chain tile, device-scope sc1 otherwise. Static
            # geometries: always plain - the tile's act lines were written this call with sc1 (write-through) stores
            # and are first read after the tile's ready count, so no L2 holds a stale copy (the kernel-start acquire
            # invalidates L2); the NC2 slice units of a tile then share the act tile in L2 instead of NC2 HBM reads
            def g2_sel():
                if (xl & fx.Int32(1)) != fx.Int32(0):
                    g2_body(0)
                else:
                    g2_body(SC1)

            pick(ST, lambda: g2_body(0), None)
            pick(not ST, lambda: g2_sel(), None)
            # the tile's last GEMM2 slice publishes its (token, k) combine flags
            rel_xcd()
            fx.barrier()
            if tid == fx.Int32(0):
                old_2 = add_agt(
                    a_sync + fx.Int64(S_DONE + (par * MAXTILE + ti) * 32) * 4, 1
                )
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
                    src_3 = cd_3 >> fx.Int32(16)
                    tt_3 = (cd_3 >> fx.Int32(4)) & fx.Int32(255)
                    kk_3 = cd_3 & fx.Int32(15)
                    pd_3 = peer(L, src_3)
                    st_sys(
                        pd_3 + HEAP_OFF["cflag"] + fx.Int64(tt_3 * TK + kk_3) * 4, tgt
                    )

        def decode(u):
            """unit u -> (expert, slice, first row, rows, tile, xl) from the LDS plan"""
            g1u = u < U1
            v = g1u.select(u, u - U1)
            ncx = g1u.select(fx.Int32(NC1U), fx.Int32(NC2))
            # expert of unit v = #{i in 1..NL-1 : tp[i] * ncx <= v}: lane i tests tp[i], wave shuffle sum
            lv = (lane >= fx.Int32(1)) & (lane < fx.Int32(NL))
            tpl = sld(L + L_PLAN + P_TP + lv.select(lane, fx.Int32(0)) * 4)
            cnt = (lv & ((tpl * ncx) <= v)).select(fx.Int32(1), fx.Int32(0))
            for o in range_constexpr(6):
                cnt = cnt + cnt.shuffle_xor(fx.Int32(1 << o), fx.Int32(64))
            e = rfl(cnt)
            tpe = rfl(sld(L + L_PLAN + P_TP + e * 4))
            tpn = rfl(sld(L + L_PLAN + P_TP + 4 + e * 4))
            te = tpn - tpe
            r = v - tpe * ncx
            s = r // te
            t = r - s * te
            ti = tpe + t
            re_ = rfl(sld(L + L_PLAN + P_R + e * 4))
            trow = ((re_ + te - fx.Int32(1)) // te + fx.Int32(15)) & fx.Int32(-16)
            pb = t * trow
            rem = re_ - pb
            nrow = (rem < trow).select(rem, trow)
            v0 = tpe * fx.Int32(NC1U) + t
            v1 = v0 + fx.Int32(NC1U - 1) * te
            xl = chain.select(
                (v0 // q1 == v1 // q1).select(fx.Int32(3), fx.Int32(2)), fx.Int32(0)
            )
            return [e, s, pb, nrow, ti, xl]

        # first unit: XCD-major static, then dynamic tickets (chain mode: tickets start past every unit)
        if tid == fx.Int32(0):
            jb = b >> fx.Int32(3)
            u0 = (b & fx.Int32(7)) * q1 + jb
            if (jb < q1) & (u0 < U1):
                sst(L + L_PLAN + P_U, u0)
            else:
                sst(L + L_PLAN + P_U, add_agt(a_tk, 1) + tkb)
        fx.barrier()
        u_c = rfl(sld(L + L_PLAN + P_U))
        d_c = decode(u_c)
        e_c = d_c[0]
        s_c = d_c[1]
        pb_c = d_c[2]
        nrow_c = d_c[3]
        ti_c = d_c[4]
        xl_c = d_c[5]
        while u_c < UT:
            g1u = u_c < U1
            if nrow_c > fx.Int32(0):
                if g1u:
                    g1_unit(e_c, s_c, pb_c, nrow_c, ti_c, xl_c)
                else:
                    g2_unit(e_c, s_c, pb_c, nrow_c, ti_c, xl_c)
            fx.barrier()
            if chain:
                u_c = g1u.select(u_c + U1, UT)
            else:
                if tid == fx.Int32(0):
                    if sld(L + L_HDR + 16) == fx.Int32(0):
                        sst(L + L_PLAN + P_U, add_agt(a_tk, 1) + tkb)
                    sst(L + L_HDR + 16, fx.Int32(0))
                fx.barrier()
                u_c = rfl(sld(L + L_PLAN + P_U))
                d_n = decode(u_c)
                e_c = d_n[0]
                s_c = d_n[1]
                pb_c = d_n[2]
                nrow_c = d_n[3]
                ti_c = d_n[4]
                xl_c = d_n[5]

        # ---------------------------------------------------------------- combine (int8 slots, k order)
        if b < M:
            idt_4 = [gld(a_ids + fx.Int64(b * TK + k_4) * 4) for k_4 in range(TK)]
            okt_4 = slot_ok(idt_4, TK, E)
            if tid < fx.Int32(TK):
                okw = okt_4[0]
                for k_4 in range_constexpr(1, TK):
                    okw = (tid == fx.Int32(k_4)).select(okt_4[k_4], okw)
                if okw:
                    spin_sys(my + HEAP_OFF["cflag"] + fx.Int64(b * TK + tid) * 4, tgt)
            fx.barrier()
            acq_xcd()
            if tid < fx.Int32(HT):
                acc_4 = [f32(0.0) for _ in range(16)]
                cb_4 = my + HEAP_OFF["comb"] + fx.Int64((par * MAXT + b) * TK) * (H * 2)
                qv_4 = []
                qs_4 = []
                for k_4 in range_constexpr(TK):
                    okk_4 = okt_4[k_4]
                    qv_4.append(
                        Vec(gld(cb_4 + k_4 * H * 2 + fx.Int64(tid) * 16, fx.Int32, 4))
                    )
                    qs_4.append(
                        okk_4.select(
                            gld(cb_4 + k_4 * H * 2 + H + fx.Int64(tid) * 4, fx.Float32),
                            f32(0.0),
                        )
                    )
                for k_4 in range_constexpr(TK):
                    for i_4 in range_constexpr(16):
                        acc_4[i_4] = (
                            acc_4[i_4]
                            + i8_to_f(qv_4[k_4][i_4 >> 2], i_4 & 3) * qs_4[k_4]
                        )
                o_4 = [pack_bf2(acc_4[2 * i_4], acc_4[2 * i_4 + 1]) for i_4 in range(8)]
                oa_4 = a_out + (fx.Int64(b) * H + fx.Int64(tid) * 16) * 2
                gst(oa_4, Vec.from_elements(o_4[:4], dtype=fx.Int32), fx.Int32, 4)
                gst(oa_4 + 16, Vec.from_elements(o_4[4:], dtype=fx.Int32), fx.Int32, 4)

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
