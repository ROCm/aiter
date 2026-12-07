# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Single-launch delayed Mega-mHC seam for gfx1250 (wave32, WMMA, clusters).

For T tokens, 4 residual streams and hidden size H, one launch computes

    R'_j   = bf16(post_j * y + sum_h comb[h][j] * R_h)       new residual
    mixes  = flatten(R') @ fn^T, rstd = rsqrt(mean(R'^2) + rms_eps)
    pre'   = sigmoid(mixes[0:4]  * rstd * s0 + b) + hc_pre_eps
    post'  = sigmoid(mixes[4:8]  * rstd * s1 + b) * hc_post_mult
    comb'  = Sinkhorn(mixes[8:24] * rstd * s2 + b)
    x1     = bf16(sum_j pre_j * R'_j)
    out    = bf16(x1 * rsqrt(mean(x1^2) + norm_eps) * w)
    "mx"   = per-32 E8M0 FP8 e4m3fn of out: codes (T, H) and row-major (T, H/32)
             exponent bytes, scale = ceil_pow2(max(amax, 1e-10) / 448)

matching ``op_tests/test_mega_mhc.py:ref_mhc_fused_post_pre_delayed_rmsnorm``
(R' rounded to BF16 before the projection, the RMS and the collapse).

Work split. The grid is ``n_cl`` hardware clusters of 16 workgroups;
workgroup ``p`` of a cluster owns columns ``[p * H/16, (p + 1) * H/16)`` of
all four streams and the cluster walks 16-token tiles ``cid, cid + n_cl, ...``
(persistent when there are more tiles than clusters). A workgroup has
``CG = H/16/32`` compute waves, each owning one 32-column WMMA K chunk, an
exchange wave and a gate wave. Iteration n of the tile loop handles tile n
of the cluster; one workgroup barrier a tile hands work between the waves.

Compute wave, per tile (before the barrier): its residual / sublayer rows
arrive in a private three-slot LDS ring through async global -> LDS copies
issued two tiles ahead; the gate inputs (post, comb, pre) in a shared ring the
exchange wave fills. Lane ``l`` owns token ``l % 16`` and columns
``(l // 16) * 16 ..+16``, the K placement of both ``v_wmma_f32_16x16x32_bf16``
operands, so the bf16 R' a lane computes is its A operand; the wave's 12 B
operands (4 streams x hi rows 0..15, lo rows 0..15, hi | lo rows 16..23 of the
HIP Mega-MHC pack, ``aiter.ops.mega_mhc.mega_mhc_shuffle_fn``) stay in VGPRs.
R' goes back through the ring slot so it is stored 64 contiguous bytes a row;
x1 waits in LDS, the WMMA tiles and square sums go to a reduction slot. After
the barrier the wave finishes tile n - 2: RMS norm (and MXFP8) from the
cluster's x1 square sums, stored a row at a time through LDS.

Exchange wave, per tile (after the barrier): reduces the compute waves' slots
into one FP32 partial row per token (``[0:24]`` mixes, ``[24]`` sum R'^2,
``[25]`` sum x1^2), stores it with device scope, meets the cluster at the
cluster barrier (it alone waits there) and copies the 16 workgroups' rows back
into LDS asynchronously: square sums of every token for the finish, the full
rows of token ``p`` for the gate wave. Partials are indexed by tile, so rows
are never overwritten while another workgroup reads them.

Gate wave, per tile (after the barrier): pre / post / comb of token ``p`` of
tile n - 2 (16 lanes, lane = comb element, Sinkhorn by xor shuffles).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from .kernels_common import create_llvm_ptr
from .mega_moe_tp.common import V4F, V4I, bld, bst, i32, lds_ld, lds_st, rsrc, uni

WAVE = 32
SPLIT = 16  # workgroups of a cluster: column splits of H
TM = 16  # tokens of a tile (WMMA M)
WCOLS = 32  # columns of a compute wave: one WMMA K chunk
STAGES = 3  # LDS ring slots: tiles i, i + 1, i + 2 in flight
N_STREAMS = 4
N_MIX = 24
PSLOT = 32  # fp32 partial row: [0:24] mixes, [24] sum R'^2, [25] sum x1^2
N_PART = 26
N_FN_OPS = 3  # 1 KiB B operands per (chunk, stream)
OP_BYTES = 1024
SEG = WCOLS * 2 + 16  # LDS row of a staged 32-column slice, padded by 16 B
GV_ROW = 128  # LDS bytes of a token's gate inputs: post, comb rows, pre
FP8_MAX = 448.0
# Buffer cache policy: device scope (gfx1250 SCOPE_DEV). The partials are
# stored and read past the non-coherent near caches, so the stores retired
# before the cluster barrier are visible to every workgroup of the cluster.
CPOL_DEV = 0x10
CLUSTER_BARRIER = -3
QUANTS = ("none", "mx")


def check_shape(hidden: int) -> None:
    """Raise ValueError if the kernel has no column split for ``hidden``."""
    if hidden % (SPLIT * WCOLS):
        raise ValueError(
            f"H={hidden} must be a multiple of {SPLIT * WCOLS} "
            f"(16 workgroups x {WCOLS} columns a wave)"
        )
    if hidden != 5120:
        # The LDS rings (about 296 KiB of 320 KiB at H=5120) grow with H.
        raise ValueError(f"H={hidden}: only H=5120 is laid out")


def kernel_name(hidden, has_post, identity_pre, quant, sinkhorn):
    mode = "post" if has_post else "nopost"
    if identity_pre:
        mode += "_idpre"
    return (
        f"mega_mhc_gfx1250_h{hidden}_{mode}"
        f"_{'bf16' if quant == 'none' else quant}_sk{sinkhorn}"
    )


@functools.cache
def build_mega_mhc_gfx1250(
    hidden: int,
    has_post: bool,
    identity_pre: bool,
    quant: str,
    sinkhorn: int,
):
    """The ``@flyc.jit`` launcher of one specialization."""
    check_shape(hidden)
    if quant not in QUANTS:
        raise ValueError(f"quant must be one of {QUANTS}, got {quant!r}")
    if sinkhorn < 1:
        raise ValueError("sinkhorn repeat must be >= 1")

    H = hidden
    COLS = H // SPLIT  # columns of a workgroup
    CG = COLS // WCOLS  # compute waves
    XW = CG  # exchange wave; wave CG + 1 is the gate wave
    THREADS = (CG + 2) * WAVE
    # staged rows: [stream][token] residual, then [token] sublayer
    N_SEG = (N_STREAMS + (1 if has_post else 0)) * TM
    STAGE_W = N_SEG * SEG  # a compute wave's ring slot
    SEG_PIECES = WCOLS * 2 // 16
    SEG_COPIES = N_SEG * SEG_PIECES // WAVE  # async copies a lane issues per tile
    # gate inputs, 16 B pieces a token: post, comb rows 0..3, pre
    GV_PIECES = (5 if has_post else 0) + (0 if identity_pre else 1)
    GV_COPIES = -(-TM * GV_PIECES // WAVE)
    GV_W = TM * GV_ROW
    RED_W = TM * PSLOT * 4  # a compute wave's reduction slot
    X1_CODES = TM * WCOLS * 2  # x1, then the norm; FP8 codes after it
    X1_W = X1_CODES + TM * WCOLS  # a compute wave's x1 slot
    PART_ITEMS = TM * N_PART
    # partial copies after the cluster barrier: the 16 workgroups' slots
    # 24..27 of each token (RMS sums), and of token p the full rows (gates)
    PC_W = SPLIT * TM * 16
    PC_COPIES = SPLIT * TM // WAVE
    GR_W = SPLIT * PSLOT * 4
    GR_COPIES = SPLIT * PSLOT * 4 // 16 // WAVE
    X_COPIES = PC_COPIES + GR_COPIES + GV_COPIES  # exchange copies a tile
    PART_ITERS = -(-PART_ITEMS // WAVE)
    ROW_R = N_STREAMS * H * 2  # residual row bytes
    ROW_Y = H * 2
    NG = H // 32
    MX = quant == "mx"
    F32, I32, I64, BF16 = fx.Float32, fx.Int32, fx.Int64, fx.BFloat16
    name = kernel_name(H, has_post, identity_pre, quant, sinkhorn)

    @fx.struct
    class Smem:
        stage: fx.Array[fx.Int32, STAGES * CG * STAGE_W // 4, 16]
        gv: fx.Array[fx.Int32, STAGES * GV_W // 4, 16]
        red: fx.Array[fx.Float32, 2 * CG * RED_W // 4, 16]
        x1: fx.Array[fx.Int32, STAGES * CG * X1_W // 4, 16]
        pc: fx.Array[fx.Float32, STAGES * PC_W // 4, 16]
        gr: fx.Array[fx.Float32, STAGES * GR_W // 4, 16]

    def unpack(words):
        """bf16 pairs (i32 words) -> fp32 values, element 2k = low half of word k."""
        out = []
        for w in words:
            out.append((w << I32(16)).bitcast(F32))
            out.append((w & I32(-65536)).bitcast(F32))
        return out

    def words_of(vecs):
        """i32x4 vectors -> their i32 words"""
        return [fx.Vector(v)[k] for v in vecs for k in range_constexpr(4)]

    def pack(vals):
        """fp32 values -> bf16 (RNE) pair words"""
        v = fx.Vector.from_elements(vals, F32).to(BF16).bitcast(I32)
        return [v[k] for k in range_constexpr(len(vals) // 2)]

    def vec4(words, k):
        return fx.Vector.from_elements(words[4 * k : 4 * k + 4], I32)

    def bf16x16(words):
        return fx.Vector.from_elements(words, I32).bitcast(BF16)

    def fma(a, b, c):
        return F32(fx.fma(F32(a), F32(b), F32(c)))

    def rcp(x):
        return F32(rocdl.rcp(T.f32, F32(x)))

    def wmma(a, b, acc):
        # Raw ROCDL: v_wmma_f32_16x16x32_bf16 on register operands that are
        # already in the WMMA lane layout (fx.gemm's atoms expect tiles).
        return fx.Vector(
            rocdl.wmma_f32_16x16x32_bf16_(
                T.vec(8, T.f32), a.ir_value(), b.ir_value(), acc.ir_value()
            )
        )

    def sigmoid(x):
        return rcp(F32(1.0) + fmath.exp(F32(0.0) - x))

    def copy16(src, dst, cpol=0):
        # Raw ROCDL: per-lane 16 B async global -> LDS copy; fx.copy's tile
        # atoms do not take per-lane byte addresses.
        rocdl.global_load_async_to_lds_b128(
            create_llvm_ptr(src, address_space=1),
            create_llvm_ptr(dst, address_space=3),
            0,
            aux=ir.IntegerAttr.get(ir.IntegerType.get_signless(32), cpol),
        )

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def mega_mhc_gfx1250_kernel(
        residual: fx.Int64,  # (T, 4, H) bf16
        sublayer: fx.Int64,  # (T, H) bf16           [has_post]
        post_mix: fx.Int64,  # (T, 4) fp32           [has_post]
        comb_mix: fx.Int64,  # (T, 4, 4) fp32 [h][j] [has_post]
        pre_mix: fx.Int64,  # (T, 4) fp32           [not identity_pre]
        fn: fx.Int64,  # HIP Mega-MHC pack (H/32, 4, 3, 4, 16, 8) bf16
        hc_scale: fx.Int64,  # (3,) fp32
        hc_base: fx.Int64,  # (24,) fp32
        norm_w: fx.Int64,  # (H,) bf16
        residual_out: fx.Int64,  # (T, 4, H) bf16       [has_post]
        out: fx.Int64,  # (T, H) bf16 norm
        out_q: fx.Int64,  # (T, H) fp8 codes    [mx]
        out_s: fx.Int64,  # (T, H/32) e8m0      [mx]
        post_out: fx.Int64,  # (T, 4) fp32
        comb_out: fx.Int64,  # (T, 16) fp32
        pre_out: fx.Int64,  # (T, 4) fp32
        partials: fx.Int64,  # (n_tiles, 16, TM, 32) fp32
        n_tok: fx.Int32,
        n_tiles: fx.Int32,
        n_cl: fx.Int32,
        rms_eps: fx.Float32,
        hc_pre_eps: fx.Float32,
        hc_sinkhorn_eps: fx.Float32,
        hc_post_mult: fx.Float32,
        norm_eps: fx.Float32,
    ):
        tid = I32(gpu.thread_id("x"))
        lane = tid % WAVE
        wave = uni(tid // WAVE)
        row = lane % 16
        half = lane // 16
        bid = I32(gpu.block_id("x"))
        # column split = position in the cluster: the launch groups each 16
        # consecutive workgroups into one (16, 1, 1) cluster
        p = bid % SPLIT
        cid = bid // SPLIT
        is_c = wave < CG
        is_x = wave == XW

        lds = fx.SharedAllocator().allocate(Smem).peek()
        stage_lds = I32(fx.ptrtoint(lds.stage.ptr))
        gv_lds = I32(fx.ptrtoint(lds.gv.ptr))
        red_lds = I32(fx.ptrtoint(lds.red.ptr))
        x1_lds = I32(fx.ptrtoint(lds.x1.ptr))
        pc_lds = I32(fx.ptrtoint(lds.pc.ptr))
        gr_lds = I32(fx.ptrtoint(lds.gr.ptr))

        nt = n_tok
        last_tok = nt - 1
        rs_rout = rsrc(residual_out, nt * ROW_R)
        rs_out = rsrc(out, nt * ROW_Y)
        rs_q = rsrc(out_q, nt * H)
        rs_s = rsrc(out_s, nt * NG)
        rs_posto = rsrc(post_out, nt * 16)
        rs_combo = rsrc(comb_out, nt * 64)
        rs_preo = rsrc(pre_out, nt * 16)
        rs_part = rsrc(partials, n_tiles * (SPLIT * TM * PSLOT * 4))
        rs_fn = rsrc(fn, H * N_STREAMS * N_MIX * 4)
        rs_w = rsrc(norm_w, H * 2)
        rs_sc = rsrc(hc_scale, 12)
        rs_base = rsrc(hc_base, N_MIX * 4)

        # compute wave: first column of its 32; this lane's 16
        colw = p * COLS + wave * WCOLS
        lane_col = colw + half * 16

        def issue_stage(tile, slot):
            """Compute wave: async copies of a tile's rows into its ring slot."""
            sbase = I64(stage_lds) + I64((slot * CG + wave) * STAGE_W)
            piece = lane % SEG_PIECES
            for k in range_constexpr(SEG_COPIES):
                lseg = (k * WAVE) // SEG_PIECES  # first row of this copy
                seg = lseg + lane // SEG_PIECES
                r = seg % TM
                tok = I64(fx.min(tile * TM + r, last_tok))
                if fx.const_expr(lseg // TM < N_STREAMS):
                    src = (
                        residual
                        + tok * ROW_R
                        + I64((lseg // TM) * H * 2 + colw * 2 + piece * 16)
                    )
                else:
                    src = sublayer + tok * ROW_Y + I64(colw * 2 + piece * 16)
                copy16(src, sbase + I64(seg * SEG + piece * 16))

        def issue_gv(tile, slot):
            """Exchange wave: async copies of a tile's gate inputs."""
            gbase = I64(gv_lds) + I64(slot * GV_W)
            for k in range_constexpr(GV_COPIES):
                idx = k * WAVE + lane
                live = idx < TM * GV_PIECES
                tr = live.select(idx // GV_PIECES, I32(TM - 1))
                q = live.select(idx % GV_PIECES, I32(GV_ROW // 16 - 1))
                tok = I64(fx.min(tile * TM + tr, last_tok))
                # 6 of the 8 pieces of a row are used; dead lanes write the
                # unused last piece of the last row
                if fx.const_expr(has_post):
                    src = (q == 0).select(
                        post_mix + tok * 16, comb_mix + tok * 64 + I64((q - 1) * 16)
                    )
                    if fx.const_expr(not identity_pre):
                        src = (q == 5).select(pre_mix + tok * 16, src)
                    src = live.select(src, post_mix)
                else:
                    src = live.select(pre_mix + tok * 16, pre_mix)
                copy16(src, gbase + I64(tr * GV_ROW + q * 16))

        # ------------------------------------------------------------ compute
        def load_fn():
            """This wave's 12 B operands (stream j, operand o) into VGPRs."""
            ops = []
            for j in range_constexpr(N_STREAMS):
                for o in range_constexpr(N_FN_OPS):
                    off = (
                        ((p * CG + wave) * N_STREAMS + j) * N_FN_OPS + o
                    ) * OP_BYTES + (half * 32 + row) * 16
                    ops.append(
                        words_of(
                            [bld(rs_fn, off, 0, V4I), bld(rs_fn, off + 256, 0, V4I)]
                        )
                    )
            return ops

        def main_pass(tile, slot, par, fn_ops):
            sb = stage_lds + (slot * CG + wave) * STAGE_W
            gvb = gv_lds + slot * GV_W + row * GV_ROW

            def staged(s):
                off = (s * TM + row) * SEG + half * 32
                return words_of(
                    [
                        lds_ld(sb, off, V4I, align=16),
                        lds_ld(sb, off + 16, V4I, align=16),
                    ]
                )

            if fx.const_expr(has_post):
                post_v = fx.Vector(lds_ld(gvb, 0, V4F, align=16))
                comb_v = [
                    fx.Vector(lds_ld(gvb, (1 + h) * 16, V4F, align=16))
                    for h in range_constexpr(N_STREAMS)
                ]
            if fx.const_expr(not identity_pre):
                pre_v = fx.Vector(
                    lds_ld(gvb, (5 if has_post else 0) * 16, V4F, align=16)
                )

            acc0 = fx.Vector.filled(8, 0.0, F32)
            acc1 = fx.Vector.filled(8, 0.0, F32)
            sq = F32(0.0)
            r_in = [staged(s) for s in range_constexpr(N_STREAMS)]
            if fx.const_expr(has_post):
                yv = unpack(staged(N_STREAMS))
            xl = None
            xw = None
            # one stream at a time: R'_j, its store, square sum, x1 term, WMMAs
            for j in range_constexpr(N_STREAMS):
                if fx.const_expr(has_post):
                    el = [yv[e] * F32(post_v[j]) for e in range_constexpr(16)]
                    for h in range_constexpr(N_STREAMS):
                        rh = unpack(r_in[h])
                        el = [
                            fma(F32(comb_v[h][j]), rh[e], el[e])
                            for e in range_constexpr(16)
                        ]
                    wj = pack(el)
                    # R'_j replaces R_j in the ring slot (all of R is in VGPRs)
                    for k in range_constexpr(2):
                        lds_st(
                            sb,
                            (j * TM + row) * SEG + half * 32 + k * 16,
                            vec4(wj, k),
                            align=16,
                        )
                else:
                    wj = r_in[j]
                rj = unpack(wj)
                for e in range_constexpr(16):
                    sq = fma(rj[e], rj[e], sq)
                if fx.const_expr(identity_pre):
                    if fx.const_expr(j == 0):
                        xw = wj
                elif fx.const_expr(j == 0):
                    xl = [rj[e] * F32(pre_v[0]) for e in range_constexpr(16)]
                else:
                    xl = [fma(F32(pre_v[j]), rj[e], xl[e]) for e in range_constexpr(16)]
                a_op = bf16x16(wj)
                acc0 = wmma(a_op, bf16x16(fn_ops[j * N_FN_OPS]), acc0)
                acc0 = wmma(a_op, bf16x16(fn_ops[j * N_FN_OPS + 1]), acc0)
                acc1 = wmma(a_op, bf16x16(fn_ops[j * N_FN_OPS + 2]), acc1)
            if fx.const_expr(has_post):
                # R' rows back from LDS, stored 64 contiguous bytes a row
                for k in range_constexpr(N_STREAMS * TM * 4 // WAVE):
                    seg = (k * WAVE + lane) // 4
                    piece = lane % 4
                    bst(
                        lds_ld(sb, seg * SEG + piece * 16, V4I, align=16),
                        rs_rout,
                        (tile * TM + seg % TM) * ROW_R + colw * 2 + piece * 16,
                        (k * WAVE // 4 // TM) * H * 2,
                    )
            if fx.const_expr(not identity_pre):
                xw = pack(xl)
            xf = unpack(xw)
            sqx = F32(0.0)
            for e in range_constexpr(16):
                sqx = fma(xf[e], xf[e], sqx)
            x1b = x1_lds + (slot * CG + wave) * X1_W + row * (WCOLS * 2)
            for k in range_constexpr(2):
                lds_st(x1b, half * 32 + k * 16, vec4(xw, k), align=16)

            # reduction slot: acc lane l holds mix n = l % 16 of tokens
            # (l // 16) * 8 + i; rows 16..23 are hi in N 0..7, lo in N 8..15
            sq = sq + sq.shuffle_xor(16, WAVE)
            sqx = sqx + sqx.shuffle_xor(16, WAVE)
            red_w = red_lds + (par * CG + wave) * RED_W
            for i in range_constexpr(8):
                lds_st(red_w, ((half * 8 + i) * PSLOT + row) * 4, acc0[i])
            hl = [
                F32(acc1[i]) + F32(acc1[i]).shuffle_xor(8, WAVE)
                for i in range_constexpr(8)
            ]
            if row < 8:
                for i in range_constexpr(8):
                    lds_st(red_w, ((half * 8 + i) * PSLOT + 16 + row) * 4, hl[i])
            if half == 0:
                lds_st(red_w, (row * PSLOT + 24) * 4, sq)
                lds_st(red_w, (row * PSLOT + 25) * 4, sqx)

        def finish(tile, slot, w_words):
            """RMS norm (and MXFP8) of this wave's columns of a finished tile."""
            pcb = pc_lds + slot * PC_W + row * 16 + 4  # slot 25 of (q, row)
            ssx = F32(lds_ld(pcb, 0, T.f32))
            for q in range_constexpr(1, SPLIT):
                ssx = ssx + F32(lds_ld(pcb, q * TM * 16, T.f32))
            rstd_x = fmath.rsqrt(ssx * F32(1.0 / H) + norm_eps)
            x1w = x1_lds + (slot * CG + wave) * X1_W
            x1b = x1w + row * (WCOLS * 2)
            xf = unpack(
                words_of(
                    [
                        lds_ld(x1b, half * 32 + k * 16, V4I, align=16)
                        for k in range_constexpr(2)
                    ]
                )
            )
            wf = unpack(w_words)
            ow = pack([(xf[e] * rstd_x) * wf[e] for e in range_constexpr(16)])
            # the norm (and codes) replace x1 in its slot, then leave a row
            # (64 B norm, 32 B codes) at a time
            for k in range_constexpr(2):
                lds_st(x1b, half * 32 + k * 16, vec4(ow, k), align=16)
            if fx.const_expr(MX):
                of = unpack(ow)
                am = fx.absf(of[0])
                for e in range_constexpr(1, 16):
                    am = fx.max(am, fx.absf(of[e]))
                am = fx.max(am, am.shuffle_xor(16, WAVE))
                bits = (fx.max(am, F32(1e-10)) / F32(FP8_MAX)).bitcast(I32)
                ex = ((bits >> I32(23)) & I32(255)) + (
                    (bits & I32(0x7FFFFF)) != I32(0)
                ).select(I32(1), I32(0))
                ex = fx.max(fx.min(ex, I32(254)), I32(1))
                inv = ((I32(254) - ex) << I32(23)).bitcast(F32)
                cl = [
                    fx.min(fx.max(of[e] * inv, F32(-FP8_MAX)), F32(FP8_MAX))
                    for e in range_constexpr(16)
                ]
                qw = []
                for k in range_constexpr(4):
                    lo = rocdl.cvt_pk_fp8_f32(
                        T.i32,
                        cl[4 * k].ir_value(),
                        cl[4 * k + 1].ir_value(),
                        I32(0).ir_value(),
                        False,
                    )
                    qw.append(
                        I32(
                            rocdl.cvt_pk_fp8_f32(
                                T.i32,
                                cl[4 * k + 2].ir_value(),
                                cl[4 * k + 3].ir_value(),
                                lo,
                                True,
                            )
                        )
                    )
                lds_st(
                    x1w,
                    X1_CODES + row * WCOLS + half * 16,
                    fx.Vector.from_elements(qw, I32),
                    align=16,
                )
                if half == 0:
                    bst(ex.to(fx.Int8), rs_s, (tile * TM + row) * NG + colw // 32, 0)
            for k in range_constexpr(TM * WCOLS * 2 // 16 // WAVE):
                rr = (k * WAVE + lane) // 4
                piece = lane % 4
                bst(
                    lds_ld(x1w, rr * (WCOLS * 2) + piece * 16, V4I, align=16),
                    rs_out,
                    (tile * TM + rr) * ROW_Y + colw * 2 + piece * 16,
                    0,
                )
            if fx.const_expr(MX):
                rr = lane // 2
                piece = lane % 2
                bst(
                    lds_ld(x1w, X1_CODES + rr * WCOLS + piece * 16, V4I, align=16),
                    rs_q,
                    (tile * TM + rr) * H + colw + piece * 16,
                    0,
                )

        # ----------------------------------------------------------- exchange
        def exchange(tile, slot, par):
            """Partial rows of a tile -> cluster barrier -> async copies of
            the cluster's partials for the finish and the gates."""
            red_s = red_lds + par * CG * RED_W
            part_tile = (tile * SPLIT + p) * (TM * PSLOT * 4)
            for it in range_constexpr(PART_ITERS):
                idx = lane + it * WAVE
                live = idx < PART_ITEMS
                idx = live.select(idx, I32(0))
                tr = idx // N_PART
                pslot = idx % N_PART
                base = (tr * PSLOT + pslot) * 4
                tot = F32(lds_ld(red_s, base, T.f32))
                for gg in range_constexpr(1, CG):
                    tot = tot + F32(lds_ld(red_s, gg * RED_W + base, T.f32))
                if live:
                    bst(tot, rs_part, part_tile + base, 0, CPOL_DEV)
            # Raw s_wait_storecnt / cluster barrier: retire this wave's
            # device-scope stores, then one signal per workgroup; only this
            # wave waits, the other waves keep going.
            rocdl.s_wait_storecnt(0)
            rocdl.s_barrier_signal(CLUSTER_BARRIER)
            rocdl.s_barrier_wait(CLUSTER_BARRIER)
            tile_part = partials + I64(tile * (SPLIT * TM * PSLOT * 4))
            for k in range_constexpr(PC_COPIES):
                idx = k * WAVE + lane  # (q, token)
                copy16(
                    tile_part + I64(idx * (PSLOT * 4) + 24 * 4),
                    I64(pc_lds) + I64(slot * PC_W + idx * 16),
                    CPOL_DEV,
                )
            for k in range_constexpr(GR_COPIES):
                idx = k * WAVE + lane  # (q, 16 B piece) of token p
                q = idx // (PSLOT * 4 // 16)
                piece = idx % (PSLOT * 4 // 16)
                copy16(
                    tile_part + I64((q * TM + p) * (PSLOT * 4) + piece * 16),
                    I64(gr_lds) + I64(slot * GR_W + idx * 16),
                    CPOL_DEV,
                )

        # --------------------------------------------------------------- gates
        def gates(tile, slot):
            """pre / post / comb of token p of a tile: lane % 16 = comb element
            (e // 4, e % 4), pre / post j = e % 4."""
            e = lane % 16
            j4 = lane % 4
            tok_g = tile * TM + p
            grb = gr_lds + slot * GR_W

            def gsum(sl):
                v = F32(lds_ld(grb, sl * 4, T.f32))
                for q in range_constexpr(1, SPLIT):
                    v = v + F32(lds_ld(grb, (q * PSLOT + sl) * 4, T.f32))
                return v

            m_pre = gsum(j4)
            m_post = gsum(4 + j4)
            m_comb = gsum(8 + e)
            m_sq = gsum(24)
            rstd = fmath.rsqrt(m_sq * F32(1.0 / (N_STREAMS * H)) + rms_eps)
            s0 = F32(bld(rs_sc, 0, 0, T.f32))
            s1 = F32(bld(rs_sc, 4, 0, T.f32))
            s2 = F32(bld(rs_sc, 8, 0, T.f32))
            b_pre = F32(bld(rs_base, j4 * 4, 0, T.f32))
            b_post = F32(bld(rs_base, (4 + j4) * 4, 0, T.f32))
            b_comb = F32(bld(rs_base, (8 + e) * 4, 0, T.f32))
            pre_n = sigmoid((m_pre * rstd) * s0 + b_pre) + hc_pre_eps
            post_n = sigmoid((m_post * rstd) * s1 + b_post) * hc_post_mult
            eps = hc_sinkhorn_eps

            def rsum(v):  # over the 4 lanes of a row (last dim)
                v = v + v.shuffle_xor(1, WAVE)
                return v + v.shuffle_xor(2, WAVE)

            def csum(v):  # over the 4 lanes of a column (dim -2)
                v = v + v.shuffle_xor(4, WAVE)
                return v + v.shuffle_xor(8, WAVE)

            a = (m_comb * rstd) * s2 + b_comb
            mx = fx.max(a, a.shuffle_xor(1, WAVE))
            mx = fx.max(mx, mx.shuffle_xor(2, WAVE))
            ex_a = fmath.exp(a - mx)
            pm = ex_a * rcp(rsum(ex_a)) + eps
            pm = pm * rcp(csum(pm) + eps)
            for _ in range_constexpr(sinkhorn - 1):
                pm = pm * rcp(rsum(pm) + eps)
                pm = pm * rcp(csum(pm) + eps)
            live_g = tok_g < n_tok
            if live_g & (lane < 16):
                bst(pm, rs_combo, tok_g * 64 + e * 4, 0)
            if live_g & (lane < 4):
                bst(pre_n, rs_preo, tok_g * 16 + j4 * 4, 0)
                bst(post_n, rs_posto, tok_g * 16 + j4 * 4, 0)

        # ---------------------------------------------------------- schedule
        # Iteration n of this cluster handles tile cid + n * n_cl. Compute
        # waves run main(n) before the barrier, the exchange wave exchange(n)
        # after it; finish(n - 2) and gates(n - 2) read the partials copied
        # in during iteration n - 1, so no global round trip of the exchange
        # is on their path. Ring slots: n % STAGES (inputs, gate inputs, x1,
        # partial copies), n % 2 (reduction). Rows past the end clamp to the
        # last token, so prefetching past the last tile is harmless.
        # The s_wait_asynccnt counts rely on ASYNCcnt retiring copies in issue
        # order (the exchange wave mixes default and device-scope copies).
        n_my = (n_tiles - 1 - cid) // n_cl + 1
        if is_c:
            for k in range_constexpr(STAGES - 1):
                issue_stage(cid + k * n_cl, k)
        if is_x:
            for k in range_constexpr(STAGES):
                issue_gv(cid + k * n_cl, k)
            # Raw s_wait_asynccnt: fx does not model the async counter;
            # async copies retire in order.
            rocdl.s_wait_asynccnt(GV_COPIES)
        gpu.barrier()
        # Loop invariants in VGPRs: B operands and norm weights of a compute
        # wave's columns (the other waves load and ignore them).
        fn_ops = load_fn()
        w_words = words_of(
            [bld(rs_w, lane_col * 2 + k * 16, 0, V4I) for k in range_constexpr(2)]
        )

        for n_ix in range(0, n_my + 2, 1):
            n = i32(n_ix)
            tile = cid + n * n_cl
            slot = n % STAGES
            par = n % 2
            if is_c & (n < n_my):
                issue_stage(tile + (STAGES - 1) * n_cl, (n + STAGES - 1) % STAGES)
                rocdl.s_wait_asynccnt((STAGES - 1) * SEG_COPIES)
                main_pass(tile, slot, par, fn_ops)
            gpu.barrier()
            done = tile - 2 * n_cl
            done_slot = (n + 1) % STAGES  # (n - 2) % STAGES
            if is_c:
                if n >= 2:
                    finish(done, done_slot, w_words)
            elif is_x:
                if n < n_my:
                    # gate inputs of tile n + STAGES into the slot tile n
                    # used (read before the barrier)
                    issue_gv(tile + STAGES * n_cl, slot)
                    exchange(tile, slot, par)
                    # gate inputs of n + 2 and partials of n - 1 complete
                    # before the next barrier
                    rocdl.s_wait_asynccnt(X_COPIES)
                else:
                    rocdl.s_wait_asynccnt(0)
            else:
                if n >= 2:
                    gates(done, done_slot)
        rocdl.s_wait_asynccnt(0)

    @flyc.jit
    def launch(
        residual: fx.Int64,
        sublayer: fx.Int64,
        post_mix: fx.Int64,
        comb_mix: fx.Int64,
        pre_mix: fx.Int64,
        fn: fx.Int64,
        hc_scale: fx.Int64,
        hc_base: fx.Int64,
        norm_w: fx.Int64,
        residual_out: fx.Int64,
        out: fx.Int64,
        out_q: fx.Int64,
        out_s: fx.Int64,
        post_out: fx.Int64,
        comb_out: fx.Int64,
        pre_out: fx.Int64,
        partials: fx.Int64,
        n_tok: fx.Int32,
        n_tiles: fx.Int32,
        n_cl: fx.Int32,
        rms_eps: fx.Float32,
        hc_pre_eps: fx.Float32,
        hc_sinkhorn_eps: fx.Float32,
        hc_post_mult: fx.Float32,
        norm_eps: fx.Float32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        mega_mhc_gfx1250_kernel(
            residual,
            sublayer,
            post_mix,
            comb_mix,
            pre_mix,
            fn,
            hc_scale,
            hc_base,
            norm_w,
            residual_out,
            out,
            out_q,
            out_s,
            post_out,
            comb_out,
            pre_out,
            partials,
            n_tok,
            n_tiles,
            n_cl,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult,
            norm_eps,
            value_attrs={"rocdl.cluster_dims": f"{SPLIT},1,1"},
        ).launch(
            grid=(fx.Int64(n_cl) * SPLIT, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            cluster=(SPLIT, 1, 1),
        )

    return launch
