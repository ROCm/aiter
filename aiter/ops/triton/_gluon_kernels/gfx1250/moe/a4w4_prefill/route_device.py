# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 single-launch MoE routing: sigmoid(+bias) top-k, renorm, expert sort and ExptData in one kernel.

Bit-identical to the Triton ``routing(score_mode="sigmoid")`` path. A persistent grid (<= co-resident workgroups):
  A  each program selects the top-k of its contiguous rows, keeps them in LDS and builds a per-expert row bitmask
     (atomic OR is order-free, so the counts are deterministic); it publishes its expert counts;
  B  each program scans its slice of experts over all programs' counts (program order), sums the earlier slices'
     totals (one vector read), and writes Hist / offsets / tile map and every program's gate base for its slice;
  C  each program places its gates at base + earlier rows of its own (token order within an expert).
No grid barrier: every cross-program value carries a valid bit and moves through device-scope atomics; a reader
polls (bounded, error bit on timeout) and clears it, so the scratch is zero again after each launch.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.extra.hip import libdevice as hip_libdevice
from aiter.ops.triton._triton_kernels.quant.quant import (
    _mxfp4_ceil_scale_from_amax,
)


@gluon.jit
def _add(a, b):
    return a + b


@gluon.jit
def _popc(x):
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    return ((x * 0x01010101) >> 24).to(gl.int32)


@gluon.jit
def _pk(ws, jj, s: gl.constexpr):
    return gl.sum(gl.where(jj[None, :] == s, ws, 0.0), axis=1)


@gluon.jit
def _renorm_sum(ws, jj, TREE: gl.constexpr):
    """Row sums of ws [R, 16] in the pairwise order of Triton's tl.sum (0: BLOCK_M 1, 1: BLOCK_M 32 + bias, 2/3: BLOCK_M 32 fp32/bf16)."""
    if TREE == 3:
        h0 = ((_pk(ws, jj, 0) + _pk(ws, jj, 2)) + (_pk(ws, jj, 4) + _pk(ws, jj, 6))) + (
            (_pk(ws, jj, 1) + _pk(ws, jj, 3)) + (_pk(ws, jj, 5) + _pk(ws, jj, 7))
        )
        h1 = (
            (_pk(ws, jj, 8) + _pk(ws, jj, 10)) + (_pk(ws, jj, 12) + _pk(ws, jj, 14))
        ) + ((_pk(ws, jj, 9) + _pk(ws, jj, 11)) + (_pk(ws, jj, 13) + _pk(ws, jj, 15)))
        return h0 + h1
    if TREE == 2:
        q0 = (_pk(ws, jj, 0) + _pk(ws, jj, 2)) + (_pk(ws, jj, 1) + _pk(ws, jj, 3))
        q1 = (_pk(ws, jj, 4) + _pk(ws, jj, 6)) + (_pk(ws, jj, 5) + _pk(ws, jj, 7))
        q2 = (_pk(ws, jj, 8) + _pk(ws, jj, 10)) + (_pk(ws, jj, 9) + _pk(ws, jj, 11))
        q3 = (_pk(ws, jj, 12) + _pk(ws, jj, 14)) + (_pk(ws, jj, 13) + _pk(ws, jj, 15))
        return (q0 + q2) + (q1 + q3)
    if TREE == 0:
        a0 = _pk(ws, jj, 0) + _pk(ws, jj, 8)
        a1 = _pk(ws, jj, 1) + _pk(ws, jj, 9)
        a2 = _pk(ws, jj, 2) + _pk(ws, jj, 10)
        a3 = _pk(ws, jj, 3) + _pk(ws, jj, 11)
        a4 = _pk(ws, jj, 4) + _pk(ws, jj, 12)
        a5 = _pk(ws, jj, 5) + _pk(ws, jj, 13)
        a6 = _pk(ws, jj, 6) + _pk(ws, jj, 14)
        a7 = _pk(ws, jj, 7) + _pk(ws, jj, 15)
    else:
        a0 = _pk(ws, jj, 0) + _pk(ws, jj, 1)
        a1 = _pk(ws, jj, 2) + _pk(ws, jj, 3)
        a2 = _pk(ws, jj, 4) + _pk(ws, jj, 5)
        a3 = _pk(ws, jj, 6) + _pk(ws, jj, 7)
        a4 = _pk(ws, jj, 8) + _pk(ws, jj, 9)
        a5 = _pk(ws, jj, 10) + _pk(ws, jj, 11)
        a6 = _pk(ws, jj, 12) + _pk(ws, jj, 13)
        a7 = _pk(ws, jj, 14) + _pk(ws, jj, 15)
    b0 = a0 + a4
    b1 = a1 + a5
    b2 = a2 + a6
    b3 = a3 + a7
    return (b0 + b2) + (b1 + b3)


@gluon.jit
def _topk_from_candidates(
    k64,
    cand,
    ci,
    cnt_l,
    lane_inc,
    ii3,
    s_cand,
    s_top,
    R: gl.constexpr,
    K: gl.constexpr,
    CAPX: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """The K largest of at most CAPX candidate keys per row, in column order: [R, K] in the L16 layout."""
    L16: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [NUM_WARPS, 1], [1, 0])
    LC: gl.constexpr = gl.BlockedLayout(
        [1, CAPX // 32], [1, 32], [NUM_WARPS, 1], [1, 0]
    )
    L3R: gl.constexpr = gl.BlockedLayout(
        [1, CAPX // 32, 32], [1, 32, 1], [NUM_WARPS, 1, 1], [2, 1, 0]
    )
    jb = gl.arange(0, 32, layout=gl.SliceLayout(0, gl.SliceLayout(1, L3R)))
    cidx = gl.arange(0, CAPX, layout=gl.SliceLayout(0, LC))
    # compact the candidates (column order) into LDS, then rank them
    slot = (lane_inc - cnt_l)[:, :, None] + gl.associative_scan(ci, 2, _add) - ci
    dst = gl.where(cand, slot, CAPX + ii3)
    # each warp owns its rows of s_cand: in-order LDS within a wave, no CTA barrier needed
    s_cand.scatter(gl.reshape(k64, [R, 1024]), gl.reshape(dst, [R, 1024]), 1)
    ncr = gl.convert_layout(gl.sum(cnt_l, axis=1), gl.SliceLayout(1, LC))
    ncb = gl.convert_layout(ncr, gl.SliceLayout(1, gl.SliceLayout(1, L3R)))
    ck = gl.where(cidx[None, :] < ncr[:, None], s_cand.slice(0, CAPX, 1).load(LC), 0)
    # rank of each candidate = number of larger keys (all candidates broadcast from LDS, 32 at a time)
    cki = gl.convert_layout(ck, gl.SliceLayout(2, L3R))
    gtc = gl.zeros([R, CAPX], gl.int32, gl.SliceLayout(2, L3R))
    for hh in gl.static_range(CAPX // 32):
        ckj = s_cand.slice(hh * 32, 32, 1).load(gl.SliceLayout(1, L3R))
        ckj = gl.where((hh * 32 + jb)[None, :] < ncb[:, None], ckj, 0)
        gtc += gl.sum((ckj[:, None, :] > cki[:, :, None]).to(gl.int32), axis=2)
    # the K winners in column order (candidates are in column order) -> LDS slots 0..K-1
    sel = gl.convert_layout(((gtc < K) & (cki != 0)).to(gl.int32), LC)
    slot_c = gl.associative_scan(sel, 1, _add) - sel
    s_top.scatter(ck, gl.where(sel != 0, slot_c, K + cidx[None, :]), 1)
    return s_top.slice(0, K, 1).load(L16)


@gluon.jit
def routing_sigmoid_gluon(
    X,  # [T, E] logits (fp32 / bf16)
    stride_x,
    Bias,  # [E] fp32 (dummy when HAS_BIAS is False)
    TopkIds,  # [T, K] int16
    Hist,  # [E] int32
    TokenOffsRaw,  # [E + 1] int32
    TokenOffsPad,  # [E + 1] int32 (tile offsets)
    BlockPidMap,  # [max_n_tiles] int32
    GatherIndx,  # [T * K] int32 / int16 (uint16 bits)
    ScatterIndx,  # [T * K]
    GateScal,  # [T * K] logits dtype
    BlkCnt,  # [n_prog, EP] int32 scratch: per-program expert counts
    Base,  # [n_prog, EP] int32 scratch: first output row of program p's gates of expert e
    Flag,  # [n_prog] int64 scratch: published slice totals (zero between calls)
    Sync,  # [4] int32: Sync[3] = error bits of timed-out polls
    T,
    rows_per_prog,
    max_n_tiles,
    max_iter,
    E: gl.constexpr,
    EP: gl.constexpr,  # next_pow2(E)
    K: gl.constexpr,
    HAS_BIAS: gl.constexpr,
    ROUND_W: gl.constexpr,  # unbiased weights rounded to the logits dtype before renorm (Triton bias path)
    TREE: gl.constexpr,  # renorm sum order of the matching Triton layout (see _renorm_sum)
    ROUTED_SCALING: gl.constexpr,
    BLOCK_M_LOG2: gl.constexpr,
    R: gl.constexpr,  # rows per phase-A tile
    RPP_PAD: gl.constexpr,  # >= rows_per_prog, power of two, >= R
    GP: gl.constexpr,  # next_pow2(n_prog)
    EPB: gl.constexpr,  # experts per program in phase B (power of two, GP * EPB covers EP)
    NUM_WARPS: gl.constexpr,
    LB_T0: gl.constexpr,
    LB_T1: gl.constexpr,
    LB_W0: gl.constexpr,
    CAP: gl.constexpr = 64,
    LOW_ID_TIES: gl.constexpr = False,  # equal scores: keep the lower expert id (torch.topk)
    Hidden=None,  # [T, QD] bf16 activations to quantize per row to MXFP8 (QUANT_X)
    stride_h=0,
    HiddenQ=None,  # [T, QD] fp8 e4m3
    HiddenS=None,  # [T, QD // 32] uint8 e8m0
    QD: gl.constexpr = 0,
    QUANT_X: gl.constexpr = False,  # also quantize this program's rows (dynamic_mxfp8_quant scale, as downcast_to_mxfp8_rows)
):
    gl.static_assert(K == 16)
    # Expert id in the low 16 key bits, inverted when lower ids win ties.
    ID_XOR: gl.constexpr = 0xFFFF if LOW_ID_TIES else 0
    gl.static_assert(EP <= 1024)  # phase A holds a row as 32 lanes x 32 columns
    VALID: gl.constexpr = 1 << 30
    pid = gl.program_id(0)
    n_prog = gl.num_programs(0)
    NWORDS: gl.constexpr = (RPP_PAD + 31) // 32
    x_ty: gl.constexpr = X.dtype.element_ty
    out_ty: gl.constexpr = GateScal.dtype.element_ty
    idx_ty: gl.constexpr = GatherIndx.dtype.element_ty

    L16: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [NUM_WARPS, 1], [1, 0])
    L3: gl.constexpr = gl.BlockedLayout(
        [1, 1, 1], [1, 2, 16], [NUM_WARPS, 1, 1], [2, 1, 0]
    )
    L1: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    LB: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [NUM_WARPS, 1], [1, 0])
    SH1: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    SH2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])

    s_mask = gl.allocate_shared_memory(gl.uint32, [NWORDS * EP], SH1)
    s_cnt = gl.allocate_shared_memory(gl.int32, [NWORDS * EP], SH1)
    s_col = gl.allocate_shared_memory(gl.int32, [RPP_PAD * K], SH1)
    s_w = gl.allocate_shared_memory(gl.float32, [RPP_PAD * K], SH1)
    s_base = gl.allocate_shared_memory(gl.int32, [EP], SH1)

    r0 = pid * rows_per_prog
    n_my = gl.minimum(gl.maximum(T - r0, 0), rows_per_prog)

    # zero the row bitmasks
    s_mask.store(gl.zeros([NWORDS * EP], gl.uint32, L1))
    gl.barrier()

    # ---------------- phase A: top-k per row ----------------
    # [R, lane, 32]: lane l holds columns 32l..32l+31, so lane-major order is column order
    L3X: gl.constexpr = gl.BlockedLayout(
        [1, 1, 32], [1, 32, 1], [NUM_WARPS, 1, 1], [2, 1, 0]
    )
    s_cand = gl.allocate_shared_memory(gl.uint64, [R, 2 * CAP], SH2)
    s_top = gl.allocate_shared_memory(gl.uint64, [R, 2 * CAP], SH2)
    lane3 = gl.arange(0, 32, layout=gl.SliceLayout(0, gl.SliceLayout(2, L3X)))[
        None, :, None
    ]
    ii3 = gl.arange(0, 32, layout=gl.SliceLayout(0, gl.SliceLayout(1, L3X)))[
        None, None, :
    ]
    rows3 = gl.arange(0, R, layout=gl.SliceLayout(1, gl.SliceLayout(2, L3X)))[
        :, None, None
    ]
    col3 = lane3 * 32 + ii3
    cm3 = col3 < E
    # first row tile's load goes out before the bias loads
    xn = gl.load(
        X + (r0 + rows3).to(gl.int64) * stride_x + col3,
        mask=(rows3 < n_my) & cm3,
        other=0.0,
    )
    if HAS_BIAS:
        bias3 = gl.load(Bias + col3, mask=cm3, other=0.0)
        s_bias = gl.allocate_shared_memory(gl.float32, [EP], SH1)
        s_bias.store(
            gl.load(
                Bias + gl.arange(0, EP, layout=L1),
                mask=gl.arange(0, EP, layout=L1) < E,
                other=0.0,
            )
        )
    jj = gl.arange(0, K, layout=gl.SliceLayout(0, L16))
    rows16 = gl.arange(0, R, layout=gl.SliceLayout(1, L16))
    sidx3 = gl.arange(0, K, layout=gl.SliceLayout(0, gl.SliceLayout(1, L3)))
    for c in range(0, n_my, R):
        x = xn.to(gl.float32)
        rl3n = c + R + rows3
        xn = gl.load(
            X + (r0 + rl3n).to(gl.int64) * stride_x + col3,
            mask=(rl3n < n_my) & cm3,
            other=0.0,
        )
        v = 1.0 / (1.0 + gl.exp(-x))
        if HAS_BIAS:
            v = v + bias3
        bits = v.to(gl.uint32, bitcast=True)
        k32 = gl.where(cm3, gl.where((bits >> 31) != 0, ~bits, bits | 0x80000000), 0)
        # threshold = 16th largest lane maximum: at least K values reach it
        lm = gl.max(k32, axis=2)
        lmb = gl.convert_layout(lm, gl.SliceLayout(1, L3X))
        gt = gl.sum((lmb[:, None, :] > lm[:, :, None]).to(gl.int32), axis=2)
        tau = gl.min(gl.where(gt < K, lm, 0xFFFFFFFF), axis=1)
        # padding rows (all 0.5) would push every tile onto the serial path: no candidates there
        cand = (k32 >= tau[:, None, None]) & cm3 & ((c + rows3) < n_my)
        ci = cand.to(gl.int32)
        cnt_l = gl.sum(ci, axis=2)
        lane_inc = gl.convert_layout(
            gl.associative_scan(gl.convert_layout(cnt_l, LB), 1, _add),
            cnt_l.type.layout,
        )
        n_c = gl.max(gl.sum(cnt_l, axis=1), axis=0)
        k64 = (k32.to(gl.uint64) << 16) | (col3 ^ ID_XOR).to(gl.uint64)
        if n_c <= 32:
            topc = _topk_from_candidates(
                k64, cand, ci, cnt_l, lane_inc, ii3, s_cand, s_top, R, K, 32, NUM_WARPS
            )
        elif n_c <= CAP:
            topc = _topk_from_candidates(
                k64, cand, ci, cnt_l, lane_inc, ii3, s_cand, s_top, R, K, CAP, NUM_WARPS
            )
        else:
            kf = gl.where(cm3, k64, 0)
            top = gl.zeros([R, K], gl.uint64, L16)
            for j in gl.static_range(K):
                mf = gl.max(gl.max(kf, axis=2), axis=1)
                kf = gl.where(kf == mf[:, None, None], 0, kf)
                mf16 = gl.convert_layout(mf, gl.SliceLayout(1, L16))
                top = gl.where(jj[None, :] == j, mf16[:, None], top)
            # sort the k picks by expert id: rank = number of picks with a smaller id
            colt = ((top & 0xFFFF) ^ ID_XOR).to(gl.int32)
            colj = gl.convert_layout(colt, gl.SliceLayout(2, L3))
            coli = gl.convert_layout(colt, gl.SliceLayout(1, L3))
            tj = gl.convert_layout(top, gl.SliceLayout(2, L3))
            rank = gl.sum((coli[:, None, :] < colj[:, :, None]).to(gl.int32), axis=2)
            hit = rank[:, :, None] == sidx3[None, None, :]
            topc = gl.convert_layout(
                gl.sum(gl.where(hit, tj[:, :, None], 0), axis=1), L16
            )
        cs = ((topc & 0xFFFF) ^ ID_XOR).to(gl.int32)
        kv = (topc >> 16).to(gl.uint32)
        vb = gl.where((kv >> 31) == 0, ~kv, kv & 0x7FFFFFFF)
        ws = vb.to(gl.float32, bitcast=True)
        if HAS_BIAS:
            ws = ws - gl.convert_layout(
                gl.reshape(s_bias.gather(gl.reshape(cs, [R * K]), 0), [R, K]), L16
            )
        if ROUND_W:
            ws = ws.to(x_ty).to(gl.float32)
        # renorm with the Triton reduction tree
        tot = _renorm_sum(ws, jj, TREE)
        wn = (ws / (tot[:, None] + 1e-20) * ROUTED_SCALING).to(out_ty)
        rl16 = c + rows16
        rm16 = (rl16 < n_my)[:, None] & (jj[None, :] < K)
        gl.store(
            TopkIds + (r0 + rl16).to(gl.int64)[:, None] * K + jj[None, :],
            cs.to(gl.int16),
            mask=rm16,
        )
        flat = gl.reshape(rl16[:, None] * K + jj[None, :], [R * K])
        fm = gl.reshape(rm16, [R * K])
        s_col.scatter(gl.reshape(cs, [R * K]), flat, 0)
        s_w.scatter(gl.reshape(wn.to(gl.float32), [R * K]), flat, 0)
        bit = gl.reshape(
            gl.zeros([R, K], gl.uint32, L16)
            + (1 << (rl16 % 32)).to(gl.uint32)[:, None],
            [R * K],
        )
        widx = gl.reshape((rl16 // 32)[:, None] * EP + cs, [R * K])
        s_mask.atomic_scatter_or(bit, widx, 0, mask=fm)
    gl.barrier()

    # per-word exclusive counts and the program's expert histogram
    LW: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, NUM_WARPS], [1, 0])
    s_mask2 = s_mask.reshape([NWORDS, EP])
    s_cnt2 = s_cnt.reshape([NWORDS, EP])
    pc = _popc(s_mask2.load(LW))
    incl = gl.associative_scan(pc, 0, _add)
    s_cnt2.store(incl - pc)
    cnt = gl.sum(pc, axis=0)
    ecols = gl.arange(0, EP, layout=gl.SliceLayout(0, LW))
    # cross-program data carries a valid bit (VALID) and is written / read with device-scope atomics: no grid barrier,
    # no fence; each entry has exactly one reader, which clears it after use (zero between calls)
    gl.atomic_store(BlkCnt + pid * EP + ecols, cnt | VALID, sem="relaxed", scope="gpu")
    if QUANT_X:
        # while the other programs' counts arrive: MXFP8 rows, same math as _mxfp8_quant_op (power-of-two scale)
        QG: gl.constexpr = QD // 32
        QGP: gl.constexpr = 1 << (QG - 1).bit_length()
        LQ: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [NUM_WARPS, 1], [1, 0])
        qg = gl.arange(0, QGP, layout=gl.SliceLayout(1, LQ))[:, None]
        qi = gl.arange(0, 32, layout=gl.SliceLayout(0, LQ))[None, :]
        qm = qg < QG
        hn = gl.load(
            Hidden + r0.to(gl.int64) * stride_h + qg * 32 + qi,
            mask=qm & (n_my > 0),
            other=0.0,
        )
        for qr in range(n_my):
            hrow = (r0 + qr).to(gl.int64)
            hf = hn.to(gl.float32)
            # next row's load is in flight while this row is quantized
            hn = gl.load(
                Hidden + (hrow + 1) * stride_h + qg * 32 + qi,
                mask=qm & (qr + 1 < n_my),
                other=0.0,
            )
            if QUANT_X == 2:
                # Hardware MXFP4 (roundup 1e-10 floor + v_cvt_scalef32_pk8_fp4_f32)
                amax4 = gl.max(gl.abs(hf), axis=1, keep_dims=True)
                e8, _ = _mxfp4_ceil_scale_from_amax(amax4, 254, 1e-10)
                packed = gl.amd.gfx1250.scaled_downcast(hf, e8, "e2m1", axis=1)
                pm = gl.arange(0, QGP)
                pn = gl.arange(0, 16)
                gl.store(
                    HiddenQ + hrow * (QD // 2) + pm[:, None] * 16 + pn[None, :],
                    packed,
                    mask=pm[:, None] < QG,
                )
                sm = gl.arange(0, QGP)
                gl.store(
                    HiddenS + hrow * QG + sm,
                    gl.reshape(e8, [QGP]),
                    mask=sm < QG,
                )
            else:
                amax = gl.max(gl.abs(hf), axis=1)
                ai = (amax.to(gl.int32, bitcast=True) + 0x200000).to(
                    gl.uint32, bitcast=True
                ) & 0xFF800000
                su = gl.floor(gl.log2(ai.to(gl.float32, bitcast=True))) - 8
                su = gl.minimum(gl.maximum(su, -127.0), 127.0)
                qs = gl.exp2(-su)
                gl.store(
                    HiddenQ + hrow * QD + qg * 32 + qi,
                    (hf * qs[:, None]).to(HiddenQ.dtype.element_ty),
                    mask=qm,
                )
                gl.store(
                    HiddenS + hrow * QG + gl.arange(0, QGP, layout=gl.SliceLayout(1, LQ)),
                    (su.to(gl.int32) + 127).to(gl.uint8),
                    mask=gl.arange(0, QGP, layout=gl.SliceLayout(1, LQ)) < QG,
                )

    # ---------------- phase B: my expert slice over all programs ----------------
    LBB: gl.constexpr = gl.BlockedLayout(
        [1, 1], [LB_T0, LB_T1], [LB_W0, NUM_WARPS // LB_W0], [1, 0]
    )
    gp = gl.arange(0, GP, layout=gl.SliceLayout(1, LBB))
    ep = pid * EPB + gl.arange(0, EPB, layout=gl.SliceLayout(0, LBB))
    bm = (gp[:, None] < n_prog) & (ep[None, :] < EP) & (pid * EPB < EP)
    bptr = gp[:, None] * EP + ep[None, :]
    bv = gl.atomic_load(BlkCnt + bptr, mask=bm, sem="relaxed", scope="gpu")
    it = 0
    while (gl.min(gl.min(gl.where(bm, bv, VALID) & VALID, axis=1), axis=0) == 0) & (
        it < max_iter
    ):
        bv = gl.atomic_load(BlkCnt + bptr, mask=bm, sem="relaxed", scope="gpu")
        it += 1
    if it >= max_iter:
        gl.atomic_or(Sync + 3, 1, sem="relaxed", scope="gpu")
    gl.atomic_store(BlkCnt + bptr, 0, mask=bm, sem="relaxed", scope="gpu")
    bc = gl.where(bm, bv & (VALID - 1), 0)
    binc = gl.associative_scan(bc, 0, _add)
    htot = gl.sum(bc, axis=0)
    tl_s = (htot + ((1 << BLOCK_M_LOG2) - 1)) >> BLOCK_M_LOG2
    tok_s = gl.sum(htot, axis=0)
    til_s = gl.sum(tl_s, axis=0)
    # publish my slice totals, then sum the earlier slices' (all read in one load, bounded spin)
    if pid * EPB < EP:
        gl.atomic_xchg(
            Flag + pid,
            (tok_s.to(gl.int64) | (til_s.to(gl.int64) << 32)) | (1 << 62),
            sem="relaxed",
            scope="gpu",
        )
    LF: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    fq = gl.arange(0, GP, layout=LF)
    fm = (fq < pid) & (pid * EPB < EP)
    fv = gl.where(
        fm, gl.atomic_load(Flag + fq, mask=fm, sem="relaxed", scope="gpu"), 1 << 62
    )
    it = 0
    while (gl.min((fv >> 62) & 1, axis=0) == 0) & (it < max_iter):
        fv = gl.where(
            fm, gl.atomic_load(Flag + fq, mask=fm, sem="relaxed", scope="gpu"), 1 << 62
        )
        it += 1
    if it >= max_iter:
        gl.atomic_or(Sync + 3, 2, sem="relaxed", scope="gpu")
    p_tok = gl.sum(gl.where(fm, fv & 0xFFFFFFFF, 0), axis=0).to(gl.int32)
    p_til = gl.sum(gl.where(fm, (fv >> 32) & 0x3FFFFFFF, 0), axis=0).to(gl.int32)
    hv = htot.to(gl.int64) | (tl_s.to(gl.int64) << 32)
    hv1 = gl.convert_layout(hv, L1)
    hx = gl.convert_layout(gl.associative_scan(hv1, 0, _add) - hv1, hv.type.layout)
    offs_s = p_tok + (hx & 0xFFFFFFFF).to(gl.int32)
    texc_s = p_til + (hx >> 32).to(gl.int32)
    em_s = (ep < E) & (pid * EPB < EP)
    gl.store(Hist + ep, htot, mask=em_s)
    gl.store(TokenOffsRaw + ep, offs_s, mask=em_s)
    gl.store(TokenOffsPad + ep, texc_s, mask=em_s)
    gl.atomic_store(
        Base + bptr,
        (offs_s[None, :] + binc - bc) | VALID,
        mask=bm,
        sem="relaxed",
        scope="gpu",
    )
    # tile map of my experts
    LTM: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [NUM_WARPS, 1], [1, 0])
    TB: gl.constexpr = max(32, (NUM_WARPS * 128) // EPB)
    es = gl.convert_layout(ep, gl.SliceLayout(1, LTM))
    nts = gl.convert_layout(gl.where(em_s, tl_s, 0), gl.SliceLayout(1, LTM))
    ts0 = gl.convert_layout(texc_s, gl.SliceLayout(1, LTM))
    bb = gl.arange(0, TB, layout=gl.SliceLayout(0, LTM))
    for b0 in range(0, gl.max(nts, axis=0), TB):
        bi = b0 + bb
        gl.store(
            BlockPidMap + ts0[:, None] + bi[None, :],
            (bi[None, :] << 16) + es[:, None],
            mask=bi[None, :] < nts[:, None],
        )
    # the program holding the last expert writes the totals and the -1 tail of the tile map
    if (pid * EPB <= E - 1) & (E - 1 < (pid + 1) * EPB):
        n_tiles = p_til + til_s
        gl.store(TokenOffsRaw + E, T * K)
        gl.store(TokenOffsPad + E, n_tiles)
        for t0 in range(n_tiles, max_n_tiles, NUM_WARPS * 32):
            ti = t0 + gl.arange(0, NUM_WARPS * 32, layout=L1)
            gl.store(
                BlockPidMap + ti,
                gl.full([NUM_WARPS * 32], -1, gl.int32, L1),
                mask=ti < max_n_tiles,
            )

    # ---------------- phase C: place my gates ----------------
    e1 = gl.arange(0, EP, layout=L1)
    pv = gl.atomic_load(Base + pid * EP + e1, sem="relaxed", scope="gpu")
    it = 0
    while (gl.min(pv & VALID, axis=0) == 0) & (it < max_iter):
        pv = gl.atomic_load(Base + pid * EP + e1, sem="relaxed", scope="gpu")
        it += 1
    if it >= max_iter:
        gl.atomic_or(Sync + 3, 4, sem="relaxed", scope="gpu")
    gl.atomic_store(Base + pid * EP + e1, 0, sem="relaxed", scope="gpu")
    # every slice owner has finished its look-back once my Base row is complete: my flag can be cleared
    gl.atomic_xchg(Flag + pid, 0, sem="relaxed", scope="gpu")
    s_base.store(pv & (VALID - 1))
    gl.barrier()
    G1: gl.constexpr = RPP_PAD * K
    LG: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    g = gl.arange(0, G1, layout=LG)
    gr = g // K
    gmask = gr < n_my
    ge = gl.where(gmask, s_col.load(LG), 0)
    gw = s_w.load(LG)
    wi = (gr // 32) * EP + ge
    mw = s_mask.gather(wi, 0)
    low = (gl.full([G1], 1, gl.uint32, LG) << (gr % 32).to(gl.uint32)) - 1
    rank = s_cnt.gather(wi, 0) + _popc(mw & low)
    pos = s_base.gather(ge, 0) + rank
    gid = r0 * K + g
    gl.store(ScatterIndx + gid, pos.to(idx_ty), mask=gmask)
    gl.store(GatherIndx + pos, gid.to(idx_ty), mask=gmask)
    gl.store(GateScal + pos, gw.to(out_ty), mask=gmask)


@gluon.jit
def _bcnt(x):
    """Population count (v_bcnt) of 32-bit lanes."""
    return hip_libdevice.popc(x.to(gl.int32, bitcast=True))


@gluon.jit
def _pick(mb, kk: gl.constexpr, slot0, lane2, rows2, s_x):
    """Lane's kk-th candidate (lowest remaining bit of mb): (logit bits << 32 | column, its LDS slot)."""
    has = mb != 0
    colk = gl.where(has, lane2 * 32 + _bcnt((mb & (~mb + 1)) - 1), 0) + 0 * rows2[:, None]
    xk = s_x.gather(colk, 1).to(gl.uint32, bitcast=True).to(gl.uint64)
    dst = gl.where(has & (slot0 + kk < 64), slot0 + kk, 64 + lane2)
    return mb & (mb - 1), (xk << 32) | colk.to(gl.uint64), dst


@gluon.jit
def _exact_key(cx, valid, s_bias, HAS_BIAS: gl.constexpr, ID_XOR: gl.constexpr):
    """(logit bits << 32 | column) -> exact sigmoid(+bias) key << 16 | column, as routing_sigmoid_gluon; 0 if not valid."""
    col = (cx & 0x3FF).to(gl.int32)
    v = 1.0 / (1.0 + gl.exp(-((cx >> 32).to(gl.uint32).to(gl.float32, bitcast=True))))
    if HAS_BIAS:
        v = v + _gather1(s_bias, col)
    b = v.to(gl.uint32, bitcast=True)
    k = (gl.where((b >> 31) != 0, ~b, b | 0x80000000).to(gl.uint64) << 16) | (col ^ ID_XOR).to(gl.uint64)
    return gl.where(valid, k, 0)


@gluon.jit
def _tile_map(texc, nt1, em, e1, n_tiles, BlockPidMap, max_n_tiles, MTP: gl.constexpr, NUM_WARPS: gl.constexpr,
              ONE_TILE: gl.constexpr = False):
    """BlockPidMap[t] = (tile in expert << 16) | expert for t < n_tiles, else -1: each expert marks its first tile,
    a running max over the tiles gives every tile its expert (no per-expert loop)."""
    LT: gl.constexpr = gl.BlockedLayout([max(MTP // (32 * NUM_WARPS), 1)], [32], [NUM_WARPS], [0])
    if ONE_TILE:
        # at most one tile per expert: its expert writes it
        gl.store(BlockPidMap + texc, e1, mask=em & (nt1 > 0))
        t1 = gl.arange(0, MTP, layout=LT)
        gl.store(BlockPidMap + t1, gl.full([MTP], -1, gl.int32, LT), mask=(t1 >= n_tiles) & (t1 < max_n_tiles))
    else:
        SH: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
        s_t = gl.allocate_shared_memory(gl.int32, [2 * MTP], SH)
        s_e = gl.allocate_shared_memory(gl.int32, [e1.shape[0]], SH)
        s_t.store(gl.zeros([2 * MTP], gl.int32, LT))
        s_e.store(texc)
        # experts without tiles share the next one's first tile: they write to the dummy half
        s_t.scatter(e1, gl.where(em & (nt1 > 0), gl.minimum(texc, MTP - 1), MTP + gl.minimum(e1, MTP - 1)), 0)
        t = gl.arange(0, MTP, layout=LT)
        own = gl.associative_scan(s_t.slice(0, MTP).load(LT), 0, _max_i)
        val = ((t - s_e.gather(own, 0)) << 16) + own
        gl.store(BlockPidMap + t, gl.where(t < n_tiles, val, -1), mask=t < max_n_tiles)


@gluon.jit
def _max_i(a, b):
    return gl.maximum(a, b)


@gluon.jit
def _gather1(s_vec, idx):
    """s_vec[idx] for a 2D index tensor from a 1D shared vector."""
    n: gl.constexpr = idx.shape[0] * idx.shape[1]
    return gl.convert_layout(gl.reshape(s_vec.gather(gl.reshape(idx, [n]), 0), idx.shape), idx.type.layout)


@gluon.jit
def _sum_max(a0, a1, b0, b1):
    return a0 + b0, gl.maximum(a1, b1)


@gluon.jit
def _emit_rows(topc, rl, r0, keep, s_bias, s_col, s_w, s_mask, wdst, T, EP: gl.constexpr, K: gl.constexpr,
               HAS_BIAS: gl.constexpr, ROUND_W: gl.constexpr, TREE: gl.constexpr, ROUTED_SCALING: gl.constexpr,
               LOW_ID_TIES: gl.constexpr, x_ty: gl.constexpr, out_ty: gl.constexpr, L16: gl.constexpr,
               WITH_MASK: gl.constexpr):
    """Renormed weights of rows' K winners (topc [R, K] keys in column order, one per lane) into LDS."""
    ID_XOR: gl.constexpr = 0xFFFF if LOW_ID_TIES else 0
    jj = gl.arange(0, K, layout=gl.SliceLayout(0, L16))
    cs = ((topc & 0xFFFF) ^ ID_XOR).to(gl.int32)
    kv = (topc >> 16).to(gl.uint32)
    ws = gl.where((kv >> 31) == 0, ~kv, kv & 0x7FFFFFFF).to(gl.float32, bitcast=True)
    if HAS_BIAS:
        ws = ws - _gather1(s_bias, cs)
    if ROUND_W:
        ws = ws.to(x_ty).to(gl.float32)
    if TREE == 0:
        # the lane butterfly (x_i + x_(i+8), then +4, +2, +1) is the BLOCK_M 1 Triton order
        tot = gl.sum(ws, axis=1)
    else:
        tot = _renorm_sum(ws, jj, TREE)
    wn = (ws / (tot[:, None] + 1e-20) * ROUTED_SCALING).to(out_ty)
    R: gl.constexpr = topc.shape[0]
    fm = gl.reshape((keep & (rl < T))[:, None] & (jj[None, :] < K), [R * K])
    # rows not kept write to the dummy tail
    flat = gl.reshape(gl.where(keep[:, None], (rl - r0)[:, None] * K + jj[None, :], wdst + jj[None, :]), [R * K])
    s_col.scatter(gl.reshape(cs, [R * K]), flat, 0)
    s_w.scatter(gl.reshape(wn.to(gl.float32), [R * K]), flat, 0)
    if WITH_MASK:
        bit = gl.reshape(gl.zeros([R, K], gl.uint32, L16) + (1 << (rl % 32)).to(gl.uint32)[:, None], [R * K])
        s_mask.atomic_scatter_or(bit, gl.reshape((rl // 32)[:, None] * EP + cs, [R * K]), 0, mask=fm)


@gluon.jit
def routing_sigmoid_decode_gluon(
    X,  # [T, E] logits (fp32 / bf16)
    stride_x,
    Bias,  # [E] fp32 (dummy when HAS_BIAS is False)
    TopkIds,  # [T, K] int16
    Hist,  # [E] int32
    TokenOffsRaw,  # [E + 1] int32
    TokenOffsPad,  # [E + 1] int32 (tile offsets)
    BlockPidMap,  # [max_n_tiles] int32
    GatherIndx,  # [T * K] int32 / int16 (uint16 bits)
    ScatterIndx,  # [T * K]
    GateScal,  # [T * K] logits dtype
    T,
    max_n_tiles,
    E: gl.constexpr,
    EP: gl.constexpr,  # next_pow2(E)
    K: gl.constexpr,
    HAS_BIAS: gl.constexpr,
    ROUND_W: gl.constexpr,
    TREE: gl.constexpr,
    ROUTED_SCALING: gl.constexpr,
    BLOCK_M_LOG2: gl.constexpr,
    R: gl.constexpr,  # rows per top-k tile (one warp each)
    RPP_PAD: gl.constexpr,  # next_pow2(T), >= R
    NUM_WARPS: gl.constexpr,
    MTP: gl.constexpr,  # next_pow2(max_n_tiles)
    CAP: gl.constexpr = 64,
    LOW_ID_TIES: gl.constexpr = False,
    Hidden=None,  # [T, QD] bf16: programs 1..T quantize one row each to MXFP8 (QUANT_X)
    stride_h=0,
    HiddenQ=None,
    HiddenS=None,
    QD: gl.constexpr = 0,
    QUANT_X: gl.constexpr = False,
    Wscr=None,  # [T * K] row-order weights between MODE 1 and MODE 2
    NC64: gl.constexpr = True,  # fast path takes up to 64 candidates per row (else 32)
    MODE: gl.constexpr = 0,  # 0: one launch; 1: top-k tiles (+ quant), one tile per program; 2: the sort, one program
    FOLD_TAIL: gl.constexpr = 0,  # native folded-tail ExptData tile count (0=stock)
):
    """Decode routing, same outputs as routing_sigmoid_gluon. Program 0 routes every row in one workgroup (top-k,
    LDS row bitmasks, histogram, offsets, tile map, gather / scatter); programs 1..T only quantize their row."""
    gl.static_assert(K == 16)
    gl.static_assert(EP <= 1024)
    ID_XOR: gl.constexpr = 0xFFFF if LOW_ID_TIES else 0
    KMAX: gl.constexpr = 8  # candidates per lane on the fast path
    pid = gl.program_id(0)
    x_ty: gl.constexpr = X.dtype.element_ty
    out_ty: gl.constexpr = GateScal.dtype.element_ty
    idx_ty: gl.constexpr = GatherIndx.dtype.element_ty
    if MODE == 1:
        n_rt = (T + R - 1) // R
    else:
        n_rt = 1
    if pid >= n_rt:
        if QUANT_X:
            # one row per program, same math as _mxfp8_quant_op (power-of-two scale)
            QG: gl.constexpr = QD // 32
            QGP: gl.constexpr = 1 << (QG - 1).bit_length()
            LQ: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [NUM_WARPS, 1], [1, 0])
            qg1 = gl.arange(0, QGP, layout=gl.SliceLayout(1, LQ))
            qg = qg1[:, None]
            qi = gl.arange(0, 32, layout=gl.SliceLayout(0, LQ))[None, :]
            qm = qg < QG
            hrow = gl.minimum(pid - n_rt, T - 1).to(gl.int64)
            hf = gl.load(Hidden + hrow * stride_h + gl.minimum(qg, QG - 1) * 32 + qi).to(gl.float32)
            if QUANT_X == 2:
                amax4 = gl.max(gl.abs(hf), axis=1, keep_dims=True)
                e8, _ = _mxfp4_ceil_scale_from_amax(amax4, 254, 1e-10)
                packed = gl.amd.gfx1250.scaled_downcast(hf, e8, "e2m1", axis=1)
                pm = gl.arange(0, QGP)
                pn = gl.arange(0, 16)
                gl.store(HiddenQ + hrow * (QD // 2) + pm[:, None] * 16 + pn[None, :], packed, mask=pm[:, None] < QG)
                sm = gl.arange(0, QGP)
                gl.store(HiddenS + hrow * QG + sm, gl.reshape(e8, [QGP]), mask=sm < QG)
            else:
                amax = gl.max(gl.abs(hf), axis=1)
                ai = (amax.to(gl.int32, bitcast=True) + 0x200000).to(gl.uint32, bitcast=True) & 0xFF800000
                su = gl.floor(gl.log2(ai.to(gl.float32, bitcast=True))) - 8
                su = gl.minimum(gl.maximum(su, -127.0), 127.0)
                qs = gl.exp2(-su)
                gl.store(HiddenQ + hrow * QD + qg * 32 + qi, (hf * qs[:, None]).to(HiddenQ.dtype.element_ty), mask=qm)
                gl.store(HiddenS + hrow * QG + qg1, (su.to(gl.int32) + 127).to(gl.uint8), mask=qg1 < QG)
    else:
        NWORDS: gl.constexpr = (RPP_PAD + 31) // 32
        L16: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [NUM_WARPS, 1], [1, 0])
        L3: gl.constexpr = gl.BlockedLayout([1, 1, 1], [1, 2, 16], [NUM_WARPS, 1, 1], [2, 1, 0])
        L1: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
        LB: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [NUM_WARPS, 1], [1, 0])
        SH1: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
        SH2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
        # [R, lane, 32]: lane l holds columns 32l..32l+31, so lane-major order is column order
        L3X: gl.constexpr = gl.BlockedLayout([1, 1, 32], [1, 32, 1], [NUM_WARPS, 1, 1], [2, 1, 0])
        L2X: gl.constexpr = gl.SliceLayout(2, L3X)
        L1X: gl.constexpr = gl.SliceLayout(1, L3X)
        # MODE 1 programs never build the expert bitmasks: token LDS only
        SMW: gl.constexpr = NWORDS * EP if MODE != 1 else 32
        s_mask = gl.allocate_shared_memory(gl.uint32, [SMW], SH1)
        s_cnt = gl.allocate_shared_memory(gl.int32, [SMW], SH1)
        s_col = gl.allocate_shared_memory(gl.int32, [2 * RPP_PAD * K], SH1)
        s_w = gl.allocate_shared_memory(gl.float32, [2 * RPP_PAD * K], SH1)
        s_base = gl.allocate_shared_memory(gl.int32, [EP if MODE != 1 else 32], SH1)
        s_ovf = gl.allocate_shared_memory(gl.int32, [RPP_PAD], SH1)
        s_cand = gl.allocate_shared_memory(gl.uint64, [R, 2 * CAP], SH2)
        s_top = gl.allocate_shared_memory(gl.uint64, [R, 2 * CAP], SH2)
        s_ck = gl.allocate_shared_memory(gl.uint64, [R, 64], SH2)
        s_x = gl.allocate_shared_memory(gl.float32, [R, 1024], SH2)
        s_bias = gl.allocate_shared_memory(gl.float32, [1024], SH1)
        if MODE != 1:
            s_mask.store(gl.zeros([NWORDS * EP], gl.uint32, L1))
        rows16 = gl.arange(0, R, layout=gl.SliceLayout(1, L16))
        if MODE != 2:
            lane3 = gl.arange(0, 32, layout=gl.SliceLayout(0, L2X))[None, :, None]
            ii3 = gl.arange(0, 32, layout=gl.SliceLayout(0, L1X))[None, None, :]
            rows3 = gl.arange(0, R, layout=gl.SliceLayout(1, L2X))[:, None, None]
            lane2 = gl.arange(0, 32, layout=gl.SliceLayout(0, L2X))[None, :]
            ii2 = gl.arange(0, 32, layout=gl.SliceLayout(0, L1X))[None, :]
            rows2 = gl.arange(0, R, layout=gl.SliceLayout(1, L2X))
            rows16 = gl.arange(0, R, layout=gl.SliceLayout(1, L16))
            col3 = lane3 * 32 + ii3
            cm3 = col3 < E
            bitv = (ii3 * 0 + 1).to(gl.uint32) << ii3.to(gl.uint32)
            ones3 = gl.full([R, 32, 32], 1.0, gl.float32, L3X)
            # padding columns score -inf (bias), padding rows repeat row T - 1: neither reaches a kept output
            # masked loads with a fill value branch and wait per load: clamped addresses, masks applied in registers
            gl.static_assert(E % 32 == 0)
            colc3 = gl.minimum(lane3, E // 32 - 1) * 32 + ii3
            if MODE == 1:
                c_lo = pid * R
                c_hi = c_lo + R
            else:
                c_lo = 0
                c_hi = T
            xn = gl.load(X + gl.minimum(c_lo + rows3, T - 1).to(gl.int64) * stride_x + colc3)
            if HAS_BIAS:
                bias3 = gl.where(cm3, gl.load(Bias + colc3), float("-inf"))
                s_bias.store(gl.reshape(bias3, [1024]))
            else:
                bias3 = gl.where(cm3, 0.0, float("-inf"))
            s_ovf.store(gl.zeros([RPP_PAD], gl.int32, L1))
            # ---------------- top-k per row (fast path) ----------------
            for c in range(c_lo, c_hi, R):
                x = xn.to(gl.float32)
                # next tile's logits in flight while this one is routed (MODE 1 programs own one tile)
                if MODE == 0:
                    if c + R < c_hi:
                        xn = gl.load(X + gl.minimum(c + R + rows3, T - 1).to(gl.int64) * stride_x + colc3)
                s_x.store(gl.reshape(x, [R, 1024]))
                # approximate scores (hardware exp / reciprocal) pick a candidate superset; exact scores rank it
                va = hip_libdevice.fast_dividef(ones3, 1.0 + hip_libdevice.fast_expf(-x)) + bias3
                lm = gl.max(va, axis=2)
                gt = gl.sum((gl.convert_layout(lm, L1X)[:, None, :] > lm[:, :, None]).to(gl.int32), axis=2)
                tau = gl.min(gl.where(gt < K, lm, float("inf")), axis=1)
                # >= K approximate scores reach tau; the margin covers both scores' rounding (a few ulp); NaN is a candidate
                thr = tau - (gl.abs(tau) * 3.814697265625e-06 + 9.5367431640625e-07)
                mb = gl.sum(gl.where(va < thr[:, None, None], bitv * 0, bitv), axis=2).to(gl.uint32)
                cnt_l = _bcnt(mb)
                lane_inc = gl.convert_layout(gl.associative_scan(gl.convert_layout(cnt_l, LB), 1, _add), L2X)
                n_row = gl.sum(cnt_l, axis=1)
                ovf = ((n_row > (64 if NC64 else 32)) | (gl.max(cnt_l, axis=1) > KMAX)) & (c + rows2 < T)
                # each lane walks its candidate bits: (logit, column) to its column-order slot, one scatter for all
                slot0 = lane_inc - cnt_l
                mb, v0, d0 = _pick(mb, 0, slot0, lane2, rows2, s_x)
                mb, v1, d1 = _pick(mb, 1, slot0, lane2, rows2, s_x)
                mb, v2, d2 = _pick(mb, 2, slot0, lane2, rows2, s_x)
                mb, v3, d3 = _pick(mb, 3, slot0, lane2, rows2, s_x)
                mb, v4, d4 = _pick(mb, 4, slot0, lane2, rows2, s_x)
                mb, v5, d5 = _pick(mb, 5, slot0, lane2, rows2, s_x)
                mb, v6, d6 = _pick(mb, 6, slot0, lane2, rows2, s_x)
                mb, v7, d7 = _pick(mb, 7, slot0, lane2, rows2, s_x)
                vv = gl.join(gl.join(gl.join(v0, v1), gl.join(v2, v3)), gl.join(gl.join(v4, v5), gl.join(v6, v7)))
                dd = gl.join(gl.join(gl.join(d0, d1), gl.join(d2, d3)), gl.join(gl.join(d4, d5), gl.join(d6, d7)))
                s_cand.scatter(gl.reshape(vv, [R, 32 * KMAX]), gl.reshape(dd, [R, 32 * KMAX]), 1)
                if NC64:
                    # candidates j and 32 + j in lane j: exact score -> key (column in the low bits); empty slots are 0
                    ck0 = _exact_key(s_cand.slice(0, 32, 1).load(L2X), lane2 < n_row[:, None], s_bias, HAS_BIAS, ID_XOR)
                    ck1 = _exact_key(s_cand.slice(32, 32, 1).load(L2X), lane2 + 32 < n_row[:, None], s_bias, HAS_BIAS, ID_XOR)
                    s_ck.store(gl.reshape(gl.join(ck0, ck1), [R, 64]))
                    cka = s_ck.slice(0, 32, 1).load(L1X)
                    ckb = s_ck.slice(32, 32, 1).load(L1X)
                    si0 = ((gl.sum((cka[:, None, :] > ck0[:, :, None]).to(gl.int32), axis=2)
                            + gl.sum((ckb[:, None, :] > ck0[:, :, None]).to(gl.int32), axis=2) < K) & (ck0 != 0)).to(gl.int32)
                    si1 = ((gl.sum((cka[:, None, :] > ck1[:, :, None]).to(gl.int32), axis=2)
                            + gl.sum((ckb[:, None, :] > ck1[:, :, None]).to(gl.int32), axis=2) < K) & (ck1 != 0)).to(gl.int32)
                    sc0 = gl.convert_layout(gl.associative_scan(gl.convert_layout(si0, LB), 1, _add), L2X) - si0
                    sc1 = gl.convert_layout(gl.associative_scan(gl.convert_layout(si1, LB), 1, _add), L2X) - si1 + gl.sum(si0, axis=1)[:, None]
                    s_top.scatter(gl.reshape(gl.join(ck0, ck1), [R, 64]),
                                  gl.reshape(gl.join(gl.where(si0 != 0, sc0, K + lane2), gl.where(si1 != 0, sc1, K + lane2)), [R, 64]), 1)
                else:
                    # candidate j in lane j: exact score -> key (column in the low bits); empty slots are 0
                    ck0 = _exact_key(s_cand.slice(0, 32, 1).load(L2X), lane2 < n_row[:, None], s_bias, HAS_BIAS, ID_XOR)
                    s_ck.slice(0, 32, 1).store(ck0)
                    cka = s_ck.slice(0, 32, 1).load(L1X)
                    si0 = ((gl.sum((cka[:, None, :] > ck0[:, :, None]).to(gl.int32), axis=2) < K) & (ck0 != 0)).to(gl.int32)
                    sc0 = gl.convert_layout(gl.associative_scan(gl.convert_layout(si0, LB), 1, _add), L2X) - si0
                    s_top.scatter(ck0, gl.where(si0 != 0, sc0, K + lane2), 1)
                topc = s_top.slice(0, K, 1).load(L16)
                keep = ~gl.convert_layout(ovf, gl.SliceLayout(1, L16))
                _emit_rows(topc, c + rows16, c_lo, keep, s_bias, s_col, s_w, s_mask, RPP_PAD * K, T, EP, K, HAS_BIAS,
                           ROUND_W, TREE, ROUTED_SCALING, LOW_ID_TIES, x_ty, out_ty, L16, MODE == 0)
                s_ovf.scatter(ovf.to(gl.int32), c - c_lo + rows2, 0)
            gl.barrier()
            # ---------------- rare rows (ties, NaN, flat rows): exact scores, as routing_sigmoid_gluon ----------------
            LR: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
            if gl.max(s_ovf.load(LR), axis=0) != 0:
                jj16 = gl.arange(0, K, layout=gl.SliceLayout(0, L16))
                sidx3 = gl.arange(0, K, layout=gl.SliceLayout(0, gl.SliceLayout(1, L3)))
                for c in range(c_lo, c_hi, R):
                    rv3 = (c + rows3) < T
                    x = gl.load(X + gl.minimum(c + rows3, T - 1).to(gl.int64) * stride_x + colc3).to(gl.float32)
                    v = 1.0 / (1.0 + gl.exp(-x))
                    if HAS_BIAS:
                        v = v + gl.where(cm3, bias3, 0.0)
                    bits = v.to(gl.uint32, bitcast=True)
                    k32 = gl.where(cm3, gl.where((bits >> 31) != 0, ~bits, bits | 0x80000000), 0)
                    lmk = gl.max(k32, axis=2)
                    gtk = gl.sum((gl.convert_layout(lmk, L1X)[:, None, :] > lmk[:, :, None]).to(gl.int32), axis=2)
                    tauk = gl.min(gl.where(gtk < K, lmk, 0xFFFFFFFF), axis=1)
                    candk = (k32 >= tauk[:, None, None]) & cm3 & rv3
                    cik = candk.to(gl.int32)
                    cntk = gl.sum(cik, axis=2)
                    linck = gl.convert_layout(gl.associative_scan(gl.convert_layout(cntk, LB), 1, _add), L2X)
                    n_ck = gl.max(gl.sum(cntk, axis=1), axis=0)
                    k64 = (k32.to(gl.uint64) << 16) | (col3 ^ ID_XOR).to(gl.uint64)
                    if n_ck <= CAP:
                        topc = _topk_from_candidates(k64, candk, cik, cntk, linck, ii3, s_cand, s_top, R, K, CAP, NUM_WARPS)
                    else:
                        kf = gl.where(cm3, k64, 0)
                        top = gl.zeros([R, K], gl.uint64, L16)
                        for j in gl.static_range(K):
                            mf = gl.max(gl.max(kf, axis=2), axis=1)
                            kf = gl.where(kf == mf[:, None, None], 0, kf)
                            mf16 = gl.convert_layout(mf, gl.SliceLayout(1, L16))
                            top = gl.where(jj16[None, :] == j, mf16[:, None], top)
                        colt = ((top & 0xFFFF) ^ ID_XOR).to(gl.int32)
                        colj = gl.convert_layout(colt, gl.SliceLayout(2, L3))
                        coli = gl.convert_layout(colt, gl.SliceLayout(1, L3))
                        tj = gl.convert_layout(top, gl.SliceLayout(2, L3))
                        rank = gl.sum((coli[:, None, :] < colj[:, :, None]).to(gl.int32), axis=2)
                        hit = rank[:, :, None] == sidx3[None, None, :]
                        topc = gl.convert_layout(gl.sum(gl.where(hit, tj[:, :, None], 0), axis=1), L16)
                    keep = s_ovf.gather(c - c_lo + rows16, 0) != 0
                    _emit_rows(topc, c + rows16, c_lo, keep, s_bias, s_col, s_w, s_mask, RPP_PAD * K, T, EP, K, HAS_BIAS,
                               ROUND_W, TREE, ROUTED_SCALING, LOW_ID_TIES, x_ty, out_ty, L16, MODE == 0)
                gl.barrier()
        G1: gl.constexpr = RPP_PAD * K
        LG: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
        if MODE == 1:
            # this tile's ids and weights, row order, for the MODE 2 sort
            g1 = gl.arange(0, G1, layout=LG)
            gm1 = (c_lo * K + g1) < T * K
            gl.store(TopkIds + c_lo * K + g1, s_col.slice(0, G1).load(LG).to(gl.int16), mask=gm1)
            gl.store(Wscr + c_lo * K + g1, s_w.slice(0, G1).load(LG).to(out_ty), mask=gm1)
            if QUANT_X == 3:
                # Inline 0-LDS LQ3 FP4 quant of this WG's exact R rows (eliminates T extra quant WGs!)
                QG: gl.constexpr = QD // 32
                QGP: gl.constexpr = 1 << (QG - 1).bit_length()
                LQ3: gl.constexpr = gl.BlockedLayout([1, 1, 32], [1, 32, 1], [NUM_WARPS, 1, 1], [2, 1, 0])
                R3: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, LQ3))
                G3: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, LQ3))
                C3: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(1, LQ3))
                rel_r = gl.arange(0, R, layout=R3)[:, None, None]
                rows_q = c_lo + rel_r
                grps_q = gl.arange(0, QGP, layout=G3)[None, :, None]
                cols_q = gl.arange(0, 32, layout=C3)[None, None, :]
                xf = gl.amd.gfx1250.buffer_load(
                    Hidden + c_lo.to(gl.int64) * stride_h,
                    rel_r * stride_h + (grps_q * 32 + cols_q),
                    mask=(rows_q < T) & (grps_q < QG),
                    other=0.0,
                ).to(gl.float32)
                amax4 = gl.max(gl.abs(xf), axis=2, keep_dims=True)
                e8, _ = _mxfp4_ceil_scale_from_amax(amax4, 254, 1e-10)
                packed_q = gl.amd.gfx1250.scaled_downcast(
                    gl.reshape(xf, [R, QGP * 32]), gl.reshape(e8, [R, QGP]), "e2m1", axis=1
                )
                LP2: gl.constexpr = gl.BlockedLayout([1, 16], [1, 32], [NUM_WARPS, 1], [1, 0])
                packed2 = gl.convert_layout(packed_q, LP2)
                rel_rp = gl.arange(0, R, layout=gl.SliceLayout(1, LP2))[:, None]
                cp = gl.arange(0, QGP * 16, layout=gl.SliceLayout(0, LP2))[None, :]
                gl.amd.gfx1250.buffer_store(
                    packed2, HiddenQ + c_lo.to(gl.int64) * (QD // 2),
                    rel_rp * (QD // 2) + cp, mask=((c_lo + rel_rp) < T) & (cp < (QD // 2)),
                )
                LS2: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [NUM_WARPS, 1], [1, 0])
                e8_st = gl.convert_layout(gl.reshape(e8, [R, QGP]), LS2)
                rel_rs = gl.arange(0, R, layout=gl.SliceLayout(1, LS2))[:, None]
                cs = gl.arange(0, QGP, layout=gl.SliceLayout(0, LS2))[None, :]
                gl.amd.gfx1250.buffer_store(
                    e8_st, HiddenS + c_lo.to(gl.int64) * QG,
                    rel_rs * QG + cs, mask=((c_lo + rel_rs) < T) & (cs < QG),
                )
        else:
            if MODE == 2:
                # ids and weights of every row from the MODE 1 tiles; row bitmasks per expert
                g2 = gl.arange(0, G1, layout=LG)
                gm2 = g2 < T * K
                gc2 = gl.load(TopkIds + gl.minimum(g2, T * K - 1)).to(gl.int32)
                s_col.slice(0, G1).store(gl.where(gm2, gc2, 0))
                s_w.slice(0, G1).store(gl.load(Wscr + gl.minimum(g2, T * K - 1)).to(gl.float32))
                gr2 = g2 // K
                s_mask.atomic_scatter_or((gl.full([G1], 1, gl.uint32, LG) << (gr2 % 32).to(gl.uint32)), (gr2 // 32) * EP + gc2, 0, mask=gm2)
                gl.barrier()
            # ---------------- histogram, offsets, tile map: all in this workgroup ----------------
            LW: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, NUM_WARPS], [1, 0])
            s_mask2 = s_mask.reshape([NWORDS, EP])
            s_cnt2 = s_cnt.reshape([NWORDS, EP])
            pc = _bcnt(s_mask2.load(LW))
            incl = gl.associative_scan(pc, 0, _add)
            s_cnt2.store(incl - pc)
            cnt = gl.sum(pc, axis=0)
            if FOLD_TAIL > 0:
                ntl = gl.where(cnt > 0, gl.maximum(1, (cnt + ((1 << BLOCK_M_LOG2) - 1 - FOLD_TAIL)) >> BLOCK_M_LOG2), 0)
            else:
                ntl = (cnt + ((1 << BLOCK_M_LOG2) - 1)) >> BLOCK_M_LOG2
            # counts and tiles both stay below 2^15 (T * K < 32768): one packed int32 scan
            hv = gl.convert_layout(cnt | (ntl << 16), L1)
            hx = gl.associative_scan(hv, 0, _add) - hv
            e1 = gl.arange(0, EP, layout=L1)
            em = e1 < E
            offs = hx & 0xFFFF
            texc = hx >> 16
            cnt1 = hv & 0xFFFF
            nt1 = hv >> 16
            n_tiles = gl.sum(gl.where(em, nt1, 0), axis=0)
            s_base.store(offs)
            # a barrier waits for every outstanding global store: all of them go after the last one
            gl.barrier()
            gl.store(Hist + e1, cnt1, mask=em)
            gl.store(TokenOffsRaw + e1, offs, mask=em)
            gl.store(TokenOffsPad + e1, texc, mask=em)
            gl.store(TokenOffsRaw + E, T * K)
            gl.store(TokenOffsPad + E, n_tiles)
            _tile_map(texc, nt1, em, e1, n_tiles, BlockPidMap, max_n_tiles, MTP, NUM_WARPS, RPP_PAD <= (1 << BLOCK_M_LOG2))
            # ---------------- place the gates: base + earlier rows of the expert (token order) ----------------
            g = gl.arange(0, G1, layout=LG)
            gr = g // K
            gmask = gr < T
            ge = gl.where(gmask, s_col.slice(0, G1).load(LG), 0)
            gw = s_w.slice(0, G1).load(LG)
            wi = (gr // 32) * EP + ge
            mw = s_mask.gather(wi, 0)
            low = (gl.full([G1], 1, gl.uint32, LG) << (gr % 32).to(gl.uint32)) - 1
            rank = s_cnt.gather(wi, 0) + _bcnt(mw & low)
            pos = gl.where(gmask, s_base.gather(ge, 0) + rank, 0)
            if MODE == 0:
                gl.store(TopkIds + g, ge.to(gl.int16), mask=gmask)
            gl.store(ScatterIndx + g, pos.to(idx_ty), mask=gmask)
            # the outputs by position cover 0..T * K - 1: through LDS (upper halves), then contiguous stores
            s_col.scatter(g, gl.where(gmask, G1 + pos, G1 + g), 0)
            s_w.scatter(gw, gl.where(gmask, G1 + pos, G1 + g), 0)
            gl.store(GatherIndx + g, s_col.slice(G1, G1).load(LG).to(idx_ty), mask=gmask)
            gl.store(GateScal + g, s_w.slice(G1, G1).load(LG).to(out_ty), mask=gmask)


@gluon.jit
def routing_sort_blocks_gluon(
    TopkIds,  # [T, K] int16 (MODE 1 output)
    Wscr,  # [T * K] row-order weights (MODE 1 output)
    Cnt,  # [n_blk, EP] int32: phase 0 writes each block's expert counts, phase 1 turns them into the blocks' bases
    Rank,  # [T * K] int32: rank of each gate among its block's gates of its expert
    Hist,  # [E] int32
    TokenOffsRaw,  # [E + 1] int32
    TokenOffsPad,  # [E + 1] int32
    BlockPidMap,  # [max_n_tiles] int32
    GatherIndx,  # [T * K]
    ScatterIndx,  # [T * K]
    GateScal,  # [T * K]
    T,
    max_n_tiles,
    n_blk,
    E: gl.constexpr,
    EP: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M_LOG2: gl.constexpr,
    CB: gl.constexpr,  # rows per block (power of two, multiple of 32)
    NBP: gl.constexpr,  # next_pow2(n_blk)
    MTP: gl.constexpr,  # next_pow2(max_n_tiles)
    NUM_WARPS: gl.constexpr,
    PHASE: gl.constexpr,  # 0: block counts + ranks; 1: offsets (per program) + placement, program 0 the maps
    QPT: gl.constexpr = 4,  # phase 1: gates per thread
    FOLD_TAIL: gl.constexpr = 0,  # native folded-tail ExptData tile count (0=stock)
    TokenOffsPad2=None,
    BlockPidMap2=None,
    max_n_tiles2=0,
    HAS_MAP2: gl.constexpr = False,
    BLOCK_M2_LOG2: gl.constexpr = 7,
    FOLD_TAIL2: gl.constexpr = 0,
    MTP2: gl.constexpr = 1,
):
    """Expert sort of T * K gates for many rows, in two launches after the top-k tiles (no cross-program waiting):
    0 writes each CB-row block's expert counts and every gate's rank in its block; 1 (every program) sums the
    counts into expert offsets and block bases and places its gates at base + rank (token order within an expert);
    its program 0 also writes Hist / offsets / tile map."""
    NWORDS: gl.constexpr = CB // 32
    G: gl.constexpr = CB * K
    out_ty: gl.constexpr = GateScal.dtype.element_ty
    idx_ty: gl.constexpr = GatherIndx.dtype.element_ty
    SH1: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    L1: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    LW: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, NUM_WARPS], [1, 0])
    if PHASE == 1:
        # every program: expert offsets from all blocks' counts (a few KB per block), its gates' block bases
        LC: gl.constexpr = gl.BlockedLayout([NBP, 1], [1, 32], [1, NUM_WARPS], [1, 0])
        bb = gl.arange(0, NBP, layout=gl.SliceLayout(1, LC))[:, None]
        ee = gl.arange(0, EP, layout=gl.SliceLayout(0, LC))[None, :]
        cv = gl.where(bb < n_blk, gl.load(Cnt + gl.minimum(bb, n_blk - 1) * EP + ee), 0)
        cnt = gl.sum(cv, axis=0)
        if FOLD_TAIL > 0:
            ntl = gl.where(cnt > 0, gl.maximum(1, (cnt + ((1 << BLOCK_M_LOG2) - 1 - FOLD_TAIL)) >> BLOCK_M_LOG2), 0)
        else:
            ntl = (cnt + ((1 << BLOCK_M_LOG2) - 1)) >> BLOCK_M_LOG2
        hv = gl.convert_layout(cnt.to(gl.int64) | (ntl.to(gl.int64) << 32), L1)
        hx = gl.associative_scan(hv, 0, _add) - hv
        e1 = gl.arange(0, EP, layout=L1)
        em = e1 < E
        offs = (hx & 0xFFFFFFFF).to(gl.int32)
        # gates [q0, q0 + NQ) of this program lie in blocks bq0..bq0 + NBQ - 1
        NQ: gl.constexpr = 32 * NUM_WARPS * QPT
        NBQ: gl.constexpr = (NQ + G - 1) // G
        q0 = gl.program_id(0) * NQ
        bq0 = q0 // G
        s_base = gl.allocate_shared_memory(gl.int32, [NBQ, EP], gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]))
        cex = gl.associative_scan(cv, 0, _add) - cv
        for j in gl.static_range(NBQ):
            s_base.slice(j, 1, 0).store(
                (gl.convert_layout(offs, gl.SliceLayout(0, LC))[None, :]
                 + gl.sum(gl.where(bb == bq0 + j, cex, 0), axis=0)[None, :]))
        if gl.program_id(0) == 0:
            texc = (hx >> 32).to(gl.int32)
            nt1 = (hv >> 32).to(gl.int32)
            n_tiles = gl.sum(gl.where(em, nt1, 0), axis=0)
            gl.store(Hist + e1, (hv & 0xFFFFFFFF).to(gl.int32), mask=em)
            gl.store(TokenOffsRaw + e1, offs, mask=em)
            gl.store(TokenOffsPad + e1, texc, mask=em)
            gl.store(TokenOffsRaw + E, T * K)
            gl.store(TokenOffsPad + E, n_tiles)
            _tile_map(texc, nt1, em, e1, n_tiles, BlockPidMap, max_n_tiles, MTP, NUM_WARPS)
        if HAS_MAP2:
            if gl.program_id(0) == 1:
                if FOLD_TAIL2 > 0:
                    ntl2 = gl.where(cnt > 0, gl.maximum(1, (cnt + ((1 << BLOCK_M2_LOG2) - 1 - FOLD_TAIL2)) >> BLOCK_M2_LOG2), 0)
                else:
                    ntl2 = (cnt + ((1 << BLOCK_M2_LOG2) - 1)) >> BLOCK_M2_LOG2
                nt2 = gl.convert_layout(ntl2, L1)
                texc2 = gl.associative_scan(nt2, 0, _add) - nt2
                n_tiles2 = gl.sum(gl.where(em, nt2, 0), axis=0)
                gl.store(TokenOffsPad2 + e1, texc2, mask=em)
                gl.store(TokenOffsPad2 + E, n_tiles2)
                _tile_map(texc2, nt2, em, e1, n_tiles2, BlockPidMap2, max_n_tiles2, MTP2, NUM_WARPS)
        gl.barrier()
        LP: gl.constexpr = gl.BlockedLayout([QPT], [32], [NUM_WARPS], [0])
        qid = q0 + gl.arange(0, NQ, layout=LP)
        qm = qid < T * K
        qc = gl.minimum(qid, T * K - 1)
        qe = gl.load(TopkIds + qc).to(gl.int32)
        pos = s_base.reshape([NBQ * EP]).gather(gl.minimum(qc // G - bq0, NBQ - 1) * EP + qe, 0) + gl.load(Rank + qc)
        gw = gl.load(Wscr + qc)
        gl.store(ScatterIndx + qid, pos.to(idx_ty), mask=qm)
        gl.store(GatherIndx + pos, qid.to(idx_ty), mask=qm)
        gl.store(GateScal + pos, gw.to(out_ty), mask=qm)
    elif PHASE == 0:
        blk = gl.program_id(0)
        LG: gl.constexpr = gl.BlockedLayout([max(G // (32 * NUM_WARPS), 1)], [32], [NUM_WARPS], [0])
        s_mask = gl.allocate_shared_memory(gl.uint32, [NWORDS * EP], SH1)
        s_cnt = gl.allocate_shared_memory(gl.int32, [NWORDS * EP], SH1)
        s_mask.store(gl.zeros([NWORDS * EP], gl.uint32, L1))
        # this block's row bitmasks per expert (order-free OR: deterministic)
        g = gl.arange(0, G, layout=LG)
        gid = blk * G + g
        gm = gid < T * K
        gc = gl.where(gm, gl.load(TopkIds + gl.minimum(gid, T * K - 1)).to(gl.int32), 0)
        gr = g // K
        s_mask.atomic_scatter_or(gl.full([G], 1, gl.uint32, LG) << (gr % 32).to(gl.uint32), (gr // 32) * EP + gc, 0, mask=gm)
        gl.barrier()
        pc = _bcnt(s_mask.reshape([NWORDS, EP]).load(LW))
        gl.store(Cnt + blk * EP + gl.arange(0, EP, layout=gl.SliceLayout(0, LW)), gl.sum(pc, axis=0))
        wi = (gr // 32) * EP + gc
        low = (gl.full([G], 1, gl.uint32, LG) << (gr % 32).to(gl.uint32)) - 1
        if NWORDS == 1:
            gl.store(Rank + gid, _bcnt(s_mask.gather(wi, 0) & low), mask=gm)
        else:
            s_cnt.reshape([NWORDS, EP]).store(gl.associative_scan(pc, 0, _add) - pc)
            # each gate's rank among the block's gates of its expert (earlier rows first), for phase 2
            gl.store(Rank + gid, s_cnt.gather(wi, 0) + _bcnt(s_mask.gather(wi, 0) & low), mask=gm)
