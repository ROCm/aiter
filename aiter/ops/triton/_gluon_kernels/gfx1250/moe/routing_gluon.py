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
