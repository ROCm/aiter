# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/sgl-project/sglang/pull/49704
"""Causal FP8 extend (prefill) attention on gfx950 in FlyDSL: head size 64 or 128,
GQA a power of two up to 32.

Query `[tokens, gqa * kv_heads, head_size]` over the paged FP8 e4m3 KV cache in the
`ROCM_AITER_FA` layout, causal, optionally with a sliding window; BF16 output. A
request's cached prefix and new tokens form one key range (the new tokens' K/V are
already in the cache), so there is no prefix/new split and no merge.

The head is handled in 64-dim planes: K and V tiles are stored per plane, QK chains
one MFMA per plane and PV runs one 32-dim output tile per 32 dims.

One workgroup is 128 // gqa query tokens x one KV head (128 query columns) on 4
waves (16 tokens at gqa 8). The
kernel works in transposed form on 32x32x64 scaled FP8 MFMAs: S^T = K Q^T per 128-key
tile, with Q^T held in registers. P is FP8 e4m3, encoded against the running row
maximum m with P(m) = 2^bias, and feeds the PV MFMA directly; the row sums come from
the same P bytes, so keys whose P rounds to zero drop out of numerator and denominator.

The BF16 query is cast to FP8 in-kernel, and P is either e4m3(exp2(s c + bias - m))
(exp2 + RNE e4m3), or, with `exp_free`, the e4m3 code 8 z + 56 for z = log2(P),
computed by the QK MFMA (no exponential or FP8 conversion per element). With
`exp_free`, codes below 8 are e4m3 subnormals and codes below 0.5 round to zero.

K/V tiles are LDS-DMA'd one 16-row block per instruction through per-block buffer
descriptors, so rows past a request read as zero. `nbuf` LDS stages (see `_nbuf`),
with 16-byte chunks
XOR-swizzled by row for conflict-free K and transposed V reads.
"""

import functools
import math
import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl.expr import arith, range_constexpr
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, _to_raw, buf_base_i64

PLANE = 64  # head dims per K / V plane (one 32x32x64 QK MFMA)
NW = 4  # waves per workgroup
TILE = 128  # keys per tile
PAGE = 16  # rows per LDS-DMA block
LOG2E = 1.4426950408889634
LOG2_448 = math.log2(448.0)  # P = 448 at the running maximum: the largest e4m3
CODE_PER_OCTAVE = 8.0
CODE_ONE = 56.0  # e4m3 code of 1.0
MAX_CODE_BIAS = (126.0 - CODE_ONE) / CODE_PER_OCTAVE  # code 126 = 448
NO_REF = -1.0e30  # reference of a column that has only seen masked keys


def _f32(v):
    return arith.constant(float(v), type=T.f32)


def _i32c(v):
    return arith.constant(int(v), type=T.i32)


def _vec(raw, n, dt=fx.Float32):
    return fx.Vector(_to_raw(raw), shape=n, dtype=dt)


def _cat(a, b, n, dt=fx.Int32):
    return _to_raw(_vec(a, n, dt).shuffle(_vec(b, n, dt), list(range(2 * n))))


def _allreduce32(x_f32):
    """Max of x over lanes l and l ^ 32: permlane32_swap(x, x) returns {own, partner}
    in some order per lane."""
    i32 = ir.IntegerType.get_signless(32)
    pair = ir.Type.parse("!llvm.struct<(i32, i32)>")
    raw = arith.bitcast(T.i32, _to_raw(x_f32))
    sw = _rocdl.permlane32_swap(pair, raw, raw, False, True)
    a = arith.bitcast(T.f32, llvm.extractvalue(i32, sw, [0]))
    b = arith.bitcast(T.f32, llvm.extractvalue(i32, sw, [1]))
    return arith.maximumf(a, b)


def _cvt_u8(x_f32, byte, old):
    """v_cvt_pk_u8_f32: byte `byte` of old <- saturate_u8(round(x))."""
    return llvm.call_intrinsic(
        T.i32, "llvm.amdgcn.cvt.pk.u8.f32", [x_f32, _i32c(byte), old], [], []
    )


def _mul_legacy(a, b):
    """v_mul_legacy_f32: a target intrinsic, so it is not packed into v_pk_mul_f32,
    and the hazard recognizer sees it (it may read fresh MFMA accumulators)."""
    return llvm.call_intrinsic(T.f32, "llvm.amdgcn.fmul.legacy", [a, b], [], [])


def _scale_np(vec_raw, n, a):
    """Vec * a as n non-packed multiplies."""
    v = _vec(vec_raw, n)
    return _to_raw(
        fx.Vector.from_elements(
            [fx.Float32(_mul_legacy(_to_raw(v[i]), a)) for i in range(n)], fx.Float32
        )
    )


def _tree_max(vals):
    """Max of a list of raw f32 (pairwise; the compiler folds it into v_max3)."""
    vals = list(vals)
    while len(vals) > 1:
        nxt = [arith.maximumf(vals[i], vals[i + 1]) for i in range(0, len(vals) - 1, 2)]
        if len(vals) % 2:
            nxt.append(vals[-1])
        vals = nxt
    return vals[0]


def _scope_kwargs(scopes, sc):
    """Alias / noalias scopes for an access to LDS stage sc (None: no metadata)."""
    if sc is None:
        return {}
    return {
        "alias_scopes": ir.ArrayAttr.get([scopes[sc]]),
        "noalias_scopes": ir.ArrayAttr.get(
            [scopes[i] for i in range(len(scopes)) if i != sc]
        ),
    }


def _sclamp16(x):
    """clamp(x, 0, 16) for a wave-uniform i32 on the scalar unit."""
    return llvm.InlineAsmOp(
        T.i32,
        [_to_raw(fx.Int32(x))],
        "s_max_i32 $0, $1, 0\n\ts_min_i32 $0, $0, 16",
        "=&s,s,~{scc}",
    ).result


def _uniform(x):
    return fx.Int32(_rocdl.readfirstlane(T.i32, _to_raw(fx.Int32(x))))


@functools.lru_cache(maxsize=64)
def _launcher(
    hk,
    kv_s0,
    kv_s1,
    kv_sh,
    scale,
    logb,
    bias,
    ppb,
    window,
    exp_free,
    gqa,
    hd,
    q_is_fp8=False,
    nbuf=3,
):
    # hk: KV heads; kv_s0 / kv_s1 / kv_sh: page, row and head strides of the cache
    # (bytes); logb: binary-search depth over the requests; ppb: 16-row blocks per page;
    # window: sliding window (0 = none), query p sees keys p - window + 1 .. p;
    # exp_free: Mitchell codes (BF16 query) instead of exp2 + RNE e4m3 (FP8 query);
    # gqa: query heads per KV head (a power of two <= 32, so a wave's 32 columns hold
    # 32 // gqa tokens x gqa heads); hd: head size (64 or 128);
    # q_is_fp8: q is FP8 e4m3 whose per-tensor descale is the q_scale argument (true
    # q = fp8 * q_scale); its bytes feed the QK MFMA unchanged.
    # nbuf: LDS stages; tile j + nbuf - 1 is DMA'd while tile j is computed.
    NBUF = nbuf
    BQ = NW * 32 // gqa  # query tokens per workgroup
    NPL = hd // PLANE  # K / V planes
    NDT = hd // 32  # 32-dim output tiles
    STAGE = 2 * TILE * hd  # K + V bytes of one LDS stage
    # exp_free spends fewer VALU cycles per key, so it runs 64-key softmax steps at 4
    # waves / SIMD; the exact softmax runs 128-key steps at 3. With two planes, both
    # run 64-key steps at 2 (registers and LDS).
    sub = 64 if (exp_free or NPL > 1) else TILE  # keys per softmax step
    mts = sub // 32  # 32-key MFMA row tiles per step
    nsub = TILE // sub
    waves_per_eu = (4 if exp_free else 3) if NPL == 1 else 2
    s1w = kv_s1 // 4
    nid = 2 if ppb == 1 else 1  # page-id loads per wave and tile
    # Both modes run S in "code" units out of the QK MFMA (query pre-scaled, column
    # offsets as the accumulator input): exp_free codes are 8 log2(P) + 56; the exp2
    # mode's are log2(P) itself, the exponent argument.
    cpo = CODE_PER_OCTAVE if exp_free else 1.0
    code_ref = cpo * bias + (CODE_ONE if exp_free else 0.0)  # running maximum
    code_scale = cpo * float(scale) * LOG2E

    @fx.struct
    class Lds:
        kv: fx.Array[fx.Int8, NBUF * STAGE, 16]

    @flyc.kernel(name="fp8_extend_attention")
    def kernel(
        q: fx.Tensor,
        k: fx.Tensor,
        v: fx.Tensor,
        out: fx.Tensor,
        cuq: fx.Tensor,
        seqlens: fx.Tensor,
        table: fx.Tensor,
        qd: fx.Tensor,
        kd: fx.Tensor,
        vd: fx.Tensor,
        num_seqs: fx.Int32,
        nqb: fx.Int32,
        bt_s0: fx.Int32,
        q_s0: fx.Int32,
        o_s0: fx.Int32,
        ws: fx.Tensor,
        cnt: fx.Tensor,
        nsw: fx.Int32,
        nsplit: fx.Int32,
        split_tiles: fx.Int32,
    ):
        pid = fx.block_idx.x
        tid = fx.thread_idx.x
        wave = _uniform(tid // 64)
        lane = tid % 64
        col = lane % 32
        hl = lane // 32
        # Grid: the q-blocks, longest first, then nsw split-KV slots (request,
        # split, KV head) of decode rows. Splits are at most split_tiles long, so
        # they fill in behind long extend blocks instead of delaying them.
        nqs = nqb * hk
        in_split = pid >= nqs
        ps = in_split.select(pid - nqs, fx.Int32(0))
        h = in_split.select(ps, pid) % hk
        qb = nqb - 1 - pid // hk
        ksp = (ps // hk) % nsplit

        cu_r = buffer_ops.create_buffer_resource(cuq, max_size=True)
        sl_r = buffer_ops.create_buffer_resource(seqlens, max_size=True)
        bt_r = buffer_ops.create_buffer_resource(table, max_size=True)
        sc_r = [
            buffer_ops.create_buffer_resource(x, max_size=True) for x in (qd, kd, vd)
        ]
        ws_r = buffer_ops.create_buffer_resource(ws, max_size=True)

        def sload(r, i):
            return fx.Int32(
                buffer_ops.buffer_load(r, i, vec_width=1, dtype=T.i32, is_scalar=True)
            )

        # request owning q-block qb in the grid numbering cu_q[s] // BQ + s
        lo = fx.Int32(0)
        hi = num_seqs
        for _ in range_constexpr(logb):
            mid = (lo + hi) // 2
            go = lo < hi
            val = sload(cu_r, mid) // BQ + mid
            lo = (go & (val <= qb)).select(mid + 1, lo)
            hi = (go & (val > qb)).select(mid, hi)
        seq = lo - 1
        seq = (seq > 0).select(seq, fx.Int32(0))
        seq = in_split.select(ps // hk // nsplit, seq)
        q_start = sload(cu_r, seq)
        q_len = sload(cu_r, seq + 1) - q_start
        local = in_split.select(fx.Int32(0), qb - (q_start // BQ + seq))
        # A slot not serving its row (a split slot of a non-decode row, or the
        # q-block of a decode row when the split slots take it) runs as a q-block
        # past the row's end: no tiles, stores out of bounds.
        skip = in_split.select(q_len != 1, (q_len == 1) & (nsw > 0))
        local = skip.select(fx.Int32(1 << 20), local)
        valid = (local * BQ < q_len) & (local >= 0)
        # Decode row (one query token): all 4 waves take wave 0's columns and split
        # every key tile four ways (32 keys each); the partial softmax states are
        # merged through LDS at the end. Workgroup-uniform.
        dec = valid & (q_len == 1)
        seq_len = sload(sl_r, seq)
        ctx = seq_len - q_len
        q_scale, k_descale, v_descale = [
            arith.bitcast(T.f32, _to_raw(sload(r, 0))) for r in sc_r
        ]
        # Non-empty splits of the row (the arrival count), from its tile range
        # [tw0, cdiv(seq_len, TILE)); slots past it, and skipped slots, do nothing.
        tw0 = fx.Int32(0)
        if fx.const_expr(window):
            tw0 = ctx - (window - 1)
            tw0 = (tw0 > 0).select(tw0, fx.Int32(0)) // TILE
        nsr = ((seq_len + TILE - 1) // TILE - tw0 + split_tiles - 1) // split_tiles
        nsr = (nsr > 1).select(nsr, fx.Int32(1))
        nsr = in_split.select(nsr, fx.Int32(1))
        nsr = skip.select(fx.Int32(0), nsr)
        live = ksp < nsr

        # Each mode traces its own copy of everything below: a shared prologue (Q
        # fragments, addresses) stays live across both paths and costs the prefill
        # loop registers.
        lds = fx.SharedAllocator().allocate(Lds).peek()
        lptr = lds.kv.ptr

        def body(dec_mode):
            blk_end = (local * BQ + BQ < q_len).select(local * BQ + BQ, q_len)
            n_tiles = (ctx + blk_end + TILE - 1) // TILE
            n_tiles = valid.select(n_tiles, fx.Int32(0))
            # tiles below `interior` are visible to every query of the block: no masks
            interior = (ctx + local * BQ + 1) // TILE
            interior = (interior < n_tiles).select(interior, n_tiles)
            last_page = (seq_len - 1) // PAGE
            last_page = (last_page > 0).select(last_page, fx.Int32(0))
            if fx.const_expr(window):
                # first key any query of the block sees, its tile t0 (the loops count
                # tiles from t0), and the first tile every query of the block sees in
                # full (the window bound is masked below it)
                lo_key = ctx + local * BQ - (window - 1)
                lo_key = (lo_key > 0).select(lo_key, fx.Int32(0))
                t0 = valid.select(lo_key // TILE, fx.Int32(0))
                lo_page = lo_key // PAGE
                lo_full = ctx + blk_end - window
                lo_full = (lo_full > 0).select(lo_full, fx.Int32(0))
                lo_full = (lo_full + TILE - 1) // TILE
            else:
                t0 = fx.Int32(0)
                lo_full = fx.Int32(0)
            ns = nsr
            if fx.const_expr(dec_mode):
                # split ksp takes tiles [t0 + ksp sp, + sp) of the row (t0 == tw0)
                s_lo = t0 + ksp * split_tiles
                s_hi = (s_lo + split_tiles < n_tiles).select(
                    s_lo + split_tiles, n_tiles
                )
                t0 = in_split.select(s_lo, t0)
                n_tiles = in_split.select(s_hi, n_tiles)
            bt_row = seq * bt_s0
            s127 = _i32c(127)  # E8M0 2^0

            # Q^T B operand: column col -> token local * 16 + 4 wave + col // 8, head
            # h * 8 + col % 8; lane half hl holds dims 32 hl .. 32 hl + 31. The block's
            # first token is in the 64-bit descriptor base and the bound covers the
            # block's tokens of the request: rows past it read as zero, and the 32-bit
            # offsets stay within one block.
            blk_rows = q_len - local * BQ
            blk_rows = (blk_rows < BQ).select(blk_rows, fx.Int32(BQ))
            blk_rows = (blk_rows > 0).select(blk_rows, fx.Int32(0))
            # The clamp lowers to v_med3 (no scalar form); a VGPR bound puts the Q and
            # O descriptors in VGPRs and every access in a readfirstlane waterfall.
            # The value derives from pid and scalar loads only, so it is wave-uniform.
            blk_rows = _uniform(blk_rows)
            blk_tok = fx.Int64(q_start) + fx.Int64(local * BQ)
            q_base = buf_base_i64(q)
            q_rs = buffer_ops.create_buffer_resource_from_addr(
                _to_raw(q_base + blk_tok * fx.Int64(q_s0)),
                num_records_bytes=_to_raw(fx.Int64(blk_rows) * fx.Int64(q_s0)),
            )
            wave_q = fx.Int32(0) if dec_mode else wave
            tok_b = wave_q * (32 // gqa) + col // gqa  # token within the block
            tok = local * BQ + tok_b
            head = h * gqa + col % gqa
            q_res = None
            if fx.const_expr(q_is_fp8):
                # The FP8 bytes are the QK MFMA operand as given (no second rounding).
                # c = q_descale k_descale 8 log2(e) scale splits into the E8M0 B scale
                # 2^e, e = floor(log2 c), and the residual q_res = c 2^-e in [1, 2),
                # applied to the raw scores in softmax_step.
                # byte offsets (1 byte / element); loads 2 p, 2 p + 1 read plane p, 32
                # dims (8 words) each lane half, planes 64 bytes apart
                q_off = (tok_b * q_s0 + head * hd + hl * 32) // 4
                qw = []
                for i4 in range_constexpr(2 * NPL):
                    v4 = _vec(
                        buffer_ops.buffer_load(
                            q_rs,
                            q_off + 4 * i4 + (i4 // 2) * 8,
                            vec_width=4,
                            dtype=T.i32,
                        ),
                        4,
                        fx.Int32,
                    )
                    qw.extend(_to_raw(v4[e]) for e in range(4))
                c_t = arith.mulf(arith.mulf(k_descale, _f32(code_scale)), q_scale)
                t_bits = arith.bitcast(T.i32, c_t)
                e_q = arith.subi(
                    arith.andi(arith.shrui(t_bits, _i32c(23)), _i32c(255)), _i32c(127)
                )
                e_q = arith.maxsi(arith.minsi(e_q, _i32c(126)), _i32c(-126))
                q_res = arith.mulf(
                    c_t,
                    arith.bitcast(
                        T.f32, arith.shli(arith.subi(_i32c(127), e_q), _i32c(23))
                    ),
                )
                q_sb = arith.addi(_i32c(127), e_q)
            else:
                q_off = (tok_b * q_s0 + (head * hd + hl * 32) * 2) // 4
                qd16: list = []
                for i4 in range_constexpr(4 * NPL):
                    # loads 4 p .. 4 p + 3 read plane p, PLANE dims (32 words) per plane
                    v4 = _vec(
                        buffer_ops.buffer_load(
                            q_rs,
                            q_off + 4 * i4 + (i4 // 4) * 16,
                            vec_width=4,
                            dtype=T.i32,
                        ),
                        4,
                        fx.Int32,
                    )
                    qd16.extend(_to_raw(v4[e]) for e in range(4))
                fq = []
                for d in qd16:
                    fq.append(arith.bitcast(T.f32, arith.shli(d, _i32c(16))))
                    fq.append(arith.bitcast(T.f32, arith.andi(d, _i32c(-65536))))
                # S in code units needs Q pre-multiplied by c = 8 log2(e) scale k_descale.
                # Q is cast as fp8(clamp(q c 2^-e)) with the smallest integer
                # e >= log2(c q_scale), so queries within the static q scale's FP8 range
                # (|q| <= 448 q_scale) are not clipped, and the QK MFMA's E8M0 B scale 2^e
                # restores c exactly.
                c_q = arith.mulf(k_descale, _f32(code_scale))
                t_bits = arith.bitcast(T.i32, arith.mulf(c_q, q_scale))
                t_exp = arith.subi(
                    arith.andi(arith.shrui(t_bits, _i32c(23)), _i32c(255)), _i32c(127)
                )
                t_frac = arith.andi(t_bits, _i32c(0x7FFFFF))
                e_q = arith.select(
                    arith.cmpi(arith.CmpIPredicate.ne, t_frac, _i32c(0)),
                    arith.addi(t_exp, _i32c(1)),
                    t_exp,
                )
                e_q = arith.maxsi(arith.minsi(e_q, _i32c(126)), _i32c(-126))
                inv_q = arith.mulf(
                    c_q,
                    arith.bitcast(
                        T.f32, arith.shli(arith.subi(_i32c(127), e_q), _i32c(23))
                    ),
                )
                q_sb = arith.addi(_i32c(127), e_q)
                fq = [
                    arith.maximumf(
                        arith.minimumf(arith.mulf(x, inv_q), _f32(448.0)), _f32(-448.0)
                    )
                    for x in fq
                ]
                qw = []
                for w4 in range_constexpr(8 * NPL):
                    e0 = 4 * w4
                    hw = _rocdl.cvt_pk_fp8_f32(
                        T.i32, fq[e0], fq[e0 + 1], llvm.mlir_poison(T.i32), False
                    )
                    qw.append(
                        _rocdl.cvt_pk_fp8_f32(T.i32, fq[e0 + 2], fq[e0 + 3], hw, True)
                    )
            qf = [
                _to_raw(
                    fx.Vector.from_elements(
                        [fx.Int32(w) for w in qw[8 * pl : 8 * pl + 8]], fx.Int32
                    )
                )
                for pl in range(NPL)
            ]
            qpos = ctx + tok

            k_base = buf_base_i64(k)
            v_base = buf_base_i64(v)

            # one alias scope per LDS stage: reads of stage s wait only for the DMA into s
            _scopes = ir.Attribute.parse(
                "["
                + ", ".join(
                    f"#llvm.alias_scope<id = distinct[{i + 1}]<>, "
                    "domain = #llvm.alias_scope_domain<id = distinct[0]<>>>"
                    for i in range(NBUF)
                )
                + "]"
            )
            _sc = [_scopes[i] for i in range(NBUF)]

            def _scope_kw(sc):
                return _scope_kwargs(_sc, sc)

            # loader: wave w fills rows 16 (2 w + n) .. + 15 of a tile's K and V; lane ->
            # row 16 n + lane // 4, physical chunk lane % 4 holding logical chunk
            # (lane % 4) ^ swizzle(row). K rows use the swz_k formula of the K reads below,
            # V rows swizzle for the transposed V reads.
            swz_w = ((lane // 8) + 2 * (lane // 32)) % 4
            lc_w = fx.Int32(arith.xori(_to_raw(lane % 4), _to_raw(swz_w)))
            row_w = lane // 4
            swz_wk = (row_w + row_w // 4) % 4
            lc_wk = fx.Int32(arith.xori(_to_raw(lane % 4), _to_raw(swz_wk)))
            # The head offset goes into the descriptor base: in the cache layout the head
            # stride exceeds the row stride, and the per-block bound covers rows only.
            voff_b = ((lane // 4) * s1w + lc_w * 4) * 4
            voff_bk = ((lane // 4) * s1w + lc_wk * 4) * 4
            h_off = fx.Int64(h) * fx.Int64(kv_sh)

            def pages(tile):
                # Page ids of this wave's two 16-row blocks of `tile`, clamped to the
                # request; vector loads with a uniform address (a scalar load after LDS
                # DMAs gets a conservative vmcnt(0)). Blocks 2 k and 2 k + 1 share a page
                # when pages hold more than 16 rows.
                ids = []
                for n in range_constexpr(nid):
                    pi = tile * 8 + wave * 2 + n
                    pc = (pi < last_page).select(pi, last_page)
                    if fx.const_expr(ppb > 1):
                        pc = pc // ppb
                    ids.append(
                        _to_raw(
                            buffer_ops.buffer_load(
                                bt_r, bt_row + pc, vec_width=1, dtype=T.i32
                            )
                        )
                    )
                return ids

            wave_lds = _uniform(wave * 2048)

            def issue_dma(tile, stage_off, ids, sc):
                # LDS DMA: lane l of instruction (K or V, block n) lands at M0 + 16 l.
                nrec = []
                sub_off = []
                if fx.const_expr(ppb > 1):
                    # the 16-row block inside the page (clamped like the page id); block
                    # 2 k + 1 is the next 16 rows of the same page
                    pi = tile * 8 + wave * 2
                    pc = (pi < last_page).select(pi, last_page)
                    o0 = fx.Int64(_uniform(ids[0])) * fx.Int64(kv_s0) + fx.Int64(
                        (pc % ppb) * (PAGE * kv_s1)
                    )
                    sub_off = [o0, o0 + fx.Int64(PAGE * kv_s1)]
                for n in range_constexpr(2):
                    nv = seq_len - (tile * 8 + wave * 2 + n) * PAGE
                    if fx.const_expr(window):
                        # blocks wholly before the window are never read: they may be
                        # unmapped or reused
                        nv = (tile * 8 + wave * 2 + n >= lo_page).select(
                            nv, fx.Int32(0)
                        )
                    nrec.append(fx.Int32(_sclamp16(nv)) * kv_s1)
                for ui, base in enumerate((k_base, v_base)):
                    for pl in range_constexpr(NPL):
                        # plane pl: the rows' bytes PLANE pl .., stored as its own
                        # [TILE, PLANE] tile
                        for n in range_constexpr(2):
                            rs = buffer_ops.create_buffer_resource_from_addr(
                                _to_raw(
                                    base
                                    + h_off
                                    + (
                                        sub_off[n]
                                        if ppb > 1
                                        else fx.Int64(_uniform(ids[n]))
                                        * fx.Int64(kv_s0)
                                    )
                                ),
                                num_records_bytes=_to_raw(fx.Int64(nrec[n])),
                            )
                            dst = wave_lds + (
                                stage_off + (ui * NPL + pl) * (TILE * PLANE) + n * 1024
                            )
                            _rocdl.raw_ptr_buffer_load_lds(
                                rs,
                                fx.to_llvm_ptr(lptr + fx.Int64(dst)),
                                _i32c(16),
                                _to_raw((voff_bk if ui == 0 else voff_b) + PLANE * pl),
                                _i32c(0),
                                _i32c(0),
                                **_scope_kw(sc),
                            )

            # K reads: lane (col, hl) reads key 32 mt + col, logical chunks 2 hl, 2 hl + 1;
            # swz_k(row) = (row + row // 4) % 4, as the loader's swz_wk
            swz_k = (col + col // 4) % 4
            k_rd = [
                col * PLANE
                + fx.Int32(arith.xori(_to_raw(fx.Int32(2) * hl + u), _to_raw(swz_k)))
                * 16
                for u in range_constexpr(2)
            ]
            # transposed V reads: lane (G, i) of read r addresses key
            # 64 ks + 32 (r // 2) + 16 (r % 2) + key0 of plane dt // 2, logical chunk
            # 2 (dt % 2) + G % 2, byte 8 (i % 2)
            gq = lane // 16
            li = lane % 16
            kk = li // 2
            key0 = 8 * (kk // 4) + 4 * hl + kk % 4
            swz_v = (2 * hl + (kk % 4) // 2 + 2 * (kk // 4)) % 4
            v_rd = [
                (NPL + dt // 2) * (TILE * PLANE)
                + key0 * PLANE
                + fx.Int32(arith.xori(_to_raw(2 * (dt % 2) + gq % 2), _to_raw(swz_v)))
                * 16
                + (li % 2) * 8
                for dt in range_constexpr(NDT)
            ]

            zero16 = _to_raw(fx.full(16, 0.0, fx.Float32))
            zero4 = _to_raw(fx.full(4, 0.0, fx.Float32))
            # Row sums on one 16x16x128 MFMA per 64 keys: lane l's 32 P bytes are read as
            # column l % 16, k-group l // 16, so the group parity is the column half; A row
            # i keeps (ones) only the groups of parity (i // 4) % 2, which puts column
            # l % 32's sum in the rows lane l receives.
            sel_ok = ((lane // 16) % 2) == (((lane % 16) // 4) % 2)
            ones_sel = _to_raw(
                fx.Vector.from_elements(
                    [sel_ok.select(fx.Int32(0x38383838), fx.Int32(0))] * 8, fx.Int32
                )
            )

            def mfma16(a, b, acc):
                return fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                    T.vec(4, T.f32), [a, b, acc, 0, 0, 0, s127, 0, s127]
                )

            def mfma(a, b, acc, sb=s127):
                return fx.rocdl.mfma_scale_f32_32x32x64_f8f6f4(
                    T.vec(16, T.f32), [a, b, acc, 0, 0, 0, s127, 0, sb]
                )

            def softmax_step(
                j, stage_off, si, o_acc, mref, thr, l_run, masked, sc, dec_mode=False
            ):
                # Keys sub * si .. of tile j: mts row tiles of 32 keys. State: mref = the
                # exponent offset bias - m as a pair (exact) or the code-offset tile
                # (exp_free); thr = the score above which the reference must move (raw S
                # units, or code units); l_run = the row sum (a pair).
                # dec_mode: the wave's own row tile (32 keys) of tile j only.
                nmt = 1 if dec_mode else mts
                kfr = []
                for t in range_constexpr(nmt):
                    mt = wave if dec_mode else si * mts + t
                    kp = []
                    for pl in range_constexpr(NPL):
                        parts = [
                            llvm.load(
                                T.vec(4, T.i32),
                                fx.to_llvm_ptr(
                                    lptr
                                    + fx.Int64(
                                        stage_off
                                        + (pl * TILE + mt * 32) * PLANE
                                        + k_rd[u]
                                    )
                                ),
                                alignment=16,
                                **_scope_kw(sc),
                            )
                            for u in range_constexpr(2)
                        ]
                        kp.append(_cat(parts[0], parts[1], 4))
                    kfr.append(kp)
                # codes: S in code units plus the column's offset (accumulator input),
                # one MFMA per plane chained through the accumulator
                s = []
                for t in range_constexpr(nmt):
                    # FP8 q: the offsets join after the residual scale, not as MFMA input
                    acc = zero16 if fx.const_expr(q_is_fp8) else mref
                    for pl in range_constexpr(NPL):
                        acc = mfma(kfr[t][pl], qf[pl], acc, q_sb)
                    s.append(acc)
                ninf = fx.Float32(float("-inf"))
                flat = []
                for t in range_constexpr(nmt):
                    mt = wave if dec_mode else si * mts + t
                    x = _vec(s[t], 16)
                    if fx.const_expr(q_is_fp8):
                        x = [
                            fx.Float32(
                                llvm.call_intrinsic(
                                    T.f32,
                                    "llvm.fma.f32",
                                    [_to_raw(x[r]), q_res, _to_raw(mref)],
                                    [],
                                    [],
                                )
                            )
                            for r in range(16)
                        ]
                    if fx.const_expr(masked):
                        lim = qpos - j * TILE - 4 * hl - 32 * mt
                        for r in range_constexpr(16):
                            kr = fx.Int32(8 * (r // 4) + r % 4)
                            ok = kr <= lim
                            if fx.const_expr(window and masked != "causal"):
                                ok = ok & (kr >= lim - (window - 1))
                            flat.append(_to_raw(ok.select(x[r], ninf)))
                    else:
                        flat.extend(_to_raw(x[r]) for r in range(16))
                mx = _tree_max(flat)
                need = arith.cmpf(arith.CmpFPredicate.OGT, mx, _to_raw(thr))
                vote = fx.Int64(_rocdl.ballot(T.i64, need))
                # rare: llvm.expect(false) lets block placement move the rescale out of
                # line, so the common path falls through
                hit = fx.Boolean(
                    llvm.intr_expect(
                        _to_raw(vote != fx.Int64(0)),
                        arith.constant(0, type=ir.IntegerType.get_signless(1)),
                    )
                )
                if hit:
                    # Shift by d = new max - reference (code units). A column that
                    # has only seen masked keys (thr = NO_REF) takes its first finite
                    # maximum as the reference, in either direction.
                    mxa = _allreduce32(_to_raw(mx))
                    ini = arith.cmpf(
                        arith.CmpFPredicate.OGT, _to_raw(thr), _f32(-1.0e29)
                    )
                    fin = arith.cmpf(arith.CmpFPredicate.OGT, mxa, _f32(-1.0e29))
                    d8 = arith.subf(mxa, _f32(code_ref))
                    d8 = arith.select(
                        ini,
                        arith.maximumf(d8, _f32(0.0)),
                        arith.select(fin, d8, _f32(0.0)),
                    )
                    alpha = arith.select(
                        ini,
                        fx.rocdl.exp2(T.f32, arith.mulf(d8, _f32(-1.0 / cpo))),
                        _f32(1.0),
                    )
                    thr = arith.select(
                        arith.ori(ini, fin), _f32(code_ref), _f32(NO_REF)
                    )
                    mref = (
                        arith.subf(_to_raw(mref), d8)
                        if q_is_fp8
                        else _to_raw(_vec(mref, 16) - fx.Float32(d8))
                    )
                    flat = [arith.subf(_to_raw(x), d8) for x in flat]
                    l_run = _scale_np(l_run, 2, alpha)
                    o_acc = [_scale_np(o, 16, alpha) for o in o_acc]
                words = []
                if fx.const_expr(exp_free):
                    fx.rocdl.sched_barrier(0)
                    for w in range_constexpr(nmt * 4):
                        acc_w = _i32c(0)
                        for b in range_constexpr(4):
                            acc_w = _cvt_u8(_to_raw(flat[4 * w + b]), b, acc_w)
                        words.append(acc_w)
                else:
                    zs = [
                        [flat[2 * i], flat[2 * i + 1]]
                        for i in range_constexpr(len(flat) // 2)
                    ]
                    for t in range_constexpr(nmt):
                        ps = []
                        for r in range_constexpr(0, 16, 2):
                            z = zs[t * 8 + r // 2]
                            ps.append(_to_raw(fx.rocdl.exp2(T.f32, _to_raw(z[0]))))
                            ps.append(_to_raw(fx.rocdl.exp2(T.f32, _to_raw(z[1]))))
                        for w4 in range_constexpr(4):
                            lo_w = _rocdl.cvt_pk_fp8_f32(
                                T.i32,
                                ps[4 * w4],
                                ps[4 * w4 + 1],
                                llvm.mlir_poison(T.i32),
                                False,
                            )
                            words.append(
                                _rocdl.cvt_pk_fp8_f32(
                                    T.i32, ps[4 * w4 + 2], ps[4 * w4 + 3], lo_w, True
                                )
                            )
                if fx.const_expr(dec_mode):
                    # the wave's 32 keys are half w % 2 of the 64-key operand of key
                    # group w // 2; the other half is zero (V there is finite)
                    odd = (wave % 2) == 1
                    zw = fx.Int32(0)
                    words = [odd.select(zw, fx.Int32(w)) for w in words] + [
                        odd.select(fx.Int32(w), zw) for w in words
                    ]
                o_new = list(o_acc)
                lt = zero4
                for kq in range_constexpr(max(nmt // 2, 1)):
                    # P^T B operand of 64 keys (row tiles 2 ks, 2 ks + 1)
                    ks = wave // 2 if dec_mode else si * (mts // 2) + kq
                    pb = _to_raw(
                        fx.Vector.from_elements(
                            [fx.Int32(w) for w in words[8 * kq : 8 * kq + 8]], fx.Int32
                        )
                    )
                    # row sums first, so their consumer sits after the PV MFMAs
                    lt = mfma16(ones_sel, pb, lt)
                    for dt in range_constexpr(NDT):
                        rd = []
                        for r in range_constexpr(4):
                            off = (
                                stage_off
                                + v_rd[dt]
                                + (64 * ks + 32 * (r // 2) + 16 * (r % 2)) * PLANE
                            )
                            rd.append(
                                _rocdl.ds_read_tr8_b64(
                                    T.vec(2, T.i32),
                                    fx.to_llvm_ptr(lptr + fx.Int64(off)),
                                    **_scope_kw(sc),
                                ).result
                            )
                        va = _cat(_cat(rd[0], rd[1], 2), _cat(rd[2], rd[3], 2), 4)
                        o_new[dt] = mfma(va, pb, o_new[dt])
                # The row sum is carried as a pair (element 1 stays 0): as a lone scalar
                # in the loop state, register allocation spills at 4 waves / SIMD.
                lv = _vec(l_run, 2)
                l_new = arith.addf(_to_raw(lv[0]), _to_raw(_vec(lt, 4)[0]))
                l_run = _to_raw(
                    fx.Vector.from_elements([fx.Float32(l_new), lv[1]], fx.Float32)
                )
                return o_new, mref, thr, l_run

            # VMEM ops a step issues: page-id loads, then K/V DMAs (2 blocks x planes)
            step_vm = nid + 4 * NPL

            def tile_barrier(vm=(NBUF - 2) * step_vm):
                # Tile j's DMAs were issued NBUF - 1 steps ago; the NBUF - 2 steps since
                # issued step_vm ops each, so vmcnt(vm) retires exactly tile j's (in the
                # prologue one more page-id load trails, which only over-waits). Then a
                # bare s_barrier (gpu.barrier's release fence would also wait for the
                # DMAs just issued).
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_waitcnt(vmcnt=vm)
                _rocdl.s_barrier()
                fx.rocdl.sched_barrier(0)

            def step(j, st, stage, masked, dec_mode=False):
                # stage: Python int (static LDS stage, scoped reads) or None (dynamic)
                o_acc = list(st[0:NDT])
                mref, thr, l_run = st[NDT], st[NDT + 1], st[NDT + 2]
                ids = list(st[NDT + 3 : NDT + 3 + nid])
                tile_barrier()
                ja = j + t0  # absolute tile (j counts from the block's first tile)
                nids = pages(ja + NBUF)
                fx.rocdl.sched_barrier(0)
                if fx.const_expr(stage is None):
                    issue_dma(ja + NBUF - 1, ((j + NBUF - 1) % NBUF) * STAGE, ids, None)
                    stage_off = (j % NBUF) * STAGE
                    sc = None
                else:
                    nst = (stage + NBUF - 1) % NBUF
                    issue_dma(ja + NBUF - 1, nst * STAGE, ids, nst)
                    stage_off = stage * STAGE
                    sc = stage
                for si in range_constexpr(1 if dec_mode else nsub):
                    o_acc, mref, thr, l_run = softmax_step(
                        ja, stage_off, si, o_acc, mref, thr, l_run, masked, sc, dec_mode
                    )
                return (
                    [_to_raw(x) for x in o_acc]
                    + [_to_raw(mref), _to_raw(thr), _to_raw(l_run)]
                    + [_to_raw(x) for x in nids]
                )

            # prologue: tiles 0 .. NBUF - 2 in flight, page ids of tile NBUF - 1
            for t in range_constexpr(NBUF - 1):
                issue_dma(t0 + t, t * STAGE, pages(t0 + t), t)
            ids0 = pages(t0 + (NBUF - 1))

            def run_tiles(dec_mode):
                # code offset 0 until a column's first finite maximum sets its reference
                init = (
                    [zero16] * NDT
                    + [_f32(0.0) if q_is_fp8 else zero16]
                    + [_f32(NO_REF)]
                )
                init = init + [_to_raw(fx.full(2, 0.0, fx.Float32))] + ids0
                # tiles counted from t0: [0, nlo) window-masked (rounded up to whole stage
                # groups), [nlo, n_in) unmasked in groups of NBUF with static LDS stages then
                # the rest with dynamic stages, [n_in, nt) causal-masked
                nt = n_tiles - t0
                n_in = interior - t0
                n_in = (n_in < nt).select(n_in, nt)
                n_in = (n_in > 0).select(n_in, fx.Int32(0))
                if fx.const_expr(window):
                    nlo = lo_full - t0
                    nlo = (nlo > 0).select(nlo, fx.Int32(0))
                    nlo = (nlo + NBUF - 1) // NBUF * NBUF
                    nlo = (nlo < nt).select(nlo, nt)
                    n_in = (n_in > nlo).select(n_in, nlo)
                    for jj, st in range(0, nlo, 1, init=init):  # type: ignore[call-overload]
                        j = fx.Int32(arith.index_cast(T.i32, _to_raw(jj)))
                        fin_lo = yield step(j, st, None, True, dec_mode)
                    init = list(fin_lo)
                else:
                    nlo = fx.Int32(0)
                ngr = (n_in - nlo) // NBUF
                for gi, st in range(0, ngr, 1, init=init):  # type: ignore[call-overload]
                    j0 = nlo + fx.Int32(arith.index_cast(T.i32, _to_raw(gi))) * NBUF
                    for u in range_constexpr(NBUF - 1):
                        st = step(j0 + u, st, u, False, dec_mode)
                    fin0 = yield step(j0 + NBUF - 1, st, NBUF - 1, False, dec_mode)
                for jj, st in range(nlo + ngr * NBUF, n_in, 1, init=list(fin0)):  # type: ignore[call-overload]
                    j = fx.Int32(arith.index_cast(T.i32, _to_raw(jj)))
                    fin = yield step(j, st, None, False, dec_mode)
                for jj, st in range(0, nt - n_in, 1, init=list(fin)):  # type: ignore[call-overload]
                    j = n_in + fx.Int32(arith.index_cast(T.i32, _to_raw(jj)))
                    fin2 = yield step(
                        j, st, None, "causal" if window else True, dec_mode
                    )
                return fin2

            o_base = buf_base_i64(out)
            o_rs = buffer_ops.create_buffer_resource_from_addr(
                _to_raw(o_base + blk_tok * fx.Int64(o_s0 * 2)),
                num_records_bytes=_to_raw(fx.Int64(blk_rows) * fx.Int64(o_s0 * 2)),
            )
            o_row = tok_b * o_s0 + head * hd + hl * 4

            def store_out(o_acc, inv):
                for dt in range_constexpr(NDT):
                    ov = _vec(o_acc[dt], 16) * fx.Float32(inv)
                    for i in range_constexpr(4):
                        seg = ov.shuffle(
                            ov, [4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3]
                        ).to(fx.BFloat16)
                        buffer_ops.buffer_store(
                            _to_raw(seg), o_rs, o_row + 32 * dt + 8 * i
                        )

            # combine record per lane: offset, row sum, then 16 NDT output values;
            # stored element-major per wave so the 64 lanes hit consecutive words
            NE = 2 + 16 * NDT

            def cmb_ptr(slot, e):
                return fx.to_llvm_ptr(
                    lptr + fx.Int64(((slot * NE + e) * 64 + lane) * 4)
                )

            def split_merge(m_t, l_t, o_t, ns):
                # Publish this split's (m, l, O) for the row, then the last split to
                # arrive merges all of them and re-arms the row's counter at 0.
                row = seq * hk + h
                rec_off = (row * nsplit + ksp) * (NE * 64) + lane
                pvals = [m_t, l_t] + [
                    _to_raw(_vec(o_t[dt], 16)[r])
                    for dt in range(NDT)
                    for r in range(16)
                ]
                for e in range_constexpr(NE):
                    buffer_ops.buffer_store(
                        pvals[e], ws_r, rec_off + e * 64, cache_modifier=17
                    )
                cptr = fx.inttoptr(
                    fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4),
                    buf_base_i64(cnt) + fx.Int64(row) * fx.Int64(4),
                )
                # An agent-scope release fence lowers to buffer_wbl2, which writes back
                # every dirty line in the XCD's L2 (~300us at 128x131072). Instead the
                # partials are stored write-through (sc0 sc1, cache_modifier=17) and
                # vmcnt(0) waits for them to complete before the counter atomic, so
                # only the partials are published.
                fx.rocdl.s_waitcnt(vmcnt=0)
                old = fx.atomic_add(
                    cptr,
                    (lane == 0).select(fx.Int32(1), fx.Int32(0)),
                    syncscope="agent",
                )
                old = _uniform(old)
                if old == ns - 1:
                    fx.memory_fence(
                        ordering=fx.AtomicOrdering.Acquire, syncscope="agent"
                    )
                    r_base = row * nsplit * (NE * 64) + lane
                    init_m = [
                        _to_raw(
                            fx.Vector.from_elements(
                                [fx.Float32(1.0e30), fx.Float32(0.0)], fx.Float32
                            )
                        )
                    ] + [zero16] * NDT
                    for jj, mst in range(0, ns, 1, init=init_m):  # type: ignore[call-overload]
                        j = fx.Int32(arith.index_cast(T.i32, _to_raw(jj)))
                        roff = r_base + j * (NE * 64)
                        rv = [
                            buffer_ops.buffer_load(
                                ws_r, roff + e * 64, vec_width=1, dtype=T.f32
                            )
                            for e in range_constexpr(NE)
                        ]
                        ml = _vec(mst[0], 2)
                        m_a = _to_raw(ml[0])
                        m_n = arith.minimumf(m_a, rv[0])
                        fa = fx.rocdl.exp2(
                            T.f32, arith.mulf(arith.subf(m_n, m_a), _f32(1.0 / cpo))
                        )
                        fb = fx.rocdl.exp2(
                            T.f32, arith.mulf(arith.subf(m_n, rv[0]), _f32(1.0 / cpo))
                        )
                        l_n = arith.addf(
                            arith.mulf(_to_raw(ml[1]), fa), arith.mulf(rv[1], fb)
                        )
                        nst = [
                            _to_raw(
                                fx.Vector.from_elements(
                                    [fx.Float32(m_n), fx.Float32(l_n)], fx.Float32
                                )
                            )
                        ]
                        for dt in range_constexpr(NDT):
                            ov = _vec(mst[1 + dt], 16)
                            nst.append(
                                _to_raw(
                                    fx.Vector.from_elements(
                                        [
                                            fx.Float32(
                                                arith.addf(
                                                    arith.mulf(_to_raw(ov[r]), fa),
                                                    arith.mulf(rv[2 + 16 * dt + r], fb),
                                                )
                                            )
                                            for r in range(16)
                                        ],
                                        fx.Float32,
                                    )
                                )
                            )
                        fin_m = yield nst
                    l_f = _to_raw(_vec(fin_m[0], 2)[1])
                    store_out(list(fin_m[1 : 1 + NDT]), arith.divf(v_descale, l_f))
                    # re-arm for the next call; every split has arrived, so no race
                    fx.generic_store(
                        cptr,
                        fx.Int32(0),
                        memory_order=fx.AtomicOrdering.Monotonic,
                        syncscope="agent",
                    )

            if fx.const_expr(dec_mode):
                fin_d = run_tiles(True)
                o_d = list(fin_d[0:NDT])
                lv_d = _vec(fin_d[NDT + 2], 2)
                l_d = arith.addf(_to_raw(lv_d[0]), _to_raw(lv_d[1]))
                # P of a wave is 2^(mref / cpo) times the true weight; a wave whose
                # keys were all masked (thr = NO_REF) has l = O = 0 and is excluded
                mref_d = fin_d[NDT] if q_is_fp8 else _to_raw(_vec(fin_d[NDT], 16)[0])
                seen = arith.cmpf(
                    arith.CmpFPredicate.OGT, _to_raw(fin_d[NDT + 1]), _f32(-1.0e29)
                )
                mv = arith.select(seen, _to_raw(mref_d), _f32(1.0e30))
                # all waves are past their last LDS read and the trailing DMAs are drained
                tile_barrier(0)
                if wave != 0:
                    slot = wave - 1
                    vals = [mv, l_d] + [
                        _to_raw(_vec(o_d[dt], 16)[r])
                        for dt in range(NDT)
                        for r in range(16)
                    ]
                    for e in range_constexpr(NE):
                        llvm.store(vals[e], cmb_ptr(slot, e))
                fx.gpu.barrier()
                if wave == 0:
                    ms = [mv]
                    ls = [l_d]
                    os_ = [
                        [_to_raw(_vec(o_d[dt], 16)[r]) for r in range(16)]
                        for dt in range(NDT)
                    ]
                    parts = []
                    for w in range_constexpr(NW - 1):
                        rec = [llvm.load(T.f32, cmb_ptr(w, e)) for e in range(NE)]
                        parts.append(rec)
                    ms += [p[0] for p in parts]
                    m_lo = ms[0]
                    for x in ms[1:]:
                        m_lo = arith.minimumf(m_lo, x)
                    fs = [
                        fx.rocdl.exp2(
                            T.f32, arith.mulf(arith.subf(m_lo, x), _f32(1.0 / cpo))
                        )
                        for x in ms
                    ]
                    l_t = arith.mulf(ls[0], fs[0])
                    for w in range_constexpr(NW - 1):
                        l_t = arith.addf(l_t, arith.mulf(parts[w][1], fs[w + 1]))
                    o_t = []
                    for dt in range_constexpr(NDT):
                        elems = []
                        for r in range_constexpr(16):
                            acc_e = arith.mulf(os_[dt][r], fs[0])
                            for w in range_constexpr(NW - 1):
                                acc_e = arith.addf(
                                    acc_e,
                                    arith.mulf(parts[w][2 + 16 * dt + r], fs[w + 1]),
                                )
                            elems.append(fx.Float32(acc_e))
                        o_t.append(_to_raw(fx.Vector.from_elements(elems, fx.Float32)))
                    if ns == 1:
                        store_out(o_t, arith.divf(v_descale, l_t))
                    if ns > 1:
                        split_merge(m_lo, l_t, o_t, ns)
            else:
                fin_p = run_tiles(False)
                lsum = _vec(fin_p[NDT + 2], 2)
                store_out(
                    list(fin_p[0:NDT]),
                    arith.divf(
                        v_descale, arith.addf(_to_raw(lsum[0]), _to_raw(lsum[1]))
                    ),
                )

        if live:
            if dec:
                body(True)
            else:
                body(False)

    @flyc.jit
    def launch(
        q: fx.Tensor,
        k: fx.Tensor,
        v: fx.Tensor,
        out: fx.Tensor,
        cuq: fx.Tensor,
        seqlens: fx.Tensor,
        table: fx.Tensor,
        qd: fx.Tensor,
        kd: fx.Tensor,
        vd: fx.Tensor,
        num_seqs: fx.Int32,
        nqb: fx.Int32,
        bt_s0: fx.Int32,
        q_s0: fx.Int32,
        o_s0: fx.Int32,
        ws: fx.Tensor,
        cnt: fx.Tensor,
        nsw: fx.Int32,
        nsplit: fx.Int32,
        split_tiles: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            q,
            k,
            v,
            out,
            cuq,
            seqlens,
            table,
            qd,
            kd,
            vd,
            num_seqs,
            nqb,
            bt_s0,
            q_s0,
            o_s0,
            ws,
            cnt,
            nsw,
            nsplit,
            split_tiles,
            value_attrs={"rocdl.waves_per_eu": waves_per_eu},
        ).launch(grid=(fx.Int64(grid), 1, 1), block=(NW * 64, 1, 1), stream=stream)

    return launch


# Split-KV of decode rows: every request gets the same number of split slots per KV
# head, each covering a fixed run of tiles; rows shorter than the run use fewer.
SPLIT_MIN_TILES = 32  # shortest split (4096 keys): amortises the merge
SPLIT_GATE = 1.5  # split only while the unsplit grid is under this many resident rounds
SPLIT_WIDE = 8  # factor for a grid under 1/8 of a round; 4 otherwise
SPLIT_NARROW = 4
_VGPR_BUDGET = 512  # per SIMD lane
_VGPR_GRANULE = 8
# VGPRs of the launched variant (D64 exact 166, exp-free 126; D128 is bound by
# waves_per_eu=2 at 256). A 4-wave WG puts one wave on each SIMD.
_VARIANT_VGPRS = {
    (64, False): 166,
    (64, True): 126,
    (128, False): 256,
    (128, True): 256,
}
_slots_cache: dict = {}


def _raw_stream(idx: int) -> int:
    """Raw handle of the current stream on device `idx`: torch's C entry point,
    which skips the Stream object current_stream() builds on every call."""
    import torch

    raw = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    if raw is not None:
        return raw(idx)
    return torch.cuda.current_stream(idx).cuda_stream


def _nbuf(head_size: int, exp_free: bool, window: int = 0) -> int:
    """LDS stages: 3 where they keep the variant's occupancy (D64 exact: 3 WGs x
    48 KB), else 2 (exp-free at 4 WGs / CU and D128 at 2 would be LDS-bound).
    Only full-attention calls (window <= 0) take 3: they gain ~5% on decode-row mixed
    batches (>300 us), while sliding-window calls regress 2-7% (the short key loop
    pays the extra prologue stage); A/B vs NBUF=2, 2026-12-14.
    AITER_FLYDSL_FP8_EXTEND_NBUF=2|3 overrides it for A/B."""
    env = os.environ.get("AITER_FLYDSL_FP8_EXTEND_NBUF")
    if env:
        assert env in ("2", "3"), env
        return int(env)
    return 3 if head_size == 64 and not exp_free and window <= 0 else 2


_split_bufs: dict = {}


def _split_slots(device, head_size: int, exp_free: bool) -> int:
    """Resident workgroups of the variant: CUs x WGs per CU from its VGPRs."""
    key = (device, head_size, bool(exp_free))
    s = _slots_cache.get(key)
    if s is None:
        import torch

        v = _VARIANT_VGPRS[(head_size, bool(exp_free))]
        v = -(-v // _VGPR_GRANULE) * _VGPR_GRANULE
        s = torch.cuda.get_device_properties(device).multi_processor_count * (
            _VGPR_BUDGET // v
        )
        _slots_cache[key] = s
    return s


def split_policy(max_seqlen_k: int, window: int = 0, unsplit: int = 0, slots: int = 0):
    """(splits per row, tiles per split) from the host-known longest context; a
    window bounds the keys a decode row reads. Splitting pays only while the
    unsplit grid (`unsplit` WGs) leaves the `slots` resident workgroups under-filled;
    measured, it loses on grids of 1.5 rounds or more."""
    tiles = -(-max(int(max_seqlen_k), 1) // TILE)
    if window > 0:
        tiles = min(tiles, -(-window // TILE) + 1)
    if slots > 0 and unsplit >= SPLIT_GATE * slots:
        return 1, max(tiles, 1)
    f = SPLIT_WIDE if slots > 0 and unsplit * 8 < slots else SPLIT_NARROW
    sp = max(SPLIT_MIN_TILES, -(-tiles // f))
    return -(-tiles // sp), sp


def _split_buffers(device, n_rows, n_words, stream=None):
    """Per-(device, stream) workspace and zero-initialised arrival counters, grown on
    demand. The kernel re-arms each counter it uses, so they stay zero between calls;
    superseded buffers are kept alive for graphs that captured them."""
    import torch

    # Keyed by stream too: launches on two streams of one device run concurrently, and
    # would otherwise share the partials and counters. Costs one workspace per stream
    # (~71-143 MB each at large shapes).
    # `stream`: the caller's raw handle of the current stream on `device`.
    dev = torch.device(device)
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if stream is None:
        stream = torch.cuda.current_stream(idx).cuda_stream
    key = (idx, stream)
    ent = _split_bufs.get(key)
    if ent is None or ent[0].numel() < n_rows or ent[1].numel() < n_words:
        old = [] if ent is None else ent[2] + [ent[0], ent[1]]
        rows = max(n_rows, 0 if ent is None else ent[0].numel())
        words = max(n_words, 0 if ent is None else ent[1].numel())
        ent = (
            torch.zeros(max(rows, 1), dtype=torch.int32, device=device),
            torch.empty(max(words, 1), dtype=torch.float32, device=device),
            old,
        )
        _split_bufs[key] = ent
    return ent[0], ent[1]


def fp8_extend_attention(
    q,
    k_cache,
    v_cache,
    out,
    cu_seqlens_q,
    seq_lens,
    block_table,
    q_scale,
    k_scale,
    v_scale,
    scale: float,
    window: int = 0,
    bias: float = 0.0,
    exp_free: bool = False,
    q_is_fp8: bool = False,
    max_seqlen_k: int = 0,
) -> None:
    """Causal extend attention: `out [tokens, gqa * kv_heads, head_size]` (BF16) over
    the paged FP8 cache (`k_cache` / `v_cache` `[pages, page, kv_heads, head_size]`
    views; head_size 64 or 128).
    `q` is BF16, cast to FP8 e4m3 in-kernel with the mode's pre-scale (`q_scale`
    included).
    `seq_lens` counts each request's cached plus new tokens; `q_scale`, `k_scale`,
    `v_scale` are one-element float32 tensors; `window` > 0 limits each query to its
    last `window` keys. P at the running maximum is 2^bias (bias <= log2(448), or
    <= 8.75 for exp_free codes). int32 metadata.
    `q_is_fp8`: `q` is FP8 e4m3 and `q_scale` is its descale (true q = q * q_scale).
    `max_seqlen_k` > 0 (an upper bound on `seq_lens`) enables split-KV of
    single-token rows across workgroups, merged in-kernel."""
    import torch

    assert 0.0 <= bias <= (MAX_CODE_BIAS if exp_free else LOG2_448)
    assert q.shape[2] in (64, 128)
    n = q.shape[0]
    hk = k_cache.shape[2]
    bs = seq_lens.numel()
    gqa = q.shape[1] // hk
    nqb = n // (NW * 32 // gqa) + bs
    nsplit, split_tiles = (
        split_policy(
            max_seqlen_k,
            window,
            nqb * hk,
            _split_slots(q.device, q.shape[2], exp_free),
        )
        if max_seqlen_k > 0
        else (1, 1)
    )
    # one request and several tokens: no single-token row
    if nsplit < 2 or (bs == 1 and n > 1):
        nsplit = 1
    nsw = bs * hk * nsplit if nsplit > 1 else 0
    ne = 2 + 16 * (q.shape[2] // 32)
    # One raw current-stream query serves the workspace key and the launch.
    dev_idx = q.device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    stream = _raw_stream(dev_idx)
    cnt, ws = _split_buffers(q.device, bs * hk, nsw * ne * 64, stream)
    _run_compiled(
        _launcher(
            hk,
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            float(scale),
            max(8, bs.bit_length()),  # one compile for up to 255 requests
            float(bias),
            k_cache.shape[1] // PAGE,
            int(window),
            bool(exp_free),
            gqa,
            q.shape[2],
            bool(q_is_fp8),
            _nbuf(q.shape[2], exp_free, window),
        ),
        q.view(torch.uint8) if q_is_fp8 else q,
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        out,
        cu_seqlens_q,
        seq_lens,
        block_table,
        q_scale,
        k_scale,
        v_scale,
        int(bs),
        int(nqb),
        int(block_table.stride(0)),
        int(q.stride(0)) * q.element_size(),
        int(out.stride(0)),
        ws,
        cnt,
        int(nsw),
        int(nsplit),
        int(split_tiles),
        int(nsw + nqb * hk),
        fx.Stream(stream),
    )
