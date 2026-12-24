# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from the AMD FlyDSL kernel in vllm-project/vllm#69191 (rocm_fp8_extend, d4ed640220); modified for
# aiter: FP8 query with descale, split-KV decode rows, sliding window, D128,
# graph-safe workspace.
"""Causal FP8 extend (prefill) attention on gfx950 in FlyDSL: head size 64 or 128,
GQA a power of two up to 32.

Query `[tokens, gqa * kv_heads, head_size]` over the paged FP8 e4m3 KV cache in the
`ROCM_AITER_FA` layout, causal, optionally with a sliding window; BF16 output. A
request's cached prefix and new tokens form one key range (the new tokens' K/V are
already in the cache), so there is no prefix/new split and no merge.

The head is handled in 64-dim planes: K and V tiles are stored per plane, QK chains
one MFMA per plane and PV runs one 32-dim output tile per 32 dims.

One workgroup is 128 // gqa query tokens x one KV head (128 query columns) on 4
waves (16 tokens at gqa 8). The kernel works in transposed form on 32x32x64 scaled FP8
MFMAs: S^T = K Q^T per 128-key tile, with Q^T held in registers. P is FP8 e4m3,
encoded against the running row maximum m with P(m) = 2^bias, and feeds the PV MFMA
directly; the row sums come from the same P bytes, so keys whose P rounds to zero drop
out of numerator and denominator.

The query is FP8 e4m3 with a per-tensor descale, and P is either e4m3(exp2(s c + bias - m))
(exp2 + RNE e4m3), or, with `exp_free`, the e4m3 code 8 z + 56 for z = log2(P)
(arXiv:2611.09225), computed by the QK MFMA (no exponential or FP8 conversion per element). With
`exp_free`, codes below 8 are e4m3 subnormals and codes below 0.5 round to zero.

K/V tiles are LDS-DMA'd one 16-row block per instruction through per-block buffer
descriptors, so rows past a request read as zero. `nbuf` LDS stages (see `_nbuf`),
with 16-byte chunks
XOR-swizzled by row for conflict-free K and transposed V reads.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import arith, range_constexpr
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.communication_ops_utils import wave_uniform_i32
from aiter.ops.flydsl.kernels.kernels_common import LOG2E, ceildiv
from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    _to_raw,
    buf_base_i64,
    buf_copy_load,
    buf_copy_store,
    current_raw_stream,
    ptr_buf_tensor,
)
from aiter.utility.graph_alloc import persistent_alloc, relaxed_capture_mode

PLANE = 64  # head dims per K / V plane (one 32x32x64 QK MFMA)
NW = 4  # waves per workgroup
TILE = 128  # keys per tile
PAGE = 16  # rows per LDS-DMA block
LOG2_448 = math.log2(448.0)  # P = 448 at the running maximum: the largest e4m3
CODE_PER_OCTAVE = 8.0
CODE_ONE = 56.0  # e4m3 code of 1.0
MAX_CODE_BIAS = (126.0 - CODE_ONE) / CODE_PER_OCTAVE  # code 126 = 448
# log2 of P at the running maximum (P is 256 there, as in FA3's FP8 path).
P_MAX_LOG2 = 8.0
NO_REF = -1.0e30  # reference of a column that has only seen masked keys


def _i32c(v):
    return arith.constant(int(v), type=T.i32)


def _vec(raw, n, dt=fx.Float32):
    return fx.Vector(_to_raw(raw), shape=n, dtype=dt)


def _cat(a, b, n, dt=fx.Int32):
    return _to_raw(_vec(a, n, dt).shuffle(_vec(b, n, dt), list(range(2 * n))))


# Raw op: no stable wrapper for v_permlane32_swap (not in fx.rocdl.__all__ at flydsl
# 0.5.x). The stable alternative, fx.gpu.shuffle_xor, goes through ds_bpermute/ds_swizzle.
# Used only by the rescale branch.
def _allreduce32(x_f32):
    """Max of x over lanes l and l ^ 32: permlane32_swap(x, x) returns {own, partner}
    in some order per lane."""
    i32 = fx.Int32.ir_type
    pair = ir.Type.parse("!llvm.struct<(i32, i32)>")
    raw = fx.Float32(x_f32).bitcast(fx.Int32).ir_value()
    sw = fx.rocdl.permlane32_swap(pair, raw, raw, False, True)
    a = fx.Int32(llvm.extractvalue(i32, sw, [0])).bitcast(fx.Float32)
    b = fx.Int32(llvm.extractvalue(i32, sw, [1])).bitcast(fx.Float32)
    return fx.max(a, b)


# Raw op: fx.rocdl.exp2 is the bare v_exp_f32 (not in fx.rocdl.__all__); fx.math.exp2
# lowers to llvm.exp2 with denormal handling, extra VALU on a VALU-issue-bound loop, and
# Numeric.exp2 is deprecated.
def _exp2(x):
    return fx.Float32(fx.rocdl.exp2(fx.Float32.ir_type, fx.Float32(x).ir_value()))


def _cvt_u8(x_f32, byte, old):
    """v_cvt_pk_u8_f32: byte `byte` of old <- saturate_u8(round(x))."""
    # Raw intrinsic: no fx or fx.rocdl wrapper for v_cvt_pk_u8_f32 (checked at flydsl
    # 0.5.x). exp_free needs this exact instruction: it rounds and saturates the float
    # code 8 log2(P) + 56 to an e4m3 byte, with no exp2 or fp8 conversion per score.
    return llvm.call_intrinsic(
        T.i32, "llvm.amdgcn.cvt.pk.u8.f32", [x_f32, _i32c(byte), old], [], []
    )


def _mul_legacy(a, b):
    """Raw intrinsic: no fx op for v_mul_legacy_f32. A Float32 multiply is packed into
    v_pk_mul_f32 and the hazard recognizer does not see it read fresh MFMA accumulators;
    the target intrinsic avoids both.

    v_mul_legacy_f32: a target intrinsic, so it is not packed into v_pk_mul_f32,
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
    """Max of a list of f32 (pairwise; the compiler folds it into v_max3)."""
    vals = list(vals)
    while len(vals) > 1:
        nxt = [fx.max(vals[i], vals[i + 1]) for i in range(0, len(vals) - 1, 2)]
        if len(vals) % 2:
            nxt.append(vals[-1])
        vals = nxt
    return vals[0]


# Raw LLVM alias-scope metadata: fx has no alias/noalias attribute on loads, and
# generic_load and the LDS copy atoms accept none. The scopes let the backend wait for
# the DMA of the stage being read only (one vmcnt(0) less per dynamic-stage loop).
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


# Raw inline asm: no fx scalar clamp. fx.max/fx.min on a wave-uniform i32 lower to
# v_med3_i32 in a VGPR, which moves the K/V descriptor bound into a VGPR and the DMA
# into a readfirstlane waterfall (the blk_rows clamp measured 127 -> 17
# v_readfirstlane after being made uniform). s_max_i32/s_min_i32 keep it in an SGPR.
def _sclamp16(x):
    """clamp(x, 0, 16) for a wave-uniform i32 on the scalar unit."""
    return llvm.InlineAsmOp(
        T.i32,
        [_to_raw(fx.Int32(x))],
        "s_max_i32 $0, $1, 0\n\ts_min_i32 $0, $0, 16",
        "=&s,s,~{scc}",
    ).result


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
    nbuf,
    device,
):
    """hk: KV heads; kv_s0 / kv_s1 / kv_sh: page, row and head strides of the cache
    (bytes); logb: binary-search depth over the requests; ppb: 16-row blocks per page;
    window: sliding window (0 = none), query p sees keys p - window + 1 .. p;
    exp_free: Schraudolph-style e4m3 codes (8 z + 56, z = log2 P) instead of exp2 +
      RNE e4m3 for P. Folding the exp-approximation affine into the QK scale so the
      score MFMA emits codes follows arXiv:2611.09225 (Eq. 9, M = 3).
      Wu, Korhonen, Carabano Bravo, Fused-Softmax for efficient quantized attention,
      arXiv:2611.09225 (https://arxiv.org/abs/2611.09225);
    gqa: query heads per KV head (a power of two <= 32, so a wave's 32 columns hold
    32 // gqa tokens x gqa heads); hd: head size (64 or 128);
    nbuf: LDS stages; tile j + nbuf - 1 is DMA'd while tile j is computed.
    device: not read by the kernel; it keys the cache so each device gets its own
    launcher and compiled handle (_run_compiled caches the handle on the launcher,
    and a handle reused on another device does not launch).
    """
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
        wave = wave_uniform_i32(tid // 64)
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

        cu_t = fx.rocdl.make_buffer_tensor(cuq)
        sl_t = fx.rocdl.make_buffer_tensor(seqlens)
        bt_r = buffer_ops.create_buffer_resource(table, max_size=True)
        sc_t = [fx.rocdl.make_buffer_tensor(x) for x in (qd, kd, vd)]
        ws_v = ptr_buf_tensor(buf_base_i64(ws), fx.Float32)

        def sload(t, i):
            return fx.rocdl.s_buffer_load(fx.get_iter(t), i)

        # request owning q-block qb in the grid numbering cu_q[s] // BQ + s
        lo = fx.Int32(0)
        hi = num_seqs
        for _ in range_constexpr(logb):
            mid = (lo + hi) // 2
            go = lo < hi
            val = sload(cu_t, mid) // BQ + mid
            lo = (go & (val <= qb)).select(mid + 1, lo)
            hi = (go & (val > qb)).select(mid, hi)
        seq = lo - 1
        seq = (seq > 0).select(seq, fx.Int32(0))
        seq = in_split.select(ps // hk // nsplit, seq)
        q_start = sload(cu_t, seq)
        q_len = sload(cu_t, seq + 1) - q_start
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
        seq_len = sload(sl_t, seq)
        ctx = seq_len - q_len
        q_scale, k_descale, v_descale = [sload(r, 0).bitcast(fx.Float32) for r in sc_t]
        # Non-empty splits of the row (the arrival count), from its tile range
        # [tw0, cdiv(seq_len, TILE)); slots past it, and skipped slots, do nothing.
        # Clamped to the launched slots: the host sized split_tiles from max_seqlen_k,
        # so a longer row would otherwise wait for arrivals that never come. The last
        # slot then takes the tiles beyond its run (s_hi below).
        tw0 = fx.Int32(0)
        if fx.const_expr(window):
            tw0 = ctx - (window - 1)
            tw0 = (tw0 > 0).select(tw0, fx.Int32(0)) // TILE
        nsr = ceildiv(ceildiv(seq_len, TILE) - tw0, split_tiles)
        nsr = (nsr > 1).select(nsr, fx.Int32(1))
        nsr = (nsr < nsplit).select(nsr, nsplit)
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
            n_tiles = ceildiv(ctx + blk_end, TILE)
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
                lo_full = ceildiv(lo_full, TILE)
            else:
                t0 = fx.Int32(0)
                lo_full = fx.Int32(0)
            ns = nsr
            if fx.const_expr(dec_mode):
                # split ksp takes tiles [t0 + ksp sp, + sp) of the row (t0 == tw0); the
                # last launched split runs on to n_tiles, so a row longer than the
                # host's bound is still covered
                s_lo = t0 + ksp * split_tiles
                s_hi = (s_lo + split_tiles < n_tiles).select(
                    s_lo + split_tiles, n_tiles
                )
                s_hi = (ksp == nsplit - 1).select(n_tiles, s_hi)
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
            blk_rows = wave_uniform_i32(blk_rows)
            blk_tok = fx.Int64(q_start) + fx.Int64(local * BQ)
            q_base = buf_base_i64(q)
            q_v = ptr_buf_tensor(
                q_base + blk_tok * fx.Int64(q_s0),
                fx.Int32,
                unit_elems=4,
                unit_stride=1,
                num_records_bytes=fx.Int64(blk_rows) * fx.Int64(q_s0),
            )
            wave_q = fx.Int32(0) if dec_mode else wave
            tok_b = wave_q * (32 // gqa) + col // gqa  # token within the block
            tok = local * BQ + tok_b
            head = h * gqa + col % gqa
            # q is FP8 e4m3 (true q = fp8 * q_scale).
            # The FP8 bytes are the QK MFMA operand as given (no second rounding).
            # c = q_descale k_descale 8 log2(e) scale splits into the E8M0 B scale
            # 2^e, e = floor(log2 c), and the residual q_res = c 2^-e in [1, 2),
            # applied to the raw scores in softmax_step.
            # byte offsets (1 byte / element); loads 2 p, 2 p + 1 read plane p, 32
            # dims (8 words) each lane half, planes 64 bytes apart
            q_off = (tok_b * q_s0 + head * hd + hl * 32) // 4
            qw = []
            for i4 in range_constexpr(2 * NPL):
                v4 = buf_copy_load(
                    q_v, q_off + 4 * i4 + (i4 // 2) * 8, fx.Int32, unit_elems=4
                )
                qw.extend(_to_raw(v4[e]) for e in range(4))
            c_t = k_descale * fx.Float32(code_scale) * q_scale
            t_bits = c_t.bitcast(fx.Int32)
            e_q = ((t_bits >> 23) & 255) - 127
            e_q = fx.max(fx.min(e_q, fx.Int32(126)), fx.Int32(-126))
            # raw: both feed the hot loop's raw operand lists (fma intrinsic, MFMA scale)
            q_res = _to_raw(c_t * ((fx.Int32(127) - e_q) << 23).bitcast(fx.Float32))
            q_sb = _to_raw(fx.Int32(127) + e_q)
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
            # (raw alias-scope metadata, see _scope_kwargs)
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

            # LDS offsets are hand-written, not a composed swizzle layout: the XOR swizzle
            # must agree between the DMA lane map (swz_w, swz_wk), the K reads (swz_k) and
            # the transposed V reads (swz_v), and buffer-to-LDS DMA fixes lane l at
            # M0 + 16 l, so a layout form would have to keep that per-lane address.
            # idx2crd-based layouts in hot loops regressed 9-38% elsewhere in aiter.
            # Deferred.
            # loader: wave w fills rows 16 (2 w + n) .. + 15 of a tile's K and V; lane ->
            # row 16 n + lane // 4, physical chunk lane % 4 holding logical chunk
            # (lane % 4) ^ swizzle(row). K rows use the swz_k formula of the K reads below,
            # V rows swizzle for the transposed V reads.
            swz_w = ((lane // 8) + 2 * (lane // 32)) % 4
            lc_w = (lane % 4) ^ swz_w
            row_w = lane // 4
            swz_wk = (row_w + row_w // 4) % 4
            lc_wk = (lane % 4) ^ swz_wk
            # The head offset goes into the descriptor base: in the cache layout the head
            # stride exceeds the row stride, and the per-block bound covers rows only.
            voff_b = ((lane // 4) * s1w + lc_w * 4) * 4
            voff_bk = ((lane // 4) * s1w + lc_wk * 4) * 4
            h_off = fx.Int64(h) * fx.Int64(kv_sh)

            def pages(tile):
                # Kept on buffer_ops: tile_barrier's vmcnt((NBUF - 2) * step_vm) counts
                # exactly these loads (one buffer_load_dword per id); the fx.copy form
                # was not verified to keep the count and the immediates.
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

            wave_lds = wave_uniform_i32(wave * 2048)

            def issue_dma(tile, stage_off, ids, sc):
                # LDS DMA: lane l of instruction (K or V, block n) lands at M0 + 16 l.
                nrec = []
                sub_off = []
                if fx.const_expr(ppb > 1):
                    # the 16-row block inside the page (clamped like the page id); block
                    # 2 k + 1 is the next 16 rows of the same page
                    pi = tile * 8 + wave * 2
                    pc = (pi < last_page).select(pi, last_page)
                    o0 = fx.Int64(wave_uniform_i32(ids[0])) * fx.Int64(
                        kv_s0
                    ) + fx.Int64((pc % ppb) * (PAGE * kv_s1))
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
                            # Kept on buffer_ops: the descriptor is built per DMA block
                            # from a runtime base and bound; the stable make_buffer_ptr
                            # + get_buffer_rsrc path goes through a different pointer
                            # construction and was not compared against this ISA.
                            rs = buffer_ops.create_buffer_resource_from_addr(
                                _to_raw(
                                    base
                                    + h_off
                                    + (
                                        sub_off[n]
                                        if ppb > 1
                                        else fx.Int64(wave_uniform_i32(ids[n]))
                                        * fx.Int64(kv_s0)
                                    )
                                ),
                                num_records_bytes=_to_raw(fx.Int64(nrec[n])),
                            )
                            dst = wave_lds + (
                                stage_off + (ui * NPL + pl) * (TILE * PLANE) + n * 1024
                            )
                            # Raw op: the stable LDS-DMA atoms (fx.rocdl.BufferCopyLDS128b)
                            # add their own vmcnt wait; tile_barrier replaces it with an
                            # exact count (step_vm). Lane l lands at M0 + 16 l from the
                            # wave-uniform wave_lds base.
                            fx.rocdl.raw_ptr_buffer_load_lds(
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
                col * PLANE + ((fx.Int32(2) * hl + u) ^ swz_k) * 16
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
                + ((2 * (dt % 2) + gq % 2) ^ swz_v) * 16
                + (li % 2) * 8
                for dt in range_constexpr(NDT)
            ]

            zero16 = _to_raw(fx.Vector.filled(16, 0.0, fx.Float32))
            zero4 = _to_raw(fx.Vector.filled(4, 0.0, fx.Float32))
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

            # Raw MFMA: the stable path is fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(...))
            # + fx.gemm(..., scale_a=, scale_b=) over rmem fragments. Not adopted: the
            # kernel is VALU-issue-bound and the atom form was not compared against this
            # main-loop ISA.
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
                        # Raw llvm.load: fx.generic_load takes no alias_scopes/noalias_scopes
                        # (see _scope_kwargs); alignment=16 keeps the 16-byte vector LDS
                        # read.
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
                    # the offsets join after the residual scale, not as MFMA input
                    acc = zero16
                    for pl in range_constexpr(NPL):
                        acc = mfma(kfr[t][pl], qf[pl], acc, q_sb)
                    s.append(acc)
                ninf = fx.Float32(float("-inf"))
                flat = []
                for t in range_constexpr(nmt):
                    mt = wave if dec_mode else si * mts + t
                    x = _vec(s[t], 16)
                    x = [fx.math.fma(x[r], q_res, mref) for r in range(16)]
                    if fx.const_expr(masked):
                        lim = qpos - j * TILE - 4 * hl - 32 * mt
                        for r in range_constexpr(16):
                            kr = fx.Int32(8 * (r // 4) + r % 4)
                            ok = kr <= lim
                            if fx.const_expr(window and masked != "causal"):
                                ok = ok & (kr >= lim - (window - 1))
                            flat.append(ok.select(x[r], ninf))
                    else:
                        flat.extend(x[r] for r in range(16))
                mx = _tree_max(flat)
                need = mx > fx.Float32(thr)
                # Raw op: no stable ballot wrapper (fx.rocdl.ballot is outside
                # fx.rocdl.__all__ at flydsl 0.5.x). The vote lets the whole wave skip
                # the rare rescale.
                vote = fx.Int64(fx.rocdl.ballot(T.i64, need.ir_value()))
                # rare: llvm.expect(false) lets block placement move the rescale out of
                # line, so the common path falls through; llvm.intr_expect has no fx
                # wrapper.
                hit = fx.Boolean(
                    llvm.intr_expect(
                        _to_raw(vote != fx.Int64(0)),
                        fx.Boolean(False).ir_value(),
                    )
                )
                if hit:
                    # Shift by d = new max - reference (code units). A column that
                    # has only seen masked keys (thr = NO_REF) takes its first finite
                    # maximum as the reference, in either direction.
                    mxa = _allreduce32(mx)
                    ini = fx.Float32(thr) > fx.Float32(-1.0e29)
                    fin = mxa > fx.Float32(-1.0e29)
                    d8 = mxa - fx.Float32(code_ref)
                    d8 = ini.select(
                        fx.max(d8, fx.Float32(0.0)), fin.select(d8, fx.Float32(0.0))
                    )
                    alpha = ini.select(_exp2(d8 * (-1.0 / cpo)), fx.Float32(1.0))
                    thr = (ini | fin).select(fx.Float32(code_ref), fx.Float32(NO_REF))
                    mref = fx.Float32(mref) - d8
                    flat = [x - d8 for x in flat]
                    alpha_raw = alpha.ir_value()
                    l_run = _scale_np(l_run, 2, alpha_raw)
                    o_acc = [_scale_np(o, 16, alpha_raw) for o in o_acc]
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
                        pv = []
                        for r in range_constexpr(0, 16, 2):
                            z = zs[t * 8 + r // 2]
                            pv.append(_to_raw(_exp2(z[0])))
                            pv.append(_to_raw(_exp2(z[1])))
                        for w4 in range_constexpr(4):
                            # Raw op: Float32.to(Float8E4M3FN) converts one value per
                            # instruction; v_cvt_pk_fp8_f32 packs two scores per
                            # instruction into one half of a dword and keeps the other
                            # half through the old operand. Not in fx.rocdl.__all__. The
                            # poison operand is a don't-care (fx has no poison value).
                            lo_w = fx.rocdl.cvt_pk_fp8_f32(
                                T.i32,
                                pv[4 * w4],
                                pv[4 * w4 + 1],
                                llvm.mlir_poison(T.i32),
                                False,
                            )
                            words.append(
                                fx.rocdl.cvt_pk_fp8_f32(
                                    T.i32, pv[4 * w4 + 2], pv[4 * w4 + 3], lo_w, True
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
                            # Raw op: the stable transposed LDS read
                            # (fx.rocdl.cdna4.LDSReadTrans8_64b copy atom) cannot carry
                            # alias scopes; this issues ds_read_b64_tr_b8 directly so the
                            # stage-scoped waits still apply.
                            rd.append(
                                fx.rocdl.ds_read_tr8_b64(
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
                l_new = lv[0] + _vec(lt, 4)[0]
                l_run = _to_raw(fx.Vector.from_elements([l_new, lv[1]], fx.Float32))
                return o_new, mref, thr, l_run

            # VMEM ops a step issues: page-id loads, then K/V DMAs (2 blocks x planes)
            step_vm = nid + 4 * NPL

            def tile_barrier(vm=(NBUF - 2) * step_vm):
                # Tile j's DMAs were issued NBUF - 1 steps ago; the NBUF - 2 steps since
                # issued step_vm ops each, so vmcnt(vm) retires exactly tile j's (in the
                # prologue one more page-id load trails, which only over-waits). Then a
                # bare s_barrier (gpu.barrier's release fence would also wait for the
                # DMAs just issued).
                # fx.rocdl.sched_barrier(0) is not exported in fx.rocdl.__all__ at flydsl
                # 0.5.x; it keeps the scheduler from moving the DMA/MFMA groups across
                # the barrier, and no stable equivalent exists. The bare s_barrier below
                # is likewise raw: fx.gpu.barrier adds workgroup fences that would also
                # wait for the DMAs just issued.
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_waitcnt(vmcnt=vm)
                fx.rocdl.s_barrier()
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
                # Loop state is passed as raw SSA values on purpose: the row sum is a
                # vec2 and the accumulators vec16 so the allocator does not spill at 4
                # waves/SIMD; typed re-wrapping per iteration was not re-measured.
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
                init = [zero16] * NDT + [
                    _to_raw(fx.Float32(0.0)),
                    _to_raw(fx.Float32(NO_REF)),
                ]
                init = init + [_to_raw(fx.Vector.filled(2, 0.0, fx.Float32))] + ids0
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
                    nlo = ceildiv(nlo, NBUF) * NBUF
                    nlo = (nlo < nt).select(nlo, nt)
                    n_in = (n_in > nlo).select(n_in, nlo)
                    for jj, st in range(0, nlo, 1, init=init):  # type: ignore[call-overload]
                        j = fx.Int32(jj)
                        fin_lo = yield step(j, st, None, True, dec_mode)
                    init = list(fin_lo)
                else:
                    nlo = fx.Int32(0)
                ngr = (n_in - nlo) // NBUF
                for gi, st in range(0, ngr, 1, init=init):  # type: ignore[call-overload]
                    j0 = nlo + fx.Int32(gi) * NBUF
                    for u in range_constexpr(NBUF - 1):
                        st = step(j0 + u, st, u, False, dec_mode)
                    fin0 = yield step(j0 + NBUF - 1, st, NBUF - 1, False, dec_mode)
                for jj, st in range(nlo + ngr * NBUF, n_in, 1, init=list(fin0)):  # type: ignore[call-overload]
                    j = fx.Int32(jj)
                    fin = yield step(j, st, None, False, dec_mode)
                for jj, st in range(0, nt - n_in, 1, init=list(fin)):  # type: ignore[call-overload]
                    j = n_in + fx.Int32(jj)
                    fin2 = yield step(
                        j, st, None, "causal" if window else True, dec_mode
                    )
                return fin2

            o_base = buf_base_i64(out)
            o_v = ptr_buf_tensor(
                o_base + blk_tok * fx.Int64(o_s0 * 2),
                fx.BFloat16,
                unit_elems=4,
                unit_stride=1,
                num_records_bytes=fx.Int64(blk_rows) * fx.Int64(o_s0 * 2),
            )
            o_row = tok_b * o_s0 + head * hd + hl * 4

            def store_out(o_acc, inv):
                for dt in range_constexpr(NDT):
                    ov = _vec(o_acc[dt], 16) * fx.Float32(inv)
                    for i in range_constexpr(4):
                        seg = ov.shuffle(
                            ov, [4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3]
                        ).to(fx.BFloat16)
                        buf_copy_store(
                            o_v,
                            o_row + 32 * dt + 8 * i,
                            seg,
                            fx.BFloat16,
                            unit_elems=4,
                        )

            # combine record per lane: offset, row sum, then 16 NDT output values;
            # stored element-major per wave so the 64 lanes hit consecutive words
            NE = 2 + 16 * NDT

            def cmb_ptr(slot, e):
                p = lptr + fx.Int64(((slot * NE + e) * 64 + lane) * 4)
                # words are 4-byte aligned; lptr's 16 would over-claim for the access
                return fx.recast_iter(
                    fx.PointerType.get(fx.Float32.ir_type, p.memspace, 4), p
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
                    buf_copy_store(
                        ws_v,
                        rec_off + e * 64,
                        fx.Float32(pvals[e]),
                        fx.Float32,
                        cache_modifier=17,
                    )
                cptr = fx.inttoptr(
                    fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4),
                    buf_base_i64(cnt) + fx.Int64(row) * fx.Int64(4),
                )
                # An agent-scope release fence lowers to buffer_wbl2, which writes back
                # every dirty line in the XCD's L2 (~300us at 128x131072). Instead the
                # partials are stored write-through (sc0 sc1, cache_modifier=17) and
                # vmcnt(0) waits for them to complete before the counter atomic, so
                # only the partials are published. The workgroup-scope release on the
                # atomic is the IR-level ordering: a monotonic atomic would let LLVM sink
                # the partial stores past it, and vmcnt(0) is an intrinsic, not an IR
                # barrier. It adds no cache maintenance here (the stores already bypass
                # the caches); the agent-scope visibility is vmcnt(0) above.
                fx.rocdl.s_waitcnt(vmcnt=0)
                old = fx.atomic_add(
                    cptr,
                    (lane == 0).select(fx.Int32(1), fx.Int32(0)),
                    syncscope=fx.rocdl.SyncScope.Workgroup,
                    ordering=fx.AtomicOrdering.Release,
                )
                old = wave_uniform_i32(old)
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
                        j = fx.Int32(jj)
                        roff = r_base + j * (NE * 64)
                        rv = [
                            buf_copy_load(ws_v, roff + e * 64, fx.Float32)
                            for e in range_constexpr(NE)
                        ]
                        ml = _vec(mst[0], 2)
                        m_a = ml[0]
                        m_n = fx.min(m_a, rv[0])
                        fa = _exp2((m_n - m_a) * (1.0 / cpo))
                        fb = _exp2((m_n - rv[0]) * (1.0 / cpo))
                        l_n = ml[1] * fa + rv[1] * fb
                        nst = [_to_raw(fx.Vector.from_elements([m_n, l_n], fx.Float32))]
                        for dt in range_constexpr(NDT):
                            ov = _vec(mst[1 + dt], 16)
                            nst.append(
                                _to_raw(
                                    fx.Vector.from_elements(
                                        [
                                            ov[r] * fa + rv[2 + 16 * dt + r] * fb
                                            for r in range(16)
                                        ],
                                        fx.Float32,
                                    )
                                )
                            )
                        fin_m = yield nst
                    l_f = _vec(fin_m[0], 2)[1]
                    store_out(list(fin_m[1 : 1 + NDT]), v_descale / l_f)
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
                l_d = lv_d[0] + lv_d[1]
                # P of a wave is 2^(mref / cpo) times the true weight; a wave whose
                # keys were all masked (thr = NO_REF) has l = O = 0 and is excluded
                mref_d = fx.Float32(fin_d[NDT])
                seen = fx.Float32(fin_d[NDT + 1]) > fx.Float32(-1.0e29)
                mv = seen.select(mref_d, fx.Float32(1.0e30))
                # all waves are past their last LDS read and the trailing DMAs are drained
                tile_barrier(0)
                if wave != 0:
                    slot = wave - 1
                    vals = [mv, l_d] + [
                        _vec(o_d[dt], 16)[r] for dt in range(NDT) for r in range(16)
                    ]
                    for e in range_constexpr(NE):
                        fx.generic_store(cmb_ptr(slot, e), vals[e])
                fx.gpu.barrier()
                if wave == 0:
                    ms = [mv]
                    ls = [l_d]
                    os_ = [
                        [_vec(o_d[dt], 16)[r] for r in range(16)] for dt in range(NDT)
                    ]
                    parts = []
                    for w in range_constexpr(NW - 1):
                        rec = [
                            fx.generic_load(cmb_ptr(w, e), dtype=fx.Float32)
                            for e in range(NE)
                        ]
                        parts.append(rec)
                    ms += [p[0] for p in parts]
                    m_lo = ms[0]
                    for x in ms[1:]:
                        m_lo = fx.min(m_lo, x)
                    fs = [_exp2((m_lo - x) * (1.0 / cpo)) for x in ms]
                    l_t = ls[0] * fs[0]
                    for w in range_constexpr(NW - 1):
                        l_t = l_t + parts[w][1] * fs[w + 1]
                    o_t = []
                    for dt in range_constexpr(NDT):
                        elems = []
                        for r in range_constexpr(16):
                            acc_e = os_[dt][r] * fs[0]
                            for w in range_constexpr(NW - 1):
                                acc_e = acc_e + parts[w][2 + 16 * dt + r] * fs[w + 1]
                            elems.append(acc_e)
                        o_t.append(_to_raw(fx.Vector.from_elements(elems, fx.Float32)))
                    if ns == 1:
                        store_out(o_t, v_descale / l_t)
                    if ns > 1:
                        split_merge(m_lo, l_t, o_t, ns)
            else:
                fin_p = run_tiles(False)
                lsum = _vec(fin_p[NDT + 2], 2)
                store_out(list(fin_p[0:NDT]), v_descale / (lsum[0] + lsum[1]))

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
        # Raw attribute: the stable route is the waves_per_eu compile hint
        # (flyc.compile[{"waves_per_eu": n}]), which is set by the caller of
        # flyc.compile, while this launcher is dispatched through _run_compiled and the
        # AOT replay, which pass no hints; the attribute travels with the kernel here.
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
# These are the compiled kernels' VGPR counts, used only for the split occupancy
# estimate; a stale value costs performance, never correctness. FlyDSL 0.6.0 does not
# expose the count on the compiled object, so refresh by dumping the ISA/hsaco of the
# variant and reading `.vgpr_count` (code-object notes, `llvm-readobj --notes`) or
# `amdhsa_next_free_vgpr` in the disassembly.
_VARIANT_VGPRS = {
    (64, False): 166,
    (64, True): 126,
    (128, False): 256,
    (128, True): 256,
}
_slots_cache: dict = {}


def _nbuf(head_size: int, exp_free: bool, window: int = 0) -> int:
    """LDS stages: 3 where they keep the variant's occupancy (D64 exact: 3 WGs x
    48 KB), else 2 (exp-free at 4 WGs / CU and D128 at 2 would be LDS-bound).
    Only full-attention calls (window <= 0) take 3: they gain ~5% on decode-row mixed
    batches (>300 us), while sliding-window calls regress 2-7% (the short key loop
    pays the extra prologue stage)."""
    return 3 if head_size == 64 and not exp_free and window <= 0 else 2


# (device, stream) -> [counters, partials, pinned, captured]. `pinned` keeps the
# superseded buffers a graph capture used alive; uncaptured ones are freed.
_split_bufs: dict = {}


def _split_slots(device, head_size: int, exp_free: bool) -> int:
    """Resident workgroups of the variant: CUs x WGs per CU from its VGPRs."""
    key = (device, head_size, bool(exp_free))
    s = _slots_cache.get(key)
    if s is None:
        v = _VARIANT_VGPRS[(head_size, bool(exp_free))]
        v = ceildiv(v, _VGPR_GRANULE) * _VGPR_GRANULE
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
    tiles = ceildiv(max(int(max_seqlen_k), 1), TILE)
    if window > 0:
        tiles = min(tiles, ceildiv(window, TILE) + 1)
    if slots > 0 and unsplit >= SPLIT_GATE * slots:
        return 1, max(tiles, 1)
    f = SPLIT_WIDE if slots > 0 and unsplit * 8 < slots else SPLIT_NARROW
    sp = max(SPLIT_MIN_TILES, ceildiv(tiles, f))
    return ceildiv(tiles, sp), sp


def _pow2(n: int) -> int:
    return 1 << (max(n, 1) - 1).bit_length()


def _new_split_buffers(device, rows, words):
    # persistent_alloc: a buffer allocated inside a capture would come from the graph's
    # private pool, which can hand its address to an intermediate the graph rewrites.
    with persistent_alloc(device):
        cnt = torch.empty(rows, dtype=torch.int32, device=device)
        ws = torch.empty(words, dtype=torch.float32, device=device)
    if not torch.cuda.is_current_stream_capturing():
        cnt.zero_()
        return cnt, ws
    # A zero fill on the capturing stream is only recorded into the graph, which would
    # leave the counters undefined for an eager call before the first replay. Fill them
    # on a stream outside the capture so they are zero now; the kernel re-arms them
    # after every call, so eager calls and replays can share them.
    side = torch.cuda.Stream(device)
    with relaxed_capture_mode(), torch.cuda.stream(side):
        cnt.zero_()
        side.synchronize()
    return cnt, ws


# Not aiter.utility.graph_alloc.capture_scoped_cache: the workspace size varies per call
# (grown to powers of two) and the kernel re-arms its own counters, so eager calls and
# graph replays share one buffer.
def _split_buffers(device, n_rows, n_words, stream=None):
    """Per-(device, stream) workspace and zero-initialised arrival counters, grown on
    demand to a power of two. The kernel re-arms each counter it uses, so they stay
    zero between calls. A buffer that a graph capture used is kept alive when growth
    replaces it; an uncaptured one is dropped. Calls and graph replays sharing a
    stream's workspace must not overlap."""
    # Keyed by stream too: launches on two streams of one device run concurrently, and
    # would otherwise share the partials and counters. Costs one workspace per stream
    # (~71-143 MB each at large shapes).
    # `stream`: the caller's raw handle of the current stream on `device`.
    # Hit path first (small calls are host-bound): the entry exists and is big enough,
    # so only the capture mark below applies.
    # One key on both paths: the device index resolved the same way, so a device passed
    # as "cuda" and as "cuda:N" share an entry.
    idx = device.index if getattr(device, "index", None) is not None else None
    if idx is None:
        idx = torch.device(device).index
    if idx is None:
        idx = torch.cuda.current_device()
    if stream is None:
        stream = torch.cuda.current_stream(idx).cuda_stream
    # One workspace per (device, stream), alive for the process: the count is bounded
    # by the streams used. Graphs captured on one stream share it, so their replays
    # must be serialized on that stream; concurrent replay on other streams is
    # unsupported, and switching device or stream mid-workload is not expected usage.
    key = (idx, stream)
    ent = _split_bufs.get(key)
    if ent is not None and ent[0].numel() >= n_rows and ent[1].numel() >= n_words:
        if torch.cuda.is_current_stream_capturing():
            ent[3] = True
        return ent[0], ent[1]
    dev = torch.device("cuda", idx)
    if ent is None or ent[0].numel() < n_rows or ent[1].numel() < n_words:
        rows = _pow2(max(n_rows, 0 if ent is None else ent[0].numel()))
        words = _pow2(max(n_words, 0 if ent is None else ent[1].numel()))
        cnt, ws = _new_split_buffers(dev, rows, words)
        if ent is None:
            ent = _split_bufs[key] = [cnt, ws, [], False]
        else:
            # Growth is by _pow2, so pinned buffers per stream are bounded by the
            # distinct power-of-two sizes captured (log2 of the max workspace). They
            # cannot be freed: a captured graph still references them.
            if ent[3]:
                ent[2].append((ent[0], ent[1]))
            ent[0], ent[1], ent[3] = cnt, ws, False
    if torch.cuda.is_current_stream_capturing():
        ent[3] = True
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
    max_seqlen_k: int = 0,
) -> None:
    """Causal extend attention: `out [tokens, gqa * kv_heads, head_size]` (BF16) over
    the paged FP8 cache (`k_cache` / `v_cache` `[pages, page, kv_heads, head_size]`
    views; head_size 64 or 128).
    `q` is FP8 e4m3 and `q_scale` is its descale (true q = q * q_scale).
    `seq_lens` counts each request's cached plus new tokens; `q_scale`, `k_scale`,
    `v_scale` are one-element float32 tensors; `window` > 0 limits each query to its
    last `window` keys. P at the running maximum is 2^bias (bias <= log2(448), or
    <= 8.75 for exp_free codes). int32 metadata.
    `max_seqlen_k` > 0 (an upper bound on `seq_lens`) enables split-KV of
    single-token rows across workgroups, merged in-kernel."""
    max_bias = MAX_CODE_BIAS if exp_free else LOG2_448
    if not 0.0 <= bias <= max_bias:
        raise ValueError(f"bias {bias} outside [0, {max_bias}]")
    if q.shape[2] not in (64, 128):
        raise ValueError(f"head_size {q.shape[2]} unsupported; expected 64 or 128")
    n = q.shape[0]
    # An empty shard has nothing to write; launching would still run the page-id
    # prologue and read entry 0 of a possibly empty block table.
    if n == 0:
        return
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
    stream = current_raw_stream(dev_idx)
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
            _nbuf(q.shape[2], exp_free, window),
            dev_idx,
        ),
        q.view(torch.uint8),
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
