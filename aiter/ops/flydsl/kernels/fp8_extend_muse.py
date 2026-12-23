# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Adapted from https://github.com/sgl-project/sglang/pull/49704
# Adapted from vllm-project/vllm#69191 (rocm_fp8_extend, commit
# a5bdb37a71cbe8627ab76698b1baeef68e4c6ba8), itself adapted from sglang#49704;
# modified for aiter by AMD: FP8 e4m3 query with a runtime q_is_unit flag,
# rank-5 shuffled Muse KV cache (page 16/64, block-outer K LDS with the
# k_row_permutation(32) mapping in the K read address), and the head-RMSNorm x
# sigmoid output-gate epilogue (attention output rounded to bf16 first, then
# fp32 RMSNorm x sigmoid, one bf16 store, XOR 8/4/2/1 reduction tree).
# Split-KV extend support: runtime segments + fp32 partial O/M/L workspace,
# combined by aiter/ops/flydsl/kernels/muse_extend_reduce.py (no new env).
# The exp-free softmax option is enabled for this specialization (not a public
# switch); its formulation follows arXiv:2611.09225 (Wu, Korhonen, Carabano
# Bravo, "Fused-Softmax for efficient quantized attention").
"""Muse D64 causal FP8 extend attention on gfx950 in FlyDSL: head size 64,
GQA 8 (TP4/TP8 KV heads 4/2), rank-5 shuffled KV cache, bf16 output. The
upstream base's linear/D128 paths remain internal and are not exposed by the
aiter entry.

Query `[tokens, gqa * kv_heads, head_size]` (FP8 e4m3, dequantized by a
per-tensor descale; q_descale None is a runtime unit flag) over the paged FP8
e4m3 KV cache, causal, optionally with a sliding window; BF16 output. This
aiter entry uses the rank-5 Muse shuffled layout:
K `[blocks, kv_heads, head_size/16, page, 16]`, V
`[blocks, kv_heads, page/16, head_size, 16]` with page 16 or 64, head size 64,
GQA 8 (the upstream linear/D128 paths remain internal). A request's cached
prefix and new tokens form one key range (the new tokens' K/V are already in
the cache), so there is no prefix/new split and no merge.

The head is handled in 64-dim planes: K and V tiles are stored per plane, QK
chains one MFMA per plane and PV runs one 32-dim output tile per 32 dims.

One workgroup is 128 // gqa query tokens x one KV head (128 query columns) on 4
waves (16 tokens at gqa 8). The kernel works in transposed form on 32x32x64
scaled FP8 MFMAs: S^T = K Q^T per 128-key tile, with Q^T held in registers. P is
FP8 e4m3, encoded against the running row maximum m with P(m) = 2^bias, and feeds
the PV MFMA directly; the row sums come from the same P bytes, so keys whose P
rounds to zero drop out of numerator and denominator.

The query is FP8 e4m3 (true q = fp8 * q_descale): the residual scale between
the E8M0 MFMA B scale and q_descale * k_descale * 8 log2(e) * scale is applied
in softmax. P is e4m3(exp2(s c + bias - m)) (exp2 + RNE e4m3); the exp-free
option (e4m3 code 8 z + 56 for z = log2(P), arXiv:2611.09225) is enabled here
and is not a public switch.

K/V tiles are LDS-DMA'd one 16-row block per instruction through per-block
buffer descriptors, so rows past a request read as zero. Two LDS stages, with
16-byte chunks XOR-swizzled by row for conflict-free K and transposed V reads.
For the shuffled layout K uses block-outer `[block][chunk4][token16][x16]` LDS
without DMA permutation; the `k_row_permutation(32)` mapping lives in the K read
address, so P keeps V's intact 16-token order. V uses the 64-key shuffled V page
layout (`muse_shuffled_v_layout`) and masks tail/window bytes per dword.

With `gate_norm` the final store applies the Muse output epilogue per 64-dim
head: head RMSNorm(eps) x sigmoid(output_gate), fp32 math after rounding the
attention output to bf16, one bf16 store; `output_gate`'s row stride is a runtime
argument (e.g. 4608 with a tail-slice view at column 2560).
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl.expr import arith, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.muse_v_layout import (
    muse_shuffled_v_copy,
    muse_shuffled_v_layout,
    muse_shuffled_v_tokens,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    _to_raw,
    buf_base_i64,
    buf_copy_store,
    current_raw_stream,
    ptr_buf_tensor,
)

PLANE = 64  # head dims per K / V plane (one 32x32x64 QK MFMA)
NW = 4  # waves per workgroup
TILE = 128  # keys per tile
PAGE = 16  # rows per LDS-DMA block
NBUF = 2  # LDS stages
LOG2E = 1.4426950408889634
# log2 of P at the running maximum: 8 -> P=256 (FlashAttention-3 FP8 convention,
# matched by the upstream vLLM #69191 caller's P_MAX_LOG2=8.0).
P_MAX_LOG2 = 8.0
# Constants for the exp-free softmax formulation.
CODE_PER_OCTAVE = 8.0
CODE_ONE = 56.0  # e4m3 code of 1.0
NO_REF = -1.0e30  # reference of a column that has only seen masked keys
SHUF_X = 16  # vector width of the Muse shuffled cache
SHUF_PAGE = 64  # keys per LDS V slot (4 groups of 16 tokens)
GATE_HEAD_DIM = 64  # the head-RMSNorm x sigmoid output gate is per 64-dim head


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


def _pair_sum32(x_f32):
    """Sum of x over lanes l and l ^ 32 (the two lanes holding one 64-dim head).

    Raw op: permlane32_swap is not in fx.rocdl.__all__ on FlyDSL 0.5.x; the
    stable shuffle_xor route lowers through ds_bpermute/ds_swizzle.
    """
    i32 = ir.IntegerType.get_signless(32)
    pair = ir.Type.parse("!llvm.struct<(i32, i32)>")
    raw = arith.bitcast(T.i32, _to_raw(x_f32))
    sw = _rocdl.permlane32_swap(pair, raw, raw, False, True)
    a = arith.bitcast(T.f32, llvm.extractvalue(i32, sw, [0]))
    b = arith.bitcast(T.f32, llvm.extractvalue(i32, sw, [1]))
    return fx.Float32(arith.addf(a, b))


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


_MUSE_AOT_CACHE = None


def _muse_aot_cache():
    global _MUSE_AOT_CACHE
    if _MUSE_AOT_CACHE is None:
        from aiter.aot.flydsl.aot_cache import FlyDSLAotCache

        _MUSE_AOT_CACHE = FlyDSLAotCache("muse_attn_fp8_d64")
    return _MUSE_AOT_CACHE


@functools.lru_cache(maxsize=64)
def _launcher(hk, page_rows, window, gqa, hd, gate_norm, device):
    """Build the launcher for a 16-key Muse specialization.

    Compile-time key (all passed to bind_aot): head_dim (64), gqa (8),
    causal (True), page_rows (16/64), num_kv_heads (4/2), window (0/2048),
    has_gate. Runtime scalars (softmax_scale, strides, q_is_unit, gate_s0,
    gate_eps, seq lengths, batch metadata) are launch arguments; device only
    keeps the JIT launcher cache per device and is excluded from the AOT key.
    """
    shuffled = True
    exp_free = True  # exp-free softmax with waves_per_eu=3
    half = False  # noqa: F841
    bias = P_MAX_LOG2
    ppb = page_rows // PAGE
    assert hd == GATE_HEAD_DIM
    assert ppb == 1 or ppb % 2 == 0
    BQ = NW * 32 // gqa  # query tokens per workgroup
    NPL = hd // PLANE  # K / V planes
    NDT = hd // 32  # 32-dim output tiles
    STAGE = 2 * TILE * hd  # K + V bytes of one LDS stage
    sub = 64 if (exp_free or NPL > 1) else TILE  # keys per softmax step
    mts = sub // 32  # 32-key MFMA row tiles per step
    nsub = TILE // sub
    # exp-free softmax with waves_per_eu=3 for D64
    waves_per_eu = 3 if NPL == 1 else 2
    nid = 2 if ppb == 1 else 1  # page-id loads per wave and tile
    V_BASE = NPL * TILE * PLANE  # bytes of the K planes in one LDS stage
    SHUF_PAGE_TOK = ppb * PAGE  # cache page tokens: 16 or 64
    SHUF_K_CHUNK = SHUF_PAGE_TOK * SHUF_X  # one 16-dim chunk of a cache page
    SHUF_V_GROUP = hd * SHUF_X  # one 16-token group: [hd, 16] bytes
    SHUF_PAGE_BYTES = hd * SHUF_PAGE_TOK  # one cache page per head
    SHUF_LDS_V_PAGE = hd * SHUF_PAGE  # one 64-key LDS V slot (4 groups)
    cpo = CODE_PER_OCTAVE if exp_free else 1.0
    code_ref = cpo * bias + (CODE_ONE if exp_free else 0.0)  # running maximum
    attrs = {"rocdl.waves_per_eu": waves_per_eu}
    four_waves = waves_per_eu == 4
    if four_waves:
        attrs["llvm.passthrough"] = [["target-features", "-packed-fp32-ops"]]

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
        kv_s0: fx.Int32,
        kv_s1: fx.Int32,
        kv_sh: fx.Int32,
        v_s0: fx.Int32,
        v_sh: fx.Int32,
        gate: fx.Tensor,
        gate_s0: fx.Int32,
        gate_eps: fx.Float32,
        q_is_unit: fx.Int32,
        softmax_scale: fx.Float32,
        parts_o: fx.Tensor,
        parts_m: fx.Tensor,
        parts_l: fx.Tensor,
        segments: fx.Int32,
        p_segs: fx.Int32,
        uniform_q8: fx.Int32,
    ):
        pid = fx.block_idx.x
        tid = fx.thread_idx.x
        wave = _uniform(tid // 64)
        lane = tid % 64
        col = lane % 32
        hl = lane // 32
        seg = pid % segments
        group = pid // segments
        h = group % hk
        cu_r = buffer_ops.create_buffer_resource(cuq, max_size=True)
        sl_r = buffer_ops.create_buffer_resource(seqlens, max_size=True)
        bt_r = buffer_ops.create_buffer_resource(table, max_size=True)
        sc_r = [
            buffer_ops.create_buffer_resource(x, max_size=True) for x in (qd, kd, vd)
        ]

        def sload(r, i):
            return fx.Int32(
                buffer_ops.buffer_load(r, i, vec_width=1, dtype=T.i32, is_scalar=True)
            )

        # Uniform q8 exact grid (runtime flag; not a compile key): grid is
        # num_seqs * hk * segments with no gap workgroups. Each workgroup maps
        # directly to seq = B - 1 - group // hk (same longest-first order as the
        # general grid) with local = 0 and skips the 16-step cu_q search.
        # Ragged/mixed calls pass uniform_q8 = 0 and keep the general mapping.
        seq_u = num_seqs - 1 - group // hk
        seq_u = (seq_u > 0).select(seq_u, fx.Int32(0))
        seq = seq_u
        q_start = sload(cu_r, seq)
        q_len = sload(cu_r, seq + 1) - q_start
        local = fx.Int32(0)
        if uniform_q8 == fx.Int32(0):
            # longest blocks (last of a request) first; same-qb segments adjacent
            qb = nqb - 1 - group // hk
            # request owning q-block qb in the grid numbering cu_q[s] // BQ + s
            lo = fx.Int32(0)
            hi = num_seqs
            # Fixed 16-step search covers up to 65535 requests (host enforces);
            # no compile-time logb bucket in the 16-key space.
            for _ in range_constexpr(16):
                mid = (lo + hi) // 2
                go = lo < hi
                val = sload(cu_r, mid) // BQ + mid
                lo = (go & (val <= qb)).select(mid + 1, lo)
                hi = (go & (val > qb)).select(mid, hi)
            seq = lo - 1
            seq = (seq > 0).select(seq, fx.Int32(0))
            q_start = sload(cu_r, seq)
            q_len = sload(cu_r, seq + 1) - q_start
            local = qb - (q_start // BQ + seq)
        valid = (local * BQ < q_len) & (local >= 0)
        seq_len = sload(sl_r, seq)
        ctx = seq_len - q_len
        raw_scales = [arith.bitcast(T.f32, _to_raw(sload(r, 0))) for r in sc_r]
        # q_descale=None is a runtime unit flag (qd points at k_descale as a
        # valid placeholder); k/v descales are required f32[1] tensors. No
        # unit tensor is allocated on the host.
        q_unit = arith.cmpi(arith.CmpIPredicate.ne, _to_raw(q_is_unit), _i32c(0))
        q_scale = arith.select(q_unit, _f32(1.0), raw_scales[0])
        k_descale = raw_scales[1]
        v_descale = raw_scales[2]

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
        blk_tok = fx.Int64(q_start) + fx.Int64(local * BQ)
        q_base = buf_base_i64(q)
        q_rs = buffer_ops.create_buffer_resource_from_addr(
            _to_raw(q_base + blk_tok * fx.Int64(q_s0)),
            num_records_bytes=_to_raw(fx.Int64(blk_rows) * fx.Int64(q_s0)),
        )
        tok_b = wave * (32 // gqa) + col // gqa  # token within the block
        tok = local * BQ + tok_b
        head = h * gqa + col % gqa
        # q is FP8 e4m3 (true q = fp8 * q_scale). Load the bytes directly as the
        # QK MFMA operand (no second rounding). c = q_descale * k_descale *
        # code_scale splits into the E8M0 B scale 2^e, e = floor(log2 c), and the
        # residual q_res = c * 2^-e in [1, 2) applied to the raw scores in
        # softmax_step. Byte offsets: 1 byte/element; loads 2 p, 2 p + 1 read
        # plane p, 32 dims (8 words) per lane half, planes 64 bytes apart.
        q_off = (tok_b * q_s0 + head * hd + hl * 32) // 4
        qw = []
        for i4 in range_constexpr(2 * NPL):
            v4 = _vec(
                buffer_ops.buffer_load(
                    q_rs, q_off + 4 * i4 + (i4 // 2) * 8, vec_width=4, dtype=T.i32
                ),
                4,
                fx.Int32,
            )
            qw.extend(_to_raw(v4[e]) for e in range(4))
        code_scale_rt = arith.mulf(
            arith.mulf(_f32(cpo), _to_raw(softmax_scale)), _f32(LOG2E)
        )
        c_t = arith.mulf(arith.mulf(k_descale, code_scale_rt), q_scale)
        t_bits = arith.bitcast(T.i32, c_t)
        e_q = arith.subi(
            arith.andi(arith.shrui(t_bits, _i32c(23)), _i32c(255)), _i32c(127)
        )
        e_q = arith.maxsi(arith.minsi(e_q, _i32c(126)), _i32c(-126))
        q_res = arith.mulf(
            c_t,
            arith.bitcast(T.f32, arith.shli(arith.subi(_i32c(127), e_q), _i32c(23))),
        )
        q_sb = arith.addi(_i32c(127), e_q)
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

        lds = fx.SharedAllocator().allocate(Lds).peek()
        lptr = lds.kv.ptr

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
        s1w = kv_s1 // 4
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
            if fx.const_expr(shuffled):
                # Rank-5 Muse pages: K [blk, kv, D/16, page, 16] and
                # V [blk, kv, page/16, D, 16], x = 16. A 128-key tile spans 8
                # 16-token blocks, two per wave.
                pi0 = tile * 8 + wave * 2
                pc0 = (pi0 < last_page).select(pi0, last_page)
                blk0 = pc0 % ppb
                for pl in range_constexpr(NPL):
                    # K plane pl, block-outer LDS [block][chunk4][token16][x16]
                    # (1024 B/block): lane l = chunk l//16, token l%16 lands at
                    # M0 + 16 l. Global dim chunks 4 pl .. 4 pl+3 are copied
                    # without permutation; the k_row_permutation(32) mapping is
                    # applied in the K read address (k_rd) below.
                    for n in range_constexpr(2):
                        pid = ids[n] if ppb == 1 else ids[0]
                        page_id = fx.Int64(_uniform(pid))
                        k_page = k_base + h_off + page_id * fx.Int64(kv_s0)
                        blk_in_page = (blk0 + n) % ppb
                        abs_blk = pi0 + n
                        c_loc = lane // 16
                        tn = lane % 16
                        tok_global = abs_blk * 16 + tn
                        valid = tok_global < seq_len
                        if fx.const_expr(window):
                            valid = valid & (tok_global >= lo_key)
                        k_off = (fx.Int32(4 * pl) + c_loc) * SHUF_K_CHUNK + (
                            blk_in_page * 16 + tn
                        ) * SHUF_X
                        k_off = valid.select(k_off, fx.Int32(0x7FFFFFF0))
                        rs = buffer_ops.create_buffer_resource_from_addr(
                            _to_raw(k_page),
                            num_records_bytes=_to_raw(fx.Int64(SHUF_PAGE_BYTES)),
                        )
                        dst = wave_lds + (stage_off + pl * (TILE * PLANE) + n * 1024)
                        _rocdl.raw_ptr_buffer_load_lds(
                            rs,
                            fx.to_llvm_ptr(lptr + fx.Int64(dst)),
                            _i32c(16),
                            _to_raw(k_off),
                            _i32c(0),
                            _i32c(0),
                            **_scope_kw(sc),
                        )
                    # V group: global group blk_in_page of the block's page,
                    # written to LDS group (wave % 2) * 2 + n of page slot
                    # wave // 2 in the 64-key shuffled V layout.
                    for n in range_constexpr(2):
                        pid = ids[n] if ppb == 1 else ids[0]
                        page_id = fx.Int64(_uniform(pid))
                        v_page = (
                            v_base
                            + fx.Int64(h) * fx.Int64(v_sh)
                            + page_id * fx.Int64(v_s0)
                        )
                        blk_in_page = (blk0 + n) % ppb
                        g_lds = (wave % 2) * 2 + n
                        v_off = (
                            blk_in_page * SHUF_V_GROUP
                            + fx.Int32(pl * 1024)
                            + lane * SHUF_X
                        )
                        if fx.const_expr(window):
                            v_off = (pi0 + n >= lo_page).select(
                                v_off, fx.Int32(0x7FFFFFF0)
                            )
                        rs_v = buffer_ops.create_buffer_resource_from_addr(
                            _to_raw(v_page),
                            num_records_bytes=_to_raw(fx.Int64(SHUF_PAGE_BYTES)),
                        )
                        v_lds = _uniform(
                            (wave // 2) * SHUF_LDS_V_PAGE + g_lds * SHUF_V_GROUP
                        )
                        dst_v = v_lds + (stage_off + V_BASE + pl * 1024)
                        _rocdl.raw_ptr_buffer_load_lds(
                            rs_v,
                            fx.to_llvm_ptr(lptr + fx.Int64(dst_v)),
                            _i32c(16),
                            _to_raw(v_off),
                            _i32c(0),
                            _i32c(0),
                            **_scope_kw(sc),
                        )
                return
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
                    nv = (tile * 8 + wave * 2 + n >= lo_page).select(nv, fx.Int32(0))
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
                                    else fx.Int64(_uniform(ids[n])) * fx.Int64(kv_s0)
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

        # K reads. Linear: lane (col, hl) reads key 32 mt + col, logical chunks
        # 2 hl, 2 hl + 1; swz_k(row) = (row + row // 4) % 4, as the loader's
        # swz_wk. Shuffled LDS is block-outer [block][chunk4][token16][x16];
        # slot col of a 32-key strip holds token
        # k_row_permutation(32)[col] = 16*hl + r:
        # blkbit = (col>>2)&1, t16 = (col&3)|((col>>4)&1)<<3|((col>>3)&1)<<2.
        if fx.const_expr(shuffled):
            blkbit = (col >> 2) & fx.Int32(1)
            t16 = (
                (col & fx.Int32(3))
                + ((col >> 4) & fx.Int32(1)) * 8
                + ((col >> 3) & fx.Int32(1)) * 4
            )
            k_rd = [
                blkbit * 1024 + (fx.Int32(2) * hl + u) * 256 + t16 * 16
                for u in range_constexpr(2)
            ]
        else:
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
            + fx.Int32(arith.xori(_to_raw(2 * (dt % 2) + gq % 2), _to_raw(swz_v))) * 16
            + (li % 2) * 8
            for dt in range_constexpr(NDT)
        ]

        zero16 = _to_raw(fx.full(16, 0.0, fx.Float32))
        zero4 = _to_raw(fx.full(4, 0.0, fx.Float32))
        if fx.const_expr(shuffled):
            # Shuffled V reader state: the 64-key shuffled V page view is rebuilt
            # per softmax step with its stage/page offset; the copy atom and token
            # layout are the stable D128 shuffled V helpers (local copy).
            _v_ptr_ty = fx.PointerType.get(
                fx.Float8E4M3FN.ir_type,
                fx.AddressSpace.Shared,
                alignment=16,
            )
            _v_lds_iter = fx.recast_iter(_v_ptr_ty, lptr)
            _v_copy_atom, _v_thr_copy = muse_shuffled_v_copy(lane)
            _v_token_layout = muse_shuffled_v_tokens()
        # Row sums on one 16x16x128 MFMA per 64 keys: lane l's 32 P bytes are read as
        # column l % 16, k-group l // 16, so the group parity is the column half; A row
        # i keeps (ones) only the groups of parity (i // 4) % 2, which puts column
        # l % 32's sum in the rows lane l receives. The ones are FP4 (e2m1 1.0 = 0x2),
        # 4 registers instead of 8: an FP8 operand holds lane l's k-group g = l // 16
        # as k 16 g .. + 15 and 64 + 16 g .. + 15, an FP4 one holds k 32 g .. + 31, so
        # FP4 registers 0-1 meet even groups and registers 2-3 odd ones.
        even = (((lane % 16) // 4) % 2) == 0
        one4 = fx.Int32(0x22222222)
        ones_sel = _to_raw(
            fx.Vector.from_elements(
                [even.select(one4, fx.Int32(0))] * 2
                + [even.select(fx.Int32(0), one4)] * 2,
                fx.Int32,
            )
        )

        def mfma16(a, b, acc):
            # A: FP4 e2m1 (cbsz 4), B: FP8 e4m3
            return fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                T.vec(4, T.f32), [a, b, acc, 4, 0, 0, s127, 0, s127]
            )

        def mfma(a, b, acc, sb=s127):
            return fx.rocdl.mfma_scale_f32_32x32x64_f8f6f4(
                T.vec(16, T.f32), [a, b, acc, 0, 0, 0, s127, 0, sb]
            )

        def softmax_step(j, stage_off, si, o_acc, mref, thr, l_run, masked, sc):
            # Keys sub * si .. of tile j: mts row tiles of 32 keys. State: mref = the
            # exponent offset bias - m as a pair (exact) or the code-offset tile
            # (exp_free); thr = the score above which the reference must move (raw S
            # units, or code units); l_run = the row sum (a pair).
            kfr = []
            for t in range_constexpr(mts):
                mt = si * mts + t
                kp = []
                for pl in range_constexpr(NPL):
                    parts = [
                        llvm.load(
                            T.vec(4, T.i32),
                            fx.to_llvm_ptr(
                                lptr
                                + fx.Int64(
                                    stage_off + (pl * TILE + mt * 32) * PLANE + k_rd[u]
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
            for t in range_constexpr(mts):
                # The residual scale and column offset join after the MFMA,
                # scaled by q_res, not as MFMA accumulator input.
                acc = zero16
                for pl in range_constexpr(NPL):
                    acc = mfma(kfr[t][pl], qf[pl], acc, q_sb)
                s.append(acc)
            ninf = fx.Float32(float("-inf"))
            flat = []
            for t in range_constexpr(mts):
                mt = si * mts + t
                x = _vec(s[t], 16)
                x = [
                    fx.math.fma(x[r], fx.Float32(q_res), fx.Float32(mref))
                    for r in range(16)
                ]
                if fx.const_expr(masked):
                    if fx.const_expr(shuffled):
                        # With permuted K rows (k_rd), C value r of lane hl is
                        # token offset 16*hl + r of the 32-key strip.
                        lim = qpos - j * TILE - 32 * mt
                        for r in range_constexpr(16):
                            key_off = fx.Int32(16) * hl + fx.Int32(r)
                            ok = key_off <= lim
                            if fx.const_expr(window):
                                ok = ok & (key_off >= lim - (window - 1))
                            flat.append(_to_raw(ok.select(x[r], ninf)))
                    else:
                        lim = qpos - j * TILE - 4 * hl
                        for r in range_constexpr(16):
                            kr = fx.Int32(32 * mt + 8 * (r // 4) + r % 4)
                            ok = kr <= lim
                            if fx.const_expr(window):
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
                ini = arith.cmpf(arith.CmpFPredicate.OGT, _to_raw(thr), _f32(-1.0e29))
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
                thr = _to_raw(
                    arith.select(arith.ori(ini, fin), _f32(code_ref), _f32(NO_REF))
                )
                mref = _to_raw(arith.subf(_to_raw(mref), d8))
                flat = [_to_raw(arith.subf(_to_raw(x), d8)) for x in flat]
                l_run = _scale_np(l_run, 2, alpha)
                o_acc = [_scale_np(o, 16, alpha) for o in o_acc]
            words = []
            if fx.const_expr(exp_free):
                fx.rocdl.sched_barrier(0)
                for w in range_constexpr(mts * 4):
                    acc_w = _i32c(0)
                    for b in range_constexpr(4):
                        acc_w = _cvt_u8(_to_raw(flat[4 * w + b]), b, acc_w)
                    words.append(acc_w)
            else:
                zs = [
                    [flat[2 * i], flat[2 * i + 1]]
                    for i in range_constexpr(len(flat) // 2)
                ]
                fx.rocdl.sched_barrier(0)
                for t in range_constexpr(mts):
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
            o_new = list(o_acc)
            lt = zero4
            for kq in range_constexpr(mts // 2):
                # P^T B operand of 64 keys (row tiles 2 ks, 2 ks + 1)
                ks = si * (mts // 2) + kq
                pb = _to_raw(
                    fx.Vector.from_elements(
                        [fx.Int32(w) for w in words[8 * kq : 8 * kq + 8]], fx.Int32
                    )
                )
                if fx.const_expr(not four_waves):
                    # row sums first, so their consumer sits after the PV MFMAs
                    lt = mfma16(ones_sel, pb, lt)
                v_frags = []
                if fx.const_expr(shuffled):
                    # 64-key V page slot ks of the shuffled V layout
                    # [4 groups, hd, 16]; K rows are permuted (k_rd), so QK C
                    # values (and the packed P) are already in V's token order
                    # 16*hl + r: no P reorder.
                    tile_start = j * TILE + ks * 64
                    page_off = stage_off + V_BASE + ks * SHUF_LDS_V_PAGE
                    page_view = fx.make_view(
                        fx.add_offset(_v_lds_iter, fx.Int32(page_off)),
                        muse_shuffled_v_layout(hd),
                    )
                    source = _v_thr_copy.partition_S(page_view)
                    masks = None
                    if fx.const_expr(masked):
                        # Zero V bytes past the sequence end and before the
                        # window (E4M3 tail bytes can decode to NaN in 0 * V);
                        # same per-dword token layout as the D128 shuffled mask.
                        masks = []
                        for half in range_constexpr(2):
                            for word in range_constexpr(4):
                                tok = fx.Int32(
                                    fx.get_scalar(
                                        fx.crd2idx(
                                            (fx.Int32(lane), half * 16 + word * 4),
                                            _v_token_layout,
                                        )
                                    )
                                )
                                tok_abs = tile_start + tok
                                cnt_end = seq_len - tok_abs
                                cnt_end = (cnt_end > 0).select(cnt_end, fx.Int32(0))
                                cnt_end = (cnt_end < 4).select(cnt_end, fx.Int32(4))
                                sh_e = (cnt_end > 0).select(
                                    (fx.Int32(4) - cnt_end) * 8, fx.Int32(24)
                                )
                                keep_e = (cnt_end > 0).select(
                                    fx.arith.shrui(fx.Int32(-1), sh_e),
                                    fx.Int32(0),
                                )
                                if fx.const_expr(window):
                                    cnt_s = lo_key - tok_abs
                                    cnt_s = (cnt_s > 0).select(cnt_s, fx.Int32(0))
                                    cnt_s = (cnt_s < 4).select(cnt_s, fx.Int32(4))
                                    sh_s = (cnt_s > 0).select(
                                        (fx.Int32(4) - cnt_s) * 8, fx.Int32(24)
                                    )
                                    keep_s = (cnt_s > 0).select(
                                        fx.arith.shrui(fx.Int32(-1), sh_s),
                                        fx.Int32(0),
                                    )
                                    keep_e = keep_e & (keep_s ^ fx.Int32(-1))
                                masks.append(keep_e)
                    for dt in range_constexpr(NDT):
                        parts = []
                        for half in range_constexpr(2):
                            fragment = fx.make_rmem_tensor(16, fx.Float8E4M3FN)
                            fx.copy(
                                _v_copy_atom,
                                source[(None, half), dt, 0],
                                fragment,
                            )
                            wf = fx.Vector(fragment.load()).bitcast(fx.Int32)
                            if fx.const_expr(masked):
                                mvec = fx.Vector.from_elements(
                                    masks[4 * half : 4 * half + 4], fx.Int32
                                )
                                wf = wf & mvec
                            parts += [
                                fx.Int32(wf[0]),
                                fx.Int32(wf[1]),
                                fx.Int32(wf[2]),
                                fx.Int32(wf[3]),
                            ]
                        v_frags.append(
                            _to_raw(fx.Vector.from_elements(parts, fx.Int32))
                        )
                        if fx.const_expr(not four_waves):
                            o_new[dt] = mfma(v_frags[dt], pb, o_new[dt])
                else:
                    for dt in range_constexpr(NDT):
                        rd = []
                        for r in range_constexpr(4):
                            off = (
                                stage_off
                                + v_rd[dt]
                                + (64 * ks + 32 * (r // 2) + 16 * (r % 2)) * PLANE
                            )
                            # Raw op: the stable transposed LDS read
                            # (fx.rocdl.cdna4.LDSReadTrans8_64b copy atom) cannot
                            # carry alias scopes; this issues ds_read_b64_tr_b8
                            # directly so the stage-scoped waits still apply.
                            rd.append(
                                _rocdl.ds_read_tr8_b64(
                                    T.vec(2, T.i32),
                                    fx.to_llvm_ptr(lptr + fx.Int64(off)),
                                    **_scope_kw(sc),
                                ).result
                            )
                        v_frags.append(
                            _cat(_cat(rd[0], rd[1], 2), _cat(rd[2], rd[3], 2), 4)
                        )
                        if fx.const_expr(not four_waves):
                            o_new[dt] = mfma(v_frags[dt], pb, o_new[dt])
                if fx.const_expr(four_waves):
                    # Row sums after the V reads: only one of the MFMA's four result
                    # registers is read, and at the 4-wave register budget the reads
                    # would reuse the others (write-after-write on an in-flight MFMA
                    # destination).
                    lt = mfma16(ones_sel, pb, lt)
                    for dt in range_constexpr(NDT):
                        o_new[dt] = mfma(v_frags[dt], pb, o_new[dt])
            # The row sum is carried as a pair (element 1 stays 0): as a lone scalar
            # in the loop state, register allocation spills at 4 waves / SIMD.
            lv = _vec(l_run, 2)
            l_new = arith.addf(_to_raw(lv[0]), _to_raw(_vec(lt, 4)[0]))
            l_run = _to_raw(
                fx.Vector.from_elements([fx.Float32(l_new), lv[1]], fx.Float32)
            )
            return o_new, mref, thr, l_run

        def tile_barrier():
            # Tile j's DMAs were issued one iteration ago and are the oldest VMEM ops
            # in flight: wait for them, then a bare s_barrier (gpu.barrier's release
            # fence would also wait for the DMAs just issued).
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_waitcnt(vmcnt=0)
            _rocdl.s_barrier()
            fx.rocdl.sched_barrier(0)

        def step(j, st, stage, masked):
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
            fx.rocdl.sched_barrier(0)
            for si in range_constexpr(nsub):
                o_acc, mref, thr, l_run = softmax_step(
                    ja, stage_off, si, o_acc, mref, thr, l_run, masked, sc
                )
            return (
                [_to_raw(x) for x in o_acc]
                + [_to_raw(mref), _to_raw(thr), _to_raw(l_run)]
                + [_to_raw(x) for x in nids]
            )

        # Split the tile range across `segments` workgroups (runtime; segments==1
        # keeps sb=0, se=nt_full, t0 unchanged). Segment length rounds up to an
        # NBUF multiple so the static-stage fast path stays aligned.
        nt_full = n_tiles - t0
        seg_tiles = ((nt_full + segments - 1) // segments + NBUF - 1) // NBUF * NBUF
        sb = (seg * seg_tiles < nt_full).select(seg * seg_tiles, nt_full)
        se = (sb + seg_tiles < nt_full).select(sb + seg_tiles, nt_full)
        nt_s = se - sb
        t0 = t0 + sb
        # prologue: tiles 0 .. NBUF - 2 in flight, page ids of tile NBUF - 1
        for t in range_constexpr(NBUF - 1):
            issue_dma(t0 + t, t * STAGE, pages(t0 + t), t)
        ids0 = pages(t0 + (NBUF - 1))
        # code offset 0 until a column's first finite maximum sets its reference
        init = [zero16] * NDT + [_to_raw(_f32(0.0)), _to_raw(_f32(NO_REF))]
        init = init + [_to_raw(fx.full(2, 0.0, fx.Float32))] + ids0
        # tiles counted from t0: [0, nlo) window-masked (rounded up to whole stage
        # groups), [nlo, n_in) unmasked in groups of NBUF with static LDS stages then
        # the rest with dynamic stages, [n_in, nt) causal-masked
        nt = nt_s
        n_in = interior - t0
        n_in = (n_in < nt).select(n_in, nt)
        n_in = (n_in > 0).select(n_in, fx.Int32(0))
        if fx.const_expr(window):
            nlo = lo_full - t0
            nlo = (nlo > 0).select(nlo, fx.Int32(0))
            nlo = (nlo + NBUF - 1) // NBUF * NBUF
            nlo = (nlo < nt).select(nlo, nt)
            n_in = (n_in > nlo).select(n_in, nlo)
            for jj, st in range(
                0, nlo, 1, init=init
            ):  # ty: ignore[no-matching-overload, not-iterable]
                j = fx.Int32(arith.index_cast(T.i32, _to_raw(jj)))
                fin_lo = yield step(j, st, None, True)
            init = list(fin_lo)
        else:
            nlo = fx.Int32(0)
        ngr = (n_in - nlo) // NBUF
        for gi, st in range(
            0, ngr, 1, init=init
        ):  # ty: ignore[no-matching-overload, not-iterable]
            j0 = nlo + fx.Int32(arith.index_cast(T.i32, _to_raw(gi))) * NBUF
            for u in range_constexpr(NBUF - 1):
                st = step(j0 + u, st, u, False)
            fin0 = yield step(j0 + NBUF - 1, st, NBUF - 1, False)
        for jj, st in range(
            nlo + ngr * NBUF, n_in, 1, init=list(fin0)
        ):  # ty: ignore[no-matching-overload, not-iterable]
            j = fx.Int32(arith.index_cast(T.i32, _to_raw(jj)))
            fin = yield step(j, st, None, False)
        for jj, st in range(
            0, nt - n_in, 1, init=list(fin)
        ):  # ty: ignore[no-matching-overload, not-iterable]
            j = n_in + fx.Int32(arith.index_cast(T.i32, _to_raw(jj)))
            fin2 = yield step(j, st, None, True)
        o_acc = list(fin2[0:NDT])
        mref = fin2[NDT]
        lsum = _vec(fin2[NDT + 2], 2)
        lsum_total = arith.addf(_to_raw(lsum[0]), _to_raw(lsum[1]))
        if segments > fx.Int32(1):
            # Partial store for split-KV: fp32 m_s, l_s, and raw o_acc (no gate,
            # no v_descale; the reduce kernel combines and applies both).
            num_heads = hk * gqa
            po_tok_bytes = fx.Int64(num_heads * 64 * 4) * fx.Int64(p_segs)
            ml_tok_bytes = fx.Int64(num_heads * 4) * fx.Int64(p_segs)
            po_v = ptr_buf_tensor(
                _to_raw(buf_base_i64(parts_o) + blk_tok * po_tok_bytes),
                fx.Float32,
                unit_elems=4,
                unit_stride=1,
                num_records_bytes=_to_raw(fx.Int64(blk_rows) * po_tok_bytes),
            )
            pm_v = ptr_buf_tensor(
                _to_raw(buf_base_i64(parts_m) + blk_tok * ml_tok_bytes),
                fx.Float32,
                unit_elems=1,
                unit_stride=1,
                num_records_bytes=_to_raw(fx.Int64(blk_rows) * ml_tok_bytes),
            )
            pl_v = ptr_buf_tensor(
                _to_raw(buf_base_i64(parts_l) + blk_tok * ml_tok_bytes),
                fx.Float32,
                unit_elems=1,
                unit_stride=1,
                num_records_bytes=_to_raw(fx.Int64(blk_rows) * ml_tok_bytes),
            )
            ml_idx = (fx.Int32(tok_b) * num_heads + fx.Int32(head)) * p_segs + seg
            pos_s = arith.cmpf(arith.CmpFPredicate.OGT, lsum_total, _f32(0.0))
            if fx.const_expr(exp_free):
                # exp_free keeps mref in e4m3 code units (cpo codes per octave):
                # mref = code_ref - cpo * max_log2, so partial m_s in log2 units
                # is (code_ref - mref) / cpo.
                mval = arith.select(
                    pos_s,
                    arith.divf(
                        arith.subf(_f32(code_ref), _to_raw(fx.Float32(mref))),
                        _f32(cpo),
                    ),
                    _f32(NO_REF),
                )
            else:
                mval = arith.select(
                    pos_s,
                    arith.subf(_f32(P_MAX_LOG2), _to_raw(fx.Float32(mref))),
                    _f32(NO_REF),
                )
            buf_copy_store(pm_v, ml_idx, fx.Float32(mval), fx.Float32)
            buf_copy_store(pl_v, ml_idx, fx.Float32(lsum_total), fx.Float32)
            for dt in range_constexpr(NDT):
                ov = _vec(o_acc[dt], 16)
                for i in range_constexpr(4):
                    segv = ov.shuffle(ov, [4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3])
                    idx = ml_idx * fx.Int32(64) + fx.Int32(32 * dt + 8 * i + 4 * hl)
                    buf_copy_store(po_v, idx, segv, fx.Float32, unit_elems=4)
        else:
            # A fully masked row (l == 0) writes zero instead of 0 * inf = NaN.
            lsum_positive = arith.cmpf(arith.CmpFPredicate.OGT, lsum_total, _f32(0.0))
            safe_lsum = arith.select(lsum_positive, lsum_total, _f32(1.0))
            inv = _to_raw(
                arith.select(lsum_positive, arith.divf(v_descale, safe_lsum), _f32(0.0))
            )

            o_base = buf_base_i64(out)
            o_rs = buffer_ops.create_buffer_resource_from_addr(
                _to_raw(o_base + blk_tok * fx.Int64(o_s0 * 2)),
                num_records_bytes=_to_raw(fx.Int64(blk_rows) * fx.Int64(o_s0 * 2)),
            )
            o_row = tok_b * o_s0 + head * hd + hl * 4
            if fx.const_expr(gate_norm):
                # Output-gate view bounded to this q-block's valid rows; gate_s0 is
                # the runtime row stride (e.g. 4608 for the projected tail slice).
                g_rs = buffer_ops.create_buffer_resource_from_addr(
                    _to_raw(buf_base_i64(gate) + blk_tok * fx.Int64(gate_s0 * 2)),
                    num_records_bytes=_to_raw(
                        fx.Int64(blk_rows) * fx.Int64(gate_s0 * 2)
                    ),
                )
                g_row = tok_b * gate_s0 + head * hd + hl * 4
                # Muse epilogue: head RMSNorm x sigmoid(output_gate) per 64-dim
                # head. Attention output is rounded to bf16 first, then RMSNorm and
                # sigmoid run in fp32 and the result is stored bf16 once. Reduction
                # order: reference lane l holds dims (2l, 2l+1, 32+2l, 32+2l+1);
                # here lane hl holds l = 4*i + 2*hl + jp (i = 0..3, jp = 0..1),
                # with (a0,a1) = dt0 r=4i+2jp, +1 and (b0,b1) = dt1 same r pair, so
                # s_l = ((a0^2+a1^2)+b0^2)+b1^2 is in-lane; XOR8/XOR4 are
                # ((s0+s2)+(s1+s3)); XOR2 is one permlane32_swap with lane ^ 32;
                # XOR1 sums the two jp totals.
                ovs = [
                    _vec(o_acc[dt], 16) * fx.Float32(inv) for dt in range_constexpr(NDT)
                ]
                tot = []
                for jp in range_constexpr(2):
                    s = []
                    for i in range_constexpr(4):
                        r0 = 4 * i + 2 * jp
                        a0 = ovs[0][r0].to(fx.BFloat16).to(fx.Float32)
                        a1 = ovs[0][r0 + 1].to(fx.BFloat16).to(fx.Float32)
                        b0 = ovs[1][r0].to(fx.BFloat16).to(fx.Float32)
                        b1 = ovs[1][r0 + 1].to(fx.BFloat16).to(fx.Float32)
                        s.append(((a0 * a0 + a1 * a1) + b0 * b0) + b1 * b1)
                    tot.append(_pair_sum32((s[0] + s[2]) + (s[1] + s[3])))
                ss = tot[0] + tot[1]
                inv_nrm = fmath.rsqrt(ss * fx.Float32(1.0 / GATE_HEAD_DIM) + gate_eps)
                for dt in range_constexpr(NDT):
                    ov = ovs[dt]
                    xs = [
                        ov[r].to(fx.BFloat16).to(fx.Float32)
                        for r in range_constexpr(16)
                    ]
                    for i in range_constexpr(4):
                        gf = _vec(
                            buffer_ops.buffer_load(
                                g_rs,
                                g_row + 32 * dt + 8 * i,
                                vec_width=4,
                                dtype=T.bf16,
                            ),
                            4,
                            fx.BFloat16,
                        ).to(fx.Float32)
                        res = fx.Vector.from_elements(
                            [
                                (xs[4 * i + j] * inv_nrm)
                                * (
                                    fx.Float32(1.0)
                                    / (
                                        fx.Float32(1.0)
                                        + fmath.exp(fx.Float32(0.0) - gf[j])
                                    )
                                )
                                for j in range_constexpr(4)
                            ],
                            fx.Float32,
                        )
                        buffer_ops.buffer_store(
                            _to_raw(res.to(fx.BFloat16)),
                            o_rs,
                            o_row + 32 * dt + 8 * i,
                        )
            else:
                for dt in range_constexpr(NDT):
                    ov = _vec(o_acc[dt], 16) * fx.Float32(inv)
                    for i in range_constexpr(4):
                        out_seg = ov.shuffle(
                            ov, [4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3]
                        ).to(fx.BFloat16)
                        buffer_ops.buffer_store(
                            _to_raw(out_seg), o_rs, o_row + 32 * dt + 8 * i
                        )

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
        kv_s0: fx.Int32,
        kv_s1: fx.Int32,
        kv_sh: fx.Int32,
        v_s0: fx.Int32,
        v_sh: fx.Int32,
        gate: fx.Tensor,
        gate_s0: fx.Int32,
        gate_eps: fx.Float32,
        q_is_unit: fx.Int32,
        softmax_scale: fx.Float32,
        parts_o: fx.Tensor,
        parts_m: fx.Tensor,
        parts_l: fx.Tensor,
        segments: fx.Int32,
        p_segs: fx.Int32,
        uniform_q8: fx.Int32,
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
            kv_s0,
            kv_s1,
            kv_sh,
            v_s0,
            v_sh,
            gate,
            gate_s0,
            gate_eps,
            q_is_unit,
            softmax_scale,
            parts_o,
            parts_m,
            parts_l,
            segments,
            p_segs,
            uniform_q8,
            value_attrs=attrs,
        ).launch(grid=(fx.Int64(grid), 1, 1), block=(NW * 64, 1, 1), stream=stream)

    # Export-cache binding: the 16-key compile tuple (head_dim, gqa, causal,
    # page_rows, num_kv_heads, window, has_gate). Device only keys the JIT
    # launcher cache; exported entries serve every device. The AOT replay in
    # aiter/aot/flydsl/muse_attention.py fills this cache.
    from aiter.aot.flydsl.aot_launch import bind_aot

    # 16-key launcher tuple:
    # (head_dim, gqa, causal, page_rows, num_kv_heads, window, has_gate).
    bind_aot(
        launch,
        _muse_aot_cache(),
        (hd, gqa, True, page_rows, hk, int(window), bool(gate_norm)),
    )
    return launch


def _norm_descale(d, name, *, optional=False):
    if d is None:
        if optional:
            return None
        raise ValueError(f"{name} is required (one-element float32 tensor)")
    if not isinstance(d, torch.Tensor) or d.dtype != torch.float32 or d.numel() != 1:
        raise ValueError(f"{name} must be a one-element float32 tensor")
    return d.reshape(1) if d.ndim == 0 else d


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
    output_gate=None,
    output_gate_norm_eps=None,
    segments: int = 1,
    partials=None,
    uniform_q8: bool = False,
) -> None:
    """Muse D64 causal extend attention into bf16 ``out`` over a paged FP8 e4m3
    rank-5 shuffled KV cache.

    ``q`` is FP8 e4m3 ``[tokens, heads, 64]`` with GQA 8 (heads = 8 * kv_heads);
    ``q_scale`` is None (unit flag, no tensor allocated) or a one-element
    float32 tensor. ``k_cache`` is ``[blocks, kv_heads, 4, page, 16]`` and
    ``v_cache`` ``[blocks, kv_heads, page/16, 64, 16]`` (page 16 or 64, row-major
    contiguous, K/V outer strides equal); ``k_scale``/``v_scale`` are required
    one-element float32 tensors. ``seq_lens`` counts each request's cached plus
    new tokens; ``window`` > 0 limits each query to its last ``window`` keys.
    P at the running maximum is 2^8 = 256. int32 metadata; ``block_table`` is
    row-contiguous with stride(0)==shape[1] and must cover max_seqlen_k pages
    (the router validates that bound).

    With ``output_gate`` and ``output_gate_norm_eps`` (> 0) the final store is
    head RMSNorm(eps) x sigmoid(output_gate) per 64-dim head (attention output
    rounded to bf16, fp32 math, one bf16 store); ``output_gate`` is bf16
    ``[tokens, heads * 64]`` with unit last-dim stride and a runtime row stride
    (e.g. 4608 for the projected tail slice at column 2560).

    ``segments`` (> 1) writes split-KV fp32 partials (O, m, l) instead of the
    final output and requires ``partials=(O, M, L, max_segments)`` with flat
    float32 tensors sized for ``tokens * heads * max_segments`` (O * 64). The
    reduce kernel merges them. ``partials`` without ``segments > 1`` is rejected.
    ``uniform_q8`` is a host-computed runtime flag (not a compile key)
    for the exact grid of uniform q_len=8 batches: the launch grid is
    ``num_seqs * kv_heads * segments`` and each workgroup maps directly to its
    request instead of searching ``cu_seqlens_q``.
    """
    if not math.isfinite(float(scale)):
        raise ValueError("softmax_scale must be finite")
    if int(window) < 0:
        raise ValueError("window must be non-negative")
    if q.dim() != 3:
        raise ValueError("q must be [tokens, heads, head_size]")
    hd = int(q.shape[2])
    if hd != GATE_HEAD_DIM:
        raise ValueError("Muse fp8_extend requires head_size 64")
    fp8 = torch.float8_e4m3fn
    if q.dtype != fp8 or k_cache.dtype != fp8 or v_cache.dtype != fp8:
        raise ValueError("q/k/v must be float8_e4m3fn")
    if out.dtype != torch.bfloat16:
        raise ValueError("Muse fp8_extend requires bfloat16 output")
    if tuple(out.shape) != tuple(q.shape):
        raise ValueError("out must have the shape of q")
    if (
        q.stride(2) != 1
        or q.stride(1) != hd
        or out.stride(2) != 1
        or out.stride(1) != hd
    ):
        raise ValueError("q/out must have unit last-dim stride and head stride 64")
    heads = int(q.shape[1])
    n = int(q.shape[0])
    if n <= 0 or heads <= 0:
        raise ValueError("q must be non-empty")
    if k_cache.dim() != 5 or v_cache.dim() != 5:
        raise ValueError("Muse fp8_extend requires rank-5 shuffled K/V")
    if k_cache.shape[0] != v_cache.shape[0] or k_cache.shape[0] <= 0:
        raise ValueError("shuffled K/V block counts differ or are empty")
    if k_cache.shape[1] != v_cache.shape[1] or k_cache.shape[1] <= 0:
        raise ValueError("shuffled K/V kv_heads differ or are empty")
    hk = int(k_cache.shape[1])
    page_size = int(k_cache.shape[3])
    if page_size not in (SHUF_X, SHUF_PAGE):
        raise ValueError(f"shuffled page size {page_size} unsupported")
    if tuple(k_cache.shape[1:]) != (hk, hd // SHUF_X, page_size, SHUF_X):
        raise ValueError("shuffled K shape must be [blk, kv, D/16, page, 16]")
    if tuple(v_cache.shape[1:]) != (hk, page_size // SHUF_X, hd, SHUF_X):
        raise ValueError("shuffled V shape must be [blk, kv, page/16, D, 16]")
    for t in (k_cache, v_cache):
        stride = 1
        for dim in reversed(range(5)):
            if t.stride(dim) != stride:
                raise ValueError("shuffled K/V must be row-major contiguous")
            stride *= t.shape[dim]
    if k_cache.stride(0) != v_cache.stride(0) or k_cache.stride(1) != v_cache.stride(1):
        raise ValueError("shuffled K/V outer strides differ")
    kv_s0, kv_s1, kv_sh = k_cache.stride(0), k_cache.stride(1), k_cache.stride(1)
    v_s0, v_sh = v_cache.stride(0), v_cache.stride(1)
    if hk not in (2, 4):
        raise ValueError("Muse fp8_extend supports num_kv_heads 4 (TP4) or 2 (TP8)")
    if heads % hk != 0:
        raise ValueError("query heads must be divisible by kv heads")
    gqa = heads // hk
    if gqa != 8:
        raise ValueError("Muse fp8_extend requires GQA 8")
    for meta, name in ((cu_seqlens_q, "cu_seqlens_q"), (seq_lens, "seq_lens")):
        if meta.dtype != torch.int32 or meta.dim() != 1 or meta.stride(0) != 1:
            raise ValueError(f"{name} must be a 1-D int32 tensor")
    bs = int(seq_lens.numel())
    if bs <= 0 or bs > 0xFFFF or int(cu_seqlens_q.numel()) != bs + 1:
        raise ValueError("cu_seqlens_q must have num_seqs + 1 entries")
    if (
        block_table.dim() != 2
        or block_table.dtype != torch.int32
        or block_table.stride(1) != 1
        or block_table.stride(0) != block_table.shape[1]
        or block_table.shape[0] < bs
        or block_table.shape[1] < 1
    ):
        raise ValueError(
            "block_table must be int32 2-D, row-contiguous with "
            "stride(0)==shape[1], and cover num_seqs"
        )
    gate_norm = output_gate is not None or output_gate_norm_eps is not None
    if gate_norm:
        if output_gate is None or output_gate_norm_eps is None:
            raise ValueError(
                "output_gate and output_gate_norm_eps must be given together"
            )
        if not math.isfinite(float(output_gate_norm_eps)) or not (
            float(output_gate_norm_eps) > 0.0
        ):
            raise ValueError("output_gate_norm_eps must be positive and finite")
        if (
            not isinstance(output_gate, torch.Tensor)
            or output_gate.dtype != torch.bfloat16
            or output_gate.dim() != 2
            or output_gate.stride(1) != 1
            or tuple(output_gate.shape) != (n, heads * hd)
            or int(output_gate.stride(0)) < int(output_gate.shape[1])
        ):
            raise ValueError(
                "output_gate must be bf16 [tokens, heads*64] with unit "
                "last-dim stride and row stride >= row width"
            )
        gate_tensor = output_gate
        gate_s0 = int(output_gate.stride(0))
        gate_eps = float(output_gate_norm_eps)
    else:
        gate_tensor = out
        gate_s0 = 0
        gate_eps = 0.0

    if (
        isinstance(segments, bool)
        or not isinstance(segments, int)
        or segments < 1
        or segments > 8
    ):
        raise ValueError("segments must be an integer in [1, 8]")
    if segments > 1:
        if partials is None or not isinstance(partials, tuple) or len(partials) != 4:
            raise ValueError(
                "partials must be (O, M, L, max_segments) when segments > 1"
            )
        parts_o, parts_m, parts_l, p_segs = partials
        if (
            isinstance(p_segs, bool)
            or not isinstance(p_segs, int)
            or p_segs < segments
            or p_segs > 8
        ):
            raise ValueError(
                "partials max_segments must be an integer in [segments, 8]"
            )
        for t, name in (
            (parts_o, "partials O"),
            (parts_m, "partials M"),
            (parts_l, "partials L"),
        ):
            if (
                not isinstance(t, torch.Tensor)
                or t.dtype != torch.float32
                or t.dim() != 1
                or t.device != q.device
            ):
                raise ValueError(f"{name} must be a flat float32 tensor on q's device")
        need_o = n * heads * p_segs * 64
        need_ml = n * heads * p_segs
        if (
            parts_o.numel() < need_o
            or parts_m.numel() < need_ml
            or parts_l.numel() < need_ml
        ):
            raise ValueError(
                "partials tensors are too small for tokens * heads * max_segments"
            )
    else:
        if partials is not None:
            raise ValueError("partials requires segments > 1")
        parts_o = parts_m = parts_l = None
        p_segs = 1
    q_scale = _norm_descale(q_scale, "q_descale", optional=True)
    k_scale = _norm_descale(k_scale, "k_descale")
    v_scale = _norm_descale(v_scale, "v_descale")
    if segments == 1:
        parts_o = parts_m = parts_l = k_scale
    for t in (
        q,
        k_cache,
        v_cache,
        out,
        cu_seqlens_q,
        seq_lens,
        block_table,
        k_scale,
        v_scale,
        gate_tensor,
    ):
        if t.device != q.device:
            raise ValueError("all tensors must be on the same device as q")
    if q_scale is not None and q_scale.device != q.device:
        raise ValueError("all tensors must be on the same device as q")
    q_is_unit = 1 if q_scale is None else 0
    qd_arg = q_scale if q_scale is not None else k_scale

    bq = NW * 32 // gqa
    nqb = n // bq + bs
    uniform_q8_flag = 1 if uniform_q8 else 0
    grid_batch = bs if uniform_q8_flag else nqb
    dev_idx = q.device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    stream = current_raw_stream(dev_idx)
    _run_compiled(
        _launcher(
            hk,
            page_size,
            int(window),
            gqa,
            hd,
            bool(gate_norm),
            dev_idx,
        ),
        q.view(torch.uint8),
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        out,
        cu_seqlens_q,
        seq_lens,
        block_table,
        qd_arg,
        k_scale,
        v_scale,
        int(bs),
        int(nqb),
        int(block_table.stride(0)),
        int(q.stride(0)) * q.element_size(),
        int(out.stride(0)),
        int(kv_s0),
        int(kv_s1),
        int(kv_sh),
        int(v_s0),
        int(v_sh),
        gate_tensor,
        int(gate_s0),
        float(gate_eps),
        int(q_is_unit),
        float(scale),
        parts_o,
        parts_m,
        parts_l,
        int(segments),
        int(p_segs),
        int(uniform_q8_flag),
        int(grid_batch * hk * segments),
        fx.Stream(stream),
    )
