# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Balanced full-verify (q_len=8, split-KV) variant derived from
# aiter/ops/flydsl/kernels/fp8_extend_muse.py (Apache-2.0, adapted from
# vllm-project/vllm#69191 / sgl-project/sglang#49704) for the Muse TEP4
# D64 shuffled-cache path. Partial outputs are combined by the reduce kernel
# in this module; this is the muse_balanced_verify cache.
"""Muse D64 balanced full-verify fp8 attention (device plan + split main +
fused gate reduce) on gfx950 in FlyDSL."""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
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
    ptr_arg,
    ptr_buf_tensor,
)

PLANE = 64  # head dims per K / V plane (one 32x32x64 QK MFMA)
NW = 2  # waves per workgroup (q_len=8: BQ=8 tokens, no padding rows)
TILE = 64  # keys per tile (one 64-key shuffled V slot; matches R tile=64)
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


_BALANCED_AOT_CACHE = None


def _balanced_aot_cache():
    global _BALANCED_AOT_CACHE
    if _BALANCED_AOT_CACHE is None:
        from aiter.aot.flydsl.aot_cache import FlyDSLAotCache

        _BALANCED_AOT_CACHE = FlyDSLAotCache("muse_balanced_verify")
    return _BALANCED_AOT_CACHE


@functools.lru_cache(maxsize=64)
def _launcher_main(hk, page_rows, device):
    """Balanced main kernel launcher for (hkv, page_rows) on one device.

    Compile-time key: (page rows 16/64, hkv 4/2). Runtime scalars: plan slots,
    softmax_scale, strides, q_is_unit, sequence metadata, descales.
    """
    hd = GATE_HEAD_DIM
    gqa = 8
    window = 0
    gate_norm = False  # noqa: F841
    shuffled = True
    exp_free = True  # exp-free softmax formulation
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
    waves_per_eu = 2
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

    @flyc.kernel(name="muse_balanced_main", known_block_size=(NW * 64, 1, 1))
    def kernel(
        q: fx.Tensor,
        k: fx.Tensor,
        v: fx.Tensor,
        cuq: fx.Tensor,
        seqlens: fx.Tensor,
        table: fx.Tensor,
        qd: fx.Tensor,
        kd: fx.Tensor,
        vd: fx.Tensor,
        plan: fx.Tensor,
        seq_info: fx.Tensor,
        p_o: fx.Tensor,
        p_m: fx.Tensor,
        p_l: fx.Tensor,
        num_seqs: fx.Int32,
        inline_plan: fx.Int32,
        bt_s0: fx.Int32,
        q_s0: fx.Int32,
        kv_s0: fx.Int32,
        kv_s1: fx.Int32,
        kv_sh: fx.Int32,
        v_s0: fx.Int32,
        v_sh: fx.Int32,
        q_is_unit: fx.Int32,
        softmax_scale: fx.Float32,
    ):
        slot = fx.block_idx.x
        h = fx.block_idx.y
        tid = fx.thread_idx.x
        wave = _uniform(tid // 64)
        lane = tid % 64
        col = lane % 32
        hl = lane // 32
        cu_r = buffer_ops.create_buffer_resource(cuq, max_size=True)
        sl_r = buffer_ops.create_buffer_resource(seqlens, max_size=True)
        bt_r = buffer_ops.create_buffer_resource(table, max_size=True)
        plan_r = buffer_ops.create_buffer_resource(plan, max_size=True)
        sc_r = [
            buffer_ops.create_buffer_resource(x, max_size=True) for x in (qd, kd, vd)
        ]

        def sload(r, i):
            return fx.Int32(
                buffer_ops.buffer_load(r, i, vec_width=1, dtype=T.i32, is_scalar=True)
            )

        plan_base = slot * 4
        seq_p = fx.Int32(0)
        t0_p = fx.Int32(0)
        t1_p = fx.Int32(0)
        slot_valid_i = fx.Int32(0)
        if inline_plan == fx.Int32(0):
            seq_p = sload(plan_r, plan_base)
            t0_p = sload(plan_r, plan_base + 1)
            t1_p = sload(plan_r, plan_base + 2)
            slot_valid_i = sload(plan_r, plan_base + 3)
        else:
            # Small-B long-context inline plan: compute total tiles/live/seg
            # per workgroup and select this slot's (seq, t0, t1, valid).
            init_tot = [_to_raw(fx.Int32(0)), _to_raw(fx.Int32(0))]
            for si, st in range(0, num_seqs, 1, init=init_tot):
                s_idx = fx.Int32(si)
                sl = sload(sl_r, s_idx)
                ti = (sl + fx.Int32(TILE - 1)) // TILE
                is_live = (ti > fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
                new_tot = arith.addi(_to_raw(fx.Int32(st[0])), _to_raw(ti))
                new_live = arith.addi(_to_raw(fx.Int32(st[1])), _to_raw(is_live))
                fin_tot = yield [new_tot, new_live]
            total_tiles = fx.Int32(fin_tot[0])
            live = fx.Int32(fin_tot[1])
            prog = (live <= fx.Int32(1)).select(
                fx.Int32(512),
                (live <= fx.Int32(5)).select(fx.Int32(1024), fx.Int32(896)),
            )
            seg = fx.max(
                (total_tiles * fx.Int32(hk) + prog - fx.Int32(1)) // prog,
                fx.Int32(BALANCED_MIN_TILES),
            )
            init_map = [
                _to_raw(fx.Int32(0)),
                _to_raw(fx.Int32(0)),
                _to_raw(fx.Int32(0)),
                _to_raw(fx.Int32(0)),
                _to_raw(fx.Int32(0)),
            ]
            for si, st in range(0, num_seqs, 1, init=init_map):
                s_idx = fx.Int32(si)
                sl = sload(sl_r, s_idx)
                ti = (sl + fx.Int32(TILE - 1)) // TILE
                sli = (ti > fx.Int32(0)).select(
                    (ti + seg - fx.Int32(1)) // seg, fx.Int32(0)
                )
                prefix = fx.Int32(st[0])
                seq_s = fx.Int32(st[1])
                t0_s = fx.Int32(st[2])
                t1_s = fx.Int32(st[3])
                valid_s = fx.Int32(st[4])
                take = (
                    (valid_s == fx.Int32(0)) & (slot >= prefix) & (slot < prefix + sli)
                )
                part = slot - prefix
                end_t = fx.min(part * seg + seg, ti)
                new_prefix = prefix + sli
                new_seq = take.select(s_idx, seq_s)
                new_t0 = take.select(part * seg, t0_s)
                new_t1 = take.select(end_t, t1_s)
                new_valid = take.select(fx.Int32(1), valid_s)
                fin_map = yield [
                    _to_raw(new_prefix),
                    _to_raw(new_seq),
                    _to_raw(new_t0),
                    _to_raw(new_t1),
                    _to_raw(new_valid),
                ]
            seq_p = fx.Int32(fin_map[1])
            t0_p = fx.Int32(fin_map[2])
            t1_p = fx.Int32(fin_map[3])
            slot_valid_i = fx.Int32(fin_map[4])
            if (slot == fx.Int32(0)) & (h == fx.Int32(0)) & (tid == fx.Int32(0)):
                si_v = ptr_buf_tensor(buf_base_i64(seq_info))
                init_acc = [_to_raw(fx.Int32(0))]
                for si, st in range(0, num_seqs, 1, init=init_acc):
                    s_idx = fx.Int32(si)
                    sl = sload(sl_r, s_idx)
                    ti = (sl + fx.Int32(TILE - 1)) // TILE
                    sli = (ti > fx.Int32(0)).select(
                        (ti + seg - fx.Int32(1)) // seg, fx.Int32(0)
                    )
                    prefix = fx.Int32(st[0])
                    si_v[s_idx * 2] = prefix
                    si_v[s_idx * 2 + 1] = sli
                    new_prefix = prefix + sli
                    fin_acc = yield [_to_raw(new_prefix)]  # noqa: F841
        slot_valid = slot_valid_i != fx.Int32(0)
        if slot_valid:
            seq = slot_valid.select(seq_p, fx.Int32(0))
            q_start = sload(cu_r, seq)
            q_len = sload(cu_r, seq + 1) - q_start
            local = fx.Int32(0)
            seq_len = sload(sl_r, seq)
            ctx = seq_len - q_len
            raw_scales = [arith.bitcast(T.f32, _to_raw(sload(r, 0))) for r in sc_r]
            # q_descale=None is a runtime unit flag (qd points at k_descale as a
            # valid placeholder); k/v descales are required f32[1] tensors. No
            # unit tensor is allocated on the host.
            q_unit = arith.cmpi(arith.CmpIPredicate.ne, _to_raw(q_is_unit), _i32c(0))
            q_scale = arith.select(q_unit, _f32(1.0), raw_scales[0])
            k_descale = raw_scales[1]
            v_descale = raw_scales[2]  # noqa: F841

            t0 = slot_valid.select(t0_p, fx.Int32(0))
            n_tiles = slot_valid.select(t1_p, fx.Int32(0))
            # Tiles below `interior` are fully visible to every query in this
            # 8-token block (unmasked static-stage fast path); only the causal tail
            # is masked. Window is full in balanced verify.
            interior = (ctx + local * BQ + 1) // TILE
            last_page = (seq_len - 1) // PAGE
            last_page = (last_page > 0).select(last_page, fx.Int32(0))
            lo_full = fx.Int32(0)
            valid = slot_valid  # noqa: F841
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
                arith.bitcast(
                    T.f32, arith.shli(arith.subi(_i32c(127), e_q), _i32c(23))
                ),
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
                blocks_per_tile = TILE // PAGE
                for n in range_constexpr(nid):
                    pi = tile * blocks_per_tile + wave * 2 + n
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
                    # V [blk, kv, page/16, D, 16], x = 16. A TILE-key tile spans
                    # TILE//PAGE 16-token blocks, two per wave.
                    pi0 = tile * (TILE // PAGE) + wave * 2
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
                                valid = valid & (tok_global >= lo_key)  # noqa: F821
                            k_off = (fx.Int32(4 * pl) + c_loc) * SHUF_K_CHUNK + (
                                blk_in_page * 16 + tn
                            ) * SHUF_X
                            k_off = valid.select(k_off, fx.Int32(0x7FFFFFF0))
                            rs = buffer_ops.create_buffer_resource_from_addr(
                                _to_raw(k_page),
                                num_records_bytes=_to_raw(fx.Int64(SHUF_PAGE_BYTES)),
                            )
                            dst = wave_lds + (
                                stage_off + pl * (TILE * PLANE) + n * 1024
                            )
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
                                v_off = (pi0 + n >= lo_page).select(  # noqa: F821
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
                    pi = tile * (TILE // PAGE) + wave * 2
                    pc = (pi < last_page).select(pi, last_page)
                    o0 = fx.Int64(_uniform(ids[0])) * fx.Int64(kv_s0) + fx.Int64(
                        (pc % ppb) * (PAGE * kv_s1)
                    )
                    sub_off = [o0, o0 + fx.Int64(PAGE * kv_s1)]
                for n in range_constexpr(2):
                    nv = seq_len - (tile * (TILE // PAGE) + wave * 2 + n) * PAGE
                    if fx.const_expr(window):
                        # blocks wholly before the window are never read: they may be
                        # unmapped or reused
                        nv = (
                            tile * (TILE // PAGE) + wave * 2 + n
                            >= lo_page  # noqa: F821
                        ).select(nv, fx.Int32(0))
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
                    + fx.Int32(
                        arith.xori(_to_raw(fx.Int32(2) * hl + u), _to_raw(swz_k))
                    )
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
                                        cnt_s = lo_key - tok_abs  # noqa: F821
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
            # Store partials for the 64 query rows of q_len <= 8: NW=2 waves cover
            # all 8 query tokens (no padding waves).
            row = wave * 32 + col
            base_row = (slot * hk + h) * 64 + row
            m_v = ptr_buf_tensor(
                buf_base_i64(p_m), fx.Float32, unit_elems=1, unit_stride=1
            )
            l_v = ptr_buf_tensor(
                buf_base_i64(p_l), fx.Float32, unit_elems=1, unit_stride=1
            )
            pos = arith.cmpf(arith.CmpFPredicate.OGT, lsum_total, _f32(0.0))
            mval_raw = arith.subf(_f32(P_MAX_LOG2), _to_raw(fx.Float32(mref)))
            if fx.const_expr(exp_free):
                # exp-free keeps mref in e4m3 code units (cpo codes per octave);
                # partial m is consumed in log2 units by the reducer.
                mval_raw = arith.mulf(mval_raw, _f32(1.0 / cpo))
            mval = arith.select(pos, mval_raw, _f32(NO_REF))
            buf_copy_store(m_v, base_row, fx.Float32(_to_raw(mval)), fx.Float32)
            buf_copy_store(l_v, base_row, fx.Float32(_to_raw(lsum_total)), fx.Float32)
            o_v = ptr_buf_tensor(
                buf_base_i64(p_o), fx.Float32, unit_elems=4, unit_stride=1
            )
            for dt in range_constexpr(NDT):
                ov = _vec(o_acc[dt], 16)
                for i in range_constexpr(4):
                    seg = ov.shuffle(ov, [4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3])
                    idx = base_row * 64 + 32 * dt + 8 * i + 4 * hl
                    buf_copy_store(o_v, idx, seg, fx.Float32, unit_elems=4)

    @flyc.jit
    def launch(
        q: fx.Tensor,
        k: fx.Tensor,
        v: fx.Tensor,
        cuq: fx.Tensor,
        seqlens: fx.Tensor,
        table: fx.Tensor,
        qd: fx.Tensor,
        kd: fx.Tensor,
        vd: fx.Tensor,
        plan: fx.Tensor,
        seq_info: fx.Tensor,
        p_o: fx.Tensor,
        p_m: fx.Tensor,
        p_l: fx.Tensor,
        num_seqs: fx.Int32,
        inline_plan: fx.Int32,
        bt_s0: fx.Int32,
        q_s0: fx.Int32,
        kv_s0: fx.Int32,
        kv_s1: fx.Int32,
        kv_sh: fx.Int32,
        v_s0: fx.Int32,
        v_sh: fx.Int32,
        q_is_unit: fx.Int32,
        softmax_scale: fx.Float32,
        grid_x: fx.Int32,
        grid_y: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            q,
            k,
            v,
            cuq,
            seqlens,
            table,
            qd,
            kd,
            vd,
            plan,
            seq_info,
            p_o,
            p_m,
            p_l,
            num_seqs,
            inline_plan,
            bt_s0,
            q_s0,
            kv_s0,
            kv_s1,
            kv_sh,
            v_s0,
            v_sh,
            q_is_unit,
            softmax_scale,
            value_attrs=attrs,
        ).launch(
            grid=(fx.Int64(grid_x), fx.Int64(grid_y), 1),
            block=(NW * 64, 1, 1),
            stream=stream,
        )

    from aiter.aot.flydsl.aot_launch import bind_aot

    bind_aot(launch, _balanced_aot_cache(), ("main", page_rows, hk))
    return launch


BALANCED_PLAN_THREADS = 128
BALANCED_MAX_SEQS = 128
BALANCED_MIN_TILES = 8


@functools.lru_cache(maxsize=1)
def _launcher_plan():
    from aiter.aot.flydsl.aot_launch import bind_aot

    threads = BALANCED_PLAN_THREADS
    scan_slots = fx.coop.BlockScan[fx.Int32, threads]
    red_live = fx.coop.BlockReduce[fx.Int32, threads]
    red_tiles = fx.coop.BlockReduce[fx.Int32, threads]

    @fx.struct
    class PlanShared:
        ends: fx.Array[fx.Int32, BALANCED_MAX_SEQS, 16]
        tiles: fx.Array[fx.Int32, BALANCED_MAX_SEQS, 16]

    @flyc.kernel(name="muse_balanced_plan", known_block_size=[threads, 1, 1])
    def plan_kernel(
        seqlens_ptr: fx.Pointer,
        work_ptr: fx.Pointer,
        reduce_ptr: fx.Pointer,
        batch: fx.Int32,
        slots_cap: fx.Int32,
        hkv: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        lengths = ptr_buf_tensor(seqlens_ptr)
        work = ptr_buf_tensor(work_ptr)
        reduce_info = ptr_buf_tensor(reduce_ptr)
        smem = fx.SharedAllocator()
        slot_scan_st = smem.allocate(scan_slots.SharedStorage).peek()
        live_red_st = smem.allocate(red_live.SharedStorage).peek()
        tile_red_st = smem.allocate(red_tiles.SharedStorage).peek()
        shared = smem.allocate(PlanShared).peek()
        ends = shared.ends
        tiles_of = shared.tiles

        tiles_i = fx.Int32(0)
        live_i = fx.Int32(0)
        if tid < batch:
            slen = fx.Int32(lengths[tid])
            tiles_i = (slen + TILE - 1) // TILE
            live_i = (tiles_i > 0).select(fx.Int32(1), fx.Int32(0))
        live = red_live(live_i, fx.ReductionOp.ADD, storage=live_red_st)
        total_tiles = red_tiles(tiles_i, fx.ReductionOp.ADD, storage=tile_red_st)
        prog = (live <= fx.Int32(1)).select(
            fx.Int32(512),
            (live <= fx.Int32(5)).select(fx.Int32(1024), fx.Int32(896)),
        )
        seg = fx.max(
            (total_tiles * hkv + prog - 1) // prog, fx.Int32(BALANCED_MIN_TILES)
        )
        slots_i = (tiles_i > 0).select((tiles_i + seg - 1) // seg, fx.Int32(0))
        row_start, total_slots = scan_slots.exclusive_with_aggregate(
            slots_i, fx.ReductionOp.ADD, storage=slot_scan_st
        )
        if tid < batch:
            reduce_info[tid * 2] = row_start
            reduce_info[tid * 2 + 1] = slots_i
            ends[tid] = row_start + slots_i
            tiles_of[tid] = tiles_i
        fx.gpu.barrier()

        lookup_bits = (BALANCED_MAX_SEQS - 1).bit_length()
        for slot in range(tid, slots_cap, threads):
            if slot < total_slots:
                seq = fx.Int32(-1)
                for bit in fx.range_constexpr(lookup_bits - 1, -1, -1):
                    cand = seq + (1 << bit)
                    if cand < batch:  # noqa: SIM102
                        if ends[cand] <= slot:
                            seq = cand
                seq = seq + 1
                start = (seq == 0).select(fx.Int32(0), ends[seq - 1])
                part = slot - start
                nt = tiles_of[seq]
                t0 = part * seg
                t1 = fx.min(t0 + seg, nt)
                work[slot * 4] = seq
                work[slot * 4 + 1] = t0
                work[slot * 4 + 2] = t1
                work[slot * 4 + 3] = fx.Int32(1)
            else:
                for field in fx.range_constexpr(4):
                    work[slot * 4 + field] = fx.Int32(0)

    @flyc.jit
    def launch(
        seqlens_ptr: fx.Pointer,
        work_ptr: fx.Pointer,
        reduce_ptr: fx.Pointer,
        batch: fx.Int32,
        slots_cap: fx.Int32,
        hkv: fx.Int32,
        stream: fx.Stream,
    ):
        plan_kernel(seqlens_ptr, work_ptr, reduce_ptr, batch, slots_cap, hkv).launch(
            grid=(1, 1, 1), block=(threads, 1, 1), stream=stream
        )

    bind_aot(launch, _balanced_aot_cache(), ("plan",))
    return launch


def _r_warp_max(v):
    x = fx.Float32(v)
    for off in (32, 16, 8, 4, 2, 1):
        x = fx.Float32(
            arith.maximumf(_to_raw(x), _to_raw(fx.gpu.shuffle_xor(x, off, 64)))
        )
    return x


def _r_warp_sum(v):
    x = fx.Float32(v)
    for off in (32, 16, 8, 4, 2, 1):
        x = fx.Float32(arith.addf(_to_raw(x), _to_raw(fx.gpu.shuffle_xor(x, off, 64))))
    return x


def _r_bcast0(v):
    raw = arith.bitcast(T.i32, _to_raw(fx.Float32(v)))
    return fx.Float32(arith.bitcast(T.f32, _rocdl.readlane(T.i32, raw, _i32c(0))))


def _r_loop_result(fin, n):
    return fin[n] if isinstance(fin, (list, tuple)) else fin


@functools.lru_cache(maxsize=8)
def _launcher_reduce(hkv, has_gate):
    from aiter.aot.flydsl.aot_launch import bind_aot

    UNROLL = 16
    CHUNK = 64
    MAX_WAVES = 4

    @fx.struct
    class ReduceLds:
        o: fx.Array[fx.Float32, MAX_WAVES * 64, 16]
        ml: fx.Array[fx.Float32, MAX_WAVES * 2, 16]

    @flyc.kernel(name="muse_balanced_reduce")
    def reduce_kernel(
        seq_info: fx.Tensor,
        p_o: fx.Tensor,
        p_m: fx.Tensor,
        p_l: fx.Tensor,
        vd: fx.Tensor,
        out: fx.Tensor,
        gate: fx.Tensor,
        out_s0: fx.Int32,
        gate_s0: fx.Int32,
        gate_eps: fx.Float32,
    ):
        tok = fx.block_idx.x
        head = fx.block_idx.y
        tid = fx.Int32(fx.thread_idx.x)
        wave = tid // 64
        d = tid - wave * 64
        nw = fx.Int32(fx.block_dim.x // 64)
        si_r = buffer_ops.create_buffer_resource(seq_info, max_size=True)
        vd_r = buffer_ops.create_buffer_resource(vd, max_size=True)

        def i32load(r, i):
            return fx.Int32(
                buffer_ops.buffer_load(r, i, vec_width=1, dtype=T.i32, is_scalar=True)
            )

        seq = tok // 8
        local_tok = tok - seq * 8
        g = head % 8
        kv_head = head // 8
        row = local_tok * 8 + g
        slot_start = i32load(si_r, seq * 2)
        slot_count = i32load(si_r, seq * 2 + 1)
        pm = ptr_buf_tensor(buf_base_i64(p_m), fx.Float32)
        pl = ptr_buf_tensor(buf_base_i64(p_l), fx.Float32)
        po = ptr_buf_tensor(buf_base_i64(p_o), fx.Float32)
        neg_inf = _f32(NO_REF)
        zero = _f32(0.0)
        one = _f32(1.0)
        v_descale_early = i32load(vd_r, 0)
        g_val_early = None
        if fx.const_expr(has_gate):
            gv_early = ptr_buf_tensor(buf_base_i64(gate), fx.BFloat16)
            g_val_early = fx.Float32(gv_early[tok * gate_s0 + head * 64 + d])
        w_begin = (slot_count * wave) // nw
        w_end = (slot_count * (wave + 1)) // nw
        w_count = w_end - w_begin
        max_rel = fx.max(slot_count - fx.Int32(1), fx.Int32(0))
        w_o = _to_raw(zero)
        w_g = _to_raw(neg_inf)
        w_den = _to_raw(zero)
        if w_count <= fx.Int32(CHUNK):
            if w_count > fx.Int32(0):
                rel = fx.min(w_begin + d, max_rel)
                slot = slot_start + rel
                base = (slot * hkv + kv_head) * 64 + row
                m_raw = _to_raw(pm[base])
                l_raw = _to_raw(pl[base])
                live_i1 = _to_raw((w_begin + d) < w_end)
                l_eff = arith.select(live_i1, l_raw, zero)
                m_eff = arith.select(live_i1, m_raw, neg_inf)
                pos = arith.cmpf(arith.CmpFPredicate.OGT, l_eff, zero)
                m_eff = arith.select(pos, m_eff, neg_inf)
                w_g_val = _r_warp_max(m_eff)
                w_raw = arith.select(
                    pos,
                    _to_raw(fx.rocdl.exp2(T.f32, arith.subf(m_eff, _to_raw(w_g_val)))),
                    zero,
                )
                coef = fx.Float32(w_raw)
                mass = arith.mulf(w_raw, l_eff)
                w_den_val = _r_bcast0(_r_warp_sum(mass))
                chunk_len = w_count
                max_j = fx.max(chunk_len - fx.Int32(1), fx.Int32(0))
                iters = (chunk_len + fx.Int32(UNROLL - 1)) // fx.Int32(UNROLL)
                fin_fast = None
                for jj, st2 in range(0, iters, 1, init=[_to_raw(zero)]):
                    j0 = fx.Int32(jj) * fx.Int32(UNROLL)
                    os = []
                    ws = []
                    for u in range_constexpr(UNROLL):
                        j = j0 + fx.Int32(u)
                        jc = fx.min(j, max_j)
                        cb = fx.Float32(fx.gpu.shuffle_idx(coef, jc, 64))
                        valid_j = _to_raw(j < chunk_len)
                        cb = arith.select(valid_j, _to_raw(cb), zero)
                        slot_j = slot_start + w_begin + jc
                        po_idx = ((slot_j * hkv + kv_head) * 64 + row) * 64 + d
                        os.append(_to_raw(po[po_idx]))
                        ws.append(cb)
                    acc_c = _to_raw(fx.Float32(st2[0]))
                    for u in range_constexpr(UNROLL):
                        acc_c = arith.addf(acc_c, arith.mulf(ws[u], os[u]))
                    fin_fast = yield [acc_c]
                w_o = _r_loop_result(fin_fast, 0)
                w_g = _to_raw(fx.Float32(w_g_val))
                w_den = _to_raw(fx.Float32(w_den_val))
        else:
            nchunks = (w_count + fx.Int32(CHUNK - 1)) // fx.Int32(CHUNK)
            init = [_to_raw(zero), _to_raw(neg_inf), _to_raw(zero)]
            for ci, st in range(0, nchunks, 1, init=init):
                cbase = w_begin + fx.Int32(ci) * fx.Int32(CHUNK)
                rel = fx.min(cbase + d, max_rel)
                slot = slot_start + rel
                base = (slot * hkv + kv_head) * 64 + row
                m_raw = _to_raw(pm[base])
                l_raw = _to_raw(pl[base])
                live_i1 = _to_raw((cbase + d) < w_end)
                l_eff = arith.select(live_i1, l_raw, zero)
                m_eff = arith.select(live_i1, m_raw, neg_inf)
                pos = arith.cmpf(arith.CmpFPredicate.OGT, l_eff, zero)
                m_eff = arith.select(pos, m_eff, neg_inf)
                c_max = _r_warp_max(m_eff)
                old_g = fx.Float32(st[1])
                new_g = fx.Float32(arith.maximumf(_to_raw(old_g), _to_raw(c_max)))
                old_fin = arith.cmpf(
                    arith.CmpFPredicate.OGT, _to_raw(old_g), _f32(-1.0e29)
                )
                alpha = arith.select(
                    old_fin,
                    _to_raw(
                        fx.rocdl.exp2(T.f32, arith.subf(_to_raw(old_g), _to_raw(new_g)))
                    ),
                    zero,
                )
                w_raw = arith.select(
                    pos,
                    _to_raw(fx.rocdl.exp2(T.f32, arith.subf(m_eff, _to_raw(new_g)))),
                    zero,
                )
                coef = fx.Float32(w_raw)
                mass = arith.mulf(w_raw, l_eff)
                c_den = _r_bcast0(_r_warp_sum(mass))
                chunk_len = fx.min(fx.Int32(CHUNK), w_end - cbase)
                max_j = fx.max(chunk_len - fx.Int32(1), fx.Int32(0))
                iters = (chunk_len + fx.Int32(UNROLL - 1)) // fx.Int32(UNROLL)
                for jj, st2 in range(0, iters, 1, init=[_to_raw(zero)]):
                    j0 = fx.Int32(jj) * fx.Int32(UNROLL)
                    os = []
                    ws = []
                    for u in range_constexpr(UNROLL):
                        j = j0 + fx.Int32(u)
                        jc = fx.min(j, max_j)
                        cb = fx.Float32(fx.gpu.shuffle_idx(coef, jc, 64))
                        valid_j = _to_raw(j < chunk_len)
                        cb = arith.select(valid_j, _to_raw(cb), zero)
                        slot_j = slot_start + cbase + jc
                        po_idx = ((slot_j * hkv + kv_head) * 64 + row) * 64 + d
                        os.append(_to_raw(po[po_idx]))
                        ws.append(cb)
                    acc_c = _to_raw(fx.Float32(st2[0]))
                    for u in range_constexpr(UNROLL):
                        acc_c = arith.addf(acc_c, arith.mulf(ws[u], os[u]))
                    fin2 = yield [acc_c]
                chunk_o = _r_loop_result(fin2, 0)
                new_o = arith.addf(
                    arith.mulf(alpha, _to_raw(fx.Float32(st[0]))), chunk_o
                )
                new_den = arith.addf(
                    arith.mulf(alpha, _to_raw(fx.Float32(st[2]))), _to_raw(c_den)
                )
                fin = yield [new_o, _to_raw(new_g), new_den]
            w_o = _to_raw(fx.Float32(_r_loop_result(fin, 0)))
            w_g = _to_raw(fx.Float32(_r_loop_result(fin, 1)))
            w_den = _to_raw(fx.Float32(_r_loop_result(fin, 2)))
        lds = fx.SharedAllocator().allocate(ReduceLds).peek()
        lds.o[wave * 64 + d] = fx.Float32(w_o)
        if d == 0:
            lds.ml[wave * 2] = fx.Float32(w_g)
            lds.ml[wave * 2 + 1] = fx.Float32(w_den)
        fx.gpu.barrier()
        if wave == 0:
            g_init = _to_raw(neg_inf)
            fin_g = None
            for w, stg in range(0, nw, 1, init=[g_init]):
                mw = _to_raw(fx.Float32(lds.ml[fx.Int32(w) * 2]))
                fin_g = yield [arith.maximumf(_to_raw(fx.Float32(stg[0])), mw)]
            g_all = fx.Float32(_r_loop_result(fin_g, 0))
            fin_m = None
            for w, stm in range(0, nw, 1, init=[_to_raw(zero), _to_raw(zero)]):
                mw = fx.Float32(lds.ml[fx.Int32(w) * 2])
                denw = fx.Float32(lds.ml[fx.Int32(w) * 2 + 1])
                ow = _to_raw(lds.o[fx.Int32(w) * 64 + d])
                finw = arith.cmpf(arith.CmpFPredicate.OGT, _to_raw(mw), _f32(-1.0e29))
                aw = arith.select(
                    finw,
                    _to_raw(
                        fx.rocdl.exp2(T.f32, arith.subf(_to_raw(mw), _to_raw(g_all)))
                    ),
                    zero,
                )
                new_o = arith.addf(_to_raw(fx.Float32(stm[0])), arith.mulf(aw, ow))
                new_d = arith.addf(
                    _to_raw(fx.Float32(stm[1])), arith.mulf(aw, _to_raw(denw))
                )
                fin_m = yield [new_o, new_d]
            acc_o_raw = _r_loop_result(fin_m, 0)
            den_raw = _r_loop_result(fin_m, 1)
            den_f = fx.Float32(den_raw)
            valid_den = arith.cmpf(arith.CmpFPredicate.OGT, _to_raw(den_f), zero)
            safe_den = arith.select(valid_den, _to_raw(den_f), one)
            inv_den = arith.divf(one, safe_den)
            v_descale = arith.bitcast(T.f32, _to_raw(v_descale_early))
            val = arith.select(
                valid_den, arith.mulf(v_descale, arith.mulf(acc_o_raw, inv_den)), zero
            )
            out_pos = tok * out_s0 + head * 64 + d
            ov = ptr_buf_tensor(buf_base_i64(out), fx.BFloat16)
            if fx.const_expr(not has_gate):
                buf_copy_store(
                    ov,
                    out_pos,
                    fx.Float32(val).to(fx.BFloat16),
                    fx.BFloat16,
                )
            else:
                x = fx.Float32(val).to(fx.BFloat16).to(fx.Float32)
                sq = x * x
                t = sq + fx.gpu.shuffle_xor(sq, 1, 64)
                b0 = fx.gpu.shuffle_xor(sq, 32, 64)
                b1 = fx.gpu.shuffle_xor(sq, 33, 64)
                ss = (t + b0) + b1
                ss = ss + fx.gpu.shuffle_xor(ss, 16, 64)
                ss = ss + fx.gpu.shuffle_xor(ss, 8, 64)
                ss = ss + fx.gpu.shuffle_xor(ss, 4, 64)
                ss = ss + fx.gpu.shuffle_xor(ss, 2, 64)
                ss_i = arith.bitcast(T.i32, _to_raw(ss))
                ss0 = fx.Float32(
                    arith.bitcast(T.f32, _rocdl.readlane(T.i32, ss_i, _i32c(0)))
                )
                inv_nrm = fmath.rsqrt(ss0 * fx.Float32(1.0 / GATE_HEAD_DIM) + gate_eps)
                g_val = fx.Float32(g_val_early)
                sig = fx.Float32(1.0) / (
                    fx.Float32(1.0) + fmath.exp(fx.Float32(0.0) - g_val)
                )
                res = (x * inv_nrm) * sig
                buf_copy_store(ov, out_pos, res.to(fx.BFloat16), fx.BFloat16)

    @flyc.jit
    def launch(
        seq_info: fx.Tensor,
        p_o: fx.Tensor,
        p_m: fx.Tensor,
        p_l: fx.Tensor,
        vd: fx.Tensor,
        out: fx.Tensor,
        gate: fx.Tensor,
        out_s0: fx.Int32,
        gate_s0: fx.Int32,
        gate_eps: fx.Float32,
        grid_x: fx.Int32,
        grid_y: fx.Int32,
        block_x: fx.Int32,
        stream: fx.Stream,
    ):
        reduce_kernel(
            seq_info,
            p_o,
            p_m,
            p_l,
            vd,
            out,
            gate,
            out_s0,
            gate_s0,
            gate_eps,
        ).launch(
            grid=(fx.Int64(grid_x), fx.Int64(grid_y), 1),
            block=(block_x, 1, 1),
            stream=stream,
        )

    bind_aot(launch, _balanced_aot_cache(), ("reduce", hkv, bool(has_gate)))
    return launch


def balanced_plan(seqlens, work_info, seq_info, hkv, slots_cap):
    import torch

    dev_idx = seqlens.device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    stream = current_raw_stream(dev_idx)
    batch = int(seqlens.numel())
    _run_compiled(
        _launcher_plan(),
        ptr_arg(seqlens, fx.Int32),
        ptr_arg(work_info, fx.Int32),
        ptr_arg(seq_info, fx.Int32),
        int(batch),
        int(slots_cap),
        int(hkv),
        fx.Stream(stream),
    )


def balanced_main(
    q,
    k,
    v,
    cu_seqlens_q,
    seqlens,
    block_table,
    plan,
    p_o,
    p_m,
    p_l,
    q_scale,
    k_scale,
    v_scale,
    scale,
    hkv,
    slots_cap,
    seq_info=None,
    inline_plan=0,
):
    import torch

    hd = 64
    fp8 = torch.float8_e4m3fn
    if q.dtype != fp8 or k.dtype != fp8 or v.dtype != fp8:
        raise ValueError("q/k/v must be float8_e4m3fn")
    if q.dim() != 3 or int(q.shape[2]) != hd:
        raise ValueError("q must be [tokens, heads, 64]")
    if k.dim() != 5 or v.dim() != 5:
        raise ValueError("rank-5 shuffled K/V required")
    if k_cache_page := int(k.shape[3]):  # noqa: SIM102
        if k_cache_page not in (16, 64):
            raise ValueError("shuffled page size must be 16 or 64")
    if int(k.shape[1]) not in (2, 4):
        raise ValueError("num_kv_heads must be 4 or 2")
    if int(q.shape[1]) != int(k.shape[1]) * 8:
        raise ValueError("GQA 8 required")
    if q_scale is not None and (q_scale.dtype != torch.float32 or q_scale.numel() != 1):
        raise ValueError("q_descale must be None or f32[1]")
    for d, name in ((k_scale, "k_descale"), (v_scale, "v_descale")):
        if d is None or d.dtype != torch.float32 or d.numel() != 1:
            raise ValueError(f"{name} must be f32[1]")
    if not math.isfinite(float(scale)):
        raise ValueError("softmax_scale must be finite")
    if inline_plan:
        if seq_info is None:
            raise ValueError("seq_info is required when inline_plan is enabled")
        if (
            not isinstance(seq_info, torch.Tensor)
            or seq_info.dtype != torch.int32
            or seq_info.dim() != 1
            or seq_info.device != q.device
            or seq_info.numel() < 2 * int(seqlens.numel())
        ):
            raise ValueError("seq_info must be int32[>=2*num_seqs] on q's device")
    if (
        not isinstance(plan, torch.Tensor)
        or plan.dtype != torch.int32
        or plan.device != q.device
    ):
        raise ValueError("plan must be an int32 tensor on q's device")
    for t, name in ((p_o, "p_o"), (p_m, "p_m"), (p_l, "p_l")):
        if (
            not isinstance(t, torch.Tensor)
            or t.dtype != torch.float32
            or t.dim() != 1
            or t.device != q.device
        ):
            raise ValueError(f"{name} must be a flat float32 tensor on q's device")
    if int(slots_cap) <= 0:
        raise ValueError("slots_cap must be positive")
    hk = int(k.shape[1])
    page = int(k.shape[3])
    dev_idx = q.device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    stream = current_raw_stream(dev_idx)
    qd_arg = q_scale if q_scale is not None else k_scale
    q_is_unit = 1 if q_scale is None else 0
    _run_compiled(
        _launcher_main(hk, page, dev_idx),
        q.view(torch.uint8),
        k.view(torch.uint8),
        v.view(torch.uint8),
        cu_seqlens_q,
        seqlens,
        block_table,
        qd_arg,
        k_scale,
        v_scale,
        plan,
        seq_info if seq_info is not None else block_table,
        p_o,
        p_m,
        p_l,
        int(seqlens.numel()),
        int(inline_plan),
        int(block_table.stride(0)),
        int(q.stride(0)) * q.element_size(),
        int(k.stride(0)),
        int(k.stride(1)),
        int(k.stride(1)),
        int(v.stride(0)),
        int(v.stride(1)),
        int(q_is_unit),
        float(scale),
        int(slots_cap),
        int(hk),
        fx.Stream(stream),
    )


def balanced_reduce(
    out,
    cu_seqlens_q,
    seqlens,
    seq_info,
    p_o,
    p_m,
    p_l,
    v_descale,
    output_gate=None,
    output_gate_norm_eps=None,
    hkv=4,
):
    import torch

    if (
        not isinstance(out, torch.Tensor)
        or out.dtype != torch.bfloat16
        or out.dim() != 3
        or out.shape[2] != 64
        or out.stride(2) != 1
        or out.stride(1) != 64
    ):
        raise ValueError("out must be bf16 [tokens, heads, 64] with head stride 64")
    if (
        not isinstance(v_descale, torch.Tensor)
        or v_descale.dtype != torch.float32
        or v_descale.numel() != 1
        or v_descale.device != out.device
    ):
        raise ValueError("v_descale must be f32[1] on out's device")
    if (
        not isinstance(seq_info, torch.Tensor)
        or seq_info.dtype != torch.int32
        or seq_info.dim() != 1
        or seq_info.device != out.device
    ):
        raise ValueError("seq_info must be an int32 tensor on out's device")
    for t, name in ((p_o, "p_o"), (p_m, "p_m"), (p_l, "p_l")):
        if (
            not isinstance(t, torch.Tensor)
            or t.dtype != torch.float32
            or t.dim() != 1
            or t.device != out.device
        ):
            raise ValueError(f"{name} must be a flat float32 tensor on out's device")
    has_gate = output_gate is not None
    if has_gate != (output_gate_norm_eps is not None):
        raise ValueError("output_gate and output_gate_norm_eps must be given together")
    if has_gate:
        try:
            gate_eps_value = float(output_gate_norm_eps)
        except (TypeError, ValueError) as error:
            raise ValueError("output_gate_norm_eps must be a number") from error
        if not math.isfinite(gate_eps_value) or gate_eps_value <= 0.0:
            raise ValueError("output_gate_norm_eps must be positive and finite")
        if (
            not isinstance(output_gate, torch.Tensor)
            or output_gate.dtype != torch.bfloat16
            or output_gate.dim() != 2
            or output_gate.stride(1) != 1
            or tuple(output_gate.shape) != (out.shape[0], out.shape[1] * 64)
            or int(output_gate.stride(0)) < int(output_gate.shape[1])
            or output_gate.device != out.device
        ):
            raise ValueError("output_gate must be bf16 [tokens, heads*64]")
    gate = output_gate if output_gate is not None else out
    gate_s0 = int(output_gate.stride(0)) if output_gate is not None else 0
    gate_eps = float(output_gate_norm_eps) if output_gate_norm_eps is not None else 0.0
    dev_idx = out.device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    stream = current_raw_stream(dev_idx)
    total_q = int(out.shape[0])
    num_heads = int(out.shape[1])
    grid_ctas = total_q * num_heads
    if grid_ctas <= 1024:
        block_x = 256
    elif grid_ctas <= 4096:
        block_x = 128
    else:
        block_x = 64
    _run_compiled(
        _launcher_reduce(int(hkv), bool(has_gate)),
        seq_info,
        p_o,
        p_m,
        p_l,
        v_descale,
        out,
        gate,
        int(out.stride(0)),
        int(gate_s0),
        float(gate_eps),
        int(total_q),
        int(num_heads),
        int(block_x),
        fx.Stream(stream),
    )
