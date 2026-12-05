# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Technique source: amd-kernels moe/mxfp4_h6144_i768_e128_top4/ (router_gemm_direct.py, router_gemm_nblocks.py, router_topk_sorted.py, router_topk_mxfp4_mxfp8_quant_sorted_tasks.py)

"""Router kernels of MegaMoeTP's chain of launches (``chain.py``; E128 top-4, H6144, gfx950), FlyDSL.

* ``compile_router_direct`` / ``compile_router_nblocks``: the split-K router GEMM (x bf16 [m, 6144] x gate fp32
  [128, 6144] as three bf16 terms, MFMA 16x16x32) -> fp32 partials [m, split_k, 128]; the ``nblocks`` launch can
  carry the MXFP4 + MXFP8 input quant in appended workgroups.
* ``compile_topk`` / ``compile_topk_quant``: the biased sigmoid top-4 over the partials, one token per wave, alone
  or with the input quant in the same launch.

The buffer-tensor accessors and the MXFP8 quant arithmetic at the top are shared with ``chain_gemm.py``.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir as _mlir_ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..tensor_shim import (
    buf_base_i64,
    buf_copy_atom,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)

H, E, TOPK = 6144, 128, 4
BLOCKS = H // 32  # 32-value quant groups per row
assert BLOCKS % 64 == 0

PRELOAD_HINTS = {
    "llvm_options": {
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 16,
    }
}


NEG_LOG2E = -1.44269504088896340736


# AITER's wave_reduce on gfx9: quad_perm [1,0,3,2], quad_perm [2,3,0,1],
# row_half_mirror, row_mirror, row_bcast:15, row_bcast:31
DPP_TREE = (0xB1, 0x4E, 0x141, 0x140, 0x142, 0x143)


# DPP steps whose source lane is valid in every lane (quad_perm, row_half_mirror, row_mirror)
FULL_DPP = (0xB1, 0x4E, 0x141, 0x140)


# ---------------------------------------------------------------- buffer tensors


def _raw(x):
    """Unwrap only at LLVM intrinsic and inline-assembly boundaries."""
    return x.ir_value() if hasattr(x, "ir_value") else x


def _buf(base, nbytes, elem=fx.Int32, width=1, base_byte_offset=None):
    """Buffer tensor (V#) over ``nbytes`` bytes at ``base`` (a tensor kernel argument or an i64 address,
    plus ``base_byte_offset``) whose unit is one access: ``width`` ``elem`` at any element index.
    """
    if base_byte_offset is not None:
        base = buf_base_i64(base) + base_byte_offset
    return ptr_buf_tensor(
        base,
        elem,
        unit_elems=width,
        unit_stride=1,
        num_records_bytes=nbytes if isinstance(nbytes, int) else fx.Int64(nbytes),
    )


def _masked(index, mask, elem):
    """``index`` as an i32 where ``mask`` holds, else the element index of byte 0x7FFFFFFF rounded down to an
    element: past every buffer here, so the load reads zero and the store is dropped."""
    index = fx.Int32(index)
    if mask is None:
        return index
    return mask.select(index, fx.Int32(0x7FFFFFFF // (elem.width // 8)))


def _buf_load(buf, index, width=1, elem=fx.Int32, soff=None, cm=0, mask=None):
    """``width`` ``elem`` at element ``index`` of ``buf`` (one buffer load), ``soff`` elements further by the
    instruction's scalar offset; a lane ``mask`` excludes reads zero."""
    index = _masked(index, mask, elem)
    if soff is None:
        return buf_copy_load(buf, index, elem, width, cm)
    frag = fx.make_rmem_tensor(width, elem)
    if width == 1:
        src = fx.slice(fx.logical_divide(buf, fx.make_layout(1, 1)), (None, index))
    else:
        src = fx.slice(buf, (index, None))
    fx.copy(
        buf_copy_atom(width * (elem.width // 8), elem, cm),
        src,
        frag,
        soffset=fx.Int32(soff),
    )
    v = Vec(frag.load())
    return v[0] if width == 1 else v


def _buf_store(buf, index, value, elem=fx.Int32, width=1, mask=None):
    """Store ``width`` ``elem`` at element ``index`` of ``buf`` (one buffer store); a lane ``mask`` excludes
    stores nothing."""
    buf_copy_store(buf, _masked(index, mask, elem), value, elem, width)


def load_valid_rows(arg_valid):
    """The pad-row bound of a ``masked`` kernel: the int32 at ``arg_valid`` on the device, read by the launch itself
    (a CUDA-graph replay changes the value without re-running the host code). Rows from it on are pad rows.
    """
    vr = _buf(arg_valid, 4)
    return fx.Int32(_buf_load(vr, fx.Int32(0)))


# ---------------------------------------------------------------- arithmetic


def _pk_bf16(a, b):
    return fx.Int32(
        fx.rocdl.cvt_pk_bf16_f32(
            fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))
        )
    )


def _split3(w):
    """4 fp32 (i32 bits) -> three terms of 2 bf16-pair dwords: RN(w), RN(w - w0), RN(w - w0 - w1), exact remainders."""
    parts = [[], [], []]
    for i in range_constexpr(2):
        a = fx.Int32(w[2 * i]).bitcast(fx.Float32)
        b = fx.Int32(w[2 * i + 1]).bitcast(fx.Float32)
        for p in range_constexpr(3):
            pk = _pk_bf16(a, b)
            parts[p].append(pk)
            if p < 2:
                a = a - (pk << 16).bitcast(fx.Float32)
                b = b - (pk & -65536).bitcast(fx.Float32)
    return parts


def _ir(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _dpp(v, ctrl):
    """v_mov_b32_dpp, all rows / banks: an invalid source lane keeps its value (the lane-63 result never reads one)."""
    return fx.Int32(_rocdl_ops.update_dpp(T.i32, _ir(v), _ir(v), ctrl, 0xF, 0xF, False))


def _dpp_full(v, ctrl):
    """``_dpp`` for a step with a valid source in every lane: with bound_ctrl the old value is
    not read, so LLVM needs no copy of ``v`` before the v_mov_b32_dpp (same result)."""
    return fx.Int32(_rocdl_ops.update_dpp(T.i32, _ir(v), _ir(v), ctrl, 0xF, 0xF, True))


def _maxf_nn(a, b):
    """v_max_f32 with nnan (the queue holds no NaN): no canonicalization, and the value does not wait for the index."""
    fm = _mlir_ir.Attribute.parse("#arith.fastmath<nnan>")
    return fx.Float32(
        _arith.MaxNumFOp(fx.as_ir_value(a), fx.as_ir_value(b), fastmath=fm).result
    )


def _bits(f):
    return fx.Float32(f).bitcast(fx.Int32)


def _as_f32(i):
    return fx.Int32(i).bitcast(fx.Float32)


def _cvt_pk_fp4(old, a, b, scale_f32, sel):
    """v_cvt_scalef32_pk_fp4_f32: two f32 / scale -> 2 e2m1 into byte ``sel`` (FlyDSL's rocdl wrapper)."""
    return fx.Int32(
        fx.rocdl.cvt_scalef32_pk_fp4_f32(
            T.i32,
            fx.as_ir_value(old),
            fx.as_ir_value(a),
            fx.as_ir_value(b),
            fx.as_ir_value(scale_f32),
            sel,
        )
    )


def _e8m0_even_e2m1(amax):
    """Quark FP4 even scale of a nonnegative f32 amax, exponent byte >= 1: exponent(amax + half an e2m1 mantissa ulp,
    0x200000) - 2, the subtraction folded into the bias (a signed shift for tiny inputs).
    """
    t = (_bits(amax) - fx.Int32(0xE00000)) >> 23
    return (t > fx.Int32(1)).select(t, fx.Int32(1))


def _fmax3_abs(a, b, c):
    """Max of 3 absolute values by v_max3_f32 with |.| source modifiers (asm: the MLIR bridge lacks amdgcn.fmax3)."""
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [fx.as_ir_value(fx.Float32(v)) for v in (a, b, c)],
            "v_max3_f32 $0, |$1|, |$2|, |$3|",
            "=v,v,v,v",
            has_side_effects=False,
        )
    )


def _e8m0_fp8(amax):
    """e8m0 exponent of ceil_pow2(amax / 448), floored at 1; 255 (NaN / Inf) is not bumped."""
    u = (amax * fx.Float32(1.0 / 448.0)).bitcast(fx.Int32)
    e = (u >> 23) & 255
    bump = ((u & 0x7FFFFF) != 0) & (e < 255)
    e = bump.select(e + 1, e)
    return (e < 1).select(fx.Int32(1), e)


def _fp8(old, a, b, scale, hi):
    """``v_cvt_scalef32_pk_fp8_f32``: (a, b) / scale -> 2 e4m3 into the low (``hi`` False) or
    high half of ``old`` (through FlyDSL's rocdl wrapper)."""
    ty = T.vec(2, T.i16)
    old_v = llvm.bitcast(ty, fx.as_ir_value(old))
    res = fx.rocdl.cvt_scalef32_pk_fp8_f32(ty, old_v, _raw(a), _raw(b), _raw(scale), hi)
    return fx.Int32(llvm.bitcast(T.i32, res))


# ---------------------------------------------------------------- router GEMM


@functools.cache
def compile_router_direct(split_k: int, block_k: int, tiles: int):
    """``tiles`` (<= 4) 16-row m-tiles of one (n-block, split), one single-wave workgroup per m-tile. The weight
    is the ``router_line_layout`` copy [192 k-steps, 8 n-blocks, 2, 4, 16, 4]; the partials are token-major.
    """
    # split 48 only: S16 / S24 give wrong partials (logits off by 0.7-0.95 at 8 rows)
    assert split_k == 48 and 1 <= tiles <= 4
    NB = MT = 16
    SUBK = 32
    KC = H // split_k
    NK = KC // SUBK  # 32-k MFMA steps of the split
    SPB = block_k // SUBK  # MFMA steps per BLOCK_K
    assert KC % block_k == 0 and block_k % SUBK == 0
    NBLK = E // NB
    name = f"router_gemm_bf16x3_direct_h6144_e128_mfma16_s{split_k}_bk{block_k}_t{tiles}_m2_lines_token_partials"

    def mfma_op(a, b, acc):
        av = Vec(a).bitcast(fx.BFloat16)
        bv = Vec(b).bitcast(fx.BFloat16)
        return Vec(
            fx.rocdl.mfma_f32_16x16x32_bf16(
                Vec.make_type(4, fx.Float32), [av, bv, acc, 0, 0, 0]
            )
        )

    @flyc.kernel(name=name, known_block_size=[64, 1, 1])
    def kernel(
        arg_x: fx.Int64,  # [m, H] bf16, row stride i32_sx
        arg_w: fx.Int64,  # the line layout of [E, H] fp32
        arg_p: fx.Int64,  # partials [m, split_k, E] fp32
        i32_m: fx.Int32,
        i32_sx: fx.Int32,
    ):
        tx, bid = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        s = bid % split_k
        nb = (bid // split_k) % NBLK
        t_first = bid // (split_k * NBLK) * MT
        i = lane % 16
        q = lane // 16
        wr = _buf(arg_w, E * H * 4, width=4)
        xr = _buf(arg_x, fx.Int64(i32_m) * fx.Int64(i32_sx * 2), width=4)
        pr = _buf(arg_p, fx.Int64(i32_m) * (split_k * E * 4), fx.Float32, 4)
        k0 = s * KC + q * 8
        # weight: expert nb * 16 + i, 8 fp32 per 32-k step (two dwordx4)
        wl = []
        for kk in range_constexpr(NK):
            for h in range_constexpr(2):
                # [k-step, n-block, h, q, i, 4]: k-step s * NK + kk, lane = q * 16 + i
                off = (s * NK + kk) * (E * SUBK) + nb * (NB * SUBK) + h * 256 + lane * 4
                wl.append(Vec(_buf_load(wr, off, 4)))
        xl = []
        row = t_first + i
        for kk in range_constexpr(NK):
            xl.append(
                Vec(
                    _buf_load(
                        xr,
                        (row * i32_sx + k0 + kk * SUBK) >> 1,
                        4,
                        mask=row < i32_m,
                    )
                )
            )
        # three bf16 terms of each step's 8 weights, 4 dwords each in k order
        terms = []
        for kk in range_constexpr(NK):
            a = _split3([fx.Int32(wl[2 * kk][e]) for e in range_constexpr(4)])
            b = _split3([fx.Int32(wl[2 * kk + 1][e]) for e in range_constexpr(4)])
            terms.append(
                [Vec.from_elements(a[p] + b[p], fx.Int32) for p in range_constexpr(3)]
            )
        acc_hi = Vec.filled(4, 0.0, fx.Float32)
        acc_lo = Vec.filled(4, 0.0, fx.Float32)
        for st in range_constexpr(NK // SPB):
            for j in range_constexpr(SPB):
                kk = st * SPB + j
                acc_hi = mfma_op(terms[kk][0], xl[kk], acc_hi)
            for p in range_constexpr(1, 3):
                for j in range_constexpr(SPB):
                    kk = st * SPB + j
                    acc_lo = mfma_op(terms[kk][p], xl[kk], acc_lo)
        out = [
            fx.Float32(acc_hi[e]) + fx.Float32(acc_lo[e]) for e in range_constexpr(4)
        ]
        m = t_first + i
        _buf_store(
            pr,
            (m * split_k + s) * E + nb * NB + q * 4,
            Vec.from_elements(out, fx.Float32),
            fx.Float32,
            4,
            mask=m < i32_m,
        )

    @flyc.jit
    def launch_router_gemm_direct_mxfp4_moe(
        arg_x: fx.Int64,
        arg_w: fx.Int64,
        arg_p: fx.Int64,
        i32_m: fx.Int32,
        i32_sx: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(arg_x, arg_w, arg_p, i32_m, i32_sx).launch(
            grid=(fx.Int64(NBLK * split_k * tiles), 1, 1),
            block=(64, 1, 1),
            stream=stream,
        )

    launch_router_gemm_direct_mxfp4_moe.kernel_name = name
    launch_router_gemm_direct_mxfp4_moe.compile_hints = PRELOAD_HINTS
    return launch_router_gemm_direct_mxfp4_moe


def _dual_quant_group(
    i32_m, i32_sx, arg_x, arg_q, arg_s, arg_q8, arg_s8, blk, arg_valid=None
):
    """One lane: 32-value group ``blk`` (row ``blk // BLOCKS``, group ``blk % BLOCKS``) of x (row stride
    ``i32_sx`` elements) -> MXFP4 (even e8m0) and MXFP8 codes and scales, the arithmetic of
    ``compile_topk_quant``'s quant workgroups. The outputs are packed [m, ...]. ``arg_valid`` (masked): the rows from the int32 it
    points to on read zero x."""
    xr = _buf(arg_x, fx.Int64(i32_m) * fx.Int64(i32_sx * 2), width=4)
    row = blk // BLOCKS
    group = blk - row * BLOCKS
    x_dw = ((row * i32_sx) >> 1) + group * 16  # dword offset of the group
    live = None if arg_valid is None else row < load_valid_rows(arg_valid)
    xv = [Vec(_buf_load(xr, x_dw + j * 4, 4, mask=live)) for j in range_constexpr(4)]
    qr = _buf(arg_q, fx.Int64(i32_m) * (H // 2), width=4)
    sr = _buf(arg_s, fx.Int64(i32_m) * (H // 32), fx.Int8)
    q8r = _buf(arg_q8, fx.Int64(i32_m) * H, width=4)
    s8r = _buf(arg_s8, fx.Int64(i32_m) * (H // 32), fx.Int8)
    vals = []
    for j in range_constexpr(4):
        for kk in range_constexpr(4):
            w = fx.Int32(xv[j][kk])
            vals.append(_as_f32(w << 16))
            vals.append(_as_f32(w & fx.Int32(-65536)))
    amax = _fmax3_abs(vals[0], vals[1], vals[2])
    for i in range_constexpr(3, 31, 2):
        amax = _fmax3_abs(vals[i], vals[i + 1], amax)
    amax = _fmax3_abs(vals[31], vals[31], amax)
    e8 = _e8m0_fp8(amax)
    sf8 = (e8 << 23).bitcast(fx.Float32)
    for half in range_constexpr(2):
        words = []
        for dw in range_constexpr(4):
            j = half * 16 + dw * 4
            pk = _fp8(fx.Int32(0), vals[j], vals[j + 1], sf8, False)
            pk = _fp8(pk, vals[j + 2], vals[j + 3], sf8, True)
            words.append(pk)
        _buf_store(q8r, blk * 8 + half * 4, Vec.from_elements(words, fx.Int32), width=4)
    _buf_store(s8r, blk, e8.to(fx.Int8), fx.Int8)
    e8m0 = _e8m0_even_e2m1(amax)
    scale_f = _as_f32(e8m0 << 23)
    qo = []
    for d in range_constexpr(4):
        p = fx.Int32(0)
        for kk in range_constexpr(4):
            p = _cvt_pk_fp4(
                p, vals[8 * d + 2 * kk], vals[8 * d + 2 * kk + 1], scale_f, kk
            )
        qo.append(p)
    _buf_store(qr, blk * 4, Vec.from_elements(qo, fx.Int32), width=4)
    _buf_store(sr, blk, fx.Int32(e8m0).to(fx.Int8), fx.Int8)


@functools.cache
def compile_router_nblocks(
    split_k: int,
    block_k: int,
    waves: int,
    nbw: int,
    quant: int = 0,
    masked: bool = False,
):
    """``router_gemm.compile_router_gemm(16, ...)``'s chains: ``waves`` m-tile waves, ``nbw`` of the 8 n-blocks per
    workgroup, ``quant`` 0 none, 1 appended; token-major partials. ``masked`` (with a quant): the quant workgroups
    read the rows from ``*arg_valid`` (int32 on the device) on as zero; the GEMM workgroups are unchanged (the
    top-k launch does not read those rows' partials)."""
    assert split_k % 8 == 0 and nbw in (1, 2, 4, 8) and quant in (0, 1)
    assert quant or not masked
    NW = NT = waves
    NB = MT = 16
    SUBK = 32
    KC = H // split_k
    SPB = block_k // SUBK
    NSTEP = KC // block_k
    assert KC % block_k == 0 and block_k % SUBK == 0
    NACC = MT * NB // 64
    NBLK = E // NB
    NBG = NBLK // nbw  # n-block groups
    W_PIECES = nbw * NB * block_k // 4 // (64 * NT)
    X_PIECES = MT * block_k // 8 // 64
    assert nbw * NB * block_k // 4 == W_PIECES * 64 * NT and X_PIECES >= 1
    W_SLOT = 3 * SPB * 64
    X_SLOT = SPB * 64
    PPR = block_k // 8
    assert PPR <= 16
    Q8 = SUBK // 8

    def swz(chunk, kp):
        return chunk ^ (kp * (16 // PPR))

    name = (
        f"router_gemm_bf16x3_h6144_e128_mfma16_s{split_k}_bk{block_k}_w{NW}_nb{nbw}"
        + (f"_dual_quant{quant}" if quant else "")
        + "_token_partials"
        + ("_masked" if masked else "")
    )

    @fx.struct
    class Shared:
        w: fx.Array[fx.Int32, nbw * NSTEP * W_SLOT * 4, 16]
        x: fx.Array[fx.Int32, 2 * NW * X_SLOT * 4, 16]

    def mfma_op(a, b, acc):
        av = Vec(a).bitcast(fx.BFloat16)
        bv = Vec(b).bitcast(fx.BFloat16)
        return Vec(
            fx.rocdl.mfma_f32_16x16x32_bf16(
                Vec.make_type(NACC, fx.Float32), [av, bv, acc, 0, 0, 0]
            )
        )

    @flyc.kernel(name=name, known_block_size=[64 * NT, 1, 1])
    def kernel(
        arg_x: fx.Int64,  # [m, H] bf16, row stride i32_sx
        arg_w: fx.Int64,  # [E, H] fp32
        arg_p: fx.Int64,  # partials [m, split_k, E] fp32
        i32_m: fx.Int32,
        i32_sx: fx.Int32,
        arg_q: fx.Int64,  # quant: e2m1 codes [M, H / 2], e8m0 [M, H / 32], e4m3 [M, H], e8m0 [M, H / 32]
        arg_s: fx.Int64,
        arg_q8: fx.Int64,
        arg_s8: fx.Int64,
        arg_valid: fx.Int64,  # (masked) int32 [1]: the quant reads the rows from it on as zero
    ):
        tx, bid0 = fx.thread_idx.x, fx.block_idx.x
        q_valid = None
        if const_expr(masked):
            q_valid = arg_valid
        n_router = (i32_m + (MT * NW - 1)) // (MT * NW) * (NBG * split_k)
        if const_expr(quant == 1) and bid0 >= n_router:
            blk = (bid0 - n_router) * (64 * NT) + tx
            if blk < i32_m * BLOCKS:
                _dual_quant_group(
                    i32_m, i32_sx, arg_x, arg_q, arg_s, arg_q8, arg_s8, blk, q_valid
                )
        bid = bid0
        if (bid >= 0) & (bid < n_router):
            lane = tx % 64
            wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
            # bid = (g * NBG + nbg) * split_k + s: a split's workgroups share an XCD
            s = bid % split_k
            nbg = (bid // split_k) % NBG
            g = bid // (split_k * NBG)
            t0 = (g * NW + wave) * MT
            smem = fx.SharedAllocator().allocate(Shared).peek()

            def view16(arr, n):
                return fx.logical_divide(
                    fx.make_view(
                        fx.recast_iter(fx.Int32, arr.ptr), fx.make_layout(n, 1)
                    ),
                    fx.make_layout(4, 1),
                )

            w16 = view16(smem.w, nbw * NSTEP * W_SLOT * 4)
            w8 = fx.logical_divide(
                fx.make_view(
                    fx.recast_iter(fx.Int32, smem.w.ptr),
                    fx.make_layout(nbw * NSTEP * W_SLOT * 4, 1),
                ),
                fx.make_layout(2, 1),
            )
            x16 = view16(smem.x, 2 * NW * X_SLOT * 4)
            atom16 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
            atom8 = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32)
            wr = _buf(arg_w, E * H * 4, width=4)
            xr = _buf(arg_x, fx.Int64(i32_m) * fx.Int64(i32_sx * 2), width=4)
            pr = _buf(arg_p, fx.Int64(i32_m) * (split_k * E * 4), fx.Float32, 4)
            k_base = s * KC

            def x_piece(it):
                u = it * 64 + lane
                return u // (block_k // 8), u % (block_k // 8)

            xl = []
            for st in range_constexpr(NSTEP):
                for it in range_constexpr(X_PIECES):
                    r, kp = x_piece(it)
                    row = t0 + r
                    xl.append(
                        Vec(
                            _buf_load(
                                xr,
                                (row * i32_sx + k_base + st * block_k + kp * 8) >> 1,
                                4,
                                mask=row < i32_m,
                            )
                        )
                    )

            def w_piece(it):
                """(n-block j of the group, expert of the n-block, 4-k piece)."""
                u = it * 64 * NT + tx
                n, kp = u // (block_k // 4), u % (block_k // 4)
                return n // NB, n % NB, kp

            wl = []
            for st in range_constexpr(NSTEP):
                for it in range_constexpr(W_PIECES):
                    j, n, kp = w_piece(it)
                    wl.append(
                        Vec(
                            _buf_load(
                                wr,
                                ((nbg * nbw + j) * NB + n) * H
                                + k_base
                                + st * block_k
                                + kp * 4,
                                4,
                            )
                        )
                    )

            def stage_w(st):
                for it in range_constexpr(W_PIECES):
                    j, n, kp = w_piece(it)
                    slot = (j * NSTEP + st) * W_SLOT
                    kq = kp // 2
                    chunk = slot + swz((kq // Q8) * 64 + n + NB * (kq % Q8), kq)
                    parts = _split3(
                        [
                            fx.Int32(wl[st * W_PIECES + it][e])
                            for e in range_constexpr(4)
                        ]
                    )
                    for p in range_constexpr(3):
                        r8 = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
                        r8.store(Vec.from_elements(parts[p], fx.Int32))
                        dst = fx.slice(w8, (None, (chunk + p * SPB * 64) * 2 + kp % 2))
                        fx.copy(atom8, r8, dst)

            def stage_x(st):
                xslot = ((st % 2) * NW + wave) * X_SLOT
                for it in range_constexpr(X_PIECES):
                    r, kp = x_piece(it)
                    r16 = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                    r16.store(xl[st * X_PIECES + it])
                    c = swz((kp // Q8) * 64 + r + MT * (kp % Q8), kp)
                    fx.copy(atom16, r16, fx.slice(x16, (None, xslot + c)))

            def operands(st):
                """x of step ``st`` and each n-block's weight terms, in the MFMA lane order."""
                xslot = ((st % 2) * NW + wave) * X_SLOT
                xs, ws = [], []
                for jj in range_constexpr(SPB):
                    c = swz(jj * 64 + lane, jj * Q8 + lane // MT)
                    r16 = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                    fx.copy(atom16, fx.slice(x16, (None, xslot + c)), r16)
                    xs.append(Vec(r16.load()))
                for j in range_constexpr(nbw):
                    slot = (j * NSTEP + st) * W_SLOT
                    for p in range_constexpr(3):
                        for jj in range_constexpr(SPB):
                            c = swz(jj * 64 + lane, jj * Q8 + lane // MT)
                            r16 = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                            fx.copy(
                                atom16,
                                fx.slice(w16, (None, slot + p * SPB * 64 + c)),
                                r16,
                            )
                            ws.append(Vec(r16.load()))
                return xs, ws

            for st in range_constexpr(NSTEP):
                stage_w(st)
            fx.gpu.barrier()
            stage_x(0)
            acc_hi = [Vec.filled(NACC, 0.0, fx.Float32) for _ in range_constexpr(nbw)]
            acc_lo = [Vec.filled(NACC, 0.0, fx.Float32) for _ in range_constexpr(nbw)]
            nxt = operands(0)
            for st in range_constexpr(NSTEP):
                xs, ws = nxt
                if const_expr(st + 1 < NSTEP):
                    stage_x(st + 1)
                    nxt = operands(st + 1)
                fx.rocdl.sched_barrier(0)
                for j in range_constexpr(nbw):
                    wj = ws[j * 3 * SPB : (j + 1) * 3 * SPB]
                    for jj in range_constexpr(SPB):
                        acc_hi[j] = mfma_op(wj[jj], xs[jj], acc_hi[j])
                    for p in range_constexpr(1, 3):
                        for jj in range_constexpr(SPB):
                            acc_lo[j] = mfma_op(wj[p * SPB + jj], xs[jj], acc_lo[j])
            m = t0 + lane % MT
            q = lane // MT
            for j in range_constexpr(nbw):
                out = [
                    fx.Float32(acc_hi[j][i]) + fx.Float32(acc_lo[j][i])
                    for i in range_constexpr(NACC)
                ]
                n = (nbg * nbw + j) * NB + q * 4
                _buf_store(
                    pr,
                    (m * split_k + s) * E + n,
                    Vec.from_elements(out, fx.Float32),
                    fx.Float32,
                    4,
                    mask=m < i32_m,
                )

    @flyc.jit
    def launch_router_gemm_nblocks_mxfp4_moe(
        arg_x: fx.Int64,
        arg_w: fx.Int64,
        arg_p: fx.Int64,
        i32_m: fx.Int32,
        i32_sx: fx.Int32,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_q8: fx.Int64,
        arg_s8: fx.Int64,
        arg_valid: fx.Int64,
        stream: fx.Stream,
    ):
        groups = (i32_m + (MT * NW - 1)) // (MT * NW)
        nq = 0
        if const_expr(quant == 1):
            nq = (i32_m * BLOCKS + (64 * NT - 1)) // (64 * NT)
        kernel(
            arg_x, arg_w, arg_p, i32_m, i32_sx, arg_q, arg_s, arg_q8, arg_s8, arg_valid
        ).launch(
            grid=(fx.Int64(groups * (NBG * split_k) + nq), 1, 1),
            block=(64 * NT, 1, 1),
            stream=stream,
        )

    launch_router_gemm_nblocks_mxfp4_moe.kernel_name = name
    launch_router_gemm_nblocks_mxfp4_moe.compile_hints = {
        **PRELOAD_HINTS,
        "waves_per_eu": 2,
    }
    return launch_router_gemm_nblocks_mxfp4_moe


# ---------------------------------------------------------------- top-k


@functools.cache
def compile_topk(split_k: int, masked: bool = False):
    """One token per wave: each lane sorts its four choices once; the winning lane pops its head after each pick.

    Strict adjacent swaps keep the lower component first on ties. The tree's sixth DPP step only copies lane 31's
    result to lane 63, so the tree stops at five steps and reads lane 31.

    The partials are contiguous [m, S, 128] (token-major), read at constant split offsets.

    Args:
        masked: rows from ``*arg_valid`` (int32 on the device, read by the launch) on read zero partials: they
            route exactly as all-zero rows.
    """
    assert split_k % 8 == 0 and 8 <= split_k <= 96
    K, S = TOPK, split_k
    name = (
        f"router_splitk_biased_top{K}_sorted_h{H}_e{E}_s{S}"
        + "_half_tree_maxnum_direct_weight_token_partials"
        + ("_masked" if masked else "")
    )

    @flyc.kernel(name=name, known_block_size=[64, 1, 1])
    def kernel(
        arg_part: fx.Int64,  # split-K partials, fp32, [M, S, E]
        arg_bias: fx.Int64,  # correction bias [E] fp32
        arg_w: fx.Int64,  # top-k weights fp32, row stride i32_stk
        arg_ids: fx.Int64,  # top-k ids int32, row stride i32_stk
        i64_part_bytes: fx.Int64,
        i32_m: fx.Int32,
        i32_sm: fx.Int32,  # partial strides (elements): token, split (unused: the offsets are constant)
        i32_sk: fx.Int32,
        i32_stk: fx.Int32,
        i32_scale: fx.Int32,  # routed_scaling_factor (fp32 bits)
        arg_valid: fx.Int64,  # (masked) int32 [1]: the rows from it on read as zero
    ):
        tx, pid = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        t = pid + wave
        if t < i32_m:
            pr = _buf(arg_part, i64_part_bytes, fx.Float32, 2)
            br = _buf(arg_bias, E * 4, fx.Float32, 4)
            out_bytes = fx.Int64(i32_m) * fx.Int64(i32_stk) * 4
            wr = _buf(arg_w, out_bytes, fx.Float32)
            ir = _buf(arg_ids, out_bytes)
            has = lane < E // 4
            live = None
            if const_expr(masked):
                live = t < load_valid_rows(arg_valid)
            el = lane % 32 * 4 + lane // 32 * 2
            base = t * (S * E) + el
            parts = [
                Vec(
                    _buf_load(
                        pr,
                        base + k * E,
                        2,
                        fx.Float32,
                        mask=live,
                    )
                )
                for k in range_constexpr(S)
            ]
            bias = Vec(_buf_load(br, lane * 4, 4, fx.Float32, mask=has))
            neg_inf = fx.Float32(float("-inf"))
            ss = []
            for i in range_constexpr(2):
                x = fx.Float32(0.0)
                for k in range_constexpr(S):
                    x = x + fx.Float32(parts[k][i])
                y = (x.to(fx.Float64) * fx.Float64(NEG_LOG2E)).to(fx.Float32)
                ss.append(fx.Float32(fx.rocdl.rcp(T.f32, fx.Float32(1.0) + y.exp2())))
            # components 2 / 3 back to the quartet's lower lane, for the same argmax tree and ties
            sig = [
                ss[0],
                ss[1],
                fx.Int32(
                    fx.rocdl.ds_bpermute(
                        T.i32, (lane ^ 32) * 4, ss[0].bitcast(fx.Int32)
                    )
                ).bitcast(fx.Float32),
                fx.Int32(
                    fx.rocdl.ds_bpermute(
                        T.i32, (lane ^ 32) * 4, ss[1].bitcast(fx.Int32)
                    )
                ).bitcast(fx.Float32),
            ]
            choice = [
                has.select(sig[i] + fx.Float32(bias[i]), neg_inf)
                for i in range_constexpr(4)
            ]
            # Strict argmax ignores NaNs and -inf; keep that behavior in the queue.
            choice = [(v > neg_inf).select(v, neg_inf) for v in choice]
            local_ids = [lane * 4 + i for i in range_constexpr(4)]
            # stable insertion network: ties keep the component order
            for a, b in ((0, 1), (1, 2), (0, 1), (2, 3), (1, 2), (0, 1)):
                take = choice[b] > choice[a]
                va, vb = choice[a], choice[b]
                ia, ib = local_ids[a], local_ids[b]
                choice[a], choice[b] = take.select(vb, va), take.select(va, vb)
                local_ids[a], local_ids[b] = take.select(ib, ia), take.select(ia, ib)
            total = fx.Float32(0.0)
            out_id = fx.Int32(0)
            out_val = fx.Float32(0.0)
            for k in range_constexpr(K):
                mv = choice[0]
                mi = (mv > neg_inf).select(local_ids[0], fx.Int32(k))
                for ctrl in DPP_TREE[:-1]:
                    dpp = _dpp_full if ctrl in FULL_DPP else _dpp
                    rv = dpp(mv.bitcast(fx.Int32), ctrl).bitcast(fx.Float32)
                    ri = dpp(mi, ctrl)
                    take = rv > mv
                    mv = _maxf_nn(rv, mv)
                    mi = take.select(ri, mi)
                idx = fx.Int32(fx.rocdl.readlane(T.i32, mi, fx.Int32(31)))
                owner, comp = idx >> 2, idx & 3
                # expert idx: element comp % 2 of lane owner + 32 (comp // 2), also the strict argmax's fallback index
                source_lane = owner + ((comp & 2) << 4)
                local_w = ((comp & 1) == 1).select(ss[1], ss[0])
                w = fx.Int32(
                    fx.rocdl.readlane(T.i32, local_w.bitcast(fx.Int32), source_lane)
                ).bitcast(fx.Float32)
                # Only the lane that supplied the global pick advances its queue.
                pick = lane == owner
                for i in range_constexpr(3):
                    choice[i] = pick.select(choice[i + 1], choice[i])
                    local_ids[i] = pick.select(local_ids[i + 1], local_ids[i])
                choice[3] = pick.select(neg_inf, choice[3])
                total = total + w
                out_id = (lane == k).select(idx, out_id)
                out_val = (lane == k).select(w, out_val)
            scale = i32_scale.bitcast(fx.Float32)
            # as topk_gating's RENORM_SUM_FLOOR: four underflowed (or NaN) scores give zero weights, not inf / NaN
            floor = fx.Float32(1e-20)
            factor = scale / (total > floor).select(total, floor)
            off = t * i32_stk + lane
            _buf_store(wr, off, out_val * factor, fx.Float32, mask=lane < K)
            _buf_store(ir, off, out_id, mask=lane < K)

    @flyc.jit
    def launch_router_topk_sorted(
        arg_part: fx.Int64,
        arg_bias: fx.Int64,
        arg_w: fx.Int64,
        arg_ids: fx.Int64,
        i64_part_bytes: fx.Int64,
        i32_m: fx.Int32,
        i32_sm: fx.Int32,
        i32_sk: fx.Int32,
        i32_stk: fx.Int32,
        i32_scale: fx.Int32,
        arg_valid: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(
            arg_part,
            arg_bias,
            arg_w,
            arg_ids,
            i64_part_bytes,
            i32_m,
            i32_sm,
            i32_sk,
            i32_stk,
            i32_scale,
            arg_valid,
        ).launch(
            grid=(fx.Int64(i32_m), 1, 1),
            block=(64, 1, 1),
            stream=stream,
        )

    launch_router_topk_sorted.kernel_name = name
    launch_router_topk_sorted.compile_hints = PRELOAD_HINTS
    return launch_router_topk_sorted


@functools.cache
def compile_topk_quant(split_k: int, masked: bool = False):
    """One token per wave: each lane sorts its four choices once; the winning lane pops its head after each pick.

    Strict adjacent swaps keep the lower component first on ties. The tree's sixth DPP step only copies lane 31's
    result to lane 63, so the tree stops at five steps and reads lane 31.

    The partials are contiguous [m, S, 128] (token-major), read at constant split offsets.

    Args:
        masked: rows from ``*arg_valid`` (int32 on the device, read by the launch) on read zero partials and zero
            x, so they route and quantize exactly as all-zero rows (a CUDA-graph bucket's pad rows hold stale
            activations). The router GEMM's partials of those rows are never read.
    """
    K, S = TOPK, split_k
    assert S % 8 == 0 and 8 <= S <= 96
    name = (
        f"router_splitk_biased_top{K}_mxfp4_mxfp8_quant_sorted_tasks_h{H}_e{E}_s{S}"
        + "_half_tree_maxnum_direct_weight_token_partials"
        + ("_masked" if masked else "")
    )

    @flyc.kernel(name=name, known_block_size=[64, 1, 1])
    def kernel(
        arg_part: fx.Int64,  # split-K partials, fp32, [M, S, E]
        arg_bias: fx.Int64,  # correction bias [E] fp32
        arg_w: fx.Int64,  # top-k weights fp32, row stride i32_stk
        arg_ids: fx.Int64,  # top-k ids int32, row stride i32_stk
        i64_part_bytes: fx.Int64,
        i32_m: fx.Int32,
        i32_sm: fx.Int32,  # partial strides (elements): token, split (unused: the offsets are constant)
        i32_sk: fx.Int32,
        i32_stk: fx.Int32,
        i32_scale: fx.Int32,  # routed_scaling_factor (fp32 bits)
        arg_x: fx.Int64,  # bf16 [M, H] row-major (the router GEMM's input)
        arg_q: fx.Int64,  # e2m1 codes [M, H / 2]
        arg_s: fx.Int64,  # routed e8m0 [M,H/32]
        arg_q8: fx.Int64,
        arg_s8: fx.Int64,
        arg_valid: fx.Int64,  # (masked) int32 [1]: the rows from it on read as zero
    ):
        tx, pid = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        t = pid + wave
        if t < i32_m:
            pr = _buf(arg_part, i64_part_bytes, fx.Float32, 2)
            br = _buf(arg_bias, E * 4, fx.Float32, 4)
            out_bytes = fx.Int64(i32_m) * fx.Int64(i32_stk) * 4
            wr = _buf(arg_w, out_bytes, fx.Float32)
            ir = _buf(arg_ids, out_bytes)
            has = lane < E // 4
            live = None
            if const_expr(masked):
                live = t < load_valid_rows(arg_valid)
            el = lane % 32 * 4 + lane // 32 * 2
            base = t * (S * E) + el
            parts = [
                Vec(
                    _buf_load(
                        pr,
                        base + k * E,
                        2,
                        fx.Float32,
                        mask=live,
                    )
                )
                for k in range_constexpr(S)
            ]
            bias = Vec(_buf_load(br, lane * 4, 4, fx.Float32, mask=has))
            neg_inf = fx.Float32(float("-inf"))
            ss = []
            for i in range_constexpr(2):
                x = fx.Float32(0.0)
                for k in range_constexpr(S):
                    x = x + fx.Float32(parts[k][i])
                y = (x.to(fx.Float64) * fx.Float64(NEG_LOG2E)).to(fx.Float32)
                ss.append(fx.Float32(fx.rocdl.rcp(T.f32, fx.Float32(1.0) + y.exp2())))
            # components 2 / 3 back to the quartet's lower lane, for the same argmax tree and ties
            sig = [
                ss[0],
                ss[1],
                fx.Int32(
                    fx.rocdl.ds_bpermute(
                        T.i32, (lane ^ 32) * 4, ss[0].bitcast(fx.Int32)
                    )
                ).bitcast(fx.Float32),
                fx.Int32(
                    fx.rocdl.ds_bpermute(
                        T.i32, (lane ^ 32) * 4, ss[1].bitcast(fx.Int32)
                    )
                ).bitcast(fx.Float32),
            ]
            choice = [
                has.select(sig[i] + fx.Float32(bias[i]), neg_inf)
                for i in range_constexpr(4)
            ]
            # Strict argmax ignores NaNs and -inf; keep that behavior in the queue.
            choice = [(v > neg_inf).select(v, neg_inf) for v in choice]
            local_ids = [lane * 4 + i for i in range_constexpr(4)]
            # stable insertion network: ties keep the component order
            for a, b in ((0, 1), (1, 2), (0, 1), (2, 3), (1, 2), (0, 1)):
                take = choice[b] > choice[a]
                va, vb = choice[a], choice[b]
                ia, ib = local_ids[a], local_ids[b]
                choice[a], choice[b] = take.select(vb, va), take.select(va, vb)
                local_ids[a], local_ids[b] = take.select(ib, ia), take.select(ia, ib)
            total = fx.Float32(0.0)
            out_id = fx.Int32(0)
            out_val = fx.Float32(0.0)
            for k in range_constexpr(K):
                mv = choice[0]
                mi = (mv > neg_inf).select(local_ids[0], fx.Int32(k))
                for ctrl in DPP_TREE[:-1]:
                    dpp = _dpp_full if ctrl in FULL_DPP else _dpp
                    rv = dpp(mv.bitcast(fx.Int32), ctrl).bitcast(fx.Float32)
                    ri = dpp(mi, ctrl)
                    take = rv > mv
                    mv = _maxf_nn(rv, mv)
                    mi = take.select(ri, mi)
                idx = fx.Int32(fx.rocdl.readlane(T.i32, mi, fx.Int32(31)))
                owner, comp = idx >> 2, idx & 3
                # expert idx: element comp % 2 of lane owner + 32 (comp // 2), also the strict argmax's fallback index
                source_lane = owner + ((comp & 2) << 4)
                local_w = ((comp & 1) == 1).select(ss[1], ss[0])
                w = fx.Int32(
                    fx.rocdl.readlane(T.i32, local_w.bitcast(fx.Int32), source_lane)
                ).bitcast(fx.Float32)
                # Only the lane that supplied the global pick advances its queue.
                pick = lane == owner
                for i in range_constexpr(3):
                    choice[i] = pick.select(choice[i + 1], choice[i])
                    local_ids[i] = pick.select(local_ids[i + 1], local_ids[i])
                choice[3] = pick.select(neg_inf, choice[3])
                total = total + w
                out_id = (lane == k).select(idx, out_id)
                out_val = (lane == k).select(w, out_val)
            scale = i32_scale.bitcast(fx.Float32)
            # as topk_gating's RENORM_SUM_FLOOR: four underflowed (or NaN) scores give zero weights, not inf / NaN
            floor = fx.Float32(1e-20)
            factor = scale / (total > floor).select(total, floor)
            off = t * i32_stk + lane
            _buf_store(wr, off, out_val * factor, fx.Float32, mask=lane < K)
            _buf_store(ir, off, out_id, mask=lane < K)
        if pid >= i32_m:
            blk_base = (pid - i32_m) * 64
            if blk_base < i32_m * BLOCKS:
                # one 32-value group per lane
                row_bytes = fx.Int64(i32_m) * (H * 2)
                xr = _buf(arg_x, row_bytes, width=4)
                # a workgroup's 64 groups are of one row (BLOCKS is a multiple of 64)
                x_live = None
                if const_expr(masked):
                    x_live = (pid - i32_m) // (BLOCKS // 64) < load_valid_rows(
                        arg_valid
                    )
                xv = [
                    Vec(_buf_load(xr, (blk_base + lane) * 16 + j * 4, 4, mask=x_live))
                    for j in range_constexpr(4)
                ]
                # both quants from one read
                qr = _buf(arg_q, fx.Int64(i32_m) * (H // 2), width=4)
                sr = _buf(arg_s, fx.Int64(i32_m) * (H // 32), fx.Int8)
                q8r = _buf(arg_q8, fx.Int64(i32_m) * H, width=4)
                s8r = _buf(arg_s8, fx.Int64(i32_m) * (H // 32), fx.Int8)
                blk = blk_base + lane
                vals = []
                for j in range_constexpr(4):
                    for kk in range_constexpr(4):
                        w = fx.Int32(xv[j][kk])
                        vals.append(_as_f32(w << 16))
                        vals.append(_as_f32(w & fx.Int32(-65536)))
                amax = _fmax3_abs(vals[0], vals[1], vals[2])
                for i in range_constexpr(3, 31, 2):
                    amax = _fmax3_abs(vals[i], vals[i + 1], amax)
                amax = _fmax3_abs(vals[31], vals[31], amax)
                e8 = _e8m0_fp8(amax)
                sf8 = (e8 << 23).bitcast(fx.Float32)
                for half in range_constexpr(2):
                    words = []
                    for dw in range_constexpr(4):
                        j = half * 16 + dw * 4
                        pk = _fp8(fx.Int32(0), vals[j], vals[j + 1], sf8, False)
                        pk = _fp8(pk, vals[j + 2], vals[j + 3], sf8, True)
                        words.append(pk)
                    _buf_store(
                        q8r,
                        blk * 8 + half * 4,
                        Vec.from_elements(words, fx.Int32),
                        width=4,
                    )
                _buf_store(s8r, blk, e8.to(fx.Int8), fx.Int8)
                e8m0 = _e8m0_even_e2m1(amax)
                scale_f = _as_f32(e8m0 << 23)
                qo = []
                for d in range_constexpr(4):
                    p = fx.Int32(0)
                    for kk in range_constexpr(4):
                        p = _cvt_pk_fp4(
                            p,
                            vals[8 * d + 2 * kk],
                            vals[8 * d + 2 * kk + 1],
                            scale_f,
                            kk,
                        )
                    qo.append(p)
                _buf_store(qr, blk * 4, Vec.from_elements(qo, fx.Int32), width=4)
                _buf_store(sr, blk, fx.Int32(e8m0).to(fx.Int8), fx.Int8)

    @flyc.jit
    def launch_router_topk_mxfp4_mxfp8_quant_sorted_tasks(
        arg_part: fx.Int64,
        arg_bias: fx.Int64,
        arg_w: fx.Int64,
        arg_ids: fx.Int64,
        i64_part_bytes: fx.Int64,
        i32_m: fx.Int32,
        i32_sm: fx.Int32,
        i32_sk: fx.Int32,
        i32_stk: fx.Int32,
        i32_scale: fx.Int32,
        arg_x: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_q8: fx.Int64,
        arg_s8: fx.Int64,
        arg_valid: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(
            arg_part,
            arg_bias,
            arg_w,
            arg_ids,
            i64_part_bytes,
            i32_m,
            i32_sm,
            i32_sk,
            i32_stk,
            i32_scale,
            arg_x,
            arg_q,
            arg_s,
            arg_q8,
            arg_s8,
            arg_valid,
        ).launch(
            grid=(fx.Int64(i32_m + (i32_m * BLOCKS + 63) // 64), 1, 1),
            block=(64, 1, 1),
            stream=stream,
        )

    launch_router_topk_mxfp4_mxfp8_quant_sorted_tasks.kernel_name = name
    launch_router_topk_mxfp4_mxfp8_quant_sorted_tasks.compile_hints = PRELOAD_HINTS
    return launch_router_topk_mxfp4_mxfp8_quant_sorted_tasks
