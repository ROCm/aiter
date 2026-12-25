# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Complete MI308X seam gates and normalize the collapsed activation in one launch."""

import functools
import struct

import torch
import triton
import triton.language as tl

_LOG2E = tl.constexpr(1.4426950408889634)


# ----------------------------------------------------------------------- asm


@triton.jit
def _vop(x, OP: tl.constexpr):
    """One VALU transcendental (v_rcp_f32, v_rcp_iflag_f32, v_rsq_f32,
    v_exp_f32), as the aiter kernels use it."""
    return tl.inline_asm_elementwise(
        OP + " $0, $1\ns_nop 1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _dpp_add(x, CTRL: tl.constexpr):
    """x[lane'] + x[lane] over a full-row DPP pattern (every lane written)."""
    return tl.inline_asm_elementwise(
        "s_nop 1\nv_add_f32_dpp $0, $1, $1 " + CTRL + " row_mask:0xf bank_mask:0xf",
        "=v,v",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _dpp_add_rows(x, CTRL: tl.constexpr, MASK: tl.constexpr):
    """row_bcast add on the rows of MASK; other rows keep x (dst tied to src)."""
    return tl.inline_asm_elementwise(
        "s_nop 1\nv_add_f32_dpp $0, $1, $1 "
        + CTRL
        + " row_mask:"
        + MASK
        + " bank_mask:0xf",
        "=v,0",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _dpp_max(x, CTRL: tl.constexpr):
    return tl.inline_asm_elementwise(
        "s_nop 1\nv_max_f32_dpp $0, $1, $1 " + CTRL + " row_mask:0xf bank_mask:0xf",
        "=v,v",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _wave_sum(x):
    """A 64-lane DPP butterfly whose lane 63 holds the balanced tree's total
    over the lanes in order -- the value of aiter's wave reduction."""
    x = _dpp_add(x, "quad_perm:[1,0,3,2]")
    x = _dpp_add(x, "quad_perm:[2,3,0,1]")
    x = _dpp_add(x, "row_ror:4")
    x = _dpp_add(x, "row_ror:8")
    x = _dpp_add_rows(x, "row_bcast:15", "0xa")
    x = _dpp_add_rows(x, "row_bcast:31", "0xc")
    return x


@triton.jit
def _bcast63(x):
    """Lane 63's value in every lane (its sum with zeros: exact)."""
    lane = tl.arange(0, 64)
    return tl.zeros_like(x) + tl.sum(tl.where(lane == 63, x, 0.0), 0)


# ------------------------------------------------------------------ bits


@triton.jit
def _lo(w):
    """The BF16 in the low half of a dword, as FP32."""
    return (w << 16).to(tl.float32, bitcast=True)


@triton.jit
def _hi(w):
    """The BF16 in the high half of a dword, as FP32."""
    return (w & -65536).to(tl.float32, bitcast=True)


@triton.jit
def _lo32(q):
    """The low dword of a qword."""
    return q.to(tl.int32)


@triton.jit
def _hi32(q):
    """The high dword of a qword."""
    return (q >> 32).to(tl.int32)


@triton.jit
def _rne_bits(x):
    """FP32 -> BF16 bits (low 16 bits of an int32), nearest even."""
    return (x.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32)) & 65535


@triton.jit
def _q8b(x):
    """rmsnorm_quant's FP8 code of x (v_med3 clamp to +-240, v_cvt_pk_fp8_f32,
    gfx942 e4m3fnuz) in the low byte of an int64."""
    return (
        tl.clamp(x, -240.0, 240.0)
        .to(tl.float8e4b8)
        .to(tl.int8, bitcast=True)
        .to(tl.int64)
        & 255
    )


# ------------------------------------------------------------ norm, gates


@triton.jit
def _norm_exact(
    t,
    lane,
    x32_ptr,  # (T, H/2) int32 view of the BF16 collapse
    w32_ptr,  # (H/2,) int32 view of the norm weight
    norm_ptr,  # (T, H) FP8                               [TOKEN_QUANT]
    norm32_ptr,  # (T, H/2) int32 view of the BF16 norm   [not TOKEN_QUANT]
    qscale_ptr,  # (T,) fp32                              [TOKEN_QUANT]
    inv_fp8_max,
    H: tl.constexpr,
    NORM_EPS: tl.constexpr,
    TOKEN_QUANT: tl.constexpr,
):
    """Row t's aiter rms_norm (or rmsnorm_quant per-token FP8) in one wave:
    lane l plays threads (vw, l) of its 256 x 24 layout, thread by thread."""
    # Each 512-element group assigns eight adjacent BF16 values to each lane.
    # Keep the reference's four wave sums: three groups in each of the first
    # three waves, one in the last. Load all operands before the arithmetic.
    xq = x32_ptr.to(tl.pointer_type(tl.int64)) + t * (H // 4) + lane * 2
    wq = w32_ptr.to(tl.pointer_type(tl.int64)) + lane * 2
    xs = ()
    ws = ()
    for group in tl.static_range(10):
        for pair in tl.static_range(2):
            x = tl.load(xq + group * 128 + pair)
            w = tl.load(wq + group * 128 + pair)
            xs += (_lo32(x), _hi32(x))
            ws += (_lo32(w), _hi32(w))

    sums = ()
    for wave in tl.static_range(4):
        for j in tl.static_range(4 if wave == 3 else 12):
            x = xs[wave * 12 + j]
            low, high = _lo(x), _hi(x)
            if j == 0:
                acc = low * low
            else:
                acc += low * low
            acc += high * high
        sums += (_bcast63(_wave_sum(acc)),)
    total = (sums[0] + sums[1]) + (sums[2] + sums[3])
    mean = total * _vop(tl.zeros_like(total) + H, "v_rcp_iflag_f32")
    eps = tl.full([64], NORM_EPS, tl.float64)
    rstd = _vop((mean.to(tl.float64) + eps).to(tl.float32), "v_rsq_f32")

    lows = ()
    highs = ()
    for j in tl.static_range(40):
        lows += ((_lo(xs[j]) * rstd) * _lo(ws[j]),)
        highs += ((_hi(xs[j]) * rstd) * _hi(ws[j]),)
    if TOKEN_QUANT:
        mx = tl.full([64], 1e-10, tl.float32)
        for j in tl.static_range(40):
            mx = tl.maximum(mx, tl.maximum(tl.abs(lows[j]), tl.abs(highs[j])))
        qs = tl.max(mx, 0) * inv_fp8_max
        tl.store(qscale_ptr + t, qs)
        inv = _vop(tl.zeros_like(mx) + qs, "v_rcp_f32")
        qb = norm_ptr.to(tl.pointer_type(tl.int64)) + t * (H // 8) + lane
        for group in tl.static_range(10):
            packed = tl.full([64], 0, tl.int64)
            for j in tl.static_range(4):
                packed |= _q8b(lows[group * 4 + j] * inv) << (16 * j)
                packed |= _q8b(highs[group * 4 + j] * inv) << (16 * j + 8)
            tl.store(qb + 64 * group, packed)
    else:
        oq = norm32_ptr.to(tl.pointer_type(tl.int64)) + t * (H // 4) + lane * 2
        for group in tl.static_range(10):
            for pair in tl.static_range(2):
                lo = _rne_bits(lows[group * 4 + pair * 2]) | (
                    _rne_bits(highs[group * 4 + pair * 2]) << 16
                )
                hi = _rne_bits(lows[group * 4 + pair * 2 + 1]) | (
                    _rne_bits(highs[group * 4 + pair * 2 + 1]) << 16
                )
                tl.store(
                    oq + group * 128 + pair,
                    (lo.to(tl.int64) & 0xFFFFFFFF) | (hi.to(tl.int64) << 32),
                )


@triton.jit
def _gates(
    t,
    lane,
    part_ptr,
    part_ts,
    part_ss,
    scale_ptr,
    base_ptr,
    post_out_ptr,
    comb_out_ptr,
    pre_out_ptr,
    inv_k,
    rms_eps,
    pre_eps,
    sk_eps,
    post_mult,
    NS: tl.constexpr,
    SK_ITERS: tl.constexpr,
):
    """mhc_seam_gates_b40's arithmetic for row t: lanes 0..31 as its 32
    lanes (32..63 mirror them). part[s, t] is at
    part_ptr + t * part_ts + s * part_ss."""
    l32 = lane % 32
    # lane -> partial slot, as the gates kernel: lanes 0..15 comb (8 + lane),
    # 16..23 pre / post (lane - 16), 24 the square sum
    slot = tl.where(l32 < 16, l32 + 8, tl.where(l32 < 24, l32 - 16, l32))
    prow = part_ptr + t * part_ts + slot
    acc = tl.zeros_like(lane.to(tl.float32))
    for s in tl.static_range(NS):
        acc = tl.load(prow + s * part_ss) + acc
    if NS < 40:
        # the gates kernel adds a batch of 40, zeros past the partials
        acc = 0.0 + acc
    sq = tl.zeros([64], dtype=tl.float32) + tl.sum(tl.where(lane == 24, acc, 0.0), 0)
    rstd = _vop(inv_k * sq + rms_eps, "v_rsq_f32")
    sc = tl.where(
        l32 < 16,
        tl.load(scale_ptr + 2),
        tl.where(l32 < 20, tl.load(scale_ptr), tl.load(scale_ptr + 1)),
    )
    bs = tl.load(base_ptr + slot, mask=slot < 24, other=0.0)
    a = tl.fma(acc * rstd, sc, bs)
    sg = _vop(1.0 + _vop(a * (-_LOG2E), "v_exp_f32"), "v_rcp_f32")
    first = lane < 32
    tl.store(
        pre_out_ptr + t * 4 + (l32 - 16),
        sg + pre_eps,
        mask=(l32 >= 16) & (l32 < 20) & first,
    )
    tl.store(
        post_out_ptr + t * 4 + (l32 - 20),
        post_mult * sg,
        mask=(l32 >= 20) & (l32 < 24) & first,
    )
    # Sinkhorn on lanes 0..15: quad i = row i of comb, lane j within it
    mx = _dpp_max(_dpp_max(a, "quad_perm:[1,0,3,2]"), "quad_perm:[2,3,0,1]")
    ex = _vop((a - mx) * _LOG2E, "v_exp_f32")
    rs = _dpp_add(_dpp_add(ex, "quad_perm:[1,0,3,2]"), "quad_perm:[2,3,0,1]")
    cm = ex * _vop(rs, "v_rcp_f32") + sk_eps
    cs = _dpp_add(_dpp_add(cm, "row_ror:8"), "row_ror:4") + sk_eps
    cm = cm * _vop(cs, "v_rcp_f32")
    for _ in range(SK_ITERS - 1):
        rs = _dpp_add(_dpp_add(cm, "quad_perm:[1,0,3,2]"), "quad_perm:[2,3,0,1]")
        cm = cm * _vop(rs + sk_eps, "v_rcp_f32")
        cs = _dpp_add(_dpp_add(cm, "row_ror:8"), "row_ror:4") + sk_eps
        cm = cm * _vop(cs, "v_rcp_f32")
    tl.store(comb_out_ptr + t * 16 + lane, cm, mask=lane < 16)


@triton.jit
def _gates_norm_kernel(
    part_ptr,  # (S, T, 32) fp32 partials of aiter's ASM seam kernel
    part_ts,
    part_ss,
    scale_ptr,  # (3,) fp32
    base_ptr,  # (24,) fp32
    w32_ptr,  # (H/2,) int32 view of the norm weight
    x132_ptr,  # (T, H/2) int32 view of the ASM seam kernel's BF16 collapse
    norm_ptr,  # (T, H) FP8                               [TOKEN_QUANT]
    norm32_ptr,  # (T, H/2) int32 view of the BF16 norm   [not TOKEN_QUANT]
    qscale_ptr,  # (T,) fp32                              [TOKEN_QUANT]
    post_out_ptr,  # (T, 4) fp32
    comb_out_ptr,  # (T, 4, 4) fp32
    pre_out_ptr,  # (T, 4) fp32
    T,
    inv_k,
    rms_eps,
    pre_eps,
    sk_eps,
    post_mult,
    inv_fp8_max,
    H: tl.constexpr,
    NS: tl.constexpr,
    SK_ITERS: tl.constexpr,
    TOKEN_QUANT: tl.constexpr,
    NORM_EPS: tl.constexpr,
):
    """Waves 0..T-1: the gates of row pid; waves T..2T-1: the RMSNorm of
    row pid - T."""
    pid = tl.program_id(0)
    lane = tl.arange(0, 64)
    if pid < T:
        _gates(
            pid.to(tl.int64),
            lane,
            part_ptr,
            part_ts,
            part_ss,
            scale_ptr,
            base_ptr,
            post_out_ptr,
            comb_out_ptr,
            pre_out_ptr,
            inv_k,
            rms_eps,
            pre_eps,
            sk_eps,
            post_mult,
            NS=NS,
            SK_ITERS=SK_ITERS,
        )
    else:
        _norm_exact(
            (pid - T).to(tl.int64),
            lane,
            x132_ptr,
            w32_ptr,
            norm_ptr,
            norm32_ptr,
            qscale_ptr,
            inv_fp8_max,
            H=H,
            NORM_EPS=NORM_EPS,
            TOKEN_QUANT=TOKEN_QUANT,
        )


# ------------------------------------------------------------------ host


@functools.cache
def _f32(x):
    """x rounded to FP32, as a Python float (an FP32 kernel argument)."""
    return struct.unpack("f", struct.pack("f", x))[0]


def finish_gates_norm(
    part,
    x1,
    hc_scale,
    hc_base,
    norm_weight,
    norm,
    qscale,
    post_out,
    comb_out,
    next_pre,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    norm_eps,
):
    t, h = x1.shape
    per_token = qscale is not None
    norm32 = (x1 if per_token else norm).view(torch.int32)
    inv_fp8_max = _f32(1 / torch.finfo(norm.dtype).max) if per_token else 1.0
    _gates_norm_kernel[(2 * t,)](
        part,
        32,
        t * 32,
        hc_scale,
        hc_base,
        norm_weight.view(torch.int32),
        x1.view(torch.int32),
        norm,
        norm32,
        qscale if per_token else post_out,
        post_out,
        comb_out,
        next_pre,
        t,
        _f32(1.0 / (4 * h)),
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        inv_fp8_max,
        H=h,
        NS=part.shape[0],
        SK_ITERS=int(sinkhorn_repeat),
        TOKEN_QUANT=per_token,
        NORM_EPS=float(norm_eps),
        num_warps=1,
        enable_fp_fusion=False,
    )
