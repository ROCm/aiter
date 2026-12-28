# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.fused_moe import moe_sorting
from aiter.ops.quant import _smoothquant_fp8_served
from aiter.test_common import benchmark, checkAllclose, perftest

# smoothquant_fwd / moe_smoothquant_fwd are served by the HIP kernels of
# module_quant. Those take a row length that is a multiple of 4 and at most 8192.
MAX_COLS = 8192
YSCALE_RTOL = 1e-5
I8_SENTINEL = -128  # the kernels write [-127, 127]
# fp8 output is tested on the GPUs whose kernel converts to fp8. On the others
# the interfaces must refuse it and only int8 is served.
FP8 = _smoothquant_fp8_served()
QDTYPES = [dtypes.i8, dtypes.fp8] if FP8 else [dtypes.i8]
DTYPES = list(itertools.product([dtypes.fp16, dtypes.bf16], QDTYPES))


@perftest(num_iters=2)
def run_torch(input, x_scale, y_scale_dtype=dtypes.fp32, quant_dtype=dtypes.i8):
    output, y_scale = aiter.pertoken_quant(
        input, x_scale=x_scale, scale_dtype=y_scale_dtype, quant_dtype=quant_dtype
    )
    return output, y_scale


@perftest(num_iters=2)
def run_torch_topk(
    input, x_scale, topk_id, y_scale_dtype=dtypes.fp32, quant_dtype=dtypes.i8
):
    topk = topk_id.shape[-1]
    if input.shape[1] == 1:
        input = input.repeat(1, topk, 1)
    input = input * x_scale[topk_id]
    output, y_scale = aiter.pertoken_quant(
        input, scale_dtype=y_scale_dtype, quant_dtype=quant_dtype
    )
    return output, y_scale


@perftest()
def run_ck(input, x_scale, y_scale_dtype=dtypes.fp32, quant_dtype=dtypes.i8):
    # pad stride
    output = torch.empty_strided(
        input.shape,
        (input.shape[1] + 128, 1),
        dtype=quant_dtype,
        layout=input.layout,
        device=input.device,
    )
    y_scale = torch.empty(input.shape[0], 1, device="cuda", dtype=y_scale_dtype)
    aiter.smoothquant_fwd(output, input, x_scale, y_scale)
    return output, y_scale


@perftest()
def run_ck_moe_smoothquant(
    input, x_scale, topk_id, y_scale_dtype=dtypes.fp32, quant_dtype=dtypes.i8
):
    topk = topk_id.shape[-1]
    # pad stride
    output = torch.empty(
        (input.shape[0], topk, input.shape[-1]),
        dtype=quant_dtype,
        device=input.device,
    )
    y_scale = torch.empty((input.shape[0], topk, 1), device="cuda", dtype=y_scale_dtype)
    aiter.moe_smoothquant_fwd(output, input, x_scale, topk_id, y_scale)
    return output, y_scale


@perftest()
def run_hip(
    input,
    x_scale,
    y_scale_dtype=dtypes.fp32,
    quant_dtype=dtypes.i8,
    topk_id=None,
    transpose_mk=False,
):
    output = torch.empty(
        input.shape,
        dtype=quant_dtype,
        device=input.device,
    )
    if transpose_mk and input.dim() == 3:
        output = output.view(input.shape[1], input.shape[0], -1).transpose(0, 1)
    y_scale = torch.empty((*input.shape[:-1], 1), device="cuda", dtype=y_scale_dtype)
    aiter.smooth_per_token_scaled_quant(
        output, input, y_scale, x_scale, smooth_scale_map=topk_id
    )
    if transpose_mk and input.dim() == 3:
        output = output.transpose(0, 1).view(input.shape)
    return output, y_scale


@benchmark()
def test_Smoothquant_instance(dtype, m, n, xscaleType, quant_dtype=dtypes.i8):
    dim = (m, n)
    input = torch.randn(dim, dtype=dtype, device="cuda")
    xscale = torch.randn(n, dtype=xscaleType, device="cuda")
    (a, yscale_a), _avg_a = run_torch(input, x_scale=xscale, quant_dtype=quant_dtype)
    (b, yscale_b), avg_b = run_ck(input, x_scale=xscale, quant_dtype=quant_dtype)
    (c, yscale_c), avg_c = run_hip(input, x_scale=xscale, quant_dtype=quant_dtype)

    err_b = checkAllclose(a.to(dtypes.fp32), b.to(dtypes.fp32), rtol=0.01, atol=0.01)
    checkAllclose(yscale_a, yscale_b, rtol=1e-3, atol=1e-3)
    err_c = checkAllclose(a.to(dtypes.fp32), c.to(dtypes.fp32), rtol=0.01, atol=0.01)
    checkAllclose(yscale_a, yscale_c, rtol=1e-3, atol=1e-3)
    return {"ck us": avg_b, "err ck": err_b, "hip us": avg_c, "err hip": err_c}


@benchmark()
def test_topK_Smoothquant_instance(
    dtype, m, n, xscaleType, quant_dtype, topk=5, expert=128
):
    dim = (m, topk, n)
    input = torch.randn(dim, dtype=dtype, device="cuda")
    xscale = torch.randn((expert, n), dtype=xscaleType, device="cuda")
    topk_id = torch.randint(0, expert, (m, topk), dtype=dtypes.i32, device="cuda")
    (a, yscale_a), _avg_a = run_torch_topk(
        input, x_scale=xscale, topk_id=topk_id, quant_dtype=quant_dtype
    )
    (c, yscale_c), avg_c = run_hip(
        input, x_scale=xscale, topk_id=topk_id, quant_dtype=quant_dtype
    )

    err_c = checkAllclose(a.to(dtypes.fp32), c.to(dtypes.fp32), rtol=0.01, atol=0.01)
    checkAllclose(yscale_a, yscale_c, rtol=1e-3, atol=1e-3)
    return {"hip us": avg_c, "err hip": err_c}


@benchmark()
def test_moe_Smoothquant_instance(
    dtype, m, n, xscaleType, quant_dtype, topk=3, expert=3
):
    dim = (m, 1, n)
    input = torch.randn(dim, dtype=dtype, device="cuda")
    xscale = torch.randn((expert, n), dtype=xscaleType, device="cuda")
    # topk_id = torch.randint(0, expert, (m, topk), dtype=dtypes.i32, device="cuda")
    topk_id = torch.tensor([list(range(topk))] * m, dtype=dtypes.i32, device="cuda")
    (a, yscale_a), _avg_a = run_torch_topk(
        input, x_scale=xscale, topk_id=topk_id, quant_dtype=quant_dtype
    )
    (b, yscale_b), avg_b = run_hip(
        input.expand(-1, topk, -1),
        x_scale=xscale,
        topk_id=topk_id,
        quant_dtype=quant_dtype,
        transpose_mk=True,
    )
    (c, yscale_c), avg_c = run_ck_moe_smoothquant(
        input, x_scale=xscale, topk_id=topk_id, quant_dtype=quant_dtype
    )

    a = a.transpose(0, 1).contiguous().view(m, topk, -1)
    yscale_a = yscale_a.view(m, topk, 1).transpose(0, 1).contiguous().view(m, topk, -1)

    err_b = checkAllclose(a.to(dtypes.fp32), b.to(dtypes.fp32), rtol=0.01, atol=0.01)
    checkAllclose(yscale_a, yscale_b, rtol=1e-3, atol=1e-3)

    err_c = checkAllclose(a.to(dtypes.fp32), c.to(dtypes.fp32), rtol=0.01, atol=0.01)
    checkAllclose(yscale_a, yscale_c, rtol=1e-3, atol=1e-3)
    return {"hip us": avg_b, "hip err": err_b, "ck us": avg_c, "ckerr": err_c}


def _buffers(rows, n, qdtype, pad=0, scales=1):
    """int8 output bytes one row longer and ``pad`` columns wider than the
    result and a scale buffer one row longer, filled with what the kernels
    never write (int8: -128; fp8 and scales: NaN)."""
    buf = torch.empty((rows + 1, n + pad), dtype=dtypes.i8, device="cuda")
    ys = torch.full((rows + 1, scales), float("nan"), device="cuda")
    if qdtype == dtypes.i8:
        buf.fill_(I8_SENTINEL)
    else:
        buf.view(qdtype).fill_(float("nan"))
    return buf, ys


def _is_sentinel(t, qdtype):
    return (t == I8_SENTINEL) if qdtype == dtypes.i8 else t.view(qdtype).isnan()


def _check_quant(name, q, yscale, ref):
    """``q`` and ``yscale`` quantize every element of the fp32 ``ref`` with one
    scale per row, ``max|row| / quant max``. int8 is truncated towards zero:
    never past the reference quotient and within one step (plus the fp32
    error) of it. fp8 is rounded: within one fp8 step of torch's rounding."""
    qdtype = q.dtype
    ref = ref.reshape(-1, ref.shape[-1])
    q, yscale = q.reshape(ref.shape), yscale.reshape(-1, 1)
    assert yscale.isfinite().all(), f"{name}: yscale has unwritten or non-finite rows"
    assert not _is_sentinel(q, qdtype).any(), f"{name}: unwritten elements"
    qmax = 127.0 if qdtype == dtypes.i8 else torch.finfo(qdtype).max
    ref_scale = ref.abs().amax(-1, keepdim=True) / qmax
    scale_err = ((yscale - ref_scale).abs() / ref_scale).max().item()
    assert scale_err <= YSCALE_RTOL, f"{name}: yscale off by {scale_err:.3g} (relative)"
    ref_q, out = ref / ref_scale, q.to(dtypes.fp32)
    if qdtype == dtypes.i8:
        beyond = ((out - ref_q) * ref_q.sign() - YSCALE_RTOL * ref_q.abs()).max().item()
        assert beyond <= 0, f"{name}: |q| exceeds |ref / yscale| by {beyond:.4g}"
        target, rtol, atol = ref_q, YSCALE_RTOL, 1.0 + YSCALE_RTOL
    else:
        target = ref_q.to(qdtype).to(dtypes.fp32)
        rtol, atol = 1 / 8 + YSCALE_RTOL, torch.finfo(qdtype).smallest_normal / 8
    err = checkAllclose(target, out, rtol=rtol, atol=atol, msg=f"{name}: ")
    assert err == 0, f"{name}: {err:.2%} of elements more than one step off"


def _check(name, buf, ys, qdtype, ref, skipped=None):
    """After a call on ``_buffers``: the rows not ``skipped`` (negative expert
    id) quantize the fp32 ``ref`` ([rows, n]); skipped rows, the row padding,
    the rows past the result and their scales still hold the sentinel."""
    rows, n = ref.shape
    out, keep = buf[:rows, :n], slice(None) if skipped is None else ~skipped
    _check_quant(name, out[keep].view(qdtype), ys[:rows][keep], ref[keep])
    if skipped is not None:
        assert _is_sentinel(out[skipped], qdtype).all(), f"{name}: skipped row written"
        assert ys[:rows][skipped].isnan().all(), f"{name}: skipped scale written"
    assert _is_sentinel(buf[rows:], qdtype).all(), f"{name}: wrote past the last row"
    assert _is_sentinel(buf[:, n:], qdtype).all(), f"{name}: wrote into the row padding"
    assert ys[rows:].isnan().all(), f"{name}: wrote past the last scale"


def _same(name, got, want):
    """Two (output bytes, scales) of ``_buffers`` hold the same bytes."""
    assert torch.equal(got[0], want[0]), f"{name}: output differs"
    assert torch.equal(got[1].nan_to_num(-1.0), want[1].nan_to_num(-1.0)), name


def _refuse(exc, *cases):
    """Every (part of the message, fn, *args) of ``cases`` raises ``exc``."""
    for what, fn, *args in cases:
        try:
            fn(*args)
        except exc as e:
            assert what in str(e), str(e)
        else:
            raise AssertionError(f"{fn.__name__}: no {exc.__name__} for {what}")
    torch.cuda.synchronize()


def _rand(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=dtypes.fp32, device="cuda").to(dtype)


def _ids(shape, expert, seed, negative=False):
    """Expert ids and the slots given id -1 (rows the kernels skip): with
    ``negative`` about a third, the first and the last but not the second."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.randint(0, expert, shape, generator=g, dtype=dtypes.i32, device="cuda")
    skip = torch.zeros(shape, dtype=torch.bool, device="cuda")
    if negative:
        skip = torch.rand(shape, generator=g, device="cuda") < 0.3
        skip.view(-1)[[0, -1]] = True
        skip.view(-1)[1] = False
        ids[skip] = -1
    return ids, skip


def _moe_ref(x, xscale, ids):
    """fp32 reference of moe_smoothquant_fwd for ``x`` [tokens, n]: row
    ``k * tokens + t`` is ``x[t] * xscale[ids[t, k]]``."""
    ref = x.float().unsqueeze(0) * xscale[ids.long().clamp_min(0).t()]
    return ref.reshape(-1, x.shape[-1])


def _sq_case(name, x, xscale, qdtype, pad):
    """smoothquant_fwd of ``x`` ([m, n]) against the fp32 reference, into
    output rows padded by ``pad`` columns as in the int8 fused MoE call."""
    m, n = x.shape
    buf, ys = _buffers(m, n, qdtype, pad)
    aiter.smoothquant_fwd(buf[:m, :n].view(qdtype), x, xscale, ys[:m])
    name = f"smoothquant_fwd {name} pad={pad}"
    _check(name, buf, ys, qdtype, x.float() * xscale)


def _moe_case(name, x, xscale, qdtype, topk, negative):
    """moe_smoothquant_fwd of ``x`` ([tokens, n]) against the fp32 reference,
    with or without negative expert ids."""
    m, n = x.shape
    ids, skip = _ids((m, topk), xscale.shape[0], 23, negative)
    buf, ys = _buffers(topk * m, n, qdtype)
    aiter.moe_smoothquant_fwd(buf[:-1].view(qdtype), x, xscale, ids, ys[:-1])
    skipped = skip.t().reshape(-1) if negative else None
    name = f"moe_smoothquant_fwd {name} topk={topk} negative={negative}"
    _check(name, buf, ys, qdtype, _moe_ref(x, xscale, ids), skipped)


def test_moe_v1_wide_topk():
    """moe_smooth_per_token_scaled_quant_v1, the HIP op of the balanced fused
    MoE path, with more expert slots than one wave holds: with and without the
    expert hash, in both output orders, and with negative expert ids (slots
    the kernel skips) in the first wave and after it."""
    m, n, topk, expert = 5, 256, 150, 40
    v1 = aiter.moe_smooth_per_token_scaled_quant_v1
    for dtype in [dtypes.fp16, dtypes.bf16]:
        x = _rand((m, n), dtype, 7)
        xscale = _rand((expert, n), dtypes.fp32, 8)
        ids, _ = _ids((m, topk), expert, 9)
        ids[:, [3, 64, 100, 149]] = -1
        # hash: expert id -> row of xscale (a permutation, so not the identity)
        g = torch.Generator(device="cuda").manual_seed(10)
        perm = torch.randperm(expert, generator=g, device="cuda")
        l_ids = ids.long().clamp_min(0)
        for qdtype, use_hash, transpose in itertools.product(
            QDTYPES, [False, True], [False, True]
        ):
            ref = x.float().unsqueeze(1) * xscale[perm[l_ids] if use_hash else l_ids]
            skip = ids < 0  # [m, topk], as ref
            if transpose:
                ref, skip = ref.transpose(0, 1), skip.t()
            kw = {"transpose_out": transpose}
            if use_hash:
                kw["smooth_scale_map_hash"] = perm.to(dtypes.i32)
            buf, ys = _buffers(topk * m, n, qdtype)
            v1(buf[:-1].view(qdtype), x, ys[:-1], xscale, ids, **kw)
            name = f"v1 {dtype} {qdtype} hash={use_hash} transpose={transpose}"
            _check(name, buf, ys, qdtype, ref.reshape(-1, n), skip.reshape(-1))


def test_moe_smooth_quant_non_contiguous_inputs():
    """Strided topk_ids, expert hash and smooth scales quantize as their
    contiguous copies, in the kernels that read the ids and in the one that
    reads the sort."""
    m, n, topk, expert = 6, 64, 3, 8
    x = _rand((m, n), dtypes.bf16, 12)
    scale_view = _rand((2 * expert, n), dtypes.fp32, 13)[::2]
    xscale = scale_view.contiguous()
    ids_view = _ids((m, 2 * topk), expert, 14)[0][:, ::2]
    ids = ids_view.contiguous()
    g = torch.Generator(device="cuda").manual_seed(15)
    perm = torch.randperm(2 * expert, generator=g, device="cuda") % expert
    hash_view = perm.to(dtypes.i32)[::2]
    expert_hash = hash_view.contiguous()
    ref = _moe_ref(x, xscale, expert_hash[ids.long()])
    for balanced, (name, scale_arg, ids_arg, hash_arg) in itertools.product(
        [False, True],
        [
            ("topk_ids", xscale, ids_view, expert_hash),
            ("local_expert_hash", xscale, ids, hash_view),
            ("smooth_scale", scale_view, ids, expert_hash),
        ],
    ):
        buf, ys = _buffers(topk * m, n, dtypes.i8)
        aiter.moe_smooth_per_token_scaled_quant(
            buf[:-1],
            x,
            ys[:-1],
            scale_arg,
            ids_arg,
            None,  # the sort outputs are for the path without a hash
            None,
            None,
            32,
            hash_arg,
            transpose_out=True,
            is_balanced=balanced,
        )
        _check(f"strided {name} balanced={balanced}", buf, ys, dtypes.i8, ref)

    outs = []
    sorted_ids, _, sorted_experts, valid, _ = moe_sorting(
        ids, ids.float(), expert, n, dtypes.bf16
    )
    for scale_arg in (xscale, scale_view):
        outs.append(_buffers(topk * m, n, dtypes.i8))
        aiter.moe_smooth_per_token_scaled_quant(
            outs[-1][0][:-1],
            x,
            outs[-1][1][:-1],
            scale_arg,
            ids,
            sorted_ids,
            sorted_experts,
            valid,
            32,
            transpose_out=True,
        )
    assert not _is_sentinel(outs[0][0][:-1], dtypes.i8).all()
    _same("strided smooth_scale without a hash", outs[1], outs[0])


def test_smoothquant_layouts():
    """Like the CK kernels they replaced, the interfaces take ``input`` as
    numel / n rows whatever its shape and write only the rows they need of an
    ``out`` / ``y_scale`` that may be larger; a strided ``input`` or
    ``x_scale`` gives the result of its contiguous copy. Buffers too small, an
    ``out`` whose row elements are not adjacent or whose rows overlap, a
    strided ``y_scale``, an ``x_scale`` shorter than a row and, for
    moe_smoothquant_fwd, one that is not [experts, n] / [experts, 1, n] or a
    ``topk_ids`` that is not [tokens, topk] raise ValueError untouched. So do
    2^31 rows or more (the kernel counts its rows in 32 bits)."""
    m, n, topk, expert = 6, 64, 3, 8
    rows = topk * m
    sq, moe = aiter.smoothquant_fwd, aiter.moe_smoothquant_fwd
    for dtype, qdtype in DTYPES:
        x = _rand((m, n), dtype, 10)
        xscale = _rand((expert, n), dtypes.fp32, 11)
        xs0, ref = xscale[0], x.float() * xscale[0]
        wide = torch.arange(m * 2 * topk, dtype=dtypes.i32, device="cuda")
        ids = (wide.view(m, 2 * topk) * 5 % expert)[:, ::2]  # not contiguous
        xs_step = torch.stack([xscale, -xscale], -1).view(expert, 2 * n)[:, ::2]
        strided = [  # (what, input, x_scale): the values of x and xscale
            ("transposed input", x.t().contiguous().t(), xscale),
            ("input [:, ::2]", torch.stack([x, -x], -1).view(m, 2 * n)[:, ::2], xscale),
            ("input of wider rows", torch.cat([x, -x[:, :16]], -1)[:, :n], xscale),
            ("input [::2]", torch.stack([x, -x], 1).view(2 * m, n)[::2], xscale),
            ("x_scale [:, ::2]", x, xs_step),
        ]
        for _, xi, xs in strided:
            assert not (xi.is_contiguous() and xs[0].is_contiguous())

        # smoothquant_fwd: (what, input, x_scale, out of an [8, n + pad] buffer, pad)
        cases = [
            ((2, 3, n), lambda b: b[:m], 0),
            ((2, 1, 3, n), lambda b: b[:m], 0),
            ((6, n), lambda b: b, 0),  # two rows more than needed
            ((6, n), lambda b: b.view(2, 4, n), 0),
            ((6, 1, n), lambda b: b[:m, None, :n], 16),  # padded [6, 1, n]
            ((6, n), lambda b: b[:, :n], 16),  # padded, two rows more
            ((6, n), lambda b: b, 16),  # the whole wider buffer
            ((6, n), lambda b: b.view(2, 4, n + 16), 16),
        ]
        cases = [(shape, x.view(shape), xs0, view, pad) for shape, view, pad in cases]
        cases += [(what, xi, xs[0], lambda b: b[:m], 0) for what, xi, xs in strided]
        for what, xi, xs, view, pad in cases:
            buf, ys = _buffers(m + 1, n, qdtype, pad)
            sq(view(buf).view(qdtype), xi, xs, ys)
            _check(f"smoothquant_fwd {what} pad={pad}", buf, ys, qdtype, ref)
        buf, ys = _buffers(1, n, qdtype)  # one row given as [n], out expanded
        sq(buf[0].view(qdtype).expand(1, n), x[0].contiguous(), xs0, ys.view(-1)[:1])
        _check("smoothquant_fwd [n]", buf, ys, qdtype, ref[:1])

        # moe_smoothquant_fwd: (what, input, x_scale, ids, out of a [rows + 2, n] buffer)
        cases = [
            ((6, n), ids, lambda b: b),  # two rows more than needed
            ((2, 3, n), ids, lambda b: b[:rows].view(m, topk, n)),
            ((6, 1, n), ids, lambda b: b[:rows].view(-1)),
        ]
        cases = [(s, x.view(s), xscale, l_ids, view) for s, l_ids, view in cases]
        cases += [(what, xi, xs, ids, lambda b: b[:rows]) for what, xi, xs in strided]
        cases += [
            ("x_scale [expert, 1, n]", x, xscale[:, None], ids, lambda b: b[:rows])
        ]
        ref = _moe_ref(x, xscale, ids)
        for what, xi, xs, l_ids, view in cases:
            buf, ys = _buffers(rows + 1, n, qdtype)
            moe(view(buf).view(qdtype), xi, xs, l_ids, ys)
            _check(f"moe_smoothquant_fwd {what}", buf, ys, qdtype, ref)

        # nothing to write, or nowhere to write it: buf [rows + 2, 2 * n]
        buf, ys = _buffers(rows + 1, n, qdtype, n, 2)
        q, yc = buf.view(qdtype), ys.view(-1)
        q_t = q.view(2 * n, rows + 2).t()[:, :n]  # row elements rows + 2 apart
        q_x = q[:1, :n].expand(rows, n)  # rows that share their memory
        cont = torch.empty((rows, n), dtype=dtypes.i8, device="cuda").view(qdtype)
        xs_narrow, xs_wide = xscale.view(-1, n // 2), xscale.view(-1, 2 * n)
        xs_3d = xscale.view(2, -1, n)  # rows of n, but two to an entry of dim 0
        not_n_wide = f"x_scale must be [experts, {n}]"
        # 2^31 rows and one row fewer, expanded from one row (no memory): the
        # first is refused for its row count, the second only for its out.
        x_31, x_31m = x[:1].expand(2**31, n), x[:1].expand(2**31 - 1, n)
        x_25, ids_25 = x[:1].expand(2**25, n), ids[:1, :1].expand(2**25, 64)
        ids_25m = ids[:1, :1].expand(2**25, 63)
        moe(q[:, :n], x, xscale, ids[:, :0], yc)
        ids = ids.contiguous()
        ids_3d = ids.view(2, topk, m // 2)  # m * topk ids, but not [m, topk]
        _refuse(
            ValueError,
            ("out must hold 6 rows", sq, q[:5, :n], x, xs0, yc),
            ("out must hold 6 rows", sq, q[:m, ::2], x, xs0, yc),
            ("out must hold 6 rows", sq, q_t[:m], x, xs0, yc),
            ("out must hold 6 rows", sq, q_x[:m], x, xs0, yc),
            ("out must hold 6 rows", sq, q[:1].expand(m, 2 * n), x, xs0, yc),
            ("y_scale must hold 6", sq, q[:m, :n], x, xs0, yc[:5]),
            ("y_scale must be contiguous", sq, q[:m, :n], x, xs0, ys[:m, :1]),
            (f"x_scale must hold {n}", sq, q[:m, :n], x, xs0[: n - 4], yc),
            (f"out must hold {rows} rows", moe, cont[:-1], x, xscale, ids, yc),
            (f"out must hold {rows} rows", moe, q[:, ::2], x, xscale, ids, yc),
            (f"out must hold {rows} rows", moe, q_t, x, xscale, ids, yc),
            (f"out must hold {rows} rows", moe, q_x, x, xscale, ids, yc),
            ("out must be contiguous", moe, q[:rows, :n], x, xscale, ids, yc),
            (f"y_scale must hold {rows}", moe, cont, x, xscale, ids, yc[: rows - 1]),
            ("y_scale must be contiguous", moe, cont, x, xscale, ids, ys[:rows, :1]),
            (f"x_scale must hold {n}", moe, cont, x, xs0[:1], ids, yc),
            (not_n_wide, moe, cont, x, xs_narrow, ids, yc),
            (not_n_wide, moe, cont, x, xs_wide, ids, yc),
            (not_n_wide, moe, cont, x, xs_3d, ids, yc),
            (not_n_wide, moe, cont, x, xs0, ids, yc),
            ("at most 2^31 - 1 rows", sq, q[:m, :n], x_31, xs0, yc),
            ("out must hold 2147483647 rows", sq, q[:m, :n], x_31m, xs0, yc),
            ("at most 2^31 - 1 rows", moe, cont, x_25, xscale, ids_25, yc),
            ("out must hold 2113929216 rows", moe, cont, x_25, xscale, ids_25m, yc),
            ("topk_ids must be [6, topk]", moe, cont, x, xscale, ids.view(-1), yc),
            ("topk_ids must be [6, topk]", moe, cont, x, xscale, ids[:5], yc),
            ("topk_ids must be [6, topk]", moe, cont, x, xscale, ids[..., None], yc),
            ("topk_ids must be [6, topk]", moe, cont, x, xscale, ids_3d, yc),
        )
        assert _is_sentinel(buf, qdtype).all() and ys.isnan().all()


def test_smoothquant_refused():
    """What the HIP kernels cannot serve is refused before any kernel runs,
    with nothing written. RuntimeError: an input that is not fp16 / bf16, an
    out that is not int8 or (see FP8) fp8, an x_scale / y_scale that is not
    fp32, ids that are not int32 (the kernels read and write them as such).
    ValueError: a row length not a multiple of 4 or past MAX_COLS. No rows: no
    write."""
    m, topk, expert = 3, 2, 4
    rows = topk * m
    sq, moe = aiter.smoothquant_fwd, aiter.moe_smoothquant_fwd
    bf16, i8, fp32, i32 = dtypes.bf16, dtypes.i8, dtypes.fp32, dtypes.i32

    def refused(exc, what, n=64, x=bf16, out=i8, xs=fp32, ys=fp32, ids=i32):
        # Both interfaces raise exc naming what (None: themselves).
        x = _rand((m, n), fp32, 5).to(x)
        xs = _rand((expert, n), fp32, 6).to(xs)
        ids = torch.zeros((m, topk), dtype=ids, device="cuda")
        base_dtype = i8 if out == dtypes.fp8 else out
        base = torch.full((rows, n), 77, dtype=base_dtype, device="cuda")
        out = base.view(out)
        # twice the scales a call writes: an unchecked one stays in the tensor
        ys = torch.full((2 * rows, 1), 5, dtype=ys, device="cuda")
        cases = [(what or "moe_smoothquant_fwd", moe, out, x, xs, ids, ys[:rows])]
        if what != "topk_ids":
            cases += [(what or "smoothquant_fwd", sq, out[:m], x, xs[0], ys[:m])]
        _refuse(exc, *cases)
        assert (base == 77).all() and (ys == 5).all(), (exc, what, n)

    for d in (fp32, torch.float64, i8, i32):
        refused(RuntimeError, None, x=d)
    not_out = [torch.uint8, torch.int16, dtypes.fp16, bf16, fp32]
    for d in not_out if FP8 else not_out + [dtypes.fp8]:
        refused(RuntimeError, None, out=d)
    for d in (dtypes.fp16, bf16, torch.float64, torch.int64, torch.int16):
        refused(RuntimeError, "x_scale", xs=d)
        refused(RuntimeError, "y_scale", ys=d)
    for d in (dtypes.fp16, bf16, torch.float64, torch.int64, torch.uint8):
        refused(RuntimeError, "topk_ids", ids=d)
    for n in [MAX_COLS + 4, 2 * MAX_COLS, 66, 1001, 1002, MAX_COLS - 1]:
        for qdtype in QDTYPES:
            refused(ValueError, str(n), n=n, out=qdtype)

    xscale = _rand((expert, 64), fp32, 6)
    ids = torch.empty((0, topk), dtype=i32, device="cuda")
    for dtype, qdtype in DTYPES:
        x = torch.empty((0, 64), dtype=dtype, device="cuda")
        buf, ys = _buffers(3, 64, qdtype)
        sq(buf[:0].view(qdtype), x, xscale[0], ys[:0])
        moe(buf[:0].view(qdtype), x, xscale, ids, ys[:0])
        torch.cuda.synchronize()
        assert _is_sentinel(buf, qdtype).all() and ys.isnan().all()


def test_smoothquant_devices():
    """The kernel runs on the GPU of ``input`` and reads every argument as
    memory of that GPU: an argument on the CPU, or on another GPU when there
    is one, raises RuntimeError with nothing written. All arguments on a GPU
    that is not the current one give the bytes of the current GPU."""
    m, n, topk, expert = 3, 64, 2, 4
    rows = topk * m
    sq, moe = aiter.smoothquant_fwd, aiter.moe_smoothquant_fwd

    def arguments(device):
        ids, _ = _ids((m, topk), expert, 7)
        return {
            "out": torch.full((rows, n), 77, dtype=dtypes.i8, device=device),
            "input": _rand((m, n), dtypes.bf16, 5).to(device),
            "x_scale": _rand((expert, n), dtypes.fp32, 6).to(device),
            "topk_ids": ids.to(device),
            "y_scale": torch.full((rows,), 5.0, device=device),
        }

    def run(a, fn):
        if fn is moe:
            moe(a["out"], a["input"], a["x_scale"], a["topk_ids"], a["y_scale"])
        else:
            sq(a["out"][:m], a["input"], a["x_scale"][0], a["y_scale"][:m])

    others = ["cpu"] + (["cuda:1"] if torch.cuda.device_count() > 1 else [])
    for device in others:
        a = arguments("cuda:0")
        moved = [{k: a[k].to(device)} for k in a]
        if device == "cpu":
            moved += [{k: v.cpu() for k, v in a.items()}]  # no GPU at all
        for there in moved:
            b = {**a, **there}
            cases = [("same GPU", run, b, moe)]
            if list(there) != ["topk_ids"]:
                cases += [("same GPU", run, b, sq)]
            _refuse(RuntimeError, *cases)
            for c in (a, b):
                assert (c["out"] == 77).all() and (c["y_scale"] == 5).all(), there
    if len(others) > 1:
        for fn in (sq, moe):
            want, got = arguments("cuda:0"), arguments("cuda:1")
            run(want, fn)
            run(got, fn)
            for k in ("out", "y_scale"):
                assert torch.equal(got[k].cpu(), want[k].cpu()), (fn.__name__, k)
            assert (want["out"][: m if fn is sq else rows] != 77).any()


def test_smoothquant_rows_of_a_group():
    """Launches that give a thread group of several waves more than one row
    (rows past 8 groups a compute unit; 4 for rows longer than 4096): the
    group reduces one row maximum after the other. Neighbouring rows are 4096x
    apart, so a maximum taken from the row before or after shows in the
    result. For moe_smoothquant_fwd a group holds all slots of a token, some
    of them skipped."""

    def repeated(name, qdtype, ref, fn, args, skipped=None):
        # the first call against the fp32 reference, the later ones against it
        rows, n = ref.shape
        first = None
        for r in range(20):
            buf, ys = _buffers(rows, n, qdtype)
            fn(buf[:rows].view(qdtype), *args, ys[:rows])
            if first is None:
                _check(name, buf, ys, qdtype, ref, skipped)
                first = (buf, ys)
            _same(f"{name} call {r}", (buf, ys), first)

    sq, moe = aiter.smoothquant_fwd, aiter.moe_smoothquant_fwd
    for dtype, qdtype in DTYPES:
        for m, n in [(2500, 2048), (1300, 5120)]:
            big = (torch.arange(m, device="cuda") % 2 * 4095 + 1)[:, None]
            x = (_rand((m, n), dtypes.fp32, 31) * big).to(dtype)
            xs = _rand((n,), dtypes.fp32, 32)
            name = f"rows of a group [{m}, {n}]"
            repeated(name, qdtype, x.float() * xs, sq, (x, xs))
        for m, topk, n in [(2500, 6, 2048), (1300, 6, 5120)]:
            x = _rand((m, n), dtype, 33)
            xs = _rand((16, n), dtypes.fp32, 34)
            xs[1::2] *= 4096.0
            ids, skip = _ids((m, topk), 16, 35, True)
            ids[:, 0::2] &= ~1  # even slots even experts, odd slots odd ones
            ids[:, 1::2] |= 1
            ids[skip] = -1
            name, skipped = f"slots of a group [{m}, {topk}, {n}]", skip.t().reshape(-1)
            repeated(name, qdtype, _moe_ref(x, xs, ids), moe, (x, xs, ids), skipped)


# Fixed shapes for the launches smooth_per_token_scaled_quant picks by rows x
# cols (host function in csrc/kernels/quant_kernels.cu): rows side by side for
# cols == 64, one-wave groups up to cols 1024, 4-wave groups up to cols 4096.
# The row thresholds are multiples of the device's compute unit count (CU): a
# group a row up to 8 * CU rows (12 * CU for cols 516..1024), then two rows a
# group up to 256 * CU (cols 68..512), 64 * CU (516..768) or 32 * CU
# (772..1024), then fewer groups than rows. The rows below sit on both sides
# of each threshold for 256 and for 304 CUs; with another CU count the same
# values are checked, but which launch a shape takes moves with the thresholds.
TIER_ROWS_2D = {
    64: [1, 5, 128, 513, 2049],
    68: [4, 17, 65, 128, 2048, 2049, 2432, 2433, 65536, 65537, 77824, 77825],
    256: [4, 17, 128, 2048, 2049, 2432, 2433],
    260: [4, 17, 65, 2049, 2432, 2433, 77825],
    512: [5, 17, 2049, 2433],
    516: [4, 17, 129, 3072, 3073, 3648, 3649],
    768: [5, 16, 65, 3073, 3649, 16384, 16385, 19456, 19457],
    772: [4, 17, 2048, 3072, 3073, 3648, 3649],
    1024: [4, 17, 128, 3073, 3649, 8192, 8193, 9728, 9729],
    1028: [4, 17, 65, 2048, 2049, 2432, 2433],
    2048: [5, 17, 2048, 2433],
    2052: [5, 17, 2048, 2049, 2432, 2433],
    4096: [5, 17, 128],
    4100: [5, 17],
}
# moe_smoothquant_fwd: tokens with topk 3, or (tokens, topk); output rows are
# tokens * topk.
TIER_MOE = {
    64: [(2, 3), 171, 700],
    68: [(1, 4), 4, (17, 1), 683, 811, 21845, 21846, 25941, 25942],
    256: [(2, 2), 5, 6, 700, 811],
    260: [(2, 2), 4, 6, 700, 811, 25942],
    516: [1, (3, 4), (9, 2), 1100, 1217],
    768: [(2, 2), 6, 1100, 1217, 5462, 6486],
    772: [(1, 4), 5, 6, 683, 1100, 1217, 2731, 3243],
    1024: [(4, 4), 6, 1100, 1217],
    1028: [(1, 4), 6, 682, 683, 811],
    2052: [4, 682, 811],
    4096: [(4, 4), 6, 40],
}


def test_smoothquant_shapes():
    """Both interfaces against the fp32 reference. A sweep of row lengths up
    to MAX_COLS with padded output rows and up to 70 expert slots, then the
    tier shapes: smoothquant_fwd with contiguous and (up to 600 rows) padded
    output rows, moe_smoothquant_fwd without and with negative expert ids,
    which every kernel that takes an expert map skips in its own way."""
    l_n, l_m = [4, 64, 768, 1000, 4096, 5120, MAX_COLS], [1, 7, 64, 512]
    for (dtype, qdtype), n, m in itertools.product(DTYPES, l_n, l_m):
        x = _rand((m, n), dtype, 0)
        xscale = _rand((128, n), dtypes.fp32, 1)
        name = f"{dtype} {qdtype} [{m}, {n}]"
        for pad in (0, 128):
            _sq_case(name, x, xscale[0], qdtype, pad)
        for topk, expert in [(3, 3), (5, 128), (70, 128)]:
            _moe_case(name, x, xscale[:expert], qdtype, topk, False)
    for n, l_rows in TIER_ROWS_2D.items():
        xscale = _rand((n,), dtypes.fp32, 11)
        for m, (dtype, qdtype) in itertools.product(l_rows, DTYPES):
            x = _rand((m, n), dtype, 12)
            for pad in (0, 4) if m <= 600 else (0,):
                _sq_case(f"{dtype} {qdtype} [{m}, {n}]", x, xscale, qdtype, pad)
    for n, l_shape in TIER_MOE.items():
        xscale = _rand((8, n), dtypes.fp32, 21)
        for shape, (dtype, qdtype) in itertools.product(l_shape, DTYPES):
            m, topk = shape if isinstance(shape, tuple) else (shape, 3)
            x = _rand((m, n), dtype, 22)
            name = f"{dtype} {qdtype} [{m}, {n}]"
            for negative in (False, True):
                _moe_case(name, x, xscale, qdtype, topk, negative)


def test_smoothquant_tier_fallbacks():
    """Calls the short-row kernels' packed arguments cannot take go to a kernel
    without those limits: over 65536 smooth scale rows (cols == 64), input row
    strides past 16 and past 8 bits, a 3D input without an expert map, an
    output with dims 0 and 1 swapped. enable_ps = False gives the same bytes."""
    hip = aiter.smooth_per_token_scaled_quant
    # (n, input row stride, tokens, topk): 65536 rows apart, 300 apart
    strided = [(68, 65536, 2, 2), (260, 65536, 2, 3)]
    strided += [(68, 300, 1300, 3), (772, 300, 1300, 3)]
    # input [a, b, n] of the HIP op itself: (n, a, b)
    direct = [(64, 3, 2), (64, 200, 3), (68, 2, 3)]
    direct += [(260, 5, 3), (772, 5, 3), (772, 700, 3)]
    for dtype, qdtype in DTYPES:
        xscale = _rand((65537, 64), dtypes.fp32, 31)
        for m in (2, 200):
            name = f"65537 experts {dtype} {qdtype} [{m}, 64]"
            _moe_case(name, _rand((m, 64), dtype, 32), xscale, qdtype, 3, True)
        for n, step, m, topk in strided:
            x = _rand(((m - 1) * step + 1, n), dtype, 33)[::step]
            name = f"input stride {step} {dtype} {qdtype} [{m}, {n}]"
            _moe_case(name, x, _rand((8, n), dtypes.fp32, 34), qdtype, topk, True)
        for n, a, b in direct:
            x = _rand((a, b, n), dtype, 35)
            xscale = _rand((8, n), dtypes.fp32, 36)
            ids, skip = _ids((a, b), 8, 37, True)
            ref = x.float().reshape(a * b, n)
            ref_map = ref * xscale[ids.long().clamp_min(0).reshape(-1)]
            # Without a map every row takes smooth scale row 0. out swapped to
            # [b, a, n]: row and scale i of out are row i of input.
            for swapped, smap in itertools.product([False, True], [None, ids]):
                smooth, want, skipped = xscale[0], ref * xscale[0], None
                if smap is not None:
                    smooth, want, skipped = xscale, ref_map, skip.reshape(-1)
                shape = (b, a, n) if swapped else (a, b, n)
                name = f"smooth_per_token_scaled_quant {dtype} {qdtype} {shape}"
                got = []
                for ps in (True,) if swapped else (True, False):
                    buf, ys = _buffers(a * b, n, qdtype)
                    out = buf[:-1].view(qdtype).view(shape)
                    hip(out, x, ys[:-1], smooth, smap, enable_ps=ps)
                    _check(f"{name} enable_ps={ps}", buf, ys, qdtype, want, skipped)
                    got.append((buf, ys))
                if not swapped:
                    _same(f"{name}: enable_ps changes the output", *got)


def test_Smoothquant(l_dtype: list, l_m: list, l_n: list):
    print("\nstart Smoothquant test")
    for scaleType in [dtypes.fp32]:
        for dtype in [dtypes.fp16, dtypes.bf16][1:]:
            for qtype in [dtypes.i8]:
                for n in l_n:
                    df = []
                    for m in l_m:
                        ret = test_Smoothquant_instance(
                            dtype, m, n, xscaleType=scaleType, quant_dtype=qtype
                        )
                        df.append(ret)
                    df = pd.DataFrame(df)
                    df_md = df.to_markdown(index=False)
                    aiter.logger.info("Smoothquant summary (markdown):\n%s", df_md)

    print("\nstart topk Smoothquant test")
    for scaleType in [dtypes.fp32]:
        for dtype in [dtypes.fp16, dtypes.bf16][1:]:
            for qtype in QDTYPES[1:]:
                for n in l_n:
                    df = []
                    for m in l_m:
                        ret = test_topK_Smoothquant_instance(
                            dtype, m, n, xscaleType=scaleType, quant_dtype=qtype
                        )
                        df.append(ret)
                    df = pd.DataFrame(df)
                    df_md = df.to_markdown(index=False)
                    aiter.logger.info("Smoothquant_topk summary (markdown):\n%s", df_md)

    print("\nstart moe Smoothquant test")
    for scaleType in [dtypes.fp32]:
        for dtype in [dtypes.fp16, dtypes.bf16][1:]:
            for qtype in [dtypes.i8, dtypes.fp8][:1]:
                for n in l_n:
                    df = []
                    for m in l_m:
                        ret = test_moe_Smoothquant_instance(
                            dtype, m, n, xscaleType=scaleType, quant_dtype=qtype
                        )
                        df.append(ret)
                    df = pd.DataFrame(df)
                    df_md = df.to_markdown(index=False)
                    aiter.logger.info("Smoothquant_moe summary (markdown):\n%s", df_md)


if __name__ == "__main__":
    l_dtype = ["bf16", "fp16"]
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=str,
        choices=l_dtype,
        nargs="?",
        const=None,
        default=None,
        help="""Data type.
    e.g.: -d bf16""",
    )
    parser.add_argument(
        "-m",
        type=int,
        default=[1, 8, 16, 32, 48, 64, 128, 256, 1024],
        nargs="*",
        help="""M of mnk.
    e.g.: -m 32""",
    )
    parser.add_argument(
        "-n",
        type=int,
        default=[5120],
        nargs="*",
        help="""N of mnk.
    e.g.: -n 1024""",
    )
    args = parser.parse_args()
    if args.dtype is None:
        l_dtype = [dtypes.d_dtypes[key] for key in l_dtype]
    else:
        l_dtype = [dtypes.d_dtypes[args.dtype]]
    test_Smoothquant(l_dtype, args.m, args.n)

    test_moe_v1_wide_topk()
    test_moe_smooth_quant_non_contiguous_inputs()
    test_smoothquant_refused()
    test_smoothquant_devices()
    test_smoothquant_layouts()
    test_smoothquant_rows_of_a_group()
    test_smoothquant_shapes()
    test_smoothquant_tier_fallbacks()
