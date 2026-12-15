# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import contextlib
import itertools
import json
import sys
from pathlib import Path

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, checkAllclose, perftest, run_perftest

# smoothquant_fwd / moe_smoothquant_fwd are served by the HIP kernels of
# module_quant. Those take a row length that is a multiple of 4 and at most 8192.
MAX_COLS = 8192
YSCALE_RTOL = 1e-5
I8_SENTINEL = -128  # the kernels write [-127, 127]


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


def _quant_max(qdtype):
    return 127.0 if qdtype == dtypes.i8 else torch.finfo(qdtype).max


def _fill_sentinel(out_bytes, yscale, qdtype):
    """Unwritten output is visible: int8 gets a value the kernels never write,
    fp8 gets NaN, and so does the scale."""
    if qdtype == dtypes.i8:
        out_bytes.fill_(I8_SENTINEL)
    else:
        out_bytes.view(qdtype).fill_(float("nan"))
    yscale.fill_(float("nan"))


def _is_sentinel(t, qdtype):
    return (t == I8_SENTINEL) if qdtype == dtypes.i8 else t.view(qdtype).isnan()


def _check_quant(name, q, yscale, ref):
    """``q`` and ``yscale`` quantize the fp32 ``ref`` (rows along the last dim)
    with one scale per row, ``max|row| / quant max``. int8: the kernel truncates
    ``ref / yscale`` towards zero, so an element is within one step of the
    reference quotient (1 plus the fp32 error: the reference may be just above
    an integer and the kernel's quotient just below it). fp8: it rounds, so an
    element is within one fp8 step of torch's rounding. Every element is
    checked; returns checkAllclose's mismatch fraction (asserted zero) and the
    maximum error."""
    qdtype = q.dtype
    ref = ref.reshape(-1, ref.shape[-1])
    q = q.reshape(ref.shape)
    yscale = yscale.reshape(-1, 1)
    assert yscale.isfinite().all(), f"{name}: yscale has unwritten or non-finite rows"
    ref_scale = ref.abs().amax(-1, keepdim=True) / _quant_max(qdtype)
    scale_err = ((yscale - ref_scale).abs() / ref_scale).max().item()
    assert scale_err <= YSCALE_RTOL, f"{name}: yscale off by {scale_err:.3g} (relative)"
    ref_q = ref / ref_scale
    assert not _is_sentinel(q, qdtype).any(), f"{name}: unwritten elements"
    out = q.to(dtypes.fp32)
    if qdtype == dtypes.i8:
        # Truncated, not rounded: never further from zero than the reference.
        beyond = ((out - ref_q) * ref_q.sign() - YSCALE_RTOL * ref_q.abs()).max().item()
        assert beyond <= 0, f"{name}: |q| exceeds |ref / yscale| by {beyond:.4g}"
        target, rtol, atol = ref_q, YSCALE_RTOL, 1.0 + YSCALE_RTOL
    else:
        target = ref_q.to(qdtype).to(dtypes.fp32)
        rtol, atol = 1 / 8 + YSCALE_RTOL, torch.finfo(qdtype).smallest_normal / 8
    err = checkAllclose(target, out, rtol=rtol, atol=atol, msg=f"{name}: ")
    assert err == 0, f"{name}: {err:.2%} of elements more than one step off"
    return err, (out - target).abs().max().item()


def _assert_no_ck():
    """The module of the CK smoothquant kernels (module_smoothquant) was not
    loaded, and the JIT build configuration no longer has it."""
    loaded = [name for name in sys.modules if name.endswith("module_smoothquant")]
    assert not loaded, f"module_smoothquant was loaded: {loaded}"
    config = Path(aiter.__file__).parent / "jit" / "optCompilerConfig.json"
    assert "module_smoothquant" not in json.loads(
        config.read_text()
    ), "the JIT build configuration still has module_smoothquant"


def _raises(exc, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc as e:
        return str(e)
    raise AssertionError(f"{fn.__name__} did not raise {exc.__name__}")


def _rand(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=dtypes.fp32, device="cuda").to(dtype)


@benchmark()
def test_smoothquant_fwd(dtype, m, n, quant_dtype, out_pad, seed=0):
    """smoothquant_fwd against the fp32 torch reference. ``out`` is the first
    n columns of the first m rows of a sentinel-filled buffer that is ``out_pad``
    columns wider and one row longer, so its rows are padded as in the int8
    fused MoE call (out_pad=0: contiguous) and any write outside it shows."""
    x = _rand((m, n), dtype, seed)
    xscale = _rand((n,), dtypes.fp32, seed + 1)
    ref = x.to(dtypes.fp32) * xscale
    buf = torch.empty((m + 1, n + out_pad), dtype=dtypes.i8, device="cuda")
    out_bytes = buf[:m, :n]
    out = out_bytes.view(quant_dtype)
    yscale_buf = torch.empty((m + 1, 1), dtype=dtypes.fp32, device="cuda")
    yscale = yscale_buf[:m]

    def call():
        aiter.smoothquant_fwd(out, x, xscale, yscale)
        return out, yscale

    candidates = {"smoothquant_fwd": call}
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        # refilled per candidate: a value left by another one must not pass
        _fill_sentinel(buf, yscale_buf, quant_dtype)
        (q, ys), us = run_perftest(fn)
        err, max_abs = _check_quant(name, q, ys, ref)
        assert _is_sentinel(
            buf[m], quant_dtype
        ).all(), f"{name}: wrote past the last row"
        assert _is_sentinel(
            buf[:, n:], quant_dtype
        ).all(), f"{name}: wrote into the row padding"
        assert yscale_buf[m].isnan().all(), f"{name}: wrote past the last scale"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = 2 * m * n / us / 1e6
        nbytes = m * n * (x.element_size() + 1 + 4) + m * 4
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
        ret[f"{name} max_abs"] = max_abs
    return ret


@benchmark()
def test_moe_smoothquant_fwd(dtype, m, n, quant_dtype, topk, expert, seed=0):
    """moe_smoothquant_fwd against the fp32 torch reference: slot k of token t
    is ``input[t] * x_scale[topk_ids[t, k]]``, written to row ``k * m + t``."""
    x = _rand((m, n), dtype, seed)
    xscale = _rand((expert, n), dtypes.fp32, seed + 1)
    g = torch.Generator(device="cuda").manual_seed(seed + 2)
    topk_ids = torch.randint(
        0, expert, (m, topk), generator=g, dtype=dtypes.i32, device="cuda"
    )
    # [topk, m, n]
    ref = x.to(dtypes.fp32).unsqueeze(0) * xscale[topk_ids.long().t()]
    rows = topk * m
    buf = torch.empty((rows + 1, n), dtype=dtypes.i8, device="cuda")
    out = buf[:rows].view(quant_dtype)
    yscale_buf = torch.empty((rows + 1, 1), dtype=dtypes.fp32, device="cuda")
    yscale = yscale_buf[:rows]

    def call():
        aiter.moe_smoothquant_fwd(out, x, xscale, topk_ids, yscale)
        return out, yscale

    candidates = {"moe_smoothquant_fwd": call}
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        _fill_sentinel(buf, yscale_buf, quant_dtype)
        (q, ys), us = run_perftest(fn)
        err, max_abs = _check_quant(name, q, ys, ref)
        assert _is_sentinel(
            buf[rows], quant_dtype
        ).all(), f"{name}: wrote past the last row"
        assert yscale_buf[rows].isnan().all(), f"{name}: wrote past the last scale"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = 2 * rows * n / us / 1e6
        nbytes = m * n * x.element_size() + rows * n * (1 + 4) + rows * 4
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
        ret[f"{name} max_abs"] = max_abs
    return ret


def test_smoothquant_hip_backend():
    """Both interfaces run the HIP kernel of module_quant: the same bytes as
    a direct call of the HIP op they forward to, and the HIP result on an
    all-zero row (a tiny positive scale and zeros; the CK kernels gave scale
    0 and -128). smoothquant_fwd also quantizes to fp8 when ``out`` is fp8."""
    m, n, topk, expert = 6, 256, 3, 8
    for dtype, qdtype in itertools.product(
        [dtypes.fp16, dtypes.bf16], [dtypes.i8, dtypes.fp8]
    ):
        x = _rand((m, n), dtype, 3)
        x[2] = 0
        xscale = _rand((expert, n), dtypes.fp32, 4)
        topk_ids = torch.arange(m * topk, dtype=dtypes.i32, device="cuda").view(m, topk)
        topk_ids %= expert

        def outputs(rows, qdtype=qdtype):
            out = torch.empty((rows, n), dtype=dtypes.i8, device="cuda")
            ys = torch.empty((rows, 1), dtype=dtypes.fp32, device="cuda")
            _fill_sentinel(out, ys, qdtype)
            return out.view(qdtype), out, ys

        q, q_bytes, ys = outputs(m)
        aiter.smoothquant_fwd(q, x, xscale[0], ys)
        d, d_bytes, ds = outputs(m)
        aiter.smooth_per_token_scaled_quant(d, x, ds, xscale[0])
        assert torch.equal(q_bytes, d_bytes) and torch.equal(ys, ds)
        assert (q[2].float() == 0).all(), "all-zero row: output is not zero"
        assert 0 < ys[2].item() < 1e-9, f"all-zero row: yscale {ys[2].item()}"
        keep = [r for r in range(m) if r != 2]
        _check_quant(
            "smoothquant_fwd", q[keep], ys[keep], (x.float() * xscale[0])[keep]
        )

        q, q_bytes, ys = outputs(topk * m)
        aiter.moe_smoothquant_fwd(q, x, xscale, topk_ids, ys)
        d, d_bytes, ds = outputs(topk * m)
        aiter.smooth_per_token_scaled_quant(
            d.view(topk, m, n).transpose(0, 1),
            x.view(m, 1, n).expand(-1, topk, -1),
            ds,
            xscale,
            topk_ids,
        )
        assert torch.equal(q_bytes, d_bytes) and torch.equal(ys, ds)
        # and as the v1 op, which walks the slots of a token in turn
        d, d_bytes, ds = outputs(topk * m)
        aiter.moe_smooth_per_token_scaled_quant_v1(
            d, x, ds, xscale, topk_ids, transpose_out=True
        )
        assert torch.equal(q_bytes, d_bytes) and torch.equal(ys, ds)
        zero_rows = [k * m + 2 for k in range(topk)]
        assert (q[zero_rows].float() == 0).all(), "all-zero token: output is not zero"
        assert ((ys[zero_rows] > 0) & (ys[zero_rows] < 1e-9)).all()
        keep = [r for r in range(topk * m) if r not in zero_rows]
        ref = (x.float().unsqueeze(0) * xscale[topk_ids.long().t()]).reshape(-1, n)
        _check_quant("moe_smoothquant_fwd", q[keep], ys[keep], ref[keep])
    assert any(name.endswith("module_quant") for name in sys.modules)
    _assert_no_ck()


def test_moe_v1_wide_topk():
    """moe_smooth_per_token_scaled_quant_v1, the HIP op of the balanced fused
    MoE path, with more expert slots than one wave holds: with and without the
    expert hash, in both output orders, and with negative expert ids (slots
    the kernel skips) in the first wave and after it."""
    m, n, topk, expert = 5, 256, 150, 40
    skipped = [3, 64, 100, 149]
    for dtype in [dtypes.fp16, dtypes.bf16]:
        x = _rand((m, n), dtype, 7)
        xscale = _rand((expert, n), dtypes.fp32, 8)
        g = torch.Generator(device="cuda").manual_seed(9)
        topk_ids = torch.randint(
            0, expert, (m, topk), generator=g, dtype=dtypes.i32, device="cuda"
        )
        topk_ids[:, skipped] = -1
        # hash: expert id -> row of xscale (a permutation, so not the identity)
        perm = torch.randperm(expert, generator=g, device="cuda")
        hash_map = perm.to(dtypes.i32)
        ids = topk_ids.long().clamp_min(0)
        written = torch.ones((m, topk), dtype=torch.bool, device="cuda")
        written[:, skipped] = False
        for qdtype, use_hash, transpose in itertools.product(
            [dtypes.i8, dtypes.fp8], [False, True], [False, True]
        ):
            rows_scale = xscale[perm[ids]] if use_hash else xscale[ids]
            ref = x.float().unsqueeze(1) * rows_scale  # [m, topk, n]
            keep = written
            if transpose:
                ref, keep = ref.transpose(0, 1), written.t()
            ref, keep = ref.reshape(-1, n), keep.reshape(-1)
            out = torch.empty((topk * m + 1, n), dtype=dtypes.i8, device="cuda")
            ys = torch.empty((topk * m + 1, 1), dtype=dtypes.fp32, device="cuda")
            _fill_sentinel(out, ys, qdtype)
            aiter.moe_smooth_per_token_scaled_quant_v1(
                out[:-1].view(qdtype),
                x,
                ys[:-1],
                xscale,
                topk_ids,
                smooth_scale_map_hash=hash_map if use_hash else None,
                transpose_out=transpose,
            )
            name = f"v1 {dtype} {qdtype} hash={use_hash} transpose={transpose}"
            _check_quant(name, out[:-1][keep].view(qdtype), ys[:-1][keep], ref[keep])
            untouched = torch.cat([out[:-1][~keep], out[-1:]])
            assert _is_sentinel(untouched, qdtype).all(), f"{name}: skipped row written"
            assert ys[:-1][~keep].isnan().all() and ys[-1].isnan().all(), name


def test_smoothquant_shapes():
    """Like the CK kernels they replaced, the interfaces take ``input`` as
    numel / n rows whatever its shape and write only the rows they need of an
    ``out`` / ``y_scale`` that may be larger. Buffers too small for the result,
    or laid out so that it cannot be written, raise ValueError untouched."""
    n, topk, expert = 64, 3, 8
    rows = topk * 6  # of the moe cases: 6 tokens
    xscale = _rand((expert, n), dtypes.fp32, 11)

    def buffers(rows, qdtype, pad=0):
        buf = torch.empty((rows, n + pad), dtype=dtypes.i8, device="cuda")
        ys = torch.empty((rows, 1), dtype=dtypes.fp32, device="cuda")
        _fill_sentinel(buf, ys, qdtype)
        return buf, ys

    for dtype, qdtype in itertools.product(
        [dtypes.fp16, dtypes.bf16], [dtypes.i8, dtypes.fp8]
    ):
        x = _rand((6, n), dtype, 10)
        ref = x.float() * xscale[0]
        # (input shape, out as a view of a [8, n + pad] buffer, pad)
        for shape, view, pad in [
            ((2, 3, n), lambda b: b[:6], 0),
            ((2, 1, 3, n), lambda b: b[:6], 0),
            ((6, n), lambda b: b, 0),  # two rows more than needed
            ((6, n), lambda b: b.view(2, 4, n), 0),
            ((6, 1, n), lambda b: b[:6, None, :n], 16),  # padded [6, 1, n]
            ((6, n), lambda b: b[:, :n], 16),  # padded, two rows more
            ((6, n), lambda b: b, 16),  # the whole wider buffer
            ((6, n), lambda b: b.view(2, 4, n + 16), 16),
        ]:
            buf, ys = buffers(8, qdtype, pad)
            aiter.smoothquant_fwd(view(buf).view(qdtype), x.view(shape), xscale[0], ys)
            name = f"smoothquant_fwd {shape} pad={pad}"
            _check_quant(name, buf[:6, :n].view(qdtype), ys[:6], ref)
            assert _is_sentinel(buf[6:], qdtype).all(), name
            assert _is_sentinel(buf[:, n:], qdtype).all() and ys[6:].isnan().all(), name
        x1 = x[0].contiguous()  # one row given as [n]
        buf, ys = buffers(2, qdtype)
        aiter.smoothquant_fwd(buf[:1].view(qdtype), x1, xscale[0], ys.view(-1)[:1])
        _check_quant("smoothquant_fwd [n]", buf[:1].view(qdtype), ys[:1], ref[:1])
        assert _is_sentinel(buf[1], qdtype).all() and ys[1].isnan().all()

        # moe: 6 tokens, topk ids taken as a non-contiguous slice
        wide = torch.arange(6 * 2 * topk, dtype=dtypes.i32, device="cuda")
        topk_ids = (wide.view(6, 2 * topk) * 5 % expert)[:, ::2]
        assert not topk_ids.is_contiguous()
        ref = (x.float().unsqueeze(0) * xscale[topk_ids.long().t()]).reshape(-1, n)
        for shape, view, ids in [
            ((6, n), lambda b: b, topk_ids),  # two rows more than needed
            ((2, 3, n), lambda b: b[:rows].view(6, topk, n), topk_ids),
            ((6, 1, n), lambda b: b[:rows].view(-1), topk_ids.unsqueeze(-1)),
        ]:
            buf, ys = buffers(rows + 2, qdtype)
            aiter.moe_smoothquant_fwd(
                view(buf).view(qdtype), x.view(shape), xscale, ids, ys
            )
            name = f"moe_smoothquant_fwd {shape}"
            _check_quant(name, buf[:rows].view(qdtype), ys[:rows], ref)
            assert _is_sentinel(buf[rows:], qdtype).all() and ys[rows:].isnan().all()

        # nothing to write, or nowhere to write it
        buf, ys = buffers(rows + 2, qdtype, 16)
        q = buf.view(qdtype)
        empty_ids = topk_ids[:, :0]
        aiter.moe_smoothquant_fwd(q[:, :n], x, xscale, empty_ids, ys)
        sq, moe = aiter.smoothquant_fwd, aiter.moe_smoothquant_fwd
        ids = topk_ids.contiguous()
        cont = torch.empty((rows, n), dtype=dtypes.i8, device="cuda").view(qdtype)
        for args, what in [
            ((sq, q[:5, :n], x, xscale[0], ys), "out must hold 6 rows"),
            ((sq, q[:6, ::2], x, xscale[0], ys), "out must hold 6 rows"),
            ((sq, q[:6, :n], x, xscale[0], ys[:5]), "y_scale must hold 6"),
            ((moe, cont[: rows - 1], x, xscale, ids, ys), f"out must hold {rows} rows"),
            ((moe, q[:rows, :n], x, xscale, ids, ys), "out must be contiguous"),
            ((moe, cont, x, xscale, ids, ys[: rows - 1]), f"y_scale must hold {rows}"),
            ((moe, cont, x, xscale, ids.view(-1), ys), "topk_ids must be [6, topk]"),
            ((moe, cont, x, xscale, ids[:5], ys), "topk_ids must be [6, topk]"),
        ]:
            msg = _raises(ValueError, *args)
            assert what in msg, msg
        torch.cuda.synchronize()
        assert _is_sentinel(buf, qdtype).all() and ys.isnan().all()


def test_smoothquant_strides():
    """The kernel walks its operands as dense memory: a strided ``input`` or
    ``x_scale`` gives the result of its contiguous copy, and an ``out`` whose
    row elements are not adjacent, a strided ``y_scale`` or an ``x_scale``
    shorter than a row raises ValueError untouched."""
    m, n, topk, expert = 8, 256, 2, 4
    sq, moe = aiter.smoothquant_fwd, aiter.moe_smoothquant_fwd
    for dtype, qdtype in itertools.product(
        [dtypes.fp16, dtypes.bf16], [dtypes.i8, dtypes.fp8]
    ):
        x = _rand((m, n), dtype, 20)
        xscale = _rand((expert, n), dtypes.fp32, 21)
        ids = torch.arange(m * topk, dtype=dtypes.i32, device="cuda").view(m, topk)
        ids = ids % expert
        x_t = x.t().contiguous().t()
        x_step = torch.stack([x, -x], dim=-1).view(m, 2 * n)[:, ::2]
        xs_step = torch.stack([xscale, -xscale], dim=-1).view(expert, 2 * n)[:, ::2]
        x_pad = torch.cat([x, -x[:, :16]], dim=-1)[:, :n]  # rows n + 16 apart
        x_rows = torch.stack([x, -x], dim=1).view(2 * m, n)[::2]  # rows 2n apart
        assert not (x_t.is_contiguous() or x_step.is_contiguous())
        assert not (x_pad.is_contiguous() or x_rows.is_contiguous())
        assert not xs_step.is_contiguous() and not xs_step[0].is_contiguous()
        ref = x.float() * xscale[0]
        moe_ref = (x.float().unsqueeze(0) * xscale[ids.long().t()]).reshape(-1, n)
        for what, xi, xs in [
            ("transposed input", x_t, xscale),
            ("input [:, ::2]", x_step, xscale),
            ("input [:, :n] of wider rows", x_pad, xscale),
            ("input [::2]", x_rows, xscale),
            ("x_scale [:, ::2]", x, xs_step),
        ]:
            buf, ys = _tier_buffers(m, n, qdtype)
            sq(buf[:-1].view(qdtype), xi, xs[0], ys[:-1])
            _check_tier(f"smoothquant_fwd {what}", buf, ys, qdtype, ref)
            buf, ys = _tier_buffers(m * topk, n, qdtype)
            moe(buf[:-1].view(qdtype), xi, xs, ids, ys[:-1])
            _check_tier(f"moe_smoothquant_fwd {what}", buf, ys, qdtype, moe_ref)

        rows = m * topk
        buf = torch.empty((rows, 2 * n), dtype=dtypes.i8, device="cuda")
        ys = torch.empty((rows, 2), dtype=dtypes.fp32, device="cuda")
        _fill_sentinel(buf, ys, qdtype)
        q = buf.view(qdtype)
        q_t = q.view(2 * n, rows).t()[:, :n]  # [rows, n] with stride (1, rows)
        yc = ys.view(-1)
        for args, what in [
            ((sq, q_t[:m], x, xscale[0], yc), "out must hold 8 rows"),
            ((sq, q[:m, ::2], x, xscale[0], yc), "out must hold 8 rows"),
            ((sq, q[:m, :n], x, xscale[0], ys[:m, :1]), "y_scale must be contiguous"),
            ((sq, q[:m, :n], x, xscale[0, : n - 4], yc), f"x_scale must hold {n}"),
            ((moe, q.view(-1, n), x, xscale[0, :1], ids, yc), f"x_scale must hold {n}"),
            ((moe, q_t, x, xscale, ids, yc), f"out must hold {rows} rows"),
            ((moe, q[:, ::2], x, xscale, ids, yc), f"out must hold {rows} rows"),
            ((moe, q[:, :n], x, xscale, ids, yc), "out must be contiguous"),
            ((moe, q.view(-1, n), x, xscale, ids, ys[:, :1]), "y_scale must be contig"),
        ]:
            msg = _raises(ValueError, *args)
            assert what in msg, msg
        torch.cuda.synchronize()
        assert _is_sentinel(buf, qdtype).all() and ys.isnan().all()


def test_smoothquant_other_device():
    """Tensors on a device that is not the current one are quantized on their
    own device's current stream; skipped with a single GPU."""
    if torch.cuda.device_count() < 2:
        return
    m, n, topk, expert = 4, 128, 2, 4
    dev = torch.device("cuda:1")
    assert torch.cuda.current_device() == 0
    x = _rand((m, n), dtypes.bf16, 30).to(dev)
    xscale = _rand((expert, n), dtypes.fp32, 31).to(dev)
    ids = (torch.arange(m * topk, dtype=dtypes.i32, device=dev) % expert).view(m, topk)
    ref = x.float() * xscale[0]
    moe_ref = (x.float().unsqueeze(0) * xscale[ids.long().t()]).reshape(-1, n)
    side = {d: torch.cuda.Stream(device=d) for d in (0, 1)}
    # default streams, then a non-default current stream on either device
    for cur0, cur1 in [(None, None), (side[0], None), (None, side[1])]:
        for qdtype in (dtypes.i8, dtypes.fp8):
            out = torch.zeros((m * topk, n), dtype=qdtype, device=dev)
            ys = torch.zeros((m * topk, 1), dtype=dtypes.fp32, device=dev)
            with contextlib.ExitStack() as stack:
                if cur1 is not None:  # makes cuda:1 current, so switch back
                    stack.enter_context(torch.cuda.stream(cur1))
                    stack.enter_context(torch.cuda.device(0))
                if cur0 is not None:
                    stack.enter_context(torch.cuda.stream(cur0))
                assert torch.cuda.current_device() == 0
                aiter.smoothquant_fwd(out[:m], x, xscale[0], ys[:m])
                torch.cuda.synchronize(dev)
                _check_quant("smoothquant_fwd on cuda:1", out[:m], ys[:m], ref)
                aiter.moe_smoothquant_fwd(out, x, xscale, ids, ys)
                torch.cuda.synchronize(dev)
                _check_quant("moe_smoothquant_fwd on cuda:1", out, ys, moe_ref)
                assert torch.cuda.current_device() == 0


def test_smoothquant_dtype_errors():
    """A dtype outside what the interfaces serve (input fp16 / bf16, out
    int8 / fp8) raises RuntimeError, as the CK kernels did for the input and
    for the moe output, before any kernel runs: nothing is written."""
    m, n, topk, expert = 3, 64, 2, 4
    xscale = _rand((expert, n), dtypes.fp32, 6)
    topk_ids = torch.zeros((m, topk), dtype=dtypes.i32, device="cuda")
    cases = [
        (d, dtypes.i8) for d in (dtypes.fp32, torch.float64, dtypes.i8, dtypes.i32)
    ]
    cases += [
        (dtypes.bf16, d)
        for d in (torch.uint8, torch.int16, dtypes.fp16, dtypes.bf16, dtypes.fp32)
    ]
    for in_dtype, out_dtype in cases:
        x = _rand((m, n), dtypes.fp32, 5).to(in_dtype)
        ys = torch.full((topk * m, 1), float("nan"), dtype=dtypes.fp32, device="cuda")
        out = torch.full((topk * m, n), 77, dtype=out_dtype, device="cuda")
        msg = _raises(
            RuntimeError, aiter.smoothquant_fwd, out[:m], x, xscale[0], ys[:m]
        )
        assert "smoothquant_fwd" in msg, msg
        msg = _raises(
            RuntimeError, aiter.moe_smoothquant_fwd, out, x, xscale, topk_ids, ys
        )
        assert "moe_smoothquant_fwd" in msg, msg
        torch.cuda.synchronize()
        assert (out == 77).all() and ys.isnan().all(), (in_dtype, out_dtype)

    # x_scale and y_scale are fp32 and topk_ids is int32: the kernels read and
    # write them as such whatever their dtype, so anything else is refused.
    x = _rand((m, n), dtypes.bf16, 5)
    for which, bad in itertools.product(
        ["x_scale", "y_scale", "topk_ids"],
        [dtypes.fp16, dtypes.bf16, torch.float64, torch.int64, torch.int16],
    ):
        if which == "topk_ids" and not bad.is_floating_point:
            bad = {torch.int64: torch.int64, torch.int16: torch.uint8}[bad]
        xs = xscale.to(bad) if which == "x_scale" else xscale
        ids = topk_ids.to(bad) if which == "topk_ids" else topk_ids
        # at least the bytes the kernel would write, so an unchecked call
        # cannot write outside the tensor
        ys = torch.full(
            (2 * topk * m, 1),
            5,
            dtype=bad if which == "y_scale" else dtypes.fp32,
            device="cuda",
        )
        out = torch.full((topk * m, n), I8_SENTINEL, dtype=dtypes.i8, device="cuda")
        if which != "topk_ids":
            msg = _raises(
                RuntimeError, aiter.smoothquant_fwd, out[:m], x, xs[0], ys[:m]
            )
            assert which in msg, msg
        msg = _raises(
            RuntimeError, aiter.moe_smoothquant_fwd, out, x, xs, ids, ys[: topk * m]
        )
        assert which in msg, msg
        torch.cuda.synchronize()
        assert (out == I8_SENTINEL).all() and (ys == 5).all(), (which, bad)


def test_smoothquant_empty():
    """No rows: both interfaces return without writing anything."""
    n, topk, expert = 64, 2, 4
    xscale = _rand((expert, n), dtypes.fp32, 6)
    for dtype, qdtype in itertools.product(
        [dtypes.fp16, dtypes.bf16], [dtypes.i8, dtypes.fp8]
    ):
        x = torch.empty((0, n), dtype=dtype, device="cuda")
        topk_ids = torch.empty((0, topk), dtype=dtypes.i32, device="cuda")
        out = torch.empty((4, n), dtype=dtypes.i8, device="cuda")
        ys = torch.empty((4, 1), dtype=dtypes.fp32, device="cuda")
        _fill_sentinel(out, ys, qdtype)
        aiter.smoothquant_fwd(out[:0].view(qdtype), x, xscale[0], ys[:0])
        aiter.moe_smoothquant_fwd(out[:0].view(qdtype), x, xscale, topk_ids, ys[:0])
        torch.cuda.synchronize()
        assert _is_sentinel(out, qdtype).all() and ys.isnan().all()


def test_smoothquant_unsupported():
    """Row lengths the HIP kernels cannot serve raise ValueError before any
    kernel runs: nothing is written and the process stays alive."""
    m, topk, expert = 3, 2, 4
    for n in [MAX_COLS + 4, 2 * MAX_COLS, 66, 1001, 1002, MAX_COLS - 1]:
        x = _rand((m, n), dtypes.bf16, 5)
        xscale = _rand((expert, n), dtypes.fp32, 6)
        topk_ids = torch.zeros((m, topk), dtype=dtypes.i32, device="cuda")
        for qdtype in [dtypes.i8, dtypes.fp8]:
            out = torch.empty((topk * m + 1, n), dtype=dtypes.i8, device="cuda")
            ys = torch.empty((topk * m + 1, 1), dtype=dtypes.fp32, device="cuda")
            _fill_sentinel(out, ys, qdtype)
            q = out.view(qdtype)
            msg = _raises(
                ValueError, aiter.smoothquant_fwd, q[:m], x, xscale[0], ys[:m]
            )
            assert str(n) in msg, msg
            msg = _raises(
                ValueError,
                aiter.moe_smoothquant_fwd,
                q[:-1],
                x,
                xscale,
                topk_ids,
                ys[:-1],
            )
            assert str(n) in msg, msg
            torch.cuda.synchronize()
            assert _is_sentinel(out, qdtype).all() and ys.isnan().all(), n


# Fixed shapes for the launches smooth_per_token_scaled_quant picks by rows x
# cols (csrc/kernels/quant_kernels.cu, host function): rows side by side for
# cols == 64 (32 rows a group of 256 threads), one-wave groups of 4 / 8 / 12 /
# 16 elements a thread up to cols 256 / 512 / 768 / 1024, 4-wave groups of 8 /
# 16 elements a thread up to cols 2048 / 4096.
#
# The row thresholds of the one-wave and 4-wave groups are multiples of the
# device's compute unit count (CU), not fixed numbers:
#   a group a row     up to 8 * CU rows (12 * CU for cols 516..1024)
#   two rows a group  up to 256 * CU rows (cols 68..512), 64 * CU (516..768),
#                     32 * CU (772..1024); one-wave groups only
#   past that         fewer groups than rows
#                             a group a row   two rows a group
#   256 CUs (gfx950)          2048 / 3072     65536 / 16384 / 8192
#   304 CUs                   2432 / 3648     77824 / 19456 / 9728
#    80 CUs                    640 /  960     20480 /  5120 / 2560
# The rows below are fixed and sit on both sides of each threshold for 256
# and for 304 CUs, in the 2D and the expert map form. With another CU count
# the functions check the same values, but which launch a shape takes moves
# with the thresholds.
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
# (tokens, topk) of moe_smoothquant_fwd: output rows = tokens * topk.
TIER_MOE = {
    64: [(2, 3), (171, 3), (700, 3)],
    68: [
        (1, 4),
        (4, 3),
        (17, 1),
        (683, 3),
        (811, 3),
        (21845, 3),
        (21846, 3),
        (25941, 3),
        (25942, 3),
    ],
    256: [(2, 2), (5, 3), (6, 3), (700, 3), (811, 3)],
    260: [(2, 2), (4, 3), (6, 3), (700, 3), (811, 3), (25942, 3)],
    516: [(1, 3), (3, 4), (9, 2), (1100, 3), (1217, 3)],
    768: [(2, 2), (6, 3), (1100, 3), (1217, 3), (5462, 3), (6486, 3)],
    772: [(1, 4), (5, 3), (6, 3), (683, 3), (1100, 3), (1217, 3), (2731, 3), (3243, 3)],
    1024: [(4, 4), (6, 3), (1100, 3), (1217, 3)],
    1028: [(1, 4), (6, 3), (682, 3), (683, 3), (811, 3)],
    2052: [(4, 3), (682, 3), (811, 3)],
    4096: [(4, 4), (6, 3), (40, 3)],
}
TIER_DTYPES = list(
    itertools.product([dtypes.fp16, dtypes.bf16], [dtypes.i8, dtypes.fp8])
)


def _tier_buffers(rows, n, qdtype, pad=0):
    """A sentinel-filled int8 buffer one row longer and ``pad`` columns wider
    than the result, and a scale buffer one row longer."""
    buf = torch.empty((rows + 1, n + pad), dtype=dtypes.i8, device="cuda")
    ys = torch.empty((rows + 1, 1), dtype=dtypes.fp32, device="cuda")
    _fill_sentinel(buf, ys, qdtype)
    return buf, ys


def _check_tier(name, buf, ys, qdtype, ref, skipped=None):
    """After one call on ``_tier_buffers``: the rows not ``skipped`` quantize
    the fp32 ``ref`` ([rows, n]); skipped rows (negative expert id), the row
    padding, the extra row and their scales still hold the sentinel."""
    rows, n = ref.shape
    out = buf[:rows, :n]
    if skipped is None:
        _check_quant(name, out.view(qdtype), ys[:rows], ref)
    else:
        keep = ~skipped
        _check_quant(name, out[keep].view(qdtype), ys[:rows][keep], ref[keep])
        assert _is_sentinel(out[skipped], qdtype).all(), f"{name}: skipped row written"
        assert ys[:rows][skipped].isnan().all(), f"{name}: skipped scale written"
    assert _is_sentinel(buf[rows], qdtype).all(), f"{name}: wrote past the last row"
    assert _is_sentinel(buf[:, n:], qdtype).all(), f"{name}: wrote into the row padding"
    assert ys[rows].isnan().all(), f"{name}: wrote past the last scale"


def _tier_ids(shape, expert, seed, negative):
    """Expert ids; with ``negative`` about a third of the slots, the first and
    the last among them, get id -1 (rows the kernel skips), the second not.
    Returns the ids and the skipped slots."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.randint(0, expert, shape, generator=g, dtype=dtypes.i32, device="cuda")
    skip = torch.zeros(shape, dtype=torch.bool, device="cuda")
    if negative:
        skip = torch.rand(shape, generator=g, device="cuda") < 0.3
        skip.view(-1)[0] = True
        skip.view(-1)[-1] = True
        skip.view(-1)[1] = False
        ids[skip] = -1
    return ids, skip


def _moe_tier_case(name, x, xscale, qdtype, topk, negative):
    """moe_smoothquant_fwd of ``x`` ([tokens, n]) on sentinel-filled buffers
    against the fp32 reference, with or without negative expert ids."""
    m, n = x.shape
    ids, skip = _tier_ids((m, topk), xscale.shape[0], 23, negative)
    # [topk, m, n]: row k * m + t
    ref = x.float().unsqueeze(0) * xscale[ids.long().clamp_min(0).t()]
    buf, ys = _tier_buffers(topk * m, n, qdtype)
    aiter.moe_smoothquant_fwd(buf[:-1].view(qdtype), x, xscale, ids, ys[:-1])
    _check_tier(
        f"{name} negative={negative}",
        buf,
        ys,
        qdtype,
        ref.reshape(-1, n),
        skip.t().reshape(-1) if negative else None,
    )


def test_smoothquant_tiers_2d():
    """smoothquant_fwd on TIER_ROWS_2D against the fp32 reference, with
    contiguous and (up to 600 rows) padded output rows."""
    for n, l_rows in TIER_ROWS_2D.items():
        xscale = _rand((n,), dtypes.fp32, 11)
        for m, (dtype, qdtype) in itertools.product(l_rows, TIER_DTYPES):
            x = _rand((m, n), dtype, 12)
            ref = x.float() * xscale
            for pad in (0, 4) if m <= 600 else (0,):
                buf, ys = _tier_buffers(m, n, qdtype, pad)
                aiter.smoothquant_fwd(buf[:m, :n].view(qdtype), x, xscale, ys[:m])
                name = f"smoothquant_fwd {dtype} {qdtype} [{m}, {n}] pad={pad}"
                _check_tier(name, buf, ys, qdtype, ref)


def test_smoothquant_tiers_moe():
    """moe_smoothquant_fwd on TIER_MOE against the fp32 reference, without and
    with negative expert ids: every kernel that takes an expert map skips those
    rows in its own way, and their output and scale must stay untouched."""
    expert = 8
    for n, l_shape in TIER_MOE.items():
        xscale = _rand((expert, n), dtypes.fp32, 21)
        for (m, topk), (dtype, qdtype) in itertools.product(l_shape, TIER_DTYPES):
            x = _rand((m, n), dtype, 22)
            name = f"moe_smoothquant_fwd {dtype} {qdtype} [{m}, {topk}, {n}]"
            for negative in (False, True):
                _moe_tier_case(name, x, xscale, qdtype, topk, negative)


def test_smoothquant_tier_fallbacks():
    """Calls the short-row kernels with packed arguments cannot take, which
    then go to a kernel without those limits: more smooth scale rows than 16
    bits hold (cols == 64), input row strides past 16 and past 8 bits, a 3D
    input without an expert map, and an output with dims 0 and 1 swapped. Also
    enable_ps = False, which keeps a thread group for every row: same bytes."""
    for dtype, qdtype in TIER_DTYPES:
        # cols == 64 with 65537 smooth scale rows
        xscale = _rand((65537, 64), dtypes.fp32, 31)
        for m, topk in [(2, 3), (200, 3)]:
            x = _rand((m, 64), dtype, 32)
            name = f"65537 experts {dtype} {qdtype} [{m}, {topk}, 64]"
            _moe_tier_case(name, x, xscale, qdtype, topk, True)
        # input rows 65536 rows apart (4 and 6 output rows), 300 apart (3900)
        for n, step, m, topk in [
            (68, 65536, 2, 2),
            (260, 65536, 2, 3),
            (68, 300, 1300, 3),
            (772, 300, 1300, 3),
        ]:
            x = _rand(((m - 1) * step + 1, n), dtype, 33)[::step]
            xscale = _rand((8, n), dtypes.fp32, 34)
            name = f"input stride {step} {dtype} {qdtype} [{m}, {topk}, {n}]"
            _moe_tier_case(name, x, xscale, qdtype, topk, True)
        # the HIP op itself: input [a, b, n]
        for n, a, b in [
            (64, 3, 2),
            (64, 200, 3),
            (68, 2, 3),
            (260, 5, 3),
            (772, 5, 3),
            (772, 700, 3),
        ]:
            rows = a * b
            x = _rand((a, b, n), dtype, 35)
            xscale = _rand((8, n), dtypes.fp32, 36)
            ids, skip = _tier_ids((a, b), 8, 37, True)
            skip = skip.reshape(-1)
            ref = x.float().reshape(rows, n)
            ref_map = ref * xscale[ids.long().clamp_min(0).reshape(-1)]
            name = f"smooth_per_token_scaled_quant {dtype} {qdtype} [{a}, {b}, {n}]"
            # without a map every row takes the first smooth scale row
            buf, ys = _tier_buffers(rows, n, qdtype)
            aiter.smooth_per_token_scaled_quant(
                buf[:-1].view(qdtype).view(a, b, n), x, ys[:-1], xscale[0]
            )
            _check_tier(f"{name} no map", buf, ys, qdtype, ref * xscale[0])
            # out as [b, a, n]: row and scale i of out are row i of input
            buf, ys = _tier_buffers(rows, n, qdtype)
            aiter.smooth_per_token_scaled_quant(
                buf[:-1].view(qdtype).view(b, a, n), x, ys[:-1], xscale[0]
            )
            _check_tier(f"{name} swapped", buf, ys, qdtype, ref * xscale[0])
            buf, ys = _tier_buffers(rows, n, qdtype)
            aiter.smooth_per_token_scaled_quant(
                buf[:-1].view(qdtype).view(b, a, n), x, ys[:-1], xscale, ids
            )
            _check_tier(f"{name} swapped map", buf, ys, qdtype, ref_map, skip)
            # enable_ps = False: the bytes of the default launch
            for smooth, smooth_map in [(xscale[0], None), (xscale, ids)]:
                ps, ps_ys = _tier_buffers(rows, n, qdtype)
                aiter.smooth_per_token_scaled_quant(
                    ps[:-1].view(qdtype).view(a, b, n),
                    x,
                    ps_ys[:-1],
                    smooth,
                    smooth_map,
                )
                buf, ys = _tier_buffers(rows, n, qdtype)
                aiter.smooth_per_token_scaled_quant(
                    buf[:-1].view(qdtype).view(a, b, n),
                    x,
                    ys[:-1],
                    smooth,
                    smooth_map,
                    enable_ps=False,
                )
                assert torch.equal(buf, ps), f"{name}: enable_ps changes the output"
                assert torch.equal(
                    ys.nan_to_num(-1.0), ps_ys.nan_to_num(-1.0)
                ), f"{name}: enable_ps changes the scales"
                if smooth_map is None:
                    _check_tier(f"{name} no ps", buf, ys, qdtype, ref * xscale[0])
                else:
                    _check_tier(f"{name} no ps map", buf, ys, qdtype, ref_map, skip)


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
            for qtype in [dtypes.i8, dtypes.fp8][1:]:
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
    parser.add_argument(
        "--fwd-m",
        type=int,
        default=[1, 7, 64, 512],
        nargs="*",
        help="""Rows (tokens) of the smoothquant_fwd / moe_smoothquant_fwd sweep.
    e.g.: --fwd-m 32""",
    )
    parser.add_argument(
        "--fwd-n",
        type=int,
        default=[4, 64, 768, 1000, 4096, 5120, 8192],
        nargs="*",
        help="""Row lengths of the smoothquant_fwd / moe_smoothquant_fwd sweep.
    e.g.: --fwd-n 1024""",
    )
    parser.add_argument(
        "--out-pad",
        type=int,
        default=[0, 128],
        nargs="*",
        help="""Padding columns after each smoothquant_fwd output row.
    e.g.: --out-pad 0""",
    )
    parser.add_argument(
        "--topk",
        type=dtypes.str2tuple,
        default=[(3, 3), (5, 128), (70, 128)],
        nargs="*",
        help="""(topk, experts) of the moe_smoothquant_fwd sweep.
    e.g.: --topk 5,128""",
    )
    args = parser.parse_args()
    if args.dtype is None:
        l_dtype = [dtypes.d_dtypes[key] for key in l_dtype]
    else:
        l_dtype = [dtypes.d_dtypes[args.dtype]]
    test_Smoothquant(l_dtype, args.m, args.n)

    test_smoothquant_hip_backend()
    test_moe_v1_wide_topk()
    test_smoothquant_dtype_errors()
    test_smoothquant_empty()
    test_smoothquant_shapes()
    test_smoothquant_strides()
    test_smoothquant_other_device()
    test_smoothquant_unsupported()
    test_smoothquant_tiers_2d()
    test_smoothquant_tiers_moe()
    test_smoothquant_tier_fallbacks()
    for dtype, qdtype in itertools.product(l_dtype, [dtypes.i8, dtypes.fp8]):
        df = [
            test_smoothquant_fwd(dtype, m, n, qdtype, pad)
            for pad, n, m in itertools.product(args.out_pad, args.fwd_n, args.fwd_m)
        ]
        aiter.logger.info(
            "smoothquant_fwd summary (markdown):\n%s",
            pd.DataFrame(df).to_markdown(index=False),
        )
        df = [
            test_moe_smoothquant_fwd(dtype, m, n, qdtype, topk, expert)
            for (topk, expert), n, m in itertools.product(
                args.topk, args.fwd_n, args.fwd_m
            )
        ]
        aiter.logger.info(
            "moe_smoothquant_fwd summary (markdown):\n%s",
            pd.DataFrame(df).to_markdown(index=False),
        )
    _assert_no_ck()
