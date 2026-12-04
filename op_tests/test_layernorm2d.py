# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops import norm as aiter_norm
from aiter.test_common import benchmark, checkAllclose, perftest, run_perftest

torch.set_default_device("cuda")

# Architectures the FlyDSL backend serves, and the sweeps are validated on.
FLYDSL_GFX = ["gfx942", "gfx950"]

# Input layouts of the plain interfaces. All but "contiguous" are views the
# FlyDSL kernel cannot read in place.
LAYOUTS = ["contiguous", "row_strided", "col_strided", "permuted"]
# Layouts of the fused interfaces: every tensor argument in that layout, each
# with a row stride of its own. "inplace" is contiguous with residual_out being
# residual_in.
FUSED_LAYOUTS = [*LAYOUTS, "inplace"]

# Relative half-ulp of each dtype, doubled.
RTOL = {dtypes.fp16: 2.0**-10, dtypes.bf16: 2.0**-8}
ATOL = 1e-3
SENTINEL = 1234.0
# Outputs of the smoothquant interfaces: int8 and the architecture's fp8.
QUANT_DTYPES = [dtypes.i8, dtypes.fp8]
# A byte the kernels never write: int8 outputs lie in [-127, 127]; in fp8 it
# is NaN (0x80 in e4m3fnuz, 0x7f in e4m3fn).
QUANT_SENTINEL = {
    dtypes.i8: -128,
    dtypes.fp8: -128 if dtypes.fp8 == torch.float8_e4m3fnuz else 127,
}
# Relative error allowed on a row scale computed in fp32.
YSCALE_RTOL = 2e-4


@perftest()
def run_torch(input, weight, bias, eps, residual=None, x_bias=None):
    if x_bias is not None:
        input = input + x_bias
    if residual is None:
        residual_out = None
        output = F.layer_norm(
            input=input,
            normalized_shape=(input.shape[-1],),
            weight=weight,
            bias=bias,
            eps=eps,
        )
    else:
        residual_out = input + residual
        output = F.layer_norm(
            input=residual_out,
            normalized_shape=(input.shape[-1],),
            weight=weight,
            bias=bias,
            eps=eps,
        )
    return output, residual_out


@perftest()
def run_ck(input, weight, bias, eps, residual=None, x_bias=None):
    if residual is None:
        residual_out = None
        output = aiter.layer_norm(input, weight, bias, eps, x_bias)
        # output = torch.empty_like(input)
        # aiter.layernorm2d_fwd(
        #     output,
        #     input,
        #     weight,
        #     bias,
        #     eps
        # )
    else:
        residual_out = torch.empty_like(input)
        output = torch.empty_like(input)
        aiter.layernorm2d_fwd_with_add(
            output, input, residual, residual_out, weight, bias, eps, x_bias
        )
    return output, residual_out


def test_layernorm2d(dtype, m, n):
    dim = (m, n)
    input = torch.randn(dim, dtype=dtype, device="cuda")
    weight = torch.randn(n, dtype=dtype, device="cuda")
    bias = torch.randn(n, dtype=dtype, device="cuda")
    hidden_stats = torch.randn(m, n * 8, dtype=dtype, device="cuda")
    _q, k, _v = torch.split(hidden_stats, [6 * n, n, n], dim=1)
    input = k
    (a, *_), avg_a = run_torch(input, weight, bias, 1e-5)
    (b, *_), avg_b = run_ck(input, weight, bias, 1e-5)
    msg = f"[perf] dim: {dim!s:<20}, dtype: {dtype}, torch avg: {avg_a:<8.2f} us, ck avg: {avg_b:<8.2f} us, uplift: {avg_a/avg_b-1:<5.1%}"
    checkAllclose(a, b, msg=msg)


def test_layernorm2d_fuseAdd(dtype, m, n):
    dim = (m, n)
    input = torch.randn(dim, dtype=dtype, device="cuda")
    # x_bias = torch.randn(n, dtype=dtype, device="cuda")
    # x_bias = None
    weight = torch.randn(n, dtype=dtype, device="cuda")
    bias = torch.randn(n, dtype=dtype, device="cuda")
    res = torch.randn(dim, dtype=dtype, device="cuda")
    hidden_stats = torch.randn(m, n * 8, dtype=dtype, device="cuda")
    _q, _k, _v = torch.split(hidden_stats, [6 * n, n, n], dim=1)
    # input = k
    (a, res_a, *_), avg_a = run_torch(input, weight, bias, 1e-5, residual=res)
    (b, res_b, *_), avg_b = run_ck(input, weight, bias, 1e-5, residual=res)

    msg = f"[perf] dim: {dim!s:<20}, dtype: {dtype}, torch avg: {avg_a:<8.2f} us, ck avg: {avg_b:<8.2f} us, uplift: {avg_a/avg_b-1:<5.1%}"
    checkAllclose(a, b, atol=0.03, msg=msg)
    checkAllclose(res_a, res_b, msg="res check")


def _guarded(shape, dtype):
    """A random tensor of ``shape`` that is a view between two NaN rows, so a
    read outside it turns the result into NaN."""
    buf = torch.full((shape[0] + 2, *shape[1:]), float("nan"), dtype=dtype)
    buf[1:-1] = torch.randn(shape, dtype=dtype)
    return buf[1:-1]


def _view(shape, dtype, layout, fill, width=8):
    """``(buffer, view)``: a view of ``shape`` in ``layout`` of a buffer filled
    with ``fill``. ``width`` sets the row stride of "row_strided" to
    ``width * N``; "inplace" is laid out like "contiguous"."""
    n = shape[-1]
    rows = math.prod(shape[:-1])
    if layout in ("contiguous", "inplace"):
        buf = torch.full((rows + 2, n), fill, dtype=dtype)
        x = buf[1:-1].view(shape)
    elif layout == "row_strided":
        # The model's k slice of a packed [.., 8n] hidden state.
        buf = torch.full((*shape[:-1], width * n), fill, dtype=dtype)
        x = buf[..., (width - 2) * n : (width - 1) * n]
    elif layout == "col_strided":
        buf = torch.full((*shape[:-1], 2 * n), fill, dtype=dtype)
        x = buf[..., ::2]
    elif layout == "permuted":
        # Dense, but not in row order; needs more than two dimensions.
        buf = torch.full(shape, fill, dtype=dtype).transpose(0, -2).contiguous()
        x = buf.transpose(0, -2)
    else:
        raise ValueError(layout)
    assert x.shape == torch.Size(shape)
    return buf, x


def _untouched(buf, view, fill):
    """Whether every element of ``buf`` outside ``view`` still holds ``fill``."""
    saved = view.clone()
    view.fill_(fill)
    ok = bool((buf.isnan() if math.isnan(fill) else buf == fill).all())
    view.copy_(saved)
    return ok


def _make_input(shape, dtype, layout, width=8):
    """Rows with a distinct mean and scale each, in the requested layout,
    between NaN elements."""
    rows = math.prod(shape[:-1])
    scale = torch.linspace(0.5, 2.0, rows).reshape(*shape[:-1], 1)
    shift = torch.linspace(-1.0, 1.0, rows).reshape(*shape[:-1], 1)
    dense = (_guarded(shape, dtypes.fp32) * scale + shift).to(dtype)
    _, x = _view(shape, dtype, layout, float("nan"), width)
    x.copy_(dense)
    return x


def run_ref(x, weight, bias, eps, x_bias):
    """fp32 reference and the per-element error bound of a ``dtype`` kernel.

    Not timed. As in the CK kernel, x_bias is its first N elements, added to
    every row in fp32, so the bound is the rounding of the output alone.
    """
    n = x.shape[-1]
    x32 = x.to(dtypes.fp32)
    if x_bias is not None:
        x32 = x32 + x_bias.reshape(-1)[:n].to(dtypes.fp32)
    ref = F.layer_norm(x32, (n,), weight.to(dtypes.fp32), bias.to(dtypes.fp32), eps)
    return ref, ATOL + RTOL[x.dtype] * ref.abs()


def _assert_no_ck():
    """The module of the CK layernorm kernels (module_norm) was not loaded,
    and is not left to build."""
    loaded = [name for name in sys.modules if name.endswith("module_norm")]
    assert not loaded, f"the module of the CK layernorm kernels was loaded: {loaded}"
    config = Path(aiter.__file__).parent / "jit" / "optCompilerConfig.json"
    assert "module_norm" not in json.loads(
        config.read_text()
    ), "the JIT build configuration still has module_norm"


def _check_float(name, out, ref, bound):
    """``out`` is within ``bound`` of the fp32 ``ref`` in every element; returns
    checkAllclose's mismatch fraction (asserted zero) and the maximum error."""
    assert out.shape == ref.shape, (out.shape, ref.shape)
    delta = (out.to(dtypes.fp32) - ref).abs()
    # NaN (an unwritten element, a read outside a tensor) compares false.
    excess = (delta - bound).max().item() if delta.numel() else 0.0
    assert excess <= 0, (
        f"{name}: |out - ref| exceeds the bound by {excess:.4g} "
        f"(max |out - ref| {delta.max().item():.4g})"
    )
    err = checkAllclose(ref, out.to(dtypes.fp32), rtol=1e-2, atol=1e-2, msg=f"{name}: ")
    assert err == 0, f"{name}: {err:.2%} of elements outside rtol/atol"
    return err, delta.max().item() if delta.numel() else 0.0


def _raises(exc, fn, *args):
    try:
        fn(*args)
    except exc:
        return
    raise AssertionError(
        f"{fn.__name__} did not raise {exc.__name__} for "
        f"{[(tuple(a.shape), a.dtype) if torch.is_tensor(a) else a for a in args]}"
    )


@benchmark()
def test_layernorm_plain(dtype, shape, layout, x_bias, seed=0):
    """``layer_norm`` and ``layernorm2d_fwd`` against an fp32 torch reference."""
    torch.manual_seed(seed)
    n = shape[-1]
    m = math.prod(shape[:-1])
    eps = 1e-5
    x = _make_input(shape, dtype, layout)
    weight = _guarded((1, n), dtype)[0]
    bias = _guarded((1, n), dtype)[0]
    # x_bias 1 is [N]; 2 is [2, N], of which the kernels use the first row.
    xb = _guarded((x_bias, n), dtype) if x_bias else None
    if x_bias == 1:
        xb = xb[0]
    ref, bound = run_ref(x, weight, bias, eps, xb)
    x_before = x.clone()

    candidates = {
        "layer_norm": lambda: aiter.layer_norm(x, weight, bias, eps, xb),
        "layernorm2d_fwd": lambda: aiter.layernorm2d_fwd(x, weight, bias, eps, xb),
    }
    flops = 7 * m * n
    nbytes = (2 * m * n + 2 * n) * x.element_size()

    ret = {"gfx": get_gfx_runtime()}
    outs = {}
    for name, fn in candidates.items():
        out, us = run_perftest(fn)
        outs[name] = out
        assert out.dtype == dtype, out.dtype
        assert torch.equal(x, x_before), f"{name}: the input was modified"
        err, max_abs = _check_float(name, out, ref, bound)
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
        ret[f"{name} max_abs"] = max_abs
    assert torch.equal(outs["layer_norm"], outs["layernorm2d_fwd"])

    if not aiter_norm._use_triton():
        # The public interfaces allocate their output, so a write outside it
        # is looked for at the launch wrapper: the rows it writes lie between
        # two sentinel rows, and must equal what the interface returned.
        from aiter.ops.flydsl.layernorm import layernorm_rows

        rows = x.reshape(m, n).contiguous()
        buf = torch.full((m + 2, n), SENTINEL, dtype=dtype)
        xb_n = None if xb is None else xb.reshape(-1)[:n]
        layernorm_rows(buf[1:-1], rows, weight, bias, eps, xb_n)
        torch.cuda.synchronize()
        assert torch.equal(buf[1:-1], outs["layer_norm"].reshape(m, n))
        assert (buf[0] == SENTINEL).all() and (
            buf[-1] == SENTINEL
        ).all(), "the kernel wrote outside its output rows"
    return ret


def run_fused_ref(x, residual_in, weight, bias, eps, x_bias):
    """References of the fused interfaces, not timed: ``(residual_out, y, bound)``.

    ``residual_out`` is ``x + x_bias + residual_in`` summed in fp32 in that
    order (x_bias is its first N elements) and rounded to the input dtype; the
    kernels must produce it bit for bit. ``y`` is the fp32 layer norm of that
    rounded sum, or of ``x + x_bias`` in fp32 without a residual, and
    ``bound`` the rounding of ``y`` to the input dtype.
    """
    n = x.shape[-1]
    x32 = x.to(dtypes.fp32)
    if x_bias is not None:
        x32 = x32 + x_bias.reshape(-1)[:n].to(dtypes.fp32)
    residual_out = None
    if residual_in is not None:
        residual_out = (x32 + residual_in.to(dtypes.fp32)).to(x.dtype)
        x32 = residual_out.to(dtypes.fp32)
    y = F.layer_norm(x32, (n,), weight.to(dtypes.fp32), bias.to(dtypes.fp32), eps)
    return residual_out, y, ATOL + RTOL[x.dtype] * y.abs()


@benchmark()
def test_layernorm_fused(dtype, shape, layout, x_bias, seed=0):
    """The fused interfaces against fp32 torch references. Outputs are views of
    buffers filled with a sentinel, so an element left unwritten or written
    outside the view fails."""
    torch.manual_seed(seed)
    n = shape[-1]
    m = math.prod(shape[:-1])
    eps = 1e-5
    nan = float("nan")
    x = _make_input(shape, dtype, layout, width=8)
    res_in = _make_input(shape, dtype, layout, width=4)
    weight = _guarded((1, n), dtype)[0]
    bias = _guarded((1, n), dtype)[0]
    # x_bias 1 is [N]; 2 is [2, N], of which the kernels use the first row.
    xb = _guarded((x_bias, n), dtype) if x_bias else None
    if x_bias == 1:
        xb = xb[0]
    x_before, res_before = x.clone(), res_in.clone()
    ref_res, ref_add, bound_add = run_fused_ref(x, res_in, weight, bias, eps, xb)

    out_buf, out = _view(shape, dtype, layout, nan, width=3)
    if layout == "inplace":
        res_buf, res_out = None, res_in
    else:
        res_buf, res_out = _view(shape, dtype, layout, nan, width=5)

    def with_add():
        if layout == "inplace":
            # Every timed iteration starts from the same residual.
            res_in.copy_(res_before)
        aiter.layernorm2d_fwd_with_add(out, x, res_in, res_out, weight, bias, eps, xb)
        return out, res_out

    def check_residual(name, res):
        if res_buf is not None:
            assert _untouched(res_buf, res_out, nan), f"{name}: wrote outside res"
            assert torch.equal(res_in, res_before), f"{name}: residual_in modified"
        assert torch.equal(res, ref_res), (
            f"{name}: residual_out differs from x + x_bias + residual_in, max "
            f"{(res.to(dtypes.fp32) - ref_res.to(dtypes.fp32)).abs().max().item():.4g}"
        )

    def check_add(name, result):
        assert _untouched(out_buf, out, nan), f"{name}: wrote outside out"
        check_residual(name, result[1])
        return _check_float(name, result[0], ref_add, bound_add)

    # name: (call, check, flops per element, 16-bit-equivalent tensors moved)
    candidates = {"layernorm2d_fwd_with_add": (with_add, check_add, 8, 4)}

    # Smooth quant: an fp32 scale per column in, an fp32 scale per row out;
    # the output is int8 or fp8, held here as bytes between sentinel bytes.
    xscale = _guarded((1, n), dtypes.fp32)[0]
    _, ref_sq, _ = run_fused_ref(x, None, weight, bias, eps, xb)
    ys_buf, yscale = _view((m, 1), dtypes.fp32, "contiguous", nan)
    q_bufs = {}
    for qdtype in QUANT_DTYPES:
        q_buf, q_bytes = _view(shape, dtypes.i8, layout, QUANT_SENTINEL[qdtype], 6)
        q = q_bytes.view(qdtype)
        q_bufs[qdtype] = (q_buf, q_bytes)

        def with_smoothquant(q=q):
            aiter.layernorm2d_fwd_with_smoothquant(
                q, x, xscale, yscale, weight, bias, eps, xb
            )
            return q, yscale

        def with_add_smoothquant(q=q):
            if layout == "inplace":
                res_in.copy_(res_before)
            aiter.layernorm2d_fwd_with_add_smoothquant(
                q, x, res_in, res_out, xscale, yscale, weight, bias, eps, xb
            )
            return q, yscale, res_out

        def check_quant(name, result, ref=ref_sq, qdtype=qdtype):
            q_buf, q_bytes = q_bufs[qdtype]
            assert _untouched(
                q_buf, q_bytes, QUANT_SENTINEL[qdtype]
            ), f"{name}: wrote outside out"
            assert _untouched(ys_buf, yscale, nan), f"{name}: wrote outside yscale"
            return _check_quant(name, result[0], result[1], ref * xscale)

        def check_add_quant(name, result, check_quant=check_quant):
            check_residual(name, result[2])
            return check_quant(name, result, ref_add)

        tag = "" if qdtype == dtypes.i8 else " fp8"
        candidates[f"layernorm2d_fwd_with_smoothquant{tag}"] = (
            with_smoothquant,
            check_quant,
            10,
            1.5,
        )
        candidates[f"layernorm2d_fwd_with_add_smoothquant{tag}"] = (
            with_add_smoothquant,
            check_add_quant,
            11,
            3.5,
        )

    ret = {"gfx": get_gfx_runtime()}
    for name, (fn, check, flops_per_elem, tensors) in candidates.items():
        # The candidates share their outputs: what one wrote must not pass
        # for the next.
        out.fill_(nan)
        for qdtype, (_, q_bytes) in q_bufs.items():
            q_bytes.fill_(QUANT_SENTINEL[qdtype])
        yscale.fill_(nan)
        if res_buf is not None:
            res_out.fill_(nan)
        result, us = run_perftest(fn)
        assert torch.equal(x, x_before), f"{name}: the input was modified"
        err, max_abs = check(name, result)
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops_per_elem * m * n / us / 1e6
        ret[f"{name} TB/s"] = tensors * m * n * x.element_size() / us / 1e6
        ret[f"{name} err"] = err
        ret[f"{name} max_abs"] = max_abs
    return ret


def _check_quant(name, q, yscale, ref):
    """``q`` and ``yscale`` quantize the fp32 ``ref`` with one scale per row,
    ``max|row| / quant max``. int8: the kernels truncate ``ref / yscale``
    towards zero. fp8: they round it, so an element is within one fp8 step
    of torch's rounding of it. Both up to the fp32 error of the scale.
    Returns checkAllclose's mismatch fraction (asserted zero) and the maximum
    error."""
    quant_max = 127.0 if q.dtype == dtypes.i8 else torch.finfo(q.dtype).max
    ref_scale = ref.abs().amax(-1).reshape(-1, 1) / quant_max
    scale_err = ((yscale - ref_scale).abs() / ref_scale).max().item()
    assert scale_err <= YSCALE_RTOL, f"{name}: yscale off by {scale_err:.3g} (relative)"
    ref_q = ref / ref_scale.view(*ref.shape[:-1], 1)
    assert q.shape == ref.shape, (q.shape, ref.shape)
    out = q.to(dtypes.fp32)
    if q.dtype == dtypes.i8:
        assert (q != QUANT_SENTINEL[dtypes.i8]).all(), f"{name}: unwritten elements"
        # Truncated, not rounded: never further from zero than the reference.
        beyond = ((out - ref_q) * ref_q.sign() - YSCALE_RTOL * ref_q.abs()).max().item()
        assert beyond <= 0, f"{name}: |q| exceeds |ref / yscale| by {beyond:.4g}"
        # One truncation step, also where the reference is just above 1 and
        # the kernel's quotient just below it.
        target, rtol, atol = ref_q, YSCALE_RTOL, 1.0 + YSCALE_RTOL
    else:
        # A sentinel byte left in place is NaN and fails the comparison.
        target = ref_q.to(q.dtype).to(dtypes.fp32)
        rtol, atol = 1 / 8 + YSCALE_RTOL, torch.finfo(q.dtype).smallest_normal / 8
    err = checkAllclose(target, out, rtol=rtol, atol=atol, msg=f"{name}: ")
    assert err == 0, f"{name}: {err:.2%} of elements more than one step off"
    return err, (out - target).abs().max().item()


# The names the CK bindings had, now names of the public interfaces.
CK_ALIASES = {
    "layer_norm_ck": "layer_norm",
    "layernorm2d_fwd_ck": "layernorm2d_fwd",
    "layernorm2d_fwd_with_add_ck": "layernorm2d_fwd_with_add",
    "layernorm2d_fwd_with_smoothquant_ck": "layernorm2d_fwd_with_smoothquant",
    "layernorm2d_fwd_with_add_smoothquant_ck": "layernorm2d_fwd_with_add_smoothquant",
}


# The AOT cache, and so the kernel, each interface launches.
FLYDSL_KERNEL = {
    "layer_norm": "layernorm",
    "layernorm2d_fwd": "layernorm",
    "layernorm2d_fwd_with_add": "layernorm_add",
    "layernorm2d_fwd_with_smoothquant": "layernorm_smoothquant",
    "layernorm2d_fwd_with_add_smoothquant": "layernorm_add_smoothquant",
}


def _interface_calls(suffix=""):
    """One small call of every interface (or, with ``suffix="_ck"``, of every
    alias), with and without x_bias and for every output dtype: yields the
    name and what the call wrote."""
    n = 64
    torch.manual_seed(0)
    x = torch.randn(4, n, dtype=dtypes.bf16)
    w = torch.randn(n, dtype=dtypes.bf16)
    xscale = torch.randn(n, dtype=dtypes.fp32)

    def fn(name):
        return getattr(aiter, name + suffix)

    for xb in (None, w):
        yield "layer_norm", (fn("layer_norm")(x, w, w, 1e-5, xb),)
        yield "layernorm2d_fwd", (fn("layernorm2d_fwd")(x, w, w, 1e-5, xb),)
        out, res = torch.empty_like(x), torch.empty_like(x)
        fn("layernorm2d_fwd_with_add")(out, x, x, res, w, w, 1e-5, xb)
        yield "layernorm2d_fwd_with_add", (out, res)
        for qdtype in QUANT_DTYPES:
            q = torch.empty(x.shape, dtype=qdtype)
            ys = torch.empty(4, 1, dtype=dtypes.fp32)
            fn("layernorm2d_fwd_with_smoothquant")(q, x, xscale, ys, w, w, 1e-5, xb)
            yield f"layernorm2d_fwd_with_smoothquant {qdtype}", (q.view(dtypes.i8), ys)
            q, ys, res = torch.empty_like(q), torch.empty_like(ys), torch.empty_like(x)
            fn("layernorm2d_fwd_with_add_smoothquant")(
                q, x, x, res, xscale, ys, w, w, 1e-5, xb
            )
            yield (
                f"layernorm2d_fwd_with_add_smoothquant {qdtype}",
                (q.view(dtypes.i8), ys, res),
            )


def test_flydsl_backend():
    """On the architectures CK served, every layernorm interface launches a
    FlyDSL kernel, one launch per call, and so does its ``*_ck`` name, which
    is the same function and gives the same result."""
    from aiter.ops.flydsl import layernorm as flydsl_layernorm

    launches = []
    run_compiled = flydsl_layernorm._run_compiled

    def counting(*args, **kwargs):
        # The AOT cache a launcher is bound to names its kernel; with the
        # cache disabled the launcher carries no name.
        aot = getattr(args[0], "_aiter_aot", None)
        launches.append(aot.cache.name if aot else None)
        return run_compiled(*args, **kwargs)

    for alias, name in CK_ALIASES.items():
        assert getattr(aiter, alias) is getattr(aiter, name), f"{alias} is not {name}"
        assert getattr(aiter_norm, alias) is getattr(aiter_norm, name), alias

    flydsl_layernorm._run_compiled = counting
    try:
        results = list(_interface_calls())
        aliased = list(_interface_calls("_ck"))
    finally:
        flydsl_layernorm._run_compiled = run_compiled
    # One launch per call, of the kernel of that interface.
    expected = [FLYDSL_KERNEL[name.split()[0]] for name, _ in results]
    assert len(launches) == 2 * len(expected) and all(
        got in (want, None) for got, want in zip(launches, expected * 2, strict=True)
    ), (
        f"FlyDSL launches {launches} for the calls "
        f"{[name for name, _ in results]}, then of their *_ck names"
    )
    for (name, outs), (_, alias_outs) in zip(results, aliased, strict=True):
        for a, b in zip(outs, alias_outs, strict=True):
            assert torch.equal(a, b), f"{name}: the *_ck name gives another result"
    _assert_no_ck()


def test_dtype_errors():
    """Unsupported dtypes raise RuntimeError, as the CK binding did."""
    x = torch.randn(4, 64, dtype=dtypes.bf16)
    w = torch.randn(64, dtype=dtypes.bf16)
    for args in (
        (x.to(dtypes.fp32), w.to(dtypes.fp32), w.to(dtypes.fp32), 1e-5),
        (x, w.to(dtypes.fp16), w, 1e-5),
        (x, w, w.to(dtypes.fp32), 1e-5),
        (x, w, w, 1e-5, w.to(dtypes.fp16)),
    ):
        for fn in (aiter.layer_norm, aiter.layernorm2d_fwd):
            _raises(RuntimeError, fn, *args)


def test_argument_checks():
    """Decided differences from the CK binding: an empty input gives an empty
    output, as torch does (CK failed to launch), and an affine parameter or
    x_bias that does not hold N elements is rejected (CK read N elements
    whatever the tensor held)."""
    n = 64
    x = torch.randn(4, n, dtype=dtypes.bf16)
    w = torch.randn(n, dtype=dtypes.bf16)
    for fn in (aiter.layer_norm, aiter.layernorm2d_fwd):
        out = fn(x[:0], w, w, 1e-5)
        assert out.shape == (0, n) and out.dtype == x.dtype, out.shape
        for args in (
            (x, torch.cat([w, w]), w, 1e-5),
            (x, w, w[: n // 2], 1e-5),
            (x, w, w, 1e-5, w[: n // 2]),
            # Checked for an empty input too.
            (x[:0], w, w, 1e-5, w[: n // 2]),
        ):
            _raises(ValueError, fn, *args)
        # [1, N] parameters are N elements.
        assert torch.equal(fn(x, w[None], w[None], 1e-5), fn(x, w, w, 1e-5))


def test_fused_argument_checks():
    """The fused interfaces reject what the plain ones do: a dtype CK did not
    serve or that differs between tensors raises RuntimeError, a tensor of the
    wrong size ValueError (CK read and wrote by the input's shape whatever
    the tensors held). An empty input writes nothing."""
    n = 64
    bf16, fp16, fp32 = dtypes.bf16, dtypes.fp16, dtypes.fp32
    x = torch.randn(4, n, dtype=bf16)
    w = torch.randn(n, dtype=bf16)
    o = torch.empty_like(x)
    add = aiter.layernorm2d_fwd_with_add
    for args in (
        (o.to(fp32), x.to(fp32), x.to(fp32), o.to(fp32), w.to(fp32), w.to(fp32)),
        (o, x, x, o, w.to(fp16), w),
        (o, x, x, o, w, w.to(fp32)),
        (o, x, x.to(fp16), o, w, w),
        (o, x, x, o.to(fp16), w, w),
        (o.to(fp16), x, x, o, w, w),
        (o, x, x, o, w, w, 1e-5, w.to(fp16)),
    ):
        _raises(RuntimeError, add, *args, *([1e-5] if len(args) == 6 else []))
    for args in (
        (o, x, x, o, torch.cat([w, w]), w, 1e-5),
        (o, x, x, o, w, w[: n // 2], 1e-5),
        (o, x, x, o, w, w, 1e-5, w[: n // 2]),
        (o[:2], x, x, o, w, w, 1e-5),
        (o, x, x[:2], o, w, w, 1e-5),
        (o, x, x, o[:2], w, w, 1e-5),
        # Checked for an empty input too.
        (o[:0], x[:0], x[:0], o[:0], w, w, 1e-5, w[: n // 2]),
    ):
        _raises(ValueError, add, *args)
    out = torch.full_like(x, SENTINEL)
    res = torch.full_like(x, SENTINEL)
    add(out[:0], x[:0], x[:0], res[:0], w, w, 1e-5)
    torch.cuda.synchronize()
    assert (out == SENTINEL).all() and (res == SENTINEL).all()
    # [1, N] parameters are N elements.
    out2, res2 = torch.empty_like(x), torch.empty_like(x)
    add(out, x, x, res, w, w, 1e-5, w)
    add(out2, x, x, res2, w[None], w[None], 1e-5, w[None])
    assert not (out == SENTINEL).any() and not (res == SENTINEL).any()
    assert torch.equal(out, out2) and torch.equal(res, res2)

    # The smoothquant interfaces: fp32 scales, an int8 or fp8 output.
    sq = aiter.layernorm2d_fwd_with_smoothquant
    add_sq = aiter.layernorm2d_fwd_with_add_smoothquant
    xs = torch.randn(n, dtype=fp32)
    ys = torch.empty(4, 1, dtype=fp32)
    other_fp8 = (
        torch.float8_e4m3fn
        if dtypes.fp8 == torch.float8_e4m3fnuz
        else torch.float8_e4m3fnuz
    )
    for qdtype in QUANT_DTYPES:
        q = torch.empty(x.shape, dtype=qdtype)
        for args in (
            (q, x.to(fp32), xs, ys, w.to(fp32), w.to(fp32)),
            (q, x, xs, ys, w.to(fp16), w),
            (q, x, xs.to(bf16), ys, w, w),
            (q, x, xs, ys.to(bf16), w, w),
            (q.to(fp32), x, xs, ys, w, w),
            (q.to(dtype=other_fp8), x, xs, ys, w, w),
            (q, x, xs, ys, w, w, 1e-5, w.to(fp16)),
        ):
            eps = [1e-5] if len(args) == 6 else []
            _raises(RuntimeError, sq, *args, *eps)
            _raises(RuntimeError, add_sq, args[0], args[1], x, o, *args[2:], *eps)
        _raises(RuntimeError, add_sq, q, x, x.to(fp16), o, xs, ys, w, w, 1e-5)
        _raises(RuntimeError, add_sq, q, x, x, o.to(fp16), xs, ys, w, w, 1e-5)
        for args in (
            (q, x, xs[: n // 2], ys, w, w, 1e-5),
            (q, x, xs, ys[:3], w, w, 1e-5),
            (q[:2], x, xs, ys, w, w, 1e-5),
            (q, x, xs, ys, w[: n // 2], w, 1e-5),
            (q, x, xs, ys, w, w, 1e-5, w[: n // 2]),
            (q[:0], x[:0], xs[: n // 2], ys[:0], w, w, 1e-5),
        ):
            _raises(ValueError, sq, *args)
            _raises(
                ValueError, add_sq, args[0], args[1], x[: len(args[1])], o, *args[2:]
            )
        _raises(ValueError, add_sq, q, x, x[:2], o, xs, ys, w, w, 1e-5)
        _raises(ValueError, add_sq, q, x, x, o[:2], xs, ys, w, w, 1e-5)

        # An empty input writes nothing.
        q_bytes = torch.full(x.shape, QUANT_SENTINEL[qdtype], dtype=dtypes.i8)
        q, res = q_bytes.view(qdtype), torch.full_like(x, SENTINEL)
        ys.fill_(SENTINEL)
        sq(q[:0], x[:0], xs, ys[:0], w, w, 1e-5)
        add_sq(q[:0], x[:0], x[:0], res[:0], xs, ys[:0], w, w, 1e-5)
        torch.cuda.synchronize()
        assert (q_bytes == QUANT_SENTINEL[qdtype]).all()
        assert (ys == SENTINEL).all() and (res == SENTINEL).all()

        # [1, N] parameters are N elements, and yscale may be any view of one
        # element per row.
        for fn, residual in ((sq, ()), (add_sq, (x, res))):
            q_bytes.fill_(QUANT_SENTINEL[qdtype])
            ys.fill_(SENTINEL)
            fn(q, x, *residual, xs, ys, w, w, 1e-5, w)
            q2_bytes = torch.full_like(q_bytes, QUANT_SENTINEL[qdtype])
            ys2 = torch.full((4, 2), SENTINEL, dtype=fp32)
            fn(
                q2_bytes.view(qdtype),
                x,
                *residual,
                xs[None],
                ys2[:, 0],
                w[None],
                w[None],
                1e-5,
                w[None],
            )
            assert (q_bytes != QUANT_SENTINEL[qdtype]).all(), fn.__name__
            assert not (ys == SENTINEL).any(), fn.__name__
            assert torch.equal(q_bytes, q2_bytes), fn.__name__
            assert torch.equal(ys[:, 0], ys2[:, 0]) and (ys2[:, 1] == SENTINEL).all()


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="Test layernorm2d performance and correctness",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        choices=[dtypes.d_dtypes["bf16"]],
        nargs="*",
        default=[dtypes.d_dtypes["bf16"]],
        help="""Data type of the fused-add test.
    e.g.: -d bf16""",
    )
    parser.add_argument(
        "-m",
        type=int,
        nargs="?",
        default=128,
        help="""Number of rows of the fused-add test.
    e.g.: -m 128""",
    )
    parser.add_argument(
        "-n",
        type=int,
        nargs="?",
        default=8192,
        help="""Number of columns of the fused-add test.
    e.g.: -n 8192""",
    )
    parser.add_argument(
        "--plain-dtype",
        type=dtypes.str2Dtype,
        choices=[dtypes.d_dtypes["fp16"], dtypes.d_dtypes["bf16"]],
        nargs="*",
        default=[dtypes.d_dtypes["fp16"], dtypes.d_dtypes["bf16"]],
        help="""Data types of the plain and fused sweeps.
    e.g.: --plain-dtype bf16""",
    )
    parser.add_argument(
        "-s",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[
            # m = 1 and row lengths that are odd, not a multiple of 4 / 8 / 16,
            # and on both sides of the 256-thread block.
            (1, 1),
            (1, 7),
            (3, 10),
            (5, 255),
            (2, 257),
            (4, 1000),
            (3, 4095),
            (128, 4096),
            (2, 4100),
            (128, 8192),
            (1, 65536),
            # More than two dimensions.
            (3, 5, 768),
            (2, 3, 4, 100),
        ],
        help="""Input shapes of the plain sweep; the last dimension is normalized.
    e.g.: -s 128,8192 2,3,768""",
    )
    parser.add_argument(
        "-l",
        "--layout",
        type=str,
        choices=LAYOUTS,
        nargs="*",
        default=LAYOUTS,
        help="""Input layouts of the plain sweep.
    e.g.: -l contiguous permuted""",
    )
    parser.add_argument(
        "--x-bias",
        type=int,
        choices=[0, 1, 2],
        nargs="*",
        default=[0, 1, 2],
        help="""x_bias of the plain sweep: 0 none, 1 of shape [N], 2 of shape [2, N].
    e.g.: --x-bias 0""",
    )
    parser.add_argument(
        "--fused-shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[
            (1, 1),
            (3, 10),
            (5, 255),
            (2, 257),
            (3, 4095),
            (128, 4096),
            (2, 4100),
            (128, 8192),
            (1, 65536),
            (3, 5, 768),
        ],
        help="""Input shapes of the fused sweep; the last dimension is normalized.
    e.g.: --fused-shape 128,8192 2,3,768""",
    )
    parser.add_argument(
        "--fused-layout",
        type=str,
        choices=FUSED_LAYOUTS,
        nargs="*",
        default=FUSED_LAYOUTS,
        help="""Layouts of the tensor arguments of the fused sweep.
    e.g.: --fused-layout contiguous inplace""",
    )
    parser.add_argument(
        "--seed",
        type=int,
        nargs="*",
        default=[0],
        help="""Seeds of the plain sweep's random inputs.
    e.g.: --seed 0 1 2""",
    )
    args = parser.parse_args()

    # The sweeps are validated for the FlyDSL backend, which serves these
    # architectures unless CK is disabled.
    flydsl = get_gfx_runtime() in FLYDSL_GFX and not aiter_norm._use_triton()
    if flydsl:
        test_flydsl_backend()
        test_dtype_errors()
        test_argument_checks()
        test_fused_argument_checks()
        for dtype in args.plain_dtype:
            df = [
                test_layernorm_plain(dtype, shape, layout, x_bias, seed)
                for shape, layout, x_bias, seed in itertools.product(
                    args.shape, args.layout, args.x_bias, args.seed
                )
                # A permuted layout needs more than two dimensions.
                if not (layout == "permuted" and len(shape) == 2)
            ]
            aiter.logger.info(
                "layer_norm / layernorm2d_fwd %s summary (markdown):\n%s",
                dtype,
                pd.DataFrame(df).to_markdown(index=False),
            )
            df = [
                test_layernorm_fused(dtype, shape, layout, x_bias, seed)
                for shape, layout, x_bias, seed in itertools.product(
                    args.fused_shape, args.fused_layout, args.x_bias, args.seed
                )
                # A permuted layout needs more than two dimensions.
                if not (layout == "permuted" and len(shape) == 2)
            ]
            aiter.logger.info(
                "fused layernorm %s summary (markdown):\n%s",
                dtype,
                pd.DataFrame(df).to_markdown(index=False),
            )
    else:
        aiter.logger.warning(
            "%s%s: skipping the layernorm sweeps, which are validated for the "
            "FlyDSL backend on %s only",
            get_gfx_runtime(),
            " on the Triton backend" if aiter_norm._use_triton() else "",
            FLYDSL_GFX,
        )

    for dtype in args.dtype:
        test_layernorm2d_fuseAdd(dtype, args.m, args.n)
    if flydsl:
        # Nothing in this run loaded the module of the CK layernorm kernels.
        _assert_no_ck()


if __name__ == "__main__":
    main()
