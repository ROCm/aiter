# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import itertools
import math
import sys

import pandas as pd
import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops import norm as aiter_norm
from aiter.test_common import benchmark, checkAllclose, perftest, run_perftest

torch.set_default_device("cuda")

# Architectures the plain sweep is validated on.
PLAIN_GFX = ["gfx942", "gfx950"]

# Input layouts of the plain interfaces. All but "contiguous" are views the
# FlyDSL kernel cannot read in place.
LAYOUTS = ["contiguous", "row_strided", "col_strided", "permuted"]

# Relative half-ulp of each dtype, doubled.
RTOL = {dtypes.fp16: 2.0**-10, dtypes.bf16: 2.0**-8}
ATOL = 1e-3
SENTINEL = 1234.0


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


def _make_input(shape, dtype, layout):
    """Rows with a distinct mean and scale each, in the requested layout."""
    n = shape[-1]
    rows = math.prod(shape[:-1])
    scale = torch.linspace(0.5, 2.0, rows).reshape(*shape[:-1], 1)
    shift = torch.linspace(-1.0, 1.0, rows).reshape(*shape[:-1], 1)
    dense = (_guarded(shape, dtypes.fp32) * scale + shift).to(dtype)
    if layout == "contiguous":
        buf = torch.full((rows + 2, n), float("nan"), dtype=dtype)
        buf[1:-1] = dense.reshape(rows, n)
        x = buf[1:-1].view(shape)
    elif layout == "row_strided":
        # The model's k slice of a packed [.., 8n] hidden state.
        buf = torch.full((*shape[:-1], 8 * n), float("nan"), dtype=dtype)
        buf[..., 6 * n : 7 * n] = dense
        x = buf[..., 6 * n : 7 * n]
    elif layout == "col_strided":
        buf = torch.full((*shape[:-1], 2 * n), float("nan"), dtype=dtype)
        buf[..., ::2] = dense
        x = buf[..., ::2]
    elif layout == "permuted":
        # Dense, but not in row order; needs more than two dimensions.
        x = dense.transpose(0, -2).contiguous().transpose(0, -2)
    else:
        raise ValueError(layout)
    assert x.shape == torch.Size(shape) and torch.equal(x, dense)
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
    loaded = [name for name in sys.modules if name.endswith("module_norm")]
    assert not loaded, f"the CK layernorm module was loaded: {loaded}"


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
        assert out.shape == x.shape and out.dtype == dtype, (out.shape, out.dtype)
        assert torch.equal(x, x_before), f"{name}: the input was modified"
        delta = (out.to(dtypes.fp32) - ref).abs()
        # NaN (a read outside a tensor) compares false and fails here.
        excess = (delta - bound).max().item()
        assert excess <= 0, (
            f"{name}: |out - ref| exceeds the bound by {excess:.4g} "
            f"(max |out - ref| {delta.max().item():.4g})"
        )
        err = checkAllclose(
            ref, out.to(dtypes.fp32), rtol=1e-2, atol=1e-2, msg=f"{name}: "
        )
        assert err == 0, f"{name}: {err:.2%} of elements outside rtol/atol"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
        ret[f"{name} max_abs"] = delta.max().item()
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


def test_flydsl_backend():
    """On the architectures CK served, both interfaces launch the FlyDSL
    kernel: the CK bindings are not called and their module is not loaded."""
    from aiter.ops.flydsl import layernorm as flydsl_layernorm

    def ck_called(*args, **kwargs):
        raise AssertionError("a CK layernorm binding was called")

    launches = []
    run_compiled = flydsl_layernorm._run_compiled

    def counting(*args, **kwargs):
        launches.append(args[0])
        return run_compiled(*args, **kwargs)

    saved = aiter_norm.layer_norm_ck, aiter_norm.layernorm2d_fwd_ck
    aiter_norm.layer_norm_ck = aiter_norm.layernorm2d_fwd_ck = ck_called
    flydsl_layernorm._run_compiled = counting
    try:
        x = torch.randn(4, 64, dtype=dtypes.bf16)
        w = torch.randn(64, dtype=dtypes.bf16)
        b = torch.randn(64, dtype=dtypes.bf16)
        aiter.layer_norm(x, w, b, 1e-5)
        aiter.layernorm2d_fwd(x, w, b, 1e-5)
        aiter.layer_norm(x, w, b, 1e-5, w)
        aiter.layernorm2d_fwd(x, w, b, 1e-5, w)
    finally:
        aiter_norm.layer_norm_ck, aiter_norm.layernorm2d_fwd_ck = saved
        flydsl_layernorm._run_compiled = run_compiled
    assert len(launches) == 4, f"{len(launches)} FlyDSL launches for 4 calls"
    _assert_no_ck()


def test_dtype_errors():
    """Unsupported dtypes raise RuntimeError, as the CK binding did."""
    x = torch.randn(4, 64, dtype=dtypes.bf16)
    w = torch.randn(64, dtype=dtypes.bf16)
    for args in (
        (x.to(dtypes.fp32), w.to(dtypes.fp32), w.to(dtypes.fp32)),
        (x, w.to(dtypes.fp16), w),
        (x, w, w.to(dtypes.fp32)),
        (x, w, w, 1e-5, w.to(dtypes.fp16)),
    ):
        for fn in (aiter.layer_norm, aiter.layernorm2d_fwd):
            try:
                fn(*args) if len(args) > 3 else fn(*args, 1e-5)
            except RuntimeError:
                continue
            raise AssertionError(f"{fn.__name__} accepted {[a.dtype for a in args]}")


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
            try:
                fn(*args)
            except ValueError:
                continue
            raise AssertionError(
                f"{fn.__name__} accepted {[a.shape for a in args[:3]]}"
            )
        # [1, N] parameters are N elements.
        assert torch.equal(fn(x, w[None], w[None], 1e-5), fn(x, w, w, 1e-5))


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
        help="""Data types of the plain layer_norm / layernorm2d_fwd sweep.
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
        "--seed",
        type=int,
        nargs="*",
        default=[0],
        help="""Seeds of the plain sweep's random inputs.
    e.g.: --seed 0 1 2""",
    )
    args = parser.parse_args()

    # The plain sweep is validated for the FlyDSL backend, which serves these
    # architectures unless CK is disabled. It runs first: the fused-add
    # interface below still loads the CK module.
    if get_gfx_runtime() in PLAIN_GFX and not aiter_norm._use_triton():
        test_flydsl_backend()
        test_dtype_errors()
        test_argument_checks()
        for dtype in args.plain_dtype:
            df = [
                test_layernorm_plain(dtype, shape, layout, x_bias, seed)
                for shape, layout, x_bias, seed in itertools.product(
                    args.shape, args.layout, args.x_bias, args.seed
                )
                if not (layout == "permuted" and len(shape) == 2)
            ]
            aiter.logger.info(
                "layer_norm / layernorm2d_fwd %s summary (markdown):\n%s",
                dtype,
                pd.DataFrame(df).to_markdown(index=False),
            )
        _assert_no_ck()
    else:
        aiter.logger.warning(
            "%s%s: skipping the plain layer_norm / layernorm2d_fwd sweep, which is "
            "validated for the FlyDSL backend on %s only",
            get_gfx_runtime(),
            " on the Triton backend" if aiter_norm._use_triton() else "",
            PLAIN_GFX,
        )

    for dtype in args.dtype:
        test_layernorm2d_fuseAdd(dtype, args.m, args.n)


if __name__ == "__main__":
    main()
