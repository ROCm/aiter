# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The FP8 mode of the 4-wave a8w8 GEMM (``compile_int8_gemm_4w(fp8=True)``), and
``gemm_a8w8_4wave``, FP8 and INT8 on a row-major weight with an optional SwiGLU epilogue,
against FP64 references; gfx950 only."""

import os
import subprocess
import sys

import pytest
import torch

from aiter.jit.utils.chip_info import (
    get_cdna4_num_xcds,
    get_cu_num,
    get_gfx_runtime,
)
from aiter.ops.flydsl.gemm_a8w8_bpreshuffle_4wave import (
    compile_4wave_gemm,
    gemm_a8w8_4wave,
    make_4wave_kernel_name,
    parse_4wave_kernel_name,
    validate_4wave_config,
)
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import checkAllclose

FP8, BF16 = torch.float8_e4m3fn, torch.bfloat16


def _is_gfx950():
    try:
        return torch.cuda.is_available() and get_gfx_runtime() == "gfx950"
    except (KeyError, RuntimeError):
        return False


needs_gfx950 = pytest.mark.skipif(not _is_gfx950(), reason="gfx950 only")


def _quantize(t, dtype):
    """FP8 or INT8 values and their FP32 scale a row."""
    scale = t.abs().amax(1, keepdim=True).clamp_min(1e-30)
    scale = scale / (448 if dtype == FP8 else 127)
    t = t / scale
    return (t if dtype == FP8 else t.round()).to(dtype), scale


def _operands(m, n, k, dtype=FP8, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x, xs = _quantize(torch.randn(m, k, device="cuda", generator=g), dtype)
    w, ws = _quantize(torch.randn(n, k, device="cuda", generator=g) * 0.02, dtype)
    return x, xs, w, ws


def _name(k, persistent, fp8=True):
    return make_4wave_kernel_name(
        K=k,
        num_cu=get_cu_num() if persistent else 0,
        num_xcds=get_cdna4_num_xcds(),
        fp8=fp8,
    )


def _gemm(x, xs, w, ws, name, bias=None):
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle_flydsl_preset

    shape = (x.shape[0], w.shape[0])
    out = torch.full(shape, float("nan"), dtype=BF16, device="cuda")
    packed = shuffle_weight(w.view(torch.int8), layout=(16, 16)).contiguous()
    return gemm_a8w8_bpreshuffle_flydsl_preset(
        x, packed.view(w.dtype), xs, ws.view(1, -1), out, {"kernelName": name}, bias
    )


def _check(got, x, xs, w, ws, want=None):
    """Within the FP32 accumulation's and BF16's rounding of the FP64 value: relative to the
    product of absolute values, which bounds the sum's intermediate values. hipBLASLt's
    error on these operands reaches 4.0e-6 of it, as does the 8-wave kernel's."""
    a, b = x.double() * xs, w.double() * ws
    exact, size = a @ b.T, a.abs() @ b.abs().T
    if want is not None:
        exact, size = want(exact, size)
    bound = 2**-8 * exact.abs() + 6e-6 * size + 1e-30  # one for each element
    got, exact = got.double() / bound, exact / bound
    assert checkAllclose(got, exact, rtol=0, atol=1, tol_err_ratio=0) == 0


SHAPES = [
    (1, 16, 256),
    (17, 256, 256),
    (256, 512, 512),
    (300, 272, 768),  # M and N past a block, ragged M
    (4116, 4608, 3072),  # more blocks than CUs: a persistent work-group runs two
]


@needs_gfx950
@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("m,n,k", SHAPES)
def test_fp8_gemm(m, n, k, persistent):
    x, xs, w, ws = _operands(m, n, k)
    _check(_gemm(x, xs, w, ws, _name(k, persistent)), x, xs, w, ws)


@needs_gfx950
def test_fp8_gemm_bias():
    x, xs, w, ws = _operands(300, 272, 384)  # an odd number of K tiles
    bias = torch.linspace(-2, 2, 272, device="cuda")
    got = _gemm(x, xs, w, ws, _name(384, False), bias)
    _check(got, x, xs, w, ws, lambda y, size: (y + bias, size + bias.abs()))


@needs_gfx950
def test_fp8_gemm_reads_every_operand_row():
    """One changed byte of A changes its row alone, one of B its column alone."""
    x, xs, w, ws = _operands(600, 528, 512)
    name = _name(512, False)
    base = _gemm(x, xs, w, ws, name)
    a = x.clone()
    a.view(torch.int8)[599, 511] ^= 0x40
    changed = (_gemm(a, xs, w, ws, name) != base).nonzero()
    assert set(changed[:, 0].tolist()) == {599}
    b = w.clone()
    b.view(torch.int8)[527, 0] ^= 0x40
    changed = (_gemm(x, xs, b, ws, name) != base).nonzero()
    assert set(changed[:, 1].tolist()) == {527}


def _swiglu(exact, size):
    """SwiGLU of the FP64 product, and the size its error is relative to: a factor's error
    times the other factor, |silu'| <= 1.1. The errors of exp2 and rcp are within the FP32
    term."""
    half = exact.shape[1] // 2
    gate, up = exact[:, :half], exact[:, half:]
    y = torch.nn.functional.silu(gate) * up
    return y, 1.1 * size[:, :half] * up.abs() + gate.abs() * size[:, half:] + y.abs()


@needs_gfx950
@pytest.mark.parametrize("swiglu", [False, True])
@pytest.mark.parametrize("fp8", [True, False])
@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 16, 256),
        (17, 32, 256),
        (300, 544, 512),  # M and N past a block
        # More blocks than CUs: persistent, but one launch a block at an odd K / 128.
        (4116, 4112, 512),
        (4116, 4112, 384),
        (4116, 18432, 3072),
    ],
)
def test_row_major_weight(m, n, k, fp8, swiglu):
    x, xs, w, ws = _operands(m, n, k, FP8 if fp8 else torch.int8)
    shape = (m + 1, n // 2 if swiglu else n)
    out = torch.full(shape, float("nan"), dtype=BF16, device="cuda")
    gemm_a8w8_4wave(x, w, xs, ws, out[:m], swiglu=swiglu)
    assert bool(out[m].isnan().all()), "a row past the last one was written"
    # Out left out, and flat scales.
    again = gemm_a8w8_4wave(x, w, xs[:, 0], ws[:, 0], swiglu=swiglu)
    assert torch.equal(again, out[:m])
    # FP64 on a part of the large cases: the last rows, with the partial M block.
    rows = slice(max(0, m - 512), m)
    want = _swiglu if swiglu else None
    _check(out[:m][rows], x[rows], xs[rows], w, ws, want)
    if not swiglu:
        # The preshuffled weight's kernel runs the same MFMAs: the same bits.
        packed = _gemm(x, xs, w, ws, _name(k, False, fp8))
        assert torch.equal(packed.view(torch.int16), out[:m].view(torch.int16))


@needs_gfx950
def test_row_major_weight_refusals():
    def refused(match, m=32, n=32, k=256, out=None, swiglu=False, **changed):
        x, xs, w, ws = _operands(m, n, k)
        args = {"XQ": x, "WQ": w, "x_scale": xs, "w_scale": ws, **changed}
        if out is not None:
            args["Out"] = torch.empty(out, dtype=BF16, device="cuda")
        with pytest.raises(ValueError, match=match):
            gemm_a8w8_4wave(**args, swiglu=swiglu)

    refused("N must be a positive multiple of 16", n=24)
    refused("K must be at least 256 and divisible by 128", k=320)
    refused("K must be at least 256 and divisible by 128", k=128)
    int8 = torch.ones(32, 256, dtype=torch.int8, device="cuda")
    refused("A/B must both be", WQ=int8)
    refused("K mismatch", WQ=int8[:, :128].contiguous().view(FP8))
    refused("w_scale must have 32 elements", w_scale=torch.ones(16, device="cuda"))
    refused(r"Out must be BF16 with shape \(32, 32\)", out=(32, 16))
    refused(r"Out must be BF16 with shape \(32, 16\)", out=(32, 32), swiglu=True)
    # 2 TiB of output: refused before it is allocated.
    big = torch.empty(2**20, 256, dtype=FP8, device="cuda")
    scale = torch.ones(2**20, device="cuda")
    changed = {"XQ": big, "WQ": big, "x_scale": scale, "w_scale": scale}
    refused("exceeds 32-bit indexing", **changed)
    with pytest.raises(ValueError, match="swiglu needs a row-major weight"):
        compile_4wave_gemm(K=256, swiglu=True)


def test_kernel_names():
    name = make_4wave_kernel_name(K=3072, num_cu=256, fp8=True)
    parsed = parse_4wave_kernel_name(name)
    assert (parsed["q_dtype_a"], parsed["q_dtype_w"], parsed["num_cu"]) == (
        "F8",
        "F8",
        256,
    )
    assert parse_4wave_kernel_name(make_4wave_kernel_name(K=3072))["q_dtype_a"] == "I8"
    big = 2**18  # INT8 sums would overflow INT32 here
    validate_4wave_config(K=big, xcd_swizzle=8, num_cu=0, num_xcds=8, fp8=True)
    with pytest.raises(ValueError):
        validate_4wave_config(K=big, xcd_swizzle=8, num_cu=0, num_xcds=8)


_LAUNCH = """
import sys, torch
from aiter.jit.utils.chip_info import get_cdna4_num_xcds
from aiter.ops.flydsl.gemm_a8w8_bpreshuffle_4wave import gemm_a8w8_4wave, make_4wave_kernel_name
from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle_flydsl_preset
x = torch.ones(16, 256, device="cuda").to(torch.float8_e4m3fn)  # its preshuffled form, too
s = torch.ones(16, device="cuda")
assert (gemm_a8w8_4wave(x, x, s, s) == 256).all()
out = torch.empty(16, 16, dtype=torch.bfloat16, device="cuda")
name = make_4wave_kernel_name(K=256, num_xcds=get_cdna4_num_xcds(), fp8=True)
gemm_a8w8_bpreshuffle_flydsl_preset(
    x, x, s.view(-1, 1), s.view(1, -1), out, {"kernelName": name}
)
assert (out == 256).all()
assert "aiter.ops.flydsl.kernels.gemm_a8w8_int8_4wave" not in sys.modules
"""


@needs_gfx950
def test_launches_from_the_aot_cache_do_not_import_the_kernel():
    env = {**os.environ, "AITER_FLYDSL_AOT_CACHE": "1"}
    run = subprocess.run(
        [sys.executable, "-c", _LAUNCH],
        env=env,
        capture_output=True,
        check=False,
        text=True,
        timeout=300,
    )
    assert run.returncode == 0, run.stderr[-2000:]


@needs_gfx950
def test_dtype_must_match_the_kernel_name():
    x, xs, w, ws = _operands(16, 16, 256)
    with pytest.raises(ValueError):
        _gemm(x, xs, w, ws, _name(256, False, fp8=False))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
