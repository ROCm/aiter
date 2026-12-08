# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""fused_dual_rmsnorm_mxfp8_quant: Triton vs the FlyDSL gfx950 port.

The DeepSeek-V4.1 attention qk_norm: q_lora [T, 1280] and kv [T, 512] are
column slices of one bf16 [T, 1792] projection; Q is RMS-normed to MXFP8
(e4m3fn + e8m0 1x32), K to bf16. The FlyDSL kernel is reached through the
public entry with AITER_FLYDSL_DUAL_RMSNORM_MXFP8=1 and must reproduce the
Triton bytes exactly at the DSV4.1 dims.
"""

import argparse
import itertools
import os
from contextlib import contextmanager

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.kernels import dual_rmsnorm_mxfp8 as fd_mod
from aiter.ops.triton.quant.fused_mxfp8_quant import fused_dual_rmsnorm_mxfp8_quant
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx950"]
ENV = "AITER_FLYDSL_DUAL_RMSNORM_MXFP8"
EPS = 1e-6  # DSV4.1 rms_norm_eps
AMAX_FLOOR = 1e-10  # ATOM AMAX_FLOOR_VALUE, passed by DualRMSNormMXFP8
DSV41_DIMS = (1280, 512)


@contextmanager
def flydsl_env(on):
    """ENV=1 (True), 0 (False) or unset (None) for the duration."""
    old = os.environ.get(ENV)
    if on is None:
        os.environ.pop(ENV, None)
    else:
        os.environ[ENV] = "1" if on else "0"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(ENV, None)
        else:
            os.environ[ENV] = old


def make_inputs(m, kq, kk, layout, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(m, kq + kk, generator=g) * 3).to(dtypes.bf16)
    if layout == "slice":  # the model's layout: strided views of one projection
        q, k = x[:, :kq], x[:, kq:]
    else:
        q, k = x[:, :kq].contiguous(), x[:, kq:].contiguous()
    wq = (1 + 0.5 * torch.randn(kq, generator=g)).to(dtypes.bf16)
    wk = (1 + 0.5 * torch.randn(kk, generator=g)).to(dtypes.bf16)
    return q, k, wq, wk


def run_torch(q, k, wq, wk, eps, amax_floor):
    """fp32 RMSNorms; Q groups get Triton's _mxfp8_quant_op e8m0 exponent.
    Returns (normed Q fp32, e8m0 uint8, normed K bf16)."""
    m, kq = q.shape
    qf, kf = q.float(), k.float()
    yq = qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + eps) * wq.float()
    yk = kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + eps) * wk.float()
    amax = yq.view(m, kq // 32, 32).abs().amax(-1)
    if amax_floor > 0:
        amax = amax.clamp_min(amax_floor)
    p2 = ((amax.view(torch.int32) + 0x200000) & -8388608).view(torch.float32)
    e = (torch.floor(torch.log2(p2)) - 8).clamp(-127, 127)
    return yq, (e + 127).to(torch.uint8), yk.to(k.dtype)


def quantize_with(yq, sq):
    """Q fp32 quantized to e4m3fn with the given e8m0 scales."""
    s = torch.exp2(127.0 - sq.float()).repeat_interleave(32, dim=1)
    return (yq * s).to(dtypes.fp8)


@contextmanager
def count_flydsl_calls():
    """Counts launches of the FlyDSL entry the dispatch resolves."""
    calls = []
    real = fd_mod.flydsl_dual_rmsnorm_mxfp8_quant

    def counted(*a, **kw):
        calls.append(1)
        return real(*a, **kw)

    fd_mod.flydsl_dual_rmsnorm_mxfp8_quant = counted
    try:
        yield calls
    finally:
        fd_mod.flydsl_dual_rmsnorm_mxfp8_quant = real


def byte_mismatch(a, b):
    return (a.view(torch.uint8) != b.view(torch.uint8)).sum().item()


@benchmark()
def test_dual_rmsnorm_mxfp8(m, kq, kk, layout):
    q, k, wq, wk = make_inputs(m, kq, kk, layout)
    ref_yq, ref_sq, ref_yk = run_torch(q, k, wq, wk, EPS, AMAX_FLOOR)
    assert fd_mod.flydsl_dual_rmsnorm_mxfp8_quant_supported(q, k, wq, wk)

    def call():
        return fused_dual_rmsnorm_mxfp8_quant(
            q, k, wq, wk, EPS, eps_k=EPS, amax_floor=AMAX_FLOOR
        )

    ret = {"gfx": get_gfx_runtime()}
    outs = {}
    nbytes = (q.numel() + k.numel()) * 2 + m * (kq + kq // 32 + kk * 2)
    for name, on in (("triton", False), ("flydsl", True)):
        with flydsl_env(on), count_flydsl_calls() as calls:
            (yq, sq, yk), us = run_perftest(call)
        assert bool(calls) == on, f"{name}: FlyDSL ran={bool(calls)}"
        outs[name] = (yq, sq, yk)
        # The kernel's codes against the fp32 reference quantized with the
        # kernel's own scales (an rsqrt ulp may move a rare value across a tie).
        code_mis = byte_mismatch(yq, quantize_with(ref_yq, sq)) / max(yq.numel(), 1)
        scale_mis = byte_mismatch(sq, ref_sq) / max(sq.numel(), 1)
        err = checkAllclose(
            ref_yk.float(), yk.float(), rtol=1e-2, atol=1e-2, msg=f"{name}: yk"
        )
        assert code_mis < 1e-4, f"{name}: {code_mis:.2e} of yq codes off the reference"
        assert scale_mis < 1e-3, f"{name}: {scale_mis:.2e} of e8m0 scales off"
        assert err == 0, f"{name}: yk {err:.2%} off the reference"
        ret[f"{name} us"] = us
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = max(code_mis, scale_mis, err)
    # FlyDSL vs the Triton bytes: identical at the DSV4.1 dims, where the
    # reduction order is the Triton kernel's.
    mism = sum(byte_mismatch(a, b) for a, b in zip(outs["flydsl"], outs["triton"]))
    ret["flydsl!=triton bytes"] = mism
    if (kq, kk) == DSV41_DIMS:
        assert mism == 0, f"FlyDSL differs from Triton in {mism} bytes"
    return ret


@benchmark()
def test_dispatch(case):
    """The env switch, its fallbacks and the edge cases a caller can hit; every
    case must give Triton's bytes, through FlyDSL exactly when expected."""
    m, (kq, kk) = 300, DSV41_DIMS
    q, k, wq, wk = make_inputs(m, kq, kk, "slice", seed=1)
    env, expect, bufs = True, True, None
    if case == "default_off":  # env unset: Triton only
        env, expect = None, False
    elif case == "empty":  # T = 0: served without a launch
        q, k = q[:0], k[:0]
    elif case == "one_row_odd_stride":  # T = 1, row stride 4099 (moot)
        x = torch.randn(1, 4099).to(dtypes.bf16)
        q, k = x[:, 8 : 8 + kq], x[:, 2048 : 2048 + kk]
    elif case == "odd_stride_fallback":  # rows not 16 B aligned: Triton
        x = torch.randn(m, 4099).to(dtypes.bf16)
        q, k, expect = x[:, :kq], x[:, kq : kq + kk], False
    elif case == "strided_out_buffers":  # caller outputs, all row-strided
        bufs = True
    elif case == "fp16_fallback":  # unsupported dtype: Triton
        q, k, wq, wk = (t.to(dtypes.fp16) for t in (q, k, wq, wk))
        expect = False
    elif case == "misaligned_fallback":  # q row not 16 B aligned: Triton
        x = torch.randn(m, 1800).to(dtypes.bf16)
        q, k, expect = x[:, 1 : 1 + kq], x[:, 1 + kq : 1 + kq + kk], False
    elif case == "other_device":  # operands off the current device
        if torch.cuda.device_count() < 2:
            return {"flydsl ran": "skipped (1 GPU)", "bytes != triton": 0}
        dev = torch.device("cuda", 1)
        q, k, wq, wk = (t.to(dev) for t in (q, k, wq, wk))
    else:
        raise ValueError(case)

    def run(on):
        out = {}
        if bufs:
            out = {
                "yq": torch.empty(m, kq + 64, dtype=dtypes.fp8)[:, :kq],
                "sq": torch.empty(m, kq // 32 + 8, dtype=torch.uint8)[:, : kq // 32],
                "yk": torch.empty(m, kk + 64, dtype=dtypes.bf16)[:, :kk],
            }
        with flydsl_env(on):
            r = fused_dual_rmsnorm_mxfp8_quant(
                q, k, wq, wk, EPS, eps_k=EPS, amax_floor=AMAX_FLOOR, **out
            )
        for name, t in out.items():
            assert r[("yq", "sq", "yk").index(name)] is t
        return r

    with count_flydsl_calls() as calls:
        got = run(env)
    ref = run(False)
    assert bool(calls) == expect, f"{case}: FlyDSL ran={bool(calls)}"
    assert all(a.shape == b.shape and a.dtype == b.dtype for a, b in zip(got, ref))
    mism = sum(byte_mismatch(a, b) for a, b in zip(got, ref))
    assert mism == 0, f"{case}: {mism} bytes differ from Triton"
    return {"flydsl ran": bool(calls), "bytes != triton": mism}


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "FlyDSL dual_rmsnorm_mxfp8 is gfx950-only; skipping on %s",
            get_gfx_runtime(),
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="fused_dual_rmsnorm_mxfp8_quant: Triton vs FlyDSL",
    )
    parser.add_argument(
        "-m",
        type=int,
        nargs="*",
        default=[1, 4, 6, 32, 128, 255, 512, 1000, 1536, 2048, 4096, 8192, 16384],
        help="rows T: decode / verify buckets and prefill chunks",
    )
    parser.add_argument(
        "-k",
        "--dims",
        type=dtypes.str2tuple,
        nargs="*",
        default=[DSV41_DIMS, (1024, 256), (1280, 320), (1280, 1024), (2048, 2048)],
        help="(KQ, KK); DSV4.1 is 1280,512 (others: 1..8 K columns per thread)",
    )
    parser.add_argument(
        "-l", "--layout", type=str, nargs="*", default=["slice", "contig"]
    )
    parser.add_argument(
        "-c",
        "--case",
        type=str,
        nargs="*",
        default=[
            "default_off",
            "empty",
            "one_row_odd_stride",
            "odd_stride_fallback",
            "strided_out_buffers",
            "fp16_fallback",
            "misaligned_fallback",
            "other_device",
        ],
    )
    args = parser.parse_args()

    df = [test_dispatch(case) for case in args.case]
    aiter.logger.info(
        "dual_rmsnorm_mxfp8 dispatch (markdown):\n%s",
        pd.DataFrame(df).to_markdown(index=False),
    )
    df = []
    for (kq, kk), layout, m in itertools.product(args.dims, args.layout, args.m):
        if (kq, kk) != DSV41_DIMS and (layout != "slice" or m not in (1, 255, 4096)):
            continue  # other dims: a smoke subset
        df.append(test_dual_rmsnorm_mxfp8(m, kq, kk, layout))
    aiter.logger.info(
        "dual_rmsnorm_mxfp8 summary (markdown):\n%s",
        pd.DataFrame(df).to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
