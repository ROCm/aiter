# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse

import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import checkAllclose
from aiter.tuned_gemm import SKINNY_SMALL_M_NK, is_skinny_small_m_shape, skinny_gemm


def _bits(t):
    return t.contiguous().view(torch.int16)


def _special(m, n, k, kind, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, device="cuda", generator=g).to(dtypes.bf16)
    w = torch.randn(n, k, device="cuda", generator=g).to(dtypes.bf16)
    if kind == "neg_zero":
        x[0].fill_(-0.0)
        w[: n // 2].fill_(-0.0)
        x[-1, ::2] = -0.0
    elif kind == "subnormal":
        tiny = torch.tensor(1e-39, dtype=torch.float32).to(dtypes.bf16)
        x[0] = tiny * torch.sign(x[0].float()).to(dtypes.bf16)
        w[:7] = tiny
        x[-1, : k // 2] = x[-1, : k // 2] * 1e-36
    elif kind == "nan_inf":
        x[0, 3] = float("nan")
        x[-1, 5] = float("inf")
        w[1, 7] = float("-inf")
        w[2, 9] = float("nan")
        w[3].fill_(0.0)
        x[min(1, m - 1), 11] = float("inf")
    elif kind == "overflow":
        x = x * 3.0e18
        w = w * 3.0e18
    return x, w


def test_bit_identical_to_default(m, n, k, kinds=("randn", "neg_zero", "subnormal", "nan_inf", "overflow")):
    for i, kind in enumerate(kinds):
        x, w = _special(m, n, k, kind, 1000 * m + i)
        ref = F.linear(x, w)
        out = skinny_gemm(x, w, 3)
        assert torch.equal(_bits(out), _bits(ref)), f"{kind} M={m} N={n} K={k}"
        if kind == "randn":
            checkAllclose(
                out.float(),
                F.linear(x.float(), w.float()),
                atol=0.05,
                rtol=0.05,
                msg=f"fp32 reference M={m} N={n} K={k}",
            )


def test_bad_inputs_raise():
    n, k = SKINNY_SMALL_M_NK[0]
    w = torch.randn(n, k, device="cuda").to(dtypes.bf16)
    cases = [
        (torch.randn(17, k, device="cuda").to(dtypes.bf16), w),
        (torch.randn(4, k, device="cuda").to(dtypes.fp16), w.to(dtypes.fp16)),
        (torch.randn(4, k, device="cuda").to(dtypes.bf16), torch.randn(n + 1, k, device="cuda").to(dtypes.bf16)),
        (torch.randn(4, k - 8, device="cuda").to(dtypes.bf16), w[:, : k - 8].contiguous()),
    ]
    for x, ww in cases:
        out = torch.empty(x.shape[0], ww.shape[0], dtype=x.dtype, device="cuda")
        try:
            aiter.skinny_small_m_bf16(ww, x, out)
        except RuntimeError:
            continue
        raise AssertionError(f"no error for x={tuple(x.shape)} {x.dtype} w={tuple(ww.shape)}")
    torch.cuda.synchronize()


def test_shape_gate():
    n, k = SKINNY_SMALL_M_NK[0]
    assert is_skinny_small_m_shape(16, n, k, dtypes.bf16, "gfx942")
    assert not is_skinny_small_m_shape(17, n, k, dtypes.bf16, "gfx942")
    assert not is_skinny_small_m_shape(8, n, k, dtypes.fp16, "gfx942")
    assert not is_skinny_small_m_shape(8, n, k, dtypes.bf16, "gfx950")
    assert not is_skinny_small_m_shape(8, n + 16, k, dtypes.bf16, "gfx942")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", type=int, nargs="*", default=list(range(1, 17)))
    args = parser.parse_args()
    test_shape_gate()
    if get_gfx_runtime() != "gfx942":
        print(f"skip: {get_gfx_runtime()}")
    else:
        for n, k in SKINNY_SMALL_M_NK:
            for m in args.m:
                test_bit_identical_to_default(m, n, k)
        test_bad_inputs_raise()
        print("ok")
