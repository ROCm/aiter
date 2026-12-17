# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import glob
import os
from unittest import mock

import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter import tuned_gemm
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.tuned_gemm import SKINNY_SMALL_M_NK, is_skinny_small_m_shape, skinny_gemm


def _bits(t):
    return t.contiguous().view(torch.int16)


def _stack():
    dirs = (os.path.join(os.path.dirname(torch.__file__), "lib"), "/opt/rocm/lib")
    libs = {
        os.path.basename(os.path.realpath(p))
        for d in dirs
        for p in glob.glob(os.path.join(d, "libhipblaslt.so*"))
    }
    blaslt = " ".join(sorted(libs)) or "not found"
    return f"torch {torch.__version__}, HIP {torch.version.hip}, hipBLASLt {blaslt}"


def _assert_same_bits(out, ref, what):
    assert torch.equal(_bits(out), _bits(ref)), (
        f"{what}: bits differ from F.linear on {_stack()}; "
        "bit identity is stated for ROCm 10.2"
    )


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


def test_bit_identical_to_default(
    m, n, k, kinds=("randn", "neg_zero", "subnormal", "nan_inf", "overflow")
):
    """Same raw bits as F.linear for every input kind, plus FP32-reference accuracy."""
    for i, kind in enumerate(kinds):
        x, w = _special(m, n, k, kind, 1000 * m + i)
        out = skinny_gemm(x, w, 3)
        _assert_same_bits(out, F.linear(x, w), f"{kind} M={m} N={n} K={k}")
        if kind != "overflow":
            ref = F.linear(x.float(), w.float()).to(dtypes.bf16).float()
            close = torch.isclose(
                out.float(), ref, rtol=1e-2, atol=1e-2, equal_nan=True
            )
            assert close.all(), f"{kind} M={m} N={n} K={k}: {int((~close).sum())} off"


def test_public_entry_layouts(m=4):
    for n, k in SKINNY_SMALL_M_NK:
        row = {"libtype": "skinny", "solidx": 3, "splitK": 0, "kernelName": ""}
        x = torch.randn(m, k, device="cuda").to(dtypes.bf16)
        w = torch.randn(n, k, device="cuda").to(dtypes.bf16)
        padded_w = torch.randn(n, k + 1, device="cuda").to(dtypes.bf16)[:, :k]
        offset_x = torch.randn(m * k + 1, device="cuda").to(dtypes.bf16)[1:].view(m, k)
        offset_w = torch.randn(n * k + 1, device="cuda").to(dtypes.bf16)[1:].view(n, k)
        cases = {
            "padded weight": (x, padded_w, "torch"),
            "activation offset": (offset_x, w, "torch"),
            "weight offset": (x, offset_w, "torch"),
            "contiguous": (x, w, "skinny"),
        }
        taken = []

        def spy(name):
            real = tuned_gemm.solMap[name]

            def run(*args, **kwargs):
                taken.append(name)
                return real(*args, **kwargs)

            return run

        spies = {name: spy(name) for name in ("skinny", "torch")}
        with (
            mock.patch.object(tuned_gemm, "get_GEMM_A16W16_config", lambda **_: row),
            mock.patch.dict(tuned_gemm.solMap, spies),
        ):
            for name, (a, b, path) in cases.items():
                taken.clear()
                out = tuned_gemm.gemm_a16w16(a, b)
                assert taken == [path], f"{name}: ran {taken}, expected {path}"
                _assert_same_bits(out, F.linear(a, b), name)
            sentinel = 0x7FA5
            out_cases = {
                "out with a 16-byte storage offset": (n, 8, "skinny"),
                "out with padded rows": (n + 1, 0, "torch"),
                "out with a 2-byte storage offset": (n, 1, "torch"),
            }
            for name, (ld, start, path) in out_cases.items():
                size = start + m * ld + 8

                def guarded():
                    buf = torch.full(
                        (size,), sentinel, dtype=torch.int16, device="cuda"
                    )
                    return buf, buf.view(dtypes.bf16).as_strided((m, n), (ld, 1), start)

                buf, out = guarded()
                taken.clear()
                tuned_gemm.gemm_a16w16_out(x, w, out)
                assert taken == [path], f"{name}: ran {taken}, expected {path}"
                if path == "skinny":
                    ref = F.linear(x, w)
                else:
                    ref = torch.mm(x, w.t(), out=guarded()[1])
                _assert_same_bits(out, ref, name)
                rest = torch.ones(size, dtype=torch.bool, device="cuda")
                rest.as_strided((m, n), (ld, 1), start).fill_(False)
                assert (buf[rest] == sentinel).all(), f"{name}: wrote outside out"
    torch.cuda.synchronize()


def test_bad_inputs_raise():
    n, k = SKINNY_SMALL_M_NK[0]
    w = torch.randn(n, k, device="cuda").to(dtypes.bf16)
    cases = [
        (torch.randn(17, k, device="cuda").to(dtypes.bf16), w),
        (torch.randn(4, k, device="cuda").to(dtypes.fp16), w.to(dtypes.fp16)),
        (
            torch.randn(4, k, device="cuda").to(dtypes.bf16),
            torch.randn(n + 1, k, device="cuda").to(dtypes.bf16),
        ),
        (
            torch.randn(4, k - 8, device="cuda").to(dtypes.bf16),
            w[:, : k - 8].contiguous(),
        ),
        (
            torch.randn(4, k, device="cuda").to(dtypes.bf16),
            torch.randn(SKINNY_SMALL_M_NK[1][0], k, device="cuda").to(dtypes.bf16),
        ),
    ]
    for x, ww in cases:
        out = torch.empty(x.shape[0], ww.shape[0], dtype=x.dtype, device="cuda")
        try:
            aiter.skinny_small_m_bf16(ww, x, out)
        except RuntimeError:
            continue
        raise AssertionError(
            f"no error for x={tuple(x.shape)} {x.dtype} w={tuple(ww.shape)}"
        )
    torch.cuda.synchronize()


def test_shape_gate():
    n, k = SKINNY_SMALL_M_NK[0]
    assert is_skinny_small_m_shape(16, n, k, dtypes.bf16, "gfx942")
    assert not is_skinny_small_m_shape(17, n, k, dtypes.bf16, "gfx942")
    assert not is_skinny_small_m_shape(8, n, k, dtypes.fp16, "gfx942")
    assert not is_skinny_small_m_shape(8, n, k, dtypes.bf16, "gfx950")
    assert not is_skinny_small_m_shape(8, n + 16, k, dtypes.bf16, "gfx942")
    for n1, k1 in SKINNY_SMALL_M_NK:
        for n2, k2 in SKINNY_SMALL_M_NK:
            if (n1, k2) not in SKINNY_SMALL_M_NK:
                assert not is_skinny_small_m_shape(8, n1, k2, dtypes.bf16, "gfx942")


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
        test_public_entry_layouts()
        print("ok")
