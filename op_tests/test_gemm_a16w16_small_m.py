# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""BF16 small-M GEMMs on gfx942: the same bits as the default gemm_a16w16 route."""

import os
import sys
import tempfile
from types import SimpleNamespace
from unittest import mock

import pandas as pd
import pytest
import torch

import aiter.ops.asm.gemm_a16w16_small_m as small_m_asm
from aiter import tuned_gemm
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.asm.gemm_a16w16_small_m import gemm_a16w16_small_m, select_kernel
from aiter.utility import dtypes

SHAPES = (
    (256, 7168),
    (288, 4096),
    (192, 4096),
    (256, 4096),
    (608, 4096),
    (1024, 4096),
    (64, 2048),
    (128, 2048),
    (256, 2048),
    (256, 3072),
    (304, 5120),
    (128, 6144),
    (304, 8192),
    (4096, 384),
    (4096, 3456),
    (6144, 7168),
    (6288, 7168),
    (7168, 1536),
)
KINDS = ("randn", "range", "cancel", "neg_zero", "subnormal", "nan_inf", "overflow")


def unsupported():
    if get_gfx_runtime() != "gfx942" or get_cu_num() != 304:
        return "built for gfx942 with 304 CUs"
    return None


def bits(t):
    return t.contiguous().view(torch.int16)


def make(m, n, k, kind, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, device="cuda", generator=g)
    w = torch.randn(n, k, device="cuda", generator=g)
    if kind == "range":
        x *= torch.exp2(
            torch.randint(-10, 11, (m, k), device="cuda", generator=g).float()
        )
    elif kind == "cancel":
        h = k // 2
        w[:, h:] = w[:, :h]
        x[:, h:] = -x[:, :h] * (1 + 2.0**-7)
    elif kind == "neg_zero":
        x[0] = -0.0
        w[: n // 2] = -0.0
        x[-1, ::2] = -0.0
    elif kind == "subnormal":
        x[0] = 1e-39 * torch.sign(x[0])
        w[:7] = 1e-39
        x[-1, : k // 2] *= 1e-36
    elif kind == "nan_inf":
        x[0, 3] = float("nan")
        x[-1, 5] = float("inf")
        w[1, 7] = float("-inf")
        w[2, 9] = float("nan")
        w[3] = 0.0
    elif kind == "overflow":
        x *= 3.0e18
        w *= 3.0e18
    return x.to(dtypes.bf16), w.to(dtypes.bf16)


def default_route(x, w):
    with mock.patch.object(
        tuned_gemm, "gemm_a16w16_small_m_supports", lambda *a: False
    ):
        return tuned_gemm.gemm_a16w16(x, w)


def check_bits():
    fails = cells = 0
    for n, k in SHAPES:
        for m in range(1, 17):
            if select_kernel(m, n, k) is None:
                continue
            cells += 1
            for i, kind in enumerate(KINDS):
                x, w = make(m, n, k, kind, 1000 * m + i)
                with mock.patch.object(
                    tuned_gemm, "gemm_a16w16_small_m", wraps=gemm_a16w16_small_m
                ) as spy:
                    out = tuned_gemm.gemm_a16w16(x, w)
                diff = int((bits(out) != bits(default_route(x, w))).sum())
                if diff or spy.call_count != 1:
                    fails += 1
                    print(
                        f"FAIL M={m} N={n} K={k} {kind} diff={diff} calls={spy.call_count}"
                    )
            x[0, 0] = 1.0
            w[0] = 0.0
            w[0, 0] = 1.0
            y = w.clone()
            y[0, 0] = 2.0
            if torch.equal(
                bits(tuned_gemm.gemm_a16w16(x, w)), bits(tuned_gemm.gemm_a16w16(x, y))
            ):
                fails += 1
                print(
                    f"FAIL M={m} N={n} K={k}: a changed weight did not change the output"
                )
    print(f"bits: {cells} (M, N, K) x {len(KINDS)} inputs, fails={fails}")
    return fails


def check_routing():
    m, n, k = 4, 4096, 384
    x, w = make(m, n, k, "randn", 7)
    wide = torch.zeros(n, k + 8, dtype=dtypes.bf16, device="cuda")
    wide[:, :k] = w
    shifted = torch.zeros(m * k + 1, dtype=dtypes.bf16, device="cuda")[1:].view(m, k)
    shifted.copy_(x)
    bias = torch.ones(n, dtype=dtypes.bf16, device="cuda")
    ref = default_route(x, w)
    sentinel = torch.full((m, n + 8), 3.0, dtype=dtypes.bf16, device="cuda")
    cases = {
        "contiguous": (lambda: tuned_gemm.gemm_a16w16(x, w), 1, ref),
        "batched": (
            lambda: tuned_gemm.gemm_a16w16(x.view(2, 2, k), w).view(m, n),
            1,
            ref,
        ),
        "out": (lambda: tuned_gemm.tgemm.mm(x, w, out=torch.empty_like(ref)), 1, ref),
        "padded out": (lambda: tuned_gemm.tgemm.mm(x, w, out=sentinel[:, :n]), 0, ref),
        "padded weight": (lambda: tuned_gemm.gemm_a16w16(x, wide[:, :k]), 0, ref),
        "2-byte offset": (lambda: tuned_gemm.gemm_a16w16(shifted, w), 0, ref),
        "bias": (lambda: tuned_gemm.gemm_a16w16(x, w, bias=bias), 0, None),
        "FP32 output": (
            lambda: tuned_gemm.gemm_a16w16(x, w, otype=torch.float32),
            0,
            None,
        ),
        "M 17": (lambda: tuned_gemm.gemm_a16w16(x[:1].repeat(17, 1), w), 0, None),
    }
    fails = 0
    for name, (call, want, expect) in cases.items():
        with mock.patch.object(
            tuned_gemm, "gemm_a16w16_small_m", wraps=gemm_a16w16_small_m
        ) as spy:
            out = call()
        ok = spy.call_count == want and (
            expect is None or torch.equal(bits(out), bits(expect))
        )
        fails += not ok
        print(f"{'ok' if ok else 'FAIL'} {name}: calls={spy.call_count}")
    ok = bool((sentinel[:, n:] == 3.0).all())
    fails += not ok
    print(f"{'ok' if ok else 'FAIL'} padded out: nothing written past N")
    for probe, other in (("get_gfx_runtime", "gfx950"), ("get_cu_num", 256)):
        with mock.patch.object(small_m_asm, probe, lambda v=other: v):
            ok = not small_m_asm.gemm_a16w16_small_m_supports(x, w)
        fails += not ok
        print(f"{'ok' if ok else 'FAIL'} not supported on {other}")
    return fails


def clear_lookup():
    tuned_gemm.get_GEMM_A16W16_config_.cache_clear()
    tuned_gemm.get_GEMM_A16W16_config.cache_clear()


def check_tuned_row(m, n, k):
    x, w = make(m, n, k, "randn", 11)
    row = {
        "gfx": "gfx942",
        "cu_num": 304,
        "M": m,
        "N": n,
        "K": k,
        "bias": False,
        "dtype": "torch.bfloat16",
        "outdtype": "torch.bfloat16",
        "scaleAB": False,
        "bpreshuffle": False,
        "libtype": "torch",
        "solidx": 0,
    }
    cases = {
        "row without us": (row, 0),
        "row with us": ({**row, "us": 1.0}, 0),
        "row of another M": ({**row, "M": 64}, 1),
    }
    fails = 0
    for name, (cells, want) in cases.items():
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tuned.csv")
            pd.DataFrame([cells]).to_csv(path, index=False)
            configs = SimpleNamespace(AITER_CONFIG_GEMM_BF16_FILE=path)
            torch_gemm = mock.Mock(wraps=tuned_gemm.torch_gemm)
            with (
                mock.patch.object(tuned_gemm, "AITER_CONFIGS", configs),
                mock.patch.dict(tuned_gemm.solMap, {"torch": torch_gemm}),
                mock.patch.object(
                    tuned_gemm, "gemm_a16w16_small_m", wraps=gemm_a16w16_small_m
                ) as spy,
            ):
                clear_lookup()
                try:
                    tuned_gemm.gemm_a16w16(x, w)
                finally:
                    clear_lookup()
        calls = (spy.call_count, torch_gemm.call_count)
        ok = calls == (want, 1 - want)
        fails += not ok
        print(
            f"{'ok' if ok else 'FAIL'} M={m} N={n} K={k} {name}: small_m, torch calls={calls}"
        )
    return fails


def check_tuned_rows():
    # the second shape is Kimi-K3's KDA projection
    return check_tuned_row(4, 256, 4096) + check_tuned_row(6, 6288, 7168)


@pytest.mark.parametrize("check", [check_bits, check_routing, check_tuned_rows])
def test_small_m(check):
    reason = unsupported()
    if reason:
        pytest.skip(reason)
    assert check() == 0


def main():
    reason = unsupported()
    if reason:
        print(f"SKIP: {reason}")
        return 0
    fails = check_bits() + check_routing() + check_tuned_rows()
    print(f"{'PASSED' if fails == 0 else 'FAILED'} fails={fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
