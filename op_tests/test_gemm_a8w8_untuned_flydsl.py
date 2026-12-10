# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gemm_a8w8 (row-major B) on a shape with no tuned row: the gfx950 FlyDSL
defaults (the 1-wave tile of a launch of less than one row block, the 8-wave
block of a grid that fills the device), and the CK default kernel everywhere
else."""

import pytest
import torch

import aiter
from aiter import dtypes
from aiter.ops import gemm_op_a8w8 as gemm_mod

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="a8w8 untuned-shape tests require a CUDA/HIP device",
)

GFX = gemm_mod.get_gfx() if torch.cuda.is_available() else None
needs_gfx950 = pytest.mark.skipif(GFX != "gfx950", reason="gfx950 default pick")

TILE_I8 = "flydsl_a8w8_1w_16x16x128_I8_I8_B16"
TILE_F8 = "flydsl_a8w8_1w_16x16x128_F8_F8_B16"
BLOCK_I8 = "flydsl_a8w8_8w_256x256x128_I8_I8_B16"
BLOCK_F8 = "flydsl_a8w8_8w_256x256x128_F8_F8_B16"


@pytest.mark.parametrize(
    "m, n, k, int8, cu_num, name",
    [
        (1, 1280, 8192, True, 256, TILE_I8),
        (15, 4096, 1024, True, 256, TILE_I8),
        (15, 4096, 1024, False, 256, TILE_F8),
        (9, 100, 5120, False, 256, TILE_F8),
        # a full row block or more, fewer rows than an 8-wave block
        (16, 4096, 1024, True, 256, None),
        (16, 1280, 8192, False, 256, None),
        (17, 1280, 8192, True, 256, None),
        (255, 131072, 8192, True, 256, None),
        # 8-wave blocks: 16 waves a CU on the grid, and as many K steps
        (256, 131072, 1024, True, 256, BLOCK_I8),
        (2048, 16384, 1024, False, 256, BLOCK_F8),
        (4096, 8192, 8192, True, 256, BLOCK_I8),
        (2048, 8192, 1024, True, 128, BLOCK_I8),
        (256, 130816, 1024, True, 256, None),
        (2048, 10240, 8192, True, 256, None),
        (4096, 1280, 8192, False, 256, None),
        (512, 207616, 128, False, 256, None),
        (2048, 16384, 1000, True, 256, None),
        # more 16-column blocks than CUs
        (15, 4100, 1024, True, 256, None),
        (1, 8192, 1024, False, 256, None),
        (15, 4096, 1024, True, 128, None),
        (15, 2048, 1024, True, 128, TILE_I8),
        # shapes the kernel does not take: K not in 128 steps, N not in 4s
        (15, 1280, 1000, True, 256, None),
        (15, 1282, 1024, True, 256, None),
    ],
)
def test_flydsl_a8w8_untuned_kernel(m, n, k, int8, cu_num, name):
    pytest.importorskip("flydsl")
    assert gemm_mod._flydsl_a8w8_untuned_kernel(m, n, k, int8, cu_num) == name


def _inputs(m, n, k, int8, dtype):
    """Operands as the CK tuner makes them: INT8 with scales of the output's
    dtype, FP8 per-token quantized with fp32 scales."""
    torch.manual_seed(m)
    if int8:
        x = torch.randint(-20, 20, (m, k), dtype=dtypes.i8, device="cuda")
        w = torch.randint(-20, 20, (n, k), dtype=dtypes.i8, device="cuda")
        xs = torch.rand([m, 1], dtype=dtype, device="cuda")
        ws = torch.rand([1, n], dtype=dtype, device="cuda")
        return x, w, xs, ws
    x, xs = aiter.pertoken_quant(
        torch.randn((m, k), dtype=dtypes.bf16, device="cuda"), quant_dtype=dtypes.fp8
    )
    w, ws = aiter.pertoken_quant(
        torch.randn((n, k), dtype=dtypes.bf16, device="cuda"), quant_dtype=dtypes.fp8
    )
    return x, w, xs, ws


def _run(monkeypatch, m, n, k, int8, **kwargs):
    """The public op with the tuned lookup off: (output, FlyDSL kernels run,
    the CK default kernel's output)."""
    ran = []
    flydsl = gemm_mod.gemm_a8w8_flydsl

    def spy(XQ, WQ, x_scale, w_scale, Out, kernel_name):
        out = flydsl(XQ, WQ, x_scale, w_scale, Out, kernel_name)
        if out is not None:
            ran.append(kernel_name)
        return out

    monkeypatch.setattr(gemm_mod, "gemm_a8w8_flydsl", spy)
    monkeypatch.setattr(
        gemm_mod, "get_GEMM_config_with_quant_type", lambda *a, **kw: None
    )
    x, w, xs, ws = _inputs(m, n, k, int8, kwargs.get("dtype", dtypes.bf16))
    out = aiter.gemm_a8w8(x, w, xs, ws, **kwargs)
    ck = torch.empty(m, n, dtype=out.dtype, device="cuda")
    gemm_mod.gemm_a8w8_ck(x, w, xs, ws, ck, kwargs.get("bias"), 0)
    return out, ran, ck


@needs_gfx950
@pytest.mark.parametrize("int8", [True, False])
@pytest.mark.parametrize(
    "m, n, k, names",
    [
        (1, 1280, 8192, (TILE_I8, TILE_F8)),
        (15, 4096, 1024, (TILE_I8, TILE_F8)),
        (5, 100, 512, (TILE_I8, TILE_F8)),
        (2048, 16384, 1024, (BLOCK_I8, BLOCK_F8)),
        (300, 131072, 1024, (BLOCK_I8, BLOCK_F8)),
    ],
)
@pytest.mark.parametrize("dtype", [dtypes.bf16, dtypes.fp16])
def test_gemm_a8w8_untuned_runs_flydsl(monkeypatch, m, n, k, names, int8, dtype):
    pytest.importorskip("flydsl")
    out, ran, ck = _run(monkeypatch, m, n, k, int8, dtype=dtype)
    assert ran == [names[0] if int8 else names[1]]
    assert out.dtype == dtype and out.shape == (m, n)
    # two kernels, two summation orders: within the output dtype's rounding
    torch.testing.assert_close(out.float(), ck.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("int8", [True, False])
@pytest.mark.parametrize(
    "m, n, k",
    [
        (16, 1280, 8192),
        (17, 1280, 8192),
        (15, 4100, 1024),
        (256, 8192, 512),
        (2048, 10240, 2048),
    ],
)
def test_gemm_a8w8_untuned_other_shapes_run_ck(monkeypatch, m, n, k, int8):
    out, ran, ck = _run(monkeypatch, m, n, k, int8)
    assert ran == []
    assert torch.equal(out, ck)


def test_gemm_a8w8_untuned_calls_flydsl_does_not_take_run_ck(monkeypatch):
    m, n, k = 15, 1280, 1024
    bias = torch.zeros(n, dtype=dtypes.bf16, device="cuda")
    out, ran, ck = _run(monkeypatch, m, n, k, True, bias=bias)
    assert ran == [] and torch.equal(out, ck)
    out, ran, ck = _run(monkeypatch, m, n, k, True, splitK=0)
    assert ran == [] and torch.equal(out, ck)


def test_gemm_a8w8_untuned_other_arch_runs_ck(monkeypatch):
    monkeypatch.setattr(gemm_mod, "get_gfx", lambda: "gfx942")
    out, ran, ck = _run(monkeypatch, 15, 1280, 1024, True)
    assert ran == [] and torch.equal(out, ck)
