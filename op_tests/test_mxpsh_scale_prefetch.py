# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""mxpsh ``_sp`` (scale_prefetch): the prefetch pipeline reads each K-tile's row
scales one step early. kernelName round trip, and bit-identical output to the
same kernel without ``_sp`` (same MFMAs, same K order) on the DeepSeek-V4.1
decode rows that select it plus deep-prefetch configs (PF >= 5, whose prologue
scale chunks join an earlier asyncmark group)."""

import pytest
import torch

from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.gemm_tune.flydsl_gemm_mxscale_preshuffle_common import (
    make_kernel_name,
    parse_kernel_name,
)

_GFX950 = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx950",
    reason="needs a gfx950 GPU",
)


@pytest.mark.parametrize("nt", [False, True])
@pytest.mark.parametrize("sp", [False, True])
def test_kernel_name_round_trip(nt, sp):
    name = make_kernel_name(
        64, 128, 256, "fp8", "fp8", "bf16", 4, 1, 2,
        prefetch=True, b_nt=nt, scale_prefetch=sp,
    )  # fmt: skip
    assert name.endswith("_pf" + ("_nt" if nt else "") + ("_sp" if sp else ""))
    p = parse_kernel_name(name)
    assert p["prefetch"] and p["b_nt"] is nt and p["scale_prefetch"] is sp
    assert parse_kernel_name(name + "_x") is None
    assert parse_kernel_name(name.replace("_pf", "_sp_pf", 1)) is None  # _sp is last


def _operands(m, n, k, w_block, seed=0):
    from aiter.ops.shuffle import shuffle_weight

    g = torch.Generator(device="cuda").manual_seed(seed)
    xq = (torch.randn(m, k, device="cuda", generator=g) * 2).to(dtypes.fp8)
    wq = (torch.randn(n, k, device="cuda", generator=g) * 2).to(dtypes.fp8)
    xs = torch.randint(
        118, 136, (m, k // 32), dtype=torch.uint8, device="cuda", generator=g
    ).view(dtypes.fp8_e8m0)
    wr = n // 32 if w_block == "32x32" else n
    ws = torch.randint(
        118, 136, (wr, k // 32), dtype=torch.uint8, device="cuda", generator=g
    ).view(dtypes.fp8_e8m0)
    return xq, xs, shuffle_weight(wq, layout=(16, 16)), ws


def _nan_out(m, n):
    """bf16 output filled with NaN: an element the kernel never stores fails the comparison."""
    return torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")


@_GFX950
@pytest.mark.parametrize(
    "m,n,k,kernel",
    [
        # DeepSeek-V4.1 decode rows (dsv41 mxscale table)
        (192, 1792, 5120, "48x32x512_F8_F8_B16_w2_x4_sk1"),
        (192, 4608, 5120, "64x64x512_F8_F8_B16_w4_x4_sk1"),
        (288, 4608, 5120, "96x64x256_F8_F8_B16_w4_x4_sk1"),
        (384, 4608, 5120, "64x128x256_F8_F8_B16_w4_x1_sk1"),
        (192, 5120, 2304, "64x64x256_F8_F8_B16_w2_x4_sk1"),
        (288, 5120, 2304, "48x128x256_F8_F8_B16_w4_x2_sk1"),
        (288, 5120, 8192, "96x128x256_F8_F8_B16_w2_x4_sk2"),  # split-K + reduce
        (384, 5120, 8192, "64x128x256_F8_F8_B16_w4_x1_sk1"),
        # deep prefetch (PF 7-8), partial last M tile
        (200, 1792, 5120, "32x64x128_F8_F8_B16_w2_x4_sk1"),
        (100, 1024, 4096, "32x32x256_F8_F8_B16_w2_x4_sk1"),
    ],
)
@pytest.mark.parametrize("w_block", ["32x32", "1x32"])
def test_sp_bit_identical(m, n, k, kernel, w_block):
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950

    xq, xs, wsh, ws = _operands(m, n, k, w_block)
    base = f"flydsl_mxpsh_{kernel}_pf"
    ref = _nan_out(m, n)
    run_gemm_a8w8_mxfp8_gfx950(xq, wsh, xs, ws, ref, base)
    assert not ref.isnan().any()
    for _ in range(5):  # a scale read racing its DMA shows up as a flaky mismatch
        got = _nan_out(m, n)
        run_gemm_a8w8_mxfp8_gfx950(xq, wsh, xs, ws, got, base + "_sp")
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16))


def test_sp_needs_prefetch():
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import (
        flydsl_mxscale_preshuffle_gemm,
    )

    with pytest.raises(ValueError, match="scale_prefetch"):
        flydsl_mxscale_preshuffle_gemm(
            torch.empty(32, 256, dtype=dtypes.fp8),
            torch.empty(64, 256, dtype=dtypes.fp8),
            torch.empty(32, 8, dtype=dtypes.fp8_e8m0),
            torch.empty(64, 8, dtype=dtypes.fp8_e8m0),
            torch.empty(32, 64, dtype=torch.bfloat16),
            a_dtype="fp8",
            b_dtype="fp8",
            tile_m=32,
            tile_n=64,
            tile_k=256,
            a_scale_block="1x32",
            b_scale_block="1x32",
            a_scale_layout="row",
            b_scale_layout="row",
            scale_prefetch=True,
        )
