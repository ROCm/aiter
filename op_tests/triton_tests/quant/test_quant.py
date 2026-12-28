# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.quant import (
    dynamic_per_tensor_quant_fp8_i8,
    dynamic_per_token_quant_fp8_i8,
    static_per_tensor_quant_fp8_i8,
)
from aiter.ops.triton.utils.types import get_fp8_e4m3_dtype

DEBUG = False


def torch_static_per_tensor_quant_fp8_i8(out, x, scale, dtype_quant):
    out = (x / scale).to(dtype_quant)

    return out


@pytest.mark.parametrize(
    "M, N",
    [
        (1, 32),
        (32, 32),
        (2, 16),
        (10, 128),
        (32, 8192),
        (1024, 128),
        (2048, 1024),
        (193, 75),
    ],
)
@pytest.mark.parametrize("dtype_in", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dtype_quant", [torch.int8, get_fp8_e4m3_dtype()])
def test_static_per_tensor_quant(M: int, N: int, dtype_in, dtype_quant):
    torch.manual_seed(20)
    x = torch.randn((M, N), dtype=dtype_in, device="cuda")
    scale = torch.randn(1, dtype=torch.float32, device="cuda")

    torch_out = torch.zeros((M, N), dtype=dtype_quant, device="cuda")
    torch_out = torch_static_per_tensor_quant_fp8_i8(torch_out, x, scale, dtype_quant)

    triton_out = torch.empty_like(x, dtype=dtype_quant, device="cuda")
    triton_out = static_per_tensor_quant_fp8_i8(triton_out, x, scale)

    # Note: Torch doesn't support comparing fp8 type
    torch.testing.assert_close(
        triton_out.to(dtype=torch.float32),
        torch_out.to(dtype=torch.float32),
        atol=1e-02,
        rtol=1e-02,
    )


def torch_dynamic_per_tensor_quant_fp8_i8(x, dtype_quant):
    # Triton does max and scale in f32 so we need to match precision here.
    x_f32 = x.to(torch.float32)
    x_max = torch.max(torch.abs(x_f32))
    dtype_max = (
        torch.iinfo(dtype_quant).max
        if dtype_quant == torch.int8
        else torch.finfo(dtype_quant).max
    )
    scale_out = x_max.to(torch.float32) / dtype_max

    out = (x_f32 / scale_out).to(dtype=dtype_quant)

    return out, torch.tensor([scale_out], dtype=torch.float32, device=x.device)


@pytest.mark.parametrize(
    "M, N", [(1, 32), (32, 32), (2, 16), (10, 128), (32, 8192), (93, 75)]
)
@pytest.mark.parametrize("dtype_in", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dtype_quant", [torch.int8, get_fp8_e4m3_dtype()])
def test_dynamic_per_tensor_quant(M: int, N: int, dtype_in, dtype_quant):
    torch.manual_seed(20)
    x = torch.randn((M, N), dtype=dtype_in, device="cuda")

    torch_out, torch_scale_out = torch_dynamic_per_tensor_quant_fp8_i8(x, dtype_quant)

    triton_out = torch.empty_like(x, dtype=dtype_quant, device="cuda")
    triton_scale_out = torch.zeros(1, dtype=torch.float32, device="cuda")
    triton_out, triton_scale_out = dynamic_per_tensor_quant_fp8_i8(
        triton_out, x, triton_scale_out
    )

    torch.testing.assert_close(
        triton_scale_out,
        torch_scale_out,
        atol=1e-01,
        rtol=1e-01,
    )

    # Note: Torch doesn't support comparing fp8 type yet
    torch.testing.assert_close(
        triton_out.to(dtype=torch.float32),
        torch_out.to(dtype=torch.float32),
        atol=1e-01,
        rtol=1e-01,
    )


def torch_dynamic_per_token_quant_fp8_i8(x, dtype_quant):
    x_max, _ = torch.max(torch.abs(x), axis=-1)
    dtype_max = (
        torch.iinfo(dtype_quant).max
        if dtype_quant == torch.int8
        else torch.finfo(dtype_quant).max
    )
    scale_out = x_max.to(torch.float32) / dtype_max

    scale_recip = 1 / scale_out[:, None]
    out = x * scale_recip
    out = out.to(dtype_quant)

    return out, scale_out


@pytest.mark.parametrize(
    "M, N",
    [
        (256, 13),
        (2, 16),
        (1, 32),
        (32, 32),
        (192, 96),
        (1024, 128),
        (48, 96),
        (400, 400),
        (32, 4096),
    ],
)
@pytest.mark.parametrize("dtype_in", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dtype_quant", [torch.int8, get_fp8_e4m3_dtype()])
def test_dynamic_per_token_quant(M: int, N: int, dtype_in, dtype_quant):
    torch.manual_seed(20)
    x = torch.rand((M, N), dtype=dtype_in, device="cuda")

    torch_out, torch_scale_out = torch_dynamic_per_token_quant_fp8_i8(x, dtype_quant)

    triton_scale_out = torch.zeros(M, dtype=torch.float32, device="cuda")
    triton_out = torch.empty_like(x, dtype=dtype_quant, device="cuda")
    triton_out, triton_scale_out = dynamic_per_token_quant_fp8_i8(
        triton_out, x, triton_scale_out
    )

    if DEBUG:
        print(f"Torch_Scale={torch_scale_out}")
        print(f"Triton_Scale={triton_scale_out}")

        print(f"x={x}")
        print(f"Torch_out={torch_out}")
        print(f"Triton_out={triton_out}")

    torch.testing.assert_close(
        triton_scale_out,
        torch_scale_out,
        atol=1e-01,
        rtol=1e-01,
    )

    # Note: Torch doesn't support comparing fp8 type yet
    torch.testing.assert_close(
        triton_out.to(dtype=torch.float32),
        torch_out.to(dtype=torch.float32),
        atol=1e-01,
        rtol=1e-01,
    )


@pytest.mark.parametrize(
    "layout",
    [
        "strided_input",
        "strided_output",
        "3d_output",
        "flat_output",
        "strided_input_flat_output",
        "strided_input_spare_rows",
    ],
)
def test_dynamic_per_token_quant_row_strides(layout, M=16, N=128):
    torch.manual_seed(20)
    x = torch.rand((M, 2 * N), dtype=torch.float32, device="cuda")[:, :N]
    if not layout.startswith("strided_input"):
        x = x.contiguous()
    # The output takes a quarter of buf. The rest must stay 0.
    buf = torch.zeros((M, 4 * N), dtype=torch.int8, device="cuda")
    if layout == "strided_output":
        qx, rest = buf[:, :N], buf[:, N:]
    else:
        qx, rest = buf[: M // 4].view(M, N), buf[M // 4 :]
    if layout == "3d_output":
        # per_token_quant_triton passes an N-D output with a 2D view of its input.
        qx = qx.view(4, M // 4, N)
    elif layout.endswith("flat_output"):
        qx = qx.view(-1)
    elif layout == "strided_input_spare_rows":
        qx = buf[: M // 2].view(2 * M, N)

    torch_out, torch_scale_out = torch_dynamic_per_token_quant_fp8_i8(x, torch.int8)
    scale_out = torch.zeros(M, dtype=torch.float32, device="cuda")
    dynamic_per_token_quant_fp8_i8(qx, x, scale_out)

    torch.testing.assert_close(scale_out, torch_scale_out)
    torch.testing.assert_close(qx.reshape(-1, N)[:M], torch_out, atol=1, rtol=0)
    assert not rest.any()


def test_dynamic_per_token_quant_row_strides_longer_output(M=16, N=128):
    # qx has another row length and another number of elements than the rows. It gets
    # the rows at the row stride of x, 2 * N. The last row ends at the end of qx.
    torch.manual_seed(20)
    x = torch.rand((M, 2 * N), dtype=torch.float32, device="cuda")[:, :N]
    qx = torch.zeros((2 * M - 1) * N, dtype=torch.int8, device="cuda")

    torch_out, torch_scale_out = torch_dynamic_per_token_quant_fp8_i8(x, torch.int8)
    scale_out = torch.zeros(M, dtype=torch.float32, device="cuda")
    dynamic_per_token_quant_fp8_i8(qx, x, scale_out)

    torch.testing.assert_close(scale_out, torch_scale_out)
    torch.testing.assert_close(qx.view(-1, N)[::2], torch_out, atol=1, rtol=0)
    assert not qx.view(-1, N)[1::2].any()


@pytest.mark.parametrize("layout", ["too_few_rows", "too_short", "gaps"])
def test_dynamic_per_token_quant_output_too_small(layout, M=16, N=128):
    x = torch.rand((M, 2 * N), dtype=torch.float32, device="cuda")[:, :N]
    # qx is a part of buf: a store past qx, at the row stride N or 2 * N, stays in buf.
    buf = torch.zeros((M, 4 * N), dtype=torch.int8, device="cuda")
    qx = {
        "too_few_rows": buf.view(-1, N)[: M - 1],
        "too_short": buf.view(-1)[: (2 * M - 1) * N - 1],
        "gaps": buf[:, : 2 * N],
    }[layout]
    scale_out = torch.zeros(M, dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError, match="cannot hold"):
        dynamic_per_token_quant_fp8_i8(qx, x, scale_out)
    assert not buf.any()


def test_dynamic_per_token_quant_large_row_offset(N=128):
    # Row 2 of qx starts 2**31 elements after row 0, at the end of buf. A 32-bit
    # offset puts it 2**31 elements before row 0, at the start of buf.
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 5 * 2**30:
        pytest.skip("needs 5 GiB of free memory for a 4 GiB buffer")
    torch.manual_seed(20)
    x = torch.rand((3, N), dtype=torch.float32, device="cuda")
    buf = torch.empty(2**32 + N, dtype=torch.int8, device="cuda")
    qx = buf.as_strided((3, N), (2**30, 1), 2**31)
    qx.zero_()
    buf[:N] = 0

    torch_out, torch_scale_out = torch_dynamic_per_token_quant_fp8_i8(x, torch.int8)
    scale_out = torch.zeros(3, dtype=torch.float32, device="cuda")
    dynamic_per_token_quant_fp8_i8(qx, x, scale_out)

    # Compare copies, so that buf is free for the later tests.
    out, before_out = qx.clone(), buf[:N].clone()
    del qx, buf
    torch.cuda.empty_cache()

    torch.testing.assert_close(scale_out, torch_scale_out)
    assert not before_out.any()
    torch.testing.assert_close(out, torch_out, atol=1, rtol=0)


def test_dynamic_per_tensor_quant_large_row_offset(N=2048):
    # Row 2 of x starts 2**31 elements after row 0, at the end of buf. A 32-bit
    # offset reads it 2**31 elements before row 0, at the start of buf.
    # N=2048: the static kernel that writes the output then has one row in a tile.
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 9 * 2**30:
        pytest.skip("needs 9 GiB of free memory for an 8 GiB buffer")
    torch.manual_seed(20)
    buf = torch.empty(2**32 + N, dtype=torch.float16, device="cuda")
    buf[:N] = 0
    x = buf.as_strided((3, N), (2**30, 1), 2**31)
    x.copy_(torch.rand((3, N), dtype=torch.float32, device="cuda"))
    x[2] *= 4  # row 2 has the largest value, so it sets the scale

    torch_out, torch_scale_out = torch_dynamic_per_tensor_quant_fp8_i8(x, torch.int8)
    out = torch.zeros((3, N), dtype=torch.int8, device="cuda")
    scale_out = torch.zeros(1, dtype=torch.float32, device="cuda")
    dynamic_per_tensor_quant_fp8_i8(out, x, scale_out)
    del x, buf
    torch.cuda.empty_cache()

    torch.testing.assert_close(scale_out, torch_scale_out)
    torch.testing.assert_close(out, torch_out, atol=1, rtol=0)
