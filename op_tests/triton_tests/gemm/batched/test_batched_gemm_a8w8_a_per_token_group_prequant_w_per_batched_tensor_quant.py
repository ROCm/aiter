# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch
import triton

from aiter.ops.triton.gemm.batched.batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant import (
    batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.types import get_fp8_dtypes, str_to_torch_dtype
from op_tests.triton_tests.gemm.gemm_shapes import get_shapes

e5m2_type, e4m3_type = get_fp8_dtypes()


def generate_batched_gemm_a16w8_inputs(
    B: int,
    M: int,
    N: int,
    K: int,
    dtype: torch.dtype | str,
    has_bias: bool,
    output: bool,
    layout: str = "TN",
    transpose_bm: bool = False,
):
    """
    Returns:
        - x: shape (B, M, K)
        - weight: shape (B, N, K)
        - x_scale: shape (B, M, 1)
        - w_scale: shape (B, 1, N)
    """
    torch.manual_seed(0)
    if isinstance(dtype, str):
        dtype = str_to_torch_dtype[dtype]
    if layout[0] == "T":
        x = (torch.rand((B, M, K), dtype=torch.float16, device="cuda") / 10).to(
            torch.bfloat16
        )
    else:
        x = (
            (torch.rand((B, K, M), dtype=torch.float16, device="cuda") / 10)
            .to(torch.bfloat16)
            .permute(0, 2, 1)
        )

    if layout[1] == "N":
        weight = (torch.rand((B, N, K), dtype=torch.float16, device="cuda") / 10).to(
            e4m3_type
        )
    else:
        weight = (
            (torch.rand((B, N, K), dtype=torch.float16, device="cuda") / 10)
            .to(e4m3_type)
            .permute(0, 2, 1)
        )

    w_scale = torch.rand([1], dtype=torch.float32, device="cuda")[0]
    if has_bias:
        bias = torch.rand([B, 1, N], dtype=dtype, device="cuda") * 10
    else:
        bias = None

    y = None
    if output:
        if transpose_bm:
            y = torch.empty((M, B, N), dtype=dtype, device=x.device)
        else:
            y = torch.empty((B, M, N), dtype=dtype, device=x.device)

    return x, weight, w_scale, bias, y


def run_torch(x, weight, w_scale, bias=None, dtype=torch.bfloat16, transpose_bm=True):
    B = x.size(0)
    M = x.size(1)
    N = weight.size(1)
    out = torch.empty(B, M, N, dtype=torch.bfloat16, device="cuda")
    w_bf16 = weight.to(torch.bfloat16) * w_scale.to(torch.bfloat16)
    out = torch.bmm(x, w_bf16.transpose(1, 2))
    if bias is not None:
        out = out + bias
    if transpose_bm:
        out = out.transpose(0, 1)
    return out.to(dtype)


def run_triton(
    x,
    weight,
    w_scale,
    group_size=128,
    bias=None,
    dtype=torch.bfloat16,
    y=None,
    transpose_bm=False,
    transpose_bm_in=False,
    backend=None,
    y_scale_out=None,
):
    return batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant(
        x,
        weight,
        w_scale,
        group_size=group_size,
        bias=bias,
        dtype=dtype,
        YQ=y,
        transpose_bm=transpose_bm,
        transpose_bm_in=transpose_bm_in,
        backend=backend,
        y_scale_out=y_scale_out,
    )


def skip_if_gluon_unavailable(backend):
    if backend == "gluon" and arch_info.get_arch() not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("gluon backend is gfx1250-only")


def skip_if_gluon_unsupported(backend, x, weight, bias):
    if backend != "gluon":
        return
    if bias is not None:
        pytest.skip("gluon backend does not support bias")
    from aiter.ops.triton.gemm.batched.batched_gemm_a16w8 import (
        is_batched_gemm_a16w8_supported,
    )

    if not is_batched_gemm_a16w8_supported(x, weight):
        pytest.skip("gluon backend needs bf16/fp16 X and fp8 WQ, both K-contiguous")


@pytest.mark.parametrize("y_per_token_quant", [False, True])
@pytest.mark.parametrize("backend", [None, "triton", "gluon"])
@pytest.mark.parametrize(
    "dtype, b, m, n, k, group_size, has_bias, output, transpose_bm",
    [
        (dtype, b, *shape, group_size, has_bias, output, transpose_bm)
        for output in [True, False]
        for dtype in ["bf16"]
        for b in [16]
        for shape in get_shapes(k_mult=32, max_size=8192 * 8192 * 8192)
        for group_size in [128]
        for has_bias in [True, False]
        for transpose_bm in [True, False]
    ],
)
def test_batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant(
    dtype,
    b,
    m,
    n,
    k,
    group_size,
    has_bias,
    output,
    transpose_bm,
    backend,
    y_per_token_quant,
):
    skip_if_gluon_unavailable(backend)
    if y_per_token_quant and (has_bias or not output or not transpose_bm):
        pytest.skip("y_scale_out needs a pre-allocated YQ, transpose_bm and no bias")
    if y_per_token_quant and backend == "gluon":
        pytest.skip("gluon backend does not support y_scale_out")
    torch.cuda.empty_cache()  # Helps avoid hangs in large tests

    dtype = str_to_torch_dtype[dtype]
    x, weight, w_scale, bias, y = generate_batched_gemm_a16w8_inputs(
        b, m, n, k, dtype, has_bias, output, transpose_bm=transpose_bm
    )
    skip_if_gluon_unsupported(backend, x, weight, bias)
    y_scale = None
    if y_per_token_quant:
        y = torch.empty((m, b, n), dtype=e4m3_type, device=x.device)
        y_scale = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    a = run_torch(x, weight, w_scale, bias, dtype, transpose_bm)
    b = run_triton(
        x,
        weight,
        w_scale,
        group_size=group_size,
        bias=bias,
        dtype=dtype,
        y=y,
        transpose_bm=transpose_bm,
        backend=backend,
        y_scale_out=y_scale,
    )
    if y_per_token_quant:
        b = b.float() * y_scale[:, :, None]

    triton.testing.assert_close(a, b, atol=0.1, rtol=0.1)


@pytest.mark.parametrize("backend", [None, "triton", "gluon"])
@pytest.mark.parametrize("transpose_bm", [True, False])
@pytest.mark.parametrize("b, m, n, k", [(16, 64, 512, 128), (128, 1536, 128, 512)])
def test_batched_gemm_a8w8_prequant_transpose_bm_in(b, m, n, k, transpose_bm, backend):
    skip_if_gluon_unavailable(backend)
    torch.cuda.empty_cache()
    dtype = torch.bfloat16
    x, weight, w_scale, _, _ = generate_batched_gemm_a16w8_inputs(
        b, m, n, k, dtype, has_bias=False, output=False
    )
    skip_if_gluon_unsupported(backend, x, weight, None)
    a = run_torch(x, weight, w_scale, None, dtype, transpose_bm)
    # (M, B, K) storage handed over as transpose_bm_in=True
    x_mbk = x.transpose(0, 1).contiguous()
    b_out = run_triton(
        x_mbk,
        weight,
        w_scale,
        dtype=dtype,
        transpose_bm=transpose_bm,
        transpose_bm_in=True,
        backend=backend,
    )
    triton.testing.assert_close(a, b_out, atol=0.1, rtol=0.1)


REPEATS = 100


def run_torch_prequant(x, weight, w_scale, group_size=128):
    """fp32 reference of the kernel's math for x (B, M, K) and weight (B, N, K): x is quantized to FP8
    per token and group of group_size along K (scale = group amax / FP8 max) and dequantized, then
    multiplied by the dequantized weight. Returns (B, M, N)."""
    fp8_max = torch.finfo(e4m3_type).max
    k = x.shape[-1]
    k_pad = triton.cdiv(k, group_size) * group_size
    xg = torch.nn.functional.pad(x.float(), (0, k_pad - k)).unflatten(
        -1, (-1, group_size)
    )
    scale = xg.abs().amax(-1, keepdim=True).clamp_min(1e-10) / fp8_max
    xq = (xg * (1.0 / scale)).clamp(-fp8_max, fp8_max).to(e4m3_type).float() * scale
    return torch.bmm(xq.flatten(-2)[..., :k], weight.float().transpose(1, 2)) * w_scale


# The MLA absorb BMMs of a 16-head-per-rank model (kv_lora_rank 512, qk_nope_head_dim 192), as the Triton path serves them
# on gfx950: "w_kc" is N=512, K=192 (the q_nope slice of a [M, 16, 256] tensor, transpose_bm_in) and "w_vc" is N=256,
# K=512 (the attention output, transpose_bm). Each program owns its output tile, K is not split and nothing is
# accumulated across programs, so the kernel must give the same bits on every call with the same inputs. Rows past
# 512 (kc) or 1024 (vc) pick the 64x256, 4-warp config from the gfx950 json; with num_stages 2 the Triton 3.9
# pipeliner lowers its weight-tile load to an async direct-to-LDS copy with a masked tail, and the output differed
# from call to call (16-row x 1-column fragments). The first call is checked against an fp32 reference, so a wrong
# result that repeats also fails, and the repeats are compared bit for bit (int16 views: +0 and -0 differ). M=2048 (kc)
# and M=4096 (vc) are multiples of the 64-row tile (the EVEN_MN variant); the others are not.
@pytest.mark.parametrize(
    "kind, m",
    [
        ("w_kc", 1000),
        ("w_kc", 2048),
        ("w_kc", 4097),
        ("w_vc", 4096),
        ("w_vc", 4097),
        ("w_vc", 20001),
    ],
)
def test_batched_gemm_a8w8_prequant_repeat_bitwise(kind, m):
    if arch_info.get_arch() != "gfx950":
        pytest.skip("the rows and the Triton 3.9 async copy it checks are gfx950's")
    b, group_size, dtype = 16, 128, torch.bfloat16
    n, k = (512, 192) if kind == "w_kc" else (256, 512)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(4242 + m)
    weight = (torch.randn(b, n, k, device="cuda", generator=gen) * 0.5).to(e4m3_type)
    w_scale = torch.tensor([0.0125], device="cuda", dtype=torch.float32)
    # rows of very different scale: the per-token activation quantization sees large and small groups
    row_scale = torch.ones(m, device="cuda")
    row_scale[::97] = 30.0
    row_scale[::101] = 0.02
    row_scale[5] = 0.0
    if kind == "w_kc":
        full = torch.randn(m, b, k + 64, device="cuda", generator=gen)
        x = (full * row_scale[:, None, None]).to(dtype)[..., :k]
        y = torch.empty((b, m, n), dtype=dtype, device="cuda")
    else:
        x = (
            torch.randn(m, b, k, device="cuda", generator=gen)
            * row_scale[:, None, None]
        ).to(dtype)
        y = torch.empty((m, b, n), dtype=dtype, device="cuda")

    def call():
        # a dropped store must fail too: it would otherwise leave the previous call's identical bits
        y.fill_(float("nan"))
        run_triton(
            x,
            weight,
            w_scale,
            group_size=group_size,
            dtype=dtype,
            y=y,
            transpose_bm=(kind == "w_vc"),
            transpose_bm_in=True,
        )

    call()
    first = y.clone()
    assert torch.isfinite(
        first
    ).all(), f"{kind} M={m}: the first call left non-finite outputs"
    triton.testing.assert_close(
        run_torch_prequant(x.transpose(0, 1), weight, w_scale, group_size),
        first if kind == "w_kc" else first.transpose(0, 1),
        atol=0.1,
        rtol=0.1,
    )
    first_bits = first.view(torch.int16)
    differing = 0
    for _ in range(REPEATS):
        call()
        differing += int(not torch.equal(y.view(torch.int16), first_bits))
    assert differing == 0, (
        f"{kind} M={m}: {differing} of {REPEATS} repeated calls with identical inputs "
        "differ bitwise from the first call"
    )
