# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import importlib
import sys

import pytest
import torch
import torch.nn.functional as F

from aiter.ops.shuffle import shuffle_weight
from aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale import (
    gemm_a8w8_blockscale,
    gemm_a8w8_blockscale_preshuffle,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.types import get_fp8_dtypes, str_to_torch_dtype
from op_tests.triton_tests.gemm.gemm_shapes import get_shapes

block_shape = (128, 128)
DEVICE_ARCH = arch_info.get_arch()


def run_torch(x, weight, x_scale, w_scale, dtype=torch.bfloat16):
    block_shape_n, block_shape_k = block_shape
    m, k = x.shape
    n = weight.shape[0]
    x_scale = x_scale.repeat_interleave(block_shape_k, dim=1)
    x = x.to(x_scale.dtype) * x_scale[:m, :k]
    x = x.view(m, k)
    w_scale = w_scale.repeat_interleave(block_shape_n, dim=0)
    w_scale = w_scale.repeat_interleave(block_shape_k, dim=1)
    w_scale = w_scale[:n, :k]
    weight = weight.to(w_scale.dtype) * w_scale

    out = F.linear(x.to(torch.float32), weight.to(torch.float32))

    return out.to(dtype)


def run_triton(x, weight, x_scale, w_scale, dtype=torch.bfloat16, y=None, impl=None):
    return impl(x, weight, x_scale, w_scale, dtype, y)


e5m2_type, e4m3_type = get_fp8_dtypes()


def generate_gemm_a8w8_blockscale_inputs(
    M: int,
    N: int,
    K: int,
    block_shape_n: int,
    block_shape_k: int,
    dtype=torch.bfloat16,
    layout: str = "TN",
    output: bool = False,
    shuffle: bool = False,
):
    """
    The GEMM kernel expects:
    - x: (M, K) -> row-major format
    - w: (N, K) -> column-major format
    """
    torch.manual_seed(0)
    scale_n = (N + block_shape_n - 1) // block_shape_n
    scale_k = (K + block_shape_k - 1) // block_shape_k

    if layout[0] == "T":
        x = (torch.rand((M, K), dtype=torch.float16, device="cuda") / 10).to(e4m3_type)
    else:
        x = (
            (torch.rand((K, M), dtype=torch.float16, device="cuda") / 10)
            .to(e4m3_type)
            .T
        )

    if layout[1] == "N":
        weight = (torch.rand((N, K), dtype=torch.float16, device="cuda") / 10).to(
            e4m3_type
        )
    else:
        weight = (
            (torch.rand((K, N), dtype=torch.float16, device="cuda") / 10)
            .to(e4m3_type)
            .T
        )

    x_scale = torch.rand([M, scale_k], dtype=torch.float32, device="cuda")
    w_scale = torch.rand([scale_n, scale_k], dtype=torch.float32, device="cuda")

    if shuffle:
        weight_shuffle_layout = (16, 16)
        weight_shuffled = shuffle_weight(weight, weight_shuffle_layout).reshape(
            weight.shape[0] // weight_shuffle_layout[0],
            weight.shape[1] * weight_shuffle_layout[0],
        )
        x_scale_shuffled = x_scale.transpose(0, 1).contiguous().view(*x_scale.shape)
    else:
        weight_shuffled = weight
        x_scale_shuffled = x_scale

    y = None
    if output:
        y = torch.empty((M, N), dtype=dtype, device="cuda")

    return x, weight, weight_shuffled, x_scale, x_scale_shuffled, w_scale, y


@pytest.mark.parametrize(
    "dtype, M, N, K, layout, output",
    [
        (dtype, *shape, layout, output)
        for output in [True]
        for dtype in ["bf16"]
        for layout in ["TN"]
        for shape in get_shapes(min_k=128)
    ],
)
@pytest.mark.parametrize("backend", ["gluon", "triton"])
@pytest.mark.parametrize("shuffle", [True, False])
def test_gemm(dtype, M, N, K, layout, output, backend, shuffle):
    torch.cuda.empty_cache()  # Helps avoid hangs in large tests
    torch.cuda.synchronize()

    block_shape_n, block_shape_k = block_shape

    if backend == "gluon":
        if shuffle:
            if DEVICE_ARCH != "gfx1250":
                pytest.skip("Gluon + shuffle implementation requires gfx1250.")
        elif DEVICE_ARCH not in ("gfx950", "gfx1250", "gfx1250-strict"):
            pytest.skip("Gluon implementation requires gfx950 or gfx1250.")

    if shuffle and (N % 16 > 0 or K % 32 > 0):
        pytest.skip(
            "N has to be multiple of 16 and K has to be multiple of 32 for preshuffle cases"
        )
    if backend == "triton" and shuffle and K % 128 > 0:
        pytest.skip("Triton preshuffle needs K to be a multiple of 128")
    if backend == "gluon" and K % 64 > 0:
        pytest.skip("Gluon needs K to be a multiple of 64")

    if backend not in ("gluon",) and K < 512:
        pytest.skip("Small-K shapes exercise gluon-only paths.")

    dtype = str_to_torch_dtype[dtype]
    x, weight, weight_triton, x_scale, x_scale_shuffled, w_scale, y = (
        generate_gemm_a8w8_blockscale_inputs(
            M,
            N,
            K,
            block_shape_n,
            block_shape_k,
            dtype=dtype,
            layout=layout,
            output=output,
            shuffle=shuffle,
        )
    )

    a = run_torch(x, weight, x_scale, w_scale, dtype)

    if shuffle:

        def impl(x, w, xs, ws, dt, y):
            return gemm_a8w8_blockscale_preshuffle(x, w, xs, ws, dt, y, backend=backend)

    else:

        def impl(x, w, xs, ws, dt, y):
            return gemm_a8w8_blockscale(x, w, xs, ws, dt, y, backend=backend)

    b = run_triton(x, weight_triton, x_scale_shuffled, w_scale, dtype, y, impl)

    torch.testing.assert_close(a, b, atol=0.01, rtol=1e-2)


@pytest.mark.parametrize(
    ("M", "N", "K"),
    [
        (1795, 4096, 12288),
        (1795, 4103, 4096),
        (2051, 4103, 4096),
    ],
)
@pytest.mark.skipif(
    DEVICE_ARCH != "gfx950",
    reason="The ragged scale prefetch masks are in the gfx950 Gluon kernel.",
)
def test_gemm_ragged_scale_prefetch(M, N, K):
    """Run the gfx950 Gluon scale prefetch on ragged M and N tiles."""
    x, weight, _, x_scale, _, w_scale, _ = generate_gemm_a8w8_blockscale_inputs(
        M,
        N,
        K,
        block_shape[0],
        block_shape[1],
        dtype=torch.bfloat16,
        output=False,
    )

    expected = gemm_a8w8_blockscale(
        x, weight, x_scale, w_scale, torch.bfloat16, backend="triton"
    )
    torch.cuda.synchronize()
    for _ in range(8):
        actual = gemm_a8w8_blockscale(
            x, weight, x_scale, w_scale, torch.bfloat16, backend="gluon"
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, atol=0.01, rtol=1e-2)


@pytest.mark.parametrize("shuffle", [False, True])
def test_gemm_x_offset_past_int32(shuffle):
    """Read the rows of x that start past 2^31 elements (M * K > 2^31)."""
    M, N, K = 131073, 256, 16384
    if torch.cuda.mem_get_info()[0] < 16 * 2**30:
        pytest.skip("Needs 16 GiB of free device memory.")
    torch.cuda.empty_cache()
    x, weight, weight_triton, x_scale, x_scale_shuffled, w_scale, _ = (
        generate_gemm_a8w8_blockscale_inputs(
            M, N, K, block_shape[0], block_shape[1], shuffle=shuffle
        )
    )
    impl = gemm_a8w8_blockscale_preshuffle if shuffle else gemm_a8w8_blockscale
    out = impl(
        x, weight_triton, x_scale_shuffled, w_scale, torch.bfloat16, backend="triton"
    )
    # Row 131072 is the first row whose offset needs more than 31 bits.
    for rows in (slice(0, 128), slice(M - 256, M)):
        expected = run_torch(x[rows], weight, x_scale[rows], w_scale)
        torch.testing.assert_close(out[rows], expected, atol=0.01, rtol=1e-2)


def test_legacy_gluon_import_path_warns():
    """The pre-move path still resolves here, but tells callers to move on."""
    legacy = "aiter.ops.triton.gluon.gemm_a8w8_blockscale"
    sys.modules.pop(legacy, None)

    with pytest.warns(DeprecationWarning, match="has moved to"):
        mod = importlib.import_module(legacy)

    assert (
        mod.gemm_a8w8_blockscale.__module__
        == "aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale"
    )


def _skip_unless_gfx1250_gluon(shuffle):
    # The preshuffle wrapper does not take gfx1250-strict.
    archs = ("gfx1250",) if shuffle else ("gfx1250", "gfx1250-strict")
    if DEVICE_ARCH not in archs:
        pytest.skip(f"The Gluon blockscale kernel requires one of {archs}")


def _gfx1250_base_config(M):
    # The default of every key, with a tile that fits M.
    return {
        "BLOCK_SIZE_M": 16 if M < 32 else 64,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "NUM_BUFFERS": 3,
        "waves_per_eu": 1,
        "cache_modifier": None,
        "NUM_KSPLIT": 1,
        "num_ctas": 1,
        "TDM_FUSION": 0,
        "REGISTER_STORE": 0,
        "B2B_WMMA": 0,
    }


# One key changed at a time from a base config that uses every path's default. With
# K = 4096, NUM_KSPLIT 5 splits K into 7, 7, 7, 7 and 4 tiles: NUM_BUFFERS 8 runs 7 tiles
# in every split, 3 more than the last split has. K = 4160 leaves a partial last K tile
# (the last split is 4.5 tiles). skip_reduce changes the output only with split-K.
_GFX1250_KEY_CASES = [
    {},
    {"NUM_KSPLIT": 4},
    {"NUM_KSPLIT": 4, "skip_reduce": True},
    {"NUM_KSPLIT": 4, "BLOCK_SIZE_N": 512},
    {"NUM_KSPLIT": 4, "TDM_FUSION": 1},
    {"NUM_KSPLIT": 4, "TDM_FUSION": 1, "skip_reduce": True},
    {"NUM_KSPLIT": 5, "NUM_BUFFERS": 8},
    {"NUM_KSPLIT": 5, "NUM_BUFFERS": 8, "skip_reduce": True},
    {"NUM_KSPLIT": 5, "NUM_BUFFERS": 8, "TDM_FUSION": 1},
    {"NUM_KSPLIT": 5, "NUM_BUFFERS": 8, "TDM_FUSION": 1, "skip_reduce": True},
    {"K": 4160},
    {"K": 4160, "NUM_KSPLIT": 5, "NUM_BUFFERS": 8},
    {"K": 4160, "NUM_KSPLIT": 5, "NUM_BUFFERS": 8, "TDM_FUSION": 1},
    {"GROUP_SIZE_M": 4},
    {"REGISTER_STORE": 1},
    {"REGISTER_STORE": 2},
    {"TDM_FUSION": 1},
    {"B2B_WMMA": 1},
    {"num_ctas": 2},
    {"num_ctas": 4, "REGISTER_STORE": 1},
    {"num_warps": 2},
    {"num_warps": 8},
]
# Every store path and the split-K reduce again with a float16 output.
_GFX1250_FP16_KEY_CASES = [
    {},
    {"REGISTER_STORE": 1},
    {"REGISTER_STORE": 2},
    {"NUM_KSPLIT": 4},
]


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("M", [16, 256])
@pytest.mark.parametrize(
    "dtype, keys",
    [(torch.bfloat16, keys) for keys in _GFX1250_KEY_CASES]
    + [(torch.float16, keys) for keys in _GFX1250_FP16_KEY_CASES],
    ids=str,
)
def test_gemm_a8w8_blockscale_gfx1250_keys(
    shuffle: bool, M: int, dtype: torch.dtype, keys: dict
):
    _skip_unless_gfx1250_gluon(shuffle)
    N = 2048
    config = dict(_gfx1250_base_config(M), **keys)
    K = config.pop("K", 4096)
    skip_reduce = config.pop("skip_reduce", False)
    x, weight, weight_shuffled, x_scale, x_scale_shuffled, w_scale, _ = (
        generate_gemm_a8w8_blockscale_inputs(
            M, N, K, *block_shape, dtype=dtype, shuffle=shuffle
        )
    )
    torch_out = run_torch(x, weight, x_scale, w_scale, dtype)
    if shuffle:
        out = gemm_a8w8_blockscale_preshuffle(
            x,
            weight_shuffled,
            x_scale_shuffled,
            w_scale,
            dtype,
            config=config,
            skip_reduce=skip_reduce,
            backend="gluon",
        )
    else:
        out = gemm_a8w8_blockscale(
            x,
            weight,
            x_scale,
            w_scale,
            dtype,
            config=config,
            skip_reduce=skip_reduce,
            backend="gluon",
        )
    if skip_reduce:
        assert out.dim() == 3 and out.dtype == torch.float32
        out = out.sum(dim=0).to(dtype)
    torch.testing.assert_close(
        out, torch_out, atol=0.01, rtol=1e-2, msg=lambda m: f"keys={keys}: {m}"
    )


# A large grid of CTA clusters: the preshuffled K loop deadlocked here with num_ctas > 1.
@pytest.mark.parametrize(
    "keys",
    [{"num_ctas": 2}, {"num_ctas": 4}, {"num_ctas": 2, "NUM_KSPLIT": 4}],
    ids=str,
)
def test_gemm_a8w8_blockscale_gfx1250_cluster_large_grid(keys: dict):
    _skip_unless_gfx1250_gluon(True)
    M, N, K, dtype = 4096, 2048, 4096, torch.bfloat16
    config = dict(_gfx1250_base_config(M), **keys)
    x, weight, weight_shuffled, x_scale, x_scale_shuffled, w_scale, _ = (
        generate_gemm_a8w8_blockscale_inputs(
            M, N, K, *block_shape, dtype=dtype, shuffle=True
        )
    )
    out = gemm_a8w8_blockscale_preshuffle(
        x,
        weight_shuffled,
        x_scale_shuffled,
        w_scale,
        dtype,
        config=config,
        backend="gluon",
    )
    torch.testing.assert_close(
        out, run_torch(x, weight, x_scale, w_scale, dtype), atol=0.01, rtol=1e-2
    )


# CTA clusters, each case on the base config with the keys changed. A 64x256 or
# 256x256 cluster tile splits N over the CTAs, so each CTA keeps its share of the B scales
# (BLOCK_SIZE_N > GROUP_N = 128). Fused TDM copies run with uneven splits (K = 4096 in 5
# splits of 7, 7, 7, 7 and 4 tiles, NUM_BUFFERS 8) and on a large grid (M = 4096).
# M = 200 and N = 2000 leave a partial last M and N tile.
_GFX1250_CLUSTER_CASES = [
    (256, 2048, {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 256, "num_ctas": 2}),
    (256, 2048, {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 256, "num_ctas": 4}),
    (512, 2048, {"BLOCK_SIZE_M": 256, "BLOCK_SIZE_N": 256, "num_ctas": 4}),
    (
        4096,
        2048,
        {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "num_ctas": 2, "TDM_FUSION": 1},
    ),
    (
        4096,
        2048,
        {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 256, "num_ctas": 4, "TDM_FUSION": 1},
    ),
    (
        4096,
        2048,
        {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 128,
            "num_ctas": 2,
            "TDM_FUSION": 1,
            "NUM_KSPLIT": 5,
            "NUM_BUFFERS": 8,
        },
    ),
    (
        256,
        2048,
        {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 128,
            "num_ctas": 4,
            "TDM_FUSION": 1,
            "NUM_KSPLIT": 5,
            "NUM_BUFFERS": 8,
        },
    ),
    (
        256,
        2048,
        {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 256,
            "num_ctas": 8,
            "TDM_FUSION": 1,
            "NUM_KSPLIT": 5,
            "NUM_BUFFERS": 8,
        },
    ),
    (
        4096,
        2048,
        {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 256,
            "num_ctas": 8,
            "TDM_FUSION": 1,
            "NUM_KSPLIT": 5,
            "NUM_BUFFERS": 8,
        },
    ),
    (
        256,
        2048,
        {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 256,
            "num_ctas": 16,
            "TDM_FUSION": 1,
            "NUM_KSPLIT": 5,
            "NUM_BUFFERS": 8,
        },
    ),
    (
        4096,
        2048,
        {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 256,
            "num_ctas": 16,
            "TDM_FUSION": 1,
            "NUM_KSPLIT": 5,
            "NUM_BUFFERS": 8,
        },
    ),
    (200, 2048, {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "num_ctas": 2}),
    (256, 2000, {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "num_ctas": 4}),
    (
        200,
        2000,
        {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "num_ctas": 2, "TDM_FUSION": 1},
    ),
    (
        200,
        2000,
        {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 256, "num_ctas": 4, "REGISTER_STORE": 1},
    ),
]


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("M, N, keys", _GFX1250_CLUSTER_CASES, ids=str)
def test_gemm_a8w8_blockscale_gfx1250_cluster(
    shuffle: bool, M: int, N: int, keys: dict
):
    _skip_unless_gfx1250_gluon(shuffle)
    K, dtype = 4096, torch.bfloat16
    config = dict(_gfx1250_base_config(M), **keys)
    x, weight, weight_shuffled, x_scale, x_scale_shuffled, w_scale, _ = (
        generate_gemm_a8w8_blockscale_inputs(
            M, N, K, *block_shape, dtype=dtype, shuffle=shuffle
        )
    )
    if shuffle:
        out = gemm_a8w8_blockscale_preshuffle(
            x,
            weight_shuffled,
            x_scale_shuffled,
            w_scale,
            dtype,
            config=config,
            backend="gluon",
        )
    else:
        out = gemm_a8w8_blockscale(
            x, weight, x_scale, w_scale, dtype, config=config, backend="gluon"
        )
    torch.testing.assert_close(
        out,
        run_torch(x, weight, x_scale, w_scale, dtype),
        atol=0.01,
        rtol=1e-2,
        msg=lambda m: f"keys={keys}: {m}",
    )
