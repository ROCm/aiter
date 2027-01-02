# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import os

import pandas as pd
import pytest
import torch

import aiter
from aiter import dtypes
from aiter.jit.core import get_asm_dir
from aiter.ops import gemm_op_a6w6
from aiter.ops.gemm_op_a6w6 import (
    _ceil,
    _default_gemm_a6w6_asm_kernel,
    _select_gemm_a6w6_kernel,
    dequant_mxfp6_torch,
    gemm_a6w6,
    gemm_a6w6_asm,
    gemm_a6w6_flydsl_out,
    quant_mxfp6_gemm,
    quant_mxfp6_torch,
)
from aiter.test_common import benchmark, checkAllclose, perftest, run_perftest

torch.set_default_device("cuda")
torch.set_printoptions(sci_mode=False)
SCALE_GROUP_SIZE = 32
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 1000)
pd.set_option("display.max_colwidth", 30)

SPECIALIZED_CASES = (
    (
        (9450, 5120, 5120),
        "_ZN5aiter44f6gemm_bf16_per1x32Fp6_m9472_n5120_k5120_m82E",
        "_ZN5aiter29f6gemm_bf16_per1x32Fp6_dmabigE",
    ),
    (
        (9450, 13824, 5120),
        "_ZN5aiter45f6gemm_bf16_per1x32Fp6_m9472_n13824_k5120_m82E",
        "_ZN5aiter29f6gemm_bf16_per1x32Fp6_dmabigE",
    ),
    (
        (9450, 5120, 13824),
        "_ZN5aiter45f6gemm_bf16_per1x32Fp6_m9472_n5120_k13824_m82E",
        "_ZN5aiter34f6gemm_bf16_per1x32Fp6_dmabig_allkE",
    ),
)
SPECIALIZED_SQUARE_KERNEL = SPECIALIZED_CASES[0][1]
DMABIG_DS_KERNEL = "_ZN5aiter44f6gemm_bf16_per1x32Fp6_dmabig_m82_g32_dscaleE"
DMABIG_DS_SWZ0_KERNEL = "_ZN5aiter44f6gemm_bf16_per1x32Fp6_dmabig_m82_nat_dscaleE"


@perftest(num_iters=5)
def run_torch(x, w, dtype):
    # fp32 reference (on GPU) that matches the mxfp6 (E2M3, per-1x32 blockscale)
    # math the kernel approximates: quantize both operands, dequantize, matmul.
    # The packed GEMM accepts arbitrary K and pads it to its 128-wide tile. Mirror
    # that here because quant_mxfp6_torch itself requires complete scale groups.
    k = x.shape[1]
    padded_k = (k + 127) // 128 * 128
    if padded_k != k:
        x = torch.nn.functional.pad(x, (0, padded_k - k))
        w = torch.nn.functional.pad(w, (0, padded_k - k))
    xc, xs = quant_mxfp6_torch(x)
    wc, ws = quant_mxfp6_torch(w)
    xf = dequant_mxfp6_torch(xc, xs)
    wf = dequant_mxfp6_torch(wc, ws)
    return torch.mm(xf, wf.T).to(dtype)


@benchmark()
def test_gemm(dtype, M, N, K, kernel_name=None):
    from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx

    if get_gfx() not in ["gfx950"]:
        return
    ret = {}
    x = torch.randn((M, K), dtype=dtype)
    w = torch.randn((N, K), dtype=dtype)

    a, _avg_a = run_torch(x, w, dtype)

    # pack operands + scales into the kernel's mxfp6 layout (done once, untimed)
    xq, xs = quant_mxfp6_gemm(x)
    wq, ws = quant_mxfp6_gemm(w)

    c, us = run_perftest(
        aiter.gemm_a6w6,
        xq,
        wq,
        xs,
        ws,
        M,
        N,
        K,
        kernelName=kernel_name,
    )
    err = checkAllclose(a, c, msg="unified api", catastrophic_check=True)
    ret["us"] = us
    ret["TFLOPS"] = M * N * K * 2 / us / 1e6
    ret["TB/s"] = (x.nbytes + w.nbytes) / us / 1e6
    ret["err"] = err
    ret["kernel"] = kernel_name or "auto"
    return ret


test_gemm.__test__ = False


def _manifest_kernel_names(M, N, K):
    manifest = os.path.join(get_asm_dir(), "f6gemm", "f6gemm_bf16_per1x32Fp6.csv")
    configs = pd.read_csv(manifest)
    padM = (M + 255) // 256 * 256
    padN = (N + 255) // 256 * 256
    padK = (K + 127) // 128 * 128
    exact_compatible = (configs["exact_K"] <= 0) | (
        (padM == configs["exact_M"])
        & (padN == configs["exact_N"])
        & (padK == configs["exact_K"])
    )
    swizzle_compatible = (configs["swizzle_max_K"] <= 0) | (
        (padK > configs["swizzle_max_K"])
        | ((padM <= configs["swizzle_max_M"]) & (padN <= configs["swizzle_max_N"]))
    )
    compatible = exact_compatible & swizzle_compatible
    return configs.loc[compatible, "knl_name"].astype(str).tolist()


@pytest.mark.parametrize(
    "shape,specialized_kernel,safe_kernel",
    SPECIALIZED_CASES,
    ids=("square", "ffn_up", "ffn_down"),
)
@torch.no_grad()
def test_specialized_kernel_matches_safe_kernel(shape, specialized_kernel, safe_kernel):
    from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx

    if get_gfx() != "gfx950":
        pytest.skip("A6W6 assembly requires gfx950")
    M, N, K = shape
    padM = (M + 255) // 256 * 256
    padN = (N + 255) // 256 * 256
    torch.manual_seed(M + N + K)
    x = torch.randn((M, K), dtype=torch.bfloat16)
    w = torch.randn((N, K), dtype=torch.bfloat16)
    A, A_scale = quant_mxfp6_gemm(x)
    B, B_scale = quant_mxfp6_gemm(w)
    baseline = torch.empty((padM, padN), dtype=torch.bfloat16)
    actual = torch.empty_like(baseline)
    gemm_a6w6_asm(A, B, A_scale, B_scale, baseline, K, safe_kernel)
    gemm_a6w6_asm(A, B, A_scale, B_scale, actual, K, specialized_kernel)
    assert torch.equal(actual[:M, :N], baseline[:M, :N])


# FlyDSL variants: the default, both MFMA blocks, and other tile orders.
FLYDSL_VARIANTS = (
    {},
    {"mblk_n": 4},
    {"xcd_swizzle": 1},
    {"xcd_swizzle": 8, "mblk_n": 4, "bar": 12},
)


@pytest.mark.parametrize(
    "shape",
    (
        (256, 256, 128),  # one K tile
        (257, 513, 129),  # row, column and K padding; two K tiles
        (513, 784, 1152),  # nine K tiles, through the runtime K loop
        (1024, 768, 1280),
        (9450, 5120, 5120),
        (9450, 13824, 5120),
        (9450, 5120, 13824),
    ),
)
@pytest.mark.parametrize("variant", FLYDSL_VARIANTS, ids=lambda v: str(v) or "default")
@torch.no_grad()
def test_flydsl_matches_asm_bitwise(shape, variant):
    from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
    from aiter.ops.flydsl.gemm_a6w6_4wave import make_kernel_name

    if get_gfx() != "gfx950":
        pytest.skip("A6W6 requires gfx950")
    M, N, K = shape
    padM, padN, padK = _ceil(M, 256), _ceil(N, 256), _ceil(K, 128)
    torch.manual_seed(M + N + K)
    x = torch.randn((M, K), dtype=torch.bfloat16)
    w = torch.randn((N, K), dtype=torch.bfloat16)
    A, A_scale = quant_mxfp6_gemm(x)
    B, B_scale = quant_mxfp6_gemm(w)
    baseline = torch.empty((padM, padN), dtype=torch.bfloat16)
    actual = torch.empty_like(baseline)
    gemm_a6w6_asm(
        A, B, A_scale, B_scale, baseline, padK, _default_gemm_a6w6_asm_kernel(M, N, K)
    )
    kernel = make_kernel_name(**variant)
    gemm_a6w6_flydsl_out(A, B, A_scale, B_scale, actual, padK, kernel)
    torch.cuda.synchronize()
    assert torch.equal(
        actual[:M, :N].view(torch.int16), baseline[:M, :N].view(torch.int16)
    )


def _packed_operands(M, N, K, spread=0):
    """Random operands, their packed forms, and an output to fill. ``spread`` scales
    each block of 32 values by a random power of two up to ``2**spread``."""

    def operand(rows):
        t = torch.randn((rows, K))
        if spread:
            exponents = torch.randint(-spread, spread + 1, (rows, _ceil(K, 32) // 32))
            t *= torch.exp2(exponents.float()).repeat_interleave(32, 1)[:, :K]
        return t.to(torch.bfloat16)

    torch.manual_seed(M + N + K)
    x, w = operand(M), operand(N)
    A, A_scale = quant_mxfp6_gemm(x)
    B, B_scale = quant_mxfp6_gemm(w)
    out = torch.full((_ceil(M, 256), _ceil(N, 256)), torch.nan, dtype=torch.bfloat16)
    return x, w, (A, B, A_scale, B_scale), out


@pytest.mark.parametrize(
    "shape,split_k",
    (
        ((256, 256, 256), 2),  # one K tile per split
        ((257, 513, 1025), 3),  # row, column and K padding; three K tiles per split
        ((128, 768, 6144), 8),
        ((450, 6144, 24576), 4),
        ((576, 6144, 18432), 3),
        ((544, 3072, 12288), 6),
    ),
)
@torch.no_grad()
def test_flydsl_split_k_matches_asm(shape, split_k):
    from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
    from aiter.ops.flydsl.gemm_a6w6_4wave import make_kernel_name

    if get_gfx() != "gfx950":
        pytest.skip("A6W6 requires gfx950")
    M, N, K = shape
    kernel = make_kernel_name(mblk_n=4, split_k=split_k)
    asm = _default_gemm_a6w6_asm_kernel(M, N, K)
    # Operands of one magnitude: the order of the FP32 sums leaves no trace in BF16.
    _, _, packed, actual = _packed_operands(M, N, K)
    baseline = torch.empty_like(actual)
    gemm_a6w6_flydsl_out(*packed, actual, _ceil(K, 128), kernel)
    gemm_a6w6_asm(*packed, baseline, _ceil(K, 128), asm)
    torch.cuda.synchronize()
    assert torch.equal(actual[:M, :N], baseline[:M, :N])

    # With scales far apart the sums round, and only their error can be compared.
    x, w, packed, actual = _packed_operands(M, N, K, spread=12)
    gemm_a6w6_flydsl_out(*packed, actual, _ceil(K, 128), kernel)
    gemm_a6w6_asm(*packed, baseline, _ceil(K, 128), asm)
    ref = x.float() @ w.float().T
    split_error = (actual[:M, :N].float() - ref).norm() / ref.norm()
    asm_error = (baseline[:M, :N].float() - ref).norm() / ref.norm()
    assert split_error <= 1.001 * asm_error


def test_flydsl_split_k_must_divide_k():
    from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx

    if get_gfx() != "gfx950":
        pytest.skip("A6W6 requires gfx950")
    _, _, packed, out = _packed_operands(256, 256, 5 * 128)
    with pytest.raises(ValueError, match="split_k=2 does not divide"):
        gemm_a6w6_flydsl_out(
            *packed, out, 5 * 128, "flydsl_a6w6_4w_256x256x128_m84b8_1x4_sk2"
        )


def test_untuned_shapes_default_to_flydsl():
    pytest.importorskip("flydsl")
    # 257x513x129 has no tuned row.
    assert _select_gemm_a6w6_kernel(257, 513, 129, None) == (
        "flydsl_a6w6_4w_256x256x128_m82b8_1x4"
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gemm_op_a6w6, "_DEFAULT_BACKEND", "asm")
        assert _select_gemm_a6w6_kernel(257, 513, 129, None) == (
            _default_gemm_a6w6_asm_kernel(257, 513, 129)
        )


@torch.no_grad()
def test_gemm_a6w6_runs_the_named_backend():
    from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx

    if get_gfx() != "gfx950":
        pytest.skip("A6W6 requires gfx950")
    M, N, K = 300, 600, 1000
    torch.manual_seed(7)
    A, A_scale = quant_mxfp6_gemm(torch.randn((M, K), dtype=torch.bfloat16))
    B, B_scale = quant_mxfp6_gemm(torch.randn((N, K), dtype=torch.bfloat16))
    asm = aiter.gemm_a6w6(
        A,
        B,
        A_scale,
        B_scale,
        M,
        N,
        K,
        kernelName=_default_gemm_a6w6_asm_kernel(M, N, K),
    )
    default = aiter.gemm_a6w6(A, B, A_scale, B_scale, M, N, K)
    torch.cuda.synchronize()
    assert torch.equal(default.view(torch.int16), asm.view(torch.int16))


def test_asm_wrapper_rejects_flydsl_kernel_names():
    out = torch.empty((256, 256), dtype=torch.bfloat16, device="meta")
    packed = torch.empty(0, dtype=torch.uint8, device="meta")
    with pytest.raises(ValueError, match="FlyDSL kernel"):
        gemm_a6w6_asm(
            packed,
            packed,
            packed,
            packed,
            out,
            128,
            "flydsl_a6w6_4w_256x256x128_m82b8_1x4",
        )


@pytest.mark.parametrize(
    "shape,baseline_kernel,candidate_kernel",
    (
        (
            (257, 513, 129),
            "_ZN5aiter34f6gemm_bf16_per1x32Fp6_dmabig_swz0E",
            DMABIG_DS_SWZ0_KERNEL,
        ),
        (
            (513, 784, 1152),
            "_ZN5aiter29f6gemm_bf16_per1x32Fp6_dmabigE",
            DMABIG_DS_KERNEL,
        ),
        (
            (256, 256, 6273),
            "_ZN5aiter34f6gemm_bf16_per1x32Fp6_dmabig_swz0E",
            DMABIG_DS_SWZ0_KERNEL,
        ),
    ),
)
@torch.no_grad()
def test_direct_scale_dmabig_matches_current_fallback_bitwise(
    shape, baseline_kernel, candidate_kernel
):
    from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx

    if get_gfx() != "gfx950":
        pytest.skip("A6W6 assembly requires gfx950")
    M, N, K = shape
    padM = _ceil(M, 256)
    padN = _ceil(N, 256)
    padK = _ceil(K, 128)
    torch.manual_seed(M + N + K)
    x = torch.randn((M, K), dtype=torch.bfloat16)
    w = torch.randn((N, K), dtype=torch.bfloat16)
    A, A_scale = quant_mxfp6_gemm(x)
    B, B_scale = quant_mxfp6_gemm(w)
    baseline = torch.empty((padM, padN), dtype=torch.bfloat16)
    actual = torch.empty_like(baseline)
    gemm_a6w6_asm(A, B, A_scale, B_scale, baseline, padK, baseline_kernel)
    gemm_a6w6_asm(A, B, A_scale, B_scale, actual, padK, candidate_kernel)
    assert torch.equal(actual.view(torch.int16), baseline.view(torch.int16))


def test_manifest_excludes_shape_guarded_kernels_from_incompatible_sweeps():
    from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx

    if get_gfx() != "gfx950":
        pytest.skip("A6W6 manifest ships only for gfx950")
    small = _manifest_kernel_names(257, 513, 129)
    assert not any("f6gemm_bf16_per1x32Fp6_m9472_" in name for name in small)
    square = _manifest_kernel_names(9450, 5120, 5120)
    assert SPECIALIZED_SQUARE_KERNEL in square
    assert "_ZN5aiter45f6gemm_bf16_per1x32Fp6_m9472_n13824_k5120_m82E" not in square
    assert "_ZN5aiter45f6gemm_bf16_per1x32Fp6_m9472_n5120_k13824_m82E" not in square


@torch.no_grad()
def test_specialized_kernel_rejects_incompatible_physical_shape():
    from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx

    if get_gfx() != "gfx950":
        pytest.skip("A6W6 assembly requires gfx950")
    M, N, K = 257, 513, 129
    padM = (M + 255) // 256 * 256
    padN = (N + 255) // 256 * 256
    padK = (K + 127) // 128 * 128
    x = torch.randn((M, K), dtype=torch.bfloat16)
    w = torch.randn((N, K), dtype=torch.bfloat16)
    A, A_scale = quant_mxfp6_gemm(x)
    B, B_scale = quant_mxfp6_gemm(w)
    out = torch.empty((padM, padN), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="requested physical shape"):
        gemm_a6w6_asm(A, B, A_scale, B_scale, out, padK, SPECIALIZED_SQUARE_KERNEL)


def test_a6w6_returns_empty_result_for_m_zero():
    """M=0 is a legal no-op (#8984): answered before the tuned lookup, not a
    kernel launch, so it needs no real gfx950 packed data to exercise."""
    placeholder = torch.empty(0, dtype=torch.uint8)
    N, K = 256, 128
    out = gemm_a6w6(placeholder, placeholder, placeholder, placeholder, 0, N, K)
    assert out.shape == (0, N)
    assert out.dtype == torch.bfloat16


def main() -> int:
    pytest_result = pytest.main([__file__, "-q"])
    if pytest_result != pytest.ExitCode.OK:
        return int(pytest_result)

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        nargs="*",
        choices=[dtypes.d_dtypes["bf16"]],
        metavar="{bf16}",
        default=[dtypes.d_dtypes["bf16"]],
        help="""Data type.
        e.g.: -d bf16""",
    )
    parser.add_argument(
        "-mnk",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[
            (2048, 2048, 2048),
            (4096, 4096, 4096),
            (8192, 8192, 8192),
            (16384, 16384, 16384),
            # transformer shapes
            (9450, 5120, 5120),
            (9450, 13824, 5120),
            (9450, 5120, 13824),
            # Exercise row, column, and contraction-dimension padding together.
            (257, 513, 129),
        ],
        help="""Shape of mnk.
        e.g. -mnk 8192,8192,8192""",
    )
    parser.add_argument(
        "--kernel-name",
        nargs="*",
        default=None,
        help="Explicit registered kernel name(s); default uses tuned dispatch.",
    )
    parser.add_argument(
        "--all-kernels",
        action="store_true",
        help="Test every compatible kernel in the gfx950 F6 manifest.",
    )
    args = parser.parse_args()

    if args.all_kernels and args.kernel_name:
        parser.error("--all-kernels and --kernel-name are mutually exclusive")
    if args.all_kernels:
        from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx

        if get_gfx() != "gfx950":
            aiter.logger.info("--all-kernels requires gfx950; skipping")
            return 0
    results = []
    for dtype in args.dtype:
        for m, n, k in args.shape:
            kernel_names = (
                _manifest_kernel_names(m, n, k)
                if args.all_kernels
                else (args.kernel_name if args.kernel_name else [None])
            )
            for kernel_name in kernel_names:
                results.append(test_gemm(dtype, m, n, k, kernel_name))
    frame = pd.DataFrame(results)
    aiter.logger.info(
        "gemm_a6w6 summary (markdown):\n%s", frame.to_markdown(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
