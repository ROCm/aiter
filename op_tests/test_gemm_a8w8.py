# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import os
import random

import torch
import torch.nn.functional as F

import aiter
from aiter import (
    HipblasLtMatmulScaleMode,
    dtypes,
    hipb_create_extension,
    hipb_findallsols,
    hipb_mm,
)
from aiter.jit.core import AITER_CONFIGS, get_module
from aiter.jit.utils.chip_info import get_cu_num
from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
from aiter.ops.shuffle import shuffle_scale, shuffle_weight
from aiter.test_common import assertAllclose, benchmark, checkAllclose, run_perftest
from aiter.utility.fp4_utils import e8m0_to_f32

try:
    from tuned_op_bench_utils import append_tuned_op_bench_rows
except ModuleNotFoundError as e:
    if e.name != "tuned_op_bench_utils":
        raise
    from op_tests.tuned_op_bench_utils import append_tuned_op_bench_rows
import argparse
from functools import lru_cache, wraps
from unittest import mock

import pandas as pd

# pd.set_option('display.max_rows', 200)
# pd.set_option('display.max_columns', 100)
# pd.set_option('display.width', 1000)
# Direct performance runs keep the original repetition count. Standard CI
# overrides this for correctness sweeps in .github/scripts/aiter_test.sh.
TEST_NUM_ITERS = int(os.environ.get("AITER_GEMM_TEST_ITERS", "100"))
if TEST_NUM_ITERS < 1:
    raise ValueError("AITER_GEMM_TEST_ITERS must be at least 1")
aiter.logger.info("gemm_a8w8 benchmark iterations: %d", TEST_NUM_ITERS)


def gemm_perftest(func):
    """One iteration checks correctness; larger budgets retain profiler timing."""

    @wraps(func)
    def wrapper(*args, benchmark_iters=None, **kwargs):
        num_iters = TEST_NUM_ITERS if benchmark_iters is None else benchmark_iters
        if num_iters == 1:
            return func(*args, **kwargs), None
        return run_perftest(func, *args, num_iters=num_iters, **kwargs)

    return wrapper


_TUNED_SHAPES_CACHE = None


def is_shape_tuned(
    m, n, k, q_dtype_w=None, tuned_file="aiter/configs/a8w8_tuned_gemm.csv"
):
    """Check if a shape exists in the tuned CSV file"""
    global _TUNED_SHAPES_CACHE

    if _TUNED_SHAPES_CACHE is None:
        _TUNED_SHAPES_CACHE = {}

    if tuned_file not in _TUNED_SHAPES_CACHE:
        if os.path.exists(tuned_file):
            try:
                df = pd.read_csv(tuned_file)
                gfx = get_gfx()
                cu_num = get_cu_num()
                mask = df["cu_num"] == cu_num
                if "gfx" in df.columns:
                    mask = mask & (df["gfx"] == gfx)
                _TUNED_SHAPES_CACHE[tuned_file] = set(
                    df[mask][["M", "N", "K", "q_dtype_w"]].apply(tuple, axis=1)
                )
            except Exception as e:  # noqa: BLE001
                print(f"Warning: Could not load tuned shapes: {e}")
                _TUNED_SHAPES_CACHE[tuned_file] = set()
        else:
            _TUNED_SHAPES_CACHE[tuned_file] = set()

    return (m, n, k, str(q_dtype_w)) in _TUNED_SHAPES_CACHE[tuned_file]


def reference_gemm(
    x, weight, x_scale, w_scale, bias=None, dtype=dtypes.bf16, quant_mode="per-token"
):
    # MXFP8 reference scales are unswizzled E8M0, one per 32 elements along K.
    if quant_mode in ("mxfp8-unswizzled", "mxfp8-swizzled"):
        x_scale = e8m0_to_f32(x_scale).repeat_interleave(32, dim=1)
        w_scale = e8m0_to_f32(w_scale).repeat_interleave(32, dim=1)
    x = x.to(dtypes.fp32) * x_scale
    weight = weight.to(dtypes.fp32) * w_scale
    out = F.linear(x, weight)
    if bias is not None:
        out = out.to(bias) + bias
    return out.to(dtype)


@gemm_perftest
def run_torch(
    x, weight, x_scale, w_scale, bias=None, dtype=dtypes.bf16, quant_mode="per-token"
):
    # Skinny tests report a torch baseline latency.
    return reference_gemm(x, weight, x_scale, w_scale, bias, dtype, quant_mode)


@gemm_perftest
def run_aiter_hip(
    inp,
    weights,
    scaleA,
    scaleB,
    dtype,
    quant_mode,
    bias=None,
    use_gelu=False,
    solution_index=-1,
    bpreshuffle=None,
):
    scale_mode = {
        "mxfp8-unswizzled": HipblasLtMatmulScaleMode.VEC32_UE8M0,
        "mxfp8-swizzled": HipblasLtMatmulScaleMode.BLK32_UE8M0_32_8_EXT,
        # Scale mode can be inferred for these cases.
        "per-token": None,
        "per-tensor": None,
    }[quant_mode]
    if scaleB is not None and quant_mode == "per-token":
        scaleB = scaleB.t()
    return hipb_mm(
        inp,
        weights.t(),
        solution_index=solution_index,
        bias=bias,
        out_dtype=dtype,
        scaleA=scaleA,
        scaleB=scaleB,
        scaleOut=None,
        bpreshuffle=bpreshuffle,
        use_gelu=use_gelu,
        scaleA_mode=scale_mode,
        scaleB_mode=scale_mode,
    )


def should_test_hipb_gelu(dtype, m, n, k, quantDtype):
    return (
        quantDtype == dtypes.fp8
        and get_gfx() == "gfx942"
        and dtype == dtypes.bf16
        and (m, n, k) in {(32, 3072, 768), (4096, 3072, 768), (8192, 3072, 768)}
    )


@gemm_perftest
def run_gemm_ck(x, weight, x_scale, w_scale, bias=None, dtype=dtypes.bf16):
    return aiter.gemm_a8w8_CK(x, weight, x_scale, w_scale, bias, dtype)


@gemm_perftest
def run_gemm_ck_bpreshuffle(x, weight, x_scale, w_scale, bias=None, dtype=dtypes.bf16):
    return aiter.gemm_a8w8_bpreshuffle(x, weight, x_scale, w_scale, bias, dtype)


@gemm_perftest
def run_gemm_asm(x, weightshuffle, x_scale, w_scale, bias=None, dtype=dtypes.bf16):
    return aiter.gemm_a8w8_ASM(x, weightshuffle, x_scale, w_scale, bias)


@gemm_perftest
def run_gemm_skinny(
    x, weight, x_scale, w_scale, bias=None, dtype=dtypes.bf16, cu_count=1
):
    out = torch.empty(x.shape[0], weight.shape[0], dtype=dtype, device=x.device)
    aiter.wvSplitKQ(weight, x, out, w_scale, x_scale, cu_count)
    if bias is not None:
        out = out.to(bias) + bias
    return out.to(dtype)


@lru_cache(maxsize=1)
def init_hipblas():
    hipb_create_extension()
    return get_module("module_hipbsolgemm").hipblaslt_build_version


@benchmark()
def test_gemm(
    dtype,
    m,
    n,
    k,
    quantDtype=dtypes.i8,
    pad_a=128,
    skip_ck=False,
    quant_mode="per-token",
    test_hipb=True,
    bpreshuffle_iters=None,
):
    x = torch.randn((m, k), dtype=dtype, device="cuda")
    weight = torch.randn((n, k), dtype=dtype, device="cuda")
    if quant_mode == "per-token":
        x, x_scale = aiter.pertoken_quant(x, quant_dtype=quantDtype)
        weight, w_scale = aiter.pertoken_quant(weight, quant_dtype=quantDtype)
    elif quant_mode == "per-tensor":
        # Different non-unit scales for the two operands.
        x, x_scale = aiter.per_tensor_quant(x * 0.25, quant_dtype=quantDtype)
        weight, w_scale = aiter.per_tensor_quant(weight * 2, quant_dtype=quantDtype)
    else:
        assert quant_mode in ("mxfp8-unswizzled", "mxfp8-swizzled")
        assert k % 32 == 0
        quantized: list[tuple[torch.Tensor, torch.Tensor]] = []
        for operand in (x, weight):
            # Vary magnitudes across rows and K blocks to expose layout mistakes.
            factors = torch.exp2(
                torch.randint(-2, 3, (operand.size(0), k // 32), device="cuda").float()
            )
            operand = (operand.float() * factors.repeat_interleave(32, dim=1)).to(dtype)
            values = torch.empty_like(operand, dtype=quantDtype)
            scales = torch.empty_like(factors, dtype=dtypes.fp8_e8m0)
            aiter.dynamic_per_group_scaled_quant(
                values, operand, scales, group_size=32, shuffle_scale=False
            )
            quantized.append((values, scales))
        (x, x_scale), (weight, w_scale) = quantized
    weightshuffle = shuffle_weight(weight, layout=(16, 16))
    pad_k = max(pad_a, 0)
    if pad_k > 0:
        x_full = torch.empty_strided(
            (m, k + pad_k),
            (k + pad_k, 1),
            dtype=x.dtype,
            device=x.device,
        )
        x_full[:, :k] = x
        x_asm = x_full[:, :k]
    else:
        x_asm = x
    # CK fp8 kernel set bias=None
    if quantDtype == dtypes.fp8:
        bias = None
    else:
        bias = torch.rand([1, n], dtype=dtype, device="cuda") * 10

    # x_pad, _ = F.pad(x,(0,128), "constant", 0).split([x.shape[1], 128],dim=1)
    # print(f"{x_pad.shape=}{x_pad.stride()}")

    # Correctness sweeps need one reference output, not a reference benchmark.
    a = reference_gemm(x, weight, x_scale, w_scale, bias, dtype, quant_mode=quant_mode)
    # skip_ck bypasses gemm_a8w8_CK (module_gemm_a8w8) only.
    # run_gemm_ck_bpreshuffle is gated by quantDtype/quant_mode below.
    if skip_ck or quant_mode != "per-token":
        avg_b = err_b = None
    else:
        b, avg_b = run_gemm_ck(x, weight, x_scale, w_scale, bias, dtype)
        shape_is_tuned = (quantDtype == dtypes.fp8) and is_shape_tuned(
            m, n, k, quantDtype
        )
        if shape_is_tuned:
            err_b = checkAllclose(
                a,
                b,
                msg="ck (tuned): ",
                rtol=1e-1,
                atol=1e-1,
                tol_err_ratio=1.0,
                printLog=False,
            )
        else:
            err_b = checkAllclose(
                a, b, msg="ck: ", rtol=1e-2, atol=1e-2, catastrophic_check=True
            )
    run_bpreshuffle = quant_mode == "per-token" and quantDtype != dtypes.i8
    if quant_mode == "per-token" and quantDtype == dtypes.i8:
        from aiter.ops.flydsl.gemm_a8w8_bpreshuffle_4wave import (
            supports_4wave_int8_shape,
        )

        run_bpreshuffle = (
            get_gfx() == "gfx950"
            and dtype == dtypes.bf16
            and supports_4wave_int8_shape(m, n, k)
        )
    if run_bpreshuffle:
        c, avg_c = run_gemm_ck_bpreshuffle(
            x,
            weightshuffle,
            x_scale,
            w_scale,
            bias,
            dtype,
            benchmark_iters=bpreshuffle_iters,
        )
        err_c = checkAllclose(
            a, c, msg="ck bpreshuffle: ", rtol=1e-2, atol=1e-2, catastrophic_check=True
        )
    else:
        avg_c = None
        err_c = None

    avg_d = None
    err_d = None
    if (
        dtype == dtypes.bf16
        and quantDtype == dtypes.i8
        and quant_mode == "per-token"
        and bias is not None
        and get_gfx() == "gfx942"
    ):
        bias_f32 = bias.to(dtypes.fp32)
        d, avg_d = run_gemm_asm(x_asm, weightshuffle, x_scale, w_scale, bias_f32, dtype)
        if d is not None:
            err_d = checkAllclose(
                a, d, msg="asm: ", rtol=1e-2, atol=1e-2, catastrophic_check=True
            )
        else:
            avg_d = None

    avg_hipb = err_hipb = None
    if (
        test_hipb
        and quantDtype == dtypes.fp8
        and (dtype == dtypes.bf16 or quant_mode != "per-token")
    ):
        init_hipblas()
        hipb_x_scale, hipb_w_scale = x_scale, w_scale
        if quant_mode == "mxfp8-swizzled":
            hipb_x_scale = shuffle_scale(x_scale)
            hipb_w_scale = shuffle_scale(w_scale)
        hipb, avg_hipb = run_aiter_hip(
            x,
            weight,
            hipb_x_scale,
            hipb_w_scale,
            dtype,
            quant_mode=quant_mode,
            bpreshuffle=False,
        )
        err_hipb = assertAllclose(
            a,
            hipb,
            msg=f"hipmm {quant_mode}: ",
            rtol=1e-2,
            atol=1e-2,
            catastrophic_check=True,
        )

    avg_gelu = None
    err_gelu = None
    avg_gelu_sol = None
    err_gelu_sol = None
    if (
        test_hipb
        and quantDtype == dtypes.fp8
        and get_gfx() == "gfx942"
        and dtype == dtypes.bf16
    ):
        # hipb_mm bpreshuffle only supports bfloat16 as output type
        init_hipblas()
        e, avg_e = run_aiter_hip(
            x,
            weightshuffle,
            x_scale,
            w_scale,
            dtype,
            quant_mode=quant_mode,
            bpreshuffle=True,
        )
        # e = e + bias
        err_e = checkAllclose(
            a,
            e,
            msg="hipmm bpreshuffle: ",
            rtol=1e-2,
            atol=1e-2,
            catastrophic_check=True,
        )

        if should_test_hipb_gelu(dtype, m, n, k, quantDtype):
            hipb_bias = torch.rand([n], dtype=dtype, device="cuda") * 10
            base, _ = run_aiter_hip(
                x,
                weightshuffle,
                x_scale,
                w_scale,
                dtype,
                bias=hipb_bias,
                quant_mode=quant_mode,
                bpreshuffle=True,
            )
            ref = F.gelu(base.float()).to(dtype)
            gelu, avg_gelu = run_aiter_hip(
                x,
                weightshuffle,
                x_scale,
                w_scale,
                dtype,
                bias=hipb_bias,
                use_gelu=True,
                quant_mode=quant_mode,
                bpreshuffle=True,
            )
            err_gelu = checkAllclose(
                ref,
                gelu,
                msg="hipmm gelu_bias: ",
                rtol=5e-2,
                atol=5e-2,
                catastrophic_check=True,
            )

            scale_b = w_scale.t()
            sols = hipb_findallsols(
                x,
                weightshuffle.t(),
                bias=hipb_bias,
                out_dtype=dtype,
                scaleA=x_scale,
                scaleB=scale_b,
                scaleC=None,
                bpreshuffle=True,
                use_gelu=True,
            )
            if len(sols) == 0:
                raise RuntimeError(
                    "hipb_findallsols(use_gelu=True) returned no solutions"
                )
            gelu_sol, avg_gelu_sol = run_aiter_hip(
                x,
                weightshuffle,
                x_scale,
                w_scale,
                dtype,
                bias=hipb_bias,
                use_gelu=True,
                solution_index=sols[0],
                quant_mode=quant_mode,
                bpreshuffle=True,
            )
            err_gelu_sol = checkAllclose(
                ref,
                gelu_sol,
                msg="hipmm gelu_bias selected sol: ",
                rtol=5e-2,
                atol=5e-2,
                catastrophic_check=True,
            )

            try:
                hipb_mm(
                    x,
                    weightshuffle.t(),
                    solution_index=-1,
                    bias=None,
                    out_dtype=dtype,
                    scaleA=x_scale,
                    scaleB=scale_b,
                    scaleOut=None,
                    bpreshuffle=True,
                    use_gelu=True,
                )
            except RuntimeError as exc:
                if "requires bias" not in str(exc):
                    raise
            else:
                raise AssertionError("hipb_mm(use_gelu=True) should require bias")

            try:
                hipb_findallsols(
                    x,
                    weightshuffle.t(),
                    bias=None,
                    out_dtype=dtype,
                    scaleA=x_scale,
                    scaleB=scale_b,
                    scaleC=None,
                    bpreshuffle=True,
                    use_gelu=True,
                )
            except RuntimeError as exc:
                if "requires bias" not in str(exc):
                    raise
            else:
                raise AssertionError(
                    "hipb_findallsols(use_gelu=True) should require bias"
                )
    else:
        avg_e = None
        err_e = None
    return {
        "ck us": avg_b,
        "ck err": err_b,
        "ck bpreshuffle us": avg_c,
        "ck bpreshuffle err": err_c,
        "asm us": avg_d,
        "asm err": err_d,
        "hipmm us": avg_hipb,
        "hipmm err": err_hipb,
        "hipmm bpreshuffle us": avg_e,
        "hipmm bpreshuffle err": err_e,
        "hipmm gelu_bias us": avg_gelu,
        "hipmm gelu_bias err": err_gelu,
        "hipmm gelu_bias selected sol us": avg_gelu_sol,
        "hipmm gelu_bias selected sol err": err_gelu_sol,
    }


def test_skinny_gemm(dtype, m, n, k, quantDtype=dtypes.fp8, cu_count=80):
    dim = (m, n, k)
    x = torch.randn((m, k), dtype=dtype, device="cuda")
    weight = torch.randn((n, k), dtype=dtype, device="cuda")
    x, x_scale = aiter.per_tensor_quant(x, quant_dtype=quantDtype)
    weight, w_scale = aiter.per_tensor_quant(weight, quant_dtype=quantDtype)
    bias = None

    a, avg_a = run_torch(
        x, weight, x_scale, w_scale, bias, dtype, quant_mode="per-tensor"
    )
    if m <= 2:
        b, avg_b = run_gemm_skinny(x, weight, x_scale, w_scale, None, dtype, cu_count)
    else:
        b, avg_b = run_gemm_ck(x, weight, x_scale, w_scale, bias, dtype)

    msg = f"dim: {dim!s:<20} dtype: {dtype}, quantDtype: {quantDtype}"
    if avg_a is not None and avg_b is not None:
        msg = f"[perf] {msg}, torch avg: {avg_a:<8.2f} us, skinny_gemm avg: {avg_b:<8.2f} us, uplift: {avg_a/avg_b-1:<5.1%}"
    checkAllclose(
        a, b, msg="a,b: " + msg, rtol=1e-2, atol=0.01, catastrophic_check=True
    )


def get_boundary_test_cases(cu_count, aligned_k):
    """
    Generate a list of boundary test cases (m, n, k) for the GEMM kernel.
    These test cases cover the edges of each valid region and transition points between regions.
    All k values are divisible by 8.

    Returns:
        list: A list of tuples (m, n, k) representing boundary conditions.
    """
    boundary_cases = []

    # Region 1: m=1 and m in [2,4]
    # m = 1 boundaries
    boundary_cases.extend(
        [
            (1, 1, aligned_k),  # min m, min n, min k
            (1, 1, 9216),  # min m, min n, max k
            (1, 2 * cu_count, aligned_k),  # min m, max n, min k
            (1, 2 * cu_count, 9216),  # min m, max n, max k
        ]
    )

    # m = 2 boundaries (min in [2,4])
    boundary_cases.extend(
        [
            (2, 1, aligned_k),  # min m in range, min n, min k
            (2, 1, 9216),  # min m in range, min n, max k
            (2, cu_count, aligned_k),  # min m in range, max n, min k
            (2, cu_count, 9216),  # min m in range, max n, max k
        ]
    )

    # # m = 4 boundaries (max in [2,4])
    # boundary_cases.extend(
    #     [
    #         (4, 1, aligned_k),  # max m in range, min n, min k
    #         (4, 1, 9216),  # max m in range, min n, max k
    #         (4, cu_count, aligned_k),  # max m in range, max n, min k
    #         (4, cu_count, 9216),  # max m in range, max n, max k
    #         (4, cu_count - 1, 9216),  # max m in range, max n-1, max k
    #     ]
    # )

    return boundary_cases


def generate_test_cases(cu_count, ratio, aligned_k):
    """
    Generate a list of (m, n, k) tuples that satisfy the kernel's constraints,
    sampling the valid parameter space at a given ratio. All generated k values
    will be divisible by 8.

    Args:
        ratio (float): Sampling ratio (0.0 to 1.0). Determines the proportion of valid
                       (m, n, k) tuples to include in the output.

    Returns:
        list: A list of tuples (m, n, k) that meet the kernel constraints,
              sampled according to the ratio.

    Raises:
        ValueError: If ratio is not in [0.0, 1.0].
    """
    if ratio < 0.0 or ratio > 1.0:
        raise ValueError("ratio must be a float between 0.0 and 1.0")

    test_cases = []

    # Region 1: m=1 and m in [2,4]
    # m = 1
    m = 1
    for n in range(1, 2 * cu_count + 1):  # n: 1 to 2 * cu_count
        for k in range(
            16, 9217, aligned_k
        ):  # k: multiples of aligned_k from aligned_k to 9216
            if random.random() <= ratio:
                test_cases.append((m, n, k))

    # m in [2, 4]
    for m in range(2, 5):  # m: 2, 3, 4
        for n in range(1, cu_count + 1):  # n: 1 to cu_count
            for k in range(
                16, 9217, aligned_k
            ):  # k: multiples of aligned_k from aligned_k to 9216
                if random.random() <= ratio:
                    test_cases.append((m, n, k))

    return test_cases


def calculate_total_valid_points(cu_count, aligned_k):
    """Calculate the total number of valid (m, n, k) tuples that satisfy the kernel constraints with k divisible by 8."""
    total = 0

    # Region 1: m=1
    total += (
        2 * cu_count * (9216 // aligned_k)
    )  # m=1, n=1..2*cu_count, k=aligned_k,16,...,9216

    # Region 1: m in [2,4]
    total += (
        3 * cu_count * (9216 // aligned_k)
    )  # m=2,3,4; n=1..cu_count; k=aligned_k,16,...,9216

    return total


def test_normal_gemm_a8w8(
    l_dtype, l_quantDtype, l_mnk, pad_a=128, skip_ck=False, quant_modes=("per-token",)
):
    is_gfx1250 = get_gfx() == "gfx1250"
    if is_gfx1250 and not skip_ck:
        aiter.logger.warning("gfx1250 has no CK a8w8 path; forcing skip_ck=True.")
        skip_ck = True
    df = []
    for dtype in l_dtype:
        for quantDtype in l_quantDtype:
            if is_gfx1250 and quantDtype == dtypes.i8:
                aiter.logger.warning(
                    "gfx1250 a8w8 only supports fp8 pertoken quant; skipping i8 shapes."
                )
                continue
            for m, n, k in l_mnk:
                for quant_mode in quant_modes:
                    if quant_mode != "per-token" and quantDtype != dtypes.fp8:
                        aiter.logger.warning(
                            "%s GEMM cases require FP8 operands; skipping.", quant_mode
                        )
                        continue
                    if (
                        quant_mode in ("mxfp8-unswizzled", "mxfp8-swizzled")
                        and get_gfx() != "gfx950"
                    ):
                        aiter.logger.warning(
                            "MXFP8 hipb_mm cases require gfx950; skipping."
                        )
                        continue
                    if quant_mode == "mxfp8-unswizzled" and m == 1:
                        aiter.logger.warning(
                            "Skipping unswizzled MXFP8 with hipBLASLt N=1 (test m=1)."
                        )
                        continue
                    if quant_mode == "mxfp8-swizzled" and init_hipblas() < (1, 3, 0):
                        aiter.logger.warning(
                            "Swizzled MXFP8 requires hipBLASLt >=1.3; skipping."
                        )
                        continue
                    ret = test_gemm(
                        dtype,
                        m,
                        n,
                        k,
                        quantDtype,
                        pad_a=pad_a,
                        skip_ck=skip_ck,
                        quant_mode=quant_mode,
                    )
                    df.append(ret)
    df = pd.DataFrame(df)
    df_md = df.to_markdown(index=False)
    aiter.logger.info("gemm_a8w8 summary (markdown):\n%s", df_md)
    return df


def test_skinny_gemm_a8w8_pertoken_quant():
    # seed = 8779
    # torch.manual_seed(seed)
    # torch.cuda.manual_seed(seed)
    random.seed(137)

    aligned_k = 16
    # cu_count = 80
    cu_count = torch.cuda.get_device_properties(device="cuda").multi_processor_count
    # ratio = 0.002
    ratio = 0.0002

    # Calculate and print total valid points
    total_points = calculate_total_valid_points(cu_count, aligned_k)
    boundary_mnk_list = get_boundary_test_cases(cu_count, aligned_k)
    mnk_list = generate_test_cases(cu_count, ratio, aligned_k)
    test_mnk_list = []
    test_mnk_list.extend(
        [
            # [3, 1, 8192],
            # [4, 1, 8192],
            # [4, 32, 8192],
            # [4, 32, 9216],
            [2, 320, 32768],
            [2, 640, 32768],
            [2, 1280, 32768],
            [2, 320, 32768 + 1024],
            [2, 320, 2 * 32768],
            [1, 4, 1264],
            [1, 12, 8720],
            [1, 17, 6192],
            [1, 40, 9024],
            [2, 27, 4544],
            [2, 28, 6544],
            [2, 57, 1952],
            [2, 60, 96],
        ]
    )
    test_mnk_list.extend(boundary_mnk_list)
    # test_mnk_list.extend(mnk_list)
    print(f"cu_count={cu_count}")
    print(f"len(boundary_mnk_list)={len(boundary_mnk_list)}")
    print(f"len(mnk_list)={len(mnk_list)}")
    print(
        f"total valid (m, n, k) tuples with k divisible by {aligned_k}: {total_points}"
    )
    print(f"total test case count: {2 * len(test_mnk_list)}")

    loop_count = 1
    for i in range(loop_count):
        for mnk in test_mnk_list:
            m, n, k = mnk
            for quant_dtype in [dtypes.fp8]:
                for dtype in [dtypes.fp16, dtypes.bf16]:
                    test_skinny_gemm(dtype, m, n, k, quant_dtype, cu_count)


def make_int8_4wave_case(shape, seed):
    m, n, k = shape
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randint(
        -31, 32, (m, k), dtype=torch.int8, device="cuda", generator=generator
    )
    weight = torch.randint(
        -31, 32, (n, k), dtype=torch.int8, device="cuda", generator=generator
    )
    x_scale = (
        torch.rand((m, 1), dtype=torch.float32, device="cuda", generator=generator)
        * 1e-3
        + 1e-4
    )
    w_scale = (
        torch.rand((1, n), dtype=torch.float32, device="cuda", generator=generator)
        * 1e-3
        + 1e-4
    )
    return {
        "x": x,
        "weight": weight,
        "weight_shuffled": shuffle_weight(weight, layout=(16, 16)).contiguous(),
        "x_scale": x_scale,
        "w_scale": w_scale,
    }


def int8_4wave_reference(case):
    accum = F.linear(case["x"].float(), case["weight"].float())
    return (accum * (case["x_scale"] * case["w_scale"])).to(torch.bfloat16)


def _expect_value_error(message, launch, *args, **kwargs):
    try:
        launch(*args, **kwargs)
    except ValueError as error:
        if message not in str(error):
            raise
    else:
        raise AssertionError(f"expected ValueError containing {message!r}")


@torch.no_grad()
def run_int8_4wave_ci_correctness():
    """Observable correctness cases run by AITER's script-based CI entry."""
    if get_gfx() != "gfx950":
        aiter.logger.info("INT8 4-wave correctness: skipped, requires gfx950")
        return

    cases = (
        (17, 32, 256),
        (257, 272, 1024),
        (257, 272, 1152),
        (4352, 4608, 5120),
    )
    for m, n, k in cases:
        case = make_int8_4wave_case((m, n, k), m + n + k)
        actual = aiter.gemm_a8w8_bpreshuffle(
            case["x"],
            case["weight_shuffled"],
            case["x_scale"],
            case["w_scale"],
        )
        expected = int8_4wave_reference(case)
        assert torch.equal(actual, expected), (m, n, k)

    # Padded weights dispatch at the physical K, with XQ zero-padded to match.
    case = make_int8_4wave_case((17, 32, 256), 384)
    padded = aiter.gemm_a8w8_bpreshuffle(
        case["x"],
        shuffle_weight(case["weight"], layout=(16, 16), pad_k_to=384).contiguous(),
        case["x_scale"],
        case["w_scale"],
    )
    assert torch.equal(padded, int8_4wave_reference(case))

    # Signed extrema exercise true INT8 rather than a narrowed test range.
    m, n, k = 17, 32, 256
    x_extreme = torch.full((m, k), -128, dtype=torch.int8, device="cuda")
    weight_extreme = torch.full((n, k), 127, dtype=torch.int8, device="cuda")
    x_scale_extreme = torch.full((m, 1), 1e-3, dtype=torch.float32, device="cuda")
    w_scale_extreme = torch.full((1, n), 2e-3, dtype=torch.float32, device="cuda")
    extreme = aiter.gemm_a8w8_bpreshuffle(
        x_extreme,
        shuffle_weight(weight_extreme, layout=(16, 16)).contiguous(),
        x_scale_extreme,
        w_scale_extreme,
    )
    extreme_ref = (
        F.linear(x_extreme.float(), weight_extreme.float())
        * (x_scale_extreme * w_scale_extreme)
    ).to(torch.bfloat16)
    assert torch.equal(extreme, extreme_ref)

    # At the largest K, all-(-128) products sum to just below the INT32 limit.
    from aiter.ops.flydsl.gemm_a8w8_bpreshuffle_4wave import BLOCK_K, MAX_K

    ones_m = torch.ones((1, 1), dtype=torch.float32, device="cuda")
    ones_n = torch.ones((1, 16), dtype=torch.float32, device="cuda")
    limit = aiter.gemm_a8w8_bpreshuffle(
        torch.full((1, MAX_K), -128, dtype=torch.int8, device="cuda"),
        shuffle_weight(
            torch.full((16, MAX_K), -128, dtype=torch.int8, device="cuda"),
            layout=(16, 16),
        ).contiguous(),
        ones_m,
        ones_n,
    )
    limit_ref = torch.full(
        (1, 16), float(128 * 128 * MAX_K), dtype=torch.float32, device="cuda"
    )
    assert torch.equal(limit, limit_ref.to(torch.bfloat16))

    # Zero rows return an empty BF16 matrix without compiling a specialization.
    n = k = 256
    zero = aiter.gemm_a8w8_bpreshuffle(
        torch.empty((0, k), dtype=torch.int8, device="cuda"),
        shuffle_weight(
            torch.zeros((n, k), dtype=torch.int8, device="cuda"),
            layout=(16, 16),
        ).contiguous(),
        torch.empty((0, 1), dtype=torch.float32, device="cuda"),
        torch.ones((1, n), dtype=torch.float32, device="cuda"),
    )
    assert zero.shape == (0, n)

    # A bias is added in FP32 before the one BF16 rounding, non-persistent and
    # persistent, from an FP32 or a BF16 bias.
    for shape, bias_dtype in (
        ((17, 32, 256), torch.float32),
        ((4352, 4608, 5120), torch.float32),
        ((257, 272, 1024), torch.bfloat16),
    ):
        case = make_int8_4wave_case(shape, sum(shape) + 1)
        bias = (torch.randn(shape[1], device="cuda") * 4).to(bias_dtype)
        biased = aiter.gemm_a8w8_bpreshuffle(
            case["x"], case["weight_shuffled"], case["x_scale"], case["w_scale"], bias
        )
        accum = F.linear(case["x"].float(), case["weight"].float())
        expected = (accum * (case["x_scale"] * case["w_scale"]) + bias.float()).to(
            torch.bfloat16
        )
        assert torch.equal(biased, expected), (shape, bias_dtype)

    case = make_int8_4wave_case((17, 32, 256), 7)
    for bias, message in (
        (torch.zeros(31, device="cuda"), "bias must be [32] or [1, 32]"),
        (torch.zeros(2, 16, device="cuda"), "bias must be [32] or [1, 32]"),
        (torch.zeros(32, dtype=torch.int32, device="cuda"), "FP32, BF16 or FP16"),
    ):
        _expect_value_error(
            message,
            aiter.gemm_a8w8_bpreshuffle,
            case["x"],
            case["weight_shuffled"],
            case["x_scale"],
            case["w_scale"],
            bias,
        )

    _expect_value_error(
        "BF16 output",
        lambda: aiter.gemm_a8w8_bpreshuffle(
            case["x"],
            case["weight_shuffled"],
            case["x_scale"],
            case["w_scale"],
            dtype=torch.float16,
        ),
    )
    _expect_value_error(
        "FP32",
        lambda: aiter.gemm_a8w8_bpreshuffle(
            case["x"],
            case["weight_shuffled"],
            case["x_scale"].half(),
            case["w_scale"],
        ),
    )
    _expect_value_error(
        "K >= 256",
        lambda: aiter.gemm_a8w8_bpreshuffle(
            torch.zeros((17, 128), dtype=torch.int8, device="cuda"),
            shuffle_weight(
                torch.zeros((32, 128), dtype=torch.int8, device="cuda"),
                layout=(16, 16),
            ).contiguous(),
            torch.ones((17, 1), dtype=torch.float32, device="cuda"),
            torch.ones((1, 32), dtype=torch.float32, device="cuda"),
        ),
    )
    _expect_value_error(
        "accumulate in INT32",
        lambda: aiter.gemm_a8w8_bpreshuffle(
            torch.zeros((1, MAX_K + BLOCK_K), dtype=torch.int8, device="cuda"),
            torch.zeros((16, MAX_K + BLOCK_K), dtype=torch.int8, device="cuda"),
            ones_m,
            ones_n,
        ),
    )

    # Compile, graph and stream smoke use one small untuned specialization.
    case = make_int8_4wave_case((257, 272, 384), 11)
    x = case["x"]
    x_scale = case["x_scale"]
    shuffled = case["weight_shuffled"]
    w_scale = case["w_scale"]
    eager = aiter.gemm_a8w8_bpreshuffle(x, shuffled, x_scale, w_scale)

    def launch(x_arg, scale_arg):
        return aiter.gemm_a8w8_bpreshuffle(x_arg, shuffled, scale_arg, w_scale)

    compiled = torch.compile(launch, fullgraph=True)
    assert torch.equal(compiled(x, x_scale), eager)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = launch(x, x_scale)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, eager)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        streamed = launch(x, x_scale)
        consumed = streamed.float() * 2
    side.synchronize()
    assert torch.equal(streamed, eager)
    assert torch.equal(consumed, eager.float() * 2)
    aiter.logger.info(
        "INT8 4-wave correctness: passed %d bit-exact shapes, padded K, signed "
        "extrema up to the INT32 K limit, zero rows, fused bias, contract "
        "rejections, compile, graph and stream",
        len(cases),
    )


@torch.no_grad()
def run_int8_4wave_dispatch_checks():
    """INT8 routing decisions, checked with fake tuned rows and launches."""
    if get_gfx() != "gfx950":
        aiter.logger.info("INT8 4-wave dispatch checks: skipped, requires gfx950")
        return

    from aiter.ops import gemm_op_a8w8
    from aiter.ops.flydsl import gemm_a8w8_bpreshuffle_4wave as four_wave
    from aiter.ops.flydsl.kernels.gemm_a8w8_8wave import _xcd_contiguous_index

    def operands(k, weight_k, m=2, n=16):
        return (
            torch.zeros((m, k), dtype=torch.int8, device="cuda"),
            torch.zeros((n, weight_k), dtype=torch.int8, device="cuda"),
            torch.ones((m, 1), dtype=torch.float32, device="cuda"),
            torch.ones((1, n), dtype=torch.float32, device="cuda"),
        )

    def flydsl_launch(
        row_for_k, m=2, k=256, weight_k=256, cu_num=256, num_xcds=8, bias=None
    ):
        seen = {"lookups": []}

        def lookup(lookup_m, lookup_n, lookup_k, *_args, **_kwargs):
            seen["lookups"].append((lookup_m, lookup_n, lookup_k))
            return row_for_k(lookup_k)

        def launch(XQ, WQ, x_scale, w_scale, out, config, bias=None):
            seen.update(
                x_shape=tuple(XQ.shape),
                kernel_name=config["kernelName"],
                bias=bias is not None,
            )
            return out

        with mock.patch.multiple(
            gemm_op_a8w8,
            get_GEMM_config_with_quant_type=lookup,
            gemm_a8w8_bpreshuffle_flydsl=launch,
        ), mock.patch.multiple(
            four_wave,
            get_cu_num=lambda: cu_num,
            get_cdna4_num_xcds=lambda *_args: num_xcds,
        ):
            gemm_op_a8w8.gemm_a8w8_bpreshuffle(*operands(k, weight_k, m), bias)
        return seen

    # Padded weights look up their tuned row, and launch, at the physical K.
    row_256 = {
        "libtype": "flydsl",
        "splitK": 0,
        "kernelName": four_wave.make_4wave_kernel_name(K=256),
    }
    seen = flydsl_launch(lambda k: row_256 if k == 256 else None, weight_k=384)
    assert seen["lookups"] == [(2, 16, 384)], seen
    assert seen["x_shape"] == (2, 384) and "_k384" in seen["kernel_name"], seen

    # A tuning miss on a 128-CU device selects the 4-XCD runtime variant.
    seen = flydsl_launch(lambda k: None, cu_num=128, num_xcds=4)
    assert seen["kernel_name"].endswith("_k256_xcd4"), seen

    # Only rows that run on FlyDSL at the launch M and K are used. The generic
    # launcher would hand M above PRESHUFFLE_M_MAX to the FP8-only CK kernel.
    generic = "flydsl_bpreshuflle_64x64x128_I8_I8_B16_1x2x0x2_default"
    for libtype, kernel_name, m, uses_row in (
        ("flydsl", row_256["kernelName"], 2, True),
        ("flydsl", generic, 2, True),
        ("flydsl", generic, 65537, False),
        ("flydsl", "unparseable_row", 2, False),
        ("asm", "asm_row", 2, False),
    ):
        row = {"libtype": libtype, "splitK": 0, "kernelName": kernel_name}
        seen = flydsl_launch(lambda k, row=row: row, m=m)
        fallback = four_wave.default_4wave_kernel_name(
            m, 16, 256, cu_num=256, num_xcds=8
        )
        assert seen["kernel_name"] == (kernel_name if uses_row else fallback), row

    # A bias needs the 4-wave epilogue: a 4-wave row keeps its kernel, and any other
    # FlyDSL row gives way to the 4-wave default.
    bias = torch.zeros(16, dtype=torch.float32, device="cuda")
    for kernel_name, uses_row in ((row_256["kernelName"], True), (generic, False)):
        row = {"libtype": "flydsl", "splitK": 0, "kernelName": kernel_name}
        seen = flydsl_launch(lambda k, row=row: row, bias=bias)
        fallback = four_wave.default_4wave_kernel_name(
            2, 16, 256, cu_num=256, num_xcds=8
        )
        assert seen["kernel_name"] == (kernel_name if uses_row else fallback), row
        assert seen["bias"], row

    # gemm_a8w8_ASM ignores rows of other backends in the shared table.
    def asm_launch(row):
        seen = {}

        def asm(XQ, WQ, x_scale, w_scale, out, kernel_name, bias, **kwargs):
            seen.update(kernel_name=kernel_name, split_k=kwargs["splitK"])
            return out

        with mock.patch.multiple(
            gemm_op_a8w8,
            get_GEMM_config_with_quant_type=lambda *_args, **_kwargs: row,
            gemm_a8w8_asm=asm,
        ):
            bias = torch.zeros((1, 16), dtype=torch.float32, device="cuda")
            gemm_op_a8w8.gemm_a8w8_ASM(*operands(256, 256), bias)
        return seen

    flydsl_row = {"libtype": "flydsl", "splitK": 0, "kernelName": "flydsl_row"}
    asm_row = {"libtype": "asm", "splitK": 2, "kernelName": "asm_row"}
    assert asm_launch(flydsl_row) == {"kernel_name": "", "split_k": 1}
    assert asm_launch(asm_row) == {"kernel_name": "asm_row", "split_k": 2}
    # Every other row is ASM, as before FlyDSL INT8: also with libtype blank
    # (pandas reads NaN), filled with 0 by a table merge, or absent.
    legacy_rows = [
        {**asm_row, "libtype": value} for value in ("", float("nan"), "0", 0)
    ]
    legacy_rows.append({key: v for key, v in asm_row.items() if key != "libtype"})
    for row in legacy_rows:
        assert asm_launch(row) == {"kernel_name": "asm_row", "split_k": 2}, row

    # Oversized shapes are rejected before the tuned-row lookup.
    def lookup_before_check(*_args, **_kwargs):
        raise AssertionError("tuned-row lookup ran before the INT8 contract check")

    with mock.patch.object(
        gemm_op_a8w8, "get_GEMM_config_with_quant_type", lookup_before_check
    ):
        over_k = four_wave.MAX_K + four_wave.BLOCK_K
        for m, n, k, message in (
            (1, 16, over_k, "accumulate in INT32"),
            (65536, 16384, 256, "M*N*2, M*K_w and N*K_w below 2**31"),
        ):
            _expect_value_error(
                message, gemm_op_a8w8.gemm_a8w8_bpreshuffle, *operands(k, k, m, n)
            )

    # Compile guards: persistent mode needs an even K128 tile count, and K
    # stays small enough for full-range INT8 sums to fit in INT32.
    _expect_value_error(
        "even number of K128 tiles",
        four_wave.validate_4wave_config,
        K=384,
        xcd_swizzle=8,
        num_cu=256,
        num_xcds=8,
    )
    max_k = four_wave.MAX_K
    assert max_k * 128 * 128 < 2**31 <= over_k * 128 * 128
    assert four_wave.supports_4wave_int8_shape(1, 16, max_k)
    assert not four_wave.supports_4wave_int8_shape(1, 16, over_k)
    _expect_value_error(
        "K must be in",
        four_wave.validate_4wave_config,
        K=over_k,
        xcd_swizzle=8,
        num_cu=0,
        num_xcds=8,
    )

    # The workgroup remap stays a permutation for non-power-of-two XCD counts.
    for num_xcds in (3, 5):
        for num_wg in (1, 7, 31, 64):
            remapped = [
                _xcd_contiguous_index(wgid, num_wg, num_xcds) for wgid in range(num_wg)
            ]
            assert sorted(remapped) == list(range(num_wg)), (num_xcds, num_wg)

    aiter.logger.info(
        "INT8 4-wave dispatch checks: passed padded-K lookup, 4-XCD fallback, "
        "backend row filtering, contract before lookup and compile guards"
    )


# FP8 gate-up GEMM with a SwiGLU epilogue (FlyDSL 8-wave a8w8, gfx950):
# out = silu(G) * U in bf16, G and U the gate and up halves of x @ W.T with
# per-token x and per-channel W scales. Rows are (m, n, k) with n the gate-up
# width 2 * d.
#
# The correctness checks and the summary table bound |out - y| per element,
# y the fp64 reference, by a rounding term and an accumulation term. The GEMM
# accumulates fp8 products into fp32 with MFMA instructions, so G's error
# scales with E_G, the sum of the absolute products, not with G.
#
# These bounds assume G's error below 2^-17 E_G and U's below 2^-17 E_U.
# Through y = silu(G) * U, SWIGLU_ACC_TOL * (|silu'(G)| E_G |U| +
# |silu(G)| E_U) then bounds y's error with an 8x margin.
#
# Measured on MI350X, on 128 rows of operands from this file's generator at
# M 4116, N 18432, K 3072: the fused kernel's largest errors are 2^-18.68 E_G
# in G and 2^-18.81 E_U in U.
#
# Real activations can exceed 2^-17 E_G. On gate-up inputs captured, as
# reported, from black-forest-labs/flux-3-image-klein-base (MI350X, K 3072):
# - of the fused kernel's G values on 128 rows of each of 495 calls, 0.8 %
#   exceeded 2^-17 E_G;
# - 361 of those 583,925,760 values exceeded 2^-14 E_G, the largest
#   2^-13.1 E_G;
# - of its U values there, 0.18 % exceeded 2^-17 E_U and 144 exceeded
#   2^-14 E_U, the largest 2^-13.3 E_U;
# - on 128 rows of each of 33 of those calls, 1 of 38,928,384 outputs fell
#   outside swiglu_fused_bound.
SWIGLU_ACC_TOL = 2**-14
# A rounding to bf16 moves a value by at most 2^-8 of it (half an ulp); 2^-10
# more covers the fp32 scale products and silu formula.
SWIGLU_BF16_RTOL = 2**-8 + 2**-10
# Below g = -88, the true y = silu(g) * u is below 2^-120 |u|; 2^-100 of the
# row's largest value covers it. In fp32, silu(g) is 0 from about g = -88.72
# down, where exp(-g) overflows.
SWIGLU_FLOOR = 2**-100


def make_a8w8_swiglu_case(m, n, k, seed, zero_rows=()):
    """fp8 operands of a gate-up GEMM with distinct per-row and per-channel
    magnitudes, so a scale applied to the wrong row or channel shows."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    row_gain = (
        2.0 ** torch.randint(-3, 4, (m, 1), device="cuda", generator=generator).float()
    )
    x = torch.randn((m, k), device="cuda", generator=generator) * row_gain
    if zero_rows:
        x[list(zero_rows)] = 0
    channel_gain = (
        2.0 ** torch.randint(-2, 3, (n, 1), device="cuda", generator=generator).float()
    )
    weight = (
        torch.randn((n, k), device="cuda", generator=generator) * k**-0.5 * channel_gain
    )
    xq, x_scale = aiter.pertoken_quant(x.to(dtypes.bf16), quant_dtype=dtypes.fp8)
    wq, w_scale = aiter.pertoken_quant(weight.to(dtypes.bf16), quant_dtype=dtypes.fp8)
    return {
        "xq": xq,
        "x_scale": x_scale,
        "wq": wq,
        "w_scale": w_scale,
        "wq_shuffled": shuffle_weight(wq, layout=(16, 16)).contiguous(),
    }


def a8w8_swiglu_reference(case):
    """silu(G) * U in fp64 from the dequantized operands, as fp32:
    "y"     the result;
    "acc"   the scale of its accumulation error, |silu'(G)| E_G |U| +
            |silu(G)| E_U, E the sums of the absolute products;
    "sens"  how far relative errors r in G and U move y, to first order, in
            units of r: |silu'(G) G U| + |silu(G) U|;
    "amax"  each row's largest |y|."""
    xq, wq = case["xq"].double(), case["wq"].double()
    scales = case["x_scale"].double() * case["w_scale"].double().view(1, -1)
    g_u = F.linear(xq, wq) * scales
    e = F.linear(xq.abs(), wq.abs()) * scales
    d = g_u.shape[1] // 2
    g, u, e_g, e_u = g_u[:, :d], g_u[:, d:], e[:, :d], e[:, d:]
    sig = torch.sigmoid(g)
    silu = g * sig
    dsilu = sig * (1 + g * (1 - sig))
    y = silu * u
    acc = dsilu.abs() * e_g * u.abs() + silu.abs() * e_u
    sens = (dsilu * g * u).abs() + y.abs()
    amax = y.abs().amax(dim=1, keepdim=True)
    return {
        "y": y.float(),
        "acc": acc.float(),
        "sens": sens.float(),
        "amax": amax.float(),
    }


def swiglu_fused_bound(ref):
    """The fused kernel: one rounding of y to bf16."""
    return (
        SWIGLU_BF16_RTOL * ref["y"].abs()
        + SWIGLU_ACC_TOL * ref["acc"]
        + SWIGLU_FLOOR * ref["amax"]
    )


def swiglu_unfused_bound(ref):
    """The unfused chain: G and U rounded to bf16 before silu_and_mul, then y.
    To first order the two input roundings move y by up to 2^-8 sens; the
    2^-10 in SWIGLU_BF16_RTOL also covers the higher-order terms, below
    2^-10 sens while G >= -88."""
    return (
        SWIGLU_BF16_RTOL * (ref["y"].abs() + ref["sens"])
        + SWIGLU_ACC_TOL * ref["acc"]
        + SWIGLU_FLOOR * ref["amax"]
    )


def check_swiglu_bound(out, ref, bound, msg):
    """Asserts |out - ref| <= bound per element (checkAllclose on the error in
    units of the bound); returns the fraction outside, 0."""
    bound = bound.clamp(min=torch.finfo(torch.float32).tiny)
    err = checkAllclose(
        (out.to(dtypes.fp32) - ref) / bound,
        torch.zeros_like(ref),
        rtol=0,
        atol=1,
        msg=f"{msg} [error / bound] ",
    )
    assert err == 0, f"{msg}: {err:.2%} of elements outside the bound"
    return err


def unfused_swiglu(xq, wq_shuffled, x_scale, w_scale):
    """The unfused chain on the same GEMM: the 8-wave a8w8 GEMM to bf16 at the
    fused kernel's configuration, then silu_and_mul."""
    from aiter.ops.flydsl.gemm_a8w8_bpreshuffle_8wave import flydsl_8wave_gemm_a8

    m, n = xq.shape[0], wq_shuffled.shape[0]
    g_u = torch.empty((m, n), dtype=dtypes.bf16, device="cuda")
    flydsl_8wave_gemm_a8(
        xq,
        wq_shuffled,
        x_scale,
        w_scale,
        g_u,
        256,
        256,
        waves_per_eu=2,
        xcd_swizzle=4,
    )
    y = torch.empty((m, n // 2), dtype=dtypes.bf16, device="cuda")
    aiter.silu_and_mul(y, g_u)
    return y


@benchmark()
def test_gemm_a8w8_8wave_swiglu(m, n, k):
    from aiter.ops.flydsl.gemm_a8w8_8wave_swiglu import flydsl_8wave_gemm_a8_swiglu

    case = make_a8w8_swiglu_case(m, n, k, seed=m + n + k)
    ref = a8w8_swiglu_reference(case)
    operands = (case["xq"], case["wq_shuffled"], case["x_scale"], case["w_scale"])
    # name: (function, the bound of its error against the reference)
    candidates = {
        "swiglu": (flydsl_8wave_gemm_a8_swiglu, swiglu_fused_bound(ref)),
        "unfused": (unfused_swiglu, swiglu_unfused_bound(ref)),
    }
    flops = 2 * m * n * k
    ret = {"gfx": get_gfx()}
    outs = {}
    for name, (fn, bound) in candidates.items():
        out, us = gemm_perftest(fn)(*operands)
        outs[name] = out
        # The op's operands and its output; the unfused chain's intermediate
        # is not counted.
        nbytes = sum(t.nbytes for t in operands) + out.nbytes
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6 if us else None
        ret[f"{name} TB/s"] = nbytes / us / 1e6 if us else None
        ret[f"{name} err"] = check_swiglu_bound(out, ref["y"], bound, name)

    check_swiglu_bound(
        outs["swiglu"],
        outs["unfused"].to(dtypes.fp32),
        swiglu_fused_bound(ref) + swiglu_unfused_bound(ref),
        "swiglu vs unfused",
    )
    return ret


@torch.no_grad()
def run_fp8_8wave_swiglu_correctness():
    """Shape seams, configurations, preallocated outputs, a zero row, repeat,
    graph, side stream, another GPU, buffer-size limits and contract checks of
    the FP8 SwiGLU GEMM; the swept shapes are in test_gemm_a8w8_8wave_swiglu."""
    if get_gfx() != "gfx950":
        aiter.logger.info("FP8 8-wave SwiGLU correctness: skipped, requires gfx950")
        return
    from aiter.ops.flydsl.gemm_a8w8_8wave_swiglu import (
        check_buffer_sizes,
        compile_8wave_gemm_swiglu,
        flydsl_8wave_gemm_a8_swiglu,
    )

    def operands_of(case):
        return case["xq"], case["wq_shuffled"], case["x_scale"], case["w_scale"]

    def run(case, **kwargs):
        return flydsl_8wave_gemm_a8_swiglu(*operands_of(case), **kwargs)

    def launcher_keys(case, **kwargs):
        """The output of one call, and the keys it passed to the launcher
        factory: (device, K, block_m, waves_per_eu, xcd_swizzle)."""
        lazy = compile_8wave_gemm_swiglu.lazy
        with mock.patch.object(compile_8wave_gemm_swiglu, "lazy", wraps=lazy) as spy:
            out = run(case, **kwargs)
        return out, [call.args for call in spy.call_args_list]

    # M around the 256-row tile. Output widths n / 2 below one workgroup's
    # 128 columns (32, 48), not a multiple of them (96, 160), and past eight
    # workgroups (1056). K with 0, 1 and 2 main-loop iterations.
    shapes = [(m, 1024, 512) for m in (1, 255, 256, 257)]
    shapes += [(130, n, 512) for n in (64, 96, 192, 320, 2112)]
    shapes += [(300, 512, k) for k in (256, 384, 512)]
    for m, n, k in shapes:
        zero_rows = (m // 2,) if m > 1 else ()
        case = make_a8w8_swiglu_case(m, n, k, seed=3 * m + n + k, zero_rows=zero_rows)
        ref = a8w8_swiglu_reference(case)
        out = run(case)
        check_swiglu_bound(out, ref["y"], swiglu_fused_bound(ref), f"{(m, n, k)}")
        for row in zero_rows:
            assert not out[row].float().any(), f"{(m, n, k)}: zero row {row}"

    # Every accepted block_m, and waves_per_eu and xcd_swizzle off their
    # defaults (2 and 4). M and N/2 are not multiples of the tiles, so the
    # XCD remap meets partial grids.
    case = make_a8w8_swiglu_case(300, 2112, 384, seed=11)
    ref = a8w8_swiglu_reference(case)
    configs = ((128, 1, 0), (128, 4, 8), (256, 3, 8), (256, 2, 0))
    current = torch.device("cuda", torch.cuda.current_device())
    for block_m, waves_per_eu, xcd_swizzle in configs:
        out, keys = launcher_keys(
            case, block_m=block_m, waves_per_eu=waves_per_eu, xcd_swizzle=xcd_swizzle
        )
        # Each field reaches the launcher's key: the output alone would not
        # show a configuration replaced by the default.
        assert keys == [(current, 384, block_m, waves_per_eu, xcd_swizzle)], keys
        check_swiglu_bound(
            out,
            ref["y"],
            swiglu_fused_bound(ref),
            f"block_m {block_m}, {waves_per_eu}x{xcd_swizzle}",
        )

    # A preallocated output filled with NaN: every element is written. The
    # same call twice gives the same bytes.
    m, n, k = 257, 2112, 384
    case = make_a8w8_swiglu_case(m, n, k, seed=5)
    ref = a8w8_swiglu_reference(case)
    out = torch.full((m, n // 2), float("nan"), dtype=dtypes.bf16, device="cuda")
    assert run(case, out=out).data_ptr() == out.data_ptr()
    check_swiglu_bound(out, ref["y"], swiglu_fused_bound(ref), "preallocated")
    assert torch.equal(run(case).view(torch.int16), out.view(torch.int16))

    # A CUDA graph replay writes the result again into the captured output.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_graph = run(case)
    out_graph.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_graph.view(torch.int16), out.view(torch.int16))

    # A launch inside a side stream's context runs on that stream. The
    # current stream stays busy after the side stream waits for it, so a
    # launch on the current stream would leave NaN where the side stream
    # reads the result.
    streamed = torch.full_like(out, float("nan"))
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    torch.cuda._sleep(50_000_000)
    with torch.cuda.stream(side):
        run(case, out=streamed)
        consumed = streamed.float() * 2
    torch.cuda.synchronize()
    assert torch.equal(streamed.view(torch.int16), out.view(torch.int16))
    assert torch.equal(consumed, out.float() * 2)

    # Inputs on a GPU other than the current one: the launch runs there.
    if torch.cuda.device_count() > 1:
        here = torch.cuda.current_device()
        there = (here + 1) % torch.cuda.device_count()
        moved = {key: value.to(f"cuda:{there}") for key, value in case.items()}
        y, keys = launcher_keys(moved)
        # The launcher is that GPU's: its key holds the device the launch
        # runs on, so a launch from the current device fails here.
        assert keys == [(torch.device("cuda", there), 384, 256, 2, 4)], keys
        torch.cuda.synchronize(there)
        assert y.device == torch.device("cuda", there)
        assert torch.cuda.current_device() == here
        assert torch.equal(y.cpu().view(torch.int16), out.cpu().view(torch.int16))

    # Zero rows return an empty output without a launch.
    empty = make_a8w8_swiglu_case(1, 512, 256, seed=7)
    out0 = flydsl_8wave_gemm_a8_swiglu(
        empty["xq"][:0],
        empty["wq_shuffled"],
        empty["x_scale"][:0],
        empty["w_scale"],
    )
    assert out0.shape == (0, 256) and out0.dtype == dtypes.bf16

    # Buffer sizes: each buffer the kernel addresses must hold fewer than
    # 2**31 bytes; C is M * N/2 bf16, M * N bytes. At N = 18432 and K = 256,
    # M = 116508 is the largest M: it runs, and its first and last rows are
    # checked. Its output is the head of a NaN-filled buffer one M tile
    # longer, whose tail the last tile's rows past M must leave alone. One
    # more row is rejected.
    m_max = (2**31 - 1) // 18432
    big = make_a8w8_swiglu_case(m_max + 1, 18432, 256, seed=13)
    size = m_max * 9216
    buffer = torch.full(
        (size + 256 * 9216,), float("nan"), dtype=dtypes.bf16, device="cuda"
    )
    out = flydsl_8wave_gemm_a8_swiglu(
        big["xq"][:m_max],
        big["wq_shuffled"],
        big["x_scale"][:m_max],
        big["w_scale"],
        out=buffer[:size].view(m_max, 9216),
    )
    assert buffer[size:].isnan().all(), "rows past M written"
    rows = torch.cat([torch.arange(64), torch.arange(m_max - 192, m_max)]).cuda()
    ref = a8w8_swiglu_reference(
        {
            "xq": big["xq"][rows],
            "x_scale": big["x_scale"][rows],
            "wq": big["wq"],
            "w_scale": big["w_scale"],
        }
    )
    check_swiglu_bound(
        out[rows], ref["y"], swiglu_fused_bound(ref), f"M={m_max} [first, last rows]"
    )
    del out, buffer
    _expect_value_error(
        "C would hold",
        flydsl_8wave_gemm_a8_swiglu,
        big["xq"],
        big["wq_shuffled"],
        big["x_scale"],
        big["w_scale"],
    )
    del big
    torch.cuda.empty_cache()
    # A (M * K bytes), B (N * K) and C (M * N) each at its limit, on the host.
    for buffer, m_, n_, k_ in (
        ("A", (2**31 - 1) // 256, 32, 256),
        ("B", 1, (2**31 - 1) // 256 // 2 * 2, 256),
        ("C", m_max, 18432, 256),
    ):
        check_buffer_sizes(m_, n_, k_)
        larger = (m_ + 1, n_, k_) if buffer != "B" else (m_, n_ + 2, k_)
        _expect_value_error(f"{buffer} would hold", check_buffer_sizes, *larger)

    # Contract: each unsupported input raises ValueError before a launch, one
    # row per clause of the wrapper's checks.
    small = make_a8w8_swiglu_case(16, 512, 256, seed=9)
    bad_k = make_a8w8_swiglu_case(16, 512, 128, seed=9)
    ok = xq, wq, xs, ws = operands_of(small)
    bf16, fp8 = dtypes.bf16, dtypes.fp8
    on_gpu = {"dtype": bf16, "device": "cuda"}
    xq_k320 = torch.zeros((16, 320), dtype=fp8, device="cuda")
    wq_k320 = torch.zeros((512, 320), dtype=fp8, device="cuda")
    rows = (  # message, (XQ, WQ, x_scale, w_scale), keywords
        ("A/B must be 2-D", (xq.view(1, 16, 256), wq, xs, ws), {}),
        ("A/B must be 2-D", (xq, wq.view(1, 512, 256), xs, ws), {}),
        ("A/B must be float8_e4m3fn", (xq.to(bf16), wq, xs, ws), {}),
        ("A/B must be float8_e4m3fn", (xq, wq.to(bf16), xs, ws), {}),
        ("XQ must be on a GPU", (xq.cpu(), wq, xs, ws), {}),
        ("WQ is on cpu", (xq, wq.cpu(), xs, ws), {}),
        ("x_scale is on cpu", (xq, wq, xs.cpu(), ws), {}),
        ("w_scale is on cpu", (xq, wq, xs, ws.cpu()), {}),
        ("out is on cpu", ok, {"out": torch.empty(16, 256, dtype=bf16)}),
        ("K mismatch", (xq, bad_k["wq_shuffled"], xs, ws), {}),
        ("N must be even", (xq, wq[:511], xs, ws), {}),
        ("N/2=0 must be a positive multiple of 16", (xq, wq[:0], xs, ws), {}),
        ("N/2=40 must be a positive multiple of 16", (xq, wq[:80], xs, ws), {}),
        ("block_m must be one of", ok, {"block_m": 384}),
        ("block_n must be 256", ok, {"block_n": 512}),
        ("K must be a multiple of 128", (xq_k320, wq_k320, xs, ws), {}),
        ("K must be >= 256", operands_of(bad_k), {}),
        ("waves_per_eu must be >=1", ok, {"waves_per_eu": 0}),
        ("x_scale must have 16 elements", (xq, wq, xs[:8], ws), {}),
        ("w_scale must have 512 elements", (xq, wq, xs, ws[:256]), {}),
        ("got (16, 255) torch.bfloat16", ok, {"out": torch.empty(16, 255, **on_gpu)}),
        (
            "got (16, 256) torch.float32",
            ok,
            {"out": torch.empty(16, 256, device="cuda")},
        ),
        ("not contiguous", ok, {"out": torch.empty(256, 16, **on_gpu).t()}),
    )
    for message, operands, kwargs in rows:
        _expect_value_error(message, flydsl_8wave_gemm_a8_swiglu, *operands, **kwargs)
    with mock.patch(
        "aiter.ops.flydsl.gemm_a8w8_8wave_swiglu.get_gfx_runtime",
        return_value="gfx942",
    ):
        _expect_value_error("requires gfx950, got gfx942", run, small)
    aiter.logger.info(
        "FP8 8-wave SwiGLU correctness: passed %d shapes, %d configs, a zero "
        "row, a NaN-filled output, repeat, graph, side stream, %s, buffer-size "
        "limits, zero rows and %d contract rejections",
        len(shapes),
        len(configs),
        "another GPU" if torch.cuda.device_count() > 1 else "no second GPU",
        len(rows) + 2,
    )


def _swiglu_silu_probes():
    """Two elementwise kernels on the SwiGLU epilogue's own functions:

    - quotients(G, QF, QE, n): QF = silu_mul_fast(g, 1) and
      QE = silu_mul_exact(g, 1);
    - pairs(G, U, P, E, X, lanes): lane i takes values 2i and 2i + 1.
      P = swiglu_bf16_pair's bits, E = silu_mul_exact rounded to bf16 (packed
      the same way), X = 1 where its wave took silu_mul_exact.
    """
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr.typing import Vector as Vec

    from aiter.ops.flydsl.kernels import gemm_a8w8_8wave_swiglu as kern
    from aiter.ops.flydsl.kernels.kernels_common import ceildiv

    block = 256

    class Flat:
        def __init__(self, t, n, dtype):
            buf = fx.rocdl.make_buffer_tensor(
                t, max_size=False, num_records_bytes=n * 4
            )
            self.div = fx.logical_divide(buf, fx.make_layout(1, 1))
            self.atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), dtype)
            self.reg = fx.make_rmem_tensor(fx.make_layout(1, 1), dtype)
            self.dtype = dtype

        def __getitem__(self, i):
            fx.copy(self.atom, fx.slice(self.div, (None, fx.Int32(i))), self.reg)
            return Vec(fx.memref_load_vec(self.reg))[0]

        def __setitem__(self, i, value):
            fx.memref_store_vec(fx.full(1, value, self.dtype), self.reg)
            fx.copy(self.atom, self.reg, fx.slice(self.div, (None, fx.Int32(i))))

    @flyc.kernel(name="swiglu_silu_quotients", known_block_size=[block, 1, 1])
    def quotients_kernel(G: fx.Tensor, QF: fx.Tensor, QE: fx.Tensor, n: fx.Int32):
        i = fx.block_idx.x * block + fx.thread_idx.x
        g = Flat(G, n, fx.Float32)[i]
        Flat(QF, n, fx.Float32)[i] = kern.silu_mul_fast(g, fx.Float32(1.0))
        Flat(QE, n, fx.Float32)[i] = kern.silu_mul_exact(g, fx.Float32(1.0))

    @flyc.kernel(name="swiglu_silu_pairs", known_block_size=[block, 1, 1])
    def pairs_kernel(
        G: fx.Tensor,
        U: fx.Tensor,
        P: fx.Tensor,
        E: fx.Tensor,
        X: fx.Tensor,
        lanes: fx.Int32,
    ):
        i = fx.block_idx.x * block + fx.thread_idx.x
        g, u = Flat(G, 2 * lanes, fx.Float32), Flat(U, 2 * lanes, fx.Float32)
        g0, u0, g1, u1 = g[2 * i], u[2 * i], g[2 * i + 1], u[2 * i + 1]
        bits, took_exact = kern.swiglu_bf16_pair(g0, u0, g1, u1)
        Flat(P, lanes, fx.Int32)[i] = bits
        Flat(E, lanes, fx.Int32)[i] = kern.pack_bf16_pair(
            kern.silu_mul_exact(g0, u0), kern.silu_mul_exact(g1, u1)
        )
        Flat(X, lanes, fx.Int32)[i] = took_exact.select(fx.Int32(1), fx.Int32(0))

    @flyc.jit
    def quotients(
        G: fx.Tensor, QF: fx.Tensor, QE: fx.Tensor, n: fx.Int32, stream: fx.Stream
    ):
        quotients_kernel(G, QF, QE, n).launch(
            grid=(ceildiv(n, block), 1, 1), block=(block, 1, 1), stream=stream
        )

    @flyc.jit
    def pairs(
        G: fx.Tensor,
        U: fx.Tensor,
        P: fx.Tensor,
        E: fx.Tensor,
        X: fx.Tensor,
        lanes: fx.Int32,
        stream: fx.Stream,
    ):
        pairs_kernel(G, U, P, E, X, lanes).launch(
            grid=(ceildiv(lanes, block), 1, 1), block=(block, 1, 1), stream=stream
        )

    return quotients, pairs


@torch.no_grad()
def run_fp8_8wave_swiglu_silu_checks():
    """The SwiGLU epilogue's SiLU against its exact line: the bound of
    kernels/gemm_a8w8_8wave_swiglu.py at every fp32 g above SILU_G_FLUSH, and
    swiglu_bf16_pair bit for bit against silu_mul_exact rounded to bf16."""
    if get_gfx() != "gfx950":
        aiter.logger.info("FP8 8-wave SwiGLU SiLU checks: skipped, requires gfx950")
        return
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels import gemm_a8w8_8wave_swiglu as kern
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    quotients, pairs = _swiglu_silu_probes()
    stream = fx.Stream(torch.cuda.current_stream())

    # Every fp32 g above SILU_G_FLUSH, as bit patterns: +0 to +inf, then -0 up
    # to SILU_G_FLUSH. Where the two quotients differ, the fast one must be
    # normal and finite.
    #
    # Their gap must stay within the bound less what each line's multiply by u
    # adds. Each multiply adds one rounding, 2^-24 of a normal value. So:
    #   (rho + (1 + rho) 2^-24 (1 + 2^-8) + 2^-24) / (1 - 2^-24) <= b(g).
    #
    # Here b(g) is as the kernel's fp32 fma computes it:
    #   (A + B max(-g, 0)) (1 - 2^-24).
    flush_bits = torch.tensor([kern.SILU_G_FLUSH]).view(torch.int32).item()
    eps = 2.0**-24
    bound_a = torch.tensor(kern.SILU_BOUND_A, dtype=torch.float32).item()
    bound_b = torch.tensor(kern.SILU_BOUND_B, dtype=torch.float32).item()
    values, worst = 0, 0.0
    chunk = 1 << 26
    for lo, hi in ((0, 0x7F800001), (1 << 31, flush_bits + (1 << 32))):
        for start in range(lo, hi, chunk):
            bits = torch.arange(start, min(start + chunk, hi), device="cuda")
            g = torch.where(bits >= 1 << 31, bits - (1 << 32), bits)
            g = g.to(torch.int32).view(torch.float32)
            qf, qe = torch.empty_like(g), torch.empty_like(g)
            _run_compiled(quotients, g, qf, qe, g.numel(), stream)
            same = qf.view(torch.int32) == qe.view(torch.int32)
            fd, ed = qf.double(), qe.double()
            normal = torch.isfinite(fd) & (fd.abs() >= 2.0**-126)
            rho = (ed - fd).abs() / fd.abs().clamp(min=2.0**-126)
            need = (rho + (1 + rho) * eps * (1 + 2.0**-8) + eps) / (1 - eps)
            bound = (bound_a + bound_b * (-g.double()).clamp(min=0)) * (1 - eps)
            ratio = torch.where(same, 0.0, torch.where(normal, need / bound, 1e300))
            bad = ~(ratio <= 1)  # a NaN gap fails too
            assert not bad.any(), (
                f"SiLU bound fails at g = {g[bad][:4].tolist()}: fast "
                f"{qf[bad][:4].tolist()}, exact {qe[bad][:4].tolist()}"
            )
            values += g.numel()
            worst = max(worst, ratio.max().item())

    # swiglu_bf16_pair on sets that reach each of its flags: values near bf16
    # rounding midpoints, normal and subnormal, the flush band, subnormal g and
    # y, overflowing y, special values and signed zeros. Each set holds 2^20
    # values.
    n = 1 << 20
    gen = torch.Generator(device="cuda").manual_seed(1221)

    def randn():
        return torch.randn(n, device="cuda", generator=gen)

    def uniform(lo, hi):
        return lo + (hi - lo) * torch.rand(n, device="cuda", generator=gen)

    sign = torch.where(uniform(0, 1) < 0.5, -1.0, 1.0)
    g_mid = randn() * 4
    # u puts y = silu(g) u within a few fp32 ulps of a bf16 rounding midpoint
    y_bf16 = (randn() * 8).to(dtypes.bf16).double()
    ulp = (y_bf16.abs().clamp(min=2.0**-120) * 2.0**-7).log2().floor().exp2()
    midpoint = y_bf16 + y_bf16.sign() * ulp / 2
    u_mid = (midpoint / F.silu(g_mid.double())).float().nan_to_num(1.0, 1.0, 1.0)
    # Subnormal y: each line's multiply by u rounds y to 2^-149 steps. u puts
    # the two lines' products (their quotients times u) on either side of the
    # point halfway between the two steps next to a bf16 midpoint
    # (k + 1/2) 2^-133, k < 2.
    #
    # Where the quotients differ, the two y can then round to the two steps,
    # and their bf16 can differ. With g in [-16, -8], u stays normal and b(g) y
    # below half a step: the bracket's ends round to y, and only the subnormal
    # flag sends these values to the exact line.
    g_sub = uniform(-16, -8)
    qf, qe = torch.empty_like(g_sub), torch.empty_like(g_sub)
    _run_compiled(quotients, g_sub, qf, qe, n, stream)
    k = torch.randint(0, 2, (n,), device="cuda", generator=gen)
    side = torch.where(uniform(0, 1) < 0.5, -1.0, 1.0).double()
    point = sign.double() * ((k + 0.5) * 2.0**-133 + side * 2.0**-150)
    u_sub = (point * 2 / (qf.double() + qe.double())).float()
    u_sub = u_sub.nan_to_num(1.0, 1.0, 1.0)
    special = torch.tensor(
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            2.0**-126,
            -(2.0**-126),
            2.0**-149,
            -(2.0**-149),
            3.4028234663852886e38,
            -3.4028234663852886e38,
            float("inf"),
            float("-inf"),
            float("nan"),
            -87.0,
            -86.99999,
            -87.00001,
            88.7,
            -88.7,
            17.33,
            1e-30,
            -1e-30,
            448.0,
            -448.0,
            100.0,
        ],
        device="cuda",
    )
    pick = torch.randint(0, len(special), (2, n), device="cuda", generator=gen)
    zero = torch.zeros(n, device="cuda")
    z = uniform(0, 1)
    sets = {
        "gauss": (randn() * 3, randn() * 3),
        "midpoints": (g_mid, u_mid),
        "flush band": (uniform(-100, -80), randn() * 1e3),
        "subnormal g": (sign * 2.0 ** uniform(-149, -100), randn()),
        "subnormal y": (randn(), sign * 2.0 ** uniform(-149, -110)),
        "subnormal midpoints": (g_sub, u_sub),
        "large u": (randn() * 4, sign * 2.0 ** uniform(100, 127)),
        "specials": (special[pick[0]], special[pick[1]]),
        "signed zeros": (
            torch.where(z < 0.3, zero, torch.where(z > 0.85, -zero, randn())),
            torch.where((z > 0.2) & (z < 0.5), -zero, randn()),
        ),
    }
    took = {}
    for name, (g, u) in sets.items():
        g, u = g.float().contiguous(), u.float().contiguous()
        out = torch.full((n // 2,), -1, dtype=torch.int32, device="cuda")
        exact = torch.full((n // 2,), -2, dtype=torch.int32, device="cuda")
        took_exact = torch.full((n // 2,), -1, dtype=torch.int32, device="cuda")
        _run_compiled(pairs, g, u, out, exact, took_exact, n // 2, stream)
        differ = out != exact
        assert not differ.any(), (
            f"{name}: {int(differ.sum())} bf16 pairs differ from the exact line, "
            f"first at g = {g.view(-1, 2)[differ][0].tolist()}, "
            f"u = {u.view(-1, 2)[differ][0].tolist()}"
        )
        assert took_exact.ge(0).all(), f"{name}: a lane left its flag unwritten"
        took[name] = took_exact.float().mean().item()
    # Both branches ran: the gauss set compares the fast path's own bits.
    assert 0 < took["gauss"] < 1, took
    aiter.logger.info(
        "FP8 8-wave SwiGLU SiLU checks: passed the bound at %d fp32 g (largest "
        "gap %.3f of the bound) and %d bf16 pairs bit for bit; share of pairs "
        "on the exact line: %s",
        values,
        worst,
        len(sets) * n // 2,
        ", ".join(f"{name} {share:.3f}" for name, share in took.items()),
    )


def _iter_flydsl_csv_cases(compare_hipblaslt=False):
    """Yield (test_gemm kwargs, bench metadata) for flydsl tuned CSV rows."""
    gfx, cu = get_gfx(), get_cu_num()
    merged_csv = AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE_FILE
    df = pd.read_csv(merged_csv)
    rows = df[(df["gfx"] == gfx) & (df["cu_num"] == cu) & (df["libtype"] == "flydsl")]
    aiter.logger.info(
        "%d flydsl rows for %s cu=%d from %s",
        len(rows),
        gfx,
        cu,
        os.path.basename(merged_csv),
    )
    profiled_kernels = set()
    for _, row in rows.iterrows():
        q_dtype = dtypes.fp8 if "float8" in str(row["q_dtype_w"]) else dtypes.i8
        kernel = (str(row["kernelName"]), str(row["q_dtype_w"]))
        bpreshuffle_iters = TEST_NUM_ITERS
        if TEST_NUM_ITERS == 1 and kernel not in profiled_kernels:
            # Preserve a latency sample for every configuration while checking
            # all remaining shapes once, without profiler/rotating-buffer work.
            bpreshuffle_iters = 10
            profiled_kernels.add(kernel)
        yield (
            {
                "dtype": dtypes.bf16,
                "m": int(row["M"]),
                "n": int(row["N"]),
                "k": int(row["K"]),
                "quantDtype": q_dtype,
                "quant_mode": "per-token",
                "pad_a": 128,
                "skip_ck": True,
                # This sweep validates FlyDSL dispatch for every tuned shape.
                # The legacy sweep and test_hipb_mm.py cover ordinary hipb_mm.
                "test_hipb": compare_hipblaslt,
                "bpreshuffle_iters": bpreshuffle_iters,
            },
            {
                "source": "flydsl_csv",
                "libtype": str(row.get("libtype", "")),
                "kernelName1": str(row.get("kernelName", "")),
            },
        )


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    formatter_class=argparse.RawTextHelpFormatter,
    description="config input of test",
)
parser.add_argument(
    "-d",
    "--dtype",
    type=dtypes.str2Dtype,
    choices=[dtypes.d_dtypes["bf16"], dtypes.d_dtypes["fp16"]],
    nargs="*",
    default=[dtypes.d_dtypes["bf16"], dtypes.d_dtypes["fp16"]],
    help="""Data type.
    e.g.: -d bf16""",
)
parser.add_argument(
    "-q",
    "--quantDtype",
    type=dtypes.str2Dtype,
    choices=[dtypes.d_dtypes["i8"], dtypes.d_dtypes["fp8"]],
    nargs="*",
    default=[dtypes.d_dtypes["i8"], dtypes.d_dtypes["fp8"]],
    help="""Data type of quantization.
    e.g.: -q fp8""",
)
parser.add_argument(
    "--quant-mode",
    choices=["per-token", "per-tensor", "mxfp8-unswizzled", "mxfp8-swizzled"],
    nargs="+",
    default=["per-token"],
    help="""Quantization mode.
    Default: per-token. Other modes have focused coverage in test_hipb_mm.py.
    per-token/per-tensor use FP32 scales; MXFP8 uses one E8M0 scale per 32 elements.
    e.g.: --quant-mode mxfp8-unswizzled mxfp8-swizzled""",
)
parser.add_argument(
    "--pad_a",
    type=int,
    default=128,
    help="Pad A on K dimension, stride_a = K + pad_a.",
)
parser.add_argument(
    "-mnk",
    type=dtypes.str2tuple,
    nargs="*",
    default=[
        # qkv_proj
        (1, 1280, 8192),
        (32, 1280, 8192),
        (64, 1280, 8192),
        (128, 1280, 8192),
        (192, 1280, 8192),
        (256, 1280, 8192),
        (320, 1280, 8192),
        (512, 1280, 8192),
        (1024, 1280, 8192),
        (2048, 1280, 8192),
        (4096, 1280, 8192),
        (8192, 1280, 8192),
        (16384, 1280, 8192),
        # attn_out
        (1, 8192, 1024),
        (32, 8192, 1024),
        (64, 8192, 1024),
        (128, 8192, 1024),
        (192, 8192, 1024),
        (256, 8192, 1024),
        (320, 8192, 1024),
        (512, 8192, 1024),
        (1024, 8192, 1024),
        (2048, 8192, 1024),
        (4096, 8192, 1024),
        (8192, 8192, 1024),
        (16384, 8192, 1024),
        # hipmm gelu_bias
        (32, 3072, 768),
        (4096, 3072, 768),
        (8192, 3072, 768),
        # hipmm preshuffle
        (16, 7424, 8192),
        (32, 7424, 8192),
        (48, 7424, 8192),
        (64, 7424, 8192),
        (4096, 7424, 8192),
        (5120, 7424, 8192),
        (8192, 7424, 8192),
    ],
    help="""Shape of mnk.
    e.g. -mnk 1280,8192,1024""",
)

parser.add_argument(
    "--csv",
    type=str,
    default=None,
    help="""CSV file containing M, N, K columns (one shape per row).
    e.g.: --csv shapes.csv""",
)
parser.add_argument(
    "--bpreshuffle-csv",
    type=str,
    default=None,
    dest="bpreshuffle_csv",
    help="""CSV file for bpreshuffle-path shapes (skips gemm_a8w8_CK, runs ASM directly).
    e.g.: --bpreshuffle-csv op_tests/configs/gemm_codegen_gfx_filter_bpreshuffle.csv""",
)
parser.add_argument(
    "-o",
    "--output",
    type=str,
    default=None,
    help="""Directory to save results CSV.
    e.g.: -o results/""",
)
parser.add_argument(
    "--suffix",
    type=str,
    default="results",
    help="""Suffix for output CSV filename.
    e.g.: --suffix branch""",
)
parser.add_argument(
    "--no-flydsl-csv",
    action="store_true",
    help="Skip validating flydsl shapes from tuned bpreshuffle CSVs.",
)
parser.add_argument(
    "--compare-hipblaslt",
    action="store_true",
    help="Also run hipBLASLt comparisons for every FlyDSL CSV shape (legacy comparisons always run).",
)
parser.add_argument(
    "--no-legacy",
    action="store_true",
    help="Skip the original hardcoded shape sweep and skinny tests.",
)
parser.add_argument(
    "--swiglu-mnk",
    type=dtypes.str2tuple,
    nargs="*",
    default=[
        # gate-up projection of a SwiGLU feed-forward with hidden size 3072 and
        # inner size 9216 (n = 2 * 9216): 4116 and 4096 tokens per GPU
        (4116, 18432, 3072),
        (4096, 18432, 3072),
        (80, 18432, 3072),
        (1024, 8192, 2048),
        (2048, 28672, 4096),
    ],
    help="""(m, n, k) of the FP8 gate-up GEMM with a SwiGLU epilogue on gfx950,
    n the gate-up width (two halves).
    e.g. --swiglu-mnk 4116,18432,3072""",
)


args = parser.parse_args()

run_int8_4wave_ci_correctness()
run_int8_4wave_dispatch_checks()
run_fp8_8wave_swiglu_correctness()
run_fp8_8wave_swiglu_silu_checks()
if get_gfx() == "gfx950":
    df_swiglu = pd.DataFrame(
        [test_gemm_a8w8_8wave_swiglu(m, n, k) for m, n, k in args.swiglu_mnk]
    )
    aiter.logger.info(
        "gemm_a8w8 8-wave SwiGLU summary (markdown):\n%s",
        df_swiglu.to_markdown(index=False),
    )

if not args.no_flydsl_csv:
    bench_csv = os.environ.get("AITER_TUNED_OP_BENCH_CSV", "tuned_op_bench.csv")
    bench_rows = []
    for kwargs, extras in _iter_flydsl_csv_cases(args.compare_hipblaslt):
        ret = test_gemm(**kwargs)
        # Execution controls must not change the historical benchmark join key.
        ret.pop("test_hipb", None)
        ret.pop("bpreshuffle_iters", None)
        ret.update(extras)
        bench_rows.append(ret)
    written = append_tuned_op_bench_rows(bench_csv, bench_rows, op_name="gemm_a8w8")
    if written:
        aiter.logger.info(
            "gemm_a8w8: appended %d tuned op bench row(s) to %s",
            written,
            bench_csv,
        )

if not args.no_legacy:
    if args.csv is not None:
        if not os.path.exists(args.csv):
            raise FileNotFoundError(f"CSV file not found: {args.csv}")
        shapes_df = pd.read_csv(args.csv)
        print(f"Loaded {len(shapes_df)} shapes from {args.csv}", flush=True)
        args.mnk = list(
            zip(
                shapes_df["M"].tolist(),
                shapes_df["N"].tolist(),
                shapes_df["K"].tolist(),
            )
        )

    df = test_normal_gemm_a8w8(
        args.dtype, args.quantDtype, args.mnk, args.pad_a, quant_modes=args.quant_mode
    )
    if get_gfx() != "gfx1250":
        test_skinny_gemm_a8w8_pertoken_quant()

    if args.output and df is not None:
        os.makedirs(args.output, exist_ok=True)
        if args.csv:
            csv_filename = os.path.basename(args.csv).replace(
                ".csv", f"_{args.suffix}.csv"
            )
        else:
            csv_filename = f"gemm_a8w8_{args.suffix}.csv"
        out_path = os.path.join(args.output, csv_filename)
        df.to_csv(out_path, index=False)
        print(f"Saved legacy results to: {out_path}")

    if args.bpreshuffle_csv is not None:
        if not os.path.exists(args.bpreshuffle_csv):
            raise FileNotFoundError(
                f"bpreshuffle CSV not found: {args.bpreshuffle_csv}"
            )
        bpre_df = pd.read_csv(args.bpreshuffle_csv)
        print(
            f"Loaded {len(bpre_df)} bpreshuffle shapes from {args.bpreshuffle_csv}",
            flush=True,
        )
        bpre_mnk = list(
            zip(
                bpre_df["M"].tolist(),
                bpre_df["N"].tolist(),
                bpre_df["K"].tolist(),
            )
        )
        df_bpre = test_normal_gemm_a8w8(
            args.dtype,
            args.quantDtype,
            bpre_mnk,
            args.pad_a,
            skip_ck=True,
            quant_modes=args.quant_mode,
        )
        if args.output and df_bpre is not None:
            bpre_filename = os.path.basename(args.bpreshuffle_csv).replace(
                ".csv", f"_{args.suffix}.csv"
            )
            bpre_out = os.path.join(args.output, bpre_filename)
            df_bpre.to_csv(bpre_out, index=False)
            print(f"Saved bpreshuffle results to: {bpre_out}")
