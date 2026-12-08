# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import itertools
import os
import random
from functools import lru_cache

import pandas as pd
import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes, hipb_create_extension, hipb_mm
from aiter.jit.core import AITER_ASM_DIR, AITER_CONFIGS
from aiter.jit.utils.chip_info import get_cu_num
from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
from aiter.ops.gemm_op_a16w16 import _SEMA_SHAPE, get_semaphore_workspace
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import benchmark, checkAllclose, perftest, run_perftest
from aiter.tuned_gemm import (
    get_GEMM_A16W16_config,
    hipb_gemm,
    skinny_gemm,
    tgemm,
    triton_gemm,
)

# TEST_NUM_ITERS = 10
TEST_NUM_ITERS = 100


@perftest(num_iters=TEST_NUM_ITERS)
def run_torch(x, weight, bias=None, otype=None, scaleA=None, scaleB=None):
    if x.dtype == dtypes.fp8:
        if scaleA is None:
            scaleA = torch.ones(1, dtype=dtypes.fp32, device=x.device)
        if scaleB is None:
            scaleB = torch.ones(1, dtype=dtypes.fp32, device=x.device)

        try:
            out = torch._scaled_mm(
                x,
                weight.t(),
                out_dtype=otype,
                scale_a=scaleA,
                scale_b=scaleB,
                bias=bias,
            )
        except RuntimeError:
            out = F.linear(x.to(dtypes.fp32), weight.to(dtypes.fp32)) * scaleA * scaleB
            out = (out.to(otype) + bias) if bias is not None else out.to(otype)
        return out
    if scaleA is not None:
        x = x * scaleA
    if scaleB is not None:
        weight = weight * scaleB
    return F.linear(x, weight, bias).to(otype)


@perftest(num_iters=TEST_NUM_ITERS)
def run_gemm_b(x, weight, bias=None, otype=None, scaleA=None, scaleB=None):
    return tgemm.mm(x, weight, bias, otype, scaleA, scaleB)


@perftest(num_iters=TEST_NUM_ITERS)
def run_bf16gemm_asm(
    x, weight, out_asm, bias=None, splitK=None, kernelName=None, bpreshuffle=False
):
    return aiter.gemm_a16w16_asm(
        x, weight, out_asm, bias, splitK, kernelName, bpreshuffle
    )


@perftest(num_iters=TEST_NUM_ITERS)
def aiter_hip_bpreshuffle(inp, weights, scaleA, scaleB, dtype):
    if scaleB is not None:
        scaleB = scaleB.t()
    return hipb_mm(
        inp,
        weights.t(),
        solution_index=-1,
        bias=None,
        out_dtype=dtype,
        scaleA=scaleA,
        scaleB=scaleB,
        scaleOut=None,
        bpreshuffle=True,
    )


@perftest(num_iters=TEST_NUM_ITERS)
def run_gemm_triton(x, weight, bias=None, otype=None, scaleA=None, scaleB=None):
    return triton_gemm(x, weight, 0, bias=bias, otype=otype)


@lru_cache(maxsize=1)
def init_hipblas():
    hipb_create_extension()


@benchmark()
def test_gemm(dtype, m, n, k, bias=False, otype=None, scaleA=None, scaleB=None):
    ret = {}
    dim = (m, n, k)
    x = torch.randn(m, k, dtype=otype, device="cuda").to(dtype)
    weight = torch.randn(n, k, dtype=otype, device="cuda").to(dtype)
    if otype is None:
        otype = dtype
    if bias:
        bias = torch.rand(n, dtype=dtype, device="cuda")
    else:
        bias = None
    if scaleA is not None:
        scaleA = torch.tensor(scaleA, dtype=dtypes.fp32, device="cuda")
    if scaleB is not None:
        scaleB = torch.tensor(scaleB, dtype=dtypes.fp32, device="cuda")
    a, avg_a = run_torch(x, weight, bias, otype, scaleA, scaleB)
    b, avg_b = run_gemm_b(x, weight, bias, otype, scaleA, scaleB)
    assert (
        a.dtype == b.dtype
    ), f"Expected a.dtype == b.dtype, but a={a.dtype}, b={b.dtype}, input dtype={dtype}"
    if otype is not None:
        assert (
            a.dtype == otype
        ), f"a={a.dtype}, expected output dtype={otype}, input dtype={dtype}"
        assert (
            b.dtype == otype
        ), f"b={b.dtype}, expected output dtype={otype}, input dtype={dtype}"

    msg_b = f"[perf] dim: {dim!s:<20} dtype: {dtype}, torch avg: {avg_a:<8.2f} us, B avg: {avg_b:<8.2f} us,B uplift: {avg_a/avg_b-1:<5.1%}, "
    err_tgemm = checkAllclose(a, b, msg=msg_b, catastrophic_check=True)
    ret["torch us"] = avg_a
    ret["tgemm us"] = avg_b
    ret["tgemm err"] = err_tgemm

    if (
        n % 16 == 0
        and k % 32 == 0
        and dtype == otype
        and otype == dtypes.bf16
        and get_gfx() == "gfx942"
    ):
        init_hipblas()
        weight_bpreshuffle = shuffle_weight(weight, layout=(16, 16), use_int4=False)
        c, avg_c = aiter_hip_bpreshuffle(x, weight_bpreshuffle, None, None, otype)
        if bias is not None:
            c = c + bias
    else:
        c = None
        avg_c = None
    if c is not None and avg_c is not None:
        assert (
            c.dtype == otype
        ), f"c={c.dtype}, expected output dtype={otype}, input dtype={dtype}"
        msg_c = f"[perf] dim: {dim!s:<20} dtype: {dtype}, torch avg: {avg_a:<8.2f} us, C avg: {avg_c:<8.2f} us, C uplift: {avg_a/avg_c-1:<5.1%}, "
        err_hipb = (
            checkAllclose(a, c, msg=msg_c, catastrophic_check=True)
            if c is not None
            else None
        )
        ret["hipb us"] = avg_c
        ret["hipb err"] = err_hipb

    #### asm a16w16 gemm -- huan
    ### run bf16gemm_f32 asm
    if (
        dtype == dtypes.bf16
        and (otype == dtypes.fp32 or otype == dtypes.bf16)
        and k % 64 == 0
        and n % 64 == 0
    ):
        out_asm = torch.empty(m, n, dtype=otype, device=x.device)
        ### b preshuffle
        wshuffle = shuffle_weight(weight, layout=(16, 16))
        d, avg_d = run_bf16gemm_asm(
            x, wshuffle, out_asm, bias, bpreshuffle=wshuffle.is_shuffled
        )
        msg = f"[perf] dim: {dim!s:<20} dtype: {dtype}, B avg: {avg_b:<8.2f} us, asm-bpreshuffle avg: {avg_d:<8.2f} us, uplift: {avg_b/avg_d-1:<5.1%}"
        err_asm = checkAllclose(a, d, msg=msg, catastrophic_check=True)
        ### no shuffle
        e, avg_e = run_bf16gemm_asm(x, weight, out_asm, bias)
        msg = f"[perf] dim: {dim!s:<20} dtype: {dtype}, B avg: {avg_b:<8.2f} us, asm-noshuffle avg: {avg_e:<8.2f} us, uplift: {avg_b/avg_e-1:<5.1%}"
        err_asm_noshuffle = checkAllclose(a, e, msg=msg, catastrophic_check=True)
        ret["asm-bpshuff us"] = avg_d
        ret["asm-bpshuff err"] = err_asm
        ret["asm-nshuff us"] = avg_e
        ret["asm-nshuff err"] = err_asm_noshuffle

    a, us = run_gemm_triton(x, weight, bias, otype, scaleA, scaleB)
    checkAllclose(b, a, catastrophic_check=True)
    ret["triton us"] = us

    return ret


# Dense projections of Muse Spark Open 816B (TP4): fused QKV+gate, pooler and
# unpooler, as (N, K).
FP8_ROWWISE_NK = [(4608, 8192), (4096, 8192), (8192, 4096)]
FP8_ROWWISE_M = [1, 8, 80, 160, 168, 700, 1024, 2774]
# M at which the other scale layouts and per-tensor scales also run.
FP8_SCALE_LAYOUT_M = (1, 80, 700)
FP8_SCALE_LAYOUTS = ["[N, 1]", "[N]", "[1, N]", "per-tensor"]
# The default run's fp8 cases: every scale layout on a small shape, which the
# default table leaves on the Torch fallback. GPUs with fp8 GEMMs only.
FP8_SCALES_MNK = [(1, 1024, 512), (80, 1024, 512)]
FP8_SCALES_GFX = ("gfx942", "gfx950")


def fp8_rowwise_inputs(m, n, k):
    """fp8 operands and their per-token / per-channel scales.

    Every third activation row is 1e-3 of the others and every third from the
    third is zero, and every fifth weight channel is 1e-3 of the others, so a
    wrong low-magnitude or zero row cannot hide behind the large ones.
    """
    torch.manual_seed(0)
    x = torch.randn(m, k, dtype=dtypes.bf16, device="cuda")
    x[1::3] *= 1e-3
    x[2::3] = 0
    w = torch.randn(n, k, dtype=dtypes.bf16, device="cuda")
    w[1::5] *= 1e-3
    xq, xs = aiter.pertoken_quant(x, quant_dtype=dtypes.fp8)  # xs: [m, 1]
    wq, ws = aiter.pertoken_quant(w, quant_dtype=dtypes.fp8)  # ws: [n, 1]
    return xq, xs, wq, ws


def fp8_rowwise_reference(xq, xs, wq, ws):
    """The dequantized FP32 product and its tolerance per element.

    The fp8 operands are exact in FP32, so a correct result differs from this
    one only by the BF16 rounding of the output (unit roundoff 2^-8 of |ref|)
    and the order of the two FP32 sums (2 sqrt(K) 2^-24 of the sum of |terms|
    each). A zero row gets a zero tolerance, a low-magnitude row one of its own
    magnitude.
    """
    x = xq.float() * xs.float().reshape(-1, 1)
    w = wq.float() * ws.float().reshape(-1, 1)
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        ref = x @ w.t()
        terms = x.abs() @ w.abs().t()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    tol = 2**-8 * ref.abs() + 4 * xq.shape[1] ** 0.5 * 2**-24 * terms
    return ref, tol


def fp8_rowwise_err(out, ref, tol, msg):
    """Fraction of elements outside the tolerance; NaN and Inf are outside."""
    bad = ~((out.float() - ref).abs() <= tol)
    num = int(bad.sum().item())
    if num:
        i = tuple(bad.nonzero()[0].tolist())
        aiter.logger.error(
            f"{msg}: {num} of {bad.numel()} elements outside the FP32 reference "
            f"tolerance, e.g. at {i}: {out[i].item()} vs {ref[i].item()} "
            f"(tolerance {tol[i].item():.3e})"
        )
    return num / bad.numel()


def run_fp8_torch(xq, wq, scale_a, scale_b):
    return torch._scaled_mm(
        xq, wq.t(), scale_a=scale_a, scale_b=scale_b, out_dtype=dtypes.bf16
    )


def run_fp8_tgemm(xq, wq, scale_a, scale_b):
    return tgemm.mm(xq, wq, otype=dtypes.bf16, scale_a=scale_a, scale_b=scale_b)


@benchmark()
def test_gemm_fp8_rowwise(m, n, k, scales="[N, 1]"):
    """tgemm.mm on fp8 with per-token x per-channel scales, the per-channel
    scale laid out as ``scales``, or with per-tensor scales; both it and
    torch._scaled_mm are timed and checked against the FP32 reference."""
    xq, xs, wq, ws = fp8_rowwise_inputs(m, n, k)
    if scales == "per-tensor":
        scale_a, scale_b = xs.max().view(1), ws.max().view(1)
        torch_scales = (scale_a, scale_b)
    else:
        scale_a = xs
        scale_b = {"[N, 1]": ws, "[N]": ws.view(-1), "[1, N]": ws.view(1, -1)}[scales]
        torch_scales = (xs, ws.view(1, -1))
    ref, tol = fp8_rowwise_reference(xq, scale_a, wq, scale_b)
    config = get_GEMM_A16W16_config(
        m,
        n,
        k,
        False,
        str(dtypes.fp8),
        str(dtypes.bf16),
        True,
        False,
        per_tensor_scales=scales == "per-tensor",
    )
    # FLOPs = 2 m n k; bytes = fp8 operands + BF16 output + FP32 scales.
    flops = 2 * m * n * k
    nbytes = m * k + n * k + 2 * m * n + 4 * (scale_a.numel() + scale_b.numel())
    ret = {"tgemm row": f"{config['libtype']} {config['solidx']}"}
    for name, func, sa, sb in (
        ("torch", run_fp8_torch, *torch_scales),
        ("tgemm", run_fp8_tgemm, scale_a, scale_b),
    ):
        try:
            out, us = run_perftest(func, xq, wq, sa, sb, num_iters=TEST_NUM_ITERS)
        except RuntimeError as e:
            if name != "torch":
                raise
            # Where torch._scaled_mm refuses the scales, tgemm.mm computes in
            # FP32 instead and is still checked; the baseline has no time.
            aiter.logger.warning(f"torch._scaled_mm refuses {scales} scales: {e}")
            continue
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = fp8_rowwise_err(
            out, ref, tol, f"{name} {(m, n, k)} {scales}"
        )
    return ret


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

    # m = 4 boundaries (max in [2,4])
    boundary_cases.extend(
        [
            (4, 1, aligned_k),  # max m in range, min n, min k
            (4, 1, 9216),  # max m in range, min n, max k
            (4, cu_count, aligned_k),  # max m in range, max n, min k
            (4, cu_count, 9216),  # max m in range, max n, max k
            (4, cu_count - 1, 9216),  # max m in range, max n-1, max k
        ]
    )

    # Region 2: m in [5,8]
    # m = 5 boundaries (min in [5,8])
    boundary_cases.extend(
        [
            (5, 1, aligned_k),  # min m in range, min n, min k
            (5, 1, 5120),  # min m in range, min n, max k
            (5, cu_count, aligned_k),  # min m in range, max n, min k
            (5, cu_count, 5120),  # min m in range, max n, max k
        ]
    )

    # m = 8 boundaries (max in [5,8])
    boundary_cases.extend(
        [
            (8, 1, aligned_k),  # max m in range, min n, min k
            (8, 1, 5120),  # max m in range, min n, max k
            (8, cu_count, aligned_k),  # max m in range, max n, min k
            (8, cu_count, 5120),  # max m in range, max n, max k
            (8, cu_count - 1, 5120),  # max m in range, max n-1, max k
        ]
    )

    # Region 3: m in [9,16]
    # m = 9 boundaries (min in [9,16])
    boundary_cases.extend(
        [
            (9, 1, aligned_k),  # min m in range, min n, min k
            (9, 1, 256),  # min m in range, min n, max k
            (9, cu_count, aligned_k),  # min m in range, max n, min k
            (9, cu_count, 256),  # min m in range, max n, max k
        ]
    )

    # m = 16 boundaries (max in [9,16])
    boundary_cases.extend(
        [
            (16, 1, aligned_k),  # max m in range, min n, min k
            (16, 1, 256),  # max m in range, min n, max k
            (16, cu_count, aligned_k),  # max m in range, max n, min k
            (16, cu_count, 256),  # max m in range, max n, max k
            (15, cu_count, 256),  # max m-1 in range, max n, max k
            (16, cu_count - 1, 256),  # max m in range, max n-1, max k
            (15, cu_count - 1, 256),  # max m-1 in range, max n-1, max k
        ]
    )

    # Region transition boundaries
    boundary_cases.extend(
        [
            (4, cu_count, 9216),  # Region1 max (m=4)
            (5, cu_count, 5120),  # Region2 min (m=5)
            (8, cu_count, 5120),  # Region2 max (m=aligned_k)
            (9, cu_count, 256),  # Region3 min (m=9)
        ]
    )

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
            8, 9217, aligned_k
        ):  # k: multiples of aligned_k from aligned_k to 9216
            if random.random() <= ratio:
                test_cases.append((m, n, k))

    # m in [2, 4]
    for m in range(2, 5):  # m: 2, 3, 4
        for n in range(1, cu_count + 1):  # n: 1 to cu_count
            for k in range(
                8, 9217, aligned_k
            ):  # k: multiples of aligned_k from aligned_k to 9216
                if random.random() <= ratio:
                    test_cases.append((m, n, k))

    # Region 2: m in [5, 8]
    for m in range(5, 9):  # m: 5, 6, 7, 8
        for n in range(1, cu_count + 1):  # n: 1 to cu_count
            for k in range(
                8, 5121, aligned_k
            ):  # k: multiples of aligned_k from aligned_k to 5120
                if random.random() <= ratio:
                    test_cases.append((m, n, k))

    # Region 3: m in [9, 16]
    for m in range(9, 17):  # m: 9 to 16
        for n in range(1, cu_count + 1):  # n: 1 to cu_count
            for k in range(
                8, 257, aligned_k
            ):  # k: multiples of aligned_k from aligned_k to 256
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

    # Region 2: m in [5,8]
    total += (
        4 * cu_count * (5120 // aligned_k)
    )  # m=5..8; n=1..cu_count; k=aligned_k,16,...,5120

    # Region 3: m in [9,16]
    total += (
        8 * cu_count * (256 // aligned_k)
    )  # m=9..16; n=1..cu_count; k=aligned_k,16,...,256

    return total


def test_skinny_gemm():
    df = []
    # seed = 8779
    # torch.manual_seed(seed)
    # torch.cuda.manual_seed(seed)
    random.seed(137)

    aligned_k = 8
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
            [3, 1, 8192],
            [4, 1, 8192],
            [4, 32, 8192],
            [4, 32, 9216],
            [16, 7424, 8192],
            [32, 7424, 8192],
            [48, 7424, 8192],
            [64, 7424, 8192],
            [4096, 7424, 8192],
            [5120, 7424, 8192],
            [8192, 7424, 8192],
        ]
    )
    test_mnk_list.extend(boundary_mnk_list)
    test_mnk_list.extend(mnk_list)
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
            for dtype in [dtypes.fp16, dtypes.bf16]:
                for otype in [None, dtypes.fp16, dtypes.bf16, dtypes.fp32]:
                    ret = test_gemm(dtype, m, n, k, otype=otype)
                    df.append(ret)
    return df


def check_graph(dtype, m, n, k, otype):
    """Capture the asm split-K GEMM in a HIP graph, replay it, compare against eager.

    Not part of the perf table: this is a pass/fail check that the split-K
    semaphore survives capture/replay. The kernel needs its counter to be zero
    when a launch starts; a graph records launches, not the memset that zeroed
    the counter, so a replay can start dirty and the kernel spins forever.
    """
    if dtype != dtypes.bf16 or otype not in (dtypes.bf16, dtypes.fp32):
        return  # the asm a16w16 path only takes bf16 in, bf16/fp32 out
    if k % 64 or n % 64:
        return

    x = torch.randn(m, k, dtype=dtype, device="cuda")
    weight = torch.randn(n, k, dtype=dtype, device="cuda")
    wshuffle = shuffle_weight(weight, layout=(16, 16))
    out = torch.empty(m, n, dtype=otype, device="cuda")

    # Warm up outside capture: the first call loads the module and allocates the
    # semaphore workspace, neither of which may happen inside a capture region.
    aiter.gemm_a16w16_asm(x, wshuffle, out, bpreshuffle=wshuffle.is_shuffled)
    torch.cuda.synchronize()
    eager = out.clone()

    # Capture on a stream no warmup ran on: that is what makes the counter's
    # (device, stream) key miss and allocate inside the capture region, which is
    # where it can inherit a freed intermediate's address.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        aiter.gemm_a16w16_asm(x, wshuffle, out, bpreshuffle=wshuffle.is_shuffled)
    torch.cuda.current_stream().wait_stream(stream)

    out.zero_()
    graph.replay()
    torch.cuda.synchronize()

    # splitK reduces in whatever order the blocks finish, so the same inputs are
    # not bit-identical run to run; compare with the file's usual tolerance.
    err = checkAllclose(
        eager,
        out,
        msg=f"graph dim: {(m, n, k)!s:<20} dtype: {dtype} otype: {otype}, replay vs eager: ",
        catastrophic_check=True,
    )
    assert err == 0, f"graph replay diverged from eager at {(m, n, k)} {dtype} {otype}"

    # The counter a capture hands out must not live on an address another graph
    # in the same pool writes. The kernel hands it back at zero on its own, so
    # nothing has to re-zero it per replay -- but an inherited address is
    # overwritten every replay. Checked without a kernel so a regression asserts
    # here in milliseconds instead of spinning in the GEMM above.
    sink = torch.zeros(1, device=x.device)
    pool = torch.cuda.graph_pool_handle()
    src = torch.full((_SEMA_SHAPE[0] * _SEMA_SHAPE[1],), 3.0, device=x.device)
    decoy = torch.cuda.CUDAGraph()
    with torch.cuda.graph(decoy, pool=pool, stream=stream):
        transient = src * 2.0
        transient_ptr = transient.data_ptr()
        transient.sum()
        del transient
    probe = torch.cuda.CUDAGraph()
    with torch.cuda.graph(probe, pool=pool, stream=stream):
        sema = get_semaphore_workspace(x.device)
        sink.add_(1)  # a graph needs at least one node
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    assert (
        sema.data_ptr() != transient_ptr
    ), f"splitK counter inherited a freed intermediate's address at {(m, n, k)}"
    decoy.replay()
    torch.cuda.synchronize()
    assert (
        int(sema.view(torch.int32).max().item()) == 0
    ), f"another graph in the pool wrote into the splitK counter at {(m, n, k)}"


def _tuned_rows_per_libtype(libtypes):
    """One tuned (M, N, K, bias, otype) per libtype for this GPU, unshuffled B."""
    df = pd.read_csv(AITER_CONFIGS.AITER_CONFIG_GEMM_BF16_FILE)
    df = df[
        (df["gfx"] == get_gfx())
        & (df["cu_num"] == get_cu_num())
        & (df["dtype"] == str(dtypes.bf16))
        & (~df["bpreshuffle"].astype(bool))
        & (~df["scaleAB"].astype(bool))
    ]
    rows = {}
    for lib in libtypes:
        hit = df[df["libtype"] == lib]
        if len(hit):
            r = hit.iloc[0]
            rows[lib] = (
                int(r["M"]),
                int(r["N"]),
                int(r["K"]),
                bool(r["bias"]),
                getattr(torch, r["outdtype"].removeprefix("torch.")),
            )
    return rows


def _check_out(label, expect_lib, x, w, bias, otype, call):
    """`call(out)` into a NaN-filled buffer, judged against `call(None)`.

    The reference is the same backend without ``out``, so this measures only
    whether ``out`` is honoured -- each backend's accuracy has its own tests.
    """
    shape = (*x.shape[:-1], w.shape[0])
    if expect_lib is not None:
        cfg = get_GEMM_A16W16_config(
            M=x.shape[0],
            N=w.shape[0],
            K=x.shape[1],
            bias=bias is not None,
            dtype=str(x.dtype),
            otype=str(otype),
            bpreshuffle=bool(getattr(w, "is_shuffled", False)),
        )
        assert cfg["libtype"] == expect_lib, f"{label}: routed to {cfg['libtype']}"
    out = torch.full(shape, float("nan"), dtype=otype, device="cuda")
    ret = call(out)
    return {
        "case": label,
        "libtype": expect_lib or "direct",
        "returns out": ret.data_ptr() == out.data_ptr(),
        "written": not bool(out.isnan().any()),
        "err vs no out": checkAllclose(call(None), out, msg=f"{label}: "),
    }


def test_gemm_out():
    """`tgemm.mm(out=)` lands in the caller's buffer on every backend.

    A backend that returns a tensor of its own leaves `out` unwritten without
    any error -- the fp8 torch path once did -- so each case asserts the
    routing it meant to reach, then that `out` is the answer and holds it.
    """
    bf16 = dtypes.bf16
    rand = lambda *shape, dtype=bf16: torch.randn(*shape, dtype=dtype, device="cuda")
    cases = []

    def via_mm(label, lib, x, w, bias, otype):
        cases.append(
            (
                label,
                lib,
                x,
                w,
                bias,
                otype,
                lambda out: tgemm.mm(x, w, bias, otype=otype, out=out),
            )
        )

    x, w, b = rand(128, 8192), rand(32, 8192), rand(32)
    via_mm("torch bf16+bias", "torch", x, w, b, bf16)
    via_mm("torch bf16->fp32+bias", "torch", x, w, b, dtypes.fp32)
    via_mm("torch bf16->fp16", "torch", x, w, None, dtypes.fp16)
    x8, w8 = x.to(dtypes.fp8), w.to(dtypes.fp8)
    via_mm("torch fp8->bf16", "torch", x8, w8, None, bf16)
    xs, ws = rand(4, 8192), rand(32, 8192)
    via_mm("skinny bf16+bias", "skinny", xs, ws, rand(32), bf16)
    # The router sends no fp32-out shape to skinny, so called direct: its
    # kernels write bf16, and a buffer of another dtype takes that by copy.
    cases.append(
        (
            "skinny bf16->fp32",
            None,
            xs,
            ws,
            None,
            dtypes.fp32,
            lambda out: skinny_gemm(xs, ws, 2, None, dtypes.fp32, out=out),
        )
    )
    # A 3-D input that `view` cannot flatten goes to `F.linear` untuned.
    xt = rand(4, 64, 8192).transpose(0, 1)
    via_mm("unflattenable 3-D input", None, xt, w, None, bf16)
    if get_gfx() == "gfx950":
        xa, wa = rand(64, 5120), rand(256, 5120)
        wa_shuffled = shuffle_weight(wa, layout=(16, 16))
        # fp32 out: at bf16 out this path differs run to run by up to 3.0 here,
        # which would drown the comparison against its own `out=None` call.
        via_mm("asm shuffled", "asm", xa, wa_shuffled, None, dtypes.fp32)
    for lib, (m, n, k, has_bias, otype) in _tuned_rows_per_libtype(
        ["asm", "flydsl", "opus", "triton"]
    ).items():
        via_mm(
            f"{lib} tuned {m}x{n}x{k}",
            lib,
            rand(m, k),
            rand(n, k),
            rand(n) if has_bias else None,
            otype,
        )
    init_hipblas()
    xh, wh, bh = rand(128, 4096), rand(256, 4096), rand(256)
    cases.append(
        (
            "hipblaslt bf16+bias",
            None,
            xh,
            wh,
            bh,
            bf16,
            lambda out: hipb_gemm(xh, wh, -1, bh, bf16, out=out),
        )
    )

    rows = [_check_out(*case) for case in cases]
    torch.cuda.synchronize()
    bad = [
        r["case"]
        for r in rows
        if not (r["returns out"] and r["written"] and r["err vs no out"] == 0)
    ]
    assert not bad, f"out= not honoured by: {bad}"
    return rows


def test_gemm_empty_m():
    """M == 0 returns an empty ``[*lead, N]`` result on every tuned shape.

    An idle data-parallel rank's dummy step reaches the GEMMs with no rows.
    Some backends reject a zero dimension (the gfx1250 FlyDSL TDM validator
    raises), so `tgemm.mm` must answer before routing. Each (N, K) that this
    GPU tunes to a backend is tried at M=0, as 2-D and 3-D inputs, with and
    without bias and ``out=``.
    """
    bf16 = dtypes.bf16
    rand = lambda *shape: torch.randn(*shape, dtype=bf16, device="cuda")
    shapes = [
        ("untuned", 4096, 5120, False, bf16),
        ("untuned", 4096, 5120, True, dtypes.fp32),
    ]
    for lib, (_, n, k, has_bias, otype) in _tuned_rows_per_libtype(
        ["asm", "flydsl", "hipblaslt", "opus", "skinny", "triton", "torch"]
    ).items():
        shapes.append((lib, n, k, has_bias, otype))
    rows = []
    for lib, n, k, has_bias, otype in shapes:
        w = rand(n, k)
        bias = rand(n) if has_bias else None
        for lead in ((0,), (2, 0), (0, 3)):
            x = rand(*lead, k)
            want = (*lead, n)
            ret = tgemm.mm(x, w, bias, otype=otype)
            out = torch.empty(want, dtype=otype, device="cuda")
            ret_out = tgemm.mm(x, w, bias, otype=otype, out=out)
            rows.append(
                {
                    "case": f"{lib} N={n} K={k} lead={lead}",
                    "shape ok": tuple(ret.shape) == want and ret.dtype == otype,
                    "out ok": ret_out.data_ptr() == out.data_ptr()
                    and tuple(ret_out.shape) == want,
                }
            )
    torch.cuda.synchronize()
    bad = [r["case"] for r in rows if not (r["shape ok"] and r["out ok"])]
    assert not bad, f"M=0 not handled for: {bad}"
    return rows


def test_gemm_compile_packed_params(m=256, n=512, k=1024, layers=3):
    """`torch.compile` of `tgemm.mm` whose weights and biases share one storage.

    The op must not declare its inputs as mutated: functionalization then
    clones the shared base storage and reads past the end of each bias view.
    """
    flat = torch.randn(layers * (n * k + n), dtype=dtypes.bf16, device="cuda") * 0.05
    params = []
    for i in range(layers):
        base = i * (n * k + n)
        params.append(flat[base : base + n * k].view(n, k))
        params.append(flat[base + n * k : base + n * k + n])
    x = torch.randn(m, k, dtype=dtypes.bf16, device="cuda")

    def fn(x, *wb):
        return [tgemm.mm(x, wb[2 * i], wb[2 * i + 1]) for i in range(layers)]

    outs = torch.compile(fn, fullgraph=True)(x, *params)
    refs = fn(x, *params)
    rows = []
    for i, (out, ref) in enumerate(zip(outs, refs)):
        err = checkAllclose(ref, out, msg=f"compile packed layer {i}: ")
        rows.append({"case": f"compile packed layer {i}", "err vs eager": err})
    assert all(r["err vs eager"] == 0 for r in rows), rows
    return rows


def _asm_kernels(split_k):
    """Rows of this arch's asm kernel table, the table the launcher reads.

    split_k selects the kernels that split K (*_clean) or the others.
    """
    path = os.path.join(AITER_ASM_DIR, get_gfx(), "bf16gemm", "bf16gemm_fp32bf16.csv")
    if not os.path.isfile(path):
        return []
    table = pd.read_csv(path)
    return list(table[table["splitK"] == int(split_k)].itertuples(index=False))


def _check_asm_exact(x, w, out, name, bpreshuffle, split, case):
    """Run one asm kernel by name; every element of out must match fp32."""
    out.fill_(float("nan"))
    wk = shuffle_weight(w, layout=(16, 16)) if bpreshuffle else w
    aiter.gemm_a16w16_asm(x, wk, out, None, split, name, bpreshuffle)
    m, n = out.shape
    wf = w.float()
    rb = max(1, (1 << 28) // max(n, x.shape[1]))
    bad = 0
    for r0 in range(0, m, rb):
        ref = F.linear(x[r0 : r0 + rb].float(), wf).to(out.dtype)
        got = out[r0 : r0 + rb]
        bad += int((~torch.isclose(got, ref, rtol=1e-2, atol=1e-2)).sum())
    assert bad == 0, f"asm {name} {case}: {bad} of {m * n} elements wrong"
    aiter.logger.info(f"asm {name} {case}: exact")


def test_asm_4gib_operands():
    """A or out of 4 GiB or more must be exact, for every kernel in the table.

    Each buffer descriptor holds a 32-bit size; the kernels give every tile
    its own 64-bit base.
    """
    # Split-K with bf16 output adds bf16 partial sums, so split-K runs use
    # FP32 output. Split-K needs at most 1024 tiles, so only A or B can reach
    # 4 GiB there.
    cases = [
        ("A", (1 << 31) // 8192 + 256, 256, 8192, dtypes.bf16, False),
        ("out", 16384, (1 << 31) // 16384 + 256, 128, dtypes.bf16, False),
        ("A", 32768, 64, (1 << 16) + 256, dtypes.fp32, True),
    ]
    for operand, m, n, k, otype, split_k in cases:
        kernels = _asm_kernels(split_k)
        if not kernels:
            continue
        x = torch.randn(m, k, dtype=dtypes.bf16, device="cuda")
        w = torch.randn(n, k, dtype=dtypes.bf16, device="cuda")
        out = torch.empty(m, n, dtype=otype, device="cuda")
        for kn in kernels:
            case = f"{operand} > 4 GiB {(m, n, k)} {otype}"
            split = 2 if split_k else 1
            _check_asm_exact(x, w, out, kn.knl_name, bool(kn.bPreshuffle), split, case)
        del x, w, out


def test_asm_last_tile_at_allocation_end():
    """A ends an allocation and the last M tile has 1 row, at small K.

    Each tile's descriptor covers only that tile's rows, while the kernels
    lower its size by a fixed step for each K step they prefetch, also past
    the end of K. The size must stop at zero there: if it wrapped, those
    prefetches would read past the end of A, which faults (aborting the
    process) when A ends the allocation.
    """
    # A fresh 64 MiB block is a whole caching-allocator segment, so the memory
    # after it is normally unmapped; empty the cache so it is not cut from a
    # larger one.
    torch.cuda.empty_cache()
    buf = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
    n = 256
    # Split-K needs two K steps, so it starts at K = 128.
    for split_k, otype, ks in (
        (False, dtypes.bf16, (64, 128)),
        (True, dtypes.fp32, (128,)),
    ):
        for kn in _asm_kernels(split_k):
            for k in ks:
                m = kn.tileM + 1
                x = buf[buf.numel() - m * k * 2 :].view(dtypes.bf16).view(m, k)
                x.copy_(torch.randn(m, k, dtype=dtypes.bf16, device="cuda"))
                w = torch.randn(n, k, dtype=dtypes.bf16, device="cuda")
                out = torch.empty(m, n, dtype=otype, device="cuda")
                case = f"A at allocation end {(m, n, k)} {otype}"
                split = 2 if split_k else 1
                _check_asm_exact(
                    x, w, out, kn.knl_name, bool(kn.bPreshuffle), split, case
                )


parser = argparse.ArgumentParser(
    formatter_class=argparse.RawTextHelpFormatter,
    description="config input of a16w16_gemm_test",
)
parser.add_argument(
    "-t",
    "--test",
    type=str,
    nargs="*",
    choices=[
        "normal",
        "skinny",
        "out",
        "empty",
        "compile",
        "asm_4g",
        "fp8_scales",
        "fp8_rowwise",
    ],
    default=["normal", "asm_4g", "fp8_scales"],
    help="""Select test to run.
    e.g.: -t normal asm_4g fp8_scales    # default
          or -t fp8_scales    # fp8 per-token x per-channel scales in each
                              # layout and per-tensor scales on a small shape,
                              # against an FP32 reference (gfx942, gfx950)
          or -t skinny
          or -t fp8_rowwise    # fp8 with per-token x per-channel (and
                               # per-tensor) scales against an FP32 reference;
                               # a numerical failure exits nonzero. Shapes from
                               # -mnk, else the Muse Spark Open 816B TP4 dense
                               # projections. Tuned rows come from the default
                               # table, or from AITER_CONFIG_GEMM_BF16, which
                               # replaces the default table and the
                               # model_configs/ scan: pass the default file and
                               # yours, separated by ":", to keep both.
          or -t out    # tgemm.mm(out=) on every backend
          or -t empty    # M=0 (idle data-parallel rank) on every tuned backend
          or -t compile    # torch.compile with weights/biases in one storage
          or -t asm_4g    # asm with A or out of 4 GiB, and A ending
                          # an allocation with a 1-row last tile""",
)
parser.add_argument(
    "-d",
    "--dtype",
    type=dtypes.str2Dtype,
    nargs="*",
    # choices=["bf16", "fp16", "fp8"],
    default=[torch.bfloat16, torch.float16],
    help="""Data type. Support "bf16", "fp16", "fp8".
    e.g.: -d bf16
          or -d bf16,fp16    # Multiple comma-separated argus supported.""",
)
parser.add_argument(
    "-mnk",
    type=dtypes.str2tuple,
    nargs="+",
    const=None,
    default=None,
    help="""Shape of mnk. Default for -t normal: 128,32,8192 64,256,5120
    (64, 256, 5120 is in tuned_gemm.csv).
    e.g. -mnk 128,32,8192""",
)
parser.add_argument(
    "-b",
    "--bias",
    action="store_true",
    help="""bias of GEMM. Default is False.
    -b or --bias    # enable Bias""",
)
parser.add_argument(
    "-o",
    "--otype",
    type=dtypes.str2Dtype,
    nargs="*",
    default=[torch.float16, torch.bfloat16, torch.float32],
    help="""Data type of output.
    e.g.: -o bf16""",
)
parser.add_argument(
    "-sa",
    "--scale_a",
    type=float,
    default=None,
    help="""Scale A.
    e.g.: -sa 0.5""",
)
parser.add_argument(
    "-sb",
    "--scale_b",
    type=float,
    default=None,
    help="""Scale B.
    e.g.: -sb 0.5""",
)
parser.add_argument(
    "--graph",
    action="store_true",
    help="""Also run the HIP-graph capture/replay check for the asm splitK path
    over the same sweep. Use shapes that select splitK (small m, large k).
    e.g.: --graph -mnk 64,256,5120 32,512,8192 -d bf16 -o fp32""",
)
args = parser.parse_args()

df = []
fp8_df = []
fp8_failures = []
for test in args.test:
    if test == "normal":
        for dtype in args.dtype:
            for otype in args.otype:
                for m, n, k in args.mnk or [(128, 32, 8192), (64, 256, 5120)]:
                    if args.graph:
                        check_graph(dtype, m, n, k, otype)
                    ret = test_gemm(
                        dtype,
                        m,
                        n,
                        k,
                        bias=args.bias,
                        otype=otype,
                        scaleA=args.scale_a,
                        scaleB=args.scale_b,
                    )
                    df.append(ret)

    elif test == "skinny":
        ret = test_skinny_gemm()
        df += ret
    elif test == "out":
        df += test_gemm_out()
    elif test == "empty":
        df += test_gemm_empty_m()
    elif test == "compile":
        df += test_gemm_compile_packed_params()
    elif test == "asm_4g":
        test_asm_last_tile_at_allocation_end()
        test_asm_4gib_operands()
    elif test == "fp8_scales":
        if get_gfx() not in FP8_SCALES_GFX:
            aiter.logger.warning(f"fp8_scales: no fp8 GEMM cases for {get_gfx()}")
            continue
        for (m, n, k), scales in itertools.product(FP8_SCALES_MNK, FP8_SCALE_LAYOUTS):
            ret = test_gemm_fp8_rowwise(m, n, k, scales=scales)
            fp8_df.append(ret)
            if any(v for key, v in ret.items() if key.endswith(" err")):
                fp8_failures.append(((m, n, k), scales))
    elif test == "fp8_rowwise":
        cases = [(mnk, "[N, 1]") for mnk in args.mnk or []] or [
            ((m, n, k), scales)
            for n, k in FP8_ROWWISE_NK
            for m in FP8_ROWWISE_M
            for scales in (FP8_SCALE_LAYOUTS if m in FP8_SCALE_LAYOUT_M else ["[N, 1]"])
        ]
        for (m, n, k), scales in cases:
            ret = test_gemm_fp8_rowwise(m, n, k, scales=scales)
            fp8_df.append(ret)
            if any(v for key, v in ret.items() if key.endswith(" err")):
                fp8_failures.append(((m, n, k), scales))
df = pd.DataFrame(df)
df_md = df.to_markdown(index=False)
aiter.logger.info("gemm_a16w16 summary (markdown):\n%s", df_md)
if fp8_df:
    aiter.logger.info(
        "gemm_a16w16 fp8 summary (markdown):\n%s",
        pd.DataFrame(fp8_df).to_markdown(index=False),
    )
if args.graph:
    aiter.logger.info("all graph capture/replay checks passed")
if fp8_failures:
    raise SystemExit(f"fp8_rowwise: numerical failures in {fp8_failures}")
