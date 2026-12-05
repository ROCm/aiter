# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import os
import sys

# Add parent directory to path to ensure we use local aiter module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import torch
import torch.nn.functional as F
from einops import rearrange
from einops import repeat as eirp

import aiter
from aiter import benchmark_data_init as bench_init
from aiter import dtypes
from aiter.benchmark_reporting import print_json_table
from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
from aiter.ops.gemm_op_a8w8 import (
    gemm_a8w8_blockscale_ck,
    gemm_a8w8_blockscale_cktile,
    gemm_a8w8_blockscale_flydsl,
)
from aiter.ops.shuffle import shuffle_mxfp8fp4_a, shuffle_weight
from aiter.test_common import benchmark, checkAllclose, perftest
from aiter.utility import fp4_utils

block_shape = (128, 128)
TEST_NUM_ITERS = 100


@perftest(num_iters=TEST_NUM_ITERS)
def run_torch(x, weight, x_scale, w_scale, dtype=dtypes.bf16, scale_shape=block_shape):
    block_shape_n, block_shape_k = scale_shape
    m, k = x.shape
    n = weight.shape[0]
    scale_n = (n + block_shape_n - 1) // block_shape_n
    scale_k = (k + block_shape_k - 1) // block_shape_k
    if x_scale.dtype == dtypes.fp8_e8m0:
        x_scale = fp4_utils.e8m0_to_f32(x_scale)
    if w_scale.dtype == dtypes.fp8_e8m0:
        w_scale = fp4_utils.e8m0_to_f32(w_scale)
    x = x.to(x_scale.dtype).view(
        m, k // block_shape_k, block_shape_k
    ) * x_scale.unsqueeze(-1)
    x = x.view(m, k)

    w_scale = rearrange(
        w_scale.view(-1, 1)
        .repeat(1, block_shape_n * block_shape_k)
        .view(scale_n, scale_k, block_shape_n, block_shape_k),
        "num_blk_n num_blk_k blk_n blk_k -> (num_blk_n blk_n) (num_blk_k blk_k)",
    )
    w_scale = w_scale[:n, :k]
    weight = weight.to(w_scale.dtype) * w_scale

    out = F.linear(x.to(dtypes.fp32), weight.to(dtypes.fp32))
    return out.to(dtype)


@perftest(num_iters=TEST_NUM_ITERS)
def run_gemm(x, weight, x_scale, w_scale, dtype=dtypes.bf16):
    return aiter.gemm_a8w8_blockscale(x, weight, x_scale, w_scale, dtype)


@perftest(num_iters=TEST_NUM_ITERS)
def run_gemm_bpreshuffle(x, weightshuffle, x_scale, w_scale, dtype=dtypes.bf16):
    return aiter.gemm_a8w8_blockscale_bpreshuffle(
        x, weightshuffle, x_scale, w_scale, dtype
    )


@perftest(num_iters=TEST_NUM_ITERS)
def run_gemm_abpreshuffle(
    x_shuffled, weightshuffle, x_scale, w_scale, dtype=dtypes.bf16
):
    return aiter.gemm_a8w8_blockscale_abpreshuffle(
        x_shuffled, weightshuffle, x_scale, w_scale, dtype
    )


@perftest(num_iters=TEST_NUM_ITERS)
def run_triton(x, weightshuffle, x_scale, w_scale, dtype=dtypes.bf16, backend=None):
    # Direct call into the triton preshuffle kernel, mirroring the dispatch in
    # gemm_a8w8_blockscale_bpreshuffle: reshape the (n, k) preshuffled weight to
    # (n // 16, k * 16) and pass the transposed x_scale.
    from aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale import (
        gemm_a8w8_blockscale_preshuffle,
    )

    n, k = weightshuffle.shape
    return gemm_a8w8_blockscale_preshuffle(
        x,
        weightshuffle.reshape(n // 16, k * 16),
        x_scale,
        w_scale,
        dtype=dtype,
        backend=backend,
    )


@benchmark()
def test_gemm(
    dtype,
    m,
    n,
    k,
    ck_preshuffle=True,
    use_flydsl=False,
    data_init="uniform",
    scale_init="auto",
    seed=0,
    apre=False,
    w_scale_block="128x128",
):
    ret = {}
    scale_shape = (32, 32) if w_scale_block == "32x32" else block_shape
    block_shape_n, block_shape_k = scale_shape
    scale_m = m
    scale_n = (n + block_shape_n - 1) // block_shape_n
    scale_k = (k + block_shape_k - 1) // block_shape_k
    generator = bench_init.make_generator(seed)
    if data_init == "constant":
        x = torch.full((m, k), 0.5, dtype=dtypes.fp32, device="cuda").to(dtypes.fp8)
        weight = torch.full((n, k), 0.5, dtype=dtypes.fp32, device="cuda").to(
            dtypes.fp8
        )
    else:
        x = bench_init.fill_fp8((m, k), data_init, generator, dtype=dtypes.fp8)
        weight = bench_init.fill_fp8((n, k), data_init, generator, dtype=dtypes.fp8)

    if scale_init == "constant":
        x_scale_raw = torch.full(
            (scale_m, scale_k), 0x7F, dtype=torch.uint8, device="cuda"
        )
        w_scale_raw = torch.full(
            (scale_n, scale_k), 0x7F, dtype=torch.uint8, device="cuda"
        )
    else:
        x_scale_raw = bench_init.fill_scale_e8m0(
            (scale_m, scale_k), scale_init, generator
        )
        w_scale_raw = bench_init.fill_scale_e8m0(
            (scale_n, scale_k), scale_init, generator
        )
    use_flydsl_fp8_scale = (use_flydsl or w_scale_block == "32x32") and ck_preshuffle
    if use_flydsl_fp8_scale:
        x_scale = x_scale_raw.view(dtypes.fp8_e8m0)
        w_scale = w_scale_raw.view(dtypes.fp8_e8m0)
    else:
        x_scale = fp4_utils.e8m0_to_f32(x_scale_raw)
        w_scale = fp4_utils.e8m0_to_f32(w_scale_raw)

    a, _ = run_torch(x, weight, x_scale, w_scale, dtype, scale_shape)

    x_scale_t = x_scale.transpose(0, 1).contiguous().view(*x_scale.shape)
    gemm_weight = shuffle_weight(weight, layout=(16, 16)) if ck_preshuffle else weight
    gemm_x_scale = x_scale_t if ck_preshuffle and block_shape_k == 128 else x_scale
    run_func = run_gemm_bpreshuffle if ck_preshuffle else run_gemm
    b, avg_b = run_func(x, gemm_weight, gemm_x_scale, w_scale, dtype)

    err_ck = checkAllclose(a, b, msg="ck", catastrophic_check=True)
    if w_scale_block == "32x32":
        assert err_ck <= 0.05, f"m={m} n={n} k={k}: 32x32 mismatch ratio {err_ck}"
    if ck_preshuffle and not use_flydsl_fp8_scale:
        x_scale_strided = x_scale.transpose(0, 1).contiguous().transpose(0, 1)
        b_strided = aiter.gemm_a8w8_blockscale_bpreshuffle(
            x, gemm_weight, x_scale_strided, w_scale, dtype
        )
        checkAllclose(
            a,
            b_strided,
            msg="ck strided x_scale",
            catastrophic_check=True,
        )
    ret["gfx"] = get_gfx()
    ret["ck us"] = avg_b
    ret["ck TFLOPS"] = m * n * k * 2 / avg_b / 1e6
    ret["ck TB/s"] = (x.nbytes + weight.nbytes) / avg_b / 1e6
    ret["ck err"] = err_ck

    if apre and use_flydsl_fp8_scale:
        # A-preshuffle packs adjacent A row pairs, so an odd M needs A -- and only
        # A -- padded to M+1 rows; x_scale and the result keep the true M.
        if m % 2:
            x_apre = torch.zeros((m + 1, k), dtype=x.dtype, device=x.device)
            x_apre[:m] = x
        else:
            x_apre = x
        e, avg_e = run_gemm_abpreshuffle(
            shuffle_mxfp8fp4_a(x_apre), gemm_weight, gemm_x_scale, w_scale, dtype
        )
        ret["apre us"] = avg_e
        ret["apre TFLOPS"] = m * n * k * 2 / avg_e / 1e6
        ret["apre TB/s"] = (x_apre.nbytes + weight.nbytes) / avg_e / 1e6
        ret["apre err"] = checkAllclose(a, e, msg="apre", catastrophic_check=True)
        ret["apre/ck"] = avg_e / avg_b

    if not use_flydsl_fp8_scale:
        tag = "asm"
        weight_asm = shuffle_weight(weight, layout=(16, 16))
        c, avg_c = run_asm(x, weight_asm, x_scale_t, w_scale, dtype)

        err_asm = checkAllclose(a, c, msg=f"{tag}", catastrophic_check=True)
        ret[f"{tag} us"] = avg_c
        ret[f"{tag} TFLOPS"] = m * n * k * 2 / avg_c / 1e6
        ret[f"{tag} TB/s"] = (x.nbytes + weight.nbytes) / avg_c / 1e6
        ret[f"{tag} err"] = err_asm
        ret["asm/ck"] = avg_c / avg_b

        # Triton path requires a preshuffled weight. When not preshuffled we simply omit
        # these columns; pd.DataFrame NaN-fills them for those rows in the summary.
        if ck_preshuffle:
            d, avg_d = run_triton(x, gemm_weight, x_scale_t, w_scale, dtype)
            err_triton = checkAllclose(a, d, msg="triton", catastrophic_check=True)
            ret["triton us"] = avg_d
            ret["triton TFLOPS"] = m * n * k * 2 / avg_d / 1e6
            ret["triton TB/s"] = (x.nbytes + weight.nbytes) / avg_d / 1e6
            ret["triton err"] = err_triton
            ret["triton/ck"] = avg_d / avg_b

        # FlyDSL blockscale runs on gfx950 with FP32 scales, on shapes its tile fits.
        if get_gfx() == "gfx950":
            from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
                kernel_fits_shape,
                kernelInstance,
            )

            flydsl_kernel = kernelInstance(ck_preshuffle)
            if kernel_fits_shape(flydsl_kernel, m, n, k, get_gfx()):
                f, avg_f = run_flydsl(
                    x,
                    gemm_weight,
                    gemm_x_scale,
                    w_scale,
                    flydsl_kernel.name,
                    ck_preshuffle,
                    dtype,
                )
                ret["flydsl us"] = avg_f
                ret["flydsl TFLOPS"] = m * n * k * 2 / avg_f / 1e6
                ret["flydsl TB/s"] = (x.nbytes + weight.nbytes) / avg_f / 1e6
                ret["flydsl err"] = checkAllclose(
                    a, f, msg="flydsl", catastrophic_check=True
                )

    return ret


@perftest(num_iters=TEST_NUM_ITERS)
def run_torch2(x, weight, x_scale, w_scale, dtype=dtypes.bf16):
    block_shape_n, block_shape_k = block_shape
    m, k = x.shape
    n = weight.shape[0]

    x_scale_ = eirp(x_scale, "m k -> m (k repeat)", repeat=block_shape_k)
    x_scale_ = x_scale_[:m, :k]

    w_scale_ = eirp(w_scale, "n k -> (n repeat) k", repeat=block_shape_n)
    w_scale_ = eirp(w_scale_, "n k -> n (k repeat)", repeat=block_shape_k)
    w_scale_ = w_scale_[:n, :k]

    x_ = x.to(x_scale.dtype) * x_scale_
    weight_ = weight.to(w_scale.dtype) * w_scale_

    out = F.linear(x_.to(dtypes.fp32), weight_.to(dtypes.fp32))
    return out.to(dtype)


@perftest(num_iters=TEST_NUM_ITERS)
def run_asm(x, weight, x_scale, w_scale, dtype=dtypes.bf16, kernel_name=None):
    m, _k = x.shape
    n, _ = weight.shape
    out = torch.empty((m, n), dtype=dtype, device=x.device)
    return aiter.gemm_a8w8_blockscale_bpreshuffle_asm(x, weight, out, x_scale, w_scale)


@perftest(num_iters=TEST_NUM_ITERS)
def run_flydsl(
    x, weight, x_scale, w_scale, kernel_name, preshuffle_b, dtype=dtypes.bf16
):
    m, _k = x.shape
    n, _ = weight.shape
    out = torch.empty((m, n), dtype=dtype, device=x.device)
    return gemm_a8w8_blockscale_flydsl(
        x, weight, x_scale, w_scale, out, {"kernelName": kernel_name}, preshuffle_b
    )


def test_splitk_correctness(m=4, n=2112, k=7168, dtype=dtypes.bf16, splitK=1):
    """Verify that splitK > 0 produces the same output as splitK=0 (within fp tolerance).

    split-K accumulates partial tiles via atomic_add, which changes the floating-point
    reduction order.  We therefore use a relaxed tolerance that matches the cumulative
    rounding error introduced by K-splitting.
    """
    block_shape_n, block_shape_k = block_shape
    scale_n = (n + block_shape_n - 1) // block_shape_n
    scale_k = (k + block_shape_k - 1) // block_shape_k

    x = (torch.rand((m, k), dtype=dtypes.fp32, device="cuda") / 10).to(dtypes.fp8)
    weight = (torch.rand((n, k), dtype=dtypes.fp32, device="cuda") / 10).to(dtypes.fp8)
    x_scale = torch.rand([m, scale_k], dtype=dtypes.fp32, device="cuda")
    w_scale = torch.rand([scale_n, scale_k], dtype=dtypes.fp32, device="cuda")

    # CK path (no preshuffle): compare splitK=0 vs splitK>0
    Y_base = torch.empty((m, n), dtype=dtype, device="cuda")
    Y_split = torch.empty((m, n), dtype=dtype, device="cuda")
    gemm_a8w8_blockscale_ck(x, weight, x_scale, w_scale, Y_base, splitK=0)
    gemm_a8w8_blockscale_ck(x, weight, x_scale, w_scale, Y_split, splitK=splitK)
    ck_err = checkAllclose(
        Y_base,
        Y_split,
        msg=f"ck splitK={splitK} vs splitK=0",
        rtol=1e-2,
        atol=1e-2,
        catastrophic_check=True,
    )

    # CKTile path (no preshuffle): compare splitK=0 vs splitK>0
    Y_base_tile = torch.empty((m, n), dtype=dtype, device="cuda")
    Y_split_tile = torch.empty((m, n), dtype=dtype, device="cuda")
    gemm_a8w8_blockscale_cktile(
        x, weight, x_scale, w_scale, Y_base_tile, False, splitK=0
    )
    gemm_a8w8_blockscale_cktile(
        x, weight, x_scale, w_scale, Y_split_tile, False, splitK=splitK
    )
    cktile_err = checkAllclose(
        Y_base_tile,
        Y_split_tile,
        msg=f"cktile splitK={splitK} vs splitK=0",
        rtol=1e-2,
        atol=1e-2,
        catastrophic_check=True,
    )

    print(
        f"test_splitk_correctness(m={m}, n={n}, k={k}, splitK={splitK}): "
        f"ck_err={ck_err:.4g}, cktile_err={cktile_err:.4g}"
    )
    assert ck_err < 0.05 and cktile_err < 0.05, (
        f"split-K mismatch (m={m}, n={n}, k={k}, splitK={splitK}): "
        f"ck_err={ck_err:.4g}, cktile_err={cktile_err:.4g}"
    )


def _decode_bound(ref, x, weight, x_scale, w_scale, dtype):
    """The calibrated element-wise bound: one output-dtype ulp of |ref| plus
    3.5e-4 of each element's RMS scale, against an fp64 reference."""
    n = weight.shape[0]
    block_n, block_k = block_shape
    xs = x_scale.to(torch.float64).repeat_interleave(block_k, dim=1)
    ws = (
        w_scale.to(torch.float64)
        .repeat_interleave(block_n, dim=0)[:n]
        .repeat_interleave(block_k, dim=1)
    )
    a = x.to(torch.float64) * xs
    w = weight.to(torch.float64) * ws
    rms = ((a * a) @ (w * w).T).sqrt()
    finfo = torch.finfo(dtype)
    return finfo.eps * ref.abs() + 3.5e-4 * rms + finfo.tiny * finfo.eps


def test_decode_gemm(m, n, k, dtype=dtypes.bf16, seed=0):
    """Small-M plain calls must run the FlyDSL decode kernel and be correct.

    The public op routes untuned plain FP32-blockscale BF16 calls with
    M <= 32, K <= 4096 on gfx950 to the decode kernel; the direct call pins
    the same result, so a silent fallback to another backend fails here.  The
    error bound is the calibrated one (one bf16 ulp plus 3.5e-4 of the
    element's RMS), not the default 1e-2 print-only check.
    """
    if get_gfx() != "gfx950":
        print(f"skip: FlyDSL decode is gfx950-only, got {get_gfx()}")
        return

    from aiter.ops.flydsl.gemm_a8w8_blockscale import (
        decode_supported,
        run_gemm_a8w8_blockscale_decode,
    )

    scale_n = (n + block_shape[0] - 1) // block_shape[0]
    scale_k = k // block_shape[1]
    generator = bench_init.make_generator(seed)
    x = bench_init.fill_fp8((m, k), "uniform", generator, dtype=dtypes.fp8)
    weight = bench_init.fill_fp8((n, k), "uniform", generator, dtype=dtypes.fp8)
    x_scale = fp4_utils.e8m0_to_f32(
        bench_init.fill_scale_e8m0((m, scale_k), "auto", generator)
    )
    w_scale = fp4_utils.e8m0_to_f32(
        bench_init.fill_scale_e8m0((scale_n, scale_k), "auto", generator)
    )

    ref, _ = run_torch(x, weight, x_scale, w_scale, dtype)
    # Pin the route even where CK splitK=0 and the decode kernel happen to be
    # bitwise equal: count the launcher's calls around the public op.
    from aiter.ops.flydsl import gemm_a8w8_blockscale as decode_mod

    calls = []
    orig_run = decode_mod.run_gemm_a8w8_blockscale_decode

    def counted(*args, **kwargs):
        calls.append(1)
        return orig_run(*args, **kwargs)

    decode_mod.run_gemm_a8w8_blockscale_decode = counted
    try:
        out = aiter.gemm_a8w8_blockscale(x, weight, x_scale, w_scale, dtype)
    finally:
        decode_mod.run_gemm_a8w8_blockscale_decode = orig_run
    assert calls, f"public op did not call the decode launcher at {(m, n, k)}"
    bound = _decode_bound(ref, x, weight, x_scale, w_scale, dtype)
    delta = (out.float() - ref.float()).abs()
    assert torch.isfinite(out).all(), f"decode m={m} n={n} k={k} produced non-finite"
    bad = int((delta > bound).sum())
    ratio = float((delta / bound).max())
    assert bad == 0, (
        f"decode m={m} n={n} k={k} outside the calibrated bound: "
        f"{bad}/{delta.numel()} elements, max ratio {ratio:.3f}"
    )
    direct = torch.empty_like(out)
    assert decode_supported(x, weight, direct, False), (m, n, k)
    run_gemm_a8w8_blockscale_decode(x, weight, x_scale, w_scale, direct)
    assert torch.equal(
        out, direct
    ), f"public op and direct decode disagree at {(m, n, k)}"
    print(f"test_decode_gemm(m={m}, n={n}, k={k}): ok")


def test_decode_gemm_bpreshuffle(m, n, k, dtype=dtypes.bf16, seed=0):
    """The SGLang route: preshuffled weight + physical [K/128, M] x_scale.

    The public bpreshuffle op routes untuned gfx950 BF16 small-M calls to the
    same decode kernel; the weight is shuffle_weight(..., (16, 16)) and the scale
    is the zero-copy ``(M, K/128)`` view (stride ``(1, M)``) of the
    ``[K/128, M]`` buffer SGLang's quantizer writes.  The fp64 bound and the
    direct-call equality pin both the layout and the route.
    """
    if get_gfx() != "gfx950":
        print(f"skip: FlyDSL decode is gfx950-only, got {get_gfx()}")
        return

    from aiter.ops.flydsl.gemm_a8w8_blockscale import (
        decode_supported,
        run_gemm_a8w8_blockscale_decode,
    )

    scale_n = (n + block_shape[0] - 1) // block_shape[0]
    scale_k = k // block_shape[1]
    generator = bench_init.make_generator(seed)
    x = bench_init.fill_fp8((m, k), "uniform", generator, dtype=dtypes.fp8)
    weight = bench_init.fill_fp8((n, k), "uniform", generator, dtype=dtypes.fp8)
    x_scale = fp4_utils.e8m0_to_f32(
        bench_init.fill_scale_e8m0((m, scale_k), "auto", generator)
    )
    w_scale = fp4_utils.e8m0_to_f32(
        bench_init.fill_scale_e8m0((scale_n, scale_k), "auto", generator)
    )
    weight_shuffled = shuffle_weight(weight, layout=(16, 16))
    # Four public spellings of the same physical [K/128, M] scale buffer:
    # SGLang's zero-copy (1, M) view, the bpreshuffle op's legacy contiguous
    # (M, K/128) bytes, the physical tensor itself, and the 1-D contiguous
    # view the fallback predicate also accepts.
    x_scale_physical = x_scale.t().contiguous()
    x_scale_view = x_scale_physical.t()
    x_scale_legacy = x_scale_physical.view(m, scale_k)
    x_scale_spellings = (
        ("sglang_view", x_scale_view),
        ("legacy_contiguous", x_scale_legacy),
        ("physical", x_scale_physical),
        ("flat", x_scale_physical.reshape(-1)),
    )

    ref, _ = run_torch(x, weight, x_scale, w_scale, dtype)
    from aiter.ops.flydsl import gemm_a8w8_blockscale as decode_mod

    calls = []
    orig_run = decode_mod.run_gemm_a8w8_blockscale_decode

    def counted(*args, **kwargs):
        calls.append(kwargs.get("preshuffle_b"))
        return orig_run(*args, **kwargs)

    bound = _decode_bound(ref, x, weight, x_scale, w_scale, dtype)
    decode_mod.run_gemm_a8w8_blockscale_decode = counted
    try:
        for spelling, x_scale_arg in x_scale_spellings:
            calls.clear()
            out = aiter.gemm_a8w8_blockscale_bpreshuffle(
                x, weight_shuffled, x_scale_arg, w_scale, dtype
            )
            assert (
                calls and calls[-1] is True
            ), f"public bpreshuffle op ({spelling}) did not call the decode launcher at {(m, n, k)}"
            delta = (out.float() - ref.float()).abs()
            assert torch.isfinite(
                out
            ).all(), f"decode bpreshuffle m={m} n={n} k={k} ({spelling}) non-finite"
            bad = int((delta > bound).sum())
            ratio = float((delta / bound).max())
            assert bad == 0, (
                f"decode bpreshuffle m={m} n={n} k={k} ({spelling}) outside the "
                f"calibrated bound: {bad}/{delta.numel()} elements, max ratio {ratio:.3f}"
            )
            direct = torch.empty_like(out)
            assert decode_supported(x, weight_shuffled, direct, True), (m, n, k)
            run_gemm_a8w8_blockscale_decode(
                x, weight_shuffled, x_scale_arg, w_scale, direct, preshuffle_b=True
            )
            assert torch.equal(
                out, direct
            ), f"public bpreshuffle op ({spelling}) and direct decode disagree at {(m, n, k)}"

        # A caller-owned buffer takes the same decode route and is returned.
        calls.clear()
        out_buf = torch.empty((m, n), dtype=dtype, device=x.device)
        returned = aiter.gemm_a8w8_blockscale_bpreshuffle(
            x, weight_shuffled, x_scale_view, w_scale, dtype, out=out_buf
        )
        assert returned is out_buf
        assert calls and calls[-1] is True, "out= did not take the decode route"
        delta = (out_buf.float() - ref.float()).abs()
        assert int((delta > bound).sum()) == 0, "out= decode result outside bound"
    finally:
        decode_mod.run_gemm_a8w8_blockscale_decode = orig_run
    print(f"test_decode_gemm_bpreshuffle(m={m}, n={n}, k={k}): ok")


def test_decode_gate_boundaries():
    """The decode route's gate: accept its edges and reject each neighbour."""
    if get_gfx() != "gfx950":
        print(f"skip: FlyDSL decode is gfx950-only, got {get_gfx()}")
        return

    from aiter.ops.flydsl.gemm_a8w8_blockscale import decode_supported

    # (M, N, K, preshuffle_b, expected).  M=32 and N=16/K=1024 are the gate's
    # own edges; every rejection is one step over exactly one gate.
    cases = [
        (32, 512, 4096, False, True),
        (24, 320, 4096, False, True),
        (17, 16, 1024, False, True),
        (33, 512, 4096, False, False),
        (8, 320, 4224, False, False),
        (8, 328, 2560, False, False),
        (8, 320, 512, False, False),
        (8, 320, 2560, True, True),
        (8, 320, 512, True, False),
        (17, 320, 2560, True, False),
        (8, 2048, 7168, True, True),
        (11, 2048, 7168, True, True),
        (12, 2048, 7168, True, False),
        (12, 2048, 2048, True, True),
    ]
    for m, n, k, ps, expected in cases:
        x = torch.empty((m, k), dtype=dtypes.fp8, device="cuda")
        weight = torch.empty((n, k), dtype=dtypes.fp8, device="cuda")
        out = torch.empty((m, n), dtype=dtypes.bf16, device="cuda")
        got = decode_supported(x, weight, out, ps)
        assert got == expected, f"decode_supported({m}, {n}, {k}, {ps})={got}"
    print(f"test_decode_gate_boundaries(): ok ({len(cases)} cases)")


parser = argparse.ArgumentParser(
    formatter_class=argparse.RawTextHelpFormatter,
    description="config input of test",
)
parser.add_argument(
    "-d",
    "--dtype",
    type=dtypes.str2Dtype,
    choices=[dtypes.d_dtypes["bf16"]],
    nargs="*",
    default=[dtypes.d_dtypes["bf16"]],
    metavar="{bf16}",
    help="""Data type.
    e.g.: -d bf16""",
)
parser.add_argument(
    "-m",
    type=int,
    nargs="*",
    default=[
        1,
        2,
        4,
        8,
        16,
        32,
        64,
        96,
        128,
        160,
        192,
        224,
        256,
        288,
        320,
        352,
        384,
        416,
        448,
        480,
        512,
        1024,
        2048,
        4096,
        6144,
        8192,
        10240,
    ],
    help="""M of mnk.
    e.g.: -m 32""",
)
parser.add_argument(
    "-nk",
    type=dtypes.str2tuple,
    nargs="*",
    default=[
        (24576, 1536),
        # (32768, 512),
        # (7168, 16384),
        # (36864, 7168),
    ],
    help="""N&K of mnk.
    e.g.: -nk 24576,1536""",
)
parser.add_argument(
    "--data-init",
    dest="data_init",
    nargs="+",
    choices=bench_init.DATA_DISTS,
    default=None,
    help="DATA initialization distribution(s), paired position-wise with "
    "--scale-init (length-1 broadcasts). Default: constant uniform",
)
parser.add_argument(
    "--scale-init",
    dest="scale_init",
    nargs="+",
    choices=bench_init.E8M0_SCALE_DISTS,
    default=None,
    help="E8M0 SCALE initialization distribution(s), paired position-wise "
    "with --data-init (length-1 broadcasts). Default: constant auto",
)
parser.add_argument(
    "--seed",
    type=int,
    default=0,
    help="RNG seed for input, weight, and scales (default: 0)",
)
parser.add_argument(
    "--ck_preshuffle",
    type=dtypes.str2bool,
    nargs="*",
    default=None,
    help="""weight ck_preshuffle or not.
    e.g.: --ck_preshuffle True
        or --ck_preshuffle False
    """,
)
parser.add_argument(
    "--flydsl",
    action="store_true",
    help="use flydsl fp8 e8m0 scale path (requires --ck_preshuffle True)",
)
parser.add_argument(
    "--apre",
    type=dtypes.str2bool,
    nargs="*",
    default=[False],
    help="""also measure the FlyDSL A-preshuffle candidate (requires --flydsl
    --ck_preshuffle True). Odd M is padded to M+1 rows for A only.
    Sweeps like --ck_preshuffle.
    e.g.: --apre True
        or --apre True False""",
)
parser.add_argument(
    "--w-scale-block",
    dest="w_scale_block",
    choices=["128x128", "32x32"],
    default="128x128",
    help="""Weight scale block. 32x32 runs native E8M0 group32 scales (1x32
    row-major x_scale) on the preshuffled weight.
    e.g.: --w-scale-block 32x32""",
)
parser.add_argument(
    "--csv",
    type=str,
    default=None,
    help="""CSV file containing M, N, K columns (one shape per row).
    e.g.: --csv shapes.csv""",
)
parser.add_argument(
    "--table",
    action="store_true",
    help="""Also print the summary as a human-readable table.
    The default output is the single-line JSON record.""",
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

args = parser.parse_args()

data_init_list = args.data_init or ["constant", "uniform"]
scale_init_list = args.scale_init or ["constant", "auto"]
if len(data_init_list) == 1:
    data_init_list *= len(scale_init_list)
if len(scale_init_list) == 1:
    scale_init_list *= len(data_init_list)
if len(data_init_list) != len(scale_init_list):
    parser.error(
        "--data-init and --scale-init must have equal length "
        "(or length 1 to broadcast)"
    )
init_pairs = list(zip(data_init_list, scale_init_list))

if args.ck_preshuffle is None:
    args.ck_preshuffle = (
        [True] if args.flydsl or args.w_scale_block == "32x32" else [True, False]
    )
l_preshuffle = (
    args.ck_preshuffle if isinstance(args.ck_preshuffle, list) else [args.ck_preshuffle]
)
l_apre = args.apre if isinstance(args.apre, list) else [args.apre]
if args.w_scale_block == "32x32" and (False in l_preshuffle or True in l_apre):
    parser.error("--w-scale-block 32x32 needs --ck_preshuffle True and no --apre")
if args.w_scale_block == "32x32" and get_gfx() not in (
    "gfx950",
    "gfx1250",
    "gfx1250-strict",
):
    print(f"skip: native 32x32 E8M0 preshuffle is unsupported on {get_gfx()}")
    sys.exit(0)

print("\nRunning small-M decode checks ...")
for m, n, k in [
    (1, 3584, 2560),
    (8, 4096, 2560),
    (16, 3584, 2560),
    (17, 320, 2560),
    (32, 320, 4096),
    (8, 320, 2560),
    (2, 2560, 1536),
    # A short N grid reaches the 16-wave (1024-thread) specialization.
    (1, 256, 4096),
    # The 32-row occupancy cases: decode_k_waves() caps a 32-row tile at four
    # K-waves even when the K/128 divisor asks for more.  These assert the
    # 4-wave (256-thread) specialization launches and computes the right
    # result.  All three are untuned, so the configuration-first gate routes
    # them.
    (24, 320, 4096),
    (24, 288, 4096),
    (32, 512, 3584),
]:
    test_decode_gemm(m=m, n=n, k=k)
# Untuned preshuffled shapes: a tuned row keeps its kernel.
for m, n, k in [
    (8, 2048, 6144),
    (4, 6144, 3072),
    (16, 6144, 6144),
    (6, 1536, 4096),
]:
    test_decode_gemm_bpreshuffle(m=m, n=n, k=k)
test_decode_gate_boundaries()


df = []
if args.csv is not None:
    if not os.path.exists(args.csv):
        raise FileNotFoundError(f"CSV file not found: {args.csv}")
    shapes_df = pd.read_csv(args.csv)
    print(f"Loaded {len(shapes_df)} shapes from {args.csv}", flush=True)
    for dtype in args.dtype:
        for preshuffle in l_preshuffle:
            for data_init, scale_init in init_pairs:
                for apre in l_apre:
                    for _, row in shapes_df.iterrows():
                        ret = test_gemm(
                            dtype,
                            int(row["M"]),
                            int(row["N"]),
                            int(row["K"]),
                            ck_preshuffle=preshuffle,
                            use_flydsl=args.flydsl,
                            data_init=data_init,
                            scale_init=scale_init,
                            seed=args.seed,
                            apre=apre,
                            w_scale_block=args.w_scale_block,
                        )
                        df.append(ret)
else:
    for dtype in args.dtype:
        for m in args.m:
            for n, k in args.nk:
                for ck_p in l_preshuffle:
                    for apre in l_apre:
                        for data_init, scale_init in init_pairs:
                            ret = test_gemm(
                                dtype,
                                m,
                                n,
                                k,
                                ck_preshuffle=ck_p,
                                use_flydsl=args.flydsl,
                                data_init=data_init,
                                scale_init=scale_init,
                                seed=args.seed,
                                apre=apre,
                                w_scale_block=args.w_scale_block,
                            )
                            df.append(ret)

df = pd.DataFrame([row for row in df if row is not None])
print_json_table("gemm_a8w8_blockscale summary", df)
if args.table and not df.empty:
    print("\n" + "=" * 150)
    print("COMPLETE PERFORMANCE SUMMARY (All Columns)")
    print("=" * 150)
    print(df.to_string(index=False))
    print("=" * 150)

# Correctness check: verify split-K produces matching results
print("\nRunning split-K correctness checks ...")
for splitK in [1, 2]:
    test_splitk_correctness(m=4, n=512, k=16384, splitK=splitK)
# Two K loops per split for the default CK-Tile tile, the shortest split it runs.
for m, n, k, splitK in [(8, 256, 512, 1), (8, 256, 1024, 2), (32, 512, 2048, 3)]:
    test_splitk_correctness(m=m, n=n, k=k, splitK=splitK)

# Save results from benchmarks
if args.output:
    os.makedirs(args.output, exist_ok=True)
    if args.csv:
        csv_filename = os.path.basename(args.csv).replace(".csv", f"_{args.suffix}.csv")
    else:
        csv_filename = f"gemm_a8w8_blockscale_{args.suffix}.csv"
    out_path = os.path.join(args.output, csv_filename)
    df.to_csv(out_path, index=False)
    print(f"Saved results to: {out_path}")
