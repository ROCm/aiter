# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import os
import sys
import threading
from unittest import mock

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
    gemm_a8w8_blockscale_bpreshuffle_cktile,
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
        # The routed op reaches CK-Tile only via tuned rows; check its default kernel.
        b_cktile = gemm_a8w8_blockscale_bpreshuffle_cktile(
            x, gemm_weight, x_scale_strided, w_scale, torch.empty_like(a)
        )
        checkAllclose(
            a,
            b_cktile,
            msg="cktile strided x_scale",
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

        # FlyDSL blockscale runs with FP32 scales, on shapes its tile fits: IDs 0/1
        # on gfx950, IDs 2/3 on gfx942.
        if get_gfx() in ("gfx942", "gfx950"):
            from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
                kernel_fits_shape,
                kernelInstance,
            )

            flydsl_kernel = kernelInstance(ck_preshuffle, get_gfx())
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
                if not ck_preshuffle:
                    f_padded, _ = run_flydsl(
                        x,
                        F.pad(weight, (0, 256))[:, :k],
                        gemm_x_scale,
                        w_scale,
                        flydsl_kernel.name,
                        ck_preshuffle,
                        dtype,
                    )
                    assert torch.equal(f_padded, f), "flydsl: padded weight rows"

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


def test_flydsl_padded_weight_rows(n, k, m=256):
    """The gfx942 kernel gets a padded weight itself, not a copy, and gives the
    same bits as for the contiguous weight."""
    from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
        kernelInstance,
    )
    from aiter.ops.flydsl.kernels import tensor_shim

    scale_n = (n + block_shape[0] - 1) // block_shape[0]
    scale_k = (k + block_shape[1] - 1) // block_shape[1]
    torch.manual_seed(0)
    x = (torch.randn((m, k), device="cuda") / 4).to(dtypes.fp8)
    weight = (torch.randn((n, k), device="cuda") / 4).to(dtypes.fp8)
    x_scale = torch.rand([m, scale_k], dtype=dtypes.fp32, device="cuda") + 0.5
    w_scale = torch.rand([scale_n, scale_k], dtype=dtypes.fp32, device="cuda") + 0.5
    config = {"kernelName": kernelInstance(False, "gfx942").name}

    def run(w):
        out = torch.empty((m, n), dtype=dtypes.bf16, device="cuda")
        with mock.patch.object(
            tensor_shim, "_run_compiled", wraps=tensor_shim._run_compiled
        ) as launch:
            gemm_a8w8_blockscale_flydsl(x, w, x_scale, w_scale, out, config, False)
        launch.assert_called_once()
        _exe, _x, launched_weight, *_ = launch.call_args.args
        return out, launched_weight

    contiguous, _ = run(weight)
    reference, _ = run_torch(x, weight, x_scale, w_scale)
    checkAllclose(
        reference, contiguous, msg="flydsl contiguous", catastrophic_check=True
    )

    padded_weight = F.pad(weight, (0, 256))[:, :k]
    padded, launched = run(padded_weight)
    assert (
        launched.data_ptr() == padded_weight.data_ptr()
    ), f"N={n} K={k}: padded weight copied before the launch"
    assert launched.stride() == (k + 256, 1), f"N={n} K={k}: {launched.stride()}"
    assert torch.equal(
        padded.view(torch.int16), contiguous.view(torch.int16)
    ), f"N={n} K={k}: padded weight rows"


def test_splitk_deterministic(
    m,
    n,
    k,
    splitK,
    backend,
    kernel_name,
    preshuffle_b=False,
    repeats=20,
    ref_kernel_name=None,
):
    """A tuned split-K kernel gives the same bits on every call.

    With more than two K batches the partials are reduced in K order instead of
    added atomically into the output, whose result depends on arrival order.
    `ref_kernel_name` (default: `kernel_name`) is the splitK=0 reference.
    """
    scale_n = (n + block_shape[0] - 1) // block_shape[0]
    scale_k = (k + block_shape[1] - 1) // block_shape[1]
    torch.manual_seed(0)
    x = (torch.randn((m, k), device="cuda") / 4).to(dtypes.fp8)
    weight = (torch.randn((n, k), device="cuda") / 4).to(dtypes.fp8)
    x_scale = torch.rand([m, scale_k], dtype=dtypes.fp32, device="cuda") + 0.5
    w_scale = torch.rand([scale_n, scale_k], dtype=dtypes.fp32, device="cuda") + 0.5
    if preshuffle_b:
        weight = shuffle_weight(weight, layout=(16, 16))
        x_scale = x_scale.transpose(0, 1).contiguous().view(*x_scale.shape)

    def run(split, name=kernel_name):
        out = torch.empty((m, n), dtype=dtypes.bf16, device="cuda")
        if backend == "cktile":
            return gemm_a8w8_blockscale_cktile(
                x, weight, x_scale, w_scale, out, preshuffle_b, split, name
            )
        return gemm_a8w8_blockscale_ck(x, weight, x_scale, w_scale, out, split, name)

    first = run(splitK)
    mismatches = sum(not torch.equal(run(splitK), first) for _ in range(repeats))
    err = checkAllclose(
        run(0, ref_kernel_name or kernel_name),
        first,
        msg=f"{backend} splitK={splitK} vs splitK=0",
        rtol=1e-2,
        atol=1e-2,
        catastrophic_check=True,
    )
    print(
        f"test_splitk_deterministic(m={m}, n={n}, k={k}, splitK={splitK}, "
        f"{backend}, preshuffle_b={preshuffle_b}): "
        f"mismatching calls={mismatches}/{repeats}, err={err:.4g}"
    )
    assert mismatches == 0, (
        f"{backend} {kernel_name} splitK={splitK} (m={m}, n={n}, k={k}) differed "
        f"from its first output on {mismatches}/{repeats} calls"
    )
    assert err < 0.05


def test_splitk_concurrent_graphs(m, n, k, splitK, kernel_name, calls=8, replays=50):
    """Graphs captured on one stream and replayed concurrently match eager.

    PyTorch captures every graph on its default capture stream. The fused
    split-K kernel counts arrivals per output tile, so two graphs that share
    counters corrupt each other when their replays overlap.
    """
    scale_n = (n + block_shape[0] - 1) // block_shape[0]
    scale_k = (k + block_shape[1] - 1) // block_shape[1]

    def make_run(seed):
        torch.manual_seed(seed)
        x = (torch.randn((m, k), device="cuda") / 4).to(dtypes.fp8)
        weight = (torch.randn((n, k), device="cuda") / 4).to(dtypes.fp8)
        x_scale = torch.rand([m, scale_k], dtype=dtypes.fp32, device="cuda") + 0.5
        w_scale = torch.rand([scale_n, scale_k], dtype=dtypes.fp32, device="cuda") + 0.5

        def run():
            out = torch.empty((m, n), dtype=dtypes.bf16, device="cuda")
            return gemm_a8w8_blockscale_ck(
                x, weight, x_scale, w_scale, out, splitK, kernel_name
            )

        return run

    runs = [make_run(seed) for seed in (0, 1)]
    refs = [run().clone() for run in runs]
    graphs = []
    for run in runs:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs = [run() for _ in range(calls)]
        graphs.append((graph, outs))
    torch.cuda.synchronize()

    mismatches = [0, 0]

    def replay(i):
        stream = torch.cuda.Stream()
        graph, outs = graphs[i]
        with torch.cuda.stream(stream):
            for _ in range(replays):
                graph.replay()
                stream.synchronize()
                mismatches[i] += sum(not torch.equal(o, refs[i]) for o in outs)

    threads = [threading.Thread(target=replay, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(
        f"test_splitk_concurrent_graphs(m={m}, n={n}, k={k}, splitK={splitK}): "
        f"mismatching outputs={sum(mismatches)}/{2 * calls * replays}"
    )
    assert sum(mismatches) == 0, (
        f"{kernel_name} splitK={splitK} (m={m}, n={n}, k={k}): "
        f"{sum(mismatches)} outputs of concurrently replayed graphs differ from eager"
    )


def test_blockscale_batch_invariance(n, k):
    """Check shared FP8 GEMM rows for bitwise equality as M varies at fixed N and K."""
    torch.manual_seed(352)
    max_m = 2048

    def quantize(rows, block_rows):
        blocks = torch.randn(
            rows // block_rows, block_rows, k // 128, 128, device="cuda"
        )
        # Heavy tails expose 16x16 vs 32x32 MFMA rounding differences even
        # in the 64 rows shared across the tile switch.
        blocks = blocks * torch.exp(2 * torch.randn_like(blocks))
        scales = blocks.abs().amax((1, 3)) / torch.finfo(dtypes.fp8).max
        q = (blocks / scales[:, None, :, None]).to(dtypes.fp8)
        return q.reshape(rows, k), scales

    x, xs = quantize(max_m, 1)
    weight, ws = quantize(n, 128)

    def run(m):
        return aiter.gemm_a8w8_blockscale(
            x[:m], weight, xs[:m], ws, dtypes.bf16, deterministic=True
        )

    # Include both sides of the BM=16 -> 32 crossover and partial tiles.
    full = run(max_m)
    for m in (1, 8, 16, 24, 64, 65, 96, 128, 144, 145, 152, 256, 512, 1024, 2047):
        assert torch.equal(
            run(m).view(torch.int16), full[:m].view(torch.int16)
        ), f"batch-dependent output: M={m} vs {max_m}, N={n}, K={k}"

    # Keep the same values but give CK non-unit inner strides on both
    # matrices and scales. The raw weight bytes still encode native FNUZ.
    def strided(t):
        buf = torch.empty((*t.shape, 2), device=t.device, dtype=t.dtype)
        return buf[..., 0].copy_(t)

    actual = aiter.gemm_a8w8_blockscale(
        strided(x),
        strided(weight.view(torch.uint8)),
        strided(xs),
        strided(ws),
        deterministic=True,
    )
    assert torch.equal(actual.view(torch.int16), full.view(torch.int16))

    # Compare to an independent FP64 reference, without first rounding to BF16.
    x64 = x.float().double() * xs.double().repeat_interleave(128, 1)
    w64 = weight.float().double() * ws.double().repeat_interleave(
        128, 0
    ).repeat_interleave(128, 1)
    ref = x64 @ w64.T
    unsplit = gemm_a8w8_blockscale_ck(
        x, weight, xs, ws, torch.empty_like(full), splitK=0
    )
    err = (full - ref).square().mean().sqrt()
    baseline = (unsplit - ref).square().mean().sqrt()
    print(
        f"batch invariance N={n} K={k}: FP64 RMSE={err.item():.8g}, splitK=0 RMSE={baseline.item():.8g}"
    )
    assert err <= baseline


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


def main():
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
        args.ck_preshuffle
        if isinstance(args.ck_preshuffle, list)
        else [args.ck_preshuffle]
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

    if get_gfx() == "gfx942":
        for n, k in ((2048, 3072), (5120, 2048), (1024, 1024)):
            test_blockscale_batch_invariance(n, k)
        # One of the shapes whose padded weight rows are read in place.
        test_gemm(dtypes.bf16, 256, 4096, 4096, ck_preshuffle=False)
        for n, k in ((4096, 4096), (576, 7168)):
            test_flydsl_padded_weight_rows(n, k)

    if get_gfx() == "gfx950":
        print("\nRunning split-K determinism checks ...")
        _ck16x64 = "a8w8_blockscale_1x128x128_256x16x64x256_16x16_16x16_1x1_16x16x1_16x16x1_1x16x1x16_4_1x1_intrawave_v1"
        _ck16x128 = "a8w8_blockscale_1x128x128_256x16x128x256_16x16_16x16_1x2_16x16x1_16x16x1_1x16x1x16_8_1x2_intrawave_v1"
        _ck16x64k128 = "a8w8_blockscale_1x128x128_256x16x64x128_8x16_16x16_1x1_16x16x1_8x32x1_1x16x1x16_4_1x1_intrawave_v1"
        _ck_v3 = "a8w8_blockscale_1x128x128_256x128x128x128_16x16_32x32_2x2_8x32x1_8x32x1_1x32x1x8_8_1x1_intrawave_v3"
        _tile4w = "a8w8_blockscale_cktile_32x128x128_1x4x1_16x16x64_intrawave_0x1x0_4"
        _tile8w = "a8w8_blockscale_cktile_192x256x128_4x2x1_16x16x128_intrawave_0x1x0_1"
        # (M, N, K, splitK, backend, kernel): tuned gfx950 split-K rows plus a v3
        # pipeline and an 8-wave CK-Tile kernel.
        for m, n, k, splitK, backend, kernel_name in [
            (1, 8192, 3072, 2, "ck", _ck16x128),
            (6, 8192, 3072, 3, "ck", _ck16x64k128),
            (1, 2048, 3072, 2, "ck", _ck16x64),
            (64, 3072, 4096, 3, "ck", _ck16x64),
            (64, 2048, 3072, 2, "ck", _ck_v3),
            (6, 2048, 3072, 3, "cktile", _tile4w),
            (16, 2048, 3072, 3, "cktile", _tile4w),
            (64, 2048, 3072, 2, "cktile", _tile8w),
            (64, 2048, 3072, 3, "cktile", _tile8w),
        ]:
            test_splitk_deterministic(m, n, k, splitK, backend, kernel_name)
        # Preshuffled B: the CK-Tile K batches add into zeroed workspace slices.
        test_splitk_deterministic(16, 2048, 3072, 2, "cktile", _tile4w, True)
        test_splitk_concurrent_graphs(16, 34816, 5120, 2, _ck16x64)
        # Slice-K kernels of tuned rows against a CK splitK=0 kernel.
        for m, n, k, kernel_name in [
            (1, 2048, 3072, "a8w8_blockscale_slicek_16x16x128_16w_u2_ks1"),
            (8, 2624, 6144, "a8w8_blockscale_slicek_16x16x128_16w_u4_ks1"),
            (40, 2048, 2048, "a8w8_blockscale_slicek_16x32x128_8w_u2_ks1"),
            (80, 3072, 3072, "a8w8_blockscale_slicek_16x64x128_16w_u2_ks1"),
            (72, 2048, 2048, "a8w8_blockscale_slicek_32x32x128_16w_u2_ks1"),
        ]:
            test_splitk_deterministic(
                m, n, k, 0, "ck", kernel_name, repeats=100, ref_kernel_name=_ck16x64
            )

    # Save results from benchmarks
    if args.output:
        os.makedirs(args.output, exist_ok=True)
        if args.csv:
            csv_filename = os.path.basename(args.csv).replace(
                ".csv", f"_{args.suffix}.csv"
            )
        else:
            csv_filename = f"gemm_a8w8_blockscale_{args.suffix}.csv"
        out_path = os.path.join(args.output, csv_filename)
        df.to_csv(out_path, index=False)
        print(f"Saved results to: {out_path}")


if __name__ == "__main__":
    main()
