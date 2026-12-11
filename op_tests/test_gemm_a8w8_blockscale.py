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
# (M, N, K) of the FlyDSL 1-wave correctness checks, each run on plain and
# preshuffled B. All launch at most 256 workgroups per tile, where the wrapper
# raises the lookahead of the 16x64 and larger tiles.
ONE_WAVE_CHECK_SHAPES = (
    # 56 K steps: every tile runs its runtime K loop, plain B with A scales
    # loaded four steps at a time.
    (16, 4096, 7168),
    # 25 K steps (a last A-scale group of one step) with the K loop on some
    # tiles and without on the others, several m-blocks, a partial column tile.
    (64, 4080, 3200),
    # 2 K steps (no whole A-scale group): non-temporal loads of plain B, a
    # lookahead that covers all of K.
    (1, 2048, 256),
    # 7 K steps: a last A-scale group of three steps, the most loads per step
    # on plain B, where the 64x32 tile holds one step less in flight.
    (64, 4096, 896),
)
ONE_WAVE_TOL_ERR_RATIO = 0.001  # share of elements outside rtol = atol = 1e-2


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

        # FlyDSL blockscale runs on gfx950 with FP32 scales, on shapes a tile fits:
        # the 8-wave 256x256 kernel, and the 1-wave tiles for small and medium M
        # (every fitting tile is checked, the fastest one is reported).
        if get_gfx() == "gfx950":
            from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
                kernel_is_candidate,
                kernels_list,
            )

            best_1w = None
            err_1w = 0.0
            for flydsl_kernel in kernels_list.values():
                if flydsl_kernel.preshuffle_b != ck_preshuffle or not (
                    kernel_is_candidate(flydsl_kernel, m, n, k, get_gfx())
                ):
                    continue
                tile = f"{16 * flydsl_kernel.rt}x{16 * flydsl_kernel.ni}"
                f, avg_f = run_flydsl(
                    x,
                    gemm_weight,
                    gemm_x_scale,
                    w_scale,
                    flydsl_kernel.name,
                    ck_preshuffle,
                    dtype,
                )
                err_f = checkAllclose(
                    a,
                    f,
                    msg=f"flydsl {flydsl_kernel.waves}w {tile}",
                    catastrophic_check=True,
                )
                if flydsl_kernel.waves == 8:
                    ret["flydsl us"] = avg_f
                    ret["flydsl TFLOPS"] = m * n * k * 2 / avg_f / 1e6
                    ret["flydsl TB/s"] = (x.nbytes + weight.nbytes) / avg_f / 1e6
                    ret["flydsl err"] = err_f
                else:
                    err_1w = max(err_1w, err_f)
                    if best_1w is None or avg_f < best_1w[0]:
                        best_1w = (avg_f, tile)
            if best_1w is not None:
                ret["flydsl 1w us"] = best_1w[0]
                ret["flydsl 1w tile"] = best_1w[1]
                ret["flydsl 1w TB/s"] = (x.nbytes + weight.nbytes) / best_1w[0] / 1e6
                ret["flydsl 1w err"] = err_1w
                ret["flydsl 1w/ck"] = best_1w[0] / avg_b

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


def test_1wave_correctness(m, n, k, preshuffle_b, dtype=dtypes.bf16):
    """Check every FlyDSL 1-wave tile that fits (m, n, k) against the torch reference.

    The benchmark's default (N, K) launches more workgroups than CUs and has 12
    K steps, so it leaves out what the 1-wave wrapper and kernel do on other
    shapes: the lookahead chosen by grid size, the runtime K loop over groups of
    four A scales on plain B, a last group that would pass K, and the
    non-temporal B loads of short K. The operands are positive, so a K step
    that is dropped or scaled by another step's scales is outside the tolerance.
    """
    from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
        ONE_WAVE_TILES,
        kernel_fits_shape,
        kernels_list,
    )

    block_shape_n, block_shape_k = block_shape
    scale_n = (n + block_shape_n - 1) // block_shape_n
    scale_k = (k + block_shape_k - 1) // block_shape_k
    x = (torch.rand((m, k), dtype=dtypes.fp32, device="cuda") / 10).to(dtypes.fp8)
    weight = (torch.rand((n, k), dtype=dtypes.fp32, device="cuda") / 10).to(dtypes.fp8)
    x_scale = torch.rand([m, scale_k], dtype=dtypes.fp32, device="cuda")
    w_scale = torch.rand([scale_n, scale_k], dtype=dtypes.fp32, device="cuda")
    ref, _ = run_torch(x, weight, x_scale, w_scale, dtype)
    if preshuffle_b:
        # The bpreshuffle entry takes B in the (16, 16) layout and the bytes of
        # the transposed A scale.
        weight = shuffle_weight(weight, layout=(16, 16))
        x_scale = x_scale.transpose(0, 1).contiguous().view(*x_scale.shape)

    errs = {}
    for ki in kernels_list.values():
        if ki.waves != 1 or ki.preshuffle_b != preshuffle_b:
            continue
        if not kernel_fits_shape(ki, m, n, k, get_gfx()):
            continue
        out = torch.empty((m, n), dtype=dtype, device="cuda")
        gemm_a8w8_blockscale_flydsl(
            x, weight, x_scale, w_scale, out, {"kernelName": ki.name}, preshuffle_b
        )
        tile = f"{16 * ki.rt}x{16 * ki.ni}"
        errs[tile] = checkAllclose(
            ref, out, msg=f"flydsl 1w {tile} ps{int(preshuffle_b)}"
        )
    print(
        f"test_1wave_correctness(m={m}, n={n}, k={k}, "
        f"preshuffle_b={preshuffle_b}): {errs}"
    )
    # every tile of the tune space fits the shapes of this test
    assert len(errs) == len(ONE_WAVE_TILES), f"1-wave tiles checked: {sorted(errs)}"
    bad = {tile: err for tile, err in errs.items() if err > ONE_WAVE_TOL_ERR_RATIO}
    assert not bad, f"1-wave mismatch (m={m}, n={n}, k={k}, ps={preshuffle_b}): {bad}"


def test_1wave_lookahead_bound():
    """Check that no 1-wave kernel the wrapper compiles passes the vmcnt counter.

    ``s_waitcnt`` counts at most 63 outstanding loads. For every tile, B layout,
    K up to 64 steps and both sides of the 256-workgroup rule, count the loads
    the kernel keeps in flight at the wrapper's lookahead. No GPU launch.
    """
    from aiter.ops.flydsl.gemm_a8w8_blockscale import _lookahead_1wave
    from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
        kernels_list,
    )
    from aiter.ops.flydsl.kernels.gemm_a8w8_blockscale_1wave import (
        VMCNT_MAX,
        default_lookahead,
        loads_in_flight,
    )

    over = {}
    checked = 0
    for ki in kernels_list.values():
        if ki.waves != 1:
            continue
        for steps in range(1, 65):
            for n, n_mb in ((64, 1), (4096, 1), (4096, 64)):
                k = 128 * steps
                la = _lookahead_1wave(ki, n_mb, n, k)
                if la is None:
                    la = default_lookahead(ki.rt, ki.ni)
                loads = loads_in_flight(ki.rt, ki.ni, k, ki.preshuffle_b, la)
                checked += 1
                if loads > VMCNT_MAX:
                    over[(ki.name, n, n_mb, k, la)] = loads
    print(f"test_1wave_lookahead_bound: {checked} kernels, over the counter: {over}")
    assert checked and not over, f"1-wave loads in flight > {VMCNT_MAX}: {over}"


def test_1wave_lookahead_host_cost():
    """Check that the wrapper counts the loads in flight once per kernel.

    The count walks every K step in Python; the wrapper asks for the lookahead
    on each call, ahead of the compiled-kernel lookup, so a repeated call must
    not count again. No GPU launch.
    """
    import aiter.ops.flydsl.kernels.gemm_a8w8_blockscale_1wave as kernel_1wave
    from aiter.ops.flydsl.gemm_a8w8_blockscale import _lookahead_1wave
    from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
        kernels_list,
    )

    count = kernel_1wave.loads_in_flight
    calls = []

    def counting(*args):
        calls.append(args)
        return count(*args)

    kernel_1wave.loads_in_flight = counting
    try:
        repeated = {}
        for ki in kernels_list.values():
            if ki.waves != 1:
                continue
            # K past the 64 steps of test_1wave_lookahead_bound, so the first
            # call here has to count.
            for k in (128 * 125, 128 * 127):
                first = _lookahead_1wave(ki, 1, 512, k)
                seen = len(calls)
                again = _lookahead_1wave(ki, 1, 512, k)
                if len(calls) != seen or again != first:
                    repeated[(ki.name, k)] = (first, again, len(calls) - seen)
    finally:
        kernel_1wave.loads_in_flight = count
    print(f"test_1wave_lookahead_host_cost: {len(calls)} counts, repeated: {repeated}")
    assert calls, "the wrapper never counted the loads in flight"
    assert not repeated, f"loads in flight counted again on a repeated call: {repeated}"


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

# Correctness check: the 1-wave FlyDSL tiles on the shapes the benchmark's
# default (N, K) does not reach (see test_1wave_correctness).
if get_gfx() == "gfx950":
    print("\nRunning FlyDSL 1-wave correctness checks ...")
    test_1wave_lookahead_bound()
    test_1wave_lookahead_host_cost()
    for m, n, k in ONE_WAVE_CHECK_SHAPES:
        for preshuffle_b in (False, True):
            test_1wave_correctness(m, n, k, preshuffle_b)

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
