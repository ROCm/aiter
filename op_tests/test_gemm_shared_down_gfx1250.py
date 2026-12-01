# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Compare separate routed/shared down GEMMs with their single-launch variant."""

import argparse
import functools
import inspect
import itertools

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.shuffle import shuffle_scale_n32k4, shuffle_weight
from aiter.test_common import benchmark, checkAllclose, run_perftest
from op_tests.test_gemm_a8w8_mxfp8_bpreshuffle import run_torch


def _launch_args(launcher, **kwargs):
    """Materialize defaults too: compiled handles require the complete ABI."""
    args = inspect.signature(launcher.func).bind(**kwargs)
    args.apply_defaults()
    return args.args


def _fp4_values(packed):
    lut = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=packed.device,
    )
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).long()
    return lut[codes].flatten(-2)


@benchmark()
def test_shared_down(
    m,
    n,
    k,
    init,
    cluster_m=1,
    cluster_n=1,
    shared_experts=1,
    routed_format="a4w4",
):
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.gemm_a8w8_gfx1250 import launch_gemm_a8w8
    from aiter.ops.flydsl.kernels.mxfp4_preshuffle_gfx1250_tdm import (
        launch_gemm_a8w4_tdm,
    )
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, ptr_arg

    ptr_arg = functools.partial(ptr_arg, dtype=fx.Int32)
    torch.manual_seed(0)
    device = torch.device("cuda")
    stream = fx.Stream(torch.cuda.current_stream().cuda_stream)
    rm, rk, tn, tk = 64, ((k + 255) // 256) * 256, 128, 256
    tm = max(32, 1 << (m - 1).bit_length())

    def fp8(shape):
        value = torch.ones(shape, device=device)
        if init == "random":
            value.normal_()
        return value.to(dtypes.fp8)

    def scales(shape):
        return (
            torch.randint(125, 129, shape, dtype=torch.uint8, device=device)
            if init == "random"
            else torch.full(shape, 127, dtype=torch.uint8, device=device)
        )

    def fp4(shape):
        return (
            torch.randint(0, 256, shape, dtype=torch.uint8, device=device)
            if init == "random"
            else torch.full(shape, 0x22, dtype=torch.uint8, device=device)
        )

    a, w = fp8((shared_experts, m, k)), fp8((shared_experts, n, k))
    sa = scales((shared_experts, m, k // 32))
    sw = scales((shared_experts, n // 32, k // 32))
    w_shuffled = shuffle_weight(w, layout=(16, 16))
    ra = fp4((rm, rk // 2)) if routed_format == "a4w4" else fp8((rm, rk))
    rw = fp4((n, rk // 2))
    rsa, rsw = scales((rm, rk // 32)), scales((n, rk // 32))
    rw_shuffled = shuffle_weight(rw, layout=(16, 16))
    rsw_shuffled = shuffle_scale_n32k4(rsw, experts_cnt=1)
    tile_map = torch.tensor([rm], device=device, dtype=torch.int32)
    baseline = [
        torch.full((rm, n), float("nan"), device=device, dtype=dtypes.bf16),
        torch.full(
            (shared_experts, m, n), float("nan"), device=device, dtype=dtypes.bf16
        ),
    ]
    fused = [torch.full_like(t, float("nan")) for t in baseline]
    common = {
        "arg_a": ptr_arg(ra),
        "arg_b": ptr_arg(rw_shuffled),
        "arg_scale_a": ptr_arg(rsa),
        "arg_scale_b": ptr_arg(rsw_shuffled),
        "i32_m": rm,
        "stream": stream,
        "N": n,
        "K": rk,
        "tile_m": 32,
        "tile_n": tn,
        "tile_k": tk,
        "m_warp": 2,
        "n_warp": 2,
        "out_is_f16": 0,
        "num_buffers": 2,
        "a_is_fp4": int(routed_format == "a4w4"),
        "row_major_ascale": 1,
        "arg_m_tile_map": ptr_arg(tile_map),
        "n_experts": 1,
        "stage1_act": 0,
        "has_bias": 0,
        "arg_bias": ptr_arg(baseline[0]),
        "arg_quant_scale": ptr_arg(baseline[0]),
        "arg_ep_row_map": ptr_arg(baseline[0]),
        "f32_swiglu_limit": 0.0,
        "cluster_m": cluster_m,
        "cluster_n": cluster_n,
    }
    routed_args = _launch_args(
        launch_gemm_a8w4_tdm, **common, arg_c=ptr_arg(baseline[0])
    )
    dense_args = [
        _launch_args(
            launch_gemm_a8w8,
            arg_c=ptr_arg(baseline[1][e]),
            arg_a=ptr_arg(a[e]),
            arg_b=ptr_arg(w_shuffled[e]),
            arg_scale_a=ptr_arg(sa[e], dtype=fx.Uint8),
            arg_scale_b=ptr_arg(sw[e], dtype=fx.Uint8),
            i32_m=m,
            stream=stream,
            N=n,
            K=k,
            stride_ascale_k=k // 32,
            i32_lda=k,
            i32_ldc=n,
            tile_m=tm,
            tile_n=tn,
            tile_k=tk,
            m_warp=2,
            n_warp=2,
            out_is_f16=0,
            num_buffers=2,
            cluster_m=1,
            cluster_n=1,
            is_mxscale=True,
            block_size=32,
            b_scale_32x32=True,
            k_tail=bool(k % tk),
        )
        for e in range(shared_experts)
    ]
    fused_args = _launch_args(
        launch_gemm_a8w4_tdm,
        **common,
        arg_c=ptr_arg(fused[0]),
        shared_down=(m, n, k, tm, tn, tk, 2, shared_experts),
        arg_shared_c=ptr_arg(fused[1]),
        arg_shared_a=ptr_arg(a),
        arg_shared_b=ptr_arg(w_shuffled),
        arg_shared_scale_a=ptr_arg(sa, dtype=fx.Uint8),
        arg_shared_scale_b=ptr_arg(sw, dtype=fx.Uint8),
    )
    # All tensors are contiguous with fixed dtypes; the device and these axes
    # cover every shape, layout and constexpr used by the cached handles.
    key = (
        torch.cuda.current_device(),
        m,
        n,
        k,
        cluster_m,
        cluster_n,
        shared_experts,
        routed_format,
    )

    def run(launcher, args, tag):
        # Capture uses a different stream from the initial warmup.
        args = (
            *args[:6],
            fx.Stream(torch.cuda.current_stream().cuda_stream),
            *args[7:],
        )
        _run_compiled(launcher, *args, specialization_key=(tag, *key))

    def separate():
        run(launch_gemm_a8w4_tdm, routed_args, "shared_test_routed")
        for expert_args in dense_args:
            run(launch_gemm_a8w8, expert_args, "shared_test_dense")
        return baseline

    def combined():
        run(launch_gemm_a8w4_tdm, fused_args, "shared_test_fused")
        return fused

    refs = [
        (
            (_fp4_values(ra) if routed_format == "a4w4" else ra.float())
            * torch.exp2(rsa.float() - 127).repeat_interleave(32, 1)
        )
        @ (_fp4_values(rw) * torch.exp2(rsw.float() - 127).repeat_interleave(32, 1)).T,
        torch.stack(
            [
                run_torch(a[e], sa[e], w[e], sw[e], (32, 32))
                for e in range(shared_experts)
            ]
        ),
    ]
    flops = 2 * (rm * n * rk + shared_experts * m * n * k)
    nbytes = sum(
        t.numel() * t.element_size()
        for t in (
            ra,
            rw,
            rsa,
            rsw,
            a,
            w,
            sa,
            sw,
            *fused,
        )
    )
    ret = {}
    for name, fn in {"separate": separate, "fused": combined}.items():
        out, us = run_perftest(fn, num_warmup=5, num_iters=32)
        errors = [
            checkAllclose(
                ref, actual.float(), rtol=0.02, atol=0.1, msg=f"{name} {part}"
            )
            for ref, actual, part in zip(refs, out, ("routed", "shared"))
        ]
        assert max(errors) == 0
        ret.update(
            {
                f"{name} us": us,
                f"{name} TFLOPS": flops / us / 1e6,
                f"{name} TB/s": nbytes / us / 1e6,
                f"{name} err": max(errors),
            }
        )
    assert all(torch.equal(x, y) for x, y in zip(baseline, fused))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        combined()
    for _ in range(10):
        for tensor in fused:
            tensor.fill_(float("nan"))
        graph.replay()
        assert all(torch.equal(x, y) for x, y in zip(baseline, fused))
    ret["bitwise/replay"] = "PASS"
    return ret


def main():
    if get_gfx_runtime() != "gfx1250":
        aiter.logger.warning("This mixed FP4/FP8 test requires gfx1250")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mnk",
        nargs="+",
        type=dtypes.str2tuple,
        default=[(m, 5120, 2304) for m in (1, 31, 32, 33, 128, 192)],
    )
    parser.add_argument(
        "--init",
        nargs="+",
        choices=("constant", "random"),
        default=["constant", "random"],
    )
    parser.add_argument("--cluster", nargs="+", type=dtypes.str2tuple, default=[(1, 1)])
    parser.add_argument(
        "--shared-experts", nargs="+", type=int, choices=(1, 2), default=[1, 2]
    )
    parser.add_argument(
        "--routed-format", nargs="+", choices=("a4w4", "a8w4"), default=["a4w4", "a8w4"]
    )
    args = parser.parse_args()
    rows = [
        test_shared_down(*mnk, init, *cluster, experts, fmt)
        for mnk, init, cluster, experts, fmt in itertools.product(
            args.mnk, args.init, args.cluster, args.shared_experts, args.routed_format
        )
    ]
    aiter.logger.info(
        "Mixed down GEMM (both outputs) summary:\n%s",
        pd.DataFrame(rows).to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
