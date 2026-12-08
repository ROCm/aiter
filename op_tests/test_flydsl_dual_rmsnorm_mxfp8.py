# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""fused_dual_rmsnorm_mxfp8_quant: the FlyDSL gfx1250 kernel against Triton.

Shapes are DeepSeek-V4.1's ``qk_norm`` (ATOM ``DualRMSNormMXFP8``): Q ``[T, 1280]``
and KV ``[T, 512]`` are column slices of the ``[T, 1792]`` wqkv_a output, eps
1e-6, Q's group amax floored at 1e-10. The FlyDSL path must match Triton bit
for bit (E4M3 bytes, E8M0 codes, BF16 KV), and both must match a torch fp32
reference to within one E4M3 rounding.
"""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.dual_rmsnorm_mxfp8 import dual_rmsnorm_mxfp8_supported
from aiter.ops.triton.quant import fused_mxfp8_quant as fmq
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx1250"]
GROUP = 32


def run_torch(q, k, q_weight, k_weight, eps_q, eps_k, amax_floor):
    """fp32 RMSNorm; Q to MXFP8 by the op's recipe. Returns the unquantized
    Q (fp32), the E8M0 codes, and KV in its dtype."""
    q32, k32 = q.float(), k.float()
    yq = q32 * torch.rsqrt(q32.pow(2).mean(-1, keepdim=True) + eps_q) * q_weight.float()
    yk = k32 * torch.rsqrt(k32.pow(2).mean(-1, keepdim=True) + eps_k) * k_weight.float()
    amax = yq.view(q.shape[0], -1, GROUP).abs().amax(-1).clamp_min(amax_floor)
    rounded = (amax.view(torch.int32) + 0x200000) & -0x800000
    exponent = (rounded >> 23) & 0xFF
    code = torch.where(exponent == 0xFF, 254, (exponent - 8).clamp_min(0))
    return yq, code.to(torch.uint8), yk.to(k.dtype)


def bits(t):
    """A tensor's bytes as fp32 numbers: equal iff bitwise equal."""
    return t.contiguous().view(torch.uint8).to(dtypes.fp32)


def run_op(flydsl, args, amax_floor, out=None):
    """The public op, its FlyDSL switch (AITER_FLYDSL_DUAL_RMSNORM_MXFP8) set
    for this call. ``out``: (yq, sq, yk) buffers for the buffered form."""
    saved = fmq._FLYDSL_DUAL_RMSNORM_MXFP8
    fmq._FLYDSL_DUAL_RMSNORM_MXFP8 = flydsl
    try:
        yq, sq, yk = out if out is not None else (None, None, None)
        return fmq.fused_dual_rmsnorm_mxfp8_quant(
            *args, yq=yq, sq=sq, yk=yk, amax_floor=amax_floor
        )
    finally:
        fmq._FLYDSL_DUAL_RMSNORM_MXFP8 = saved


def sentinel_outputs(T, q_dim, k):
    """Output buffers no kernel writes by accident: E4M3 and E8M0 bytes 0xFF
    (NaN, and a code no group gets), BF16 NaN."""
    yq = torch.full((T, q_dim), 0xFF, dtype=torch.uint8).view(dtypes.fp8)
    sq = torch.full((T, q_dim // GROUP), 0xFF, dtype=torch.uint8)
    yk = torch.full_like(k, float("nan"))
    return yq, sq, yk


def model_inputs(T, q_dim, kv_dim, dtype):
    """Q and KV as column slices of one projection output, as in the model."""
    qkv = torch.randn(T, q_dim + kv_dim, dtype=dtype) * 4
    q, k = qkv[:, :q_dim], qkv[:, q_dim:]
    q[: T // 2, :GROUP] *= 1e-3  # small groups: low E8M0 codes, E4M3 subnormals
    q_weight = torch.randn(q_dim, dtype=dtype) * 0.5 + 1
    k_weight = torch.randn(kv_dim, dtype=dtype) * 0.5 + 1
    return q, k, q_weight, k_weight


def check_bitwise(args, amax_floor, T, q_dim, ret):
    """Run both kernels into sentinel-filled buffers; FlyDSL must write
    Triton's bytes. Returns the outputs."""
    k = args[1]
    assert dual_rmsnorm_mxfp8_supported(
        *args[:4], *sentinel_outputs(T, q_dim, k)
    ), "the FlyDSL kernel must take this call"
    outs = {}
    for name, flydsl in (("triton", False), ("flydsl", True)):
        outs[name] = run_op(flydsl, args, amax_floor, sentinel_outputs(T, q_dim, k))
    for what, a, b in zip(("E4M3", "E8M0", "KV"), outs["triton"], outs["flydsl"]):
        err = checkAllclose(
            bits(a), bits(b), rtol=0, atol=0, msg=f"flydsl vs triton: {what} bytes"
        )
        assert err == 0, f"flydsl {what} differs from triton"
        ret[f"bitwise {what}"] = err == 0
    return outs


@benchmark()
def test_dual_rmsnorm_mxfp8(T, q_dim, kv_dim, dtype, amax_floor):
    eps = 1e-6
    args = (*model_inputs(T, q_dim, kv_dim, dtype), eps, eps)
    ret = {"gfx": get_gfx_runtime()}
    outs = check_bitwise(args, amax_floor, T, q_dim, ret)

    ref_q, ref_code, ref_k = run_torch(*args, amax_floor)
    nbytes = T * (
        (q_dim + kv_dim) * args[0].element_size() * 2  # Q, KV in; KV out
        + q_dim  # E4M3
        + q_dim // GROUP  # E8M0
    )
    for name, flydsl in (("triton", False), ("flydsl", True)):
        yq, sq, yk = outs[name]
        # One E4M3 rounding of the fp32 reference, in units of the group scale:
        # half an ulp is 2^-4 relative for normals, 2^-10 absolute for
        # subnormals; allow one ulp for a summation-order flip.
        scale = torch.exp2(sq.float() - 127).repeat_interleave(GROUP, dim=1)
        err = checkAllclose(
            ref_q / scale,
            yq.to(dtypes.fp32),
            rtol=2**-3,
            atol=2**-9,
            msg=f"{name}: Q vs torch",
        )
        assert err == 0, f"{name}: Q off torch by more than one E4M3 ulp"
        err_s = checkAllclose(
            ref_code.to(dtypes.fp32),
            sq.to(dtypes.fp32),
            rtol=0,
            atol=1,
            msg=f"{name}: E8M0 vs torch",
        )
        assert err_s == 0, f"{name}: E8M0 code off torch by more than 1"
        err_k = checkAllclose(
            ref_k.to(dtypes.fp32), yk.to(dtypes.fp32), msg=f"{name}: KV vs torch"
        )
        assert err_k == 0, f"{name}: KV off torch"
        # Timed as the model calls it: the allocating form.
        _, us = run_perftest(run_op, flydsl, args, amax_floor)
        ret[f"{name} us"] = us
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = max(err, err_s, err_k)
    return ret


@benchmark()
def test_dual_rmsnorm_mxfp8_edges(T, q_dim, kv_dim, amax_floor):
    """Bitwise against Triton on rows the sweep does not have: all zero, an
    all-NaN Q group, an inf in Q, a NaN in KV; other widths; a partial last
    block (T = 8193 runs four rows a block)."""
    eps = 1e-6
    q, k, q_weight, k_weight = model_inputs(T, q_dim, kv_dim, dtypes.bf16)
    q[0], k[0] = 0, 0
    if T > 3:
        q[1, GROUP : 2 * GROUP] = float("nan")
        q[2, 5] = float("inf")
        k[3, 7] = float("nan")
    ret = {}
    check_bitwise((q, k, q_weight, k_weight, eps, eps), amax_floor, T, q_dim, ret)
    return ret


def check_gate():
    """Calls the FlyDSL kernel must decline (they stay on Triton)."""
    q, k, q_weight, k_weight = model_inputs(4, 1280, 512, dtypes.bf16)
    outs = sentinel_outputs(4, 1280, k)
    ok = dual_rmsnorm_mxfp8_supported
    assert ok(q, k, q_weight, k_weight, *outs)
    assert not ok(q.half(), k.half(), q_weight.half(), k_weight.half(), *outs)
    qkv = torch.randn(4, 1 + 1280, dtype=dtypes.bf16)
    assert not ok(qkv[:, 1:], k, q_weight, k_weight, *outs), "misaligned Q"
    wide = torch.empty(4, 80, dtype=torch.uint8)[:, ::2]
    assert not ok(q, k, q_weight, k_weight, outs[0], wide, outs[2]), "strided E8M0"
    q4k = torch.randn(4, 4096, dtype=dtypes.bf16)
    assert not ok(
        q4k, k, torch.ones(4096, dtype=dtypes.bf16), k_weight, *outs
    ), "Q width 4096: Triton's layout differs there"
    k2k = torch.randn(4, 2048, dtype=dtypes.bf16)
    assert not ok(
        q, k2k, q_weight, torch.ones(2048, dtype=dtypes.bf16), *outs
    ), "KV width 2048: Triton's layout differs there"


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "FlyDSL dual RMSNorm MXFP8 unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="FlyDSL vs Triton fused_dual_rmsnorm_mxfp8_quant",
    )
    parser.add_argument(
        "-d", "--dtype", type=dtypes.str2Dtype, nargs="*", default="bf16,"
    )
    parser.add_argument(
        "-t",
        "--tokens",
        type=int,
        nargs="*",
        default=[1, 8, 64, 512, 2048, 8192, 16384],
        help="rows: decode 1..512, prefill 2048..16384",
    )
    parser.add_argument(
        "-s",
        "--dims",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(1280, 512)],
        help="q_dim,kv_dim (DeepSeek-V4.1: 1280,512)",
    )
    parser.add_argument(
        "-f",
        "--amax_floor",
        type=float,
        nargs="*",
        default=[1e-10, 0.0],
        help="Q group amax floor (ATOM: 1e-10)",
    )
    args = parser.parse_args()

    check_gate()
    df = [
        test_dual_rmsnorm_mxfp8_edges(T, q_dim, kv_dim, floor)
        for (q_dim, kv_dim), floor, T in itertools.product(
            [(1280, 512), (1024, 384), (512, 1024)], [1e-10, 0.0], [5, 8193]
        )
    ]
    aiter.logger.info(
        "fused_dual_rmsnorm_mxfp8_quant edge cases (markdown):\n%s",
        pd.DataFrame(df).to_markdown(index=False),
    )

    for dtype in args.dtype:
        df = []
        for (q_dim, kv_dim), floor, T in itertools.product(
            args.dims, args.amax_floor, args.tokens
        ):
            df.append(test_dual_rmsnorm_mxfp8(T, q_dim, kv_dim, dtype, floor))
        df = pd.DataFrame(df)
        aiter.logger.info(
            "fused_dual_rmsnorm_mxfp8_quant summary (markdown):\n%s",
            df.to_markdown(index=False),
        )


if __name__ == "__main__":
    main()
