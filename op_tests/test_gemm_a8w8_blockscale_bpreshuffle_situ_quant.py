# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gemm_a8w8_blockscale_bpreshuffle_situ_quant: the gate_up GEMM with SiTUv2-and-mul
and per-1x128 E8M0 FP8 quant in its epilogue (Kimi-K3's shared expert, gfx1250).

Checks, per shape and kernel:
* byte equality with the unfused chain it replaces -- the bf16 GEMM of the same
  configuration (``situ_quant_plain_kernel_name``), then the standalone SiTUv2
  quant whose bytes are ATOM's Triton ``situ_and_mul_fp8_e8m0_quant``'s;
* the dequantized output against an fp32 torch reference (FP8 tolerance).
Times the fused launch and the unfused GEMM + quant pair.
"""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.gemm_op_a8w8 import (
    gemm_a8w8_blockscale_bpreshuffle_situ_quant,
    get_situ_quant_kernel,
)
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx1250"]
# Kimi-K3's activation_situ_beta / activation_situ_linear_beta
BETA, LINEAR_BETA = 4.0, 25.0
PREFIX = "flydsl_mxfp8_128_bpreshuffle_wmma_"


def make_inputs(m, n, k, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn((m, k), generator=gen) * 2).to(dtypes.fp8)
    xs = torch.randint(118, 124, (m, k // 128), dtype=torch.uint8, generator=gen)
    w = (torch.randn((n, k), generator=gen) * 2).to(dtypes.fp8)
    ws = torch.randint(118, 124, (n // 128, k // 128), dtype=torch.uint8, generator=gen)
    # x_scale: an (M, K // 128) tensor holding column-major bytes, as
    # per_group_quant_hip(transpose_scale=True) writes it.
    xs_arg = xs.T.contiguous().view(m, k // 128).view(dtypes.fp8_e8m0)
    x_deq = x.float() * torch.exp2(xs.float() - 127).repeat_interleave(128, 1)
    w_deq = w.float() * torch.exp2(ws.float() - 127).repeat_interleave(
        128, 0
    ).repeat_interleave(128, 1)
    return (
        x,
        xs_arg,
        shuffle_weight(w, layout=(16, 16)),
        ws.view(dtypes.fp8_e8m0),
        x_deq,
        w_deq,
    )


def run_torch(x_deq, w_deq, linear_beta):
    """fp32 SiTUv2(gate) * lin(up) of the bf16-rounded GEMM output."""
    y = (x_deq @ w_deq.T).to(dtypes.bf16).float()
    g, u = y.chunk(2, dim=-1)
    act = BETA * torch.tanh(g / BETA) * torch.sigmoid(g)
    if linear_beta is not None:
        u = linear_beta * torch.tanh(u / linear_beta)
    return act * u


def dequant(q, scale, transposed):
    m, d = q.shape
    s = scale.view(torch.uint8).reshape(-1)
    s = s.view(d // 128, m).T if transposed else s.view(m, d // 128)
    return q.float() * torch.exp2(s.float() - 127).repeat_interleave(128, 1)


def unfused(x, xs, w, ws, kernel_name, linear_beta, transposed):
    """The chain the fused launch replaces, in the same GEMM configuration."""
    from aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import (
        run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250,
        run_situ_e8m0_quant_gfx1250,
        situ_quant_plain_kernel_name,
    )

    y = torch.empty((x.shape[0], w.shape[0]), dtype=dtypes.bf16)
    run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250(
        x, w, xs, ws, y, situ_quant_plain_kernel_name(kernel_name)
    )
    return run_situ_e8m0_quant_gfx1250(y, BETA, linear_beta, transposed)


def fused(x, xs, w, ws, kernel_name, linear_beta, transposed):
    from aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import (
        run_gemm_a8w8_mxfp8_128_situ_quant_gfx1250,
    )

    m, n = x.shape[0], w.shape[0]
    q = torch.empty((m, n // 2), dtype=dtypes.fp8)
    s = torch.empty(((n // 256) * m,), dtype=torch.uint8)
    run_gemm_a8w8_mxfp8_128_situ_quant_gfx1250(
        x,
        w,
        xs,
        ws,
        q,
        s,
        kernel_name,
        beta=BETA,
        linear_beta=linear_beta,
        scale_transposed=transposed,
    )
    return q, s


@benchmark()
def test_situ_quant(m, n, k, kernel, linear_beta, transposed):
    x, xs, w, ws, x_deq, w_deq = make_inputs(m, n, k)
    name = PREFIX + kernel if kernel else get_situ_quant_kernel(m, n, k)
    ref = run_torch(x_deq, w_deq, linear_beta)
    q_ref, s_ref = unfused(x, xs, w, ws, name, linear_beta, transposed)

    candidates = {
        "fused": lambda: fused(x, xs, w, ws, name, linear_beta, transposed),
        "gemm+quant": lambda: unfused(x, xs, w, ws, name, linear_beta, transposed),
    }
    nbytes = m * k + n * k + m * (n // 2) + (n // 256) * m
    ret = {"gfx": get_gfx_runtime(), "kernelName": name.replace(PREFIX, "")}
    for cname, fn in candidates.items():
        (q, s), us = run_perftest(fn)
        # byte equality with the unfused chain: scales and FP8 codes
        err = checkAllclose(
            s_ref.view(torch.uint8).float(),
            s.view(torch.uint8).float(),
            rtol=0,
            atol=0,
            msg=f"{cname}: e8m0 scale bytes",
        )
        assert err == 0, f"{cname}: {err:.2%} of the scale bytes differ"
        err = checkAllclose(
            q_ref.view(torch.uint8).float(),
            q.view(torch.uint8).float(),
            rtol=0,
            atol=0,
            msg=f"{cname}: fp8 bytes",
        )
        assert err == 0, f"{cname}: {err:.2%} of the fp8 bytes differ"
        # and the FP8 result against the fp32 reference
        err = checkAllclose(
            ref,
            dequant(q, s, transposed),
            rtol=0.125,
            atol=0.05 * float(ref.abs().max()),
            tol_err_ratio=0.01,
            msg=f"{cname}: vs fp32 reference",
        )
        assert (
            err <= 0.01
        ), f"{cname}: {err:.2%} of the elements outside the FP8 tolerance"
        ret[f"{cname} us"] = us
        ret[f"{cname} TFLOPS"] = 2 * m * n * k / us / 1e6
        ret[f"{cname} TB/s"] = nbytes / us / 1e6
        ret[f"{cname} err"] = err
    return ret


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "gemm_a8w8_blockscale_bpreshuffle_situ_quant unsupported on %s; skipping",
            get_gfx_runtime(),
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="gate_up GEMM + SiTUv2 + per-1x128 E8M0 quant (gfx1250)",
    )
    parser.add_argument(
        "-s",
        "--mnk",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(m, 12288, 7168) for m in (1, 33, 64, 90, 96, 105, 112, 128, 160)]
        + [(96, 1536, 7168)],
        help="M,N,K shapes (N = 2 x the intermediate). e.g. -s 96,12288,7168",
    )
    parser.add_argument(
        "-k",
        "--kernel",
        nargs="*",
        default=[
            "",  # the op's own pick (tuned table / default)
            "t96x128x256_mw2_nw2_nb4_sk2_cm1_cn2_fsk",
            "t64x128x512_mw1_nw4_nb3_sk1_cm1_cn2",
        ],
        help="kernelName suffixes after flydsl_mxfp8_128_bpreshuffle_wmma_ ('' = the op's pick)",
    )
    parser.add_argument(
        "-l",
        "--linear_beta",
        type=lambda v: None if v == "none" else float(v),
        nargs="*",
        default=[LINEAR_BETA, None],
        help="up-branch tanh beta ('none': no tanh)",
    )
    parser.add_argument(
        "-t",
        "--transposed",
        type=lambda v: v.lower() in ("1", "true"),
        nargs="*",
        default=[True, False],
        help="E8M0 scale bytes column-major (the next GEMM's layout) or row-major",
    )
    args = parser.parse_args()
    df = [
        test_situ_quant(m, n, k, kernel, lb, tr)
        for (m, n, k), kernel, lb, tr in itertools.product(
            args.mnk, args.kernel, args.linear_beta, args.transposed
        )
    ]
    df = pd.DataFrame(df)
    aiter.logger.info(
        "gemm_a8w8_blockscale_bpreshuffle_situ_quant summary (markdown):\n%s",
        df.to_markdown(index=False),
    )
    # The op entry point, as a model calls it.
    x, xs, w, ws, _, _ = make_inputs(90, 12288, 7168)
    q, s = gemm_a8w8_blockscale_bpreshuffle_situ_quant(x, w, xs, ws, BETA, LINEAR_BETA)
    q_ref, s_ref = unfused(
        x, xs, w, ws, get_situ_quant_kernel(90, 12288, 7168), LINEAR_BETA, True
    )
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s.view(torch.uint8).reshape(-1), s_ref)
    assert s.shape == (90, 48) and s.dtype == dtypes.fp8_e8m0


if __name__ == "__main__":
    main()
