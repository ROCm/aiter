# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import math

import pandas as pd
import pytest
import torch

import aiter
from aiter import dtypes, per_tensor_quant
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops import mha as mha_ops
from aiter.ops.mha import (
    _flash_attn_forward,
    flash_attn_fp8_pertensor_func,
    flash_attn_func,
)
from aiter.test_common import run_perftest
from aiter.test_mha_common import attention_ref, run_fp8_mha_or_skip

benchmark = {}


def run_ck(
    q,
    k,
    v,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    q_descale=None,
    k_descale=None,
    v_descale=None,
    return_lse=False,
):
    if q.dtype == dtypes.fp8 and k.dtype == dtypes.fp8 and v.dtype == dtypes.fp8:
        if return_lse:

            def run_fp8_lse():
                out, lse, _, _ = _flash_attn_forward(
                    q,
                    k,
                    v,
                    0.0,
                    q.shape[-1] ** -0.5,
                    causal=causal,
                    window_size_left=int(window_size[0]),
                    window_size_right=int(window_size[1]),
                    sink_size=0,
                    bias=None,
                    alibi_slopes=None,
                    q_descale=q_descale,
                    k_descale=k_descale,
                    v_descale=v_descale,
                    return_lse=True,
                    return_softmax=False,
                )
                return out, lse

            return run_perftest(run_fp8_lse)
        return run_perftest(
            flash_attn_fp8_pertensor_func,
            q,
            k,
            v,
            q_descale,
            k_descale,
            v_descale,
            causal=causal,
            window_size=window_size,
        )
    else:
        return run_perftest(
            flash_attn_func,
            q,
            k,
            v,
            dropout_p=0.0,
            causal=causal,
            window_size=window_size,
            bias=None,
            alibi_slopes=None,
            deterministic=True,
            return_lse=False,
            return_attn_probs=False,
        )


# @pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("local", [False])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("batch_size", [1, 8])
@pytest.mark.parametrize("nheads, nheads_k", [(8, 1), (40, 8), (32, 8), (5, 1)])
@pytest.mark.parametrize(
    "d,d_v",
    [
        (128, 128),
        (192, 128),
        (128, 64),
        (256, 256),
    ],
)
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (113, 203),
        (128, 217),
        (113, 211),
        (108, 256),
        (256, 512),
        (512, 256),
        (1024, 1024),
        (1023, 1024),
        (1024, 1023),
        (2048, 2048),
        (4096, 4096),
    ],
)
def test_flash_attn_output(
    batch_size,
    nheads,
    nheads_k,
    seqlen_q,
    seqlen_k,
    d,
    d_v,
    causal,
    local,
    return_lse=False,
):
    torch.random.manual_seed(0)
    torch.cuda.empty_cache()
    window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))
    dtype = torch.bfloat16
    quant_dtype = dtypes.fp8

    q = torch.rand(batch_size, seqlen_q, nheads, d, device="cuda", dtype=dtype)
    k = torch.rand(
        batch_size,
        seqlen_k,
        nheads_k,
        d,
        device="cuda",
        dtype=dtype,
    )
    v = torch.rand(
        batch_size,
        seqlen_k,
        nheads_k,
        d_v,
        device="cuda",
        dtype=dtype,
    )

    q_quant, q_descale = per_tensor_quant(q, quant_dtype=quant_dtype)
    k_quant, k_descale = per_tensor_quant(k, quant_dtype=quant_dtype)
    v_quant, v_descale = per_tensor_quant(v, quant_dtype=quant_dtype)

    quant_result, us_quant_fwd = run_fp8_mha_or_skip(
        lambda: run_ck(
            q_quant,
            k_quant,
            v_quant,
            causal,
            window_size,
            q_descale,
            k_descale,
            v_descale,
            return_lse,
        )
    )
    if return_lse:
        out, lse = quant_result
    else:
        out = quant_result
    out_ref, us_fwd = run_ck(q, k, v, causal, window_size)

    abs_diff = (out - out_ref).abs()
    max_diff = abs_diff.max().item()

    # calculate nrms
    square_diff = (abs_diff / out_ref.abs()).pow(2)
    square_diff = torch.where(out_ref == 0.0, 1.0, square_diff)
    max_item = max(out.abs().max().item(), out_ref.abs().max().item(), 10**-7)
    nrms = square_diff.sum().sqrt() / (math.sqrt(out_ref.numel()) * max_item)

    print(f"Output nrms: {nrms}")
    print(f"Output max diff: {max_diff}")
    assert max_diff < 0.055

    if return_lse:
        q_dequant = q_quant.float() * q_descale
        k_dequant = k_quant.float() * k_descale
        v_dequant = v_quant.float() * v_descale
        _, _, lse_ref = attention_ref(
            q_dequant,
            k_dequant,
            v_dequant,
            causal=causal,
            window_size=window_size,
            upcast=True,
        )
        finite = torch.isfinite(lse_ref)
        assert torch.equal(torch.isneginf(lse), torch.isneginf(lse_ref))
        lse_max_diff = (lse[finite] - lse_ref[finite]).abs().max().item()
        print(f"LSE max diff: {lse_max_diff}")
        assert lse_max_diff < 0.01
        benchmark["lse_max_diff"] = lse_max_diff

    fwd_flop = (
        batch_size
        * nheads
        * (seqlen_q * seqlen_k * d * 2 + seqlen_q * seqlen_k * d_v * 2)
    )

    dtype_bytes = torch.finfo(dtype).bits // 8
    quant_dtype_bytes = torch.finfo(quant_dtype).bits // 8

    fwd_num_bytes = (
        batch_size
        * nheads
        * dtype_bytes
        * (seqlen_q * d + seqlen_k * d + seqlen_k * d_v + seqlen_q * d_v)
    )
    quant_fwd_num_bytes = (
        batch_size
        * nheads
        * quant_dtype_bytes
        * (seqlen_q * d + seqlen_k * d + seqlen_k * d_v + seqlen_q * d_v)
    )

    benchmark["quant_fwd_us"] = us_quant_fwd
    benchmark["quant_fwd_tflops"] = (fwd_flop) / 1.0e6 / us_quant_fwd
    benchmark["quant_fwd_gb_per_sec"] = (quant_fwd_num_bytes) / 1.0e3 / us_quant_fwd
    benchmark["fwd_us"] = us_fwd
    benchmark["fwd_tflops"] = (fwd_flop) / 1.0e6 / us_fwd
    benchmark["fwd_gb_per_sec"] = (fwd_num_bytes) / 1.0e3 / us_fwd


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("nheads, nheads_k", [(8, 8), (8, 2)])
def test_flash_attn_output_triton(batch_size, nheads, nheads_k, causal):
    if get_gfx_runtime() != "gfx950":
        pytest.skip("checks the Triton route on gfx950")
    torch.random.manual_seed(0)
    seqlen_q, seqlen_k, d = 113, 203, 128

    (q, q_descale), (k, k_descale), (v, v_descale) = (
        per_tensor_quant(
            torch.rand(batch_size, s, h, d, device="cuda", dtype=torch.bfloat16),
            quant_dtype=dtypes.fp8,
        )
        for s, h in ((seqlen_q, nheads), (seqlen_k, nheads_k), (seqlen_k, nheads_k))
    )

    with pytest.MonkeyPatch.context() as mp:
        # Select the Triton route, as on an install without CK and FlyDSL.
        mp.setattr(mha_ops, "ENABLE_CK", False)
        mp.setattr(mha_ops, "_FLYDSL_AVAILABLE", False)
        out = flash_attn_fp8_pertensor_func(
            q, k, v, q_descale, k_descale, v_descale, causal=causal
        )
    out_ref, _, _ = attention_ref(
        q.float() * q_descale,
        k.float() * k_descale,
        v.float() * v_descale,
        causal=causal,
    )

    max_diff = (out - out_ref).abs().max().item()
    print(f"Output max diff: {max_diff}")
    assert max_diff < 0.055


parser = argparse.ArgumentParser(
    formatter_class=argparse.RawTextHelpFormatter,
    description="config input of test",
)
parser.add_argument(
    "-b",
    "--batch_size",
    type=int,
    default=2,
    help="""Batch size. Default is 2.
    e.g.: -b 16""",
)
parser.add_argument(
    "-n",
    "--nheads",
    type=int,
    default=5,
    help="""Number of heads. Default is 5.
    e.g.: -n 8""",
)
parser.add_argument(
    "-nk",
    "--nheads_k",
    type=int,
    default=-1,
    help="""Number of heads. -1 means equal to n (nheads).
    e.g.: -nk 1""",
)
parser.add_argument(
    "-q",
    "--seqlen_q",
    type=int,
    default=512,
    help="""Sequence length for query. Default is 512.
    e.g.: -q 1024""",
)
parser.add_argument(
    "-k",
    "--seqlen_k",
    type=int,
    default=-1,
    help="""Sequence length for key. -1 means equal to q (seqlen_q).
    e.g.: -k 1024""",
)
parser.add_argument(
    "-d",
    "--d_qk",
    type=int,
    default=128,
    help="""Dimension of query and key. Default is 128.
    e.g.: -d 128""",
)
parser.add_argument(
    "-dv",
    "--d_v",
    type=int,
    default=-1,
    help="""Dimension of query and key. -1 means equal to d (d_qk).
    e.g.: -dv 128""",
)
parser.add_argument(
    "-c",
    "--causal",
    action="store_true",
    help="""Causal attention. Default is False.
    -c or --causal    # enable causal attention""",
)
parser.add_argument(
    "-l",
    "--local",
    action="store_true",
    help="""Local attention. Default is False.
    -l or --local    # enable local attention""",
)
parser.add_argument(
    "--lse",
    action="store_true",
    help="Request and verify log-sum-exp output.",
)

if __name__ == "__main__":
    args = parser.parse_args()

    nheads_k = args.nheads_k if args.nheads_k > 0 else args.nheads
    seqlen_k = args.seqlen_k if args.seqlen_k > 0 else args.seqlen_q
    d_v = args.d_v if args.d_v > 0 else args.d_qk

    collected = []
    test_flash_attn_output(
        args.batch_size,
        args.nheads,
        nheads_k,
        args.seqlen_q,
        seqlen_k,
        args.d_qk,
        d_v,
        args.causal,
        args.local,
        args.lse,
    )
    collected.append(benchmark)

    if get_gfx_runtime() == "gfx950":
        for causal in (False, True):
            for nheads_k in (8, 2):
                test_flash_attn_output_triton(args.batch_size, 8, nheads_k, causal)

    df = pd.DataFrame(collected)
    aiter.logger.info(f"mha summary:\n{df}")
