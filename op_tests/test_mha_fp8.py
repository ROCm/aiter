# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import itertools
import math
import os
import sys

import pandas as pd
import pytest
import torch

import aiter
from aiter import dtypes, per_tensor_quant
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.mha import (
    _flash_attn_forward,
    flash_attn_fp8_pertensor_func,
    flash_attn_func,
)
from aiter.test_common import benchmark as benchmark_args
from aiter.test_common import checkAllclose, run_perftest
from aiter.test_mha_common import attention_ref, run_fp8_mha_or_skip

# Direct execution adds op_tests/ to sys.path; shared helpers need its parent.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from op_tests.test_mha_varlen_fp8 import (
    FP8_OPTION_ATOL,
    FP8_OPTION_GFX,
    FP8_OPTION_RMS,
    FP8_OPTION_RTOL,
    FP8_OPTION_SHAPES,
    fp8_attention_ref,
    fp8_dropout_bytes_ref,
    fp8_mask_ref,
    fp8_no_ck,
)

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


# ---------------------------------------------------------------------------------
# Options of the batched fp8 forward on gfx950: the FlyDSL kernel takes every call
# that went to the CK fp8bf16 kernel. The reference is the fp32 torch one of
# test_mha_varlen_fp8.py, on the batches as packed sequences.
# ---------------------------------------------------------------------------------
FP8_DENSE_OPTIONS = [
    "window_lse",
    "cu_seqlens",
    "no_descale",
    "head_descale",
    "sink_tokens",
    "bias",
    "alibi",
    "dropout",
]


@benchmark_args()
def test_fp8_dense_option(
    option, batch_size, nheads, nheads_k, seqlen_q, seqlen_k, d, d_v, causal
):
    torch.random.manual_seed(0)
    dev = "cuda"
    # Normal inputs: the attention of a row is peaked, and a mask, a bias or a row
    # offset that is wrong shows.
    q = torch.randn(batch_size, seqlen_q, nheads, d, device=dev)
    k = torch.randn(batch_size, seqlen_k, nheads_k, d, device=dev)
    v = torch.randn(batch_size, seqlen_k, nheads_k, d_v, device=dev)
    q, q_descale = per_tensor_quant(q, quant_dtype=dtypes.fp8)
    k, k_descale = per_tensor_quant(k, quant_dtype=dtypes.fp8)
    v, v_descale = per_tensor_quant(v, quant_dtype=dtypes.fp8)
    descales = [q_descale, k_descale, v_descale]
    if option == "no_descale":
        descales = [None, None, None]
    elif option == "head_descale":
        # A different value for each (batch, kv head).
        f = torch.linspace(0.5, 2.0, batch_size * nheads_k, device=dev)
        descales = [s * f.reshape(batch_size, nheads_k) for s in descales]
    lens_q, lens_k = [seqlen_q] * batch_size, [seqlen_k] * batch_size
    cu_q = cu_k = None
    if option == "cu_seqlens":
        # A different length for each batch; the first has the full length.
        lens_q = [max(1, seqlen_q - 61 * b) for b in range(batch_size)]
        lens_k = [max(1, seqlen_k - 43 * b) for b in range(batch_size)]
        cu_q = torch.tensor([0, *itertools.accumulate(lens_q)], dtype=torch.int32)
        cu_k = torch.tensor([0, *itertools.accumulate(lens_k)], dtype=torch.int32)
        cu_q, cu_k = cu_q.to(dev), cu_k.to(dev)
    # A window also keeps the call off the ASM v3 kernels (head dim 128 with a
    # power-of-2 GQA ratio), which on gfx950 read only element [0, 0] of a
    # [batch, kv heads] descale.
    window = (-1, -1, 0)
    if option in ("window_lse", "cu_seqlens", "head_descale", "bias"):
        window = (64, 0 if causal else 16, 0)
    elif option == "sink_tokens":
        window = (64, 0 if causal else 16, 8)
    bias = alibi = None
    ref_kw = {}
    if option == "bias":
        # One [seqlen_q, seqlen_k] bias for all batches, as a view of a larger tensor.
        bias = torch.randn(seqlen_q, seqlen_k + 3, device=dev)[:, :seqlen_k]
        ref_kw["bias"] = bias.repeat(batch_size, 1)
    if option == "alibi":
        alibi = torch.rand(batch_size, nheads, device=dev) * 0.05 + 0.01
        ref_kw["alibi"] = alibi
    dropout_p = 0.25 if option == "dropout" else 0.0
    scale = d**-0.5
    rows = torch.zeros(batch_size, seqlen_q, dtype=torch.bool, device=dev)
    for b, n in enumerate(lens_q):
        rows[b, :n] = True
    rows = rows.reshape(-1)
    # A preallocated output with a sentinel: a row that the kernel must not write
    # keeps it, and a row that it must write and does not fails the comparison.
    out_buf = torch.full(
        (batch_size, seqlen_q, nheads, d_v), float("nan"), dtype=dtypes.bf16, device=dev
    )

    def run_flydsl():
        with fp8_no_ck(["mha_fwd", "mha_varlen_fwd"]):
            return _flash_attn_forward(
                q,
                k,
                v,
                dropout_p,
                scale,
                causal=causal,
                window_size_left=window[0],
                window_size_right=window[1],
                sink_size=window[2],
                bias=bias,
                alibi_slopes=alibi,
                q_descale=descales[0],
                k_descale=descales[1],
                v_descale=descales[2],
                return_lse=True,
                return_softmax=dropout_p > 0.0,
                cu_seqlens_q=cu_q,
                cu_seqlens_kv=cu_k,
                out=out_buf,
            )

    candidates = {"flydsl": run_flydsl}
    flops = sum(
        2 * nheads * sq * sk * (d + d_v) for sq, sk in zip(lens_q, lens_k, strict=True)
    )
    nbytes = (
        sum(lens_q) * nheads * d
        + sum(lens_k) * nheads_k * (d + d_v)
        + sum(lens_q) * nheads * d_v * 2
    )
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        out_buf.fill_(float("nan"))
        (out, lse, randval, rng_state), us = run_perftest(fn)
        if dropout_p > 0.0:
            # The bytes of the dropout are CK's, for the seed and offset returned.
            seed, offset = (int(x) % 2**64 for x in rng_state.tolist())
            want = torch.zeros_like(randval)
            vis = fp8_mask_ref(seqlen_q, seqlen_k, causal, *window, seqlen_k, dev)
            seen = torch.ones_like(randval, dtype=torch.bool)
            if vis is not None:
                seen = seen & vis
            for b, h in itertools.product(range(batch_size), range(nheads)):
                want[b, h] = fp8_dropout_bytes_ref(
                    seed, offset, b * nheads + h, seqlen_q, seqlen_k, dev
                )
            assert torch.equal(randval[seen], want[seen]), f"{name}: dropout bytes"
            keep = want <= math.floor((1.0 - dropout_p) * 255.0)
            ref_kw["keep"] = keep.permute(1, 0, 2, 3).reshape(nheads, -1, seqlen_k)
            ref_kw["keep_scale"] = 1.0 / (1.0 - dropout_p)
        ref, lse_ref = fp8_attention_ref(
            q.reshape(-1, nheads, d),
            k.reshape(-1, nheads_k, d),
            v.reshape(-1, nheads_k, d_v),
            descales,
            lens_q,
            lens_k,
            [b * seqlen_q for b in range(batch_size)],
            [b * seqlen_k for b in range(batch_size)],
            scale,
            seqlen_k,
            causal=causal,
            window=window,
            **ref_kw,
        )
        got = out.to(dtypes.fp32).reshape(-1, nheads, d_v)
        if option == "no_descale":
            # Without descales the values are those of the e4m3fn bytes.
            peak = ref.abs().max()
            got, ref = got / peak, ref / peak
        err = checkAllclose(
            ref[rows],
            got[rows],
            rtol=FP8_OPTION_RTOL,
            atol=FP8_OPTION_ATOL,
            msg=f"{name} {option}: ",
        )
        assert err == 0, f"{name} {option}: {err:.2%} of elements outside rtol/atol"
        rms = ((got[rows] - ref[rows]).pow(2).mean() / ref[rows].pow(2).mean()).sqrt()
        assert rms < FP8_OPTION_RMS, f"{name} {option}: rms error {rms.item():.4f}"
        # The rows after the length of a batch are not written.
        assert bool(got[~rows].isnan().all()), f"{name}: padding rows were written"
        # A row with no visible key has LSE = -inf.
        lse_got = lse.permute(1, 0, 2).reshape(nheads, -1)[:, rows]
        lse_want = lse_ref[:, rows]
        finite = torch.isfinite(lse_want)
        assert torch.equal(torch.isfinite(lse_got), finite), f"{name} {option}: LSE"
        lse_err = (lse_got - lse_want)[finite].abs()
        if option == "no_descale":
            lse_err = lse_err / lse_want[finite].abs().clamp_min(1.0)
        assert lse_err.max().item() < 0.01, f"{name} {option}: LSE {lse_err.max()}"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


# main() runs the sweep and prints its table; pytest runs it one case at a time.
test_fp8_dense_option.__test__ = False


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("shape", FP8_OPTION_SHAPES)
@pytest.mark.parametrize("option", FP8_DENSE_OPTIONS)
def test_fp8_dense_options(option, shape, causal):
    if get_gfx_runtime() not in FP8_OPTION_GFX:
        pytest.skip(f"fp8 forward options: no kernel on {get_gfx_runtime()}")
    test_fp8_dense_option(option, *shape, causal)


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
parser.add_argument(
    "--fp8_option",
    type=str,
    nargs="*",
    choices=FP8_DENSE_OPTIONS,
    default=FP8_DENSE_OPTIONS,
    help="""Options of the fp8 forward to check on gfx950. Default is all.
    e.g.: --fp8_option bias dropout""",
)
parser.add_argument(
    "--fp8_option_shape",
    type=dtypes.str2tuple,
    nargs="*",
    default=FP8_OPTION_SHAPES,
    help="""Shapes of the fp8 option check:
    batch,heads,kv_heads,seqlen_q,seqlen_k,d,d_v
    e.g.: --fp8_option_shape 3,4,2,300,300,128,128""",
)


def main():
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

    df = pd.DataFrame(collected)
    aiter.logger.info(f"mha summary:\n{df}")

    if get_gfx_runtime() not in FP8_OPTION_GFX:
        aiter.logger.warning(
            "fp8 forward options: no kernel on %s; skipping", get_gfx_runtime()
        )
        return
    rows = [
        test_fp8_dense_option(option, *shape, causal)
        for option, shape, causal in itertools.product(
            args.fp8_option, args.fp8_option_shape, [False, True]
        )
    ]
    aiter.logger.info(
        "fp8 batched forward options summary (markdown):\n%s",
        pd.DataFrame(rows).to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
