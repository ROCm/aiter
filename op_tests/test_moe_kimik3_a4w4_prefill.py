# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1 TP8 A4W4 MoE prefill (3584 / 384, 896 experts, top-16, per_1x32
MXFP4, SiTUv2 beta 4 / linear_beta 25; ``AITER_SITUV2_A4W4=1`` as the model's
recipe sets it), random MXFP4 weights.

Against an fp32 torch MoE reference (``aiter.moev2.reference.torch_moe``, with
the activations quantized to MXFP4 per 1x32 before each GEMM as the kernels do),
``fused_moe`` is within the A4W4 tolerance at the tier, 8K and 16K rows.

Path against path (same arithmetic, so bitwise):

  - a row-strided activation (a column slice of a wider GEMM output) reaches
    the stage-1 MXFP4 quant without a copy and gives the dense input's output
    bit for bit (``AITER_MOE_ROW_STRIDED_QUANT_INPUT``); the fused quant + sort
    kernel of small row counts reads it as its dense copy;
  - 2049..3584 tokens key on the 3584-token tier row and give the 4096-token
    row's output bit for bit (the tier only re-schedules the same arithmetic).

    pytest op_tests/test_moe_kimik3_a4w4_prefill.py      # checks
    python op_tests/test_moe_kimik3_a4w4_prefill.py      # same checks + perf table
"""

import argparse
import math
import os

import pandas as pd
import pytest
import torch

import aiter
from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, checkAllclose, run_perftest

E, TOPK, D, INTER = 896, 16, 3584, 384
BETA, LBETA = 4.0, 25.0
# A4W4 tolerance: both activations are rounded to MXFP4, and the reference
# quantizes the GEMM1 output from bf16 where the kernels quantize it from fp32,
# so a few elements land on the other side of an FP4 rounding boundary.
ATOL, RTOL, TOL_ERR_RATIO, MAX_REL_L2 = 0.05, 0.05, 1e-3, 0.05
STRIDED_TOKENS, TIER_TOKENS = (2304, 8193), (2049, 3000, 3584)
SUPPORTED_GFX = ["gfx950"]

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def make_weights(seed=0):
    """Shuffled MXFP4 weights for fused_moe and the raw ones for the reference."""
    from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

    g = torch.Generator(device="cuda").manual_seed(seed)
    quant = aiter.get_torch_quant(QuantType.per_1x32)

    def make(rows, cols, gate_up):
        qs, ss = [], []
        for _ in range(E // 32):
            w = torch.randn(
                32, rows, cols, dtype=torch.bfloat16, device="cuda", generator=g
            )
            q, s = quant(w.mul_(1.0 / math.sqrt(cols)), quant_dtype=dtypes.fp4x2)
            qs.append(q.view(32, rows, cols // 2))
            ss.append(s.view(32 * rows, -1))
        q, s = torch.cat(qs).view(dtypes.fp4x2), torch.cat(ss)
        raw = (q.clone(), s.view(E, rows, -1).clone())
        w = moe_shuffle_weight(q, experts_cnt=E, is_guinterleave=False, gate_up=gate_up)
        s = moe_shuffle_scale(s, E, is_guinterleave=False, gate_up=gate_up)
        w.is_shuffled = True
        return w, s, raw

    w1, s1, raw1 = make(2 * INTER, D, True)
    w2, s2, raw2 = make(D, INTER, False)
    return (w1, w2, s1, s2), (raw1, raw2)


def routing(M, seed=1):
    from aiter.fused_moe import fused_topk

    g = torch.Generator(device="cuda").manual_seed(seed * 1000 + M)
    score = torch.randn(M, E, dtype=torch.bfloat16, device="cuda", generator=g)
    score[:, :8] += 2.0  # skewed: a few hot experts, as in prefill
    tw, ti = fused_topk(
        torch.empty(M, D, dtype=torch.bfloat16, device="cuda"), score, TOPK, True
    )
    return tw.float().contiguous(), ti.to(torch.int32).contiguous()


def activations(M, lead=0):
    """[M, D] bf16; with ``lead`` > 0 a column slice of an [M, lead + D] tensor."""
    g = torch.Generator(device="cuda").manual_seed(7 + M)
    wide = torch.randn(M, lead + D, dtype=torch.bfloat16, device="cuda", generator=g)
    return wide[:, lead:]


def run_aiter(x, tw, ti, W):
    from aiter.fused_moe import fused_moe

    w1, w2, s1, s2 = W
    return fused_moe(
        x,
        w1,
        w2,
        tw,
        ti,
        activation=ActivationType.Situv2,
        quant_type=QuantType.per_1x32,
        w1_scale=s1,
        w2_scale=s2,
        doweight_stage1=False,
        gate_mode="separated",
        swiglu_limit=0.0,
        beta=BETA,
        linear_beta=LBETA,
    )


def run_torch(x, tw, ti, raw):
    """fp32 MoE reference: MXFP4-quantized activations, dequantized MXFP4 weights."""
    from aiter.moev2.reference.torch_moe import torch_moe_stage1, torch_moe_stage2

    (q1, s1), (q2, s2) = raw
    quant = aiter.get_torch_quant(QuantType.per_1x32)
    B = x.shape[0]
    a1, a1_scale = quant(x.contiguous(), quant_dtype=dtypes.fp4x2)
    inter = torch_moe_stage1(
        a1.view(B, D // 2),
        q1,
        q2,
        tw,
        ti,
        dtype=dtypes.fp32,
        activation=ActivationType.Situv2,
        quant_type=QuantType.per_1x32,
        a1_scale=a1_scale.view(B, -1),
        w1_scale=s1,
        situ_beta=BETA,
        situ_linear_beta=LBETA,
    )
    a2, a2_scale = quant(
        inter.view(B * TOPK, INTER).to(dtypes.bf16), quant_dtype=dtypes.fp4x2
    )
    out = torch_moe_stage2(
        a2.view(B, TOPK, INTER // 2),
        q1,
        q2,
        tw,
        ti,
        dtype=dtypes.fp32,
        quant_type=QuantType.per_1x32,
        w2_scale=s2,
        a2_scale=a2_scale.view(B * TOPK, -1),
    )
    return out


def rel_l2(out, ref):
    return float((out.float() - ref).norm() / ref.norm())


@benchmark()
def run_kimik3_a4w4_prefill(M, W=None, raw=None):
    """fused_moe: time, and error vs the fp32 reference."""
    if W is None:
        W, raw = make_weights()
    x = activations(M)
    tw, ti = routing(M)
    ref = run_torch(x, tw, ti, raw)
    flops = 2 * M * TOPK * (D * 2 * INTER + INTER * D)
    nbytes = E * (2 * INTER * D + D * INTER) // 2 + 2 * M * D * x.element_size()
    out, us = run_perftest(run_aiter, x, tw, ti, W)
    err = checkAllclose(
        ref,
        out.to(dtypes.fp32),
        rtol=RTOL,
        atol=ATOL,
        tol_err_ratio=TOL_ERR_RATIO,
        msg=f"Kimi-K3.1 A4W4 fused_moe M={M}",
    )
    rel = rel_l2(out, ref)
    assert err <= TOL_ERR_RATIO, f"{err:.2%} of elements outside tolerance"
    assert rel < MAX_REL_L2, f"relative L2 {rel:.4f} vs fp32 reference"
    return {
        "gfx": get_gfx_runtime(),
        "us": us,
        "TFLOPS": flops / us / 1e6,
        "TB/s": nbytes / us / 1e6,
        "err": err,
        "relL2": rel,
    }


def check_row_strided_input_is_bitwise_dense(M, W):
    """A column slice of a wider tensor gives the dense input's output bit for
    bit, and reaches the stage-1 MXFP4 quant without a copy."""
    import aiter.fused_moe as fm

    x = activations(M, 896 if M > 4096 else 1536 + 896)
    assert not x.is_contiguous()
    tw, ti = routing(M)
    stages, quant = fm.fused_moe_2stages, fm.fused_dynamic_mxfp4_quant_moe_sort
    seen = {"stages": [], "quant": []}

    def stages_spy(*args, **kwargs):
        seen["stages"].append(kwargs.get("_row_strided_input"))
        return stages(*args, **kwargs)

    def quant_spy(hidden_states, *args, **kwargs):
        seen["quant"].append(hidden_states.is_contiguous())
        return quant(hidden_states, *args, **kwargs)

    saved = fm._MOE_ROW_STRIDED_QUANT_INPUT
    fm._MOE_ROW_STRIDED_QUANT_INPUT = True
    fm.fused_moe_2stages, fm.fused_dynamic_mxfp4_quant_moe_sort = stages_spy, quant_spy
    try:
        strided = run_aiter(x, tw, ti, W)
    finally:
        fm.fused_moe_2stages, fm.fused_dynamic_mxfp4_quant_moe_sort = stages, quant
        fm._MOE_ROW_STRIDED_QUANT_INPUT = saved
    # the stage-1 quant reads the slice; a stage-2 quant, if any, a dense buffer
    assert seen["stages"] == [True], f"M={M}: _row_strided_input {seen['stages']}"
    assert seen["quant"][:1] == [False], f"M={M}: quant inputs dense {seen['quant']}"
    dense = run_aiter(x.contiguous(), tw, ti, W)
    assert torch.equal(strided, dense), f"M={M}: row-strided != dense"


def check_fused_quant_sort_takes_the_row_stride(M=200):
    """The fused MXFP4 quant + sort kernel (fused_dynamic_mxfp4_quant_moe_sort's
    path up to 8 * 256 / topk rows) reads a row-strided input as its dense copy:
    every byte it writes is the same (outputs pre-filled with a sentinel)."""
    from aiter.fused_moe import moe_sorting
    from aiter.ops.quant import fused_dynamic_mx_quant_moe_sort_hip

    x = activations(M, 896)
    tw, ti = routing(M)
    sorted_ids, _, _, num_valid, _ = moe_sorting(ti, tw, E, D, dtypes.bf16, 32)
    outs = []
    for inp in (x, x.contiguous()):
        out = torch.full((M, D // 2), 0x5A, dtype=torch.uint8, device="cuda")
        scale = torch.full(
            ((sorted_ids.shape[0] + 31) // 32 * 32, D // 32),
            0x5A,
            dtype=torch.uint8,
            device="cuda",
        )
        fused_dynamic_mx_quant_moe_sort_hip(
            out.view(dtypes.fp4x2),
            scale.view(dtypes.fp8_e8m0),
            inp,
            sorted_ids,
            num_valid,
            M,
            32,
            M * TOPK,
            32,
            None,
        )
        outs.append((out, scale))
    (q_s, s_s), (q_d, s_d) = outs
    assert torch.equal(q_s, q_d) and torch.equal(s_s, s_d), "row-strided != dense"


def check_tier_row_is_bitwise_the_bucket_row(M, W):
    """2049..3584 tokens on the 3584 tier row give the 4096 row's output."""
    import aiter.fused_moe as fm
    from aiter.moev2.dispatch import tuned

    x = activations(M)
    tw, ti = routing(M)
    token, tiers = tuned.tuned_token, tuned._shape_tiers
    keyed = []

    def token_spy(*args, **kwargs):
        keyed.append(token(*args, **kwargs))
        return keyed[-1]

    tuned.tuned_token = token_spy
    try:
        tier = run_aiter(x, tw, ti, W)
        assert keyed and set(keyed) == {3584}, f"M={M}: keyed on {keyed}"
        # no tiers: every shape keys on its bucket
        tuned._shape_tiers = dict
        fm.get_2stage_cfgs.cache_clear()
        del keyed[:]
        bucket = run_aiter(x, tw, ti, W)
        assert keyed and set(keyed) == {4096}, f"M={M}: keyed on {keyed}"
    finally:
        tuned.tuned_token, tuned._shape_tiers = token, tiers
        fm.get_2stage_cfgs.cache_clear()
    assert torch.equal(tier, bucket), f"M={M}: tier row != bucket row"


# ---- pytest ----------------------------------------------------------------


@pytest.fixture(scope="module")
def weights():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        pytest.skip("Kimi-K3.1 A4W4 rows are tuned for gfx950")
    return make_weights()


@pytest.fixture(autouse=True)
def _recipe_env(monkeypatch):
    monkeypatch.setenv("AITER_SITUV2_A4W4", "1")


@pytest.mark.parametrize("M", [2304, 8193, 16384])
def test_fused_moe_against_fp32_reference(weights, M):
    W, raw = weights
    run_kimik3_a4w4_prefill(M, W, raw)


@pytest.mark.parametrize("M", STRIDED_TOKENS)
def test_row_strided_input_is_bitwise_dense(weights, M):
    check_row_strided_input_is_bitwise_dense(M, weights[0])


def test_fused_quant_sort_takes_the_row_stride(weights):
    check_fused_quant_sort_takes_the_row_stride()


@pytest.mark.parametrize("M", TIER_TOKENS)
def test_tier_row_is_bitwise_the_bucket_row(weights, M):
    check_tier_row_is_bitwise_the_bucket_row(M, weights[0])


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "Kimi-K3.1 A4W4 MoE prefill unsupported on %s; skipping",
            get_gfx_runtime(),
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="Kimi-K3.1 TP8 A4W4 MoE prefill",
    )
    parser.add_argument(
        "-t",
        "--tokens",
        type=int,
        nargs="*",
        default=[2304, 3584, 8193, 16384],
        help="token counts (prefill chunk sizes)",
    )
    args = parser.parse_args()

    os.environ["AITER_SITUV2_A4W4"] = "1"
    torch.set_default_device("cuda")
    W, raw = make_weights()
    # the bitwise path-to-path checks also run under `python3 <this file>` (CI)
    for M in STRIDED_TOKENS:
        check_row_strided_input_is_bitwise_dense(M, W)
    check_fused_quant_sort_takes_the_row_stride()
    for M in TIER_TOKENS:
        check_tier_row_is_bitwise_the_bucket_row(M, W)
    aiter.logger.info("row-strided == dense and tier row == bucket row: bitwise")
    df = pd.DataFrame([run_kimik3_a4w4_prefill(M, W, raw) for M in args.tokens])
    df = df.drop(columns=["W", "raw"], errors="ignore")
    aiter.logger.info(
        "Kimi-K3.1 A4W4 MoE prefill summary (markdown):\n%s",
        df.to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
