# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1 TP8 A4W4 MoE prefill (3584 / 384, 896 experts, top-16, per_1x32
MXFP4, SiTUv2 beta 4 / linear_beta 25; ``AITER_SITUV2_A4W4=1`` as the model's
recipe sets it), random MXFP4 weights.

Against an fp32 torch MoE reference (``aiter.moev2.reference.torch_moe``, with
the activations quantized to MXFP4 per 1x32 before each GEMM as the kernels do):

  - the shared-exponential SiTUv2 epilogue (``AITER_MOE_SITUV2_FAST``, GEMM1
    kernel ``..._situv2f_...``) and the exact epilogue are both within the A4W4
    tolerance of the reference, and the fast call does select ``situv2f``;
  - the fast epilogue stays within max abs 0.05 / relative L2 1e-2 of the
    exact one (path against path: only a few MXFP4 roundings may flip).

Path against path (same arithmetic, so bitwise):

  - a row-strided activation (a column slice of a wider GEMM output) gives the
    dense input's output bit for bit (``AITER_MOE_ROW_STRIDED_QUANT_INPUT``);
  - 2049..3584 tokens on the 3584-token tier row give the 4096-token row's
    output bit for bit (the tier only re-schedules the same arithmetic).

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
# A4W4 tolerance: both activations are rounded to MXFP4, and the kernels round
# the GEMM1 output to bf16 before its MXFP4 quant, so a few elements land on the
# other side of an FP4 rounding boundary than in the reference.
ATOL, RTOL, TOL_ERR_RATIO, MAX_REL_L2 = 0.05, 0.05, 1e-3, 0.05
# situv2f against the exact epilogue (both through the same kernels otherwise):
# only the MXFP4 rounding of a few GEMM1 outputs may flip.
FAST_MAX_ABS, FAST_MAX_REL_L2 = 0.05, 1e-2
STRIDED_TOKENS, TIER_TOKENS = (2304, 8193), (2049, 3000, 3584)
SUPPORTED_GFX = ["gfx950"]

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("a_dtype, act", [("fp4", "situv2f"), ("fp8", "situv2")])
def test_situv2f_is_a4w4_only(monkeypatch, a_dtype, act):
    """Beta-4 SiTUv2 takes situv2f on FP4 activations only; A8W4 keeps situv2."""
    import aiter.ops.flydsl.mxfp4_gemm1_kernels as g1

    class Picked(Exception):
        pass

    def pick(**kw):
        raise Picked(kw["act"])

    monkeypatch.setattr(g1, "_SITUV2_FAST", True)
    monkeypatch.setattr(g1, "_assert_supported", pick)
    # unused: the act is picked before any operand is read
    args = dict.fromkeys(
        (
            "a_quant",
            "a_scale_sorted_shuffled",
            "w1_u8",
            "w1_scale_u8",
            "sorted_expert_ids",
            "cumsum_tensor",
            "m_indices",
            "inter_sorted_quant",
            "inter_sorted_shuffled_scale",
            "hidden_states",
        )
    )
    with pytest.raises(Picked) as picked:
        g1.flydsl_mxfp4_gemm1(
            **args,
            n_tokens=1,
            BM=32,
            use_nt=False,
            inline_quant=False,
            NE=E,
            D_HIDDEN=D,
            D_INTER=INTER,
            topk=TOPK,
            a_dtype=a_dtype,
            act="situv2",
            situ_beta=BETA,
        )
    assert picked.value.args == (act,)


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


def gemm1_kernels(fn):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return {
        e.name
        for e in prof.events()
        if e.device_type.name == "CUDA" and "gemm1" in e.name
    }


class situv2_epilogue:
    """Select the shared-exponential (``fast=True``) or the exact SiTUv2 epilogue."""

    def __init__(self, fast):
        self.fast = fast

    def __enter__(self):
        import aiter.fused_moe as fm
        import aiter.ops.flydsl.mxfp4_gemm1_kernels as g1

        self.saved = g1._SITUV2_FAST
        g1._SITUV2_FAST = self.fast
        fm.get_2stage_cfgs.cache_clear()

    def __exit__(self, *exc):
        import aiter.fused_moe as fm
        import aiter.ops.flydsl.mxfp4_gemm1_kernels as g1

        g1._SITUV2_FAST = self.saved
        fm.get_2stage_cfgs.cache_clear()


def rel_l2(out, ref):
    return float((out.float() - ref).norm() / ref.norm())


@benchmark()
def run_kimik3_a4w4_prefill(M, W=None, raw=None):
    """fused_moe with each SiTUv2 epilogue: time, and error vs the fp32 reference."""
    if W is None:
        W, raw = make_weights()
    x = activations(M)
    tw, ti = routing(M)
    # every row: the fast epilogue changes only the few rows where an MXFP4
    # rounding of the GEMM1 output flips
    ref = run_torch(x, tw, ti, raw)
    outs = {}
    flops = 2 * M * TOPK * (D * 2 * INTER + INTER * D)
    nbytes = E * (2 * INTER * D + D * INTER) // 2 + 2 * M * D * x.element_size()
    ret = {"gfx": get_gfx_runtime()}
    for name, fast in (("situv2f", True), ("exact", False)):
        with situv2_epilogue(fast):
            kernels = gemm1_kernels(lambda: run_aiter(x, tw, ti, W))
            assert any(
                ("situv2f" in k) == fast for k in kernels
            ), f"{name}: GEMM1 kernels {sorted(kernels)}"
            assert all(("situv2f" in k) == fast for k in kernels), sorted(kernels)
            out, us = run_perftest(run_aiter, x, tw, ti, W)
        err = checkAllclose(
            ref,
            out.to(dtypes.fp32),
            rtol=RTOL,
            atol=ATOL,
            tol_err_ratio=TOL_ERR_RATIO,
            msg=f"{name}: Kimi-K3.1 A4W4 fused_moe M={M}",
        )
        rel = rel_l2(out, ref)
        assert err <= TOL_ERR_RATIO, f"{name}: {err:.2%} of elements outside tolerance"
        assert rel < MAX_REL_L2, f"{name}: relative L2 {rel:.4f} vs fp32 reference"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
        ret[f"{name} relL2"] = rel
        outs[name] = out.float()
    diff = outs["situv2f"] - outs["exact"]
    fast_abs = float(diff.abs().max())
    fast_rel = float(diff.norm() / outs["exact"].norm())
    assert fast_abs < FAST_MAX_ABS, f"situv2f vs exact: max abs {fast_abs}"
    assert fast_rel < FAST_MAX_REL_L2, f"situv2f vs exact: relative L2 {fast_rel}"
    ret["situv2f vs exact maxabs"] = fast_abs
    ret["situv2f vs exact relL2"] = fast_rel
    return ret


def check_row_strided_input_is_bitwise_dense(M, W):
    """A column slice of a wider tensor gives the dense input's output bit for bit."""
    import aiter.fused_moe as fm

    x = activations(M, 896 if M > 4096 else 1536 + 896)
    assert not x.is_contiguous()
    tw, ti = routing(M)
    saved = fm._MOE_ROW_STRIDED_QUANT_INPUT
    fm._MOE_ROW_STRIDED_QUANT_INPUT = True
    try:
        strided = run_aiter(x, tw, ti, W)
        dense = run_aiter(x.contiguous(), tw, ti, W)
    finally:
        fm._MOE_ROW_STRIDED_QUANT_INPUT = saved
    assert torch.equal(strided, dense), f"M={M}: row-strided != dense"


def check_tier_row_is_bitwise_the_bucket_row(M, W):
    """2049..3584 tokens on the 3584 tier row give the 4096 row's output."""
    import aiter.fused_moe as fm

    x = activations(M)
    tw, ti = routing(M)
    assert fm._tuned_M(M) == 3584
    tier = run_aiter(x, tw, ti, W)
    saved = fm._tuned_M
    fm._tuned_M = fm.get_padded_M
    fm.get_2stage_cfgs.cache_clear()
    try:
        bucket = run_aiter(x, tw, ti, W)
    finally:
        fm._tuned_M = saved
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


@pytest.mark.parametrize("M", [2304, 16384])
def test_situv2_epilogues_against_fp32_reference(weights, M):
    W, raw = weights
    run_kimik3_a4w4_prefill(M, W, raw)


@pytest.mark.parametrize("M", STRIDED_TOKENS)
def test_row_strided_input_is_bitwise_dense(weights, M):
    check_row_strided_input_is_bitwise_dense(M, weights[0])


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
        description="Kimi-K3.1 TP8 A4W4 MoE prefill: SiTUv2 epilogues",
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
    for M in TIER_TOKENS:
        check_tier_row_is_bitwise_the_bucket_row(M, W)
    aiter.logger.info("row-strided == dense and tier row == bucket row: bitwise")
    for a_dtype, act in (("fp4", "situv2f"), ("fp8", "situv2")):
        with pytest.MonkeyPatch.context() as mp:
            test_situv2f_is_a4w4_only(mp, a_dtype, act)
    aiter.logger.info("situv2f only for FP4 activations: checked")
    df = pd.DataFrame([run_kimik3_a4w4_prefill(M, W, raw) for M in args.tokens])
    df = df.drop(columns=["W", "raw"], errors="ignore")
    aiter.logger.info(
        "Kimi-K3.1 A4W4 MoE prefill summary (markdown):\n%s",
        df.to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
