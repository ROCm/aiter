# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1 TP8 A4W4 MoE prefill (3584 / 384, 896 experts, top-16, per_1x32
MXFP4, SiTUv2 beta 4 / linear_beta 25, ``AITER_SITUV2_A4W4=1``), random MXFP4
weights, path against path (same arithmetic, so bitwise):

  - a row-strided activation (a column slice of a wider GEMM output) reaches
    the stage-1 MXFP4 quant without a copy and gives the dense input's output
    (``AITER_MOE_ROW_STRIDED_QUANT_INPUT``); so does the fused quant + sort
    kernel of small row counts;
  - 2049..3584 tokens key on the 3584-token tier row and give the 4096-token
    row's output (the tier only re-schedules the same arithmetic).

Accuracy: the tuned-CSV sweep of ``op_tests/test_moe_2stage.py`` checks these
rows' kernels against a torch reference. Run: python3 <this file>
"""

import math
import os

import torch

import aiter
from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime

E, TOPK, D, INTER = 896, 16, 3584, 384
STRIDED_TOKENS, TIER_TOKENS = (2304, 8193), (2049, 3000, 3584)
RECIPE = {
    "activation": ActivationType.Situv2,
    "quant_type": QuantType.per_1x32,
    "doweight_stage1": False,
    "gate_mode": "separated",
    "swiglu_limit": 0.0,
    "beta": 4.0,
    "linear_beta": 25.0,
}


def make_weights(seed=0):
    """Shuffled MXFP4 weights and scales for fused_moe."""
    from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

    g = torch.Generator(device="cuda").manual_seed(seed)
    quant = aiter.get_torch_quant(QuantType.per_1x32)

    def make(rows, cols, gate_up):
        qs, ss = [], []
        for _ in range(E // 32):
            w = torch.randn(32, rows, cols, dtype=torch.bfloat16, generator=g)
            q, s = quant(w.mul_(1.0 / math.sqrt(cols)), quant_dtype=dtypes.fp4x2)
            qs.append(q.view(32, rows, cols // 2))
            ss.append(s.view(32 * rows, -1))
        q, s = torch.cat(qs).view(dtypes.fp4x2), torch.cat(ss)
        w = moe_shuffle_weight(q, experts_cnt=E, is_guinterleave=False, gate_up=gate_up)
        s = moe_shuffle_scale(s, E, is_guinterleave=False, gate_up=gate_up)
        w.is_shuffled = True
        return w, s

    (w1, s1), (w2, s2) = make(2 * INTER, D, True), make(D, INTER, False)
    return w1, w2, s1, s2


def routing(M, seed=1):
    from aiter.fused_moe import fused_topk

    g = torch.Generator(device="cuda").manual_seed(seed * 1000 + M)
    score = torch.randn(M, E, dtype=torch.bfloat16, generator=g)
    score[:, :8] += 2.0  # skewed: a few hot experts, as in prefill
    tw, ti = fused_topk(torch.empty(M, D, dtype=torch.bfloat16), score, TOPK, True)
    return tw.float().contiguous(), ti.to(torch.int32).contiguous()


def activations(M, lead=0):
    """[M, D] bf16; with ``lead`` > 0 a column slice of an [M, lead + D] tensor."""
    g = torch.Generator(device="cuda").manual_seed(7 + M)
    wide = torch.randn(M, lead + D, dtype=torch.bfloat16, generator=g)
    return wide[:, lead:]


def run_aiter(x, tw, ti, W):
    from aiter.fused_moe import fused_moe

    w1, w2, s1, s2 = W
    return fused_moe(x, w1, w2, tw, ti, w1_scale=s1, w2_scale=s2, **RECIPE)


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
        seen["stages"].append(kwargs.get("is_row_strided"))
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
    assert seen["stages"] == [True], f"M={M}: is_row_strided {seen['stages']}"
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
    rows = (sorted_ids.shape[0] + 31) // 32 * 32
    outs = []
    for inp in (x, x.contiguous()):
        out = torch.full((M, D // 2), 0x5A, dtype=torch.uint8)
        scale = torch.full((rows, D // 32), 0x5A, dtype=torch.uint8)
        fused_dynamic_mx_quant_moe_sort_hip(
            out.view(dtypes.fp4x2),
            scale.view(dtypes.fp8_e8m0),
            inp,
            sorted_ids,
            num_valid,
            token_num=M,
            block_m=32,
            total_routes=M * TOPK,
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


def main():
    if get_gfx_runtime() != "gfx950":
        aiter.logger.warning(
            "Kimi-K3.1 A4W4 rows are tuned for gfx950; skipping on %s",
            get_gfx_runtime(),
        )
        return
    os.environ["AITER_SITUV2_A4W4"] = "1"
    torch.set_default_device("cuda")  # every tensor below but the generators
    W = make_weights()
    for M in STRIDED_TOKENS:
        check_row_strided_input_is_bitwise_dense(M, W)
    check_fused_quant_sort_takes_the_row_stride()
    for M in TIER_TOKENS:
        check_tier_row_is_bitwise_the_bucket_row(M, W)
    aiter.logger.info("row-strided == dense and tier row == bucket row: bitwise")


if __name__ == "__main__":
    main()
