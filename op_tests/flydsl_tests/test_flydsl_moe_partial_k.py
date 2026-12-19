# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""FlyDSL MoE stage 1 with a partial last K tile (model_dim not a multiple of tile_k).

Stage 1 runs a partial last K tile as a whole tile with its missing 128-K MFMA
steps skipped. A model_dim that is a multiple of 128 must match the same data
zero-padded to whole tiles; any other model_dim must be refused.

Run:
    pytest op_tests/flydsl_tests/test_flydsl_moe_partial_k.py -q
"""

import pytest
import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import fused_moe, fused_topk
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.kernels.mixed_moe_gemm_2stage import compile_mixed_moe_gemm1
from aiter.ops.flydsl.moe_kernels import flydsl_moe_stage1
from aiter.ops.quant import per_1x32_f8_scale_f8_quant
from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4
from aiter.utility.fp4_utils import e8m0_shuffle
from op_tests.flydsl_tests.test_flydsl_moe import (
    _check_close,
    _generate_a8w4_gui_data,
)


def _require_gfx950():
    if get_gfx_runtime() != "gfx950":
        pytest.skip("gfx950 FlyDSL required")


def test_flydsl_stage1_rejects_partial_k_step():
    """Stage 1 skips whole 128-K steps only; any other partial last K tile must raise."""
    with pytest.raises(ValueError, match="model_dim=4160 not divisible by 128"):
        compile_mixed_moe_gemm1(
            model_dim=4160,
            inter_dim=2048,
            experts=32,
            topk=4,
            tile_m=128,
            tile_n=128,
            tile_k=256,
            doweight_stage1=False,
            a_dtype="fp8",
            b_dtype="fp8",
            out_dtype="bf16",
        )


@pytest.mark.parametrize(("model_dim", "token"), [(384, 16), (4224, 4096)])
def test_flydsl_mxfp8_partial_k_tile_matches_padded(model_dim, token):
    """A model_dim with a partial last K tile matches the same weights zero-padded to whole tiles."""
    _require_gfx950()
    E, inter_dim, topk = 8, 512, 2
    pad = -model_dim % 256
    torch.manual_seed(0)
    x = torch.randn(token, model_dim, dtype=torch.bfloat16, device="cuda")
    w1 = torch.randn(E, 2 * inter_dim, model_dim, dtype=torch.bfloat16, device="cuda")
    w2 = torch.randn(E, model_dim, inter_dim, dtype=torch.bfloat16, device="cuda")
    w1, w2 = w1 / model_dim**0.5, w2 / inter_dim**0.5
    score = torch.randn(token, E, device="cuda")
    topk_weights, topk_ids = fused_topk(x, score, topk, True)

    def run(x, w1, w2):
        q1, s1 = per_1x32_f8_scale_f8_quant(
            w1, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
        )
        q2, s2 = per_1x32_f8_scale_f8_quant(
            w2, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
        )
        return fused_moe(
            x,
            shuffle_weight_a16w4(q1.view(w1.shape), 16, True),
            shuffle_weight_a16w4(q2.view(w2.shape), 16, False),
            topk_weights,
            topk_ids,
            w1_scale=shuffle_scale_a16w4(s1, E, True),
            w2_scale=e8m0_shuffle(s2),
            quant_type=QuantType.per_1x32,
            activation=ActivationType.Silu,
            gate_mode="interleave",
        ).float()

    pad_last = torch.nn.functional.pad
    out = run(x, w1, w2)
    ref = run(
        pad_last(x, (0, pad)), pad_last(w1, (0, pad)), pad_last(w2, (0, 0, 0, pad))
    )
    torch.testing.assert_close(out, ref[:, :model_dim], atol=0, rtol=0)


@pytest.mark.parametrize("model_dim", [384, 4224])
def test_flydsl_stage1_a8w4_partial_k_tile(model_dim):
    """Stage 1 with fp4 weights and a partial last K tile matches the torch reference."""
    _require_gfx950()
    data = _generate_a8w4_gui_data(16, model_dim, 256, 8, 2, 32)
    out = flydsl_moe_stage1(
        a=data["a_q"],
        w1=data["w1_shuf"],
        sorted_token_ids=data["sorted_ids"],
        sorted_expert_ids=data["sorted_expert_ids"],
        num_valid_ids=data["num_valid_ids"],
        topk=2,
        tile_m=32,
        tile_n=256,
        tile_k=256,
        a_dtype="fp8",
        b_dtype="fp4",
        out_dtype="bf16",
        act="swiglu",
        gate_mode="interleave",
        w1_scale=data["w1_scale_shuf"],
        a1_scale=data["a_scale_sort"],
        inter_dim_pad=data["inter_pad"],
        model_dim_pad=0,
    )
    ref = data["ref_stage1"].float()
    out = out.view(ref.shape).float()
    label = f"stage1_a8w4_partial_k_d{model_dim}"
    _check_close(ref, out, label, atol=2e-2, rtol=2e-2, max_err_ratio=0)
    err = ((out - ref).norm() / ref.norm()).item()
    assert err < 1e-2, f"{label}: rel L2 {err:.3g}"
