# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Regression test for #8984: the MoE entry points below must treat a zero
# token count as a no-op, answered before the tuned-config lookup (or, for
# fused_moe_1stage, before the first kernel dispatch) rather than after.
# An idle data-parallel rank's dummy step is exactly this shape (#8958).

import torch

from aiter.fused_moe import fused_moe_1stage, fused_moe_2stages
from aiter.fused_moe_dp_shared_expert import fused_moe_dp_share_expert
from aiter.ops.enum import ActivationType, QuantType
from aiter.utility import dtypes

E, MODEL_DIM, INTER_DIM = 2, 64, 32


def _weights():
    w1 = torch.zeros((E, INTER_DIM, MODEL_DIM), dtype=dtypes.bf16, device="cuda")
    w2 = torch.zeros((E, MODEL_DIM, INTER_DIM), dtype=dtypes.bf16, device="cuda")
    return w1, w2


def test_fused_moe_2stages_returns_empty_result_for_token_num_zero():
    w1, w2 = _weights()
    hidden_states = torch.zeros((0, MODEL_DIM), dtype=dtypes.bf16, device="cuda")
    moe_out = torch.zeros((0, MODEL_DIM), dtype=dtypes.bf16, device="cuda")
    out = fused_moe_2stages(
        hidden_states,
        w1,
        w2,
        2,
        None,
        None,
        None,
        None,
        moe_out,
        False,
        32,
        quant_type=QuantType.No,
    )
    assert out.shape == (0, MODEL_DIM)
    assert out.dtype == dtypes.bf16


def test_fused_moe_1stage_returns_empty_result_for_token_num_zero():
    w1, w2 = _weights()
    hidden_states = torch.zeros((0, MODEL_DIM), dtype=dtypes.bf16, device="cuda")
    moe_buf = torch.zeros((0, MODEL_DIM), dtype=dtypes.bf16, device="cuda")
    out = fused_moe_1stage(
        hidden_states,
        w1,
        w2,
        2,
        None,
        None,
        None,
        None,
        moe_buf,
        False,
        quant_type=QuantType.No,
        activation=ActivationType.Silu,
    )
    assert out is moe_buf
    assert out.shape == (0, MODEL_DIM)


def test_fused_moe_dp_share_expert_returns_empty_result_for_m_zero():
    w1, w2 = _weights()
    hidden_states = torch.zeros((0, MODEL_DIM), dtype=dtypes.bf16, device="cuda")
    out = fused_moe_dp_share_expert(hidden_states, w1, w2, quant_type=QuantType.No)
    assert out.shape == (0, MODEL_DIM)
    assert out.dtype == dtypes.bf16
