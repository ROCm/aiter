# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.topk import biased_grouped_topk_hip, biased_grouped_topk_split


@pytest.mark.parametrize("tokens", [0, 1, 64, 4096])
@pytest.mark.parametrize("input_scale", [0.0, 2.75])
def test_biased_grouped_topk_split(tokens, input_scale):
    if not torch.cuda.is_available() or get_gfx_runtime() not in ("gfx950", "gfx1250"):
        pytest.skip("gfx950 or gfx1250 required")

    torch.manual_seed(0)
    experts, topk, route_scale = 256, 8, 1.7
    storage = torch.randn(tokens, 2 * experts + 8, dtype=torch.float32, device="cuda")
    parts = storage[:, : 2 * experts]
    bias = torch.randn(experts, dtype=torch.float32, device="cuda") * 0.05
    bias[:32] = 0.5
    logits = (parts[:, :experts] + parts[:, experts:]) * input_scale
    weights = torch.empty(tokens, topk, dtype=torch.float32, device="cuda")
    ids = torch.empty(tokens, topk, dtype=torch.int32, device="cuda")
    biased_grouped_topk_hip(logits, bias, weights, ids, 1, 1, True, route_scale)

    actual_weights, actual_ids = biased_grouped_topk_split(
        parts, bias, topk, input_scale, route_scale
    )
    torch.testing.assert_close(actual_ids, ids, rtol=0, atol=0)
    torch.testing.assert_close(actual_weights, weights, rtol=0, atol=0)
