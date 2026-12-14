# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CK 2-stage MoE with hidden or intermediate sizes that are not multiples of the block tile.

ck_moe_stage1 and ck_moe_stage2 swap in the PadK twin of the dispatched bf16/fp16
kernel, which pads N and K inside the kernel, so the weights keep their logical size.
"""

import pytest
import torch

import aiter
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import (
    ck_moe_stage1,
    fused_moe,
    moe_sorting,
    torch_moe,
)
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.shuffle import shuffle_weight

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() not in ("gfx942", "gfx950"),
    reason="CK 2-stage MoE instances are built for gfx942 and gfx950",
)

EXPERTS = 8
TOPK = 2


def _make_moe(tokens, model_dim, inter_dim, dtype=dtypes.bf16):
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(tokens, model_dim, generator=gen, device="cuda") / 10
    w1 = torch.randn(EXPERTS, 2 * inter_dim, model_dim, generator=gen, device="cuda")
    w2 = torch.randn(EXPERTS, model_dim, inter_dim, generator=gen, device="cuda")
    score = torch.randn(tokens, EXPERTS, generator=gen, device="cuda")
    topk_weights, topk_ids = torch.topk(score.softmax(-1), TOPK, dim=-1)
    return (
        x.to(dtype),
        (w1 / 10).to(dtype),
        (w2 / 10).to(dtype),
        topk_weights.float(),
        topk_ids.to(dtypes.i32),
    )


def _run_ck_stages(x, w1, w2, topk_weights, topk_ids, inter_dim, block_m):
    model_dim = x.shape[-1]
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, out = moe_sorting(
        topk_ids, topk_weights, EXPERTS, model_dim, x.dtype, block_m
    )[:5]
    a2 = torch.empty(x.shape[0], TOPK, inter_dim, dtype=x.dtype, device="cuda")
    ck_moe_stage1(
        x,
        w1,
        w2,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        a2,
        TOPK,
        block_m,
        None,
        None,
        activation=ActivationType.Silu,
        dtype=x.dtype,
    )
    aiter.ck_moe_stage2_fwd(
        a2,
        w1,
        w2,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        out,
        TOPK,
        "",
        None,
        None,
        block_m,
        sorted_weights,
        QuantType.No,
        ActivationType.Silu,
    )
    return out


def _assert_matches_reference(out, ref):
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)


# 96 and 224 are multiples of 32 only and 2880 of 64 only, so no 64- or 128-wide tile
# divides them all; 1024, 192 and 256 keep the unpadded kernels.
@pytest.mark.parametrize("model_dim", [96, 1024, 2880])
@pytest.mark.parametrize("inter_dim", [192, 224, 256])
@pytest.mark.parametrize("block_m", [32, 64, 128, 256])
@pytest.mark.parametrize("dtype", [dtypes.bf16, dtypes.fp16])
def test_ck_moe_stages_unaligned_dims(model_dim, inter_dim, block_m, dtype):
    x, w1, w2, topk_weights, topk_ids = _make_moe(128, model_dim, inter_dim, dtype)
    ref = torch_moe(x, w1, w2, topk_weights, topk_ids)
    w1, w2 = shuffle_weight(w1, (16, 16)), shuffle_weight(w2, (16, 16))

    out = _run_ck_stages(x, w1, w2, topk_weights, topk_ids, inter_dim, block_m)

    _assert_matches_reference(out, ref)


@pytest.mark.parametrize("model_dim,inter_dim", [(96, 224), (1024, 224), (2880, 256)])
# fused_moe picks block_m 32, 64 and 128 for these token counts on 256- and 304-CU GPUs.
@pytest.mark.parametrize("tokens", [1, 2560, 5120])
def test_fused_moe_unaligned_dims(model_dim, inter_dim, tokens):
    x, w1, w2, topk_weights, topk_ids = _make_moe(tokens, model_dim, inter_dim)
    ref = torch_moe(x, w1, w2, topk_weights, topk_ids)
    w1, w2 = shuffle_weight(w1, (16, 16)), shuffle_weight(w2, (16, 16))

    out = fused_moe(x, w1, w2, topk_weights, topk_ids)

    assert out.shape == (tokens, model_dim)
    _assert_matches_reference(out, ref)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
