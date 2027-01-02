# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""CK-Tile a8w4 (fp8 activations x MXFP4 weights) MoE stages run block_m=32 only.

The block_m=64 instance returned wrong results or NaN in both stages, for gated
(SiLU) and gate-only (ReLU2) experts (ROCm/aiter#9099). Direct callers now get
an error instead; block_m=32 matches a torch reference with MXFP8-rounded
activations.
"""

import pytest
import torch

from aiter import ActivationType, dtypes
from aiter.fused_moe import cktile_moe_stage1, cktile_moe_stage2, moe_sorting
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.quant import fused_dynamic_mxfp8_quant_moe_sort
from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

pytestmark = pytest.mark.skipif(
    get_gfx() != "gfx950", reason="the a8w4 CK-Tile MoE instances are gfx950-only"
)

E, TOPK, MODEL_DIM, INTER_DIM = 8, 2, 1024, 512
FP4_VALUES = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]


def _dequant_mxfp4(w, s):
    lut = torch.tensor(FP4_VALUES, device=w.device)
    v = torch.stack([lut[(w & 15).long()], lut[(w >> 4).long()]], -1).flatten(-2)
    return v * torch.exp2(s.float() - 127).repeat_interleave(32, -1)


def _mxfp8_round(x):
    g = x.float().view(*x.shape[:-1], -1, 32)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(2.0**-126)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = (g / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * scale).view(x.shape)


def _experts(gated):
    g = torch.Generator(device="cuda").manual_seed(0)
    n1 = 2 * INTER_DIM if gated else INTER_DIM

    def rnd(lo, hi, shape):
        return torch.randint(
            lo, hi, shape, dtype=torch.uint8, device="cuda", generator=g
        )

    w1, s1 = rnd(0, 256, (E, n1, MODEL_DIM // 2)), rnd(
        117, 121, (E, n1, MODEL_DIM // 32)
    )
    w2, s2 = rnd(0, 256, (E, MODEL_DIM, INTER_DIM // 2)), rnd(
        117, 121, (E, MODEL_DIM, INTER_DIM // 32)
    )
    w1s = shuffle_weight_a16w4(w1.view(dtypes.fp4x2), 16, gated)
    w2s = shuffle_weight_a16w4(w2.view(dtypes.fp4x2), 16, False)
    w1s.is_shuffled = w2s.is_shuffled = True
    s1s = shuffle_scale_a16w4(
        s1.view(dtypes.fp8_e8m0).reshape(-1, MODEL_DIM // 32), E, gated
    )
    s2s = shuffle_scale_a16w4(
        s2.view(dtypes.fp8_e8m0).reshape(-1, INTER_DIM // 32), E, False
    )
    return (w1s, s1s, w2s, s2s), (_dequant_mxfp4(w1, s1), _dequant_mxfp4(w2, s2))


def _inputs(tokens):
    g = torch.Generator(device="cuda").manual_seed(1)
    x = (torch.randn(tokens, MODEL_DIM, device="cuda", generator=g) * 0.5).bfloat16()
    ids = torch.stack(
        [torch.randperm(E, device="cuda", generator=g)[:TOPK] for _ in range(tokens)]
    ).int()
    weights = torch.rand(tokens, TOPK, device="cuda", generator=g).softmax(-1)
    return x, ids, weights


def _run(x, ids, weights, kernel_w, act, block_m):
    w1s, s1s, w2s, s2s = kernel_w
    tokens = x.shape[0]
    sid, sw, seid, nv, out = moe_sorting(
        ids, weights, E, MODEL_DIM, torch.bfloat16, block_size=block_m
    )
    a1, a1s = fused_dynamic_mxfp8_quant_moe_sort(
        x,
        sorted_ids=sid,
        num_valid_ids=nv,
        token_num=tokens,
        topk=TOPK,
        block_size=block_m,
    )
    mid = torch.empty(tokens, TOPK, INTER_DIM, dtype=torch.bfloat16, device="cuda")
    cktile_moe_stage1(
        a1,
        w1s,
        w2s,
        sid,
        seid,
        nv,
        mid,
        TOPK,
        block_m,
        a1s,
        s1s,
        activation=act,
        dtype=torch.bfloat16,
    )
    a2, a2s = fused_dynamic_mxfp8_quant_moe_sort(
        mid.view(-1, INTER_DIM),
        sorted_ids=sid,
        num_valid_ids=nv,
        token_num=tokens,
        topk=TOPK,
        block_size=block_m,
    )
    cktile_moe_stage2(
        a2.view(tokens, TOPK, -1),
        w1s,
        w2s,
        sid,
        seid,
        nv,
        out,
        TOPK,
        s2s,
        a2s,
        block_m,
        activation=act,
        sorted_weights=sw,
    )
    return out.float()


def _reference(x, ids, weights, ref_w, gated):
    w1d, w2d = ref_w
    xq = _mxfp8_round(x)
    out = torch.zeros(x.shape[0], MODEL_DIM, device="cuda")
    for e in ids.unique().tolist():
        t, s = torch.nonzero(ids == e, as_tuple=True)
        g = xq[t] @ w1d[e].T
        h = (
            torch.nn.functional.silu(g[:, :INTER_DIM]) * g[:, INTER_DIM:]
            if gated
            else torch.relu(g).square()
        )
        out.index_add_(
            0, t, (_mxfp8_round(h.bfloat16()) @ w2d[e].T) * weights[t, s, None]
        )
    return out


@pytest.mark.parametrize("act", [ActivationType.Silu, ActivationType.Relu2])
@pytest.mark.parametrize("tokens", [64, 1024])
def test_block_m_32_matches_reference(act, tokens):
    gated = act == ActivationType.Silu
    kernel_w, ref_w = _experts(gated)
    x, ids, weights = _inputs(tokens)
    got = _run(x, ids, weights, kernel_w, act, 32)
    want = _reference(x, ids, weights, ref_w, gated)
    assert torch.isfinite(got).all()
    assert ((got - want).norm() / want.norm()).item() < 0.02


@pytest.mark.parametrize("act", [ActivationType.Silu, ActivationType.Relu2])
def test_block_m_64_is_rejected(act):
    kernel_w, _ = _experts(act == ActivationType.Silu)
    x, ids, weights = _inputs(64)
    with pytest.raises(NotImplementedError, match="9099"):
        _run(x, ids, weights, kernel_w, act, 64)
