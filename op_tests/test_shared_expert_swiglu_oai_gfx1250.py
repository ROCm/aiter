# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""SwiGLU-OAI in the fused FP8 shared gate/up on gfx1250 (one GPU).

SwiGLU-OAI and SiLU each have to match their own torch reference and miss the
other's: a whole-layer accuracy tolerance cannot tell them apart.
"""

import pytest
import torch

pytest.importorskip("flydsl", reason="the shared FFN is built with FlyDSL")

from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.shuffle import shuffle_weight
from aiter.utility import fp4_utils

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not get_gfx_runtime().startswith("gfx1250"),
    reason="the fused shared gate/up is a gfx1250 kernel",
)

HIDDEN, INTER, EXPERTS, LIMIT = 1024, 512, 2, 7.0


def _quant(value, block_rows=1):
    """MXFP8 with 1x32 activation or 32x32 weight scales (torch reference)."""
    rows, columns = value.shape[-2:]
    blocks = value.float().reshape(
        *value.shape[:-2], rows // block_rows, block_rows, columns // 32, 32
    )
    amax = blocks.abs().amax(dim=(-3, -1), keepdim=True).clamp_min(1e-10)
    scales = fp4_utils.f32_to_mx_e8m0_scale(amax, dtype=fp4_utils.MxDtypeInt.FP8_E4M3)
    payload = (blocks / fp4_utils.e8m0_to_f32(scales)).to(torch.float8_e4m3fn)
    scales = scales.view(torch.uint8).squeeze(-1).squeeze(-2)
    return payload.reshape(value.shape), scales.contiguous()


def _dequant(payload, scales, block_rows=1):
    scale = fp4_utils.e8m0_to_f32(scales)
    scale = scale.repeat_interleave(block_rows, -2).repeat_interleave(32, -1)
    return payload.float() * scale


def _silu(gate, up, limit):
    if limit > 0:
        gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
    return torch.nn.functional.silu(gate) * up


def _swiglu_oai(gate, up, limit):
    gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
    return gate * torch.sigmoid(1.702 * gate) * (up + 1.0)


def _reference(x_dq, w1_dq, w2_dq, act, limit):
    outputs = []
    for w1, w2 in zip(w1_dq, w2_dq):
        gate_up = (x_dq @ w1.t()).to(dtypes.bf16).float()
        a2 = act(gate_up[:, 0::2], gate_up[:, 1::2], limit).to(dtypes.bf16)
        a2 = _dequant(*_quant(a2))
        outputs.append((a2 @ w2.t()).to(dtypes.bf16).float())
    return torch.stack(outputs)


def _rel(a, b):
    return ((a - b).norm() / b.norm()).item()


@pytest.mark.parametrize("tokens", [7, 64])
def test_shared_gate_up_swiglu_oai_matches_its_reference(tokens):
    from aiter.ops.flydsl.shared_expert import SharedExperts

    torch.manual_seed(0)
    dev = "cuda"
    # Scaled so the gate and up reach the clamp: a limit that never bites
    # would not tell the clamp's order from the activation's.
    x = (torch.randn(tokens, HIDDEN, device=dev) * 3).to(dtypes.bf16)
    w1 = (torch.randn(EXPERTS, 2 * INTER, HIDDEN, device=dev) * 0.06).to(dtypes.bf16)
    w2 = (torch.randn(EXPERTS, HIDDEN, INTER, device=dev) * 0.06).to(dtypes.bf16)
    xq, xs = _quant(x)
    w1q, w1s = _quant(w1, 32)
    w2q, w2s = _quant(w2, 32)
    x_dq = _dequant(xq, xs)
    w1_dq, w2_dq = _dequant(w1q, w1s, 32), _dequant(w2q, w2s, 32)
    gate_up = torch.einsum("mh,enh->emn", x_dq, w1_dq)
    assert (gate_up[..., 0::2] > LIMIT).any() and (
        gate_up[..., 1::2].abs() > LIMIT
    ).any()

    shared = SharedExperts(
        xq.contiguous(),
        xs.contiguous(),
        shuffle_weight(w1q, layout=(16, 16)),
        w1s,
        shuffle_weight(w2q, layout=(16, 16)),
        w2s,
    )
    oai_ref = _reference(x_dq, w1_dq, w2_dq, _swiglu_oai, LIMIT)
    silu_ref = _reference(x_dq, w1_dq, w2_dq, _silu, LIMIT)

    oai = shared.forward(LIMIT, swiglu_oai=True).float().clone()
    silu = shared.forward(LIMIT).float().clone()

    # Each kernel is on its own reference ...
    assert _rel(oai, oai_ref) < 0.03, _rel(oai, oai_ref)
    assert _rel(silu, silu_ref) < 0.03, _rel(silu, silu_ref)
    # ... and not on the other's.
    assert _rel(oai, silu_ref) > 10 * _rel(oai, oai_ref)
    assert _rel(silu, oai_ref) > 10 * _rel(silu, silu_ref)
