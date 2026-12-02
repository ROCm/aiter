# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Stochastic rounding of the pre-routed A4W4 dgrad operands (dY and dH)."""

import pytest
import torch
from test_sonic_mxfp4 import decode

from aiter.ops.triton.gemm.grouped.sonic_mxfp4 import pack_grouped_mxfp4_weights
from aiter.ops.triton.moe.sonic_mxfp4 import (
    DGRAD_SR_API_VERSION,
    moe_pre_routed_a4w4,
)
from aiter.ops.triton.quant.quant import dynamic_mxfp4_quant

COUNTS = (37, 0, 64, 27)
H, I = 128, 64


class Reserve:
    """Hand out consecutive Philox counter ranges and record every request."""

    def __init__(self, seed, offset=0):
        self.seed, self.offset, self.requests = seed, offset, []

    def __call__(self, counters):
        self.requests.append(counters)
        offset = self.offset
        self.offset += counters
        return self.seed, offset


def _problem(seed=211):
    torch.manual_seed(seed)
    rows = sum(COUNTS)
    x = torch.randn((rows, H), dtype=torch.bfloat16, device="cuda")
    w1 = torch.randn((len(COUNTS), H, 2 * I), dtype=torch.bfloat16, device="cuda")
    w2 = torch.randn((len(COUNTS), I, H), dtype=torch.bfloat16, device="cuda")
    scores = torch.rand((rows,), dtype=torch.float32, device="cuda")
    dout = torch.randn_like(x)
    return x, scores, w1 * 0.02, w2 * 0.02, dout


def _run(problem, dgrad_sr=None, **kwargs):
    x, scores, w1, w2, dout = problem
    leaves = [t.detach().clone().requires_grad_() for t in (x, scores, w1, w2)]
    if dgrad_sr is not None:
        kwargs["dgrad_sr"] = dgrad_sr
    out = moe_pre_routed_a4w4(leaves[0], leaves[1], COUNTS, leaves[2], leaves[3], **kwargs)
    (out * dout).sum().backward()
    return out.detach(), [t.grad for t in leaves]


def _exact_dgrad_dx(problem):
    """dX with MXFP4 forward and weights but unquantized dgrad activations."""
    x, scores, w1, w2, dout = problem
    wf1 = decode(*pack_grouped_mxfp4_weights(w1.transpose(1, 2)))
    wd1 = decode(*pack_grouped_mxfp4_weights(w1))
    wd2 = decode(*pack_grouped_mxfp4_weights(w2))
    refs, start = [], 0
    for e, count in enumerate(COUNTS):
        if count == 0:
            continue
        xx = x[start : start + count].contiguous()
        dd = dout[start : start + count].float()
        ss = scores[start : start + count, None]
        hh = (decode(*dynamic_mxfp4_quant(xx)) @ wf1[e].T).to(torch.bfloat16).float()
        gate, up = hh.chunk(2, dim=-1)
        sig = torch.sigmoid(gate)
        da = (dd @ wd2[e].T).to(torch.bfloat16).float() * ss
        dh = torch.cat((da * up * sig * (1 + gate * (1 - sig)), da * gate * sig), -1)
        refs.append(dh.to(torch.bfloat16).float() @ wd1[e].T)
        start += count
    return torch.cat(refs)


def _relative(actual, reference):
    return float((actual.float() - reference).norm() / reference.norm())


def test_api_version():
    assert DGRAD_SR_API_VERSION == 1


def test_off_matches_default_bitwise():
    problem = _problem()
    out_a, grads_a = _run(problem)
    out_b, grads_b = _run(problem, dgrad_sr=None)
    assert torch.equal(out_a, out_b)
    for a, b in zip(grads_a, grads_b):
        assert torch.equal(a, b)


def test_reserves_one_range_per_operand_and_leaves_forward_and_wgrad():
    problem = _problem()
    out_rtn, (dx_rtn, ds_rtn, dw1_rtn, dw2_rtn) = _run(problem)
    reserve = Reserve(seed=7)
    out_sr, (dx_sr, ds_sr, dw1_sr, dw2_sr) = _run(problem, dgrad_sr=reserve)
    rows = sum(COUNTS)
    assert reserve.requests == [rows * H // 8, rows * 2 * I // 8]
    # Forward, router gradient and FC2 Wgrad read only unquantized dY.
    assert torch.equal(out_sr, out_rtn)
    assert torch.equal(ds_sr, ds_rtn)
    assert torch.equal(dw2_sr, dw2_rtn)
    # dX and FC1 Wgrad see the stochastically rounded dgrad chain.
    assert not torch.equal(dx_sr, dx_rtn)
    assert not torch.equal(dw1_sr, dw1_rtn)
    assert torch.isfinite(dx_sr).all() and torch.isfinite(dw1_sr).all()


def test_same_counters_reproduce_and_new_counters_change_noise():
    problem = _problem()
    _, (dx_a, *_rest) = _run(problem, dgrad_sr=Reserve(seed=11, offset=0))
    _, (dx_b, *_rest) = _run(problem, dgrad_sr=Reserve(seed=11, offset=0))
    _, (dx_c, *_rest) = _run(problem, dgrad_sr=Reserve(seed=11, offset=1 << 20))
    _, (dx_d, *_rest) = _run(problem, dgrad_sr=Reserve(seed=12, offset=0))
    assert torch.equal(dx_a, dx_b)
    assert not torch.equal(dx_a, dx_c)
    assert not torch.equal(dx_a, dx_d)


def test_sr_quant_mean_converges_to_bf16():
    torch.manual_seed(5)
    x = torch.randn((64, 256), dtype=torch.bfloat16, device="cuda")
    rtn = decode(*dynamic_mxfp4_quant(x))
    draws = 256
    total = torch.zeros_like(rtn)
    for k in range(draws):
        total += decode(*dynamic_mxfp4_quant(x, use_sr=True, philox_seed=k))
    mean = total / draws
    reference = x.float()
    rtn_bias = _relative(rtn, reference)
    sr_bias = _relative(mean, reference)
    assert sr_bias < 0.2 * rtn_bias, (sr_bias, rtn_bias)


def test_dgrad_sr_mean_dx_is_closer_to_exact_dgrad_than_rtn():
    problem = _problem()
    reference = _exact_dgrad_dx(problem)
    _, (dx_rtn, *_rest) = _run(problem)
    draws = 64
    total = torch.zeros_like(reference)
    single = None
    for k in range(draws):
        _, (dx, *_rest) = _run(problem, dgrad_sr=Reserve(seed=1000 + k))
        total += dx.float()
        single = single if single is not None else _relative(dx, reference)
    rtn_error = _relative(dx_rtn, reference)
    mean_error = _relative(total / draws, reference)
    assert mean_error < 0.35 * rtn_error, (mean_error, rtn_error, single)


def test_rejects_non_callable_reserve():
    problem = _problem()
    with pytest.raises(ValueError, match="dgrad_sr"):
        _run(problem, dgrad_sr=3)
