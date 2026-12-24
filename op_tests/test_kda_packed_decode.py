# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""KDA decode step with bf16 states on gfx942 against a PyTorch reference."""

import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.asm.kda_packed_decode import kda_packed_decode

BF16, D, PADDED_SLOT = torch.bfloat16, 128, 0
LOWER_BOUND, EPS = -5.0, 1e-6


def make_inputs(n, h, norm_dtype, device):
    torch.manual_seed(42)

    def randn(*shape, scale=1.0, dtype=BF16):
        return (torch.randn(shape) * scale).to(device, dtype)

    slots = torch.arange(1, n + 1, dtype=torch.int32, device=device).flip(0)
    if n > 1:
        slots[-1] = PADDED_SLOT
    conv_state = randn(n + 2, 3, 3 * h * D, scale=0.1).transpose(1, 2)
    return {
        "mixed_qkv": randn(n, 3 * h * D),
        "g": randn(n, h, D, scale=0.5),
        "beta": randn(n, h),
        "A_log": randn(h, scale=0.1, dtype=torch.float32),
        "dt_bias": randn(h * D, scale=0.1, dtype=torch.float32),
        "lower_bound": LOWER_BOUND,
        "initial_state": randn(n + 2, h, D, D, scale=0.1),
        "ssm_state_indices": slots,
        "conv_state": conv_state,
        "conv_weight": randn(3, 4, h * D, scale=0.5, dtype=torch.float32),
        "out_gate": randn(n, h, D),
        "norm_weight": (1 + randn(D, scale=0.3)).to(norm_dtype),
        "norm_eps": EPS,
        "out": torch.full((n, h, D), float("nan"), dtype=BF16, device=device),
    }


def reference(a):
    live = a["ssm_state_indices"] > PADDED_SLOT
    s = a["ssm_state_indices"][live].long()
    g, beta, gate = (a[x][live].float() for x in ("g", "beta", "out_gate"))
    n, h, _ = g.shape
    conv_state, state = a["conv_state"].clone(), a["initial_state"].clone()

    window = torch.cat([conv_state[s], a["mixed_qkv"][live].unsqueeze(-1)], -1)
    conv_state[s] = window[..., 1:]
    weight = a["conv_weight"].transpose(1, 2).flatten(0, 1)
    qkv = torch.nn.functional.silu((window.float() * weight).sum(-1)).to(BF16).float()
    q, k, v = qkv.view(n, 3, h, D, 1).unbind(1)
    q = q * torch.rsqrt(q.square().sum(-2, keepdim=True) + 1e-6) * D**-0.5
    k = k * torch.rsqrt(k.square().sum(-2, keepdim=True) + 1e-6)

    rate = a["A_log"].exp()[:, None] * (g + a["dt_bias"].view(h, D))
    decay = torch.exp(a["lower_bound"] * torch.sigmoid(rate))
    new = state[s].float() * decay.unsqueeze(-2)
    new += (v - new @ k) * torch.sigmoid(beta)[..., None, None] @ k.mT
    state[s] = new.to(BF16)

    y = (new @ q).squeeze(-1).to(BF16).float()
    y *= torch.rsqrt(y.square().mean(-1, keepdim=True) + a["norm_eps"])
    out = torch.zeros_like(a["out"])
    out[live] = (y * a["norm_weight"].float() * torch.sigmoid(gate)).to(BF16)
    return out, conv_state, state


needs_gfx942 = pytest.mark.skipif(get_gfx_runtime() != "gfx942", reason="gfx942 kernel")


@needs_gfx942
@pytest.mark.parametrize(
    "n, h, norm_dtype", [(0, 12, BF16), (1, 12, torch.float32), (7, 24, BF16)]
)
def test_kda_packed_decode(n, h, norm_dtype):
    args = make_inputs(n, h, norm_dtype, "cuda")
    ref_out, ref_conv_state, ref_state = reference(args)
    out = kda_packed_decode(**args)
    assert out is args["out"]
    assert torch.equal(args["conv_state"], ref_conv_state)
    torch.testing.assert_close(args["initial_state"], ref_state, atol=0.01, rtol=0.02)
    torch.testing.assert_close(out, ref_out, atol=0.05, rtol=0.02)


@needs_gfx942
def test_compiles():
    def step(**a):
        def read():
            return [a[x] * 2 for x in ("initial_state", "conv_state", "out")]

        before = read()
        kda_packed_decode(**a)
        return before + read()

    args = make_inputs(4, 12, BF16, "cuda")
    args["out"].zero_()
    copy = {k: v.clone() if torch.is_tensor(v) else v for k, v in args.items()}
    compiled = torch.compile(step, fullgraph=True)
    for got, want in zip(compiled(**copy), step(**args), strict=True):
        assert torch.equal(got, want)
