# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests of fused_mla_qkv_a_proj_rmsnorm against an fp64 torch reference.
The draws are benign, cancel (the split-K partials nearly cancel) and wide (wide magnitudes).
"""

import pytest
import torch

from aiter.ops.shuffle import shuffle_weight
from aiter.ops.triton.fusions.fused_mla_qkv_a_proj_rmsnorm import (
    fused_mla_qkv_a_proj_rmsnorm,
    fused_mla_qkv_a_proj_rmsnorm_supported,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")

# GLM-5.2: q_lora_rank 2048, kv_lora_rank 512, qk_rope_head_dim 64, hidden 6144.
_Q, _KV, _ROPE, _K = 2048, 512, 64, 6144
_EPS = 1e-5
_FP8 = torch.float8_e4m3fn
_FP8_MAX = 448.0
_GROUP = 128
_BATCHES = (1, 2, 4, 8, 16, 32)
# A second shape (DeepSeek-V3: q_lora_rank 1536, hidden 7168). M = 4 and 32 do not take K 7168.
_OTHER_Q, _OTHER_K = 1536, 7168
_OTHER_BATCHES = (1, 2, 8, 16)
_DRAWS = ("benign", "cancel", "wide")


def _quant_1x128(x):
    """Dynamic per-(row, 128) FP8 e4m3 quant in fp32; returns the dequantized fp64 value."""
    m, k = x.shape
    groups = x.float().view(m, k // _GROUP, _GROUP)
    scale = groups.abs().amax(-1, keepdim=True).clamp_min(1e-10) / _FP8_MAX
    codes = (groups / scale).clamp(-_FP8_MAX, _FP8_MAX).to(_FP8)
    return (codes.double() * scale.double()).view(m, k)


def ref_qkv_a_proj_rmsnorm(hidden, weight, weight_scale, q_norm_weight, kv_norm_weight):
    """fp64 reference on the row-major (unshuffled) weight."""
    n = weight.shape[0]
    w_scale = weight_scale.double().repeat_interleave(_GROUP, 0)[:n]
    w_scale = w_scale.repeat_interleave(_GROUP, 1)
    projected = _quant_1x128(hidden) @ (weight.double() * w_scale).t()
    projected = projected.to(torch.bfloat16).float()

    def rmsnorm(x, gamma):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + _EPS) * gamma.float()

    widths = [q_norm_weight.numel(), kv_norm_weight.numel(), _ROPE]
    q, kv, rope = projected.split(widths, dim=-1)
    return rmsnorm(q, q_norm_weight), rmsnorm(kv, kv_norm_weight), rope


def generate_inputs(m, draw, seed=0, q=_Q, kv=_KV, k=_K):
    n = q + kv + _ROPE
    gen = torch.Generator(device="cuda").manual_seed(seed * 100_003 + m)

    def randn(*shape):
        return torch.randn(*shape, generator=gen, device="cuda", dtype=torch.float32)

    def rand(*shape):
        return torch.rand(*shape, generator=gen, device="cuda", dtype=torch.float32)

    n_blocks, k_blocks = -(-n // _GROUP), k // _GROUP
    q_norm_weight = (1.0 + 0.25 * randn(q)).to(torch.bfloat16)
    kv_norm_weight = (1.0 + 0.25 * randn(kv)).to(torch.bfloat16)
    if draw == "benign":
        hidden = randn(m, k).to(torch.bfloat16)
        weight = (0.25 * randn(n, k)).to(_FP8)
        weight_scale = (0.5 + rand(n_blocks, k_blocks)) * 2.0**-6
    else:
        half = k // 2
        x_half = randn(m, half)
        if draw == "wide":
            exponents = torch.randint(-12, 13, (m, 1), generator=gen, device="cuda")
            x_half = x_half * torch.exp2(exponents.float())

            def wide(width):
                magnitude = torch.exp2(rand(width) * 8 - 4)
                sign = torch.where(rand(width) < 0.5, -1.0, 1.0)
                return (magnitude * sign).to(torch.bfloat16)

            q_norm_weight, kv_norm_weight = wide(q), wide(kv)
        x_half = x_half.to(torch.bfloat16)
        hidden = torch.cat([x_half, -x_half], 1).contiguous()
        w_half = (0.25 * randn(n, half)).to(_FP8)
        bits = w_half.view(torch.uint8)
        nudge = (rand(n, half) < 0.25) & ((bits & 0x7F) < 0x70)
        w_other = torch.where(nudge, bits ^ 1, bits).view(_FP8)
        weight = torch.cat([w_half, w_other], 1).contiguous()
        scale_half = (0.5 + rand(n_blocks, k_blocks // 2)) * 2.0**-6
        weight_scale = torch.cat([scale_half, scale_half], 1).contiguous()
    return hidden, weight, weight_scale.contiguous(), q_norm_weight, kv_norm_weight


def _require_supported(*args):
    ok, reason = fused_mla_qkv_a_proj_rmsnorm_supported(*args, rope_dim=_ROPE)
    if not ok:
        pytest.skip(f"unsupported here: {reason}")


def _check_reference(m, draw, **widths):
    hidden, weight, weight_scale, q_norm_weight, kv_norm_weight = generate_inputs(
        m, draw, **widths
    )
    shuffled = shuffle_weight(weight, layout=(16, 16))
    _require_supported(hidden, shuffled, weight_scale, q_norm_weight, kv_norm_weight)

    q, kv, rope = fused_mla_qkv_a_proj_rmsnorm(
        hidden,
        shuffled,
        weight_scale,
        q_norm_weight,
        kv_norm_weight,
        rope_dim=_ROPE,
        eps=_EPS,
    )
    ref_q, ref_kv, ref_rope = ref_qkv_a_proj_rmsnorm(
        hidden, weight, weight_scale, q_norm_weight, kv_norm_weight
    )
    for name, out, ref in (
        ("q", q, ref_q),
        ("kv", kv, ref_kv),
        ("k_pe", rope, ref_rope),
    ):
        assert out.shape == ref.shape and out.dtype is torch.bfloat16, name
        assert torch.isfinite(out).all(), f"{name} has non-finite values"
        torch.testing.assert_close(out.float(), ref, atol=2**-5, rtol=1e-2, msg=name)


@pytest.mark.parametrize("draw", _DRAWS)
@pytest.mark.parametrize("m", _BATCHES, ids=lambda m: f"M{m}")
def test_matches_reference(m, draw):
    _check_reference(m, draw)


@pytest.mark.parametrize("draw", _DRAWS)
@pytest.mark.parametrize("m", _OTHER_BATCHES, ids=lambda m: f"M{m}")
def test_matches_reference_other_width(m, draw):
    _check_reference(m, draw, q=_OTHER_Q, k=_OTHER_K)


def test_unsupported_calls_report_reason():
    hidden, weight, weight_scale, q_norm_weight, kv_norm_weight = generate_inputs(
        3, "benign"
    )
    shuffled = shuffle_weight(weight, layout=(16, 16))
    # skip where the platform reason comes before the shape reasons
    _require_supported(
        hidden[:1], shuffled, weight_scale, q_norm_weight, kv_norm_weight
    )
    ok, reason = fused_mla_qkv_a_proj_rmsnorm_supported(
        hidden, shuffled, weight_scale, q_norm_weight, kv_norm_weight, rope_dim=_ROPE
    )
    assert not ok and "M=3" in reason

    bad_scale = weight_scale.t().contiguous()
    ok, reason = fused_mla_qkv_a_proj_rmsnorm_supported(
        hidden[:1], shuffled, bad_scale, q_norm_weight, kv_norm_weight, rope_dim=_ROPE
    )
    assert not ok and "weight_scale" in reason

    ok, reason = fused_mla_qkv_a_proj_rmsnorm_supported(
        hidden[:1].to(device="cpu"),
        shuffled,
        weight_scale,
        q_norm_weight,
        kv_norm_weight,
    )
    assert not ok and "CUDA" in reason

    with pytest.raises(ValueError):
        fused_mla_qkv_a_proj_rmsnorm(
            hidden,
            shuffled,
            weight_scale,
            q_norm_weight,
            kv_norm_weight,
            rope_dim=_ROPE,
        )
