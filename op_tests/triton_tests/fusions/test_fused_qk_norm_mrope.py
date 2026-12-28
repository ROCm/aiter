# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.fusions.fused_qk_norm_mrope import (
    fused_qk_norm_mrope,
    fused_qk_norm_mrope_cache,
)
from aiter.ops.triton.utils._triton import arch_info

pytestmark = pytest.mark.skipif(
    arch_info.get_arch() not in ("gfx1250", "gfx1250-strict"),
    reason="gfx1250 Gluon kernel",
)

HEAD_DIM = 256
ROPE_HALF = 32
MAX_POS = 4096
SECTION = [11, 11, 10]
# The H and W values end before the last frequency.
SHORT_SECTION = [22, 5, 5]
BLOCK = 16
X = 8  # bf16 values in 16 bytes


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def make_inputs(num_tokens, q_heads, k_heads, mrope_section):
    # Q and K are column slices of one [T, gate | q | k | v] projection output.
    qkv = torch.randn(
        (num_tokens, 2 * (q_heads + k_heads) * HEAD_DIM),
        dtype=torch.bfloat16,
        device="cuda",
    )
    q = qkv[:, q_heads * HEAD_DIM : 2 * q_heads * HEAD_DIM]
    k = qkv[:, 2 * q_heads * HEAD_DIM : (2 * q_heads + k_heads) * HEAD_DIM]
    pos_t = torch.randint(0, MAX_POS - 16, (num_tokens,), device="cuda")
    return {
        "q": q,
        "k": k,
        "q_weight": torch.randn(HEAD_DIM, dtype=torch.bfloat16, device="cuda") * 0.2,
        "k_weight": torch.randn(HEAD_DIM, dtype=torch.bfloat16, device="cuda") * 0.2,
        "eps": 1e-6,
        # H and W differ from T, as for an image token.
        "positions": torch.stack([pos_t, pos_t + 3, pos_t + 11]),
        "cos": torch.rand((MAX_POS, ROPE_HALF), dtype=torch.float32, device="cuda"),
        "sin": torch.rand((MAX_POS, ROPE_HALF), dtype=torch.float32, device="cuda"),
        "mrope_section": mrope_section,
    }


def shape_cases(row_tokens, tdm_tokens):
    """All shapes with SECTION, and SHORT_SECTION once per kernel (TDM for tdm_tokens)."""
    return [
        (num_tokens, q_heads, k_heads, SECTION)
        for num_tokens in (*row_tokens, tdm_tokens)
        for q_heads, k_heads in ((4, 1), (16, 2))
    ] + [
        (num_tokens, 4, 1, SHORT_SECTION) for num_tokens in (row_tokens[1], tdm_tokens)
    ]


def torch_ref(x, weight, heads, inputs):
    """Gemma RMSNorm in fp32, then Neox RoPE on values [0, 64) with interleaved MRoPE positions."""
    x = x.float().unflatten(-1, (heads, HEAD_DIM))
    normed = (
        x
        * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + inputs["eps"])
        * (weight.float() + 1)
    )
    i = torch.arange(ROPE_HALF, device="cuda")
    _, section_h, section_w = inputs["mrope_section"]
    use_h = (i % 3 == 1) & (i < 3 * section_h)
    use_w = (i % 3 == 2) & (i < 3 * section_w)
    t, h, w = inputs["positions"]
    pos = torch.where(use_h, h[:, None], torch.where(use_w, w[:, None], t[:, None]))
    # Give cos and sin a head axis.
    cos, sin = inputs["cos"][pos, i][:, None], inputs["sin"][pos, i][:, None]
    x1, x2 = normed[..., :ROPE_HALF], normed[..., ROPE_HALF : 2 * ROPE_HALF]
    out = normed.clone()
    out[..., :ROPE_HALF] = x1 * cos - x2 * sin
    out[..., ROPE_HALF : 2 * ROPE_HALF] = x2 * cos + x1 * sin
    return out.flatten(-2)


@pytest.mark.parametrize(
    "num_tokens, q_heads, k_heads, mrope_section", shape_cases((1, 37, 300), 4001)
)
def test_fused_qk_norm_mrope(num_tokens, q_heads, k_heads, mrope_section):
    inputs = make_inputs(num_tokens, q_heads, k_heads, mrope_section)
    q_out, k_out = fused_qk_norm_mrope(**inputs)
    ref_q = torch_ref(inputs["q"], inputs["q_weight"], q_heads, inputs)
    ref_k = torch_ref(inputs["k"], inputs["k_weight"], k_heads, inputs)
    # One bf16 rounding of each output value.
    torch.testing.assert_close(q_out.float(), ref_q, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(k_out.float(), ref_k, atol=1e-2, rtol=1e-2)


def test_fused_qk_norm_mrope_strided_weight():
    inputs = make_inputs(4, 4, 1, SECTION)
    # The kernels read the weights with unit stride.
    weights = torch.randn(2 * HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    inputs["k_weight"] = weights[::2]
    with pytest.raises(AssertionError):
        fused_qk_norm_mrope(**inputs)


def make_cache_inputs(num_tokens, q_heads, k_heads, mrope_section):
    inputs = make_inputs(num_tokens, q_heads, k_heads, mrope_section)
    num_blocks = num_tokens // BLOCK + 4
    # A V with strided rows, and a different slot for each token. Some tokens are pad tokens.
    inputs["v"] = torch.randn(
        (num_tokens, 2 * k_heads * HEAD_DIM), dtype=torch.bfloat16, device="cuda"
    )[:, : k_heads * HEAD_DIM]
    # The last tokens have no slot (graph padding).
    slots = torch.randperm(num_blocks * BLOCK, device="cuda")[
        : num_tokens - num_tokens // 10
    ]
    slots[2::7] = -1
    inputs["slot_mapping"] = slots
    inputs["k_cache"] = torch.zeros(
        (num_blocks, k_heads, HEAD_DIM // X, BLOCK, X),
        dtype=torch.bfloat16,
        device="cuda",
    )
    inputs["v_cache"] = torch.zeros(
        (num_blocks, k_heads, BLOCK // X, HEAD_DIM, X),
        dtype=torch.bfloat16,
        device="cuda",
    )
    return inputs


@pytest.mark.parametrize(
    "num_tokens, q_heads, k_heads, mrope_section", shape_cases((1, 37, 300), 7001)
)
def test_fused_qk_norm_mrope_cache(num_tokens, q_heads, k_heads, mrope_section):
    inputs = make_cache_inputs(num_tokens, q_heads, k_heads, mrope_section)
    q_out, k_out = fused_qk_norm_mrope_cache(**inputs)
    ref_q = torch_ref(inputs["q"], inputs["q_weight"], q_heads, inputs)
    ref_k = torch_ref(inputs["k"], inputs["k_weight"], k_heads, inputs)
    torch.testing.assert_close(q_out.float(), ref_q, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(k_out.float(), ref_k, atol=1e-2, rtol=1e-2)

    # The tokens with a slot fill their cache rows. All other rows stay zero.
    slots = inputs["slot_mapping"]
    written = torch.zeros(num_tokens, dtype=torch.bool, device="cuda")
    written[: len(slots)] = slots >= 0
    blk, off = (
        slots[written[: len(slots)]] // BLOCK,
        slots[written[: len(slots)]] % BLOCK,
    )
    ref_k_cache = torch.zeros_like(inputs["k_cache"], dtype=torch.float32)
    ref_k_cache[blk, :, :, off, :] = ref_k[written].unflatten(
        -1, (k_heads, HEAD_DIM // X, X)
    )
    ref_v_cache = torch.zeros_like(inputs["v_cache"])
    ref_v_cache[blk, :, off // X, :, off % X] = inputs["v"][written].unflatten(
        -1, (k_heads, HEAD_DIM)
    )
    torch.testing.assert_close(
        inputs["k_cache"].float(), ref_k_cache, atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(inputs["v_cache"], ref_v_cache, atol=0, rtol=0)


@pytest.mark.parametrize("bad", ["cache_heads", "block", "slot_stride"])
def test_fused_qk_norm_mrope_cache_bad_args(bad):
    inputs = make_cache_inputs(16, 4, 2, SECTION)
    if bad == "cache_heads":
        # A one-head cache for two K/V heads.
        inputs["k_cache"] = inputs["k_cache"][:, :1].contiguous()
        inputs["v_cache"] = inputs["v_cache"][:, :1].contiguous()
    elif bad == "block":
        # A block of 12 slots is not a multiple of X.
        shape = inputs["k_cache"].shape
        inputs["k_cache"] = torch.zeros(
            (shape[0], shape[1], HEAD_DIM // X, 12, X),
            dtype=torch.bfloat16,
            device="cuda",
        )
        inputs["v_cache"] = torch.zeros(
            (shape[0], shape[1], 12 // X, HEAD_DIM, X),
            dtype=torch.bfloat16,
            device="cuda",
        )
    else:
        slots = torch.arange(32, device="cuda")
        inputs["slot_mapping"] = slots[::2]
    with pytest.raises(AssertionError):
        fused_qk_norm_mrope_cache(**inputs)
