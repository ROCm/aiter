# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""RotaryEmbedding.forward_triton (AITER_ROPE_TRITON_BACKEND=1) against forward_native, the reference: a lone tensor
(no key; the call a K-only cache write makes) and a query + key pair, with and without offsets.
"""

import pytest
import torch

from aiter.rotary_embedding import RotaryEmbedding


def _rope(head_size, rotary_dim, is_neox_style, dtype):
    return RotaryEmbedding(
        head_size, rotary_dim, 4096, 10000, is_neox_style, dtype
    ).cuda()


@pytest.mark.parametrize("num_tokens", [1, 7, 300])
@pytest.mark.parametrize("num_heads", [1, 16])
@pytest.mark.parametrize("head_size, rotary_dim", [(64, 64), (128, 64)])
@pytest.mark.parametrize("is_neox_style", [True, False])
@pytest.mark.parametrize("with_offsets", [False, True])
def test_a_lone_tensor_matches_forward_native(
    num_tokens, num_heads, head_size, rotary_dim, is_neox_style, with_offsets
):
    torch.manual_seed(0)
    dtype = torch.bfloat16
    rope = _rope(head_size, rotary_dim, is_neox_style, dtype)
    positions = torch.randint(0, 2048, (num_tokens,), device="cuda")
    offsets = (
        torch.randint(0, 1024, (num_tokens,), device="cuda") if with_offsets else None
    )
    x = torch.randn(num_tokens, num_heads * head_size, device="cuda", dtype=dtype)

    ref = rope.forward_native(positions, x.clone(), offsets=offsets)
    out = rope.forward_triton(positions, x.clone(), offsets=offsets)

    assert out.shape == x.shape
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("num_tokens", [1, 300])
@pytest.mark.parametrize("is_neox_style", [True, False])
def test_a_query_key_pair_matches_forward_native(num_tokens, is_neox_style):
    torch.manual_seed(0)
    dtype = torch.bfloat16
    rope = _rope(128, 128, is_neox_style, dtype)
    positions = torch.randint(0, 2048, (num_tokens,), device="cuda")
    q = torch.randn(num_tokens, 8 * 128, device="cuda", dtype=dtype)
    k = torch.randn(num_tokens, 2 * 128, device="cuda", dtype=dtype)

    ref_q, ref_k = rope.forward_native(positions, q.clone(), k.clone())
    out_q, out_k = rope.forward_triton(positions, q.clone(), k.clone())

    torch.testing.assert_close(out_q, ref_q, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out_k, ref_k, atol=1e-2, rtol=1e-2)
