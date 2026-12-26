# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.gated_delta_net import (
    chunk_gated_delta_rule,
    chunk_gated_delta_rule_opt,
    chunk_gated_delta_rule_opt_vk,
)


def _gated_delta_rule_ref_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Exact FP32 recurrent PyTorch golden reference for gated delta rule."""
    batch, tokens, heads, k_dim = q.shape
    v_dim = v.shape[-1]
    q_f, k_f, v_f = q.float(), k.float(), v.float()
    g_f, beta_f = g.float(), beta.float()
    h = torch.zeros((batch, heads, k_dim, v_dim), dtype=torch.float32, device=q.device)
    outs = []
    for t in range(tokens):
        h = h * torch.exp(g_f[:, t, :, None, None])
        k_t = k_f[:, t]
        v_t = v_f[:, t]
        q_t = q_f[:, t]
        beta_t = beta_f[:, t, :, None]
        v_pred = (h * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - v_pred) * beta_t
        h = h + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        o_t = (h * q_t.unsqueeze(-1)).sum(dim=-2) * scale
        outs.append(o_t)
    return torch.stack(outs, dim=1)


@pytest.mark.parametrize(
    "entry_fn",
    [
        pytest.param(chunk_gated_delta_rule, id="chunk_gated_delta_rule"),
        pytest.param(chunk_gated_delta_rule_opt, id="chunk_gated_delta_rule_opt"),
        pytest.param(chunk_gated_delta_rule_opt_vk, id="chunk_gated_delta_rule_opt_vk"),
    ],
)
def test_chunk_gdn_fp16_prescale_no_overflow(entry_fn):
    """Verify FP16 pre-scale does not overflow when |q @ k^T| > 65504."""
    batch, tokens, heads, k_dim, v_dim = 1, 64, 2, 64, 64
    scale = k_dim**-0.5

    # |q @ k^T| = 64 * 16384 * 0.0625 = 65536 > FP16 max (65504),
    # while scaled (65536 * 0.125 = 8192) fits cleanly in FP16 and
    # ||k||^2 = 0.25 keeps the upstream WY solve well-conditioned.
    q = torch.full(
        (batch, tokens, heads, k_dim), 16384.0, dtype=torch.float16, device="cuda"
    )
    k = torch.full(
        (batch, tokens, heads, k_dim), 0.0625, dtype=torch.float16, device="cuda"
    )
    v = torch.full(
        (batch, tokens, heads, v_dim), 1e-4, dtype=torch.float16, device="cuda"
    )
    # Trigger (+inf) * 0.0 = NaN if b_A overflows FP16 before scaling.
    v[:, 0, :, :] = 0.0
    g = torch.full((batch, tokens, heads), -0.05, dtype=torch.float32, device="cuda")
    beta = torch.full((batch, tokens, heads), 0.5, dtype=torch.float32, device="cuda")

    ref = _gated_delta_rule_ref_fp32(q, k, v, g, beta, scale)
    actual, _ = entry_fn(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        use_qk_l2norm_in_kernel=False,
    )

    assert torch.isfinite(actual).all(), (
        f"{entry_fn.__name__} produced {(~torch.isfinite(actual)).sum().item()} "
        "non-finite values"
    )
    torch.testing.assert_close(actual.float(), ref, rtol=1e-2, atol=1e-2)
