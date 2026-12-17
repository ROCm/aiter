# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Adapted from flash-linear-attention: Copyright (C) 2023-2026, Songlin Yang, Yu Zhang

"""Pure-PyTorch reference for the gated delta rule."""

import torch


def recurrent_gated_delta_rule_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
):
    """fp32 recurrence over q, k [B, T, H, K], v [B, T, H, V], beta, g [B, T, H] and
    initial_state [B, H, K, V] (zeros when None). Returns o [B, T, H, V] and the
    final state, or None without ``output_final_state``."""
    q, k, v, beta, g = (
        x.transpose(1, 2).contiguous().to(torch.float32) for x in [q, k, v, beta, g]
    )
    B, H, T, K, V = *k.shape, v.shape[-1]
    o = torch.zeros((B, H, T, V), dtype=v.dtype, device=v.device)
    h = torch.zeros((B, H, K, V), dtype=v.dtype, device=v.device)
    if initial_state is not None:
        h = initial_state
    if scale is None:
        scale = 1 / (q.shape[-1] ** 0.5)
    q = q * scale
    for i in range(T):
        b_q = q[:, :, i]
        b_k = k[:, :, i]
        b_v = v[:, :, i].clone()
        h = h.clone() * g[:, :, i].exp()[..., None, None]
        b_beta = beta[:, :, i]
        b_v = b_v - (h.clone() * b_k[..., None]).sum(-2)
        b_v = b_v * b_beta[..., None]
        h = h.clone() + b_k.unsqueeze(-1) * b_v.unsqueeze(-2)
        o[:, :, i] = torch.einsum("bhd,bhdm->bhm", b_q, h)
    if not output_final_state:
        h = None
    o = o.transpose(1, 2).contiguous()
    return o, h
