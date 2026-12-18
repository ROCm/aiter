# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Bit-exact torch reference for the decode short convolution that follows an
all-reduce in Inkling-2 (SGLang ``inkling2_sconv._sconv_kernel``, ``DECODE``).

Two call shapes, one per fusion site:

* attention (``attention is None``): ``short_convolution(x, decode=True)``,
  ``out = bf16((conv(x) + x) * scale)``;
* MoE (``attention`` given): ``routed_sconv_epilogue`` with ``top_k=1`` --
  ``out = bf16((0 + partial) + attention + y)``, or ``bf16(attention + y)``
  without *partial* (a block boundary), where ``y = (conv(x) + x) * scale``,
  rounded to bf16 only when *x* is bf16.

Both shift the conv state of every row with a cache (``cache_mask[r]`` and
``safe_idx[r] > 0``) by one row, append the row's input, and copy the shifted
state to ``track_indices[r]`` where ``track_mask[r]``.

The arithmetic follows the Triton kernel operation by operation: the routed
gather's ``0 + x``, the bf16 round of the input, the taps oldest first through
``fma``, the residual add, the ``(W + 1) ** -0.5`` scale as an fp32 constant,
and the residual sum's order. ``fma`` is computed in float64 and rounded once:
a bf16 x bf16 product is exact there, and the sum is either exact or far from
an fp32 rounding midpoint, so this is the fp32 fma bit for bit, subnormal
products included.
"""

from __future__ import annotations

import torch


def sconv_scale(width: int) -> float:
    """The fp32 value of the kernel's ``SCALE`` constexpr, ``(W + 1) ** -0.5``."""
    return float(torch.tensor((width + 1) ** -0.5, dtype=torch.float32))


def _fma(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return (a.double() * b.double() + c.double()).float()


def short_conv_decode_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    cache: torch.Tensor,
    safe_idx: torch.Tensor,
    cache_mask: torch.Tensor,
    *,
    track_mask: torch.Tensor | None = None,
    track_indices: torch.Tensor | None = None,
    attention: torch.Tensor | None = None,
    partial: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(out, cache_after)`` for one decode step; nothing is modified in place.

    *x* is the reduced input ``[T, H]``: bf16 at the attention site, the fp32
    expert sums at the MoE site. *weight* is ``[H, W]`` bf16, *cache*
    ``[slots, W - 1, H]`` bf16, *safe_idx* ``[T]`` int64, *cache_mask* ``[T]``
    bool (any shape with ``T`` elements). Runs on the CPU.
    """
    if weight.dtype != torch.bfloat16 or cache.dtype != torch.bfloat16:
        raise ValueError("weight and cache must be bf16")
    if (track_mask is None) != (track_indices is None):
        raise ValueError("track_mask and track_indices go together")
    routed = attention is not None
    x = x.cpu()
    weight = weight.cpu()
    cache_after = cache.cpu().clone()
    old = cache.cpu()
    rows, hidden = x.shape
    width = weight.shape[1]
    if old.shape[1:] != (width - 1, hidden):
        raise ValueError(f"cache shape {tuple(old.shape)} does not fit W={width}")
    slots = safe_idx.cpu().reshape(-1).to(torch.int64)
    mask = cache_mask.cpu().reshape(-1).to(torch.bool)
    has = mask & (slots > 0)

    current = x.float()
    if routed:
        # The routed gather: ``zeros + X[dst] * 1.0``, then ``.to(X.dtype)``.
        current = torch.zeros_like(current) + current * 1.0
        current = current.to(x.dtype).float()
        # ROUND_BF16 (the caller sets it for fp32 sums).
        current = current.to(torch.bfloat16).float()

    acc = torch.zeros_like(current)
    w = weight.to(x.dtype).float()
    for tap in range(width):
        lag = width - 1 - tap
        if lag == 0:
            value = current
        else:
            state = old[slots.clamp(min=0), width - 1 - lag].float()
            value = torch.where(has[:, None], state, torch.zeros_like(state))
        acc = _fma(value, w[:, tap][None, :], acc)
    acc = acc + current
    acc = acc * torch.tensor(sconv_scale(width), dtype=torch.float32)

    if not routed:
        out = acc.to(x.dtype).to(torch.bfloat16)
    else:
        y = acc.to(x.dtype).float()
        att = attention.cpu().float()
        if partial is None:
            total = att + y
            out_dtype = attention.dtype
        else:
            total = torch.zeros_like(y)
            total = total + partial.cpu().float()
            total = total + att
            total = total + y
            out_dtype = partial.dtype
        out = total.to(out_dtype)

    # The state update, row by row in row order, as the kernel's programs
    # would leave it when no two rows share a slot.
    stored = current.to(cache.dtype)
    track = (
        torch.zeros(rows, dtype=torch.bool)
        if track_mask is None
        else track_mask.cpu().reshape(-1).to(torch.bool)
    )
    dests = (
        None
        if track_indices is None
        else track_indices.cpu().reshape(-1).to(torch.int64)
    )
    for r in range(rows):
        if not bool(has[r]):
            continue
        slot = int(slots[r])
        new = torch.empty((width - 1, hidden), dtype=cache.dtype)
        new[: width - 2] = old[slot, 1:]
        new[width - 2] = stored[r]
        cache_after[slot] = new
        if bool(track[r]):
            cache_after[int(dests[r])] = new
    return out, cache_after


__all__ = ["sconv_scale", "short_conv_decode_ref"]
