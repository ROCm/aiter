# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Bit-exact torch reference for the short convolution that follows an
all-reduce in Inkling-2 (SGLang ``inkling2_sconv._sconv_kernel``).

Two call shapes, one per fusion site:

* attention (``attention is None``): ``short_convolution(x, decode=True)``,
  ``out = bf16((conv(x) + x) * scale)``;
* MoE (``attention`` given): ``routed_sconv_epilogue`` on the all-reduced rows
  with ``top_k=0``, as the AITER MoE path calls it (``RoutedOutput(rows, None,
  0)``) -- ``out = bf16((0 + partial) + attention + y)``, or
  ``bf16(attention + y)`` without *partial* (a block boundary), where
  ``y = (conv(x) + x) * scale`` rounded to *x*'s dtype. With ``top_k=0`` the
  kernel reads *x* as it is: an fp32 sum unrounded (decode, and verify up to
  32 rows), or the sum rounded once to bf16 (combined verify rows).

Decode (``short_conv_decode_ref``) shifts the conv state of every row with a
cache (``cache_mask[r]`` and ``safe_idx[r] > 0``) by one row, appends the row's
input, and copies the shifted state to ``track_indices[r]`` where
``track_mask[r]``. Verify (``short_conv_verify_ref``, MoE only) takes requests
of ``V`` consecutive rows, reads each row's earlier taps from the request's
own rows before the cache, leaves the cache alone, and saves every row's conv
window.

The arithmetic follows the Triton kernel operation by operation: the taps
oldest first through ``fma``, the residual add, the ``(W + 1) ** -0.5`` scale
as an fp32 constant, and the residual sum's order. ``fma`` is computed in float64 and rounded once:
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

    *x* is the reduced input ``[T, H]``: bf16 at the attention site; fp32 (the
    unrounded sum) or bf16 (the sum rounded once) at the MoE site. *weight* is ``[H, W]`` bf16, *cache*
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

    if not routed and x.dtype != torch.bfloat16:
        raise ValueError("the attention site convolves bf16")
    current = x.float()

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
        out = _residual(acc, x.dtype, attention, partial)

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


def _residual(acc, x_dtype, attention, partial):
    """The routed epilogue's output from the scaled conv *acc* (fp32)."""
    y = acc.to(x_dtype).float()
    att = attention.cpu().float()
    if partial is None:
        return (att + y).to(attention.dtype)
    total = torch.zeros_like(y)
    total = total + partial.cpu().float()
    total = total + att
    total = total + y
    return total.to(partial.dtype)


def short_conv_verify_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    cache: torch.Tensor,
    safe_idx: torch.Tensor,
    cache_mask: torch.Tensor,
    window: torch.Tensor,
    *,
    verify_width: int,
    attention: torch.Tensor,
    partial: torch.Tensor | None = None,
    window_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(out, window_after)`` for one MTP verify step of the routed epilogue
    (``_sconv_kernel`` with ``DECODE`` off and ``WINDOW`` on); nothing is
    modified in place, and the cache is only read.

    Request ``s`` is rows ``V s .. V s + V - 1`` of *x* ``[B V, H]``; its slot
    metadata is ``safe_idx[s]`` / ``cache_mask[s]``. Row ``r = V s + p`` takes
    tap ``lag`` from ``x[r - lag]`` when ``p >= lag``, else from the cache
    prefix ``cache[slot, p - lag + W - 1]`` (zero without a cache). Its window,
    ``window[window_rows[s] (or s), p, W - 2 - lag]`` for ``lag < W - 1``, gets
    the same inputs, but the cache prefix there is read for every pooled
    request (``cache_mask``), padding slot 0 included. *window* is
    ``[>= B, >= V, W - 1, H]``.
    """
    if weight.dtype != torch.bfloat16 or cache.dtype != torch.bfloat16:
        raise ValueError("weight and cache must be bf16")
    x = x.cpu()
    weight = weight.cpu()
    old = cache.cpu()
    window_after = window.cpu().clone()
    rows, hidden = x.shape
    width = weight.shape[1]
    v = int(verify_width)
    if rows % v:
        raise ValueError(f"{rows} rows are not whole requests of {v}")
    batch = rows // v
    slots = safe_idx.cpu().reshape(-1)[:batch].to(torch.int64)
    pooled = cache_mask.cpu().reshape(-1)[:batch].to(torch.bool)
    has = pooled & (slots > 0)
    wrows = (
        torch.arange(batch)
        if window_rows is None
        else window_rows.cpu().reshape(-1)[:batch].to(torch.int64)
    )
    current = x.float().view(batch, v, hidden)
    raw = old[slots.clamp(min=0)].float()  # [B, W - 1, H]
    w = weight.to(x.dtype).float()
    acc = torch.zeros_like(current)
    zero = torch.zeros(hidden)
    for tap in range(width):
        lag = width - 1 - tap
        values = []
        for p in range(v):
            if p >= lag:
                values.append(current[:, p - lag])
            else:
                prefix = raw[:, p - lag + width - 1]
                values.append(torch.where(has[:, None], prefix, zero))
        value = torch.stack(values, 1)
        acc = _fma(value, w[:, tap][None, None, :], acc)
        if lag < width - 1:
            for s in range(batch):
                if not bool(pooled[s]):
                    continue
                for p in range(v):
                    src = (
                        current[s, p - lag] if p >= lag else raw[s, p - lag + width - 1]
                    )
                    window_after[int(wrows[s]), p, width - 2 - lag] = src.to(
                        window.dtype
                    )
    acc = acc + current
    acc = acc * torch.tensor(sconv_scale(width), dtype=torch.float32)
    out = _residual(acc.view(rows, hidden), x.dtype, attention, partial)
    return out, window_after


__all__ = ["sconv_scale", "short_conv_decode_ref", "short_conv_verify_ref"]
