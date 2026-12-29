# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""``flydsl_flash_attn_func`` on gfx11 (RDNA3 / RDNA3.5: gfx110x, gfx115x).

``flash_attn_func_gfx11`` validates the call and launches
``flash_attn_func_gfx11.py``: BSHD bf16 / f16, any sequence lengths with
no padding, self- and cross-attention, causal, GQA / MQA, ``head_dim % 8 ==
0``, packed QKV and fused projection views read in place, ``softmax_scale``,
``out=`` and an optional fp32 LSE. ``fmha_kernels.flydsl_flash_attn_func``
hands gfx11 devices here; its gfx1201 path is unchanged. gfx117x is not
served: its WMMA operands follow the gfx12 layout although the target is
gfx11.
"""

from __future__ import annotations

import math
import warnings
from contextlib import nullcontext
from functools import lru_cache

import torch

from ...fmha_kernels import (
    _FP8_DTYPES,
    _has_unsupported_internal_overlap,
    _torch_dtype_to_str,
)
from ...fmha_utils import storage_overlaps
from .flash_attn_func_gfx11 import build_flash_attn_func_module_gfx11

__all__ = ["flash_attn_func_gfx11"]

# The kernel masks causal / tail keys at -1e30 in raw score units and applies
# softmax_scale afterwards; exp2 of their scaled, max-shifted score must be 0,
# which needs 1e30 * scale * log2(e) >= 128. 1e-28 gives 144.
_MIN_SOFTMAX_SCALE = 1e-28


@lru_cache(maxsize=64)
def _get_kernel_gfx11(
    device_index: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    causal: bool,
    dtype_str: str,
    softmax_scale: float | None,
    kv_tail: bool,
    num_waves: int,
    block_n: int,
    head_group: int | None,
    token_strides: tuple[int, int, int],
    return_lse: bool,
):
    # device_index intentionally participates in the cache key.
    return build_flash_attn_func_module_gfx11(
        num_heads=num_heads,
        head_dim=head_dim,
        causal=causal,
        dtype_str=dtype_str,
        sm_scale=softmax_scale,
        kv_tail=kv_tail,
        num_waves=num_waves,
        block_n=block_n,
        vt_rows=4 if block_n >= 64 else 2,
        head_group=head_group,
        q_token_stride=token_strides[0],
        k_token_stride=token_strides[1],
        v_token_stride=token_strides[2],
        num_kv_heads=num_kv_heads,
        return_lse=return_lse,
    )


def _gfx11_direct(t: torch.Tensor) -> bool:
    """True if the gfx11 kernel reads ``t`` in place: head_dim and heads packed
    (strides 1 and head_dim), token / batch strides multiples of 8 elements and a
    16-byte aligned start. Covers plain BSHD and views of a packed tensor such as
    ``qkv[:, :, i]`` of ``[B, S, 3, H, D]``. Strides of size-1 dims are ignored
    (PyTorch leaves them arbitrary, e.g. a ``[B, H, 1, D]`` transpose)."""
    batch, seq, num_heads, head_dim = t.shape
    s_b, s_t, s_h, s_d = t.stride()
    return (
        s_d == 1
        and (num_heads == 1 or s_h == head_dim)
        and (seq == 1 or (s_t >= num_heads * head_dim and s_t % 8 == 0))
        and (batch == 1 or (s_b % 8 == 0 and 0 <= s_b < 2**31))
        and t.data_ptr() % 16 == 0
    )


def _gfx11_strides(t: torch.Tensor) -> tuple[int, int]:
    """(token stride, batch stride) the gfx11 kernel uses for ``t``; a size-1
    dim gets the plain BSHD value (token) or 0 (batch), whatever its stride."""
    batch, seq, num_heads, head_dim = t.shape
    return (
        t.stride(1) if seq > 1 else num_heads * head_dim,
        t.stride(0) if batch > 1 else 0,
    )


def _gfx11_config(
    arch: str,
    seq_q: int,
    seq_kv: int,
    num_heads: int,
    head_dim: int,
    *,
    batch: int,
    causal: bool,
) -> tuple[int, int, int | None]:
    """(num_waves, block_n, head_group) for the gfx11 kernel.

    On gfx1151, long head_dim-128 attention runs faster with 512-row query
    blocks and at most 8 heads walked together, which keeps fewer K/V pages
    live at once: 1.02x-1.10x with seq_q and seq_kv of 4096 or more. Short
    sequences, short K/V (cross-attention), head_dim below 128 and head_dim
    160 / 256 measured flat or slower with it, so they keep (16, 32, all heads).

    On gfx1100 (96 CUs) the same long head_dim-128 attention runs faster with
    128-row query blocks (8 waves), 1.04x-1.35x, all heads walked together;
    from 512 query blocks (batch x heads x 512-row blocks) 512-row blocks are
    faster still, 1.17x-1.20x, where 128-row blocks give 1.07x-1.10x. Between
    96 and 300 blocks the 512-row blocks swing from 0.80x to 1.25x with the
    block count, so they are not used there. Non-causal attention takes the
    gfx1100 configs only when the K/V length is not a multiple of 32: the
    256-row build loses about a fifth on the K/V tail block, while at K/V
    lengths that are multiples of 32 the 128-row blocks measured up to 9%
    slower and the 512-row ones up to 12% slower, so those keep
    (16, 32, all heads).
    """
    long_128 = head_dim == 128 and min(seq_q, seq_kv) >= 4096
    if arch == "gfx1151" and long_128:
        return 32, 32, max(g for g in range(1, 9) if num_heads % g == 0)
    if arch == "gfx1100" and long_128 and (causal or seq_kv % 32 != 0):
        blocks = batch * num_heads * -(-seq_q // 512)
        return (32 if blocks >= 512 else 8), 32, None
    return 16, 32, None


def flash_attn_func_gfx11(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    softmax_scale: float | None = None,
    stream: torch.cuda.Stream | None = None,
    out: torch.Tensor | None = None,
    return_lse: bool = False,
    arch: str = "",
    descales: tuple = (None, None, None),
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """``flydsl_flash_attn_func`` for a gfx11 device; the caller has checked
    that q, k and v are CUDA tensors on one device. ``arch`` is the base arch
    name (``gfx1151``), ``descales`` the q / k / v descales (FP8 only, so they
    must be None here). Returns ``out``, or ``(out, lse)`` with ``return_lse``
    (fp32 ``[B, H, Sq]``, natural log, as in flash-attn)."""
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError(
            f"expected 4D BSHD tensors, got {q.dim()}/{k.dim()}/{v.dim()} dimensions"
        )
    if k.shape != v.shape:
        raise ValueError(
            f"k/v shapes must match, got {tuple(k.shape)}/{tuple(v.shape)}"
        )
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError(f"q/k/v dtype must match: {q.dtype}/{k.dtype}/{v.dtype}")
    # K/V may have fewer heads than Q (GQA / MQA).
    heads_ok = q.shape[2] == k.shape[2] or (
        k.shape[2] > 0 and q.shape[2] % k.shape[2] == 0
    )
    if q.shape[0] != k.shape[0] or q.shape[3] != k.shape[3] or not heads_ok:
        raise ValueError(
            "q/k must share batch, num_heads (gfx11: num_heads a multiple of "
            "the K/V heads), and head dimension, got "
            f"{tuple(q.shape)}/{tuple(k.shape)}"
        )
    if stream is not None:
        if not isinstance(stream, torch.cuda.Stream):
            raise TypeError(
                "stream must be a torch.cuda.Stream or None, got "
                f"{type(stream).__name__}"
            )
        if stream.device != q.device:
            raise ValueError(f"stream must belong to {q.device}, got {stream.device}")

    batch, seq_q, num_heads, head_dim = q.shape
    seq_kv = k.shape[1]
    if batch == 0 or seq_q == 0 or seq_kv == 0 or num_heads == 0:
        raise ValueError(
            "batch, query sequence length, KV sequence length, and num_heads "
            "must all be non-zero"
        )
    if causal and seq_q != seq_kv:
        raise ValueError("causal cross-attention is not supported")
    if head_dim % 8 != 0:
        raise ValueError(f"gfx11 kernel requires head_dim % 8 == 0, got {head_dim}")

    if softmax_scale is not None:
        if torch.is_tensor(softmax_scale):
            if softmax_scale.numel() != 1:
                raise ValueError("softmax_scale must be a scalar")
            if softmax_scale.device.type != "cpu":
                raise ValueError("tensor softmax_scale must be on CPU")
            softmax_scale = softmax_scale.item()
        softmax_scale = float(softmax_scale)
        if not math.isfinite(softmax_scale) or softmax_scale <= 0:
            raise ValueError("softmax_scale must be finite and positive")
        if softmax_scale < _MIN_SOFTMAX_SCALE:
            raise ValueError(
                f"softmax_scale must be at least {_MIN_SOFTMAX_SCALE:g} on gfx11: "
                "the kernel masks keys at -1e30 in raw score units and applies "
                "the scale afterwards, so a smaller scale lets masked keys leak "
                "probability"
            )

    if q.dtype in _FP8_DTYPES:
        raise ValueError("the gfx11 kernel supports bf16/f16 only, got FP8 input")
    if any(scale is not None for scale in descales):
        raise ValueError("q/k/v descales are only valid for FP8 input")
    dtype_str = _torch_dtype_to_str(q.dtype)

    if out is not None:
        if out.shape != q.shape:
            raise ValueError(f"out must have shape {tuple(q.shape)}")
        if out.dtype != q.dtype:
            raise ValueError(f"out must have dtype {q.dtype}")
        if out.device != q.device:
            raise ValueError(f"out must be on {q.device}")
        if _has_unsupported_internal_overlap(out):
            raise ValueError(
                "out must not have internal overlap or unsupported striding"
            )
        if any(storage_overlaps(out, tensor) for tensor in (q, k, v)):
            raise ValueError("out must not overlap q, k, v, or FP8 descale storage")
    materialized_inputs = not (
        _gfx11_direct(q) and _gfx11_direct(k) and _gfx11_direct(v)
    )
    temporary_output = out is not None and not out.is_contiguous()
    if materialized_inputs or temporary_output:
        parts = []
        if materialized_inputs:
            parts.append("non-contiguous Q/K/V")
        if temporary_output:
            parts.append("a non-contiguous out")
        warnings.warn(
            "flydsl_flash_attn_func materializes "
            + " and ".join(parts)
            + "; provide contiguous tensors to avoid the copy",
            stacklevel=3,
        )

    num_waves, block_n, head_group = _gfx11_config(
        arch,
        seq_q,
        seq_kv,
        num_heads,
        head_dim,
        batch=batch,
        causal=causal,
    )
    # A call on the current stream of the current device needs no device or
    # stream switch: the output is allocated and the kernel launched on that
    # same stream. The two context managers cost about as much host time as the
    # kernel takes on a 256-token call, so they are entered only for an explicit
    # stream or a tensor on another device. record_stream stays unconditional:
    # the caller may sit inside torch.cuda.stream(side) with tensors allocated
    # on another stream, whose allocator must not reuse the storage before this
    # launch has run.
    own_stream = stream is None and q.device.index == torch.cuda.current_device()
    with nullcontext() if own_stream else torch.cuda.device(q.device.index):
        launch_stream = (
            stream if stream is not None else torch.cuda.current_stream(q.device)
        )
        with nullcontext() if own_stream else torch.cuda.stream(launch_stream):
            for tensor in (q, k, v):
                tensor.record_stream(launch_stream)
            if out is not None:
                out.record_stream(launch_stream)

            # Plain BSHD and packed views (e.g. qkv[:, :, i] of [B, S, 3, H, D])
            # are read in place; anything else is copied. .contiguous() returns
            # an already-contiguous tensor as is, so a misaligned one is cloned.
            def _readable(t):
                if _gfx11_direct(t):
                    return t
                c = t.contiguous()
                return (
                    c
                    if _gfx11_direct(c)
                    else t.clone(memory_format=torch.contiguous_format)
                )

            q_c, k_c, v_c = (_readable(t) for t in (q, k, v))
            strides = [_gfx11_strides(t) for t in (q_c, k_c, v_c)]
            # Per-batch buffer descriptors address with 32-bit byte offsets. The
            # kernel reads and writes whole query / key blocks and relies on the
            # descriptor bound to drop the rows past seq_q / seq_kv, so the
            # padded rows must stay below 2 GiB as well: a padded row's own
            # offset (row x token stride) must not wrap onto a valid row.
            blocks = (16 * num_waves, block_n, block_n)
            for t, seq, block, (tok, _) in zip(
                (q_c, k_c, v_c), (seq_q, seq_kv, seq_kv), blocks, strides
            ):
                rows = (-(-seq // block) * block - 1) * tok + t.shape[2] * head_dim
                if rows * t.element_size() >= 2**31:
                    raise ValueError(
                        "one batch slice of q/k/v, padded to the kernel's query / "
                        "key block, must be smaller than 2 GiB"
                    )
            # The kernel writes O as plain BSHD: allocate it that way (empty_like
            # would keep the strides of a dense permuted q, e.g. a seq-first
            # transpose) and write into out only if it is plain BSHD and aligned.
            write_in_place = (
                out is not None and out.is_contiguous() and out.data_ptr() % 16 == 0
            )
            o = (
                out
                if write_in_place
                else torch.empty(q.shape, dtype=q.dtype, device=q.device)
            )
            lse = (
                torch.empty(
                    batch, num_heads, seq_q, dtype=torch.float32, device=q.device
                )
                if return_lse
                else None
            )
            exe = _get_kernel_gfx11(
                device_index=q.device.index,
                num_heads=num_heads,
                num_kv_heads=k.shape[2],
                head_dim=head_dim,
                causal=causal,
                dtype_str=dtype_str,
                softmax_scale=softmax_scale,
                kv_tail=seq_kv % block_n != 0,
                num_waves=num_waves,
                block_n=block_n,
                head_group=head_group,
                token_strides=tuple(tok for tok, _ in strides),
                return_lse=return_lse,
            )
            exe(
                q_c,
                k_c,
                v_c,
                o,
                batch,
                seq_q,
                seq_kv,
                stream=launch_stream,
                q_batch_stride=strides[0][1],
                k_batch_stride=strides[1][1],
                v_batch_stride=strides[2][1],
                lse=lse,
            )
            if out is not None and not write_in_place:
                out.copy_(o)
                o = out
    return (o, lse) if return_lse else o
