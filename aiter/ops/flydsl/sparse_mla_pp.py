# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx942 FlyDSL sparse MLA forward (8-wave ping-pong) host wrapper. bf16, H=16, D=512.

For prefill-sized calls: each workgroup walks its tokens' whole top-k list (no split-K),
so a decode-sized call, with few tokens, leaves most CUs idle. ``sparse_mla_fwd`` routes
here on gfx942 only where ``sparse_mla_pp_preferred`` says the kernel is the faster one.
"""

from __future__ import annotations

import math
from functools import cache

import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.kernels.sparse_mla_pp import (
    BLOCK_K,
    HEAD_DIM,
    NUM_HEADS,
    TOKENS_PER_WG,
    compile_sparse_mla_pp,
)
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, ptr_arg

__all__ = [
    "sparse_mla_pp_fwd_flydsl",
    "sparse_mla_pp_preferred",
    "sparse_mla_pp_supported",
]

# slot * D and token * H * D are int32 element offsets
MAX_TOKENS = (1 << 31) // (NUM_HEADS * HEAD_DIM)
MAX_KV_ROWS = (1 << 31) // HEAD_DIM
# Two KV tiles per loop trip
TOPK_MULTIPLE = 2 * BLOCK_K
# (min top-k, min tokens): from which token count this kernel is at least 1.1x faster than
# the gfx942 Gluon kernel (split-K), by kernel device time on MI325X, paged GLM-5.3-Flash
# indices, cache flushed. The steps follow the Gluon kernel's split count, which grows at
# T = 320 and 640. At the first routed T / one step below it:
#   topk >= 1536: T = 320: 1.14x (1536) .. 1.39x (4096) / T = 288: 0.67-0.73x
#   topk 1024-1535: T = 512: 1.13-1.16x / T = 320-448: 1.03-1.13x
#   topk 256-1023: T = 640: 1.16-1.46x / T = 576: 0.85-0.94x
#   topk 128-255: T = 1024: 1.19-1.33x / T = 640-896: 1.04-1.10x
#   topk < 128: never 1.1x (the tail split needs >= 8 KV tiles)
# topk 2048 runs 1.2x at T = 320, 2.5x at 1024, 2.7x at 16384.
PP_ROUTE_MIN_TOKENS = ((1536, 320), (1024, 512), (256, 640), (128, 1024))


@cache
def _cu_count(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _index_span_ok(n_tok: int, topk: int) -> bool:
    # the index buffer's soffset is an i32 element offset, scaled by 4 in i32
    return 0 < n_tok * topk * 4 <= 0xFFFFFFFF


def scale_ok(scale: float) -> bool:
    """softmax_scale in the kernel's range: finite and positive."""
    return 0 < scale < float("inf")


def same_device(q: torch.Tensor, *tensors: torch.Tensor | None) -> bool:
    """q on a GPU and every given tensor on q's device: the kernel takes raw device
    pointers, so a host or another GPU's tensor must not reach it."""
    return q.is_cuda and all(t is None or t.device == q.device for t in tensors)


def sparse_mla_pp_preferred(n_tok: int, topk: int) -> bool:
    """Whether this kernel is at least 1.1x faster than the Gluon kernel for T = n_tok
    at this top-k."""
    return any(topk >= k and n_tok >= t for k, t in PP_ROUTE_MIN_TOKENS)


def sparse_mla_pp_supported(
    q: torch.Tensor, kv: torch.Tensor, n_indices: int, out: torch.Tensor | None = None
) -> bool:
    """Whether the kernel takes this call: gfx942, bf16 contiguous q [T, 16, 512] and kv
    [N, 512], T * topk == n_indices with topk % 32 == 0, int32 offsets in range. Host
    metadata only: no sync. Devices are same_device's to check, and the uniform CSR is
    the caller's to guarantee."""
    if get_gfx_runtime() != "gfx942":
        return False
    if q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16:
        return False
    if q.ndim != 3 or kv.ndim != 2 or q.shape[1:] != (NUM_HEADS, HEAD_DIM):
        return False
    if kv.shape[1] != HEAD_DIM or not (q.is_contiguous() and kv.is_contiguous()):
        return False
    n_tok = q.shape[0]
    if not 0 < n_tok < MAX_TOKENS or kv.shape[0] >= MAX_KV_ROWS or n_indices % n_tok:
        return False
    topk = n_indices // n_tok
    if topk % TOPK_MULTIPLE or not _index_span_ok(n_tok, topk):
        return False
    return out is None or (
        out.shape == q.shape and out.dtype == q.dtype and out.is_contiguous()
    )


def sparse_mla_pp_fwd_flydsl(
    q: torch.Tensor,
    kv: torch.Tensor,
    kv_indices: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    softmax_scale: float | None = None,
    attn_sink: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sparse MLA attention with a uniform top-k per token.

    Args:
        q: [T, 16, 512] bf16 queries (the latent; rope-free).
        kv: [N, 512] bf16 KV pool, row = slot.
        kv_indices: [T * topk] int32 slot ids, token t's list at [t * topk, (t + 1) * topk);
            topk must be a multiple of 32. No -1 sentinels.
        out: optional [T, 16, 512] bf16 destination.
        softmax_scale: defaults to 1 / sqrt(512).
        attn_sink: optional [16] per-head sink logit (joins the denominator only).

    Returns:
        out.
    """
    if not sparse_mla_pp_supported(q, kv, kv_indices.numel(), out):
        raise ValueError(
            "sparse_mla_pp needs gfx942, bf16 contiguous q [T, 16, 512] and kv [N, 512], "
            f"T * topk indices with topk % {TOPK_MULTIPLE} == 0 and int32 offsets in "
            f"range; got q {tuple(q.shape)} {q.dtype}, kv {tuple(kv.shape)} {kv.dtype}, "
            f"{kv_indices.numel()} indices"
        )
    if not same_device(q, kv, kv_indices, out, attn_sink):
        raise ValueError(
            "sparse_mla_pp needs q on a GPU and kv, kv_indices, out and attn_sink on its "
            f"device ({q.device})"
        )
    n_tok = q.shape[0]
    topk = kv_indices.numel() // n_tok
    scale = 1.0 / math.sqrt(HEAD_DIM) if softmax_scale is None else float(softmax_scale)
    if not scale_ok(scale):
        raise ValueError(f"softmax_scale must be finite and positive, got {scale}")
    if out is None:
        out = torch.empty_like(q)
    has_sink = attn_sink is not None
    if has_sink:
        if attn_sink.numel() != NUM_HEADS:
            raise ValueError(f"attn_sink must have {NUM_HEADS} elements")
        attn_sink = attn_sink.reshape(-1).to(torch.float32).contiguous()
    else:
        attn_sink = torch.empty(1, dtype=torch.float32, device=q.device)
    idx = kv_indices.reshape(-1).to(torch.int32).contiguous()
    device = _device_index(q.device)
    # a launcher per GPU: one loaded on a GPU does not launch on another
    kernel = compile_sparse_mla_pp(has_sink, n_cu=_cu_count(device), device=device)
    _run_compiled(
        kernel,
        ptr_arg(q, fx.BFloat16),
        ptr_arg(kv, fx.BFloat16),
        ptr_arg(idx, fx.Int32),
        ptr_arg(out, fx.BFloat16),
        int(n_tok),
        int(topk),
        float(scale),
        ptr_arg(attn_sink, fx.Float32),
        -(-n_tok // TOKENS_PER_WG),
        fx.Stream(torch.cuda.current_stream(q.device)),
    )
    return out
