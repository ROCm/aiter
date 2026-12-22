# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host wrapper for FlyDSL gfx950 sparse MLA attention (DeepSeek-V4 fp8_ds_mla)."""

from __future__ import annotations

import torch

from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

from .kernels.pa_decode_sparse_fp8_gfx950 import (
    HEADS,
    LOG2E,
    TOKEN_BYTES,
    D,
    build_pa_decode_sparse_fp8_gfx950,
)
from .kernels.tensor_shim import _run_compiled, current_stream_arg

__all__ = [
    "flydsl_pa_decode_sparse",
    "flydsl_pa_decode_sparse_supported",
]

_PACKED_ROW_BYTES = TOKEN_BYTES + 8  # 584: 448 fp8 NoPE + 128 bf16 RoPE + 8 scale/pad
# Kernel computes per-key byte offsets inside each cache as unsigned 32-bit ints.
_MAX_CACHE_SPAN_BYTES = 1 << 32


def _tensor_spec(t: torch.Tensor) -> tuple:
    """Cache-key fragment capturing dtype, rank, and which axes are unit-stride."""
    return (t.dtype, t.ndim, tuple(s == 1 for s in t.stride()))


def _cache_span_bytes(cache: torch.Tensor) -> int:
    if cache.shape[0] == 0:
        return 0
    return (cache.shape[0] - 1) * cache.stride(0) + cache.shape[1] * cache.shape[2]


def _valid_packed_cache(cache: torch.Tensor) -> bool:
    if cache.dtype != torch.uint8 or cache.ndim != 3:
        return False
    if cache.shape[2] != _PACKED_ROW_BYTES or cache.stride(2) != 1:
        return False
    if cache.stride(1) != _PACKED_ROW_BYTES:
        return False
    block = cache.shape[1]
    if block <= 0 or (block & (block - 1)) != 0:
        return False
    return _cache_span_bytes(cache) < _MAX_CACHE_SPAN_BYTES


def flydsl_pa_decode_sparse_supported(
    q: torch.Tensor,
    unified_kv: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    attn_sink: torch.Tensor | None = None,
    kv_scales: torch.Tensor | None = None,
    kv_splits: int | None = None,
    skip_reduce: bool | None = False,
    *,
    extra_cache: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_indptr: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    inv_rope_positions: torch.Tensor | None = None,
    inv_rope_cos_sin_cache: torch.Tensor | None = None,
    out_mxfp8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> bool:
    """Return whether the gfx950 FlyDSL sparse MLA kernel handles this call."""
    if get_gfx_runtime() != "gfx950":
        return False
    if not q.is_cuda or q.ndim != 3 or q.dtype != torch.bfloat16:
        return False
    rows, num_heads, head_dim = q.shape
    if num_heads != HEADS or head_dim != D or q.stride(2) != 1:
        return False
    if kv_scales is not None or skip_reduce:
        return False
    if kv_splits is not None and not (1 <= int(kv_splits) <= 8):
        return False
    if not _valid_packed_cache(unified_kv) or unified_kv.device != q.device:
        return False
    if (
        kv_indices.device != q.device
        or kv_indices.dtype != torch.int32
        or kv_indices.ndim != 1
        or kv_indices.stride(0) != 1
        or kv_indptr.device != q.device
        or kv_indptr.dtype != torch.int32
        or kv_indptr.shape != (rows + 1,)
        or kv_indptr.stride(0) != 1
    ):
        return False
    if attn_sink is not None and (
        attn_sink.device != q.device or attn_sink.shape != (HEADS,)
    ):
        return False
    _extra = (extra_cache, extra_indices, extra_indptr)
    if any(x is not None for x in _extra):
        if any(x is None for x in _extra):
            return False
        if not _valid_packed_cache(extra_cache) or extra_cache.device != q.device:
            return False
        if (
            extra_indices.device != q.device
            or extra_indices.dtype != torch.int32
            or extra_indices.ndim != 1
            or extra_indices.stride(0) != 1
            or extra_indptr.device != q.device
            or extra_indptr.dtype != torch.int32
            or extra_indptr.shape != (rows + 1,)
            or extra_indptr.stride(0) != 1
        ):
            return False
    if (inv_rope_positions is None) != (inv_rope_cos_sin_cache is None):
        return False
    if inv_rope_positions is not None:
        if (
            inv_rope_positions.device != q.device
            or inv_rope_positions.dtype not in (torch.int32, torch.int64)
            or inv_rope_positions.shape != (rows,)
            or inv_rope_positions.stride(0) != 1
        ):
            return False
        if (
            inv_rope_cos_sin_cache.device != q.device
            or inv_rope_cos_sin_cache.dtype != torch.float32
            or inv_rope_cos_sin_cache.ndim != 2
            or inv_rope_cos_sin_cache.shape[1] != 64
            or inv_rope_cos_sin_cache.stride(1) != 1
        ):
            return False
    if out_mxfp8 is not None:
        if out is not None:
            return False
        out_data, out_scale = out_mxfp8
        if (
            out_data.device != q.device
            or out_scale.device != q.device
            or out_data.dtype != torch.float8_e4m3fn
            or out_scale.dtype != torch.uint8
            or out_data.shape != (rows, HEADS * D)
            or out_scale.shape != (rows, HEADS * D // 32)
            or out_data.stride(-1) != 1
            or out_scale.stride(-1) != 1
        ):
            return False
    elif out is not None:
        if (
            out.device != q.device
            or out.dtype != torch.bfloat16
            or out.shape != q.shape
            or out.stride(2) != 1
        ):
            return False
    return True


def flydsl_pa_decode_sparse(
    q: torch.Tensor,
    unified_kv: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    kv_scales: torch.Tensor | None = None,
    kv_splits: int | None = None,
    has_invalid: bool | None = True,
    skip_reduce: bool | None = False,
    *,
    extra_cache: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_indptr: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    inv_rope_positions: torch.Tensor | None = None,
    inv_rope_cos_sin_cache: torch.Tensor | None = None,
    out_mxfp8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """FlyDSL gfx950 sparse MLA attention for DeepSeek-V4 ``fp8_ds_mla`` caches.

    Accepts BF16 ``q`` ``[rows, 32, 512]`` and 3D ``[blocks, block, 584]`` uint8
    caches (main sliding-window and optional ``extra_*`` top-k). Entries of
    ``-1`` in ``kv_indices`` / ``extra_indices`` are skipped. Supports optional
    attention sink, inverse GPT-J RoPE epilogue, and BF16 or MXFP8 output.
    """
    del has_invalid  # The kernel predicates negative indices unconditionally.
    if get_gfx_runtime() != "gfx950":
        raise NotImplementedError("flydsl_pa_decode_sparse requires gfx950")
    if not q.is_cuda:
        raise RuntimeError("flydsl_pa_decode_sparse requires CUDA/HIP tensors")
    _extra = (extra_cache, extra_indices, extra_indptr)
    if any(x is not None for x in _extra) and any(x is None for x in _extra):
        raise ValueError(
            "extra_cache, extra_indices and extra_indptr go together: pass all "
            "three or none"
        )
    if kv_scales is not None or skip_reduce:
        raise NotImplementedError(
            "flydsl_pa_decode_sparse serves the packed fp8_ds_mla path without skip_reduce"
        )
    rows, num_heads, head_dim = q.shape
    if q.dtype != torch.bfloat16 or num_heads != HEADS or head_dim != D:
        raise ValueError(
            f"expected bf16 q [rows, {HEADS}, {D}], got {q.dtype} {tuple(q.shape)}"
        )
    if q.stride(2) != 1:
        raise ValueError("q must be contiguous along the head dimension")

    has_extra = extra_cache is not None
    if not has_extra:
        extra_cache, extra_indices, extra_indptr = unified_kv, kv_indices, kv_indptr
    for name, cache_ in (("unified_kv", unified_kv), ("extra_cache", extra_cache)):
        if not _valid_packed_cache(cache_):
            raise ValueError(
                f"{name} must be [blocks, pow2_block, {_PACKED_ROW_BYTES}] uint8"
            )
        if cache_.device != q.device:
            raise ValueError(f"{name} must be on the same device as q")

    use_mxfp8 = out_mxfp8 is not None
    if use_mxfp8:
        if out is not None:
            raise ValueError("out and out_mxfp8 are mutually exclusive")
        out_data, out_scale = out_mxfp8
        if (
            out_data.dtype != torch.float8_e4m3fn
            or out_scale.dtype != torch.uint8
            or out_data.shape != (rows, num_heads * head_dim)
            or out_scale.shape != (rows, num_heads * head_dim // 32)
            or out_data.stride(-1) != 1
            or out_scale.stride(-1) != 1
        ):
            raise ValueError("invalid out_mxfp8 tensor shapes, dtypes, or strides")
        if out_data.device != q.device or out_scale.device != q.device:
            raise ValueError("out_mxfp8 tensors must be on the same device as q")
        out_view = out_data.view(rows, num_heads, head_dim)
        os_stride0 = int(out_scale.stride(0))
    else:
        if out is None:
            out_view = torch.empty_like(q)
        else:
            if (
                out.dtype != torch.bfloat16
                or out.shape != q.shape
                or out.stride(2) != 1
            ):
                raise ValueError("out must be bf16 [rows, 32, 512] with stride(-1)==1")
            if out.device != q.device:
                raise ValueError("out must be on the same device as q")
            out_view = out
        out_scale = out_view
        os_stride0 = 0

    if rows == 0:
        return out_view

    has_sink = attn_sink is not None
    if has_sink:
        if attn_sink.device != q.device:
            raise ValueError("attn_sink must be on the same device as q")
        sink = (
            attn_sink.contiguous()
            if attn_sink.dtype == torch.float32
            else attn_sink.to(torch.float32).contiguous()
        )
    else:
        sink = q

    inv_rope = inv_rope_positions is not None
    if inv_rope != (inv_rope_cos_sin_cache is not None):
        raise ValueError("inv_rope_positions and inv_rope_cos_sin_cache go together")
    if inv_rope:
        if inv_rope_positions.dtype not in (torch.int32, torch.int64):
            raise ValueError("inv_rope_positions must be int32 or int64")
        if (
            inv_rope_positions.device != q.device
            or inv_rope_cos_sin_cache.device != q.device
        ):
            raise ValueError("inv_rope tensors must be on the same device as q")
        pos_i64 = inv_rope_positions.dtype == torch.int64
        positions, cos_sin = inv_rope_positions, inv_rope_cos_sin_cache
    else:
        pos_i64 = True
        positions, cos_sin = q, q

    cus = int(get_cu_num())
    if kv_splits is not None:
        split = int(kv_splits)
        if not (1 <= split <= 8):
            raise ValueError(f"kv_splits must be in [1, 8], got {split}")
        wide = rows * split > 2 * cus
    elif rows > cus:
        split, wide = 1, True
    else:
        split = max(2, min(8, (3 * cus) // max(rows, 1)))
        wide = rows * split > 2 * cus

    spans = [
        (c_.data_ptr(), c_.data_ptr() + _cache_span_bytes(c_))
        for c_ in (unified_kv, extra_cache)
    ]
    lo_ = min(a for a, _ in spans)
    buf = max(b for _, b in spans) - lo_ < (1 << 32) - 4096
    out_span_bytes = (
        (rows - 1) * out_view.stride(0) + (HEADS - 1) * out_view.stride(1) + D
    ) * out_view.element_size()
    nt_out = out_span_bytes < (1 << 31) - 4096
    wpe = None if rows > 2 * cus else 2

    launcher = build_pa_decode_sparse_fp8_gfx950(
        unified_kv.shape[1],
        extra_cache.shape[1],
        has_extra,
        has_sink,
        inv_rope,
        wide,
        split,
        buf,
        wpe,
        nt_out,
        use_mxfp8,
        pos_i64,
    )
    if split > 1:
        part = torch.empty(
            rows * split * HEADS * D, dtype=torch.bfloat16, device=q.device
        )
        ml = torch.empty(rows * split * HEADS * 2, dtype=torch.float32, device=q.device)
    else:
        part, ml = q, q

    spec_key = (
        q.device,
        _tensor_spec(q),
        _tensor_spec(out_view),
        _tensor_spec(out_scale),
        _tensor_spec(unified_kv),
        _tensor_spec(kv_indices),
        _tensor_spec(kv_indptr),
        _tensor_spec(extra_cache),
        _tensor_spec(extra_indices),
        _tensor_spec(extra_indptr),
        _tensor_spec(sink),
        _tensor_spec(positions),
        _tensor_spec(cos_sin),
        _tensor_spec(part),
        _tensor_spec(ml),
    )
    _run_compiled(
        launcher,
        q,
        out_view,
        out_scale,
        unified_kv,
        kv_indices,
        kv_indptr,
        extra_cache,
        extra_indices,
        extra_indptr,
        sink,
        positions,
        cos_sin,
        part,
        ml,
        int(q.stride(0)),
        int(q.stride(1)),
        int(out_view.stride(0)),
        int(out_view.stride(1)),
        os_stride0,
        int(unified_kv.stride(0)),
        int(extra_cache.stride(0)),
        int(cos_sin.stride(0)) if inv_rope else 0,
        float(softmax_scale) * LOG2E,
        int(rows),
        int(rows * split),
        current_stream_arg(),
        specialization_key=spec_key,
    )
    return out_view
