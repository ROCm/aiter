# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Code-object launch for gfx950 H32/D512 sparse MLA."""

import ctypes
import math
import os
from functools import cache
from typing import ClassVar

import torch

from aiter import logger
from aiter.jit.core import AITER_ASM_DIR
from aiter.ops.asm.asm_utils import (
    device_guard,
    get_function,
    get_gfx_from_device,
    launch_co,
    register_asm_custom_op,
)

_CODE_OBJECT = os.path.join(
    AITER_ASM_DIR, "gfx950", "sparse_mla_pp", "mla_hd512_fp8_pp.co"
)


class _Kernarg(ctypes.Structure):
    _fields_: ClassVar = [
        ("q", ctypes.c_uint64),
        ("kv", ctypes.c_uint64),
        ("indices", ctypes.c_uint64),
        ("indptr", ctypes.c_uint64),
        ("out", ctypes.c_uint64),
        ("lse", ctypes.c_uint64),
        ("q_scale", ctypes.c_uint64),
        ("kv_scale", ctypes.c_uint64),
        ("kv_rows", ctypes.c_uint32),
        ("scale_log2e", ctypes.c_float),
        ("kv_stride_bytes", ctypes.c_uint32),
        ("index_count", ctypes.c_uint32),
    ]


assert ctypes.sizeof(_Kernarg) == 80


class _HybridKernarg(ctypes.Structure):
    _fields_: ClassVar = [
        ("base", _Kernarg),
        ("pairs", ctypes.c_uint32),
        ("singles", ctypes.c_uint32),
    ]


class _SplitKernarg(ctypes.Structure):
    _fields_: ClassVar = [
        ("base", _Kernarg),
        ("split_log2", ctypes.c_uint32),
    ]


assert ctypes.sizeof(_HybridKernarg) == ctypes.sizeof(_SplitKernarg) == 88


def _paired_blocks(queries: int, decode: bool) -> int:
    # A pair owns two adjacent CSR rows. One pair among 255 singles can
    # determine the latency of a whole decode batch on the 256-CU MI355X.
    if decode and 256 < queries <= 512:
        return queries // 2
    # Use 256 pairs per full round. Fill a partial round with singles
    # first, then replace a single with a pair for each extra query.
    rounds, tail = divmod(queries, 512)
    return rounds * 256 + max(0, tail - 256)


def _launch(
    q: torch.Tensor,
    kv: torch.Tensor,
    indptr: torch.Tensor,
    indices: torch.Tensor,
    q_scale: torch.Tensor,
    kv_scale: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    softmax_scale: float,
    num_splits: int = 1,
    decode: bool = False,
) -> None:
    device = q.device.index
    with device_guard(device):
        args = _Kernarg(
            q.data_ptr(),
            kv.data_ptr(),
            indices.data_ptr(),
            indptr.data_ptr(),
            out.data_ptr(),
            0 if lse is None else lse.data_ptr(),
            q_scale.data_ptr(),
            kv_scale.data_ptr(),
            kv.shape[0],
            softmax_scale * math.log2(math.e),
            kv.stride(0) * kv.element_size(),
            indices.numel(),
        )
        if (args.q | args.kv | args.out) & 15:
            raise ValueError("PP requires 16-byte aligned Q, KV and output")
        symbol = "pp_decode" if decode else "pp_prefill"
        # The last row, not the number of selected IDs, bounds the byte span.
        if (args.kv_rows - 1) * args.kv_stride_bytes + 512 > 1 << 32:
            symbol += "_wide"
        if num_splits > 1:
            symbol += "_split"
            args = _SplitKernarg(args, num_splits.bit_length() - 1)
            blocks = q.shape[0] * num_splits
        else:
            pairs = _paired_blocks(q.shape[0], decode)
            singles = q.shape[0] - 2 * pairs
            args = _HybridKernarg(args, pairs, singles)
            blocks = pairs + singles
        func = get_function(_CODE_OBJECT, symbol, device)
        launch_co(func, (blocks, 1, 1), (512, 1, 1), args)


_launch_op = register_asm_custom_op("sparse_mla_pp_out", _launch, ("out", "lse"))


class _MergeKernarg(ctypes.Structure):
    _fields_: ClassVar = [
        ("partial_out", ctypes.c_uint64),
        ("partial_lse", ctypes.c_uint64),
        ("out", ctypes.c_uint64),
        ("lse", ctypes.c_uint64),
    ]


def _merge(
    partial_out: torch.Tensor,
    partial_lse: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    num_splits: int,
) -> None:
    # Dense [query * splits + split, head, 512] partials. One wave per head.
    device = out.device.index
    with device_guard(device):
        args = _MergeKernarg(
            partial_out.data_ptr(),
            partial_lse.data_ptr(),
            out.data_ptr(),
            0 if lse is None else lse.data_ptr(),
        )
        func = get_function(_CODE_OBJECT, f"mla_pp_merge_{num_splits}", device)
        launch_co(func, (out.shape[0] * 32, 1, 1), (64, 1, 1), args)


_merge_op = register_asm_custom_op("sparse_mla_pp_merge", _merge, ("out", "lse"))


@torch.compiler.assume_constant_result
def _has_code_object(path):
    return _cached_code_object(path)


@cache
def _cached_code_object(path):
    # Triton-only installations omit the packaged assembly.
    return os.path.isfile(path)


def _decline(reason):
    if not torch.compiler.is_compiling():
        _log_decline(reason)


@cache
def _log_decline(reason):
    logger.debug("Sparse MLA PP fallback: %s", reason)


def _auto_splits(queries: int, entries: int, decode: bool = False) -> int:
    # MI355X crossovers include the ASM merge. Use only host shape metadata.
    if decode and entries == queries * 2048:
        limits = ((6, 16), (20, 8), (56, 4), (112, 2))
    else:
        limits = ((8, 16), (16, 8), (64, 4), (128, 2))
    # Each pair of wave groups processes 128 IDs.
    for limit, splits in limits:
        if queries <= limit and entries >= queries * splits * 128:
            return splits
    return 1


def try_mla_pp(
    q: torch.Tensor,
    kv: torch.Tensor,
    indptr: torch.Tensor,
    indices: torch.Tensor,
    q_scale: torch.Tensor,
    kv_scale: torch.Tensor,
    out: torch.Tensor | None,
    return_lse: bool,
    scale: float,
    kv_splits: int | None = None,
    *,
    decode: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Return BF16 output and optional FP32 LSE, or None for unsupported inputs.

    Use decode=True for independent single-token requests. This selects
    non-temporal KV loads and the decode workgroup policy. The default
    assumes prefill, since a query count alone cannot identify decode.
    Leave kv_splits=None for automatic selection. Set it to 1 to disable
    split-KV across workgroups without disabling query pairs.

    Supply valid int32 CSR offsets. Both q_scale and kv_scale must be
    positive and finite. PP masks negative IDs and IDs at or above the
    number of KV rows. Empty and fully masked rows produce zero output
    and negative infinity for LSE.
    A caller-provided output must not overlap any input.
    Eager mode declines unaligned buffers. Compiled mode copies them to
    aligned storage because a graph cannot change its return type at runtime.
    """
    if q.ndim != 3 or q.shape[1:] != (32, 512):
        return _decline("expected H32/D512 queries")
    n = q.shape[0]
    if not 1 <= n <= 1 << 17 or not isinstance(decode, bool):
        return _decline("unsupported query count or decode flag")
    if kv_splits is None:
        num_splits = _auto_splits(n, indices.numel(), decode)
    elif (
        isinstance(kv_splits, int)
        and not isinstance(kv_splits, bool)
        and kv_splits in (1, 2, 4, 8, 16, 32)
        and (kv_splits == 1 or n <= 512)
    ):
        num_splits = kv_splits
    else:
        return _decline("unsupported batch size or split count")
    compiling = torch.compiler.is_compiling()
    if not _has_code_object(_CODE_OBJECT):
        return _decline("missing PP code object")
    if not (
        q.is_cuda
        and get_gfx_from_device(q.device) == "gfx950"
        and q.dtype == torch.float8_e4m3fn
        and kv.dtype in (torch.float8_e4m3fn, torch.uint8)
        and indptr.device == indices.device == q.device
        and indptr.shape == (n + 1,)
        and indices.ndim == 1
        and all(
            isinstance(s, torch.Tensor) and s.dtype == torch.float32 and s.numel() == 1
            for s in (q_scale, kv_scale)
        )
        and q.is_contiguous()
        and (compiling or q.data_ptr() % 16 == 0)
        and kv.device == q.device
        and kv.ndim == 2
        and kv.size(1) == 512
        and 0 < kv.size(0) < 1 << 31
        and kv.stride(1) == 1
        and 512 <= kv.stride(0) < 1 << 14
        and kv.stride(0) % 16 == 0
        and (compiling or kv.data_ptr() % 16 == 0)
        and indptr.dtype == indices.dtype == torch.int32
        and indptr.is_contiguous()
        and indices.is_contiguous()
        and indices.numel() < 1 << 30
        and q_scale.device == kv_scale.device == q.device
        and math.isfinite(scale)
        and scale > 0
    ):
        return _decline("unsupported input layout, alignment or scale")
    if out is None:
        out = torch.empty_like(q, dtype=torch.bfloat16)
    elif not (
        out.shape == q.shape
        and out.device == q.device
        and out.dtype == torch.bfloat16
        and out.is_contiguous()
        and (compiling or out.data_ptr() % 16 == 0)
    ):
        return _decline("unsupported output layout or alignment")
    elif not compiling:
        _check_overlap(out, q, kv, indices, indptr, q_scale, kv_scale)
    lse = (
        torch.empty(q.shape[:2], dtype=torch.float32, device=q.device)
        if return_lse
        else None
    )
    if compiling:
        _compiled_op(
            q,
            kv,
            indptr,
            indices,
            q_scale,
            kv_scale,
            out,
            lse,
            float(scale),
            num_splits,
            decode,
        )
        return out, lse
    _run(q, kv, indptr, indices, q_scale, kv_scale, out, lse, scale, num_splits, decode)
    return out, lse


def _check_overlap(out, *inputs):
    out_start = out.data_ptr()
    out_end = out_start + out.numel() * out.element_size()
    for inp in inputs:
        if not inp.numel():
            continue
        start = inp.data_ptr()
        span = (
            1 + sum((n - 1) * stride for n, stride in zip(inp.shape, inp.stride()))
        ) * inp.element_size()
        if out_start < start + span and start < out_end:
            raise ValueError("PP output must not overlap an input")


def _run(
    q, kv, indptr, indices, q_scale, kv_scale, out, lse, scale, num_splits, decode
):
    n = q.shape[0]
    dst, stats = out, lse
    if num_splits > 1:
        dst = out.new_empty((n * num_splits, *q.shape[1:]))
        stats = out.new_empty((n * num_splits, q.shape[1]), dtype=torch.float32)
    _launch_op(
        q,
        kv,
        indptr,
        indices,
        q_scale,
        kv_scale,
        dst,
        stats,
        float(scale),
        num_splits,
        decode,
    )
    if num_splits > 1:
        _merge_op(dst, stats, out, lse, num_splits)


def _compiled(
    q: torch.Tensor,
    kv: torch.Tensor,
    indptr: torch.Tensor,
    indices: torch.Tensor,
    q_scale: torch.Tensor,
    kv_scale: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    scale: float,
    num_splits: int,
    decode: bool,
) -> None:
    # Dynamo cannot see actual addresses. Check the original buffers on every
    # call, before split-KV substitutes scratch space or the merge writes out.
    _check_overlap(out, q, kv, indices, indptr, q_scale, kv_scale)
    # A compiled graph cannot switch its return type to None at runtime.
    # Stage only misaligned buffers. DLPack can hide a shifted base pointer.
    if q.data_ptr() % 16:
        q = q.clone(memory_format=torch.contiguous_format)
    if kv.data_ptr() % 16:
        kv = kv.clone(memory_format=torch.contiguous_format)
    dst = torch.empty_like(out) if out.data_ptr() % 16 else out
    _run(q, kv, indptr, indices, q_scale, kv_scale, dst, lse, scale, num_splits, decode)
    if dst is not out:
        out.copy_(dst)


_compiled_op = register_asm_custom_op(
    "sparse_mla_pp_checked_out", _compiled, ("out", "lse")
)
