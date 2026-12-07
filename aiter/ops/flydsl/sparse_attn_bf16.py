# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL BF16 sparse attention over two KV sources on gfx1250.

:func:`flydsl_sparse_attn_bf16` takes the arguments of
:func:`aiter.ops.mla_sparse_prefill.mla_sparse_prefill` (the opus
``opus_mla_v4_prefill_a16w16`` contract): q ``[T, 64, 512]`` bf16, a prefix
source ``unified_kv`` ``[*, 512]`` and an extend source ``kv`` ``[*, 512]``,
each token's rows of them as CSR int32 lists, a per-head fp32 sink. The opus
path takes this backend when ``AITER_FLYDSL_SPARSE_ATTN=1`` on gfx1250
(:func:`use_flydsl_sparse_attn`).
"""

import functools
import os

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_cu_num, get_lds_capacity_bytes

from .kernels.tensor_shim import _run_compiled, ptr_arg

__all__ = ["flydsl_sparse_attn_bf16", "use_flydsl_sparse_attn"]

ENV_SWITCH = "AITER_FLYDSL_SPARSE_ATTN"
NUM_HEADS = 64
HEAD_DIM = 512
KV_TILE = 64


def _flag_on() -> bool:
    return os.environ.get(ENV_SWITCH, "0").strip().lower() in ("1", "true", "on")


def supports(q, unified_kv, kv) -> bool:
    """Whether :func:`flydsl_sparse_attn_bf16` serves these tensors."""
    return (
        q.dim() == 3
        and q.shape[1] == NUM_HEADS
        and q.shape[2] == HEAD_DIM
        and q.dtype == torch.bfloat16
        and unified_kv.dtype == torch.bfloat16
        and kv.dtype == torch.bfloat16
        and unified_kv.size(-1) == HEAD_DIM
        and kv.size(-1) == HEAD_DIM
        and unified_kv.is_contiguous()
        and kv.is_contiguous()
    )


def use_flydsl_sparse_attn(gfx: str, q, unified_kv, kv) -> bool:
    """The opus dispatch's test: the env switch is on, gfx1250, a served shape."""
    return (
        _flag_on()
        and gfx in ("gfx1250", "gfx1250-strict")
        and supports(q, unified_kv, kv)
    )


@functools.cache
def _lds_size(device_index: int) -> int:
    props = torch.cuda.get_device_properties(device_index)
    lds = getattr(props, "shared_memory_per_multiprocessor", None)
    return int(lds) if lds else get_lds_capacity_bytes("gfx1250")


@functools.lru_cache(maxsize=256)
def _work_indptr(num_items: int, num_workers: int, device_index: int) -> torch.Tensor:
    bounds = [w * num_items // num_workers for w in range(num_workers + 1)]
    return torch.tensor(bounds, dtype=torch.int32, device=f"cuda:{device_index}")


def _auto_splits(num_tokens: int, avg_keys: float, num_cus: int) -> int:
    """Splits a token. Up to half the CUs in work items, at most a split a tile: a
    split item writes a 128 KB fp32 partial, which past that costs more than the
    parallelism gains (gfx1250, 640 keys: T = 1, 8 -> 10, 16 -> 8, 32 -> 4,
    64 -> 2, 128.. -> 1)."""
    tiles = max(1, -(-int(avg_keys) // KV_TILE))
    return max(1, min(tiles, num_cus // 2 // num_tokens, 32))


def _check(name, t, dtype, shape=None):
    if t.dtype != dtype:
        raise ValueError(f"{name}: expected {dtype}, got {t.dtype}")
    if shape is not None and tuple(t.shape) != tuple(shape):
        raise ValueError(f"{name}: expected shape {list(shape)}, got {list(t.shape)}")
    if not t.is_contiguous():
        raise ValueError(f"{name}: expected a contiguous tensor")


def flydsl_sparse_attn_bf16(
    q: torch.Tensor,
    unified_kv: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    out: torch.Tensor | None = None,
    num_kv_splits: int | None = None,
) -> torch.Tensor:
    """Sparse attention of each token of ``q`` over its prefix rows of
    ``unified_kv`` then its extend rows of ``kv`` (keys = values, D = 512), with
    ``attn_sink[h]`` in the softmax denominator. Slots outside their source (the
    ``-1`` sentinel among them) are skipped. Writes ``out`` when given and
    returns it.
    """
    from .kernels.sparse_attn_bf16_gfx1250 import (
        MAX_SPLITS,
        flat_capacity,
        launch_sparse_attn_bf16,
        launch_sparse_attn_prep,
        launch_sparse_attn_reduce,
    )

    if not supports(q, unified_kv, kv):
        raise ValueError(
            "flydsl_sparse_attn_bf16 serves bf16 q [T, 64, 512] and contiguous bf16 "
            f"[*, 512] sources; got q {tuple(q.shape)} {q.dtype}, unified_kv "
            f"{tuple(unified_kv.shape)} {unified_kv.dtype}, kv {tuple(kv.shape)} {kv.dtype}"
        )
    _check("q", q, torch.bfloat16)
    num_tokens = q.size(0)
    for name, t in (
        ("kv_indices_prefix", kv_indices_prefix),
        ("kv_indices_extend", kv_indices_extend),
    ):
        _check(name, t, torch.int32)
    for name, t in (
        ("kv_indptr_prefix", kv_indptr_prefix),
        ("kv_indptr_extend", kv_indptr_extend),
    ):
        _check(name, t, torch.int32, (num_tokens + 1,))
    if out is None:
        out = torch.empty_like(q)
    else:
        _check("out", out, torch.bfloat16, q.shape)
    if num_tokens == 0:
        return out
    has_sink = attn_sink is not None
    if has_sink:
        attn_sink = attn_sink.to(torch.float32).contiguous()
        if attn_sink.numel() != NUM_HEADS:
            raise ValueError(
                f"attn_sink: expected {NUM_HEADS} values, got {attn_sink.numel()}"
            )

    ukv_rows = unified_kv.view(-1, HEAD_DIM)
    kv_rows = kv.view(-1, HEAD_DIM)
    device_index = (
        q.device.index if q.device.index is not None else torch.cuda.current_device()
    )
    num_cus = get_cu_num()
    nnz = kv_indices_prefix.numel() + kv_indices_extend.numel()
    if num_kv_splits is None:
        num_splits = _auto_splits(num_tokens, nnz / num_tokens, num_cus)
    else:
        num_splits = int(num_kv_splits)
        if not 1 <= num_splits <= MAX_SPLITS:
            raise ValueError(
                f"num_kv_splits must be in [1, {MAX_SPLITS}], got {num_splits}"
            )

    device = q.device
    num_items = num_tokens * num_splits
    num_flat = flat_capacity(
        kv_indices_prefix.numel(), kv_indices_extend.numel(), num_tokens
    )
    flat_indices = torch.empty(num_flat, dtype=torch.int32, device=device)
    work_info = torch.empty(num_items, 8, dtype=torch.int32, device=device)
    num_workers = min(num_cus, num_items)
    work_indptr = _work_indptr(num_items, num_workers, device_index)
    if num_splits > 1:
        partial_o = torch.empty(
            num_items, NUM_HEADS, HEAD_DIM, dtype=torch.float32, device=device
        )
        partial_lse = torch.empty(
            num_items, NUM_HEADS, dtype=torch.float32, device=device
        )
    else:
        partial_o = partial_lse = None
    stream = torch.cuda.current_stream(device)
    null_f32 = flyc.from_c_void_p(fx.Float32, 0)

    _run_compiled(
        launch_sparse_attn_prep,
        ptr_arg(kv_indices_prefix, fx.Int32),
        ptr_arg(kv_indptr_prefix, fx.Int32),
        ptr_arg(kv_indices_extend, fx.Int32),
        ptr_arg(kv_indptr_extend, fx.Int32),
        ptr_arg(flat_indices, fx.Int32),
        ptr_arg(work_info, fx.Int32),
        kv_indices_prefix.numel(),
        kv_indices_extend.numel(),
        num_flat,
        ukv_rows.size(0),
        kv_rows.size(0),
        num_tokens,
        num_splits,
        stream,
        specialization_key=num_splits,
    )
    lds_size = _lds_size(device_index)
    _run_compiled(
        launch_sparse_attn_bf16,
        null_f32 if partial_o is None else ptr_arg(partial_o, fx.Float32),
        null_f32 if partial_lse is None else ptr_arg(partial_lse, fx.Float32),
        ptr_arg(out, fx.BFloat16),
        ptr_arg(q, fx.BFloat16),
        ptr_arg(ukv_rows, fx.BFloat16),
        ptr_arg(kv_rows, fx.BFloat16),
        null_f32 if not has_sink else ptr_arg(attn_sink, fx.Float32),
        ptr_arg(flat_indices, fx.Int32),
        ptr_arg(work_indptr, fx.Int32),
        ptr_arg(work_info, fx.Int32),
        float(softmax_scale),
        ukv_rows.size(0),
        kv_rows.size(0),
        num_flat,
        num_workers,
        int(has_sink),
        lds_size,
        stream,
        specialization_key=(int(has_sink), lds_size),
    )
    if num_splits > 1:
        _run_compiled(
            launch_sparse_attn_reduce,
            ptr_arg(partial_o, fx.Float32),
            ptr_arg(partial_lse, fx.Float32),
            null_f32 if not has_sink else ptr_arg(attn_sink, fx.Float32),
            ptr_arg(out, fx.BFloat16),
            num_tokens,
            num_splits,
            int(has_sink),
            stream,
            specialization_key=(num_splits, int(has_sink)),
        )
    return out
