# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Correctness and performance comparison for MLA sparse prefill attention.

Three backends implement the same two-region sparse attention -- a paged
prefix source (``unified_kv``) plus a flat extend source (``kv``), joined by
one online softmax with a per-head sink. Every backend in a case runs on the
same KV/CSR fixture. Attention-only OPUS and Q/O-fused ASM use separate
references and explicitly different timing boundaries; do not compare a bare
OPUS attention time with the complete ASM Q/O pipeline as an E2E speedup.

Inputs model a DSA page table: each token draws ``topk`` prefix rows and its
last ``window`` extend rows (pytest: ``topk`` random rows of ``[0, i]``).

The ``prec`` axis picks both the input format and the backends that run:

* ``bf16``    -- single ``D=512`` Q/K/V/O tensor (``mla_sparse_prefill``): ``opus``,
  ``triton``.
* ``v4_fp8``  -- v4 split NoPE-fp8 / RoPE-bf16 inputs (``mla_sparse_prefill_v4``):
  ``opus``, ``asm``.
* ``v41_fp8`` -- MLA v4.1: 512 e4m3 rows with separate E8M0 scales
  (``mla_sparse_prefill_v41``): ``opus``.
* ``v41_fp4`` -- ``v41_fp8`` with an NVFP4 prefix source: 512 e2m1 and 32 e4m3
  scales: ``opus`` on gfx950, Q/O-fused ``asm`` on gfx1250 with ``H_Q == 64``. Its input is raw BF16 Q
  plus BF16 cos/sin and int64 positions; it returns FP8 O and E8M0 bytes.
  The generator's 288-byte rows are separated into contiguous data and scales
  outside the timed call for the fixed-stride gfx1250 code object.

``triton`` is the ``pa_prefill_sparse`` dispatcher, which on gfx1250 reaches a
gluon kernel that takes both KV sources natively. The v4 ``asm`` needs
``H_Q == 128``; the v4.1 ``asm`` needs ``H_Q == 64``. Both asm variants and
triton are gfx1250-only here and drop out of the sweep elsewhere.

Routine performance comparisons use ``--num_kv_splits auto`` so each backend
uses its host-selected split count. Explicit split sweeps remain available for
manual tuning and functional checks.

Example CLI usage::

    PYTHONPATH=. python3 op_tests/test_mla_sparse_prefill.py
    PYTHONPATH=. python3 op_tests/test_mla_sparse_prefill.py --topk 512 --window 128 0
    PYTHONPATH=. python3 op_tests/test_mla_sparse_prefill.py --backend opus \\
        -n 1024 --h_q 128 --prec v4_fp8 --no-verify
    PYTHONPATH=. python3 op_tests/test_mla_sparse_prefill.py --backend opus asm \\
        --prec v41_fp8 v41_fp4 --h_q 64 \\
        -n 8 16 32 48 64 96 192 384 768 1536 2048 3072 4096 6144 8192 16384 \\
        --total_pages 65536 1048576 --topk 512 1024 --window 128 \\
        --num_kv_splits auto
"""

from __future__ import annotations

import argparse
import itertools
import math
import os
import sys

import pandas as pd
import pytest
import torch

from aiter.benchmark_data_init import DATA_DISTS, fill, make_generator
from aiter.benchmark_reporting import print_json_table
from aiter.ops.mla_sparse_prefill import (
    mla_sparse_prefill,
    mla_sparse_prefill_v4,
    mla_sparse_prefill_v41,
)
from aiter.ops.mla_sparse_prefill_v41_asm import (
    _asm_sparse_prefill_v41,
    _auto_v41_asm_splits,
)
from aiter.test_common import (
    benchmark,
    checkAllclose,
    perftest,
)
from aiter.utility import dtypes
from aiter.utility.fp4_utils import f32_to_mxfp4, mxfp4_to_f32

try:
    from aiter.ops.triton.attention.pa_prefill_sparse import pa_prefill_sparse
except ImportError:  # its gluon kernels need Triton >= 3.6
    pa_prefill_sparse = None

# ---------------------------------------------------------------------------
# Skip helpers
# ---------------------------------------------------------------------------


def _skip(reason: str) -> bool:
    if "PYTEST_CURRENT_TEST" in os.environ:
        pytest.skip(reason)
    print(f"SKIP: {reason}")
    return True


def _get_gpu_arch() -> str | None:
    if not torch.cuda.is_available():
        return None
    try:
        props = torch.cuda.get_device_properties(0)
        if hasattr(props, "gcnArchName"):
            arch_name = props.gcnArchName
            return arch_name.split(":")[0] if ":" in arch_name else arch_name
    except (AttributeError, RuntimeError):
        pass
    return None


_SUPPORTED_ARCHS = ("gfx950", "gfx1250")


def _skip_if_unsupported(d: int) -> bool:
    if not torch.cuda.is_available():
        return _skip("CUDA/HIP device not available")
    arch = _get_gpu_arch()
    if arch not in _SUPPORTED_ARCHS:
        return _skip(
            f"opus MLA sparse prefill requires one of {_SUPPORTED_ARCHS}, found {arch}"
        )
    if d != 512:
        return _skip(f"Only D=512 is compiled, requested D={d}")
    return False


# ---------------------------------------------------------------------------
# PyTorch reference: per-token online-softmax + per-head sink.
# ---------------------------------------------------------------------------


def _ref_mla_sparse_prefill(
    q: torch.Tensor,  # [N, H, D]
    unified_kv: torch.Tensor,  # [total_pages, D]
    kv_indices_prefix: torch.Tensor,  # [nnz_prefix] int32
    kv_indptr_prefix: torch.Tensor,  # [N+1] int32
    kv: torch.Tensor,  # [total_tokens, D]
    kv_indices_extend: torch.Tensor,  # [nnz_extend] int32
    kv_indptr_extend: torch.Tensor,  # [N+1] int32
    attn_sink: torch.Tensor,  # [H] fp32
    softmax_scale: float,
) -> torch.Tensor:
    """Online softmax over ``concat(prefix, extend)``, sink in the denominator
    only. fp32 throughout to mirror the kernel's fp32 accumulator.
    """
    n, _h, _d = q.shape
    out = torch.zeros_like(q)

    q_f32 = q.to(torch.float32)
    ukv_f32 = unified_kv.to(torch.float32)
    kv_f32 = kv.to(torch.float32)
    sink_f32 = attn_sink.to(torch.float32)

    # int64 only because index_select requires Long; the kernel ABI is int32.
    p_indptr = kv_indptr_prefix.to(torch.int64).cpu().tolist()
    e_indptr = kv_indptr_extend.to(torch.int64).cpu().tolist()
    p_idx = kv_indices_prefix.to(torch.int64)
    e_idx = kv_indices_extend.to(torch.int64)

    for i in range(n):
        ps, pe = p_indptr[i], p_indptr[i + 1]
        es, ee = e_indptr[i], e_indptr[i + 1]
        rows = []
        if pe > ps:
            rows.append(ukv_f32.index_select(0, p_idx[ps:pe]))
        if ee > es:
            rows.append(kv_f32.index_select(0, e_idx[es:ee]))
        if not rows:
            continue
        kv_rows = torch.cat(rows, dim=0)
        scores = q_f32[i] @ kv_rows.t() * softmax_scale
        sink_col = sink_f32.unsqueeze(1)
        scores_with_sink = torch.cat([scores, sink_col], dim=1)
        max_score = scores_with_sink.amax(dim=1, keepdim=True)
        exp_scores = torch.exp(scores - max_score)
        exp_sink = torch.exp(sink_col - max_score)
        denom = exp_scores.sum(dim=1, keepdim=True) + exp_sink
        p = exp_scores / denom
        out[i] = (p @ kv_rows).to(q.dtype)

    return out


# ---------------------------------------------------------------------------
# FP8 DSA packing + reference. Each NoPE row of 512 fp8 slots holds
#   [ NoPE fp8 (448) | E8M0 block scales (14) | 0xFF pad (50) ]
# ---------------------------------------------------------------------------

_FP8_D_NOPE = 448
_FP8_D_NOPE_PADDED = 512
_FP8_D_ROPE = 64
_FP8_D_HEAD = _FP8_D_NOPE + _FP8_D_ROPE
_FP8_NBLK = _FP8_D_NOPE // 32
_FP8_BLK = 32
_FP8_MAX = 448.0


def _quantize_e8m0_blocks(
    real: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``[R, C]`` reals -> (e4m3 ``[R, C]``, uint8 E8M0 ``[R, C / 32]``, the
    dequantized fp32 ``[R, C]`` the kernel sees)."""
    r, c = real.shape
    blk = real.reshape(r, c // _FP8_BLK, _FP8_BLK).to(torch.float32)
    amax = blk.abs().amax(dim=-1)

    e_unbiased = torch.ceil(torch.log2(amax.clamp(min=1e-30) / _FP8_MAX)).to(
        torch.int32
    )
    e_unbiased = torch.where(amax == 0, torch.zeros_like(e_unbiased), e_unbiased)
    e_byte = (e_unbiased + 127).clamp(0, 255).to(torch.uint8)
    s = torch.exp2(e_unbiased.to(torch.float32)).unsqueeze(-1)

    q = (blk / s).to(torch.float8_e4m3fn)
    deq = (q.to(torch.float32) * s).reshape(r, c)
    return q.reshape(r, c), e_byte, deq


def _quantize_nope(real: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``[R, 448]`` reals into a ``[R, 512]`` fp8 row, returning it
    alongside the dequantized ``[R, 448]`` fp32 values the kernel sees.
    """
    r = real.shape[0]
    q, e_byte, deq = _quantize_e8m0_blocks(real)

    packed = torch.full(
        (r, _FP8_D_NOPE_PADDED), 0xFF, dtype=torch.uint8, device=real.device
    )
    packed[:, :_FP8_D_NOPE] = q.view(torch.uint8)
    packed[:, _FP8_D_NOPE : _FP8_D_NOPE + _FP8_NBLK] = e_byte
    return packed.view(torch.float8_e4m3fn), deq


def _ref_mla_sparse_prefill_fp8(
    q_fp32: torch.Tensor,  # [N, H, 512] fp32 (dequant NoPE + RoPE)
    ukv_fp32: torch.Tensor,  # [total_pages, 512] fp32
    kv_fp32: torch.Tensor,  # [total_tokens, 512] fp32
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Same math as the bf16 reference, over the already-dequantized rows the
    kernel consumes, so quantization error is excluded from the comparison.
    """
    n, h, _ = q_fp32.shape
    out = torch.zeros(n, h, _FP8_D_HEAD, dtype=torch.bfloat16, device=q_fp32.device)
    pp = kv_indptr_prefix.to(torch.int64).cpu().tolist()
    pe = kv_indptr_extend.to(torch.int64).cpu().tolist()
    pidx = kv_indices_prefix.to(torch.int64)
    eidx = kv_indices_extend.to(torch.int64)
    sink_f = attn_sink.to(torch.float32)

    for i in range(n):
        rows = []
        if pp[i + 1] > pp[i]:
            rows.append(ukv_fp32.index_select(0, pidx[pp[i] : pp[i + 1]]))
        if pe[i + 1] > pe[i]:
            rows.append(kv_fp32.index_select(0, eidx[pe[i] : pe[i + 1]]))
        if not rows:
            continue
        kv_rows = torch.cat(rows, dim=0)
        scores = q_fp32[i] @ kv_rows.t() * softmax_scale
        sink_col = sink_f.unsqueeze(1)
        m = torch.cat([scores, sink_col], dim=1).amax(dim=1, keepdim=True)
        e_s = torch.exp(scores - m)
        e_sink = torch.exp(sink_col - m)
        denom = e_s.sum(dim=1, keepdim=True) + e_sink
        out[i] = ((e_s / denom) @ kv_rows).to(torch.bfloat16)
    return out


# ---------------------------------------------------------------------------
# Page table
# ---------------------------------------------------------------------------

# f32 keys per sampling chunk; 1 << 25 keeps a chunk near 128 MiB.
_PAGE_TABLE_STAGE_ELEMS = 1 << 25


def _page_table_csr(
    n: int,
    pool_rows: int,
    topk: int,
    *,
    causal: bool,
    device: torch.device,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One CSR range: a per-token budget intersected with the token's window.

    ``topk <= 0`` and ``topk > pool_rows`` both mean the whole pool. ``causal``
    bounds token ``i`` to ``[0, i]``, which is the extend range's rule.
    """
    budget = pool_rows if topk <= 0 or topk > pool_rows else topk
    window = (
        torch.arange(1, n + 1, dtype=torch.int64, device=device).clamp_(max=pool_rows)
        if causal
        else torch.full((n,), pool_rows, dtype=torch.int64, device=device)
    )
    lens = window.clamp(max=budget)

    indptr = torch.zeros(n + 1, dtype=torch.int32, device=device)
    indptr[1:] = lens.cumsum(0).to(torch.int32)
    nnz = int(indptr[-1].item())
    indices = torch.empty(nnz, dtype=torch.int32, device=device)
    if nnz == 0:
        return indptr, indices

    gen = make_generator(seed, device=device)
    col = torch.arange(pool_rows, dtype=torch.int64, device=device)
    rows_per_chunk = max(1, _PAGE_TABLE_STAGE_ELEMS // pool_rows)

    for r0 in range(0, n, rows_per_chunk):
        r1 = min(r0 + rows_per_chunk, n)
        take = lens[r0:r1]
        # k smallest of a uniform draw == uniform subset; +inf drops the
        # out-of-window columns. Unsorted on purpose: sorting would hand the
        # gather a near-sequential read no page table provides.
        keys = torch.rand((r1 - r0, pool_rows), generator=gen, device=device)
        if causal:
            keys.masked_fill_(col.unsqueeze(0) >= window[r0:r1].unsqueeze(1), math.inf)
        k = int(take.max().item())
        picked = keys.topk(k, dim=1, largest=False).indices
        keep = col[:k].unsqueeze(0) < take.unsqueeze(1)
        # Masked selection flattens row-major, which is the CSR order.
        indices[int(indptr[r0]) : int(indptr[r1])] = picked[keep].to(torch.int32)

    return indptr, indices


def _window_csr(
    n: int, window: int, *, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token ``i``'s extend rows: its last ``min(i + 1, window)``."""
    lens = torch.arange(1, n + 1, dtype=torch.int64, device=device).clamp_(max=window)
    indptr = torch.zeros(n + 1, dtype=torch.int32, device=device)
    indptr[1:] = lens.cumsum(0).to(torch.int32)
    tok = torch.repeat_interleave(torch.arange(n, device=device), lens)
    pos = torch.arange(tok.numel(), device=device) - indptr[:-1].to(torch.int64)[tok]
    return indptr, (tok - lens[tok] + 1 + pos).to(torch.int32)


def _extend_csr(
    n: int,
    total_tokens: int,
    topk: int,
    window: int | None,
    *,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`_window_csr`, or a causal ``topk`` draw if ``window`` is None."""
    if window is None:
        return _page_table_csr(
            n, total_tokens, topk, causal=True, device=device, seed=seed
        )
    assert window == 0 or total_tokens >= n
    return _window_csr(n, window, device=device)


def _poison_unreferenced(
    pool_rows: int,
    indices: torch.Tensor,
    *,
    bf16: torch.Tensor | None = None,
    nope: torch.Tensor | None = None,
    rope: torch.Tensor | None = None,
) -> None:
    """NaN the pool rows the page table never names, so a gather that walks off
    its index list cannot come back with plausible numbers. fp8 NoPE goes to
    0xFF, NaN as both e4m3 and E8M0.
    """
    if pool_rows == 0:
        return
    seen = torch.zeros(pool_rows, dtype=torch.bool, device=indices.device)
    seen[indices.to(torch.int64)] = True
    dead = ~seen
    if not bool(dead.any()):
        return
    if bf16 is not None:
        bf16[dead] = math.nan
    if nope is not None:
        nope.view(torch.uint8)[dead] = 0xFF
    if rope is not None:
        rope[dead] = math.nan


# ---------------------------------------------------------------------------
# Input factory
# ---------------------------------------------------------------------------


def _make_inputs(
    n: int,
    h: int,
    d: int,
    total_pages: int,
    total_tokens: int,
    dtype: torch.dtype,
    *,
    topk: int = 1024,
    window: int | None = None,
    device: torch.device | str = "cuda",
    seed: int = 0,
    data_init: str = "norm",
) -> dict:
    device = torch.device(device)
    gen = make_generator(seed, device=device)

    q = (
        fill((n * h, d), data_init, gen, dtype=torch.float32, device=device)
        .view(n, h, d)
        .mul_(0.5)
    ).to(dtype)
    unified_kv = (
        fill((total_pages, d), data_init, gen, dtype=torch.float32, device=device) * 0.5
    ).to(dtype)
    kv = (
        fill((total_tokens, d), data_init, gen, dtype=torch.float32, device=device)
        * 0.5
    ).to(dtype)
    attn_sink = fill((h,), data_init, gen, dtype=torch.float32, device=device) * 0.25

    ip_p, ix_p = _page_table_csr(
        n, total_pages, topk, causal=False, device=device, seed=seed * 2 + 1
    )
    ip_e, ix_e = _extend_csr(
        n, total_tokens, topk, window, device=device, seed=seed * 2 + 2
    )

    _poison_unreferenced(total_pages, ix_p, bf16=unified_kv)
    _poison_unreferenced(total_tokens, ix_e, bf16=kv)

    return {
        "q": q,
        "unified_kv": unified_kv,
        "kv_indices_prefix": ix_p,
        "kv_indptr_prefix": ip_p,
        "kv": kv,
        "kv_indices_extend": ix_e,
        "kv_indptr_extend": ip_e,
        "attn_sink": attn_sink,
    }


def _make_inputs_fp8(
    n: int,
    h: int,
    total_pages: int,
    total_tokens: int,
    *,
    topk: int = 1024,
    window: int | None = None,
    device: torch.device | str = "cuda",
    seed: int = 0,
    data_init: str = "norm",
) -> dict:
    """Returns ``{"kernel": ..., "ref": ...}``: the split fp8/bf16 tensors the
    kernels take, and the dequantized fp32 rows the reference takes.
    """
    device = torch.device(device)
    gen = make_generator(seed, device=device)

    def _streams(rows: int):
        nope_fp8, deq = _quantize_nope(
            fill(
                (rows, _FP8_D_NOPE),
                data_init,
                gen,
                dtype=torch.float32,
                device=device,
            )
            * 0.5
        )
        rope = (
            fill(
                (rows, _FP8_D_ROPE),
                data_init,
                gen,
                dtype=torch.float32,
                device=device,
            )
            * 0.5
        )
        rope = rope.to(torch.bfloat16)
        row_fp32 = torch.cat([deq, rope.to(torch.float32)], dim=1)
        return nope_fp8, rope, row_fp32

    qn, qr, q_fp32 = _streams(n * h)
    qn = qn.reshape(n, h, _FP8_D_NOPE_PADDED)
    qr = qr.reshape(n, h, _FP8_D_ROPE)
    q_fp32 = q_fp32.reshape(n, h, _FP8_D_HEAD)
    ukn, ukr, ukv_fp32 = _streams(total_pages)
    kn, kr, kv_fp32 = _streams(total_tokens)

    attn_sink = fill((h,), data_init, gen, dtype=torch.float32, device=device) * 0.25

    ip_p, ix_p = _page_table_csr(
        n, total_pages, topk, causal=False, device=device, seed=seed * 2 + 1
    )
    ip_e, ix_e = _extend_csr(
        n, total_tokens, topk, window, device=device, seed=seed * 2 + 2
    )

    # The fp32 copies stay clean; the reference only reads rows that were named.
    _poison_unreferenced(total_pages, ix_p, nope=ukn, rope=ukr)
    _poison_unreferenced(total_tokens, ix_e, nope=kn, rope=kr)

    kernel = {
        "q_nope": qn,
        "q_rope": qr,
        "unified_kv_nope": ukn,
        "unified_kv_rope": ukr,
        "kv_indices_prefix": ix_p,
        "kv_indptr_prefix": ip_p,
        "kv_nope": kn,
        "kv_rope": kr,
        "kv_indices_extend": ix_e,
        "kv_indptr_extend": ip_e,
        "attn_sink": attn_sink,
    }
    ref = {
        "q_fp32": q_fp32,
        "ukv_fp32": ukv_fp32,
        "kv_fp32": kv_fp32,
        "kv_indices_prefix": ix_p,
        "kv_indptr_prefix": ip_p,
        "kv_indices_extend": ix_e,
        "kv_indptr_extend": ip_e,
        "attn_sink": attn_sink,
    }
    return {"kernel": kernel, "ref": ref}


_V41_D = 512
_V41_D_SCALE = _V41_D // _FP8_BLK
_NVFP4_BLK = 16


def _quantize_nvfp4_rows(real: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``[R, 512]`` reals -> (``[R, 288]`` uint8 NVFP4 rows, 256 e2m1 pairs then 32 e4m3
    scales, the dequantized fp32 ``[R, 512]``)."""
    r, nblk = real.shape[0], _V41_D // _NVFP4_BLK
    blk = real.reshape(r, nblk, _NVFP4_BLK).to(torch.float32)
    scale = (blk.abs().amax(dim=-1) / 6.0).clamp(2.0**-9, 448.0).to(torch.float8_e4m3fn)
    s = scale.to(torch.float32).unsqueeze(-1)
    q = f32_to_mxfp4((blk / s).reshape(r, _V41_D)).view(torch.uint8)
    deq = (mxfp4_to_f32(q).reshape(r, nblk, _NVFP4_BLK) * s).reshape(r, _V41_D)
    rows = torch.cat([q, scale.view(torch.uint8)], dim=-1)
    return rows, deq


def _make_inputs_v41(
    n: int,
    h: int,
    total_pages: int,
    total_tokens: int,
    *,
    topk: int = 1024,
    window: int | None = None,
    device: torch.device | str = "cuda",
    seed: int = 0,
    data_init: str = "norm",
    prefix_fp4: bool = False,
) -> dict:
    """:func:`_make_inputs_fp8` for v41: e4m3 rows with ``[rows, 16]`` E8M0 scales, or
    with ``prefix_fp4`` NVFP4 prefix rows as views of :func:`_quantize_nvfp4_rows`."""
    device = torch.device(device)
    gen = make_generator(seed, device=device)

    def _real(rows: int):
        return fill((rows, _V41_D), data_init, gen, dtype=torch.float32, device=device)

    def _stream(rows: int):
        return _quantize_e8m0_blocks(_real(rows) * 0.5)

    q, q_scale, q_fp32 = _stream(n * h)
    q = q.reshape(n, h, _V41_D)
    q_scale = q_scale.reshape(n, h, _V41_D_SCALE)
    q_fp32 = q_fp32.reshape(n, h, _V41_D)
    if prefix_fp4:
        rows, ukv_fp32 = _quantize_nvfp4_rows(_real(total_pages) * 0.5)
        ukv = rows[:, : _V41_D // 2].view(dtypes.fp4x2)
        ukv_scale = rows[:, _V41_D // 2 :].view(torch.float8_e4m3fn)
    else:
        ukv, ukv_scale, ukv_fp32 = _stream(total_pages)
    kv, kv_scale, kv_fp32 = _stream(total_tokens)

    attn_sink = fill((h,), data_init, gen, dtype=torch.float32, device=device) * 0.25

    ip_p, ix_p = _page_table_csr(
        n, total_pages, topk, causal=False, device=device, seed=seed * 2 + 1
    )
    ip_e, ix_e = _extend_csr(
        n, total_tokens, topk, window, device=device, seed=seed * 2 + 2
    )

    # 0xFF is NaN both as e4m3 and as E8M0; an NVFP4 row is NaN through its scales.
    _poison_unreferenced(total_pages, ix_p, nope=ukv)
    _poison_unreferenced(total_pages, ix_p, nope=ukv_scale)
    _poison_unreferenced(total_tokens, ix_e, nope=kv)
    _poison_unreferenced(total_tokens, ix_e, nope=kv_scale)

    kernel = {
        "q": q,
        "q_scale": q_scale,
        "unified_kv": ukv,
        "unified_kv_scale": ukv_scale,
        "kv_indices_prefix": ix_p,
        "kv_indptr_prefix": ip_p,
        "kv": kv,
        "kv_scale": kv_scale,
        "kv_indices_extend": ix_e,
        "kv_indptr_extend": ip_e,
        "attn_sink": attn_sink,
    }
    ref = {
        "q_fp32": q_fp32,
        "ukv_fp32": ukv_fp32,
        "kv_fp32": kv_fp32,
        "kv_indices_prefix": ix_p,
        "kv_indptr_prefix": ip_p,
        "kv_indices_extend": ix_e,
        "kv_indptr_extend": ip_e,
        "attn_sink": attn_sink,
    }
    return {"kernel": kernel, "ref": ref}


def _prepare_v41_qo_inputs(data, *, seed=0, data_init="norm"):
    """Shared KV/CSR fixture, but genuinely unquantized BF16 Q for Q/O ASM."""
    x = dict(data["kernel"])
    n, h, d = x.pop("q").shape
    x.pop("q_scale")
    device = x["kv"].device
    gen = make_generator(seed + 7919, device=device)
    x["q_nope"] = (
        fill((n, h, d), data_init, gen, dtype=torch.float32, device=device) * 0.5
    ).bfloat16()
    for name in ("unified_kv", "unified_kv_scale"):
        value = x[name]
        x[name] = value.view(torch.uint8).contiguous().view(value.dtype)
    angle = torch.arange(1031, device=device, dtype=torch.float32)[:, None] * torch.exp(
        -torch.arange(32, device=device, dtype=torch.float32)[None, :] / 8
    )
    x["cos"], x["sin"] = angle.cos().bfloat16(), angle.sin().bfloat16()
    x["positions"] = (
        torch.arange(n, device=device, dtype=torch.int64) * 37 + 17
    ) % 1031
    return x


def _qo_rotate(values, cos, sin, positions, inverse=False):
    result = values.float().clone()
    pairs = result[..., 448:].unflatten(-1, (32, 2))
    a, b = pairs[..., 0].clone(), pairs[..., 1].clone()
    c, s = cos[positions].float()[:, None, :], sin[positions].float()[:, None, :]
    if inverse:
        s = -s
    pairs[..., 0], pairs[..., 1] = a * c - b * s, a * s + b * c
    return result


def _qo_quantize(values):
    groups = values.float().unflatten(-1, (16, 32))
    amax = groups.abs().amax(-1).clamp_min(1e-10)
    # FP64 log2/ceil is deliberately independent of the ASM bit arithmetic.
    exponent = torch.ceil(torch.log2(amax.double() / 448)).to(torch.int32)
    quant = (
        (groups / torch.exp2(exponent.float())[..., None])
        .to(torch.float8_e4m3fn)
        .flatten(-2)
    )
    return quant, (exponent + 127).to(torch.uint8)


def _qo_dequantize(values, scales):
    return (
        values.float().unflatten(-1, (16, 32))
        * torch.exp2(scales.view(torch.uint8).float() - 127)[..., None]
    ).flatten(-2)


def _ref_mla_sparse_prefill_qo(inputs, decoded, softmax_scale):
    """Independent pre-inverse-RoPE FP32 attention for the direct-quant contract."""
    q = _qo_rotate(inputs["q_nope"], inputs["cos"], inputs["sin"], inputs["positions"])
    q = _qo_dequantize(*_qo_quantize(q))
    n, h, d = q.shape
    result = torch.zeros((n, h, d), device=q.device, dtype=torch.float32)
    pp = inputs["kv_indptr_prefix"].cpu().tolist()
    ep = inputs["kv_indptr_extend"].cpu().tolist()
    pi = inputs["kv_indices_prefix"].long()
    ei = inputs["kv_indices_extend"].long()
    sink = inputs["attn_sink"]
    if sink is None:
        sink = torch.full((h,), -math.inf, device=q.device, dtype=torch.float32)
    for i in range(n):
        kv = torch.cat(
            (
                decoded["ukv_fp32"][pi[pp[i] : pp[i + 1]]],
                decoded["kv_fp32"][ei[ep[i] : ep[i + 1]]],
            )
        )
        if not kv.shape[0]:
            continue
        scores = q[i] @ kv.T * softmax_scale
        probability = torch.softmax(torch.cat((scores, sink[:, None]), dim=-1), dim=-1)[
            :, :-1
        ]
        result[i] = probability @ kv
    return result


def _check_v41_qo_output(actual, attention, inputs):
    """Original FP32 attention bound propagated through inverse RoPE and FP8 rounding."""
    out, scale = actual
    assert out.shape == attention.shape and out.dtype == torch.float8_e4m3fn
    assert (
        tuple(scale.shape) == (*attention.shape[:-1], 16) and scale.dtype == torch.uint8
    )
    if not out.numel():
        return 0.0
    pos, cos, sin = inputs["positions"], inputs["cos"], inputs["sin"]
    reference = _qo_rotate(attention, cos, sin, pos, inverse=True)
    error = 0.01 + 0.01 * attention.abs()
    tail = error[..., 448:].unflatten(-1, (32, 2))
    a, b = tail[..., 0].clone(), tail[..., 1].clone()
    c, s = cos[pos].float().abs()[:, None, :], sin[pos].float().abs()[:, None, :]
    tail[..., 0], tail[..., 1] = a * c + b * s, a * s + b * c
    normalized = out.float().abs()
    ulp = torch.exp2(torch.floor(torch.log2(normalized.clamp_min(2**-6))) - 3)
    step = torch.exp2(scale.float() - 127).repeat_interleave(32, -1)
    bound = (
        error + 0.5 * ulp * step + 8 * torch.finfo(torch.float32).eps * reference.abs()
    )
    got = _qo_dequantize(out, scale)
    assert bool(torch.isfinite(got).all()), "nonfinite fused output"
    bad = float(((got - reference).abs() > bound).float().mean())
    assert bad <= 0.01, f"Q/O quantization-aware mismatch ratio {bad} exceeds .01"
    refgroups = reference.unflatten(-1, (16, 32)).abs()
    egroups = error.unflatten(-1, (16, 32))
    lo = (refgroups - egroups).clamp_min(0).amax(-1).clamp_min(1e-10)
    hi = (refgroups + egroups).amax(-1).clamp_min(1e-10)
    elo, ehi = (
        torch.ceil(torch.log2(lo.double() / 448)) + 127,
        torch.ceil(torch.log2(hi.double() / 448)) + 127,
    )
    assert bool(
        ((scale >= elo) & (scale <= ehi) & (scale < 255)).all()
    ), "invalid scale interval"
    zero = refgroups.amax(-1) == 0
    assert bool((scale[zero] == 85).all()), "zero-group E8M0 floor must be 85"
    assert bool((out.float().unflatten(-1, (16, 32))[zero] == 0).all())
    return bad


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

_BACKENDS = ("opus", "asm", "triton")

_PREC_BACKENDS = {
    "bf16": ("opus", "triton"),
    "v4_fp8": ("opus", "asm"),
    "v41_fp8": ("opus",),
    "v41_fp4": ("opus", "asm"),
}

# Baked into the asm code object; its Q address math needs gridDim.y == 1.
_ASM_HEADS = 128
# The fused V4.1 code object covers all 64 heads of one query per workgroup.
_ASM_V41_HEADS = 64

# Only gfx1250's pa_prefill_sparse reads a second KV source; the rest reject it.
_TRITON_ARCHS = ("gfx1250",) if pa_prefill_sparse is not None else ()

# Mismatch ratio allowed per backend; same as test_pa_decode_sparse.py.
_ERR_TOL = 0.01


# ---------------------------------------------------------------------------
# perftest-wrapped kernel call
# ---------------------------------------------------------------------------


@perftest()
def _profile_func(target_func, *, backend: str):
    return target_func()


# ---------------------------------------------------------------------------
# Tolerances
# ---------------------------------------------------------------------------


_PRECS = ("bf16", "v4_fp8", "v41_fp8", "v41_fp4")
_PREC_TO_DTYPE = {"bf16": torch.bfloat16}

_RTOL = 1e-2
_ATOL = 1e-2


# ---------------------------------------------------------------------------
# Single-case driver
# ---------------------------------------------------------------------------


@benchmark()
def run_mla_sparse_prefill(
    n: int,
    h: int,
    d: int,
    total_pages: int,
    total_tokens: int,
    prec: str,
    *,
    topk: int = 1024,
    window: int | None = None,
    backends: tuple = _BACKENDS,
    seed: int = 0,
    data_init: str = "norm",
    num_kv_splits: int | None = None,
    verify: bool = True,
    bench: bool = True,
) -> dict | None:
    assert prec in _PRECS, f"unknown prec {prec!r}"
    if _skip_if_unsupported(d=d):
        return None

    softmax_scale = 1.0 / math.sqrt(d)
    msg = (
        f"[N={n} H={h} D={d} total_pages={total_pages} total_tokens={total_tokens} "
        f"prec={prec} topk={topk} window={window} data_init={data_init} seed={seed} "
        f"num_kv_splits={num_kv_splits}]"
    )
    wanted = [b for b in _PREC_BACKENDS[prec] if b in backends]

    # Lambdas, not partials: @perftest() deep-copies args, cloning bound tensors.
    candidates: list = []

    if prec in ("v41_fp8", "v41_fp4"):
        data = _make_inputs_v41(
            n,
            h,
            total_pages,
            total_tokens,
            topk=topk,
            window=window,
            seed=seed,
            data_init=data_init,
            prefix_fp4=prec == "v41_fp4",
        )
        kernel_inputs = data["kernel"]
        ref_fn, ref_inputs = _ref_mla_sparse_prefill_fp8, data["ref"]
        if "opus" in wanted and (prec == "v41_fp8" or _get_gpu_arch() == "gfx950"):
            candidates.append(
                (
                    "opus",
                    lambda: mla_sparse_prefill_v41(
                        **kernel_inputs,
                        softmax_scale=softmax_scale,
                        num_kv_splits=num_kv_splits,
                        backend="opus",
                    ),
                )
            )
        if (
            prec == "v41_fp4"
            and "asm" in wanted
            and h == _ASM_V41_HEADS
            and _get_gpu_arch() == "gfx1250"
        ):
            # The shipped ASM now has a different Q/O boundary. OPUS still
            # uses its FP8-Q/BF16-O contract above on supported devices.
            asm_inputs = _prepare_v41_qo_inputs(data, seed=seed, data_init=data_init)
            kernel_inputs = asm_inputs
            ref_fn = _ref_mla_sparse_prefill_qo
            ref_inputs = {"inputs": asm_inputs, "decoded": data["ref"]}
            candidates.append(
                (
                    "asm",
                    lambda: _asm_sparse_prefill_v41(
                        **asm_inputs,
                        softmax_scale=softmax_scale,
                        num_kv_splits=num_kv_splits,
                    ),
                )
            )
    elif prec == "v4_fp8":
        data = _make_inputs_fp8(
            n,
            h,
            total_pages,
            total_tokens,
            topk=topk,
            window=window,
            seed=seed,
            data_init=data_init,
        )
        kernel_inputs = data["kernel"]
        ref_fn, ref_inputs = _ref_mla_sparse_prefill_fp8, data["ref"]
        if "opus" in wanted:
            candidates.append(
                (
                    "opus",
                    lambda: mla_sparse_prefill_v4(
                        **kernel_inputs,
                        softmax_scale=softmax_scale,
                        num_kv_splits=num_kv_splits,
                        backend="opus",
                    ),
                )
            )
        if "asm" in wanted and h == _ASM_HEADS and _get_gpu_arch() == "gfx1250":
            candidates.append(
                (
                    "asm",
                    lambda: mla_sparse_prefill_v4(
                        **kernel_inputs, softmax_scale=softmax_scale, backend="asm"
                    ),
                )
            )
    else:
        kernel_inputs = _make_inputs(
            n,
            h,
            d,
            total_pages,
            total_tokens,
            _PREC_TO_DTYPE[prec],
            topk=topk,
            window=window,
            seed=seed,
            data_init=data_init,
        )
        ref_fn, ref_inputs = _ref_mla_sparse_prefill, kernel_inputs
        if "opus" in wanted:
            candidates.append(
                (
                    "opus",
                    lambda: mla_sparse_prefill(
                        **kernel_inputs,
                        softmax_scale=softmax_scale,
                        num_kv_splits=num_kv_splits,
                        backend="opus",
                    ),
                )
            )
        if "triton" in wanted and _get_gpu_arch() in _TRITON_ARCHS:
            # These CSRs never hold -1; the wrapper's default guess costs ~1.5x.
            candidates.append(
                (
                    "triton",
                    lambda: pa_prefill_sparse(
                        **kernel_inputs,
                        softmax_scale=softmax_scale,
                        has_invalid=False,
                    ),
                )
            )

    if not candidates:
        return None

    total_nnz = int(kernel_inputs["kv_indices_prefix"].numel()) + int(
        kernel_inputs["kv_indices_extend"].numel()
    )
    row: dict = {}

    ref = ref_fn(**ref_inputs, softmax_scale=softmax_scale) if verify else None

    for name, invoke in candidates:
        if verify:
            if name == "asm" and prec == "v41_fp4":
                err = _check_v41_qo_output(invoke(), ref, kernel_inputs)
            else:
                err = checkAllclose(
                    invoke(),
                    ref,
                    rtol=_RTOL,
                    atol=_ATOL,
                    tol_err_ratio=_ERR_TOL,
                    msg=f"{name}: {msg}",
                )
            # float() so a skipped backend's NaN holes don't split the dtype.
            row[f"{name} err"] = float(err)
            # checkAllclose only raises on catastrophic mismatches, not on this.
            assert err <= _ERR_TOL, (
                f"{name}: {msg} mismatch ratio {err:.3%} exceeds "
                f"{_ERR_TOL:.1%} at rtol={_RTOL} atol={_ATOL}"
            )

        if bench:
            _, lat_us = _profile_func(invoke, backend=name)
            flops = 4.0 * h * total_nnz * d
            tflops = flops / max(lat_us * 1e-6, 1e-12) / 1e12
            row[f"{name} us"] = round(float(lat_us), 2)
            row[f"{name} TFLOPS"] = round(float(tflops), 2)
            if name == "asm":
                # Logical Q/KV/output traffic for each contract; KV is shared by
                # K/V and all heads. Count each CSR entry without adjusting
                # for cache reuse or adding internal partial-workspace traffic.
                if prec == "v41_fp4":
                    prefix_nnz = kernel_inputs["kv_indices_prefix"].numel()
                    extend_nnz = kernel_inputs["kv_indices_extend"].numel()
                    nbytes = (
                        n * h * d * 2  # raw BF16 Q
                        + extend_nnz * (_V41_D + _V41_D_SCALE)
                        + prefix_nnz * (_V41_D // 2 + _V41_D // _NVFP4_BLK)
                        + n * h * (_V41_D + _V41_D_SCALE)  # FP8 O + E8M0
                        + n * (128 + 8)  # two BF16 coefficient rows + int64 position
                    )
                    row["asm boundary"] = "BF16 Q -> FP8 O/E8M0"
                    row["asm split"] = (
                        _auto_v41_asm_splits(
                            n,
                            total_nnz,
                            prefix_nnz=prefix_nnz,
                            prefix_rows=kernel_inputs["unified_kv"].shape[0],
                        )
                        if num_kv_splits is None
                        else num_kv_splits
                    )
                else:
                    # V4 packs its NoPE scales/padding into the 512-byte row.
                    bytes_per_row = _FP8_D_NOPE_PADDED + _FP8_D_ROPE * 2
                    nbytes = (n * h + total_nnz) * bytes_per_row + n * h * d * 2
                tbps = nbytes / max(lat_us * 1e-6, 1e-12) / 1e12
                row["asm TB/s"] = round(float(tbps), 2)

    return row


# ---------------------------------------------------------------------------
# pytest parametrised correctness sweep (CI).
# ---------------------------------------------------------------------------


_PYTEST_PRECS = ["bf16", "v4_fp8", "v41_fp8", "v41_fp4"]

# topk rides in the case instead of being its own axis: crossed with the shapes,
# most combinations would collapse onto the same whole-pool budget.
_PYTEST_CASES = [
    # (N, H, total_pages, total_tokens, topk)
    (32, 8, 256, 64, 160),
    (64, 16, 256, 256, 100),
    (128, 24, 512, 128, 64),
    (256, 32, 1024, 256, 192),
    (64, 64, 1024, 1024, 1024),
    (192, 96, 1024, 192, 256),
    (256, 128, 2048, 2048, 512),
    (64, 32, 0, 0, 128),  # empty pools -> sink-only
]


@pytest.mark.parametrize("prec", _PYTEST_PRECS)
@pytest.mark.parametrize(
    "n,h,total_pages,total_tokens,topk",
    _PYTEST_CASES,
    ids=lambda v: "x".join(map(str, v)) if isinstance(v, tuple) else str(v),
)
def test_mla_sparse_prefill(prec, n, h, total_pages, total_tokens, topk):
    run_mla_sparse_prefill(
        n=n,
        h=h,
        d=512,
        total_pages=total_pages,
        total_tokens=total_tokens,
        prec=prec,
        topk=topk,
        seed=(hash((n, h, total_pages, total_tokens, prec, topk)) & 0xFFFF),
        verify=True,
        bench=False,
    )


@pytest.mark.parametrize(
    "tokens,heads,width",
    [(4, 8, 128), (8, 64, 512), (9, 64, 256), (32, 64, 512),
     (33, 64, 256), (64, 64, 512), (65, 64, 512), (65, 128, 512), (129, 64, 512)],
)
@pytest.mark.parametrize("prefix_length", [0, 3, 128, 512, 2048])
def test_flydsl_sparse_in_place(monkeypatch, tokens, heads, width, prefix_length):
    """Check empty, padded, and mixed CSR rows against the unpadded reference."""
    if _get_gpu_arch() != "gfx1250":
        pytest.skip("wave32 FlyDSL sparse attention requires gfx1250")
    monkeypatch.setenv("AITER_FLYDSL_SPARSE_MLA", "1")

    def reject_fallback(*args, **kwargs):
        pytest.fail("FlyDSL sparse attention unexpectedly fell back to OPUS")

    monkeypatch.setattr(
        "aiter.ops.mla_sparse_prefill._opus_sparse_prefill", reject_fallback
    )
    generator = torch.Generator(device="cuda").manual_seed(20)

    def random_rows(*shape):
        return torch.randn(
            *shape, device="cuda", dtype=torch.bfloat16, generator=generator
        )

    def indices(values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    query = random_rows(tokens, heads, width)
    prefix = random_rows(prefix_length + 1, width)
    extend = random_rows(129, width)
    prefix[0].fill_(math.nan)
    extend[0].fill_(math.nan)
    prefix_ids = indices(list(range(1, prefix_length + 1)))
    prefix_ptr = indices([0, 0] + [prefix_length] * (tokens - 1))
    if heads == 128 or prefix_length == 512:
        prefix_ids = prefix_ids.repeat(tokens - 2)
        prefix_ptr = indices([0, 0, 1, *range(1, tokens - 1)]) * prefix_length
    sink = torch.randn(heads, device="cuda", generator=generator)
    scale = width**-0.5
    expected = _ref_mla_sparse_prefill(
        query,
        prefix,
        prefix_ids,
        prefix_ptr,
        extend,
        indices(list(range(1, 129))),
        indices([0, 0, 7, 7] + [128] * (tokens - 3)),
        sink,
        scale,
    )
    padded = indices([*range(1, 8), -1, *range(8, 129)])
    result = mla_sparse_prefill(
        query,
        prefix,
        prefix_ids,
        prefix_ptr,
        extend,
        padded,
        indices([0, 0, 7, 8] + [129] * (tokens - 3)),
        sink,
        scale,
        out=query,
    )
    assert result.data_ptr() == query.data_ptr()
    torch.testing.assert_close(query, expected, atol=_ATOL, rtol=_RTOL)


@pytest.mark.parametrize(
    "tokens,extend_count,expected_splits",
    [(9, 0, 8), (9, 1, 9), (29, 1, 9), (30, 1, 7), (32, 1, 7), (33, 1, 5)],
)
def test_flydsl_sparse_split_log_scale(monkeypatch, tokens, extend_count, expected_splits):
    """Exercise unequal partition peaks, a second tile and a competing sink."""
    if _get_gpu_arch() != "gfx1250":
        pytest.skip("wave32 FlyDSL sparse attention requires gfx1250")
    from aiter.ops.flydsl.kernels import sparse_mla_tile

    monkeypatch.setenv("AITER_FLYDSL_SPARSE_MLA", "1")
    build = sparse_mla_tile.build_tiled_sparse_mla
    selected = []

    def record_build(device, width, heads, waves, splits):
        selected.append(splits)
        return build(device, width, heads, waves, splits)

    monkeypatch.setattr(sparse_mla_tile, "build_tiled_sparse_mla", record_build)
    heads, width = 64, 512
    query = torch.zeros(tokens, heads, width, device="cuda", dtype=torch.bfloat16)
    query[:, :, 0] = 2
    prefix = query.new_zeros((257, width))
    prefix[:256, 0] = torch.arange(-4, 4, device="cuda").repeat_interleave(32)
    prefix[256, 0] = 5
    prefix[224:256, 1] = 1
    prefix[256, 2] = 1
    extend = query.new_zeros((1, width))
    extend[0, 0] = 6
    extend[0, 3] = 1
    pointers = torch.arange(tokens + 1, device="cuda", dtype=torch.int32)
    sink = torch.linspace(-12, 12, heads, device="cuda")
    args = (
        query, prefix, pointers.new_tensor(range(257)).repeat(tokens), pointers * 257,
        extend, pointers.new_zeros(tokens * extend_count), pointers * extend_count,
        sink, 0.5,
    )
    expected = _ref_mla_sparse_prefill(*args)
    actual = mla_sparse_prefill(*args, out=query)
    assert selected == [expected_splits]
    torch.testing.assert_close(actual, expected, atol=_ATOL, rtol=_RTOL)


# Cover the unsplit cases not exercised by the common BF16/FP8 matrix.
@pytest.mark.parametrize(
    "total_pages,total_tokens,topk",
    [
        pytest.param(0, 129, 65, id="extend-only"),
        pytest.param(129, 0, 65, id="prefix-only"),
    ],
)
def test_opus_csr_boundaries(total_pages, total_tokens, topk):
    _check_opus_csr_case(65, 24, total_pages, total_tokens, topk, torch.bfloat16, 1)


def _check_opus_csr_case(
    n, h, total_pages, total_tokens, topk, dtype, num_kv_splits, has_sink=True
):
    if _get_gpu_arch() != "gfx950":
        pytest.skip("the source-compiled OPUS paths require gfx950")
    inputs = _make_inputs(
        n=n,
        h=h,
        d=512,
        total_pages=total_pages,
        total_tokens=total_tokens,
        dtype=dtype,
        topk=topk,
        seed=42,
    )
    softmax_scale = 1.0 / math.sqrt(512)
    if not has_sink:
        # An explicit -inf sink contributes zero to the unchanged FP32 reference.
        inputs["attn_sink"].fill_(-math.inf)
    expected = _ref_mla_sparse_prefill(**inputs, softmax_scale=softmax_scale)
    if not has_sink:
        inputs["attn_sink"] = None
    actual = mla_sparse_prefill(
        **inputs,
        softmax_scale=softmax_scale,
        num_kv_splits=num_kv_splits,
        backend="opus",
    )
    err = checkAllclose(
        actual, expected, rtol=_RTOL, atol=_ATOL, tol_err_ratio=_ERR_TOL
    )
    assert err <= _ERR_TOL
    assert torch.isfinite(actual).all()


def test_opus_csr_without_sink():
    _check_opus_csr_case(65, 24, 129, 129, 65, torch.bfloat16, 1, has_sink=False)


@pytest.mark.parametrize("has_sink", [False, True], ids=["no-sink", "lower-sink"])
def test_opus_csr_negative_logits(has_sink):
    if _get_gpu_arch() != "gfx950":
        pytest.skip("the source-compiled OPUS paths require gfx950")
    inputs = _make_inputs(
        n=1,
        h=16,
        d=512,
        total_pages=1,
        total_tokens=0,
        dtype=torch.bfloat16,
        topk=1,
        seed=42,
    )
    inputs["q"].zero_()
    inputs["q"][..., 0] = 2.0**60
    # Make a zero-output defect visible in every element under the native oracle.
    inputs["unified_kv"].fill_(-(2.0**60))
    inputs["attn_sink"].fill_(-(2.0**125) if has_sink else -math.inf)
    scale = 1.0 / math.sqrt(512)
    expected = _ref_mla_sparse_prefill(**inputs, softmax_scale=scale)
    if not has_sink:
        inputs["attn_sink"] = None
    actual = mla_sparse_prefill(
        **inputs, softmax_scale=scale, num_kv_splits=1, backend="opus"
    )
    assert torch.isfinite(actual).all()
    err = checkAllclose(
        actual, expected, rtol=_RTOL, atol=_ATOL, tol_err_ratio=_ERR_TOL
    )
    assert err <= _ERR_TOL


def test_opus_csr_one_key_scale_one():
    if _get_gpu_arch() != "gfx950":
        pytest.skip("the source-compiled OPUS paths require gfx950")
    inputs = _make_inputs(
        n=1,
        h=24,
        d=512,
        total_pages=1,
        total_tokens=0,
        dtype=torch.bfloat16,
        topk=1,
        seed=42,
    )
    inputs["attn_sink"].fill_(-math.inf)
    expected = _ref_mla_sparse_prefill(**inputs, softmax_scale=1.0)
    inputs["attn_sink"] = None
    actual = mla_sparse_prefill(
        **inputs, softmax_scale=1.0, num_kv_splits=1, backend="opus"
    )
    assert torch.isfinite(actual).all()
    err = checkAllclose(
        actual, expected, rtol=_RTOL, atol=_ATOL, tol_err_ratio=_ERR_TOL
    )
    assert err <= _ERR_TOL


# ---------------------------------------------------------------------------
# CLI (mirrors test_batch_prefill.py style).
# ---------------------------------------------------------------------------


parser = argparse.ArgumentParser(
    formatter_class=argparse.RawTextHelpFormatter,
    description=(
        "opus / asm / triton MLA sparse prefill correctness + benchmark driver.\n"
        "All list arguments are swept via itertools.product."
    ),
)
parser.add_argument(
    "-n",
    "--n_tokens",
    type=int,
    nargs="*",
    default=[1024, 4096, 16384],
    help="number of query tokens N (default: [1024, 4096, 16384])",
)
parser.add_argument(
    "--h_q",
    type=int,
    nargs="*",
    default=[16, 32, 64, 128],
    help=(
        "number of query heads H_Q (default: [16, 32, 64, 128]).\n"
        f"v4 asm needs H_Q={_ASM_HEADS}; v41_fp4 asm needs H_Q={_ASM_V41_HEADS}."
    ),
)
parser.add_argument(
    "-d",
    "--head_dim",
    type=int,
    default=512,
    help="head dim D, kernel currently only compiled for 512 (default: 512)",
)
parser.add_argument(
    "--topk",
    type=int,
    nargs="*",
    default=[512, 1024],
    help="prefix rows per token (default: [512, 1024]); 0 takes the whole pool",
)
parser.add_argument(
    "--total_pages",
    type=int,
    nargs="*",
    default=[65536, 1048576],
    help="rows in unified_kv (default: [65536, 1048576]); 0 leaves it empty",
)
parser.add_argument(
    "--window",
    type=int,
    nargs="*",
    default=[128],
    help="extend rows per token, its last W (default: [128]); 0 leaves it empty",
)
parser.add_argument(
    "--prec",
    type=str,
    nargs="*",
    default=list(_PRECS),
    choices=list(_PRECS),
    help=(
        "precision(s) to sweep (default: [bf16, v4_fp8, v41_fp8, v41_fp4]).\n"
        "  bf16   : single-tensor Q/K/V/O kernel           -> opus, triton\n"
        "  v4_fp8 : split NoPE-fp8 / RoPE-bf16 kernel      -> opus, asm\n"
        "  v41_fp8: e4m3 rows + E8M0 scales (MLA v4.1)     -> opus\n"
        "  v41_fp4: v41_fp8 with an NVFP4 prefix source    -> "
        "opus (gfx950), asm (gfx1250 H64)"
    ),
)
parser.add_argument(
    "--backend",
    type=str,
    nargs="*",
    default=list(_BACKENDS),
    choices=list(_BACKENDS),
    help="backend(s) to run, intersected with the precision and arch (all)",
)
parser.add_argument(
    "--no-verify",
    action="store_true",
    help="skip the PyTorch correctness check (benchmark-only mode)",
)
parser.add_argument(
    "--no-bench",
    action="store_true",
    help="skip the per-call latency benchmark",
)
parser.add_argument(
    "--seed",
    type=int,
    default=0,
    help="RNG seed for input + CSR generation",
)
parser.add_argument(
    "--data-init",
    nargs="+",
    choices=list(DATA_DISTS),
    default=["norm"],
    help="DATA initialization distribution(s) for Q, KV and attention sink",
)
parser.add_argument(
    "--num_kv_splits",
    type=lambda s: None if s == "auto" else int(s),
    nargs="+",
    default=[None],
    help=(
        "split-K counts: opus auto or 1..32; v41_fp4 asm shape-based auto or 1..16 "
        "(default: auto). v4 asm has no split-K."
    ),
)


if __name__ == "__main__":
    args = parser.parse_args()

    rows = []
    # product varies its last argument fastest -> this is also the row order.
    for prec, topk, window, h, n, total_pages, data_init, splits in itertools.product(
        args.prec,
        args.topk,
        args.window,
        args.h_q,
        args.n_tokens,
        args.total_pages,
        args.data_init,
        args.num_kv_splits,
    ):
        row = run_mla_sparse_prefill(
            n=n,
            h=h,
            d=args.head_dim,
            total_pages=total_pages,
            total_tokens=n,
            prec=prec,
            topk=topk,
            window=window,
            backends=tuple(args.backend),
            seed=args.seed,
            data_init=data_init,
            num_kv_splits=splits,
            verify=not args.no_verify,
            bench=not args.no_bench,
        )
        if row:
            rows.append(row)

    if rows:
        df = pd.DataFrame(rows)
        drop_cols = [
            c
            for c in ("verify", "bench", "seed", "backends", "total_tokens")
            if c in df.columns
        ]
        if drop_cols:
            df = df.drop(columns=drop_cols)
        # Column order otherwise follows whichever row first ran a backend.
        lead = [
            c
            for c in ("prec", "topk", "window", "data_init", "h", "n", "num_kv_splits")
            if c in df.columns
        ]
        rest = [c for c in df.columns if c not in lead]
        metrics = [c for b in _BACKENDS for c in rest if c.startswith(f"{b} ")]
        df = df[lead + [c for c in rest if c not in metrics] + metrics]
        print_json_table("mla_sparse_prefill summary", df)
        sys.exit(0)
    sys.exit(0)
