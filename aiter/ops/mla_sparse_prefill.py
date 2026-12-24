# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MLA sparse prefill (DeepSeek DSA): one softmax per query token over its rows of a
paged prefix source (``unified_kv``) and of a flat extend source (``kv``), with a
per-head sink in the denominator only.

One public entry per KV layout: the name carries the layout (the model version that
introduced it) and the tensors' dtypes carry the precision, so a new precision of a
layout is a new dtype case, not a new entry.

* :func:`mla_sparse_prefill`     -- unscaled rows (bf16): opus.
* :func:`mla_sparse_prefill_v4`  -- v4: NoPE with its E8M0 scales in the row, plus bf16
  RoPE (NoPE fp8): asm on gfx1250 with H == 128 (opus if it declines), else opus.
* :func:`mla_sparse_prefill_v41` -- v4.1: rows with separate ``[*, 16]`` E8M0 scales
  (q, kv fp8), the prefix source fp8 or NVFP4 with ``[*, 32]`` e4m3 scales: opus on gfx950,
  and with an fp8 prefix on gfx1250. H64 NVFP4 ASM on gfx1250 now uses
  :func:`_asm_sparse_prefill_v41`, with raw BF16 Q and quantized Q/O output.

``backend`` forces one backend. A configuration no backend serves raises RuntimeError;
a bad argument raises ValueError.
"""

import functools
import math
import os
import struct
from contextlib import nullcontext
from numbers import Real
from typing import NamedTuple

import torch

from .. import logger
from .. import plugin as _plugin
from ..jit.core import compile_ops
from ..jit.utils.asm_guard import is_gfx1250_asm_supported, require_gfx1250_asm
from ..jit.utils.build_targets import is_gfx1250_family
from ..jit.utils.chip_info import get_cu_num, get_gfx_runtime
from ..jit.utils.torch_guard import torch_compile_guard
from ..plugin import route as _route
from ..utility import dtypes
from .mla_sparse_prefill_v41_asm import _asm_sparse_prefill_v41
from .opus.mla import (
    opus_mla_v4_prefill_a8w8_gfx950_fwd,
    opus_mla_v4_prefill_a8w8_gfx1250_fwd,
    opus_mla_v4_prefill_a16w16_gfx950_fwd,
    opus_mla_v4_prefill_a16w16_gfx1250_fwd,
    opus_mla_v41_prefill_a8w4_gfx950_fwd,
    opus_mla_v41_prefill_a8w8_gfx950_fwd,
    opus_mla_v41_prefill_a8w8_gfx1250_fwd,
)

MD_NAME = "module_mla_sparse_prefill_asm"

# Baked into the asm code object.
_ASM_HEADS = 128


def _check_backend(op: str, backend: str | None, backends: tuple) -> None:
    if backend is not None and backend not in backends:
        raise ValueError(
            f"{op}: backend must be one of {backends} or None, got {backend!r}"
        )


def _out_bf16(t: int, h: int, device, out: torch.Tensor | None) -> torch.Tensor:
    if out is None:
        return torch.empty((t, h, 512), dtype=torch.bfloat16, device=device)
    if out.shape != (t, h, 512) or out.dtype != torch.bfloat16:
        raise RuntimeError(
            f"out shape/dtype mismatch: got shape={tuple(out.shape)} dtype={out.dtype}, "
            f"expected shape={(t, h, 512)} dtype={torch.bfloat16}"
        )
    return out


# ---------------------------------------------------------------------------
# asm (gfx1250)
# ---------------------------------------------------------------------------


# NOTE: ctypes binds positionally off this signature -- the argument order here
# must match `mla_sparse_prefill_fp8_asm_fwd` in
# csrc/py_itfs_cu/asm_mla_sparse_prefill.cu one for one. A silent reorder here
# is a silent wrong-pointer launch, not a compile error.
@compile_ops(MD_NAME, fc_name="mla_sparse_prefill_fp8_asm_fwd", ffi_type="ctypes")
def mla_sparse_prefill_fp8_asm_fwd(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    unified_kv_nope: torch.Tensor,
    unified_kv_rope: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv_nope: torch.Tensor,
    kv_rope: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor,
    out: torch.Tensor,
    softmax_scale: float,
) -> None: ...


def _asm_sparse_prefill_v4(
    q_nope,
    q_rope,
    unified_kv_nope,
    unified_kv_rope,
    kv_indices_prefix,
    kv_indptr_prefix,
    kv_nope,
    kv_rope,
    kv_indices_extend,
    kv_indptr_extend,
    attn_sink,
    softmax_scale,
    out,
):
    gfx = get_gfx_runtime()
    if gfx != "gfx1250":
        raise RuntimeError(f"mla_sparse_prefill_fp8_asm requires gfx1250, got {gfx}")
    require_gfx1250_asm("mla_sparse_prefill_fp8_asm")
    if attn_sink is None:
        raise RuntimeError("mla_sparse_prefill_fp8_asm requires attn_sink")

    if q_nope.dtype != unified_kv_nope.dtype or q_nope.dtype != kv_nope.dtype:
        raise RuntimeError(
            f"NoPE dtype mismatch: q_nope={q_nope.dtype}, "
            f"unified_kv_nope={unified_kv_nope.dtype}, kv_nope={kv_nope.dtype}"
        )
    if q_rope.dtype != torch.bfloat16:
        raise RuntimeError(f"q_rope must be bf16, got {q_rope.dtype}")

    t, h = q_nope.shape[0], q_nope.shape[1]
    if h != _ASM_HEADS:
        # Hard constraint, not a dispatch miss.
        raise RuntimeError(f"mla_sparse_prefill_fp8_asm requires H == 128, got {h}")
    out = _out_bf16(t, h, q_nope.device, out)

    mla_sparse_prefill_fp8_asm_fwd(
        q_nope,
        q_rope,
        unified_kv_nope,
        unified_kv_rope,
        kv_indices_prefix,
        kv_indptr_prefix,
        kv_nope,
        kv_rope,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        out,
        float(softmax_scale),
    )
    return out


def _mla_sparse_prefill_fp8_asm_fake(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    unified_kv_nope: torch.Tensor,
    unified_kv_rope: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv_nope: torch.Tensor,
    kv_rope: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor,
    softmax_scale: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is not None:
        return out
    t, h, _ = q_nope.shape
    return torch.empty((t, h, 512), dtype=torch.bfloat16, device=q_nope.device)


@torch_compile_guard(mutates_args=["out"], gen_fake=_mla_sparse_prefill_fp8_asm_fake)
def mla_sparse_prefill_fp8_asm(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    unified_kv_nope: torch.Tensor,
    unified_kv_rope: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv_nope: torch.Tensor,
    kv_rope: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor,
    softmax_scale: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sparse prefill attention with split fp8 NoPE and bf16 RoPE inputs (asm).

    Signature-compatible with :func:`mla_sparse_prefill_v4` and
    :func:`aiter.ops.pa_sparse_prefill_opus.pa_sparse_prefill_fp8_opus`.

    Args:
      q_nope:            ``[T, H, 512]`` fp8 query without positional encoding.
      q_rope:            ``[T, H, 64]`` bf16 query RoPE encoding part.
      unified_kv_nope:   ``[total_pages, 512]`` fp8 prefix KV NoPE source.
      unified_kv_rope:   ``[total_pages, 64]`` bf16 prefix KV RoPE source.
      kv_indices_prefix: ``[total_prefix]`` int32 row indices into the prefix
        sources, concatenated per token.
      kv_indptr_prefix:  ``[T+1]`` int32 CSR row pointers.
      kv_nope:           ``[total_tokens, 512]`` fp8 extend KV NoPE source.
      kv_rope:           ``[total_tokens, 64]`` bf16 extend KV RoPE source.
      kv_indices_extend: ``[total_extend]`` int32 row indices into the extend
        sources, concatenated per token.
      kv_indptr_extend:  ``[T+1]`` int32 CSR row pointers.
      attn_sink:         ``[H]`` fp32 per-head softmax-denom bias.
      softmax_scale:     float scalar applied to the combined QK^T scores.
      out:               Optional ``[T, H, 512]`` bf16 output buffer; allocated
        if ``None``.

    Returns:
      ``out`` (``[T, H, 512]`` bf16).
    """
    return _asm_sparse_prefill_v4(
        q_nope,
        q_rope,
        unified_kv_nope,
        unified_kv_rope,
        kv_indices_prefix,
        kv_indptr_prefix,
        kv_nope,
        kv_rope,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        softmax_scale,
        out,
    )


# ---------------------------------------------------------------------------
# opus
# ---------------------------------------------------------------------------


def _opus_fwd(gfx: str, op_gfx950, op_gfx1250):
    """gfx950 compiles the kernel from source; gfx1250 loads a prebuilt code object,
    as its kernel needs a scheduler that release toolchains do not ship."""
    if gfx == "gfx1250":
        return op_gfx1250
    if gfx == "gfx950":
        return op_gfx950
    raise RuntimeError(
        f"opus MLA sparse prefill supports gfx950 and gfx1250, got {gfx}"
    )


# Auto split cost in keys: one workgroup's walk (a token's keys over S splits, in whole KV tiles),
# plus c0 + c1 * N * H * S to fold when split.
class _SplitFit(NamedTuple):
    heads_per_wg: int
    kv_tile: int
    wgs_per_cu: int  # workgroups per CU a split may fill
    counts: tuple  # the split counts auto picks from
    c0: float
    c1: float
    packed: float = 1.0  # walk factor past one workgroup per CU


# The reduce gives each split a lane of one wave, so a wave32 arch caps the count.
_MAX_KV_SPLITS = 32
_ANY_COUNT = tuple(range(2, _MAX_KV_SPLITS + 1))
# Split counts a gfx1250 v4.1 cluster folds in-kernel.
_CLUSTER_COUNT = (2, 4, 8, 16)
# Split counts the gfx1250 v4 16mx1 and fp8 32mx1 fits were measured on.
_FIT_COUNT = (2, 3, 4, 6, 8, 12, 16)

# (arch, kernel) -> fit over H 16-128, topk 128-1024 with a 128-row extend window and N 4-512.
_KV_SPLIT_FIT = {
    ("gfx950", "v4_a16w16_16mx1_16nx4"): _SplitFit(
        16, 64, 2, _ANY_COUNT, 130, 0.030, 1.5
    ),
    ("gfx950", "v4_a16w16_32mx4_32nx1"): _SplitFit(128, 32, 1, _ANY_COUNT, 170, 0.018),
    ("gfx950", "v4_a8w8_16mx1_16nx4"): _SplitFit(16, 64, 2, _ANY_COUNT, 30, 0.030, 1.1),
    ("gfx950", "v4_a8w8_32mx4_32nx1"): _SplitFit(128, 32, 1, _ANY_COUNT, 180, 0.014),
    ("gfx950", "v41_a8w8_16mx1_16nx4"): _SplitFit(
        16, 64, 2, _ANY_COUNT, 120, 0.044, 1.3
    ),
    ("gfx950", "v41_a8w8_16mx4_64nx1"): _SplitFit(64, 64, 1, _ANY_COUNT, 190, 0.024),
    ("gfx950", "v41_a8w4_16mx1_16nx4"): _SplitFit(
        16, 64, 2, _ANY_COUNT, 130, 0.034, 1.1
    ),
    ("gfx950", "v41_a8w4_16mx4_64nx1"): _SplitFit(64, 64, 1, _ANY_COUNT, 130, 0.012),
    ("gfx1250", "v4_a16w16_16mx1_16nx4"): _SplitFit(16, 64, 1, _FIT_COUNT, 250, 0.08),
    ("gfx1250", "v4_a16w16_32mx1_16nx4"): _SplitFit(32, 64, 1, _ANY_COUNT, 250, 0.074),
    ("gfx1250", "v4_a16w16_16mx4_64nx1"): _SplitFit(64, 64, 1, _ANY_COUNT, 340, 0.03),
    ("gfx1250", "v4_a8w8_16mx1_16nx4"): _SplitFit(
        16, 64, 2, _FIT_COUNT, 350, 0.06, 1.25
    ),
    ("gfx1250", "v4_a8w8_32mx1_16nx4"): _SplitFit(
        32, 64, 2, _FIT_COUNT, 160, 0.058, 1.25
    ),
    ("gfx1250", "v4_a8w8_16mx4_64nx1"): _SplitFit(64, 64, 1, _ANY_COUNT, 100, 0.06),
    ("gfx1250", "v41_a8w8_16mx1_16nx4"): _SplitFit(
        16, 64, 2, _CLUSTER_COUNT, 250, 0.032, 1.45
    ),
    ("gfx1250", "v41_a8w8_16mx4_64nx1"): _SplitFit(
        64, 64, 1, _CLUSTER_COUNT, 100, 0.032
    ),
}

# Fallback for prefix lengths outside the ASM short-query policy.
_ASM_V41_INITIAL_SPLIT_FIT = _SplitFit(64, 64, 1, tuple(range(2, 17)), 290, 0.045)


def _opus_split_fit(gfx: str, kernel: str, h: int) -> _SplitFit:
    """The split-K fit of the ``kernel`` (v4_a16w16, v4_a8w8, v41_a8w8, v41_a8w4) variant that
    serves ``h`` heads, as the launcher picks it."""
    if gfx == "gfx1250" and kernel == "v41_a8w8":
        tile = "16mx1_16nx4" if h <= 32 else "16mx4_64nx1"
    elif gfx == "gfx1250":
        tile = "16mx1_16nx4" if h <= 16 else "32mx1_16nx4" if h <= 32 else "16mx4_64nx1"
    elif kernel in ("v41_a8w8", "v41_a8w4"):
        tile = "16mx1_16nx4" if h <= 16 else "16mx4_64nx1"
    else:
        tile = "16mx1_16nx4" if h <= 32 else "32mx4_32nx1"
    return _KV_SPLIT_FIT[(gfx, f"{kernel}_{tile}")]


@functools.lru_cache(maxsize=1024)
def _auto_kv_splits(fit: _SplitFit, n: int, h: int, nnz: int, cu_num: int) -> int:
    if n == 0:
        return 1
    keys = nnz / n
    blocks = n * -(-h // fit.heads_per_wg)
    max_splits = fit.wgs_per_cu * cu_num // blocks

    def cost(s: int) -> float:
        walk = -(-math.ceil(keys / s) // fit.kv_tile) * fit.kv_tile
        if s > 1 and blocks * s > cu_num:
            walk *= fit.packed
        return walk + (fit.c0 + fit.c1 * n * h * s if s > 1 else 0)

    return min([1, *(s for s in fit.counts if s <= max_splits)], key=cost)


def _asm_v41_kv_splits(n: int, nnz: int, cu_num: int) -> int:
    return _auto_kv_splits(_ASM_V41_INITIAL_SPLIT_FIT, n, 64, nnz, cu_num)


def _kv_splits(
    num_kv_splits: int | None, fit: _SplitFit, n: int, h: int, nnz: int
) -> int:
    """The split count. Auto reads host scalars only (``nnz``: all tokens' rows, from the
    index tensors' sizes), so a captured graph's choice is its shape's."""
    if num_kv_splits is None:
        return _auto_kv_splits(fit, n, h, nnz, get_cu_num())
    if not 1 <= num_kv_splits <= _MAX_KV_SPLITS:
        # ValueError, a caller's error; RuntimeError would read as a missing kernel.
        raise ValueError(
            f"num_kv_splits must be in [1, {_MAX_KV_SPLITS}], got {num_kv_splits}"
        )
    return num_kv_splits


def _split_args(n: int, num_kv_splits: int, h: int, device) -> tuple:
    """The opus kernels' trailing split-K arguments, none without split-K: num_splits,
    partial_o [N, S, H, 512], partial_max and partial_sum [N, S, H], fp32."""
    if num_kv_splits == 1:
        return ()
    partial_o = torch.empty(
        n, num_kv_splits, h, 512, dtype=torch.float32, device=device
    )
    partial_max = torch.empty(n, num_kv_splits, h, dtype=torch.float32, device=device)
    return num_kv_splits, partial_o, partial_max, torch.empty_like(partial_max)


def _opus_sparse_prefill(
    q,
    unified_kv,
    kv_indices_prefix,
    kv_indptr_prefix,
    kv,
    kv_indices_extend,
    kv_indptr_extend,
    attn_sink,
    softmax_scale,
    out,
    num_kv_splits,
):
    gfx = get_gfx_runtime()
    fwd = _opus_fwd(
        gfx,
        opus_mla_v4_prefill_a16w16_gfx950_fwd,
        opus_mla_v4_prefill_a16w16_gfx1250_fwd,
    )

    if q.dtype != torch.bfloat16:
        raise RuntimeError(f"expects bf16 q, got {q.dtype}")
    if unified_kv.dtype != q.dtype:
        raise RuntimeError(
            f"unified_kv dtype mismatch: unified_kv={unified_kv.dtype}, q={q.dtype}"
        )
    if kv.dtype != q.dtype:
        raise RuntimeError(f"kv dtype mismatch: kv={kv.dtype}, q={q.dtype}")
    if unified_kv.size(-1) != kv.size(-1):
        raise RuntimeError(
            f"head_dim mismatch: unified_kv={unified_kv.size(-1)}, kv={kv.size(-1)}"
        )

    if out is None:
        out = torch.empty_like(q)
    elif out.shape != q.shape or out.dtype != q.dtype:
        raise RuntimeError(
            f"out shape/dtype mismatch: got shape={tuple(out.shape)} dtype={out.dtype}, "
            f"expected shape={tuple(q.shape)} dtype={q.dtype}"
        )

    n, h, _ = q.shape
    nnz = kv_indices_prefix.numel() + kv_indices_extend.numel()
    fit = _opus_split_fit(gfx, "v4_a16w16", h)
    num_kv_splits = _kv_splits(num_kv_splits, fit, n, h, nnz)
    fwd(
        q,
        unified_kv,
        kv_indices_prefix,
        kv_indptr_prefix,
        kv,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        out,
        float(softmax_scale),
        *_split_args(n, num_kv_splits, h, q.device),
    )
    return out


# NoPE dtype -> (gfx950, gfx1250) kernel.
_OPUS_V4_KERNELS = {
    dtypes.fp8: (
        opus_mla_v4_prefill_a8w8_gfx950_fwd,
        opus_mla_v4_prefill_a8w8_gfx1250_fwd,
    ),
}


def _opus_sparse_prefill_v4(
    q_nope,
    q_rope,
    unified_kv_nope,
    unified_kv_rope,
    kv_indices_prefix,
    kv_indptr_prefix,
    kv_nope,
    kv_rope,
    kv_indices_extend,
    kv_indptr_extend,
    attn_sink,
    softmax_scale,
    out,
    num_kv_splits=None,
):
    if q_nope.dtype != unified_kv_nope.dtype or q_nope.dtype != kv_nope.dtype:
        raise RuntimeError(
            f"NoPE dtype mismatch: q_nope={q_nope.dtype}, "
            f"unified_kv_nope={unified_kv_nope.dtype}, kv_nope={kv_nope.dtype}"
        )
    kernels = _OPUS_V4_KERNELS.get(q_nope.dtype)
    if kernels is None:
        raise RuntimeError(
            f"opus v4 sparse prefill supports NoPE dtypes {list(_OPUS_V4_KERNELS)}, "
            f"got {q_nope.dtype}"
        )
    gfx = get_gfx_runtime()
    fwd = _opus_fwd(gfx, *kernels)
    if q_rope.dtype != torch.bfloat16:
        raise RuntimeError(f"q_rope must be bf16, got {q_rope.dtype}")
    n, h, _ = q_nope.shape
    out = _out_bf16(n, h, q_nope.device, out)
    args = (
        q_nope,
        q_rope,
        unified_kv_nope,
        unified_kv_rope,
        kv_indices_prefix,
        kv_indptr_prefix,
        kv_nope,
        kv_rope,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
    )
    nnz = kv_indices_prefix.numel() + kv_indices_extend.numel()
    fit = _opus_split_fit(gfx, "v4_a8w8", h)
    num_kv_splits = _kv_splits(num_kv_splits, fit, n, h, nnz)
    fwd(
        *args,
        out,
        float(softmax_scale),
        *_split_args(n, num_kv_splits, h, q_nope.device),
    )
    return out


_E8M0 = (torch.uint8, dtypes.fp8_e8m0)

# unified_kv dtype -> ((gfx950, gfx1250) kernel, split-fit variant, unified_kv_scale dtypes);
# q and kv are fp8.
_OPUS_V41_KERNELS = {
    dtypes.fp8: (
        (opus_mla_v41_prefill_a8w8_gfx950_fwd, opus_mla_v41_prefill_a8w8_gfx1250_fwd),
        "v41_a8w8",
        _E8M0,
    ),
    dtypes.fp4x2: (
        (opus_mla_v41_prefill_a8w4_gfx950_fwd, None),
        "v41_a8w4",
        (torch.uint8, dtypes.fp8),
    ),
}


def _v41_runtime_arch(device: torch.device | str) -> str | None:
    device = torch.device(device)
    if device.type != "cuda" or torch.version.hip is None:
        return None
    if not torch.cuda.is_available():
        return None
    index = torch.cuda.current_device() if device.index is None else device.index
    if not 0 <= index < torch.cuda.device_count():
        raise ValueError(f"CUDA device index is out of range: {index}")
    gfx = torch.cuda.get_device_properties(index).gcnArchName.split(":", 1)[0].lower()
    if gfx not in ("gfx950", "gfx1250", "gfx1250-strict"):
        return None
    # Native dispatch currently uses a node-wide cached architecture. Do not
    # promise support for a different target on a heterogeneous node.
    return gfx if gfx == get_gfx_runtime() else None


def _v41_asm_eligible(gfx, shape, dtypes_, layout, scale):
    n, h, d = shape
    (
        q_dtype,
        _q_scale_dtype,
        prefix_dtype,
        prefix_scale_dtype,
        kv_dtype,
        kv_scale_dtype,
    ) = dtypes_
    return (
        is_gfx1250_family(gfx)
        and h == 64
        and d == 512
        and n <= 65535
        and layout == "contiguous"
        and q_dtype == torch.bfloat16
        and kv_dtype == dtypes.fp8
        and kv_scale_dtype in _E8M0
        and prefix_dtype in (torch.uint8, dtypes.fp4x2)
        and prefix_scale_dtype in (torch.uint8, dtypes.fp8)
        and struct.pack("<f", scale) == struct.pack("<f", 1 / math.sqrt(512))
        and is_gfx1250_asm_supported()
    )


def _v41_opus_eligible(gfx, shape, dtypes_, layout):
    (
        q_dtype,
        q_scale_dtype,
        prefix_dtype,
        prefix_scale_dtype,
        kv_dtype,
        kv_scale_dtype,
    ) = dtypes_
    prefix_dtype = dtypes.fp4x2 if prefix_dtype == torch.uint8 else prefix_dtype
    entry = _OPUS_V41_KERNELS.get(prefix_dtype)
    return (
        gfx in ("gfx950", "gfx1250")
        and shape[2] == 512
        and layout in ("contiguous", "row_strided")
        and q_dtype == kv_dtype == dtypes.fp8
        and q_scale_dtype in _E8M0
        and kv_scale_dtype in _E8M0
        and entry is not None
        and prefix_scale_dtype in entry[2]
        and entry[0][gfx == "gfx1250"] is not None
    )


def get_mla_sparse_prefill_v41_backend(
    device: torch.device | str,
    q_shape: tuple[int, int, int],
    *,
    unified_kv_dtype: torch.dtype,
    softmax_scale: float = 1 / math.sqrt(512),
    q_dtype: torch.dtype = dtypes.fp8,
    q_scale_dtype: torch.dtype = torch.uint8,
    unified_kv_scale_dtype: torch.dtype = torch.uint8,
    kv_dtype: torch.dtype = dtypes.fp8,
    kv_scale_dtype: torch.dtype = torch.uint8,
    layout: str = "contiguous",
) -> str | None:
    """Query the native v4.1 backend before preparing Q.

    "asm" describes the BF16-Q/FP8-O Q/O contract of
    _asm_sparse_prefill_v41, not the attention-only public function below.
    "opus" retains FP8 Q plus Q scales and returns BF16 attention output.
    q_scale_dtype applies only to OPUS; the ASM entry has no Q scale input.

    Returns ``"asm"``, ``"opus"`` or ``None`` when the intended configuration
    is unsupported. ``q_shape`` is the concrete host shape ``(N, H, D)``;
    dtypes describe the intended tensors: raw BF16 Q for ASM, quantized Q for OPUS.
    No tensors are allocated, quantized or read, and no kernel is compiled.

    ``layout="contiguous"`` describes separate dense Q/KV/scale arrays.
    ``"row_strided"`` permits unit last-dimension strides with data bases/row
    strides aligned to 16 bytes and scales aligned to 4 bytes (including
    separate views of packed NVFP4 rows). Other layout strings return None.
    Actual tensor shapes, addresses, CSR, output and split workspaces remain
    subject to execution-time validation; this query does not catch launch
    errors or test whether a toolchain can successfully compile a kernel.

    The target must be a live HIP device matching native dispatch's runtime
    architecture. ASM also observes the existing B0+ runtime gate. Malformed
    metadata raises rather than being treated as a supported fallback.
    This query describes AITER's native fallback, not plugin providers that
    may need the actual prepared tensors to decide whether to serve a call.
    """
    if not isinstance(q_shape, (tuple, list)) or len(q_shape) != 3:
        raise ValueError("q_shape must be (N, H, D)")
    if any(type(x) is not int for x in q_shape):
        raise TypeError("q_shape must contain concrete integer dimensions")
    n, h, d = q_shape
    if n < 0 or h <= 0 or d <= 0:
        raise ValueError("q_shape requires N >= 0, H > 0 and D > 0")
    dtype_spec = (
        q_dtype,
        q_scale_dtype,
        unified_kv_dtype,
        unified_kv_scale_dtype,
        kv_dtype,
        kv_scale_dtype,
    )
    if any(not isinstance(dtype, torch.dtype) for dtype in dtype_spec):
        raise TypeError("quantized dtypes must be torch.dtype values")
    if not isinstance(layout, str):
        raise TypeError("layout must be a string")
    if isinstance(softmax_scale, bool) or not isinstance(softmax_scale, Real):
        raise TypeError("softmax_scale must be a host number, not a tensor")
    scale = float(softmax_scale)
    try:
        finite_fp32 = math.isfinite(struct.unpack("<f", struct.pack("<f", scale))[0])
    except (OverflowError, struct.error):
        finite_fp32 = False
    if not finite_fp32:
        raise ValueError("softmax_scale must have a finite FP32 representation")
    if max(n, h) > 2**31 - 1 or d != 512:
        return None
    gfx = _v41_runtime_arch(device)
    if _v41_asm_eligible(gfx, q_shape, dtype_spec, layout, scale):
        return "asm"
    if _v41_opus_eligible(gfx, q_shape, dtype_spec, layout):
        return "opus"
    return None


def _v41_tensor_layout(q, q_scale, unified_kv, unified_kv_scale, kv, kv_scale):
    tensors = (q, q_scale, unified_kv, unified_kv_scale, kv, kv_scale)
    for tensor, alignment in zip(tensors, (16, 4, 16, 4, 16, 4)):
        if tensor.dim() == 0 or tensor.stride(-1) != 1:
            return "unsupported"
        if tensor.data_ptr() % alignment or any(
            stride * tensor.element_size() % alignment
            for stride in tensor.stride()[:-1]
        ):
            return "unsupported"
    return "contiguous" if all(t.is_contiguous() for t in tensors) else "row_strided"


def _opus_sparse_prefill_v41(
    q,
    q_scale,
    unified_kv,
    unified_kv_scale,
    kv_indices_prefix,
    kv_indptr_prefix,
    kv,
    kv_scale,
    kv_indices_extend,
    kv_indptr_extend,
    attn_sink,
    softmax_scale,
    out,
    num_kv_splits=None,
):
    if q.dtype != dtypes.fp8 or kv.dtype != dtypes.fp8:
        raise RuntimeError(f"q and kv must be fp8, got q={q.dtype}, kv={kv.dtype}")
    prefix_dtype = dtypes.fp4x2 if unified_kv.dtype == torch.uint8 else unified_kv.dtype
    if prefix_dtype not in _OPUS_V41_KERNELS:
        raise RuntimeError(
            f"mla_sparse_prefill_v41 supports unified_kv dtypes "
            f"{list(_OPUS_V41_KERNELS)}, got {unified_kv.dtype}"
        )
    kernels, variant, prefix_scale_dtypes = _OPUS_V41_KERNELS[prefix_dtype]
    gfx = get_gfx_runtime()
    fwd = _opus_fwd(gfx, *kernels)
    if fwd is None:
        raise RuntimeError(
            f"mla_sparse_prefill_v41: the NVFP4 prefix requires gfx950, got {gfx}"
        )
    for name, scale, scale_dtypes in (
        ("q_scale", q_scale, _E8M0),
        ("unified_kv_scale", unified_kv_scale, prefix_scale_dtypes),
        ("kv_scale", kv_scale, _E8M0),
    ):
        if scale.dtype not in scale_dtypes:
            raise RuntimeError(
                f"{name} must be one of {scale_dtypes}, got {scale.dtype}"
            )
    n, h, _ = q.shape
    out = _out_bf16(n, h, q.device, out)
    args = (
        q,
        q_scale,
        unified_kv,
        unified_kv_scale,
        kv_indices_prefix,
        kv_indptr_prefix,
        kv,
        kv_scale,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
    )
    nnz = kv_indices_prefix.numel() + kv_indices_extend.numel()
    fit = _opus_split_fit(gfx, variant, h)
    num_kv_splits = _kv_splits(num_kv_splits, fit, n, h, nnz)
    fwd(*args, out, float(softmax_scale), *_split_args(n, num_kv_splits, h, q.device))
    return out


# ---------------------------------------------------------------------------
# Public entries
# ---------------------------------------------------------------------------


@functools.cache
def _warn_asm_fallback(reason: str) -> None:
    logger.warning(
        f"mla_sparse_prefill_v4: the asm backend declined ({reason}); using opus"
    )


def _mla_sparse_prefill_fake(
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
    backend: str | None = None,
) -> torch.Tensor:
    return out if out is not None else torch.empty_like(q)


# Routed here rather than on either public spelling or on a backend binding.
# `mla_sparse_prefill` and `pa_sparse_prefill_opus` are two public names for one
# op and both call this directly, so this is where the op begins. Routing a
# spelling instead would cover only the callers who happen to use that one, and
# routing `_opus_sparse_prefill` would name a backend in the contract.
#
# `backend=` stays ABOVE this layer on purpose. It selects which implementation
# AITER would run natively, which is a question the dispatcher answers before
# the op begins; a provider asked to serve this contract is not offered it and
# so cannot be asked to honour a pin it has no kernel for.
# Use K64 for the validated large-N, single-split capture shapes.
# N256/P640 uses the separately validated four-slot pipeline below.
_FLYDSL_KV64_P128_TOKENS = frozenset((
    256, 512, 896, 1024, 2176, 2816, 2944, 3072, 3200, 3328, 3584, 3968, 4224, 4352, 4608,
    4992, 5760, 6400, 6912, 8192, 8448, 8576, 8704, 8832, 8960, 9088, 9216, 9344, 9472, 9600,
    9728, 9856, 10240, 10496, 10624, 10880, 11008, 11264, 11520, 11648, 12032, 12288, 12544,
    12800, 12928, 13056, 13312, 13568, 13696, 13824, 13952, 14208, 14336, 14464, 14592, 14720,
    14848, 15232, 15360, 15488, 15616, 15744, 15872, 16000, 16128, 16256, 16384,
))

_FLYDSL_KV64_P640_TOKENS = frozenset((
    512, 896, 1024, 2048, 2176, 2816, 2944, 3072, 3200, 3328, 3584, 3968, 4224, 4352, 4608,
    4992, 5760, 6400, 6912, 8192, 8448, 8576, 8704, 8832, 8960, 9088, 9216, 9344, 9472, 9600,
    9728, 9856, 10240, 10496, 10624, 10880, 11008, 11264, 11520, 11648, 12032, 12288, 12544,
    12800, 12928, 13056, 13312, 13568, 13696, 13824, 13952, 14208, 14336, 14464, 14592, 14720,
    14848, 15232, 15360, 15488, 15616, 15744, 15872, 16000, 16128, 16256, 16384,
))

@functools.cache
def _prefill_io_launch_tools():
    # Cache Python entry points only; tensor metadata and the device remain
    # validated for each call, and tensor_shim owns compiled dispatch.
    from .flydsl.kernels.sparse_mla_prefill_io import build_prefill_io_sparse_mla
    from .flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg

    return build_prefill_io_sparse_mla, _run_compiled, current_stream_arg


def _mla_sparse_prefill_native(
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
    """MLA sparse prefill over bf16/fp16 Q/KV (D = 512).

    Shapes and meanings are those of :func:`mla_sparse_prefill`, minus its
    ``backend`` argument. ``out`` is written in place when given and returned
    either way, so a provider that allocates must still return what it wrote.
    """
    # The accepted eager prefill scope keeps contiguous Q/O TDM and
    # one QK chain. CSR row lengths remain device-side runtime values.
    q_shape = q.shape
    if (
        num_kv_splits is None
        and q_shape == (1024, 64, 512)
        and kv_indices_prefix.numel() == 1024 * 128
        and kv_indices_extend.numel() == 1024 * 128
        and os.getenv("AITER_FLYDSL_SPARSE_MLA") == "1"
        and get_gfx_runtime() == "gfx1250"
        and q.is_cuda
        and q.dtype == torch.bfloat16
        and attn_sink is not None
        and attn_sink.shape == (64,)
        and attn_sink.dtype == torch.float32
        and unified_kv.ndim == 2
        and kv.ndim == 2
    ):
        device = q.device
        prefix_shape, extend_shape = unified_kv.shape, kv.shape
        if (
            prefix_shape[1] == 512
            and extend_shape[1] == 512
            and min(prefix_shape[0], extend_shape[0]) > 0
            and unified_kv.dtype == torch.bfloat16
            and kv.dtype == torch.bfloat16
            and min(kv_indptr_prefix.numel(), kv_indptr_extend.numel()) >= 1025
            and (out is None or (out.shape == q_shape and out.dtype == q.dtype))
            and all(
                tensor.ndim == 1 and tensor.dtype == torch.int32
                for tensor in (
                    kv_indices_prefix,
                    kv_indptr_prefix,
                    kv_indices_extend,
                    kv_indptr_extend,
                )
            )
            and all(
                tensor.device == device and tensor.is_contiguous()
                for tensor in (
                    q,
                    unified_kv,
                    kv_indices_prefix,
                    kv_indptr_prefix,
                    kv,
                    kv_indices_extend,
                    kv_indptr_extend,
                    attn_sink,
                    out if out is not None else q,
                )
            )
        ):
            builder, run, stream_arg = _prefill_io_launch_tools()
            if out is None:
                out = torch.empty_like(q)
            launch_args = (
                q,
                unified_kv,
                kv_indices_prefix,
                kv_indptr_prefix,
                kv,
                kv_indices_extend,
                kv_indptr_extend,
                attn_sink,
                out,
                float(softmax_scale),
                1024,
                attn_sink,
                prefix_shape[0],
                extend_shape[0],
            )
            # Keep the device guard for calls from another current device,
            # including a cold compile. Eager callers normally already match.
            if torch.cuda.current_device() == device.index:
                run(builder(device.index, 512, 64), *launch_args, stream_arg(device))
            else:
                with torch.cuda.device(device):
                    run(builder(device.index, 512, 64), *launch_args, stream_arg(device))
            return out

    # KV32 partitions and exact FP32 local partials are the accepted
    # default for these short decode capacities. Runtime CSR rows remain
    # device-side and may be uneven, invalid, empty or oversized.
    if (
        num_kv_splits is None
        and q.ndim == 3 and q.shape[0] in (16, 32, 48, 64)
        and q.shape[1:] == (64, 512)
        and kv_indices_prefix.numel() == 0
        and kv_indices_extend.numel() == q.shape[0] * 128
        and os.getenv("AITER_FLYDSL_SPARSE_MLA") == "1"
        and get_gfx_runtime() == "gfx1250"
        and q.is_cuda and q.dtype == torch.bfloat16
        and attn_sink is not None and attn_sink.shape == (64,)
        and attn_sink.dtype == torch.float32
        and unified_kv.ndim == 2 and kv.ndim == 2
    ):
        device, tokens = q.device, q.shape[0]
        prefix_shape, extend_shape = unified_kv.shape, kv.shape
        if (
            prefix_shape[1] == 512 and extend_shape[1] == 512
            and min(prefix_shape[0], extend_shape[0]) > 0
            and unified_kv.dtype == torch.bfloat16 and kv.dtype == torch.bfloat16
            and min(kv_indptr_prefix.numel(), kv_indptr_extend.numel()) >= tokens + 1
            and (out is None or (out.shape == q.shape and out.dtype == q.dtype))
            and all(tensor.ndim == 1 and tensor.dtype == torch.int32 for tensor in (
                kv_indices_prefix, kv_indptr_prefix, kv_indices_extend, kv_indptr_extend
            ))
            and all(tensor.device == device and tensor.is_contiguous() for tensor in (
                q, unified_kv, kv_indices_prefix, kv_indptr_prefix, kv, kv_indices_extend,
                kv_indptr_extend, attn_sink, out if out is not None else q,
            ))
        ):
            from .flydsl.kernels.sparse_mla_wave_decode import build_wave_decode_sparse_mla
            from .flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg

            with torch.cuda.device(device):
                if out is None:
                    out = torch.empty_like(q)
                _run_compiled(
                    build_wave_decode_sparse_mla(device.index, 512, 64),
                    q, unified_kv, kv_indices_prefix, kv_indptr_prefix, kv,
                    kv_indices_extend, kv_indptr_extend, attn_sink, out,
                    float(softmax_scale), tokens, attn_sink,
                    prefix_shape[0], extend_shape[0],
                    current_stream_arg(device),
                )
                return out

    # Short eager launches expose the generic dispatcher's repeated shape reads.
    # Keep the full input contract, but resolve this accepted scope once.
    if (
        num_kv_splits is None and q.shape == (256, 64, 512)
        and kv_indices_prefix.numel() == 256 * 640
        and kv_indices_extend.numel() == 256 * 128
        and os.getenv("AITER_FLYDSL_SPARSE_MLA") == "1"
        and get_gfx_runtime() == "gfx1250"
        and q.is_cuda and q.dtype == torch.bfloat16
        and attn_sink is not None and attn_sink.shape == (64,)
        and attn_sink.dtype == torch.float32
        and unified_kv.ndim == 2 and kv.ndim == 2
    ):
        device = q.device
        prefix_shape, extend_shape = unified_kv.shape, kv.shape
        if (
            prefix_shape[1] == 512 and extend_shape[1] == 512
            and min(prefix_shape[0], extend_shape[0]) > 0
            and unified_kv.dtype == torch.bfloat16 and kv.dtype == torch.bfloat16
            and min(kv_indptr_prefix.numel(), kv_indptr_extend.numel()) >= 257
            and (out is None or (out.shape == q.shape and out.dtype == q.dtype))
            and all(tensor.ndim == 1 and tensor.dtype == torch.int32 for tensor in (
                kv_indices_prefix, kv_indptr_prefix, kv_indices_extend, kv_indptr_extend
            ))
            and all(tensor.device == device and tensor.is_contiguous() for tensor in (
                q, unified_kv, kv_indices_prefix, kv_indptr_prefix, kv, kv_indices_extend,
                kv_indptr_extend, attn_sink, out if out is not None else q,
            ))
        ):
            from .flydsl.kernels.sparse_mla_tile import build_tiled_sparse_mla
            from .flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg

            with torch.cuda.device(device):
                if out is None:
                    out = torch.empty_like(q)
                _run_compiled(
                    build_tiled_sparse_mla(
                        device.index, 512, 64, 4, 1,
                        optimized_merge=False, optimized_prefill=False, pipelined_prefill=True,
                    ),
                    q, unified_kv, kv_indices_prefix, kv_indptr_prefix, kv,
                    kv_indices_extend, kv_indptr_extend, attn_sink, out,
                    float(softmax_scale), 256, attn_sink, prefix_shape[0],
                    extend_shape[0], current_stream_arg(device),
                )
                return out

    if (
        os.getenv("AITER_FLYDSL_SPARSE_MLA") == "1"
        and num_kv_splits in (None, 1)
        and get_gfx_runtime() == "gfx1250"
        and q.is_cuda and q.ndim == 3 and q.numel() > 0
        and 32 <= q.size(-1) <= 512 and q.size(-1) % 32 == 0
        and attn_sink is not None and attn_sink.dtype == torch.float32
        and attn_sink.shape == (q.size(1),)
        and all(pool.ndim == 2 and pool.size(1) == q.size(2) and pool.size(0) > 0
                for pool in (unified_kv, kv))
        and all(tensor.dtype == torch.bfloat16 for tensor in (q, unified_kv, kv))
        and all(tensor.ndim == 1 and tensor.dtype == torch.int32 for tensor in (
            kv_indices_prefix, kv_indptr_prefix, kv_indices_extend, kv_indptr_extend
        ))
        and min(kv_indptr_prefix.numel(), kv_indptr_extend.numel()) >= q.size(0) + 1
        and (out is None or (out.shape == q.shape and out.dtype == q.dtype))
        and all(tensor.device == q.device and tensor.is_contiguous() for tensor in (
            q, unified_kv, kv_indices_prefix, kv_indptr_prefix, kv, kv_indices_extend,
            kv_indptr_extend, attn_sink, out if out is not None else q,
        ))
    ):
        from .flydsl.kernels.sparse_mla_csr import build_sparse_mla
        from .flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg

        with torch.cuda.device(q.device):
            if out is None:
                out = torch.empty_like(q)
            use_tile = q.size(0) > 32 or (
                q.size(0) > 8 and q.size(2) % 256 == 0 and num_kv_splits is None
            )
            if use_tile and q.size(1) % 64 == 0:
                if (
                    num_kv_splits is None and q.size(0) in (16, 32, 48)
                    and q.shape[1:] == (64, 512)
                    and kv_indices_prefix.numel() == q.size(0) * 512
                    and kv_indices_extend.numel() == q.size(0) * 128
                ):
                    # Fixed KV128 splits and continuous Q/O TDM transactions
                    # are faster at these accepted decode sizes. CSR contents
                    # stay on device; the kernel covers uneven/oversized rows.
                    from .flydsl.kernels.sparse_mla_tile_oneshot import build_oneshot_sparse_mla

                    partials = attn_sink.new_empty((q.size(0), 64, 5, 520), dtype=torch.bfloat16)
                    _run_compiled(
                        build_oneshot_sparse_mla(q.device.index, 512, 64),
                        q, unified_kv, kv_indices_prefix, kv_indptr_prefix, kv,
                        kv_indices_extend, kv_indptr_extend, attn_sink, out,
                        float(softmax_scale), q.size(0), partials,
                        unified_kv.size(0), kv.size(0), current_stream_arg(q.device),
                    )
                    return out
                from .flydsl.kernels.sparse_mla_tile import build_tiled_sparse_mla

                splits = 1
                query_heads = q.size(0) * q.size(1)
                decode_layout = (
                    num_kv_splits is None
                    and q.shape[1:] == (64, 512)
                    and kv_indices_prefix.numel() in (0, 512 * q.size(0))
                    and kv_indices_extend.numel() == 128 * q.size(0)
                )
                pipeline_decode = decode_layout and (
                    q.size(0) in (64, 96, 128, 192, 256)
                    or (q.size(0) in (16, 32, 48) and not kv_indices_prefix.numel())
                )
                kv64_decode = decode_layout and q.size(0) in (320, 384, 448, 512)
                if (
                    not pipeline_decode and num_kv_splits is None
                    and q.size(2) % 256 == 0 and query_heads <= 8192
                ):
                    entries = kv_indices_prefix.numel() + kv_indices_extend.numel()
                    short_context = query_heads >= 3072 and entries <= q.size(0) * 256
                    splits = 4 if query_heads > 4096 or short_context else 8
                    if (
                        q.size(1) == 64 and q.size(2) == 512 and q.size(0) <= 64
                        and 256 * q.size(0) < entries <= 768 * q.size(0)
                        and 0 < kv_indices_extend.numel() <= 64 * q.size(0)
                    ):
                        if q.size(0) < 30:
                            splits = 9
                        elif q.size(0) <= 32:
                            splits = 7
                        else:
                            splits = 5
                elif (
                    num_kv_splits is None
                    and q.size(2) == 512
                    and query_heads <= 16384
                    and kv_indices_prefix.numel() >= q.size(0) * 1024
                ):
                    splits = 2
                partials = attn_sink.new_empty((*q.shape[:2], splits, q.size(2) + 4)) if splits > 1 else attn_sink
                _run_compiled(
                    build_tiled_sparse_mla(
                        q.device.index, q.size(2), q.size(1), 4, splits,
                        optimized_merge=q.size(0) <= 128 and q.size(1) == 64 and q.size(2) == 512,
                        pipelined_prefill=pipeline_decode or (
                            num_kv_splits is None and splits == 1
                            and q.size(0) == 256 and q.size(1) == 64 and q.size(2) == 512
                            and kv_indices_prefix.numel() == 256 * 640
                            and kv_indices_extend.numel() == 256 * 128
                        ),
                        optimized_prefill=kv64_decode or (
                            num_kv_splits is None and splits == 1
                            and q.size(1) == 64 and q.size(2) == 512
                            and kv_indices_extend.numel() == q.size(0) * 128
                            and (
                                (q.size(0) in _FLYDSL_KV64_P128_TOKENS
                                 and kv_indices_prefix.numel() == q.size(0) * 128)
                                or (q.size(0) in _FLYDSL_KV64_P640_TOKENS
                                    and kv_indices_prefix.numel() == q.size(0) * 640)
                            )
                        ),
                    ),
                    q, unified_kv, kv_indices_prefix, kv_indptr_prefix, kv,
                    kv_indices_extend, kv_indptr_extend, attn_sink, out,
                    float(softmax_scale), q.size(0), partials, unified_kv.size(0),
                    kv.size(0), current_stream_arg(q.device),
                )
                return out
            if (
                num_kv_splits is None
                and q.size(1) == 64 and q.size(2) == 512
                and kv_indices_extend.numel() <= q.size(0) * 128
                and (
                    (q.size(0) in (1, 2, 4)
                     and kv_indices_prefix.numel() + kv_indices_extend.numel() <= q.size(0) * 768)
                    or (q.size(0) == 8 and kv_indices_prefix.numel() == 0)
                )
            ):
                from aiter.ops.flydsl.kernels.sparse_mla_csr_fused import build_fused_sparse_mla

                # The validated N1/P512/E128 scope batches eight keys
                # per wave across sixteen FP32 partials. Keep runtime CSR
                # lengths, masks and all other fused defaults unchanged.
                wide_keys = (
                    q.size(0) == 1
                    and kv_indices_prefix.numel() == 512
                    and kv_indices_extend.numel() == 128
                )
                _run_compiled(
                    build_fused_sparse_mla(
                        q.device.index, q.size(2),
                        16 if q.size(0) == 8 or wide_keys else 32,
                        key_tile=8 if wide_keys else None,
                    ), q, unified_kv,
                    kv_indices_prefix, kv_indptr_prefix, kv, kv_indices_extend,
                    kv_indptr_extend, attn_sink, out, float(softmax_scale),
                    q.size(0), q.size(1), unified_kv.size(0), kv.size(0), current_stream_arg(q.device),
                )
                return out
            if (
                num_kv_splits is None and q.size(0) == 8
                and q.size(1) == 64 and q.size(2) == 512
                and kv_indices_prefix.numel() == 4096
                and kv_indices_extend.numel() == 1024
            ):
                from .flydsl.kernels.sparse_mla_csr_wmma import build_wmma_sparse_mla

                partials = attn_sink.new_empty((*q.shape[:2], 8, q.size(2) + 4))
                _run_compiled(
                    build_wmma_sparse_mla(q.device.index, q.size(2), q.size(1), 1, 8),
                    q, unified_kv, kv_indices_prefix, kv_indptr_prefix, kv,
                    kv_indices_extend, kv_indptr_extend, attn_sink, out,
                    float(softmax_scale), q.size(0), partials, unified_kv.size(0),
                    kv.size(0), current_stream_arg(q.device),
                )
                return out
            if (
                num_kv_splits is None and q.shape == (4, 64, 512)
                and kv_indices_prefix.numel() == 327680
                and kv_indices_extend.numel() == 65536
            ):
                from .flydsl.kernels.sparse_mla_csr_large import build_large_sparse_mla

                partials = attn_sink.new_empty((4, 64, 64, 516))
                _run_compiled(
                    build_large_sparse_mla(q.device.index, 512, 64),
                    q, unified_kv, kv_indices_prefix, kv_indptr_prefix, kv,
                    kv_indices_extend, kv_indptr_extend, attn_sink, out,
                    float(softmax_scale), 4, partials, unified_kv.size(0),
                    kv.size(0), current_stream_arg(q.device),
                )
                return out
            if (
                num_kv_splits is None and q.size(0) in (1, 2)
                and q.size(1) == 64 and q.size(2) == 512
                and kv_indices_prefix.numel() == q.size(0) * 81920
                and kv_indices_extend.numel() == q.size(0) * 16384
            ):
                from .flydsl.kernels.sparse_mla_csr_wmma import build_wmma_sparse_mla

                partials = attn_sink.new_empty((*q.shape[:2], 128, q.size(2) + 4))
                _run_compiled(
                    build_wmma_sparse_mla(q.device.index, q.size(2), q.size(1), 2, 128, kv_tile=64),
                    q, unified_kv, kv_indices_prefix, kv_indptr_prefix, kv,
                    kv_indices_extend, kv_indptr_extend, attn_sink, out,
                    float(softmax_scale), q.size(0), partials, unified_kv.size(0),
                    kv.size(0), current_stream_arg(q.device),
                )
                return out
            splits = 1
            if num_kv_splits is None and q.size(2) % 256 == 0 and q.size(0) <= 32:
                splits = 32 if q.size(0) == 1 else (16 if q.size(0) <= 8 else 4)
            partials = attn_sink.new_empty((*q.shape[:2], splits, q.size(2) + 4)) if splits > 1 else attn_sink
            _run_compiled(
                build_sparse_mla(
                    q.device.index, q.size(2), splits,
                    merge_heads=q.size(1) if q.size(0) <= 128 else None,
                ), q, unified_kv,
                kv_indices_prefix, kv_indptr_prefix, kv, kv_indices_extend,
                kv_indptr_extend, attn_sink, out, float(softmax_scale),
                q.size(0), q.size(1), partials, current_stream_arg(q.device),
            )
        return out
    return _opus_sparse_prefill(
        q,
        unified_kv,
        kv_indices_prefix,
        kv_indptr_prefix,
        kv,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        softmax_scale,
        out,
        num_kv_splits,
    )


def _mla_sparse_prefill_contract_fake(
    q: torch.Tensor,
    unified_kv: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    num_kv_splits: int | None = None,
) -> torch.Tensor:
    """The tensor the routed form returns, shaped but not filled.

    Allocating rather than handing back an argument is the whole reason the
    v2 contract carries no output buffer: see
    :func:`_mla_sparse_prefill_routed`.
    """
    return torch.empty_like(q)


@_route(
    op="mla_sparse_prefill",
    version=2,
    supersedes={1: "a later aiter release"},
    fake=_mla_sparse_prefill_contract_fake,
    mutates_args=[],
)
def _mla_sparse_prefill_contract(
    q: torch.Tensor,
    unified_kv: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    num_kv_splits: int | None = None,
) -> torch.Tensor:
    """MLA sparse prefill over bf16/fp16 Q/KV (D = 512) -- the routed contract.

    v2 drops the ``out=`` buffer v1 carried, which is what lets this op be
    registered as a custom op at all. Shapes and meanings are otherwise those
    of :func:`mla_sparse_prefill`, minus its ``backend`` argument.

    Returns a newly allocated tensor shaped like ``q``. It writes through
    none of its arguments: a provider serving this contract must allocate its
    result too, and a caller that wants the result in a buffer it owns passes
    ``out=``, which does not route.
    """
    return _mla_sparse_prefill_native(
        q,
        unified_kv,
        kv_indices_prefix,
        kv_indptr_prefix,
        kv,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        softmax_scale,
        None,
        num_kv_splits,
    )


def _mla_sparse_prefill_routed(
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
    """Where the op begins, for both public spellings.

    ``out`` is a pre-allocated output buffer, and passing it bypasses
    routing. The reason is a schema one rather than a policy one: with a
    buffer this op RETURNS the tensor it was given, while the schema a custom
    op is registered under declares that its results do not alias its inputs.
    `opcheck` reports the contradiction, and under compile both ways of
    resolving it are wrong -- a fake that allocates leaves the caller's buffer
    UNWRITTEN while still returning the right value, with nothing to say so.

    Leaving the buffer out of the contract removes the contradiction instead
    of picking a side of it. A provider therefore serves the allocating form
    only; the buffered form runs AITER's own kernel, which is what naming the
    buffer asked for.
    """
    # Preserve main split selection before choosing the complete S1 primary.
    if (
        os.getenv("AITER_FLYDSL_SPARSE_MLA", "1") == "1"
        and q.is_cuda and q.ndim == 3 and (query_shape := q.shape)[0] >= 256
        and query_shape[1:] == (64, 512)
        and (query_dtype := q.dtype) == torch.bfloat16
        and num_kv_splits in (None, 1) and get_gfx_runtime() == "gfx1250"
    ):
        query_device = q.device
        # Preserve the query-device guard only when a switch is needed.
        # The current stream is still fetched from this device per call.
        guard = (
            torch.cuda.device(query_device)
            if torch.cuda.current_device() != query_device.index
            else nullcontext()
        )
        with guard:
            nnz = kv_indices_prefix.numel() + kv_indices_extend.numel()
            fit = _opus_split_fit("gfx1250", "v4_a16w16", 64)
            selected_splits = _kv_splits(num_kv_splits, fit, query_shape[0], 64, nnz)
            if selected_splits == 1:
                from .flydsl.sparse_mla_main112_s1 import _try_prefill_query_validated

                result = _try_prefill_query_validated(
                    q, unified_kv, kv_indices_prefix, kv_indptr_prefix,
                    kv, kv_indices_extend, kv_indptr_extend, attn_sink, out,
                    softmax_scale, query_metadata=(query_shape, query_device, query_dtype),
                )
                if result is not None:
                    return result

    if out is None:
        return _mla_sparse_prefill_contract(
            q,
            unified_kv,
            kv_indices_prefix,
            kv_indptr_prefix,
            kv,
            kv_indices_extend,
            kv_indptr_extend,
            attn_sink,
            softmax_scale,
            num_kv_splits,
        )
    return _mla_sparse_prefill_native(
        q,
        unified_kv,
        kv_indices_prefix,
        kv_indptr_prefix,
        kv,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        softmax_scale,
        out,
        num_kv_splits,
    )


@torch_compile_guard(mutates_args=["out"], gen_fake=_mla_sparse_prefill_fake)
def mla_sparse_prefill(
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
    backend: str | None = None,
) -> torch.Tensor:
    """MLA sparse prefill over bf16 Q/KV (D = 512).

    Args:
      q:                 ``[T, H, D]`` bf16 query.
      unified_kv:        ``[total_pages, D]`` prefix source, same dtype as ``q``.
      kv_indices_prefix: ``[total_prefix]`` int32 row indices into
        ``unified_kv``, concatenated per token.
      kv_indptr_prefix:  ``[T+1]`` int32 CSR row pointers.
      kv:                ``[total_tokens, D]`` extend source, same dtype and row
        stride as ``unified_kv``.
      kv_indices_extend: ``[total_extend]`` int32 row indices into ``kv``,
        concatenated per token.
      kv_indptr_extend:  ``[T+1]`` int32 CSR row pointers.
      attn_sink:         ``[H]`` fp32 per-head softmax-denom bias, or ``None``
        for no sink.
      softmax_scale:     float scalar applied to the QK^T scores.
      out:               Optional ``[T, H, D]`` output (``q``'s dtype);
        allocated if ``None``.
      num_kv_splits:     split each token's keys over this many workgroups and
        fold them in a second launch: 1 to 32. ``None`` picks it from the
        token, head and key counts.
      backend:           ``"opus"`` or ``None``.

    Returns:
      ``out``.
    """
    _check_backend("mla_sparse_prefill", backend, ("opus",))
    return _mla_sparse_prefill_routed(
        q,
        unified_kv,
        kv_indices_prefix,
        kv_indptr_prefix,
        kv,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        softmax_scale,
        out,
        num_kv_splits,
    )


def _mla_sparse_prefill_v4_fake(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    unified_kv_nope: torch.Tensor,
    unified_kv_rope: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv_nope: torch.Tensor,
    kv_rope: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    out: torch.Tensor | None = None,
    num_kv_splits: int | None = None,
    backend: str | None = None,
) -> torch.Tensor:
    if out is not None:
        return out
    t, h, _ = q_nope.shape
    return torch.empty((t, h, 512), dtype=torch.bfloat16, device=q_nope.device)


def _v4_auto_tries_asm(
    q_nope: torch.Tensor, attn_sink: torch.Tensor | None, num_kv_splits: int | None
) -> bool:
    """Whether the default backend choice of v4 tries asm before opus."""
    return (
        num_kv_splits in (None, 1)
        and attn_sink is not None
        and get_gfx_runtime() == "gfx1250"
        and q_nope.size(1) == _ASM_HEADS
    )


# Routed below the backend pin, as `mla_sparse_prefill_v41` is. The native body
# keeps the default choice between asm and opus.
@_route(op="mla_sparse_prefill_v4", version=1)
def _mla_sparse_prefill_v4_routed(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    unified_kv_nope: torch.Tensor,
    unified_kv_rope: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv_nope: torch.Tensor,
    kv_rope: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    out: torch.Tensor | None = None,
    num_kv_splits: int | None = None,
) -> torch.Tensor:
    """MLA v4 sparse prefill, below the backend pin.

    Shapes and meanings are those of :func:`mla_sparse_prefill_v4`, minus its
    ``backend`` argument. The second argument is ``q_rope``, the bf16 RoPE
    part of the query: ``mla_sparse_prefill_v41`` has the same arity, and its
    second argument is ``q_scale``. ``out`` is written in place when given and
    returned either way, so a provider returns what it wrote.
    """
    args = (
        q_nope,
        q_rope,
        unified_kv_nope,
        unified_kv_rope,
        kv_indices_prefix,
        kv_indptr_prefix,
        kv_nope,
        kv_rope,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        softmax_scale,
        out,
    )
    if _v4_auto_tries_asm(q_nope, attn_sink, num_kv_splits):
        try:
            return _asm_sparse_prefill_v4(*args)
        except RuntimeError as e:  # asm is stricter about dtypes and shapes than opus
            _warn_asm_fallback(str(e))
    return _opus_sparse_prefill_v4(*args, num_kv_splits)


@torch_compile_guard(mutates_args=["out"], gen_fake=_mla_sparse_prefill_v4_fake)
def mla_sparse_prefill_v4(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    unified_kv_nope: torch.Tensor,
    unified_kv_rope: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv_nope: torch.Tensor,
    kv_rope: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    out: torch.Tensor | None = None,
    num_kv_splits: int | None = None,
    backend: str | None = None,
) -> torch.Tensor:
    """MLA sparse prefill over the v4 layout: NoPE rows holding their own E8M0
    scales, plus bf16 RoPE. Supported NoPE dtypes: fp8.

    Args:
      q_nope:            ``[T, H, 512]`` NoPE (fp8: 448 values, 14 E8M0 scales, pad).
      q_rope:            ``[T, H, 64]`` bf16.
      unified_kv_nope:   ``[total_pages, 512]`` prefix NoPE source, as ``q_nope``.
      unified_kv_rope:   ``[total_pages, 64]`` bf16 prefix RoPE source.
      kv_indices_prefix: ``[total_prefix]`` int32 row indices into the prefix
        sources, concatenated per token.
      kv_indptr_prefix:  ``[T+1]`` int32 CSR row pointers.
      kv_nope:           ``[total_tokens, 512]`` extend NoPE source, as ``q_nope``.
      kv_rope:           ``[total_tokens, 64]`` bf16 extend RoPE source.
      kv_indices_extend: ``[total_extend]`` int32 row indices into the extend
        sources, concatenated per token.
      kv_indptr_extend:  ``[T+1]`` int32 CSR row pointers.
      attn_sink:         ``[H]`` fp32 per-head softmax-denom bias, or ``None``
        for no sink (opus; ``None`` makes the default backend opus).
      softmax_scale:     float scalar applied to the QK^T scores.
      out:               Optional ``[T, H, 512]`` bf16 output; allocated if ``None``.
      num_kv_splits:     as in :func:`mla_sparse_prefill` (opus only).
      backend:           ``"asm"``, ``"opus"`` or ``None``. Enabled plugins are
        tried first only with ``None``; they do not receive this native pin.

    Returns:
      ``out``.
    """
    _check_backend("mla_sparse_prefill_v4", backend, ("asm", "opus"))
    args = (
        q_nope,
        q_rope,
        unified_kv_nope,
        unified_kv_rope,
        kv_indices_prefix,
        kv_indptr_prefix,
        kv_nope,
        kv_rope,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        softmax_scale,
        out,
    )
    if backend is None:
        return _mla_sparse_prefill_v4_routed(*args, num_kv_splits)
    if backend == "asm":
        if num_kv_splits not in (None, 1):
            raise RuntimeError("the asm backend has no split-K")
        return _asm_sparse_prefill_v4(*args)
    return _opus_sparse_prefill_v4(*args, num_kv_splits)


def _mla_sparse_prefill_v41_fake(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    unified_kv: torch.Tensor,
    unified_kv_scale: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv: torch.Tensor,
    kv_scale: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    out: torch.Tensor | None = None,
    num_kv_splits: int | None = None,
    backend: str | None = None,
) -> torch.Tensor:
    if out is not None:
        return out
    t, h, _ = q.shape
    return torch.empty((t, h, 512), dtype=torch.bfloat16, device=q.device)


# Routed below the backend pin, as `mla_sparse_prefill` is. `backend` picks
# which implementation AITER runs -- a question the dispatcher settles before
# the op begins. A provider has its own kernel, not a choice of AITER's, so a
# contract carrying the pin would have it decline every call that passes one.
#
# Version 2: v1 was this signature WITH `backend` in it. A v1 provider was
# built for fifteen arguments and a v2 call offers fourteen, so v1 is not
# superseded -- the arity check rejecting it is the correct outcome.
def _mla_sparse_prefill_v41_contract_fake(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    unified_kv: torch.Tensor,
    unified_kv_scale: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv: torch.Tensor,
    kv_scale: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    num_kv_splits: int | None = None,
) -> torch.Tensor:
    """The tensor the v3 contract returns, shaped but not filled.

    Allocating rather than handing back an argument is the whole reason v3
    carries no output buffer: see :func:`mla_sparse_prefill_v41`.
    """
    t, h, _ = q.shape
    return torch.empty((t, h, 512), dtype=torch.bfloat16, device=q.device)


# v3 drops the ``out=`` buffer v2 carried. The older version stays acceptable:
# the only change is removing an OPTIONAL output buffer, so a v2 provider handed
# a v3 call simply sees ``out=None`` and allocates -- which is v3's semantics
# exactly. (`rmsnorm` v1 was left out of its own supersedes for the opposite
# reason: a v1 kernel handed a v2 call writes the caller's INPUT.)
@_route(
    op="mla_sparse_prefill_v41",
    version=3,
    supersedes={2: "a later aiter release"},
    fake=_mla_sparse_prefill_v41_contract_fake,
    mutates_args=[],
)
def _mla_sparse_prefill_v41_routed(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    unified_kv: torch.Tensor,
    unified_kv_scale: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv: torch.Tensor,
    kv_scale: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    num_kv_splits: int | None = None,
) -> torch.Tensor:
    """MLA v4.1 sparse prefill, below the backend pin.

    Shapes and meanings are those of :func:`mla_sparse_prefill_v41`, minus its
    ``backend`` argument.

    Returns a newly allocated ``[T, H, 512]`` bf16 tensor. It writes through
    none of its arguments: a provider serving this contract must allocate its
    result too, and a caller that wants the result in a buffer it owns passes
    ``out=`` to :func:`mla_sparse_prefill_v41`, which does not route.
    """
    return _opus_sparse_prefill_v41(
        q,
        q_scale,
        unified_kv,
        unified_kv_scale,
        kv_indices_prefix,
        kv_indptr_prefix,
        kv,
        kv_scale,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        softmax_scale,
        None,
        num_kv_splits,
    )


@torch_compile_guard(mutates_args=["out"], gen_fake=_mla_sparse_prefill_v41_fake)
def mla_sparse_prefill_v41(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    unified_kv: torch.Tensor,
    unified_kv_scale: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv: torch.Tensor,
    kv_scale: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    out: torch.Tensor | None = None,
    num_kv_splits: int | None = None,
    backend: str | None = None,
) -> torch.Tensor:
    """MLA v4.1 sparse prefill: rows of 512 values with separate E8M0 scales (uint8
    or fp8_e8m0, one per 32 values). Same argument order as
    :func:`mla_sparse_prefill_v4`, with the RoPE tensors replaced by the scales.
    Supported (q, unified_kv, kv) dtypes: (fp8, fp8, fp8) on gfx950 and gfx1250, and
    (fp8, fp4x2, fp8) on gfx950 (opus), with an NVFP4
    prefix source: e2m1 pairs (fp4x2 or uint8, the even value in the low nibble)
    with an e4m3 scale (fp8 or uint8) per 16 values. The separate
    _asm_sparse_prefill_v41 entry consumes unrotated BF16 Q plus coefficients
    and positions and returns FP8 output and scales; it is not a backend of
    this FP8-Q/BF16-O contract. Its CO is no longer compatible with the old
    120B launch interface. CSR indices define all visibility, including
    causal masks.

    Args:
      q:                 ``[T, H, 512]`` query.
      q_scale:           ``[T, H, 16]`` scales of ``q``.
      unified_kv:        ``[total_pages, 512]`` prefix KV source, or
        ``[total_pages, 256]`` if NVFP4.
      unified_kv_scale:  ``[total_pages, 16]`` scales of ``unified_kv``, or
        ``[total_pages, 32]`` if NVFP4.
      kv_indices_prefix: ``[total_prefix]`` int32 row indices into the prefix
        source, concatenated per token.
      kv_indptr_prefix:  ``[T+1]`` int32 CSR row pointers.
      kv:                ``[total_tokens, 512]`` extend KV source.
      kv_scale:          ``[total_tokens, 16]`` scales of ``kv``.
      kv_indices_extend: ``[total_extend]`` int32 row indices into the extend
        source, concatenated per token.
      kv_indptr_extend:  ``[T+1]`` int32 CSR row pointers.
      attn_sink:         ``[H]`` fp32 per-head softmax-denom bias, or ``None``
        for no sink.
      softmax_scale:     float scalar applied to the QK^T scores.
      out:               Optional ``[T, H, 512]`` bf16 output buffer; allocated
        if ``None``.
      num_kv_splits:     opus: as in :func:`mla_sparse_prefill`; on gfx1250,
        2, 4, 8 or 16 fold in the same launch.
      backend:           "opus" or None. The historical "asm" pin raises a
        migration error: use _asm_sparse_prefill_v41 for the fused Q/O ABI.
        Plugin routing and preallocated output behavior retain this function's
        FP8-Q/BF16-O contract.

    Returns:
      ``out`` (``[T, H, 512]`` bf16).
    """
    _check_backend("mla_sparse_prefill_v41", backend, ("asm", "opus"))

    def native_fallback(*native_args, **native_kwargs):
        selected = backend
        if selected is None:
            selected = get_mla_sparse_prefill_v41_backend(
                q.device,
                tuple(q.shape),
                unified_kv_dtype=unified_kv.dtype,
                softmax_scale=softmax_scale,
                q_dtype=q.dtype,
                q_scale_dtype=q_scale.dtype,
                unified_kv_scale_dtype=unified_kv_scale.dtype,
                kv_dtype=kv.dtype,
                kv_scale_dtype=kv_scale.dtype,
                layout=_v41_tensor_layout(
                    q, q_scale, unified_kv, unified_kv_scale, kv, kv_scale
                ),
            )
            if selected is None:
                raise RuntimeError(
                    "mla_sparse_prefill_v41: no native backend supports the "
                    "requested device, shape, quantized dtypes, layout and scale"
                )
        if selected == "asm":
            raise RuntimeError(
                "mla_sparse_prefill_v41: ASM now consumes raw BF16 q_nope, "
                "cos/sin and int64 positions and returns (FP8 out, E8M0 bytes); "
                "call _asm_sparse_prefill_v41 with the 144B Q/O interface"
            )
        return _opus_sparse_prefill_v41(*native_args, **native_kwargs)

    # `out` is a pre-allocated output buffer, and passing it bypasses routing.
    # The reason is a schema one rather than a policy one: with a buffer this op
    # RETURNS the tensor it was given, while the schema a custom op is registered
    # under declares that its results do not alias its inputs. `opcheck` reports
    # the contradiction, and under compile both ways of resolving it are wrong --
    # a fake that allocates leaves the caller's buffer UNWRITTEN while still
    # returning the right value, with nothing to say so.
    #
    # The v3 contract leaves the buffer out instead of picking a side. A provider
    # serves the allocating form only; the buffered form runs AITER's own kernel,
    # which is what naming the buffer asked for.
    if out is not None:
        return native_fallback(
            q,
            q_scale,
            unified_kv,
            unified_kv_scale,
            kv_indices_prefix,
            kv_indptr_prefix,
            kv,
            kv_scale,
            kv_indices_extend,
            kv_indptr_extend,
            attn_sink,
            softmax_scale,
            out,
            num_kv_splits,
        )

    # The v3 contract args, which carry no output buffer. The implementations
    # beneath still take one positionally, so the fallback puts `None` back in
    # that slot rather than forwarding this tuple as-is -- forwarding it would
    # slide `num_kv_splits` into `out`'s position.
    args = (
        q,
        q_scale,
        unified_kv,
        unified_kv_scale,
        kv_indices_prefix,
        kv_indptr_prefix,
        kv,
        kv_scale,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        softmax_scale,
        num_kv_splits,
    )

    def contract_fallback(
        q_,
        q_scale_,
        unified_kv_,
        unified_kv_scale_,
        kv_indices_prefix_,
        kv_indptr_prefix_,
        kv_,
        kv_scale_,
        kv_indices_extend_,
        kv_indptr_extend_,
        attn_sink_,
        softmax_scale_,
        num_kv_splits_=None,
    ):
        return native_fallback(
            q_,
            q_scale_,
            unified_kv_,
            unified_kv_scale_,
            kv_indices_prefix_,
            kv_indptr_prefix_,
            kv_,
            kv_scale_,
            kv_indices_extend_,
            kv_indptr_extend_,
            attn_sink_,
            softmax_scale_,
            None,
            num_kv_splits_,
        )

    operation = _mla_sparse_prefill_v41_routed.__aiter_plugin_op__
    registered = _plugin._routed_ops[operation.name]
    return _plugin._dispatch(
        operation, registered.canonicalize, contract_fallback, args, {}
    )


__all__ = [
    "_asm_sparse_prefill_v41",
    "get_mla_sparse_prefill_v41_backend",
    "mla_sparse_prefill",
    "mla_sparse_prefill_fp8_asm",
    "mla_sparse_prefill_fp8_asm_fwd",
    "mla_sparse_prefill_v4",
    "mla_sparse_prefill_v41",
]
