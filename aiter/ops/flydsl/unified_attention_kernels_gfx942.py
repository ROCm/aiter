# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL fp8 unified-attention backend for gfx942.

Adapts ``kernels/unified_attention_fp8_gfx942.py`` to ``unified_attention``'s calling
convention. Dispatch returns ``None`` for configs it can't serve or cedes, and
the caller falls through to Triton unchanged.

Served: Gemma-4's full and sliding layer shapes at TP1, causal paged
attention, plain (unshuffled) FP8 E4M3FNUZ K/V with page 32/64,
per-tensor fp32 descales and bf16 output.

One launch serves a varlen batch: multi-token sequences run as prefill tiles,
one-token sequences as KV splits merged by a combine launch. All-decode
batches use a decode-only build, which writes the output itself at one split.
A lone multi-token sequence that cannot fill the GPU splits its KV range,
merged by a prefill combine.

A query row that sees no key, because its sequence has fewer keys than its
causal position needs (including zero keys), is written as zeros.
"""

from __future__ import annotations

import itertools
import operator
from functools import cache

import torch
from flydsl.runtime.device import get_rocm_arch

from aiter.jit.utils.chip_info import get_gfx_runtime_for_device

from .kernels.tensor_shim import _run_compiled
from .kernels.unified_attention_fp8_gfx942 import (
    build_unified_attention_fp8_gfx942_combine_module,
    build_unified_attention_fp8_gfx942_module,
    plan_num_kv_splits,
    plan_prefill_splits,
    prefill_block_k,
    prefill_block_q,
)

__all__ = ["flydsl_unified_attention"]

_FP8_DTYPE = torch.float8_e4m3fnuz
_HEAD_DIMS = (256, 512)
_PAGE_SIZES = (32, 64)
# (query heads, KV heads, head dim, inclusive window keys). Keep automatic
# dispatch on the shapes covered by correctness, performance and AOT evidence.
_GEMMA4_SHAPES = {
    (32, 4, 512, None),
    (32, 16, 256, 1024),
}
# Cache layouts AOT prebuilds: "plain" is one contiguous
# [blocks, page, kv_heads, head_dim] cache per tensor; "vllm" is vLLM's K and
# V views of one [blocks, kv_heads, page, 2 * head_dim] cache.
KV_LAYOUTS = ("plain", "vllm")


def kv_layout_strides(layout, page_size, num_kv_heads, head_dim):
    """(page, token, head) element strides that K and V share in a layout."""
    if layout == "plain":
        return (page_size * num_kv_heads * head_dim, num_kv_heads * head_dim, head_dim)
    return (
        num_kv_heads * page_size * 2 * head_dim,
        2 * head_dim,
        page_size * 2 * head_dim,
    )


@cache
def _device_arch(device_index: int) -> str:
    return get_gfx_runtime_for_device(device_index)


def _compile_target() -> str:
    """The arch FlyDSL compiles every kernel of this process for: FLYDSL_GPU_ARCH
    or HSA_OVERRIDE_GFX_VERSION, else the first GPU ROCm lists; "" for none."""
    try:
        return get_rocm_arch().split(":", 1)[0]
    except RuntimeError:
        return ""


def is_flydsl_available(device_index: int) -> bool:
    """The kernel is built for gfx942 only: the device and FlyDSL's compile
    target must both be gfx942."""
    return _device_arch(device_index) == "gfx942" and _compile_target() == "gfx942"


def _device_index(device: torch.device) -> int:
    return torch.cuda.current_device() if device.index is None else device.index


@cache
def _num_cus(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _window_keys(window_size):
    """Inclusive key window, None for full attention, or False if unsupported."""
    left, right = window_size
    if left < 0 and right < 0:
        return None
    if left >= 0 and right in (0, -1):
        return left + 1
    return False


def _dispatch_mode_ok(causal, window_size, block_table, shuffled_kv_cache, skip_reduce):
    """Causal, paged, plain KV layout, no right window; skip_reduce asks for a
    Triton output layout this kernel does not write."""
    return (
        bool(causal)
        and _window_keys(window_size) is not False
        and block_table is not None
        and not shuffled_kv_cache
        and not skip_reduce
    )


def _page_geometry_ok(block_size) -> bool:
    return block_size in _PAGE_SIZES


def _dtypes_ok(q, k, v, out, cu_seqlens_q, seqused_k, block_table) -> bool:
    """FNUZ fp8 QKV, bf16 output, int32 index tensors."""
    return (
        q.dtype == _FP8_DTYPE
        and k.dtype == _FP8_DTYPE
        and v.dtype == _FP8_DTYPE
        and out.dtype == torch.bfloat16
        and cu_seqlens_q.dtype == torch.int32
        and seqused_k.dtype == torch.int32
        and block_table.dtype == torch.int32
    )


def _descales_ok(q_descale, k_descale, v_descale) -> bool:
    """Per-tensor fp32 descales; numel()==1 admits the 0-dim scalars vLLM
    passes, which _as_1d_descale widens."""
    return all(
        d is not None and d.dtype == torch.float32 and d.numel() == 1
        for d in (q_descale, k_descale, v_descale)
    )


def _devices_ok(q, *tensors) -> bool:
    """Every kernel input is a CUDA tensor on Q's device."""
    return q.is_cuda and all(
        isinstance(t, torch.Tensor) and t.is_cuda and t.device == q.device
        for t in tensors
    )


def _as_1d_descale(d):
    """FlyDSL needs the one-element descale as rank one with unit stride, which
    reshape keeps from neither an expanded scalar nor a strided slice."""
    return d.as_strided((1,), (1,))


def _dense(t):
    """A contiguous ``t`` as a view with the strides of a new tensor of its shape.

    PyTorch counts a size-1 dimension as contiguous whatever its stride; FlyDSL
    keys a kernel on each tensor's first unit-stride dimension and needs one.
    """
    if 1 not in t.shape or not t.is_contiguous():
        return t
    strides = tuple(
        itertools.accumulate(reversed(t.shape[1:]), operator.mul, initial=1)
    )[::-1]
    return t if t.stride() == strides else t.as_strided(t.shape, strides)


def _geometry_ok(
    q,
    k,
    v,
    out,
    num_kv_heads,
    block_size,
    num_queries_per_kv,
    cu_seqlens_q,
    block_table,
    num_seqs,
) -> bool:
    """Head dim the kernel is built for; the GQA group divides the 16 MFMA
    rows a wave owns; cu_seqlens covers every sequence. A sequence without
    keys reads physical page 0 and block-table column 0, so neither may be
    empty."""
    if (
        q.dim() != 3
        or k.dim() != 4
        or v.shape != k.shape
        or out.shape != q.shape
        or cu_seqlens_q.dim() != 1
        or block_table.dim() != 2
    ):
        return False
    _, num_query_heads, head_size = q.shape
    return (
        head_size in _HEAD_DIMS
        and k.shape[0] > 0
        and tuple(k.shape[1:]) == (block_size, num_kv_heads, head_size)
        and num_query_heads == num_kv_heads * num_queries_per_kv
        and num_queries_per_kv > 0
        and 16 % num_queries_per_kv == 0
        and cu_seqlens_q.numel() == num_seqs + 1
        and num_seqs > 0
        and block_table.shape[0] >= num_seqs
        and block_table.shape[1] > 0
    )


def _strides_ok(q, k, v, out, cu_seqlens_q, seqused_k, block_table) -> bool:
    """Contiguous Q and O. K and V may be strided views of one cache (vLLM)
    with a unit head-dim stride; their other strides are compiled in. The
    Q/K/V vector loads and the head-512 combine's output stores promise
    16-byte alignment to LLVM. Prefill K/V loads add a 32-bit offset within
    the page to a 64-bit page base, so a page must span less than 4 GiB."""
    return (
        q.is_contiguous()
        and out.is_contiguous()
        and cu_seqlens_q.is_contiguous()
        and seqused_k.dim() == 1
        and seqused_k.is_contiguous()
        and k.stride(3) == 1
        and v.stride(3) == 1
        and all(stride % 16 == 0 for stride in k.stride()[:3])
        and all(stride % 16 == 0 for stride in v.stride()[:3])
        and all((t.shape[1] - 1) * t.stride(1) + t.shape[3] < 1 << 32 for t in (k, v))
        and block_table.stride(1) == 1
        and all(t.data_ptr() % 16 == 0 for t in (q, k, v, out))
        and all(t.data_ptr() % 4 == 0 for t in (cu_seqlens_q, seqused_k, block_table))
    )


def _run_only() -> bool:
    """FLYDSL_RUNTIME_RUN_ONLY as FlyDSL's own parser reads it.

    ``flydsl.utils.env`` is not a stable API in FlyDSL 0.5.5, which has no
    stable accessor for this option; recheck this read when the pin moves.
    """
    from flydsl.utils import env

    return env.runtime.run_only


def _prebuilt_ok(k, v, block_table, num_kv_heads, block_size) -> bool:
    """FLYDSL_RUNTIME_RUN_ONLY=1 loads prebuilt kernels and never compiles,
    so serve only the K/V strides AOT enumerates and, as in its calls, a
    block table whose row stride as launched is not 1: FlyDSL keys a tensor on
    its first unit-stride dimension. Others go to Triton."""
    if not _run_only():
        return True
    strides = k.stride()[:3] + v.stride()[:3]
    return _dense(block_table).stride(0) != 1 and any(
        strides == 2 * kv_layout_strides(layout, block_size, num_kv_heads, k.shape[3])
        for layout in KV_LAYOUTS
    )


def _gemma4_shape_ok(q, num_kv_heads, window_size) -> bool:
    """Only the Gemma-4 TP1 layer shapes: 32 query heads over 4 KV heads at
    head dim 512 with full attention, and over 16 KV heads at head dim 256
    with a 1024-key window."""
    window = _window_keys(window_size)
    return (q.shape[1], num_kv_heads, q.shape[2], window) in _GEMMA4_SHAPES


def _no_unsupported_features(
    softcap, alibi_slopes, qq_bias, q_scales, output_scale, sinks
) -> bool:
    """Features the kernel has no path for; declining beats silently dropping."""
    return (
        not softcap
        and alibi_slopes is None
        and qq_bias is None
        and q_scales is None
        and output_scale is None
        and sinks is None
    )


def _supported(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    causal,
    window_size,
    block_table,
    softcap,
    q_descale,
    k_descale,
    v_descale,
    num_kv_heads,
    block_size,
    num_queries_per_kv,
    num_seqs,
    q_scales,
    alibi_slopes,
    output_scale,
    qq_bias,
    sinks,
    shuffled_kv_cache,
    skip_reduce,
) -> bool:
    """Whether this exact configuration can be served."""
    if not _devices_ok(
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        seqused_k,
        block_table,
        q_descale,
        k_descale,
        v_descale,
    ):
        return False
    if not is_flydsl_available(_device_index(q.device)):
        return False
    return (
        _dispatch_mode_ok(
            causal, window_size, block_table, shuffled_kv_cache, skip_reduce
        )
        and _page_geometry_ok(block_size)
        and _dtypes_ok(q, k, v, out, cu_seqlens_q, seqused_k, block_table)
        and _descales_ok(q_descale, k_descale, v_descale)
        and _gemma4_shape_ok(q, num_kv_heads, window_size)
        and _geometry_ok(
            q,
            k,
            v,
            out,
            num_kv_heads,
            block_size,
            num_queries_per_kv,
            cu_seqlens_q,
            block_table,
            num_seqs,
        )
        and _no_unsupported_features(
            softcap, alibi_slopes, qq_bias, q_scales, output_scale, sinks
        )
        and _strides_ok(q, k, v, out, cu_seqlens_q, seqused_k, block_table)
        and _prebuilt_ok(k, v, block_table, num_kv_heads, block_size)
    )


def _cede_to_triton(
    head_size,
    max_seqlen_q,
    num_seqs,
    max_seqlen_k,
    block_size=None,
    window=None,
) -> bool:
    """Keep measured FlyDSL loss regions on the tuned Triton implementation."""
    if max_seqlen_q == 1:
        if head_size == 512:
            # Tiny decode is launch-latency bound; page 64 has no measured
            # margin past 256 sequences.
            return num_seqs * max_seqlen_k <= 2048 or (
                block_size == 64 and num_seqs > 256
            )
        # Triton's sliding decode is as fast or faster past 47 sequences at page
        # 32 and past 57 at page 64.
        return window is not None and num_seqs > (47 if block_size == 32 else 57)
    if num_seqs == 1:
        # A lone chunk over at least four cached tiles splits its KV range and
        # wins. A short fresh prefill is latency bound: Triton's lighter
        # prologue wins through 256 tokens at head 512 and 384 at head 256.
        prefix = max_seqlen_k - max_seqlen_q
        if window is not None:
            prefix = min(prefix, window - 1)
        short = 384 if head_size == 256 else 256
        return max_seqlen_q <= short and prefix < 4 * prefill_block_k(head_size)
    # A mixed batch cannot split a chunk's KV range, so a short chunk walks its
    # prefix alone. Triton is as fast or faster through 128 queries at head
    # 512, and at head 256 through 512 on page 32 and 256 on larger pages.
    if head_size == 512:
        return max_seqlen_q <= 128
    return max_seqlen_q <= (512 if block_size == 32 else 256)


def _as_i8(t: torch.Tensor) -> torch.Tensor:
    """fp8 buffers are passed to FlyDSL as int8 views."""
    return t.view(torch.int8) if t.dtype == _FP8_DTYPE else t


def _workspace(device, numel):
    """fp32 split partials, allocated per call: a shared buffer regrown later
    would leave earlier captured graphs with a freed pointer."""
    return torch.empty(numel, device=device, dtype=torch.float32)


def _launch_key(device, tensors):
    """What a compiled launcher is specialized on: the device, and each tensor's
    dtype, rank and first unit-stride axis; sizes and other strides stay dynamic."""
    return device.index, tuple(
        (t.dtype, t.ndim, next((i for i, s in enumerate(t.stride()) if s == 1), -1))
        for t in tensors
    )


# Whether this process asked for the warm-up of these kernels (or needs none).
_warmed_up = False


def _warm_up() -> None:
    """No build prebuilds these kernels, and they have no AOT cache: the first
    launch of a process runs the replay that compiles the served shapes into
    FlyDSL's cache (``aiter.aot.flydsl.unified_attention_gfx942``), so each
    key then only traces. Not settled under ``COMPILE_ONLY``: a later launch
    asks. Not run under ``FLYDSL_RUNTIME_RUN_ONLY=1``, whose replay would build
    nothing: each launch then loads its kernel or raises."""
    global _warmed_up
    if _run_only():
        return
    from aiter.aot.flydsl.aot_warm_up import warm_up_module

    _warmed_up = warm_up_module("unified_attention_gfx942") is not None


def _launch(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    max_seqlen_q,
    seqused_k,
    max_seqlen_k,
    softmax_scale,
    window,
    block_table,
    q_descale,
    k_descale,
    v_descale,
    num_kv_heads,
    block_size,
    num_seqs,
    num_kv_splits=None,
    num_prefill_splits=None,
):
    """Launch a call that passed _supported. window is the inclusive key count
    or None; num_kv_splits and num_prefill_splits force the decode and the
    lone-sequence KV split counts."""
    if not _warmed_up:
        _warm_up()
    num_tokens, num_query_heads, head_size = q.shape
    # max_seqlen_q is an upper bound under graph capture. For a lone sequence
    # the packed token count reveals an actual one-token decode without a
    # device read; otherwise treating it as a prefill leaves its row unwritten.
    decode_only = max_seqlen_q == 1 or (num_seqs == 1 and num_tokens == 1)
    # A lone multi-token sequence has no decode slots or decode combine, and
    # may split its KV range instead.
    lone_prefill = not decode_only and num_seqs == 1
    # Triton's q-block count: an upper bound on any batch's prefill tiles.
    tile_slots = (
        0
        if decode_only
        else num_tokens // prefill_block_q(num_query_heads, num_kv_heads) + num_seqs
    )
    psplits = 1
    if lone_prefill:
        psplits = num_prefill_splits or plan_prefill_splits(
            max_seqlen_q,
            max_seqlen_k,
            num_tokens,
            num_query_heads,
            num_kv_heads,
            window,
            head_size,
            _num_cus(q.device.index),
        )
    splits = num_kv_splits or plan_num_kv_splits(
        num_seqs,
        max_seqlen_k,
        num_kv_heads,
        window,
        head_size,
        decode_only=decode_only,
        num_cus=_num_cus(q.device.index),
    )
    # Each decode wave runs one split; the unified kernel has four per workgroup.
    waves = 1 if decode_only else 4
    groups = (splits + waves - 1) // waves
    # A one-split decode-only launch writes the output itself.
    direct = decode_only and groups == 1
    decode_slots = 0 if lone_prefill else num_seqs * groups
    stream = torch.cuda.current_stream(q.device)
    if lone_prefill:
        partials = num_tokens * num_query_heads * psplits if psplits > 1 else 0
    elif direct:
        partials = 0
    else:
        partials = num_seqs * num_query_heads * groups * waves
    workspace = _workspace(q.device, max(4, partials * (head_size + 4)))
    with torch.cuda.device(q.device):
        kernel = build_unified_attention_fp8_gfx942_module(
            head_size,
            num_query_heads,
            num_kv_heads,
            window,
            block_size,
            k.stride()[:3] + v.stride()[:3],
            decode_only=decode_only,
        )
        dense_out, table = _dense(out), _dense(block_table)
        tensors = (
            _as_i8(_dense(q)),
            _as_i8(k),
            _as_i8(v),
            dense_out,
            workspace,
            cu_seqlens_q,
            _dense(seqused_k),
            table,
            _as_1d_descale(q_descale),
            _as_1d_descale(k_descale),
            _as_1d_descale(v_descale),
        )
        _run_compiled(
            kernel,
            *tensors,
            num_seqs,
            tile_slots,
            psplits,
            groups,
            # Binary-search steps over cu_seqlens_q's num_seqs + 1 entries.
            (num_seqs - 1).bit_length(),
            table.stride(0),
            float(softmax_scale),
            tile_slots * psplits + decode_slots,
            stream,
            specialization_key=_launch_key(q.device, tensors),
        )
        combine_tensors = (workspace, dense_out, cu_seqlens_q)
        if psplits > 1:
            combine = build_unified_attention_fp8_gfx942_combine_module(
                head_size, num_query_heads, prefill=True
            )
            _run_compiled(
                combine,
                *combine_tensors,
                num_tokens,
                psplits,
                stream,
                specialization_key=_launch_key(q.device, combine_tensors),
            )
        elif not lone_prefill and not direct:
            combine = build_unified_attention_fp8_gfx942_combine_module(
                head_size, num_query_heads
            )
            _run_compiled(
                combine,
                *combine_tensors,
                num_seqs,
                groups * waves,
                stream,
                specialization_key=_launch_key(q.device, combine_tensors),
            )
    return out


def flydsl_unified_attention(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    max_seqlen_q,
    seqused_k,
    max_seqlen_k,
    softmax_scale,
    causal,
    window_size,
    block_table,
    softcap,
    q_descale,
    k_descale,
    v_descale,
    q_scales=None,
    alibi_slopes=None,
    output_scale=None,
    qq_bias=None,
    sinks=None,
    shuffled_kv_cache=False,
    skip_reduce=False,
):
    """Run unified attention on the FlyDSL fp8 gfx942 kernel.

    Parameters mirror ``unified_attention``; max_seqlen_q and max_seqlen_k are
    host integers bounding every sequence. Returns ``out`` (written in place),
    or ``None`` to fall through to Triton.
    """
    # Only the plain [blocks, page, kv_heads, head_dim] cache is served.
    if shuffled_kv_cache or q.dim() != 3 or k.dim() != 4:
        return None
    _, block_size, num_kv_heads, _ = k.shape
    num_query_heads = q.shape[1]
    if num_kv_heads <= 0 or num_query_heads % num_kv_heads:
        return None
    num_queries_per_kv = num_query_heads // num_kv_heads
    num_seqs = len(seqused_k)
    if not _supported(
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        seqused_k,
        causal,
        window_size,
        block_table,
        softcap,
        q_descale,
        k_descale,
        v_descale,
        num_kv_heads,
        block_size,
        num_queries_per_kv,
        num_seqs,
        q_scales,
        alibi_slopes,
        output_scale,
        qq_bias,
        sinks,
        shuffled_kv_cache,
        skip_reduce,
    ):
        return None
    # Nothing to write, and _launch's split planners divide by the token count.
    if q.shape[0] == 0:
        return out
    window = _window_keys(window_size)
    # A graph-capture bound may exceed the lone sequence's actual query length.
    # Normalize the only host-observable case so routing and launch agree.
    if num_seqs == 1 and q.shape[0] == 1:
        max_seqlen_q = 1
    if _cede_to_triton(
        q.shape[-1],
        max_seqlen_q,
        num_seqs,
        max_seqlen_k,
        block_size,
        window,
    ):
        return None
    return _launch(
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        max_seqlen_q,
        seqused_k,
        max_seqlen_k,
        softmax_scale,
        window,
        block_table,
        q_descale,
        k_descale,
        v_descale,
        num_kv_heads,
        block_size,
        num_seqs,
    )
