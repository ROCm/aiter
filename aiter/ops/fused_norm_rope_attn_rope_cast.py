# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Fused optional Q RMSNorm, RoPE, sparse attention, inverse RoPE and MXFP8 on gfx950."""

import math
from functools import lru_cache

import torch

from ..jit.core import compile_ops
from ..jit.utils.chip_info import get_gfx_runtime, get_gfx_runtime_for_device

# The ctypes ABI follows these signatures positionally. Keep argument order in
# sync with csrc/kernels/mla/fused_norm_rope_attn_rope_cast/fused_norm_rope_attn_rope_cast.cu.
MD_NAME = "module_fused_norm_rope_attn_rope_cast"

__all__ = [
    "FusedAttentionTailPlan",
    "fused_norm_rope_attn_rope_cast",
    "fused_norm_rope_attn_rope_cast_bf16",
    "is_fused_norm_rope_attn_rope_cast_supported",
]


@lru_cache(maxsize=64)
def _gfx_runtime_for_index(index):
    return get_gfx_runtime_for_device(index)


def is_fused_norm_rope_attn_rope_cast_supported(
    num_heads: int = 16,
    head_dim: int = 512,
    *,
    q_dtype: torch.dtype = torch.bfloat16,
    cos_dtype: torch.dtype = torch.bfloat16,
    sin_dtype: torch.dtype = torch.bfloat16,
    rope_dim: int = 64,
    backend: str | None = None,
    arch: str | None = None,
    device: torch.device | int | None = None,
) -> bool:
    """Query the two-source MXFP8 entry's shape/dtype/architecture support.

    This is the capability predicate used by
    :func:`fused_norm_rope_attn_rope_cast`, not the BF16-KV entry. It does not
    compile or launch a kernel, allocate tensors, or inspect tensor contents.
    A true result still requires the documented MXFP8 KV/scale layouts, CSR,
    strides, alignment, buffer ownership and finite-value contracts.

    ``rope_dim`` counts rotary channels, twice the cos/sin table width.
    Explicit ``arch`` supports offline queries without a GPU. Otherwise use
    the selected Torch device (the current device by default), independent of
    build-time GPU_ARCHS. No available ROCm device returns False; device-query
    errors propagate rather than hiding a broken runtime.
    """
    if (
        num_heads not in (16, 32, 64, 128)
        or head_dim != 512
        or q_dtype != torch.bfloat16
        or cos_dtype != torch.bfloat16
        or sin_dtype != torch.bfloat16
        or rope_dim != 64
        or backend not in (None, "opus")
    ):
        return False
    if arch is None:
        if torch.version.hip is None or not torch.cuda.is_available():
            return False
        # A tensor's indexed GPU has a fixed architecture. An implicit device
        # follows the caller's current GPU on each query.
        if (
            isinstance(device, torch.device)
            and device.type == "cuda"
            and device.index is not None
        ):
            arch = _gfx_runtime_for_index(device.index)
        else:
            arch = get_gfx_runtime_for_device(device)
    return arch == "gfx950"


@compile_ops(MD_NAME, ffi_type="ctypes")
def _fused_norm_rope_attn_rope_cast_bf16_fwd(
    q: torch.Tensor,
    pool: torch.Tensor,
    prefix: torch.Tensor,
    prefix_indptr: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    out: torch.Tensor,
    out_scale: torch.Tensor,
    max_logits: torch.Tensor | None,
    lse: torch.Tensor,
    extend_kv: torch.Tensor | None,
    extend: torch.Tensor | None,
    extend_indptr: torch.Tensor | None,
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    q_is_rotated: bool,
    q_norm: bool = False,
    norm_eps: float = 1e-6,
) -> None:
    """Write caller-allocated outputs; see :func:`fused_norm_rope_attn_rope_cast_bf16`."""


def fused_norm_rope_attn_rope_cast_bf16(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    indptr: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    *,
    extend_kv: torch.Tensor | None = None,
    extend: torch.Tensor | None = None,
    extend_indptr: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    q_is_rotated: bool = True,
    out: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    q_norm: bool = False,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(out, out_scale, lse)`` in one kernel launch.

    ``q`` is contiguous BF16 ``[T,H,512]``, H in {8,16,32,64,128}, in
    ordinary head-major layout. Set ``q_is_rotated=False`` to apply forward
    RoPE to its final 64 channels. KV rows must already have RoPE applied.

    Set ``q_norm=True, q_is_rotated=False`` to apply unweighted RMSNorm
    over each Q head's 512 channels before RoPE. The reduction uses FP32:
    ``q / sqrt(mean(q**2) + norm_eps)``, rounded to BF16 before RoPE.
    ``norm_eps`` defaults to 1e-6 and must be positive, finite and normal
    in FP32. FP32 reduction order can change BF16 rounding at boundaries;
    norm need not be bitwise identical to a separate RMSNorm implementation.
    Norm is disabled by default and cannot be used with already rotated Q. KV is not normalized by this entry.

    ``kv`` is BF16 [S,512] or [S,1,512], already rotated. ``indices`` is a
    flat int32 row-index buffer with int32 CSR ``indptr[T+1]``. Negative and
    out-of-range indices are masked. The singleton-head view is zero-copy.
    Values are read directly from the supplied BF16 cache.

    Optional ``extend_kv[S,512]`` is BF16 with int32 ``extend`` row indices
    and ``extend_indptr[T+1]`` CSR. Invalid row indices are masked. All three
    tensors must be supplied together. CSR pointers must be monotonic and
    in [0, capacity], with at most 1,073,741,567 indices per source; positions (int32/int64 [T]) must be in [0,P).
    ``cos``/``sin`` are BF16 [P,32], using adjacent-pair RoPE.

    Outputs are E4M3FN ``[T,H/8,4096]``, E8M0 ``[T,H/8,128]``, and FP32
    LSE ``[T,H]``. Attention is rounded to BF16 before inverse RoPE and
    MXFP8 quantization. ``attn_sink[H]`` (FP32) enters only the softmax
    denominator; LSE excludes it. Empty rows return zero output and +inf LSE.

    Q and selected KV values must be finite; sink may also be -inf. All
    tensors must be contiguous on q.device. Q, extend_kv and out
    need 16-byte alignment. Output buffers must not overlap inputs or one
    another. Warm up before graph capture and reuse preallocated outputs.
    This entry does not allocate a rearrangement or intermediate KV tensor.
    """
    kv = _bf16_kv_rows(kv)
    if not isinstance(q, torch.Tensor) or q.device.type != "cuda" or q.ndim != 3:
        raise ValueError("q must be a GPU tensor [T,H,512]")
    t, h, d = q.shape
    if h not in (8, 16, 32, 64, 128) or d != 512:
        raise ValueError("Supported H=8/16/32/64/128 and D=512")
    if get_gfx_runtime() != "gfx950":
        raise ValueError("fused_norm_rope_attn_rope_cast_bf16 requires gfx950")
    norm_eps = float(norm_eps)
    if (
        not math.isfinite(norm_eps)
        or not torch.finfo(torch.float32).tiny
        <= norm_eps
        <= torch.finfo(torch.float32).max
    ):
        raise ValueError("norm_eps must be positive, finite and normal in float32")
    if q_norm and q_is_rotated:
        raise ValueError("q_norm requires raw BF16 Q and q_is_rotated=False")
    scale = 512**-0.5 if softmax_scale is None else float(softmax_scale)
    if not math.isfinite(scale) or not 0 < scale <= torch.finfo(torch.float32).max:
        raise ValueError("softmax_scale must be positive and finite in float32")

    def buffer(x, dtype, shape):
        if x is None:
            return torch.empty(shape, dtype=dtype, device=q.device)
        if x.dtype != dtype:
            raise ValueError(f"output must have dtype {dtype}")
        return x

    out = buffer(out, torch.float8_e4m3fn, (t, h // 8, 4096))
    out_scale = buffer(out_scale, torch.float8_e8m0fnu, (t, h // 8, 128))
    lse = buffer(lse, torch.float32, (t, h))
    _fused_norm_rope_attn_rope_cast_bf16_fwd(
        q,
        kv,
        indices,
        indptr,
        cos,
        sin,
        positions,
        out,
        out_scale,
        None,
        lse,
        extend_kv,
        extend,
        extend_indptr,
        attn_sink,
        scale,
        q_is_rotated,
        q_norm,
        norm_eps,
    )
    return out, out_scale, lse


# KV planes, CSR and prepared work records are read-only during forward.
_FP8_FORWARD_WRITES = [
    "out",
    "out_scale",
    "max_logits",
    "lse",
    "workspace",
    "split_flags",
]


@compile_ops(MD_NAME, ffi_type="ctypes", mutates_args=_FP8_FORWARD_WRITES)
def _fused_norm_rope_attn_rope_cast_fwd(
    q: torch.Tensor,
    unified_kv: torch.Tensor,
    unified_kv_scale: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv: torch.Tensor | None,
    kv_scale: torch.Tensor | None,
    kv_indices_extend: torch.Tensor | None,
    kv_indptr_extend: torch.Tensor | None,
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    out: torch.Tensor,
    out_scale: torch.Tensor,
    max_logits: torch.Tensor | None,
    lse: torch.Tensor | None,
    q_is_rotated: bool,
    q_norm: bool,
    norm_eps: float,
    num_splits: int = 1,
    workspace: torch.Tensor | None = None,
    split_flags: torch.Tensor | None = None,
) -> None:
    """Write outputs for the two-source FP8 interface, optionally with split-KV."""


@compile_ops(MD_NAME, ffi_type="ctypes", mutates_args=_FP8_FORWARD_WRITES)
def _fused_norm_rope_attn_rope_cast_planned_fwd(
    q: torch.Tensor,
    unified_kv: torch.Tensor,
    unified_kv_scale: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv: torch.Tensor | None,
    kv_scale: torch.Tensor | None,
    kv_indices_extend: torch.Tensor | None,
    kv_indptr_extend: torch.Tensor | None,
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    out: torch.Tensor,
    out_scale: torch.Tensor,
    max_logits: torch.Tensor | None,
    lse: torch.Tensor | None,
    q_is_rotated: bool,
    q_norm: bool,
    norm_eps: float,
    num_splits: int = 1,
    workspace: torch.Tensor | None = None,
    split_flags: torch.Tensor | None = None,
    plan: torch.Tensor | None = None,
) -> None:
    """Write outputs for the two-source FP8 interface, optionally with split-KV."""


@compile_ops(MD_NAME, ffi_type="ctypes", mutates_args=["plan"])
def _prepare_h64_tail_plan(
    prefix: torch.Tensor, extend: torch.Tensor, plan: torch.Tensor
) -> None:
    """Fill preallocated work offsets and records from the two live CSR ranges."""


@compile_ops(MD_NAME, ffi_type="ctypes")
def _h64_tail_plan_field(tokens: int, field: int) -> int:
    """Read the native route's split count, metadata words or partial rows."""


# The route depends only on the captured token count. Resolve it on the host
# during tracing and specialize each graph to that count.
@lru_cache(maxsize=768)
@torch.compiler.assume_constant_result
def _h64_tail_plan_layout(tokens):
    return tuple(_h64_tail_plan_field(tokens, field) for field in range(3))


@lru_cache(maxsize=768)
@torch.compiler.assume_constant_result
@compile_ops(MD_NAME, ffi_type="ctypes")
def _wide_decode_geometry(
    heads: int,
    tokens: int,
    prefix: int,
    extend: int,
    rows: int,
    pv: int,
    ps: int,
    ev: int,
    es: int,
) -> int:
    """Native wide-cache decode policy on host-visible sizes and row strides."""


@lru_cache(maxsize=128)
@torch.compiler.assume_constant_result
@compile_ops(MD_NAME, ffi_type="ctypes")
def _wide_decode_min_rows(pv: int, ps: int, ev: int, es: int) -> int:
    """Minimum wide pool height for these row strides, or zero if unsupported."""


def _supports_wide_decode(q, pool, ring, prefix, extend):
    for planes in (pool, ring):
        if not isinstance(planes, tuple) or len(planes) != 2:
            return False
        values, scales = planes
        if not isinstance(values, torch.Tensor) or not isinstance(scales, torch.Tensor):
            return False
        if (
            values.ndim != 2
            or values.shape[1] != 512
            or values.shape[0] > 0x7FFFFFFF
            or scales.shape != (values.shape[0], 16)
            or values.stride(1) != 1
            or scales.stride(1) != 1
            or values.device != q.device
            or scales.device != q.device
            or values.dtype != torch.float8_e4m3fn
            or scales.dtype not in (torch.uint8, torch.float8_e8m0fnu)
        ):
            return False
        if not torch.compiler.is_compiling() and (
            values.storage_offset() % 4 or scales.storage_offset() % 4
        ):
            return False
    for indices in (prefix, extend):
        if (
            indices is None
            or indices.ndim != 1
            or indices.dtype != torch.int32
            or indices.device != q.device
            or not indices.is_contiguous()
        ):
            return False
    return bool(
        _matches_wide_geometry(q.size(0), prefix.numel(), extend.numel(), *pool, *ring)
    )


def _h32_whole_tile_size(tokens):
    # Cheap symbolic prefilter for the native h32_whole_tile_size policy.
    return 65 <= tokens <= 128


def _matches_wide_geometry(t, prefix, extend, pv, ps, ev, es):
    if prefix != t * 512 or extend != t * 128:
        return False
    if torch.compiler.is_compiling():
        from torch._dynamo.comptime import comptime

        # The native threshold depends only on row strides. Pool height, T
        # and both CSR capacities can vary in the same compiled graph.
        for plane in (pv, ps, ev, es):
            comptime.force_static(plane.stride(0))
    min_rows = _wide_decode_min_rows(
        pv.stride()[0], ps.stride()[0], ev.stride()[0], es.stride()[0]
    )
    return min_rows > 0 and pv.shape[0] >= min_rows


@lru_cache(maxsize=64)
def _h64_query_supported(device, dtype):
    # The caller passes the query tensor's concrete device, including its index.
    return is_fused_norm_rope_attn_rope_cast_supported(
        64, 512, q_dtype=dtype, device=device
    )


class FusedAttentionTailPlan:
    """Prepare GPU work records for H64 decode.

    Supports the H64, 512+128 capacity, two-source gfx950 layout
    at T=257..264 and 513..768. The constructor prepares the initial plan. Update after CSR changes
    on the consumer stream. Layers with identical CSR boundaries can share read-only records. At T=521..640
    a worker completes a whole query before taking its planned tail task. Split plans
    also own mutable partials and require exclusive or serialized execution.
    """

    @staticmethod
    def is_supported(q, pool, ring, prefix, extend):
        """Should a raw fused H64 decode with these MXFP8 sources use a plan?

        The caller owns the ordinary fused-attention contract (raw Q, sink,
        RoPE, two CSR sources, no auxiliary outputs). Supply the same typed views as forward:
        FP8 E4M3FN values and E8M0 or uint8 scales.

        Both fused forward paths require 4-byte-aligned KV plane addresses.
        Eager queries also check the plane offsets. During tracing, this
        predicate assumes alignment. Forward validates the actual addresses.
        """
        if q.ndim != 3 or not q.is_cuda:
            return False
        if torch.compiler.is_compiling():
            torch._dynamo.mark_static(q, 0)
        if q.size(1) != 64 or q.size(2) != 512:
            return False
        if not _h64_query_supported(q.device, q.dtype):
            return False
        if not _h64_tail_plan_layout(q.size(0))[1]:
            return False
        return _supports_wide_decode(q, pool, ring, prefix, extend)

    def __init__(self, kv_indptr_prefix, kv_indptr_extend, *, workspace=None):
        if torch.compiler.is_compiling():
            torch._dynamo.mark_static(kv_indptr_prefix, 0)
        t = self.tokens = kv_indptr_prefix.numel() - 1
        self.splits, words, n = _h64_tail_plan_layout(t)
        if not self.splits:
            raise ValueError("unsupported H64 tail plan size")
        device = self.device = kv_indptr_prefix.device
        self.workspace = None
        self.metadata = torch.empty(words, dtype=torch.int32, device=device)
        if self.splits > 1:
            shape = (n, self.splits, 64, 516)
            if workspace is not None:
                if (
                    workspace.shape != shape
                    or workspace.dtype != torch.float32
                    or workspace.device != device
                    or not workspace.is_contiguous()
                ):
                    raise ValueError("incompatible shared partial workspace")
                self.workspace = workspace
            else:
                self.workspace = torch.empty(shape, dtype=torch.float32, device=device)
        self.update(kv_indptr_prefix, kv_indptr_extend)

    def update(self, kv_indptr_prefix, kv_indptr_extend):
        if (
            kv_indptr_prefix.numel() != self.tokens + 1
            or kv_indptr_extend.numel() != self.tokens + 1
        ):
            raise ValueError("work plan and CSR batch sizes must match")
        _prepare_h64_tail_plan(kv_indptr_prefix, kv_indptr_extend, self.metadata)


# An H64 two-way split whose CTA pairs reduce in-kernel synchronizes each pair
# through zeroed flag words (one 128-byte line per token) that the kernel leaves
# zero. Launches that may run concurrently need separate flags, so the default
# flags belong to a (device, stream): kernels on one stream run in order.
_SPLIT_FLAG_WORDS = 32
_SPLIT_FLAG_TOKENS = 4096
_split_flags_by_stream: dict[tuple[int, int], torch.Tensor] = {}


def _stream_split_flags(device: torch.device, tokens: int) -> torch.Tensor | None:
    if tokens > _SPLIT_FLAG_TOKENS:
        return None
    key = (device.index, torch.cuda.current_stream(device).cuda_stream)
    flags = _split_flags_by_stream.get(key)
    if flags is None:
        # Zeroing inside a graph would repeat on every replay. Until an eager
        # call on this stream allocates them, use the separate reduction.
        if torch.cuda.is_current_stream_capturing():
            return None
        flags = torch.zeros(
            _SPLIT_FLAG_TOKENS * _SPLIT_FLAG_WORDS, dtype=torch.int32, device=device
        )
        _split_flags_by_stream[key] = flags
    return flags


def fused_norm_rope_attn_rope_cast(
    q: torch.Tensor,
    unified_kv: torch.Tensor,
    unified_kv_scale: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv: torch.Tensor | None = None,
    kv_scale: torch.Tensor | None = None,
    kv_indices_extend: torch.Tensor | None = None,
    kv_indptr_extend: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
    softmax_scale: float = 512**-0.5,
    out: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    backend: str | None = None,
    *,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    out_scale: torch.Tensor | None = None,
    q_is_rotated: bool = False,
    q_norm: bool = False,
    norm_eps: float = 1e-6,
    num_splits: int = 0,
    workspace: torch.Tensor | None = None,
    split_flags: torch.Tensor | None = None,
    tail_plan: FusedAttentionTailPlan | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fuse Q preparation, two-source FP8 attention and output RoPE/quantization.

    The KV argument names and CSR semantics follow ``mla_sparse_prefill_v41``.
    Both KV sources contain already rotated FP8 E4M3FN ``[S,512]`` values and
    E8M0 ``[S,16]`` group32 scales. Scales may have E8M0 or uint8 dtype. Each
    source has its own int32 indices and int32 ``[T+1]`` CSR pointers; indices
    address rows of that source. Invalid indices are masked. CSR pointers must
    be monotonic and within their index-buffer capacity. Padding outside the
    live CSR ranges is not read. Each index buffer is limited to 1,073,741,567
    elements. Both sources contribute to one softmax. The caller encodes
    causality and accessible KV rows in the CSR; the operator takes no phase flag.

    Values and scales need unit channel stride and a positive, 4-byte-aligned
    row stride covering their width. Row strides may differ between all four
    views. In particular, ``cache[:, :512]`` and ``cache[:, 512:]`` from a
    contiguous ``[S,528]`` byte cache are consumed directly, without copies,
    index concatenation or a dequantized KV workspace. Empty sources are valid;
    omit all four extend arguments together to use the prefix alone.

    ``q`` is contiguous BF16 ``[T,H,512]``, H16/H32/H64/H128, in head-major
    layout. Forward RoPE and group32 Q quantization are fused. Set
    ``q_is_rotated=True`` only if forward RoPE was already applied to BF16 Q.
    Set ``q_norm=True`` for unweighted per-head RMSNorm before RoPE. Norm
    uses FP32 reduction with ``norm_eps`` and rounds to BF16 before RoPE;
    it requires ``q_is_rotated=False``. KV is never normalized.

    ``cos``/``sin`` are contiguous BF16 ``[P,32]`` tables for adjacent-pair
    RoPE of the final 64 channels. ``positions`` is contiguous int32/int64
    ``[T]``, with values in [0,P). ``attn_sink[H]`` is FP32 or None; it enters
    only the softmax denominator. Selected values/scales must be finite, and
    sink may also be -inf. ``backend`` accepts None or "opus" on gfx950.

    Returns ``(out, out_scale, lse)``. Unlike the attention-only
    entry, out is E4M3FN ``[T,H/8,4096]`` after BF16 attention rounding,
    inverse RoPE and group32 quantization; scales are row-layout E8M0
    ``[T,H/8,128]``. Provide ``out``/``out_scale`` to reuse buffers. Optional
    ``lse`` is caller-allocated FP32 ``[T,H]``; when omitted it remains None
    and is not allocated or written. LSE excludes sink; empty rows produce
    zero output and +inf LSE. Requesting LSE can select a general split
    reducer in place of an output-only reducer.

    ``num_splits=0`` automatically chooses a split count for both prefill and
    decode from host-visible batch and index capacities, without reading
    device CSR pointers. Set ``num_splits=1`` to force the single-kernel path.
    Explicit counts 2..32 and caller-supplied workspace are supported for
    either phase. Counts above one launch FP8 partial attention
    followed by FP32 reduction and the fused
    output transform. Q preparation remains fused into each partial kernel.
    Split attention changes FP32 summation order. Sink is applied once during
    reduction; LSE still excludes it.

    Optional ``workspace`` is disjoint, contiguous FP32 ``[T,num_splits,H,516]``
    scratch with opaque contents. It holds partial accumulators, not KV.
    When omitted it is allocated for split attention. For allocation-free
    calls, provide it with an explicit split count. With automatic selection,
    its shape must match the selected count for the current input capacities.
    For raw H64 decode (257..264 queries, no Q norm, sink provided, no LSE
    or max logits), a caller can opt into splitting only the queries after
    256 with num_splits=4 and contiguous FP32 workspace [T-256,4,64,516].
    At T=513..600, use workspace [T-512,num_splits,64,516] to split only the
    queries after 512. Use 8 splits for T=513..520, 4 for T=521..560, and 2
    for T=561..600.
    For H32 under the same raw-Q, sink and no-statistics requirements, use
    num_splits=4 and FP32 workspace [T % 256,4,32,516] to split the final
    T % 256 queries when T > 256 and T % 256 is nonzero.
    These compact paths require separate FP8 prefix/extend rows with data/scale strides
    512/16, a prefix pool larger than 8,388,607 rows, and index capacities
    of 512*T and 128*T respectively. Benchmark on the actual CSR lengths.
    No workspace is used with one split.

    H64 decode with two splits and a full-size workspace can reduce inside
    the attention kernel. Each CTA pair synchronizes through ``split_flags``,
    a zeroed contiguous int32 buffer of at least ``32*T`` elements. The kernel
    leaves the buffer zero for graph replay. Concurrent launches need disjoint
    flags. When flags are omitted and ``48 < T <= 4096``, the first eager call
    using this path on a given device and stream creates its default buffer.
    Capture on a stream without default or explicit flags uses the separate
    reduction. Graphs captured with the same default buffer must replay in
    order. Pass distinct flags for concurrent replay. Both reductions produce
    bitwise identical results.

    Pass a FusedAttentionTailPlan for planned H64 decode on
    gfx950, with separate wide H64 KV planes and T=257..264 or 513..768. The plan stores
    work derived from the two CSR boundaries. Call plan.update after writing
    those boundaries on the consumer stream and before their first consumer.
    Layers reading identical boundaries on that stream can reuse one update.
    Unsplit queries write the final result directly; the reduction handles
    only partial outputs. A plan with partial workspace requires serialized
    use. Omit tail_plan to retain the default dispatch.

    All tensors must be on q.device. Output buffers must be contiguous and
    disjoint from inputs and each other. Warm up before graph capture.
    """
    if backend not in (None, "opus"):
        raise ValueError("backend must be None or 'opus'")
    if not isinstance(q, torch.Tensor) or q.ndim != 3 or q.device.type != "cuda":
        raise ValueError("q must be a GPU tensor [T,H,512]")
    t, h, d = q.shape
    if (
        not isinstance(cos, torch.Tensor)
        or not isinstance(sin, torch.Tensor)
        or cos.ndim != 2
        or sin.shape != cos.shape
    ):
        raise ValueError("cos and sin must have matching [P,32] shapes")
    if not is_fused_norm_rope_attn_rope_cast_supported(
        h,
        d,
        q_dtype=q.dtype,
        cos_dtype=cos.dtype,
        sin_dtype=sin.dtype,
        rope_dim=cos.shape[-1] * 2,
        backend=backend,
        device=q.device,
    ):
        raise ValueError(
            "two-source FP8 attention requires gfx950, H16/H32/H64/H128, "
            "D512, BF16 q/cos/sin dtype and 64 rotary channels"
        )
    if type(num_splits) is not int or not 0 <= num_splits <= 32:
        raise ValueError("num_splits must be an integer in [0,32]")
    if tail_plan is not None:
        if tail_plan.tokens != t:
            raise ValueError("work plan and query batch sizes must match")
        if (
            h != 64
            or tail_plan.device != q.device
            or num_splits not in (0, tail_plan.splits)
        ):
            raise ValueError("incompatible H64 work plan")
        num_splits = tail_plan.splits
        if workspace is None:
            workspace = tail_plan.workspace
        if split_flags is not None:
            raise ValueError("a tail plan cannot be combined with split_flags")
    if num_splits == 0:
        num_splits = 1
        if t:
            prefix_capacity = kv_indices_prefix.numel()
            extend_capacity = (
                kv_indices_extend.numel() if kv_indices_extend is not None else 0
            )
            capacity = prefix_capacity + extend_capacity
            grid = t * ((h + 63) // 64)
            min_rows_per_split = 128 if h == 16 else 256
            work_splits = max(1, capacity // (t * min_rows_per_split))
            if grid <= 32:
                work_splits = max(work_splits, min(4, capacity // (t * 128)))
            if grid <= 4:
                work_splits = max(work_splits, capacity // (t * 128))
            limit = min(32, max(1, 256 // grid), work_splits)
            if h == 16:
                tile_splits = (kv_indices_prefix.numel() + t * 64 - 1) // (t * 64)
                if kv_indices_extend is not None:
                    tile_splits += (kv_indices_extend.numel() + t * 64 - 1) // (t * 64)
                if 1 < tile_splits <= min(16, 256 // grid):
                    limit = tile_splits
                # Long lists amortize a second resident CTA per CU. Avoid extra
                # partials when fewer splits give the same longest tile loop.
                if grid >= 64 and capacity >= t * 2048:
                    limit = min(32, max(1, 512 // grid), work_splits)
                    tiles_per_split = (tile_splits + limit - 1) // limit
                    limit = (tile_splits + tiles_per_split - 1) // tiles_per_split
            # Avoid partial-output traffic on H64 grids that already have
            # enough independent requests for these short lists.
            if h == 64 and t >= 128 and capacity < t * 1024:
                limit = 1
            # Use head tiles to supply parallelism without splitting short lists.
            if (
                h >= 64
                and 96 <= grid <= 128
                and capacity < t * 768
                and kv_indices_prefix.numel() > 0
                and kv_indices_extend is not None
                and kv_indices_extend.numel() > 0
            ):
                limit = 1
            # Two head tiles per query cover these wide-cache decode graphs in one launch.
            if (
                h == 32
                and workspace is None
                and split_flags is None
                and lse is None
                and not q_norm
                and not q_is_rotated
                and _h32_whole_tile_size(t)
                and kv is not None
                and kv_scale is not None
                and kv_indices_extend is not None
                and _matches_wide_geometry(
                    t,
                    prefix_capacity,
                    extend_capacity,
                    unified_kv,
                    unified_kv_scale,
                    kv,
                    kv_scale,
                )
            ):
                limit = 1
            if h == 32 and grid <= 32:
                limit = min(limit, max(1, 128 // grid))
            if h in (16, 32):
                num_splits = limit
            else:
                while num_splits * 2 <= limit:
                    num_splits *= 2
            if h == 64 and num_splits == 4 and t * 512 <= capacity < t * 768:
                tile_rows = t * 64
                tiles = (kv_indices_prefix.numel() + tile_rows - 1) // tile_rows
                if kv_indices_extend is not None:
                    tiles += (kv_indices_extend.numel() + tile_rows - 1) // tile_rows
                # Two KV tiles per split avoid the longer tail of a power-of-two
                # split count. The 32-head grid must stay within the CU budget.
                balanced_splits = (tiles + 1) // 2
                if balanced_splits == 5 and 128 <= t * 2 * balanced_splits <= 256:
                    num_splits = balanced_splits
    if num_splits > 1 and workspace is None:
        workspace = torch.empty(
            (t, num_splits, h, 516), device=q.device, dtype=torch.float32
        )
    if num_splits == 1 and workspace is not None:
        raise ValueError("workspace requires num_splits > 1")
    if (
        tail_plan is None
        and split_flags is None
        and num_splits == 2
        and h == 64
        and t > 48
        and isinstance(workspace, torch.Tensor)
        and workspace.shape == (t, 2, h, 516)
    ):
        split_flags = _stream_split_flags(q.device, t)
    if out is None:
        out = torch.empty((t, h // 8, 4096), device=q.device, dtype=torch.float8_e4m3fn)
    if out_scale is None:
        out_scale = torch.empty(
            (t, h // 8, 128), device=q.device, dtype=torch.float8_e8m0fnu
        )
    elif out_scale.dtype != torch.float8_e8m0fnu:
        raise RuntimeError("out_scale: wrong dtype")

    # Pass encoded E8M0 scales through the native ABI as aliasing byte views.
    if unified_kv_scale.dtype == torch.float8_e8m0fnu:
        unified_kv_scale = unified_kv_scale.view(torch.uint8)
    if kv_scale is not None and kv_scale.dtype == torch.float8_e8m0fnu:
        kv_scale = kv_scale.view(torch.uint8)
    op = (
        _fused_norm_rope_attn_rope_cast_fwd
        if tail_plan is None
        else _fused_norm_rope_attn_rope_cast_planned_fwd
    )
    op(
        q,
        unified_kv,
        unified_kv_scale,
        kv_indices_prefix,
        kv_indptr_prefix,
        kv,
        kv_scale,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        float(softmax_scale),
        cos,
        sin,
        positions,
        out,
        out_scale.view(torch.uint8),
        None,
        lse,
        q_is_rotated,
        q_norm,
        float(norm_eps),
        num_splits,
        workspace,
        split_flags,
        *((tail_plan.metadata,) if tail_plan is not None else ()),
    )
    return out, out_scale, lse


def _bf16_kv_rows(kv):
    if kv.dtype != torch.bfloat16 or not kv.is_contiguous():
        raise ValueError("kv must be contiguous BF16 [S,512] or [S,1,512]")
    if kv.ndim == 3 and kv.shape[1:] == (1, 512):
        kv = kv.view(kv.shape[0], 512)
    if kv.ndim != 2 or kv.shape[1] != 512:
        raise ValueError("kv must be BF16 [S,512] or [S,1,512]")
    return kv
