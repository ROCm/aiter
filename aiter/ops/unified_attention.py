# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Route unified attention between FlyDSL, Triton/Gluon and explicit HIP backends."""

import functools
import math
import os

import torch

from ..jit.utils.chip_info import get_cu_num_device, get_gfx_runtime_for_device

# Causal packed-GQA calls (group 4/8/16) launch one workgroup per KV head and
# compact q-block slot, with no KV split. Below this many workgroups per CU the
# Triton/Gluon kernel is faster (gfx950: 1.02-2.6x slower below it, mostly
# 0.70-0.90x at or above it). Known residual: Hq/Hkv 8/1 at one 8k prefill
# launches 513 workgroups (2.0 per CU on 256 CUs) and is about 1.15-1.2x Gluon;
# no workgroup-count, imbalance or tile-count threshold separates it without
# misrouting other cells.
_FLYDSL_MIN_WGS_PER_CU = 2


@functools.lru_cache(maxsize=16)
def _device_info(index: int) -> tuple[str, int]:
    return get_gfx_runtime_for_device(index), get_cu_num_device(index)


def _device_of(q) -> tuple[str, int]:
    index = q.device.index
    return _device_info(torch.cuda.current_device() if index is None else index)


def _fp8_extend_may_serve(q, k, out, window_size) -> bool:
    """Cheap subset of the fp8_extend gate: calls that route there when the fmha
    gate declines (D64, or a sliding window) with fp8 KV and bf16 out."""
    return (
        k.dtype == torch.float8_e4m3fn
        and out.dtype == torch.bfloat16
        and k.dim() == 4
        and (q.shape[-1] == 64 or window_size != (-1, -1))
    )


def _flydsl_may_serve(q, k, out, causal, window_size, max_seqlen_q, seqused_k) -> bool:
    """Host-only pre-check for auto routing, before FlyDSL is imported.

    FlyDSL serves only fp8 e4m3fn on gfx950, so every other call skips it here.
    The D128 gate declines a causal batch that may hold decode rows; the
    fp8_extend route serves them (AITER_FLYDSL_FP8_EXTEND_DECODE_ROWS=0 opts out).
    """
    if not q.is_cuda or q.dtype != torch.float8_e4m3fn or q.dim() != 3:
        return False
    if _device_of(q)[0] != "gfx950":
        return False
    if q.shape[-1] == 64:
        # Muse D64 fp8_extend serves mixed batches (q_len 1 rows included)
        # and sliding-window verify; it has no decode-row decline rule.
        return True
    if not causal or max_seqlen_q == 1:
        return True
    # One length-1 row caps the total at (B - 1) * max_seqlen_q + 1.
    num_seqs = seqused_k.shape[0]
    if num_seqs == 1 or q.shape[0] > (num_seqs - 1) * max_seqlen_q + 1:
        return True
    return (
        _fp8_extend_may_serve(q, k, out, window_size)
        and os.environ.get("AITER_FLYDSL_FP8_EXTEND_DECODE_ROWS", "1") != "0"
    )


def _flydsl_fills_device(
    workgroups, q, k, causal, window_size, max_seqlen_q, seqused_k
) -> bool:
    """Auto routing's occupancy rule, given the adapter's ``packed_bn64_workgroups``.

    Non-causal calls have no Triton/Gluon path and always run FlyDSL; causal
    decode follows AITER_UNIFIED_ATTN_PA_DECODE instead. The occupancy rule is
    the D128 packed-BN64 rule; Muse D64 calls use the fp8_extend path and are
    not gated by it.
    """
    # The packed-BN64 workgroup count models the D128 fmha launch, which serves full
    # attention only. D64 and windowed calls reach the fp8_extend kernel, whose
    # launch it does not describe.
    if not causal or max_seqlen_q == 1 or q.shape[-1] != 128 or window_size != (-1, -1):
        return True
    if q.dim() == 3 and q.shape[-1] == 64:
        return True
    num_kv_heads = k.shape[1] if k.dim() == 5 else k.shape[2]
    wgs = workgroups(q.shape[0], q.shape[1], num_kv_heads, seqused_k.shape[0])
    # None: not a packed-GQA call; the occupancy rule does not apply.
    return wgs is None or wgs >= _FLYDSL_MIN_WGS_PER_CU * _device_of(q)[1]


def _pa_decode_env() -> bool | None:
    """Parse AITER_UNIFIED_ATTN_PA_DECODE once for every consumer.

    True for "1", False for any other value, None when unset. The router sends
    auto causal decode to FlyDSL only on True; the FlyDSL decode route is disabled
    on False.
    """
    raw = os.environ.get("AITER_UNIFIED_ATTN_PA_DECODE")
    return None if raw is None else raw == "1"


def _hip_output_rows_disjoint(out: torch.Tensor) -> bool:
    """Accept padded or permuted rows only when each stride covers the inner span."""
    if out.is_contiguous():
        return True
    span = 1
    for stride, size in sorted(zip(out.stride(), out.shape, strict=True)):
        if size > 1:
            if stride < span:
                return False
            span += (size - 1) * stride
    return True


def _hip_paged_prefill_call_ok(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    block_table,
    causal,
    softmax_scale,
    window_size,
    softcap,
    extras_unset: bool,
) -> bool:
    """Whether the gfx1201 HIP paged prefill kernel takes this call unchanged."""
    if not extras_unset or q.dim() != 3 or k.dim() != 4 or out is None:
        return False
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16:
        return False
    from aiter.ops.paged_prefill_gfx1201 import (
        _metadata_error,
        paged_prefill_gfx1201_supported,
    )

    if _metadata_error(q, cu_seqlens_q, seqused_k, block_table) is not None:
        return False

    return paged_prefill_gfx1201_supported(
        q,
        k,
        v,
        out=out,
        causal=causal,
        softmax_scale=softmax_scale,
        window_size=window_size,
        softcap=softcap,
    )


def unified_attention(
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
    # Optional tensor for sinks
    sinks=None,
    shuffled_kv_cache: bool | None = None,
    skip_reduce: bool = False,
    # backend
    backend: str | None = None,  # "triton" | "gluon" | "flydsl" | "hip"
    # Triton/Gluon-only arguments, appended so existing positional calls keep working.
    equal_seqlen_q: bool = False,
    attn_work: int | None = None,
    force_fp8_pv_on_fp4_kv_cache: bool = False,
    output_gate: torch.Tensor | None = None,
    output_rows: torch.Tensor | None = None,
    bidirectional_query_block: bool = False,
    output_gate_norm_eps: float | None = None,
    segments: int | None = None,
    partials=None,
):
    """Compute paged variable-length scaled dot-product attention into ``out``.

    ``q``/``out`` are [tokens, query_heads, head_dim]. Linear K/V are
    [blocks, page_size, kv_heads, head_dim]; shuffled K/V use the vectorized
    rank-5 layouts. ``cu_seqlens_q`` contains cumulative query offsets,
    ``seqused_k`` contains KV lengths, and ``block_table`` maps logical pages.
    ``max_seqlen_q``/``max_seqlen_k`` bound lengths; ``softmax_scale`` scales
    QK logits, and ``q_descale``/``k_descale``/``v_descale`` dequantize FP8.

    ``causal`` selects bottom-right masking; ``window_size`` selects the
    attention window. Optional scales, biases, softcap, sinks, and
    ``skip_reduce`` are backend-dependent. ``shuffled_kv_cache=None`` infers
    the layout; False with rank-5 K raises ValueError.

    ``backend=None`` tries FlyDSL then Triton/Gluon, except that causal decode
    (max_seqlen_q == 1) goes straight to Triton/Gluon unless
    AITER_UNIFIED_ATTN_PA_DECODE=1, and so do causal full-attention packed-GQA
    prefills launching fewer than two FlyDSL workgroups per CU; explicit ``"flydsl"`` raises RuntimeError when
    declined. ``"triton"``/``"gluon"`` bypass FlyDSL. The Triton/Gluon fallback
    supports causal attention only. Explicit ``backend="hip"`` runs the gfx1201
    HIP paged prefill kernel for causal
    BF16 calls with head size 128, power-of-two pages >= 32, INT32 or INT64
    ``cu_seqlens_q``, INT32 ``seqused_k`` and ``block_table``, a positive finite
    ``softmax_scale`` (or None for the default) and no optional features;
    explicit ``"hip"`` raises RuntimeError otherwise. Returns ``out``
    written in place; with
    ``skip_reduce`` the fallback may instead return unreduced segment buffers.

    FlyDSL contract: q/k/v are float8_e4m3fn and the three descales are float32
    per-tensor values: one element, a 0-dim scalar, or one scalar broadcast with
    ``expand``. Q/out are contiguous with equal row stride; the block table is
    int32 with stride-1 last dim; K/V use the shuffled layout or a linear one
    whose last dim is contiguous, with K and V sharing 16-byte-aligned
    page/token/head strides (e.g. K|V packed in one page). Two kernels serve it:

    - head_dim 128, full attention: out is bf16/f16. Pages hold 64 tokens, or 16
      or 32 on a linear cache with GQA group 4, 8 or 16.
    - fp8_extend (gfx950, causal, linear cache): head_dim 64, or head_dim 128 with
      a sliding window (-1, -1) or (w - 1, 0) with w <= 2048. out is bf16. GQA
      group 1, 2, 4, 8, 16 or 32. Pages hold 16 tokens or a multiple of 32.
      Mixed batches with length-1 rows are served and split over KV;
      AITER_FLYDSL_FP8_EXTEND_DECODE_ROWS=0 declines them (they then go to
      Triton/Gluon under ``backend=None``). AITER_FLYDSL_FP8_EXTEND_EXP_FREE=1
      selects an exp-free softmax variant (arXiv:2611.09225). Pure decode (max_seqlen_q == 1) is not
      served by this kernel.

    Table entries past a sequence's pages may hold anything (e.g. -1 padding).
    AOT covers bf16 and f16 outputs for Hkv=4 with GQA group 4, 8 and 16 on the
    shuffled layout and on the dense and vLLM K|V-packed linear layouts (causal
    and non-causal; decode calls share the prefill keys), and causal K|V-packed
    16- and 32-token pages for (Hkv, group) (8, 4), (4, 8), (4, 16) and (1, 8).
    Other shapes JIT-compile on first call; under FLYDSL_RUNTIME_RUN_ONLY=1 other
    strided or 16/32-token caches decline and other shapes raise on a cache miss.
    The Triton/Gluon fallback reads one value of each descale, so per-head
    descales are not supported on either backend.

    Triton/Gluon-only arguments: ``equal_seqlen_q`` (every sequence has query
    length ``max_seqlen_q``), ``attn_work`` (host-computed causal query-key pair
    count, used only by the gfx1250 router), ``force_fp8_pv_on_fp4_kv_cache``
    (NVFP4 KV cache: run PV as an FP8 WMMA), ``output_gate`` (multiply ``out`` by
    ``sigmoid(output_gate)``, [tokens, query_heads * head_dim_v]) and
    ``output_rows`` ([R] int32/int64 token indices; ``out`` has R rows). All five
    are forwarded to Triton/Gluon. FlyDSL implements none of the last three, so
    when any is set auto routing uses Triton/Gluon and ``backend="flydsl"``
    raises RuntimeError. ``equal_seqlen_q`` and ``attn_work`` do not affect routing.
    ``output_gate_norm_eps`` (> 0, together with ``output_gate``) selects the
    FlyDSL Muse head-RMSNorm x sigmoid epilogue (D64 bf16) and is validated
    before routing; a declined call raises RuntimeError rather than falling
    through to a Triton path with different semantics.

    ``segments`` (1..8) and ``partials=(O, M, L, max_segments)`` are the FlyDSL
    Muse D64 split-KV interface (rank-5 shuffled page 16/64 KV only). Passing
    either for other shapes raises ValueError. ``partials`` is used only with
    an active split: an auto-selected or explicit ``segments=1`` combined with
    ``partials`` raises ValueError, and buffers must cover
    ``tokens * heads * max_segments`` (O also * 64) float32 elements. Split
    calls with auto segments allocate a persistent per-(device, stream, heads)
    workspace; CUDA graph capture requires warming that same stream/geometry
    outside capture, otherwise capture raises RuntimeError instead of falling
    back to another backend.

    ``bidirectional_query_block=True`` keeps the causal or sliding left context
    of each query row. It also makes all keys in that request's current query
    block visible to every row. Neither FlyDSL nor HIP supports this mode.

    Decode (max_seqlen_q == 1) runs on the fmha kernel as 1-token rows, or on
    FlyDSL pa_decode once ``pa_decode`` sets ``SUPPORTS_FP8_QUERY``. In that
    pa_decode route a captured call requires workspace capacity prepared outside
    capture on the same stream and head geometry; otherwise it falls back to
    Triton/Gluon with a one-time warning (``backend="flydsl"`` raises instead).
    Each captured call records a planner refresh, so sequence lengths may change
    between replays. Calls and graph replays sharing workspace must not overlap.
    """
    if backend is not None:
        backend = backend.lower()
    if backend not in (None, "flydsl", "triton", "gluon", "hip"):
        raise ValueError(
            f"Unknown backend '{backend}', must be None, 'triton', 'gluon', 'flydsl' or 'hip'"
        )

    # Normalize the cache layout once so every backend sees the same flag. A
    # rank-5 cache is the shuffled layout; an explicit False contradicts it.
    if k.dim() == 5:
        if shuffled_kv_cache is False:
            raise ValueError("shuffled_kv_cache=False contradicts a rank-5 KV cache")
        shuffled_kv_cache = True
    else:
        shuffled_kv_cache = bool(shuffled_kv_cache)

    # Muse output gate requires the norm epsilon explicitly: a bare
    # output_gate is the plain-sigmoid Triton epilogue, while the FlyDSL Muse
    # path implements head RMSNorm(eps) x sigmoid and needs both together.
    if output_gate_norm_eps is not None:
        if output_gate is None:
            raise ValueError("output_gate_norm_eps requires output_gate")
        if output_rows is not None:
            raise ValueError("output_rows is not supported with output_gate_norm_eps")
        try:
            eps = float(output_gate_norm_eps)
        except (TypeError, ValueError) as error:
            raise ValueError("output_gate_norm_eps must be a number") from error
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError("output_gate_norm_eps must be positive and finite")
        if q.dim() != 3 or q.shape[-1] != 64:
            raise ValueError("output_gate_norm_eps requires head_size 64")
        if out.dtype != torch.bfloat16:
            raise ValueError("output_gate_norm_eps requires bfloat16 output")
        if (
            not isinstance(output_gate, torch.Tensor)
            or output_gate.dtype != torch.bfloat16
            or output_gate.dim() != 2
            or output_gate.stride(1) != 1
            or tuple(output_gate.shape) != (q.shape[0], q.shape[1] * q.shape[2])
            or int(output_gate.stride(0)) < int(output_gate.shape[1])
        ):
            raise ValueError(
                "output_gate must be bf16 [tokens, heads*64] with unit "
                "last-dim stride and row stride >= row width"
            )
        if output_gate.device != q.device:
            raise ValueError("output_gate must be on the same device as q")
        if not q.is_cuda or _device_of(q)[0] != "gfx950":
            raise RuntimeError("output_gate_norm_eps requires a gfx950 CUDA device")
    norm_gate = output_gate_norm_eps is not None
    if segments is not None and (
        isinstance(segments, bool)
        or not isinstance(segments, int)
        or segments < 1
        or segments > 8
    ):
        raise ValueError("segments must be an integer in [1, 8]")
    split_feature = segments is not None or partials is not None
    if segments == 1 and partials is not None:
        raise ValueError("segments=1 cannot be combined with partials")
    if split_feature:  # noqa: SIM102
        if (
            q.dim() != 3
            or q.shape[-1] != 64
            or k.dim() != 5
            or v.dim() != 5
            or int(k.shape[3]) not in (16, 64)
        ):
            raise ValueError(
                "segments/partials are only supported for FlyDSL Muse D64 "
                "rank-5 shuffled KV (page 16/64)"
            )
    if backend in ("triton", "gluon", "hip") and (norm_gate or split_feature):
        raise RuntimeError(
            "output_gate_norm_eps/segments/partials are only supported by the "
            "FlyDSL backend"
        )

    if backend == "hip":
        extras_unset = (
            q_scales is None
            and alibi_slopes is None
            and output_scale is None
            and qq_bias is None
            and sinks is None
            and q_descale is None
            and k_descale is None
            and v_descale is None
            and not shuffled_kv_cache
            and not skip_reduce
            and not force_fp8_pv_on_fp4_kv_cache
            and output_gate is None
            and output_rows is None
            and not bidirectional_query_block
        )
        if not _hip_paged_prefill_call_ok(
            q,
            k,
            v,
            out,
            cu_seqlens_q,
            seqused_k,
            block_table,
            causal,
            softmax_scale,
            window_size,
            softcap,
            extras_unset,
        ):
            raise RuntimeError(
                "HIP unified_attention backend supports gfx1201 causal BF16 paged "
                "prefill with head size 128, power-of-two pages >= 32, 16-byte "
                "aligned rows, INT32 or INT64 cu_seqlens_q, INT32 seqused_k and "
                "block_table on the query device, and a positive finite softmax_scale only"
            )
        from aiter.ops.paged_prefill_gfx1201 import paged_prefill_gfx1201

        return paged_prefill_gfx1201(
            q,
            k,
            v,
            cu_seqlens_q,
            seqused_k,
            block_table,
            out,
            softmax_scale=softmax_scale,
        )

    # Auto causal decode goes to the Triton/Gluon kernel: paired A/B showed FlyDSL
    # pa_decode slower on 33/35 uniform cells (up to 1.98x), and no sync-free host
    # quantity separates the skew batches where it wins (max_seqlen_k, num_seqs and
    # table width are identical to the uniform cells). Non-causal decode has no
    # Triton path, so it stays on FlyDSL. backend="flydsl" or
    # AITER_UNIFIED_ATTN_PA_DECODE=1 sends causal decode to FlyDSL as well.
    auto_decode_to_triton = (
        backend is None
        and max_seqlen_q == 1
        and causal
        and _pa_decode_env() is not True
    )

    # FlyDSL has no plain-sigmoid gate, row-select epilogue or FP8-PV-on-FP4
    # path; the Muse norm gate (output_gate + output_gate_norm_eps) is handled
    # by the D64 fp8_extend path.
    flydsl_unsupported = [
        name
        for name, used in (
            ("output_gate", output_gate is not None and not norm_gate),
            ("output_rows", output_rows is not None),
            ("force_fp8_pv_on_fp4_kv_cache", force_fp8_pv_on_fp4_kv_cache),
            ("bidirectional_query_block", bidirectional_query_block),
        )
        if used
    ]
    if backend == "flydsl" and flydsl_unsupported:
        raise RuntimeError(
            "FlyDSL unified_attention backend does not support "
            + ", ".join(flydsl_unsupported)
        )

    unified_attention_flydsl = None
    if (
        backend == "flydsl"
        or norm_gate
        or split_feature
        or (
            backend is None
            and not auto_decode_to_triton
            and _flydsl_may_serve(
                q, k, out, causal, window_size, max_seqlen_q, seqused_k
            )
        )
    ) and not flydsl_unsupported:
        # FlyDSL is absent in AITER_TRITON_ONLY and Windows installs, where this
        # op ran Triton; only an explicit backend="flydsl" may fail on it.
        try:
            from aiter.ops.flydsl.unified_attention import unified_attention_flydsl
            from aiter.ops.flydsl.unified_attention_kernels import (
                packed_bn64_workgroups,
            )
        except ModuleNotFoundError as e:
            if e.name != "flydsl" or backend == "flydsl":
                raise
        else:
            if backend is None and not _flydsl_fills_device(
                packed_bn64_workgroups,
                q,
                k,
                causal,
                window_size,
                max_seqlen_q,
                seqused_k,
            ):
                unified_attention_flydsl = None
    if unified_attention_flydsl is not None:
        flydsl_out = unified_attention_flydsl(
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
            q_scales=q_scales,
            alibi_slopes=alibi_slopes,
            output_scale=output_scale,
            qq_bias=qq_bias,
            sinks=sinks,
            shuffled_kv_cache=shuffled_kv_cache,
            skip_reduce=skip_reduce,
            output_gate=output_gate,
            output_gate_norm_eps=output_gate_norm_eps,
            segments=segments,
            partials=partials,
        )
        if flydsl_out is not None:
            return flydsl_out
        if backend == "flydsl":
            raise RuntimeError(
                "FlyDSL unified_attention backend is unavailable or does not support this configuration"
            )

    # The Triton/Gluon fallback has no head-RMSNorm gate: failing loudly beats
    # silently dropping the norm-gate semantic.
    if norm_gate or split_feature:
        raise RuntimeError(
            "FlyDSL declined a call with output_gate_norm_eps/segments/"
            "partials; the Triton/Gluon fallback does not support these "
            "semantics"
        )

    # Explicit raise, not Triton's `assert causal`, which `python -O` strips and
    # which would then apply causal masking to a non-causal call.
    if not causal:
        raise ValueError(
            "FlyDSL declined this non-causal unified_attention call and the Triton "
            "fallback only supports causal attention"
        )

    from aiter.ops.triton.attention.unified_attention import (
        unified_attention as _triton_unified_attention,
    )

    result = _triton_unified_attention(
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
        q_scales=q_scales,
        alibi_slopes=alibi_slopes,
        output_scale=output_scale,
        qq_bias=qq_bias,
        sinks=sinks,
        shuffled_kv_cache=shuffled_kv_cache,
        skip_reduce=skip_reduce,
        backend=backend,
        equal_seqlen_q=equal_seqlen_q,
        attn_work=attn_work,
        force_fp8_pv_on_fp4_kv_cache=force_fp8_pv_on_fp4_kv_cache,
        output_gate=output_gate,
        output_rows=output_rows,
        bidirectional_query_block=bidirectional_query_block,
    )
    return result
