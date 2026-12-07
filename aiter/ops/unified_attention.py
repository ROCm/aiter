# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Route unified attention between FlyDSL and Triton/Gluon backends."""

import functools
import os

import torch

# Causal packed-GQA calls (group 4/8/16) launch one workgroup per KV head and
# 128 // group query rows, with no KV split. Below this many workgroups per CU
# the Triton/Gluon kernel is faster (gfx950: 1.02-2.6x slower below it, mostly
# 0.70-0.90x at or above it).
_FLYDSL_MIN_WGS_PER_CU = 2
_FLYDSL_PACKED_GROUPS = (4, 8, 16)
_FLYDSL_BLOCK_M = 128


@functools.lru_cache(maxsize=16)
def _device_info(index: int) -> tuple[str, int]:
    props = torch.cuda.get_device_properties(index)
    return props.gcnArchName.split(":")[0], int(props.multi_processor_count)


def _flydsl_auto_worthwhile(q, k, causal, max_seqlen_q, seqused_k) -> bool:
    """Host-only pre-check for auto routing, before FlyDSL's import and full gate.

    FlyDSL serves only fp8 e4m3fn on gfx950, so every other call skips it here.
    Non-causal calls have no Triton/Gluon path and always try FlyDSL; causal
    decode follows AITER_UNIFIED_ATTN_PA_DECODE instead of the occupancy rule.
    """
    if not q.is_cuda or q.dtype != torch.float8_e4m3fn or q.dim() != 3:
        return False
    arch, num_cu = _device_info(q.device.index)
    if arch != "gfx950":
        return False
    if not causal or max_seqlen_q == 1:
        return True
    # FlyDSL's gate declines a causal batch that may hold decode rows: one
    # length-1 row caps the total at (B - 1) * max_seqlen_q + 1.
    num_seqs = seqused_k.shape[0]
    if num_seqs > 1 and q.shape[0] <= (num_seqs - 1) * max_seqlen_q + 1:
        return False
    num_kv_heads = k.shape[1] if k.dim() == 5 else k.shape[2]
    if num_kv_heads <= 0 or q.shape[1] % num_kv_heads:
        return True  # the FlyDSL gate declines it
    group = q.shape[1] // num_kv_heads
    if group not in _FLYDSL_PACKED_GROUPS:
        return True
    if q.shape[2] == 256:
        return True  # measured: FlyDSL beats Gluon 1.09-1.63x at every low-occupancy D256 point
    wgs = num_kv_heads * -(-q.shape[0] // (_FLYDSL_BLOCK_M // group))
    return wgs >= _FLYDSL_MIN_WGS_PER_CU * num_cu


def _pa_decode_env() -> bool | None:
    """Parse AITER_UNIFIED_ATTN_PA_DECODE once for every consumer.

    True for "1", False for any other value, None when unset. The router sends
    auto causal decode to FlyDSL only on True; the FlyDSL decode route is disabled
    on False.
    """
    raw = os.environ.get("AITER_UNIFIED_ATTN_PA_DECODE")
    return None if raw is None else raw == "1"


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
    backend: str | None = None,  # "triton" | "gluon" | "flydsl"
    # Triton/Gluon-only arguments, appended so existing positional calls keep working.
    equal_seqlen_q: bool = False,
    attn_work: int | None = None,
    force_fp8_pv_on_fp4_kv_cache: bool = False,
    output_gate: torch.Tensor | None = None,
    output_rows: torch.Tensor | None = None,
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
    AITER_UNIFIED_ATTN_PA_DECODE=1, and so do causal packed-GQA prefills launching
    fewer than two FlyDSL workgroups per CU; explicit ``"flydsl"`` raises RuntimeError when
    declined. ``"triton"``/``"gluon"`` bypass FlyDSL. The Triton/Gluon fallback
    supports causal attention only. Returns ``out`` written in place; with
    ``skip_reduce`` the fallback may instead return unreduced segment buffers.

    FlyDSL contract: q/k/v are float8_e4m3fn, out is bf16/f16, and the three
    descales are float32 with one element (0-dim is widened to [1]). Q/out are
    contiguous with equal row stride; the block table is int32 with stride-1
    last dim; K/V use the shuffled layout or a linear one whose last dim is
    contiguous, with K and V sharing 16-byte-aligned page/token/head strides
    (e.g. K|V packed in one page). AOT covers the dense linear layout, bf16 and
    f16 outputs for Hkv=4 with GQA group 4, 8 and 16 (both cache layouts, causal
    and non-causal; decode calls share the prefill keys). Other shapes JIT-compile
    on first call, and under FLYDSL_RUNTIME_RUN_ONLY=1 raise on a cache miss.

    Triton/Gluon-only arguments: ``equal_seqlen_q`` (every sequence has query
    length ``max_seqlen_q``), ``attn_work`` (host-computed causal query-key pair
    count, used only by the gfx1250 router), ``force_fp8_pv_on_fp4_kv_cache``
    (NVFP4 KV cache: run PV as an FP8 WMMA), ``output_gate`` (multiply ``out`` by
    ``sigmoid(output_gate)``, [tokens, query_heads * head_dim_v]) and
    ``output_rows`` ([R] int32/int64 token indices; ``out`` has R rows). All five
    are forwarded to Triton/Gluon. FlyDSL implements none of the last three, so
    when any is set auto routing uses Triton/Gluon and ``backend="flydsl"``
    raises RuntimeError. ``equal_seqlen_q`` and ``attn_work`` do not affect routing.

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
    if backend not in (None, "flydsl", "triton", "gluon"):
        raise ValueError(
            f"Unknown backend '{backend}', must be None, 'triton', 'gluon' or 'flydsl'"
        )

    # Normalize the cache layout once so every backend sees the same flag. A
    # rank-5 cache is the shuffled layout; an explicit False contradicts it.
    if k.dim() == 5:
        if shuffled_kv_cache is False:
            raise ValueError("shuffled_kv_cache=False contradicts a rank-5 KV cache")
        shuffled_kv_cache = True
    else:
        shuffled_kv_cache = bool(shuffled_kv_cache)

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

    # FlyDSL has no gate/row-select epilogue and no FP8-PV-on-FP4 path.
    flydsl_unsupported = [
        name
        for name, used in (
            ("output_gate", output_gate is not None),
            ("output_rows", output_rows is not None),
            ("force_fp8_pv_on_fp4_kv_cache", force_fp8_pv_on_fp4_kv_cache),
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
        or (
            backend is None
            and not auto_decode_to_triton
            and _flydsl_auto_worthwhile(q, k, causal, max_seqlen_q, seqused_k)
        )
    ) and not flydsl_unsupported:
        # FlyDSL is absent in AITER_TRITON_ONLY and Windows installs, where this
        # op ran Triton; only an explicit backend="flydsl" may fail on it.
        try:
            from aiter.ops.flydsl.unified_attention import unified_attention_flydsl
        except ModuleNotFoundError as e:
            if e.name != "flydsl" or backend == "flydsl":
                raise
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
        )
        if flydsl_out is not None:
            return flydsl_out
        if backend == "flydsl":
            raise RuntimeError(
                "FlyDSL unified_attention backend is unavailable or does not support this configuration"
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
    )
    return result
