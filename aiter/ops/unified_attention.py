# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Route unified attention between FlyDSL and Triton/Gluon backends."""

import functools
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


def _flydsl_may_serve(q, causal, max_seqlen_q, seqused_k) -> bool:
    """Host-only pre-check for auto routing, before FlyDSL is imported.

    FlyDSL serves gfx950 only, so every other call skips it here. The rest of
    this check belongs to the fp8 entry, whose gate declines a causal batch that
    may hold decode rows; the bf16 entry declines on its own gate, so a bf16 call
    goes on to be imported and asked.
    """
    if not q.is_cuda or q.dim() != 3:
        return False
    if _device_of(q)[0] != "gfx950":
        return False
    if q.dtype != torch.float8_e4m3fn:
        return True
    if not causal or max_seqlen_q == 1:
        return True
    # One length-1 row caps the total at (B - 1) * max_seqlen_q + 1.
    num_seqs = seqused_k.shape[0]
    return num_seqs == 1 or q.shape[0] > (num_seqs - 1) * max_seqlen_q + 1


def _flydsl_fills_device(workgroups, q, k, causal, max_seqlen_q, seqused_k) -> bool:
    """Auto routing's occupancy rule, given the adapter's ``packed_bn64_workgroups``.

    Non-causal calls have no Triton/Gluon path and always run FlyDSL; causal
    decode follows AITER_UNIFIED_ATTN_PA_DECODE instead.
    """
    if not causal or max_seqlen_q == 1:
        return True
    num_kv_heads = k.shape[1] if k.dim() == 5 else k.shape[2]
    wgs = workgroups(q.shape[0], q.shape[1], num_kv_heads, seqused_k.shape[0])
    # None: not a packed-GQA call; the occupancy rule does not apply.
    return wgs is None or wgs >= _FLYDSL_MIN_WGS_PER_CU * _device_of(q)[1]


def _pa_decode_env() -> bool | None:
    """Parse AITER_UNIFIED_ATTN_PA_DECODE once for every consumer.

    True for "1", False for any other value, None when unset. The router sends
    auto causal FP8 decode to FlyDSL only on True; the FlyDSL FP8 decode route is
    disabled on False.
    """
    raw = os.environ.get("AITER_UNIFIED_ATTN_PA_DECODE")
    return None if raw is None else raw == "1"


def _flydsl_entry(q, explicit):
    """The FlyDSL entry for ``q``'s dtype and the keyword arguments it takes.

    FP8 queries go to ``aiter.ops.flydsl.unified_attention``, everything else to
    ``aiter.ops.flydsl.unified_attention_bf16``, which declines what it does not
    support. Looked up per call so tests can patch either entry at its module.
    """
    if q.dtype == torch.float8_e4m3fn:
        from aiter.ops.flydsl import unified_attention as module

        return module.unified_attention_flydsl, {}
    from aiter.ops.flydsl import unified_attention_bf16 as module

    return module.unified_attention_flydsl, {"explicit": explicit}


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
    bidirectional_query_block: bool = False,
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

    This is the entry point that can pick FlyDSL. ``aiter.ops.triton.unified_attention``
    and ``aiter.ops.triton.attention.unified_attention`` stay Triton/Gluon only, so
    their callers keep today's kernels; a framework gets the FlyDSL routes by
    importing ``unified_attention`` from this module instead.

    ``backend=None`` tries FlyDSL then Triton/Gluon, except that causal FP8 decode
    (max_seqlen_q == 1) goes straight to Triton/Gluon unless
    AITER_UNIFIED_ATTN_PA_DECODE=1, and so do causal packed-GQA prefills launching
    fewer than two FlyDSL workgroups per CU; explicit ``"flydsl"`` raises RuntimeError when
    declined. ``"triton"``/``"gluon"`` bypass FlyDSL. The Triton/Gluon fallback
    supports causal attention only; a declined non-causal call raises ValueError.
    Returns ``out`` written in place; with ``skip_reduce`` the fallback may
    instead return unreduced segment buffers.

    FlyDSL FP8 contract: q/k/v are float8_e4m3fn, out is bf16/f16, and the three
    descales are float32 with one element (0-dim is widened to [1]). Q/out are
    contiguous with equal row stride; the block table is int32 with stride-1
    last dim; K/V use the shuffled layout or a linear one whose last dim is
    contiguous, with K and V sharing 16-byte-aligned page/token/head strides
    (e.g. K|V packed in one page). AOT covers bf16 and f16 outputs for Hkv=4 with
    GQA group 4, 8 and 16 on the shuffled layout and on the dense and vLLM
    K|V-packed linear layouts (causal and non-causal; decode calls share the
    prefill keys). Other shapes JIT-compile on first call; under
    FLYDSL_RUNTIME_RUN_ONLY=1 other linear strides decline and other shapes raise
    on a cache miss.

    FlyDSL BF16-Q contract: the configurations validated in
    ``aiter.ops.flydsl.unified_attention_bf16`` (gfx950, the MiMo V2.6
    geometry, a linear KV cache in BF16 or float8_e4m3fn with Q and out in
    BF16); ``backend="flydsl"`` names the declined property. An FP8 cache
    needs ``k_descale`` and ``v_descale`` together, each per tensor: a scalar,
    a one-element tensor or a broadcast view of one. Anything addressing more
    than one element is declined rather than read as a global scale, and only
    one of the pair is declined too, since the Triton fallback reads its
    descales only when both are present. Omitting both means 1.0.
    Before graph capture, warm up uncaptured on the capture stream with the
    same route-selecting host arguments; a larger workspace does not imply that
    every kernel specialization is compiled. A FlyDSL CUDA graph may replay only
    while the tensor-held lengths remain within the host bounds captured in that
    graph. In particular, exceeding the captured ``max_seqlen_k`` can silently
    omit reducer partitions, and auto routing of uniform decode follows the
    captured ``max_seqlen_k``, so capture with the bound replays will use. When
    q holds ``num_seqs * max_seqlen_q`` tokens with ``max_seqlen_q <= 8``, they
    require ``cu_seqlens_q == arange(num_seqs + 1) * max_seqlen_q``, which is
    not checked on the GPU (so do not pad q rows up to that count).
    ``softmax_scale`` is a compile-time constant of the BF16 kernels.
    ``AITER_UNIFIED_ATTN_FLYDSL=0`` disables the BF16 FlyDSL routes, so
    ``backend="flydsl"`` then raises for BF16 calls.

    Triton/Gluon-only arguments: ``equal_seqlen_q`` (every sequence has query
    length ``max_seqlen_q``), ``attn_work`` (host-computed causal query-key pair
    count, used only by the gfx1250 router), ``force_fp8_pv_on_fp4_kv_cache``
    (NVFP4 KV cache: run PV as an FP8 WMMA), ``output_gate`` (multiply ``out`` by
    ``sigmoid(output_gate)``, [tokens, query_heads * head_dim_v]) and
    ``output_rows`` ([R] int32/int64 token indices; ``out`` has R rows). All five
    are forwarded to Triton/Gluon. FlyDSL implements none of the last three, so
    when any is set auto routing uses Triton/Gluon and ``backend="flydsl"``
    raises RuntimeError. ``equal_seqlen_q`` and ``attn_work`` do not affect routing.

    ``bidirectional_query_block=True`` keeps the causal or sliding left context
    of each query row. It also makes all keys in that request's current query
    block visible to every row. FlyDSL does not support this mode.

    FP8 decode (max_seqlen_q == 1) runs on the fmha kernel as 1-token rows, or on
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

    # Auto causal FP8 decode goes to the Triton/Gluon kernel: paired A/B showed
    # FlyDSL pa_decode slower on 33/35 uniform cells (up to 1.98x), and no sync-free
    # host quantity separates the skew batches where it wins (max_seqlen_k, num_seqs
    # and table width are identical to the uniform cells). Non-causal decode has no
    # Triton path, so it stays on FlyDSL. backend="flydsl" or
    # AITER_UNIFIED_ATTN_PA_DECODE=1 sends causal decode to FlyDSL as well. That
    # A/B covered FP8 only; BF16 decode stays on FlyDSL.
    auto_decode_to_triton = (
        backend is None
        and max_seqlen_q == 1
        and causal
        and q.dtype == torch.float8_e4m3fn
        and _pa_decode_env() is not True
    )

    # FlyDSL has no gate/row-select epilogue and no FP8-PV-on-FP4 path.
    flydsl_unsupported = [
        name
        for name, used in (
            ("output_gate", output_gate is not None),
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
        or (
            backend is None
            and not auto_decode_to_triton
            and _flydsl_may_serve(q, causal, max_seqlen_q, seqused_k)
        )
    ) and not flydsl_unsupported:
        # FlyDSL is absent in AITER_TRITON_ONLY and Windows installs, where this
        # op ran Triton; only an explicit backend="flydsl" may fail on it.
        try:
            unified_attention_flydsl, flydsl_kwargs = _flydsl_entry(
                q, explicit=backend == "flydsl"
            )
        except ModuleNotFoundError as e:
            if e.name != "flydsl" or backend == "flydsl":
                raise
        else:
            # The occupancy rule was measured on the fp8 packed-BN64 kernel, so it
            # gates that entry only; the bf16 entry declines on its own gate.
            if backend is None and q.dtype == torch.float8_e4m3fn:
                from aiter.ops.flydsl.unified_attention_kernels import (
                    packed_bn64_workgroups,
                )

                if not _flydsl_fills_device(
                    packed_bn64_workgroups, q, k, causal, max_seqlen_q, seqused_k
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
            **flydsl_kwargs,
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
        bidirectional_query_block=bidirectional_query_block,
    )
    return result


def release_flydsl_resources():
    """Free FlyDSL BF16 unified attention's workspaces and the kernels only it compiles.

    Only once no captured CUDA graph containing a FlyDSL call will replay, and
    never concurrently with a call; see
    ``aiter.ops.flydsl.unified_attention_bf16.release_flydsl_resources``.
    """
    import sys

    flydsl_ua = sys.modules.get("aiter.ops.flydsl.unified_attention_bf16")
    if flydsl_ua is not None:
        flydsl_ua.release_flydsl_resources()
