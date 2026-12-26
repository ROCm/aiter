# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Sparse paged-prefill attention over two KV sources (prefix + extend) with
per-head sink bias — gfx1250 (gluon), and gfx942 for BF16 queries of 16
heads by 512 (Triton).

Exposes ``pa_prefill_sparse`` — grid ``(T, cdiv(H, BLOCK_H))``, one token
and BLOCK_H heads per CTA. Same grid as the decode kernel. No split-K:
prefill fills the GPU via the token dimension.

Gfx950(`mla_gluon`) and others(Triton `_sparse_attn_prefill_kernel`, they
take a 1-D ``(kv_indices, kv_indptr)`` pair over one pool.

``pa_prefill_sparse`` — a single entry that dispatches on arch:

    gfx1250 -> gluon ``_pa_prefill_sparse``           (two sources, native)
    gfx950  -> gluon wrapper ``mla_gluon``            (single source)
    else    -> triton ``_sparse_attn_prefill_kernel`` (single source; two
               sources where a two-source launch is published: gfx942,
               BF16, H=16, D=512)
"""

import functools

import torch
import triton

from aiter.ops.triton._gluon_kernels.gfx1250.attention.pa_prefill_sparse import (
    _pa_prefill_sparse as gluon_pa_prefill_sparse,
)
from aiter.ops.triton._triton_kernels.attention.sparse_attention_dsv4 import (
    _sparse_attn_prefill_kernel,
)
from aiter.ops.triton.gluon.mla_gluon import (
    mla_gluon as gluon_mla_sparse_prefill,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.logger import AiterTritonLogger
from aiter.ops.triton.utils.tuned_config_utils import get_tuned_kernel_config

DEVICE_ARCH = arch_info.get_arch()

_LOGGER = AiterTritonLogger()


# Returned by the lookup where nothing is published for the device and shape.
_NO_PINNED_CONFIG = triton.Config({})


@functools.lru_cache
def _pinned_prefill_config(
    num_heads: int, head_dim: int, two_source: bool = False
) -> triton.Config | None:
    """Published prefill tile for this device and shape, if any.

    Entries are keyed ``_sparse_attn_prefill_kernel_H{num_heads}_D{head_dim}``
    in the arch's ``sparse_attention_dsv4/DEFAULT.json``, with a
    ``_TWO_SOURCE`` suffix for calls with an extend source. Devices and shapes
    without an entry return None, quietly: single-source calls then use the
    autotuned launch, and two-source calls are refused.
    """
    suffix = "_TWO_SOURCE" if two_source else ""
    cfg = get_tuned_kernel_config(
        "attention",
        "SPARSE_ATTENTION_DSV4",
        f"_sparse_attn_prefill_kernel_H{num_heads}_D{head_dim}{suffix}",
        fallback=_NO_PINNED_CONFIG,
        warn_on_miss=False,
    )
    return None if cfg is _NO_PINNED_CONFIG else cfg


def pa_prefill_sparse(
    q: torch.Tensor,
    unified_kv: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv: torch.Tensor | None,
    kv_indices_extend: torch.Tensor | None,
    kv_indptr_extend: torch.Tensor | None,
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    has_invalid: bool | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sparse prefill attention over two KV sources with sink.

    Dispatches on arch: gfx1250 -> gluon (two sources), gfx950 -> `mla_gluon`,
    otherwise the Triton kernel. gfx1250 reads a second KV source, and so does
    gfx942 for BF16 queries of 16 heads by 512 (DSv4.1-Flash at TP4); the
    other branches serve the prefix source alone and reject a non-empty
    extend.

    Meant for prefill-sized calls. The grid is one program per query token with
    no split over the KV slots, so a call with only a few query rows (a decode
    step) leaves most of the GPU idle; use a split-KV decode kernel for those.

    Args:
        q:                 [T, H, D] BF16/FP16 — queries.
        unified_kv:        [total_pages, D] — prefix KV source (paged).
        kv_indices_prefix: [total_prefix] int32 — flat per-token slot lists
            into unified_kv. The Triton branch also takes int64 as is; gfx950
            casts other dtypes to int32, so slots there must be below 2^31. Invalid-slot handling depends on the branch; see
            ``has_invalid``.
        kv_indptr_prefix:  [T+1] int32 — true prefix sum.
        kv:                [total_tokens, D] — extend KV source (this fwd's
            input K, not yet in paged buffer). ``None`` for no extend source.
        kv_indices_extend: [total_extend] int32 — flat per-token row idx lists
            into kv. ``-1`` sentinels skipped. ``None`` for no extend source.
        kv_indptr_extend:  [T+1] int32 — true prefix sum. ``None`` for none.
        attn_sink:         [H] fp32 — per-head softmax-denom bias. The Triton
            branch takes any stride.
        softmax_scale:     float.
        has_invalid:       gfx1250: whether index lists may hold ``-1``
            sentinels (``None`` picks a heuristic). Triton with two sources
            (gfx942): ``-1`` and out-of-pool slots are skipped unless this is
            ``False``, which is only safe when every slot is in its pool.
            Triton with one source always skips ``-1`` and out-of-pool slots.
            gfx950 (``mla_gluon``) does not check slot values: pass only valid
            slots there.
        out:               optional contiguous [T, H, D] buffer on q's device,
            same dtype as q; written in place and returned. On the Triton
            branch it may be ``q`` itself, but must not otherwise overlap
            ``q`` or a KV pool.

    Returns:
        [T, H, D] attention output, same dtype as q.
    """
    if out is None:
        out = torch.empty_like(q)
    else:
        assert (
            out.shape == q.shape and out.dtype == q.dtype
        ), f"out {tuple(out.shape)} {out.dtype} != q {tuple(q.shape)} {q.dtype}"
        assert out.device == q.device, f"out on {out.device}, q on {q.device}"
        # Every branch writes [T, H, D] in place: overlapping views (e.g. an
        # expand() over heads) would race, and gfx950 ignores out.stride(2).
        assert (
            out.is_contiguous()
        ), f"out must be contiguous, got strides {out.stride()}"
    if DEVICE_ARCH in ("gfx1250", "gfx1250-strict"):
        if not q.is_cuda:
            raise RuntimeError("pa_prefill_sparse requires CUDA/HIP tensors")
        if q.dtype not in (torch.bfloat16, torch.float16):
            raise RuntimeError(f"pa_prefill_sparse expects fp16/bf16 q, got {q.dtype}")
        if unified_kv.dtype != q.dtype:
            raise RuntimeError(
                f"unified_kv dtype mismatch: kv={unified_kv.dtype}, q={q.dtype}"
            )
        if kv.dtype != q.dtype:
            raise RuntimeError(f"kv dtype mismatch: kv={kv.dtype}, q={q.dtype}")

        T, H, D = q.shape
        if has_invalid is None:
            avg_prefix_len = kv_indices_prefix.numel() / max(T, 1)
            has_invalid = not (0 < avg_prefix_len <= 16)
        _LOGGER.info(
            "PA_PREFILL_SPARSE T=%d H=%d D=%d prefix_indices=%d extend_indices=%d",
            T,
            H,
            D,
            kv_indices_prefix.shape[0],
            kv_indices_extend.shape[0],
        )

        assert (
            kv_indices_prefix.dtype == torch.int32 and kv_indices_prefix.is_contiguous()
        )
        assert (
            kv_indptr_prefix.dtype == torch.int32 and kv_indptr_prefix.is_contiguous()
        )
        assert (
            kv_indices_extend.dtype == torch.int32 and kv_indices_extend.is_contiguous()
        )
        assert (
            kv_indptr_extend.dtype == torch.int32 and kv_indptr_extend.is_contiguous()
        )

        total_prefix_pages = unified_kv.shape[0]
        total_extend_tokens = kv.shape[0]
        USE_EXP2 = True
        block_d = triton.next_power_of_2(D)
        assert block_d == D

        if H >= 64:
            block_h = 64
            block_k = 32
            num_warps = 4
            waves_per_eu = 1
        elif H >= 32:
            block_h = 32
            block_k = 32
            num_warps = 2
            waves_per_eu = 1
        else:
            block_h = max(triton.next_power_of_2(min(H, 16)), 16)
            block_k = 16
            num_warps = 1
            waves_per_eu = 1
        grid = (T, triton.cdiv(H, block_h))

        gluon_pa_prefill_sparse[grid](
            q,
            unified_kv,
            kv_indices_prefix,
            kv_indptr_prefix,
            kv,
            kv_indices_extend,
            kv_indptr_extend,
            attn_sink,
            out,
            total_prefix_pages,
            total_extend_tokens,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            unified_kv.stride(0),
            unified_kv.stride(1),
            kv.stride(0),
            kv.stride(1),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            H,
            D,
            float(softmax_scale),
            BLOCK_H=block_h,
            BLOCK_D=block_d,
            BLOCK_K=block_k,
            HAS_INVALID=has_invalid,
            USE_EXP2=USE_EXP2,
            num_warps=num_warps,
            waves_per_eu=waves_per_eu,
        )
        return out

    elif DEVICE_ARCH == "gfx950":
        kv_indices_prefix, kv_indptr_prefix = _prep_single_source(
            kv_indices_prefix,
            kv_indptr_prefix,
            kv,
            kv_indices_extend,
            kv_indptr_extend,
        )
        gluon_mla_sparse_prefill(
            q,  # q_nope = combined-D query (RoPE folded in)
            None,  # q_pe unused in prefill mode
            unified_kv,  # kv_c
            out,  # o (written in place)
            kv_indices_prefix,  # page_table = ragged kv_indices
            kv_indptr_prefix,  # seq_info = ragged kv_indptr
            float(softmax_scale),
            min_kv_seq_len=float("inf"),  # skip min_kv_seq_len check
            has_pe=False,
            attn_sink=attn_sink.contiguous() if attn_sink is not None else None,
        )
        return out

    else:
        # Triton: one kernel for one or two KV sources.
        # Same up-front checks as gfx1250: an fp8 KV pool would otherwise fail
        # inside tl.dot at compile time with an opaque CompilationError.
        if q.dtype not in (torch.bfloat16, torch.float16):
            raise RuntimeError(f"pa_prefill_sparse expects fp16/bf16 q, got {q.dtype}")
        if unified_kv.dtype != q.dtype:
            raise RuntimeError(
                f"unified_kv dtype mismatch: kv={unified_kv.dtype}, q={q.dtype}"
            )
        num_queries, num_heads, head_dim = q.shape
        if attn_sink is not None and tuple(attn_sink.shape) != (num_heads,):
            raise ValueError(
                f"attn_sink must be [{num_heads}], got {tuple(attn_sink.shape)}"
            )
        _check_out_overlap(out, q, unified_kv, kv)
        if kv is None:
            # The Triton kernel takes int32 or int64 indices as passed; converting
            # int64 to int32 would silently wrap slots past 2^31 - 1.
            kv_indices_prefix, kv_indptr_prefix = _prep_single_source(
                kv_indices_prefix,
                kv_indptr_prefix,
                kv,
                kv_indices_extend,
                kv_indptr_extend,
                index_dtypes=(torch.int32, torch.int64),
            )
            pinned = _pinned_prefill_config(num_heads, head_dim)
            extend = {}
        else:
            pinned = _two_source_launch(
                q,
                unified_kv,
                kv_indices_prefix,
                kv_indptr_prefix,
                kv,
                kv_indices_extend,
                kv_indptr_extend,
            )
            extend = {
                "extend_kv_ptr": kv,
                "extend_indices_ptr": kv_indices_extend,
                "extend_indptr_ptr": kv_indptr_extend,
                "extend_kv_stride_n": kv.stride(0),
                "extend_kv_stride_d": kv.stride(1),
                "num_extend_kv": kv.shape[0],
                "HAS_EXTEND": True,
                "HAS_INVALID": has_invalid is not False,
            }
        if num_queries == 0:
            return out
        if attn_sink is not None:
            extend["attn_sink_stride"] = attn_sink.stride(0)
        block_d = triton.next_power_of_2(head_dim)
        args = (
            q,
            unified_kv,
            kv_indices_prefix,
            kv_indptr_prefix,
            attn_sink,
            out,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            unified_kv.stride(0),
            unified_kv.stride(1),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            num_heads,
            head_dim,
            unified_kv.shape[0],
            float(softmax_scale),
        )

        if pinned is not None:
            # Published per-shape tile (configs/<arch>/.../sparse_attention_dsv4).
            block_h = pinned.kwargs["BLOCK_H"]
            _sparse_attn_prefill_kernel.fn[
                (num_queries, triton.cdiv(num_heads, block_h))
            ](
                *args,
                HAS_ATTN_SINK=attn_sink is not None,
                BLOCK_D=block_d,
                # Drop the head/dim masks only; invalid KV rows are still
                # masked out of the gather (never loaded), so an empty pool
                # or a non-finite unused row is safe.
                EVEN_H=num_heads % block_h == 0,
                EVEN_D=block_d == head_dim,
                num_warps=pinned.num_warps,
                num_stages=pinned.num_stages,
                **extend,
                **pinned.kwargs,
            )
            return out

        grid = lambda META: (
            num_queries,
            triton.cdiv(num_heads, META["BLOCK_H"]),
        )
        _sparse_attn_prefill_kernel[grid](
            *args,
            HAS_ATTN_SINK=attn_sink is not None,
            BLOCK_D=block_d,
            **extend,
        )
        return out


# ---------------------------------------------------------------------------
# Inputs preparation
# ---------------------------------------------------------------------------


def _two_source_launch(
    q: torch.Tensor,
    unified_kv: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv: torch.Tensor,
    kv_indices_extend: torch.Tensor | None,
    kv_indptr_extend: torch.Tensor | None,
) -> triton.Config:
    """Check a call with an extend source; return its published launch.

    Two sources run only where a two-source launch is published for the
    device and shape (gfx942: bf16 [T, 16, 512]).
    """
    num_queries, num_heads, head_dim = q.shape
    pinned = _pinned_prefill_config(num_heads, head_dim, two_source=True)
    if pinned is None or q.dtype != torch.bfloat16:
        raise NotImplementedError(
            f"pa_prefill_sparse reads a second KV source on {DEVICE_ARCH} only "
            f"where a two-source launch is published (gfx942: bf16 [T, 16, 512]), "
            f"got {q.dtype} {tuple(q.shape)}; merge the sources into unified_kv, "
            f"or pass None for the extend trio."
        )
    if kv_indices_extend is None or kv_indptr_extend is None:
        raise ValueError("kv needs kv_indices_extend and kv_indptr_extend")
    for name, pool in (("unified_kv", unified_kv), ("kv", kv)):
        if pool.dtype != q.dtype or pool.ndim != 2 or pool.shape[1] != head_dim:
            raise ValueError(
                f"{name} must be [rows, {head_dim}] {q.dtype}, "
                f"got {pool.dtype} {tuple(pool.shape)}"
            )
    for name, index in (
        ("kv_indices_prefix", kv_indices_prefix),
        ("kv_indptr_prefix", kv_indptr_prefix),
        ("kv_indices_extend", kv_indices_extend),
        ("kv_indptr_extend", kv_indptr_extend),
    ):
        if index.dtype != torch.int32 or index.ndim != 1:
            raise ValueError(f"{name} must be a 1-D int32 tensor")
        if not index.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if (
        kv_indptr_prefix.numel() != num_queries + 1
        or kv_indptr_extend.numel() != num_queries + 1
    ):
        raise ValueError("kv_indptr_prefix and kv_indptr_extend need T + 1 entries")
    return pinned


def _byte_span(t: torch.Tensor) -> tuple[int, int]:
    """First and one-past-last byte that ``t``'s elements can occupy."""
    if t.numel() == 0:
        return 0, 0
    extent = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
    return t.data_ptr(), t.data_ptr() + extent * t.element_size()


def _check_out_overlap(
    out: torch.Tensor,
    q: torch.Tensor,
    unified_kv: torch.Tensor,
    kv: torch.Tensor | None,
) -> None:
    """Each program reads its own q rows before writing the same out rows, so
    ``out`` may be ``q`` itself. Any other overlap with q or a KV pool lets one
    program overwrite rows that another one still reads."""
    out_start, out_end = _byte_span(out)
    sources = [("q", q), ("unified_kv", unified_kv)]
    if kv is not None:
        sources.append(("kv", kv))
    for name, tensor in sources:
        if (
            tensor is q
            and q.data_ptr() == out.data_ptr()
            and q.stride() == out.stride()
        ):
            continue
        start, end = _byte_span(tensor)
        if start < out_end and out_start < end:
            raise ValueError(
                f"out overlaps {name}: out may be q itself but must not "
                f"otherwise share memory with q or a KV pool"
            )


def _prep_single_source(
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv: torch.Tensor | None,
    kv_indices_extend: torch.Tensor | None,
    kv_indptr_extend: torch.Tensor | None,
    index_dtypes: tuple[torch.dtype, ...] = (torch.int32,),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize the KV pool and indices for the gfx950 / Triton kernels.

    Indices and indptr keep their dtype if it is in ``index_dtypes`` and are
    converted to int32 otherwise.

    Rejects an extend KV source outright: only the gfx1250 gluon kernel reads a
    second pool.
    """
    extend = (
        ("kv", kv),
        ("kv_indices_extend", kv_indices_extend),
        ("kv_indptr_extend", kv_indptr_extend),
    )
    provided = [name for name, tensor in extend if tensor is not None]
    if provided:
        raise NotImplementedError(
            f"pa_prefill_sparse got an extend KV source ({', '.join(provided)}), "
            f"but {DEVICE_ARCH} is served by a single-source kernel that reads "
            f"only unified_kv. Two KV sources are supported on gfx1250, and on "
            f"gfx942 for bf16 [T, 16, 512] queries; merge them into "
            f"unified_kv, or pass None for the extend trio."
        )

    return (
        _as_index_contiguous_1d(kv_indices_prefix, index_dtypes),
        _as_index_contiguous_1d(kv_indptr_prefix, index_dtypes),
    )


def _as_index_contiguous_1d(
    x: torch.Tensor, index_dtypes: tuple[torch.dtype, ...]
) -> torch.Tensor:
    if x.dtype not in index_dtypes:
        return _as_int32_contiguous_1d(x)
    return x.reshape(-1).contiguous()


def _as_int32_contiguous_1d(x: torch.Tensor) -> torch.Tensor:
    if x.dtype == torch.int32 and x.ndim == 1 and x.is_contiguous():
        return x
    return x.to(torch.int32).contiguous()
