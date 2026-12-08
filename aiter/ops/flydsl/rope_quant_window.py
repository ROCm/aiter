# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1 attention KV seam (FlyDSL, gfx1250).

``rope_quant_window`` takes the arguments of ATOM's
``atom.model_ops.deepseek_v41.rope_window.rope_quant_window`` and writes the
same bytes for its BF16-query path: the query's RoPE tail rotated in place,
and the KV row rotated, rounded to BF16 and round-tripped through MXFP8 into
whichever sinks are given -- the dequantized BF16 row an extend attends to
(``qat``), the FP8 values and E8M0 scales (``values`` / ``scales``), and a
decode's window ring (``ring``).
"""

import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.rope_quant_window_gfx1250 import build_rope_quant_window
from .kernels.tensor_shim import _run_compiled

__all__ = ["rope_quant_window", "rope_quant_window_supported"]

_INDEX_DTYPES = (torch.int32, torch.int64)
# Lanes a block gives the query tails (a multiple of 32 and of rope_dim / 8).
_Q_THREADS = 128
# KV elements a lane, 8 or 16. With query heads the block is already several
# waves and 8 measured best; a KV-only launch takes one wave a row (16) from
# this many tokens, where the wave count starts to bound it, else 8 (latency).
_KV16_MIN_TOKENS = 4096


def _check(cond, msg):
    if not cond:
        raise ValueError(f"rope_quant_window: {msg}")


def _index_bytes(*tensors):
    sizes = {t.element_size() for t in tensors}
    _check(
        all(t.dtype in _INDEX_DTYPES and t.is_contiguous() for t in tensors)
        and len(sizes) == 1,
        "positions and ring metadata must be contiguous int32 or int64",
    )
    return sizes.pop()


def _dims_ok(dim, rope_dim):
    return (
        dim % 256 == 0
        and rope_dim % 16 == 0
        and 0 < rope_dim <= dim
        and _Q_THREADS % (rope_dim // 8) == 0
    )


def rope_quant_window_supported(query, kv=None, *, rope_dim, query_fp8=None):
    """Whether :func:`rope_quant_window` runs these arguments on this device:
    gfx1250, BF16, ``head_dim`` a multiple of 256, ``rope_dim`` a multiple of
    16 whose 16 B vectors divide the query lanes, and no MXFP8 query."""
    if query_fp8 is not None or get_gfx_runtime() != "gfx1250":
        return False
    dim = query.shape[-1]
    if not _dims_ok(dim, rope_dim):
        return False
    return query.dtype == torch.bfloat16 and (kv is None or kv.dtype == torch.bfloat16)


def rope_quant_window(
    query,
    kv,
    cos,
    sin,
    positions,
    *,
    rope_dim,
    qat=None,
    values=None,
    scales=None,
    ring=None,
    query_fp8=None,
):
    """Rotate ``query``'s RoPE tail in place and write the requested KV sinks.

    Args:
        query: ``[T, heads, head_dim]`` BF16, contiguous; the last ``rope_dim``
            of each head are rotated in place. ``heads`` may be 0 (KV only).
        kv: ``[T, head_dim]`` BF16 rows of any row stride, or None when no KV
            sink is given.
        cos, sin: ``[positions, rope_dim // 2]`` BF16 tables, contiguous.
        positions: ``[>= T]`` int32 / int64. RoPE pairs are GPT-J
            (interleaved) pairs; pair ``i`` of position ``p`` uses
            ``cos[p, i]``.
        qat: ``[T, head_dim]`` BF16, contiguous: the KV row after the MXFP8
            round trip.
        values, scales: FP8 E4M3 ``[T, head_dim]`` and E8M0 (or uint8)
            ``[T, head_dim // 32]``, unit stride along the row, any row stride.
        ring: ``(pool, step, window)`` for a decode: ``pool`` is a BF16
            ``[rows, head_dim]`` ring (stores the dequantized row) or a
            ``(data, scale)`` pair of uint8 planes (``[rows * head_dim]`` and
            ``[rows * head_dim // 32]``); ``step`` has ``batch_ids`` (-1 for a
            padding row), ``cu_seqlens_q`` and ``slots``; ``window`` has
            ``ring_start``, ``ring_slots``, ``slot_rows``, ``ring_stride`` and
            ``run_rows``. Only a request's last ``ring_slots`` rows are stored.
        query_fp8: not supported (MXFP8 query); must be None.
    """
    _check(query_fp8 is None, "an MXFP8 query (query_fp8) is not supported")
    _check(get_gfx_runtime() == "gfx1250", f"requires gfx1250, got {get_gfx_runtime()}")
    tokens, heads, dim = query.shape
    kv_half = ring is not None or qat is not None or values is not None
    _check(not (values is None) ^ (scales is None), "values and scales go together")
    has_query = heads > 0
    if not tokens or not (has_query or kv_half):
        return
    _check(
        _dims_ok(dim, rope_dim),
        f"unsupported head_dim={dim} / rope_dim={rope_dim} "
        "(head_dim % 256 == 0, rope_dim % 16 == 0 dividing 1024)",
    )
    half = rope_dim // 2
    _check(
        cos.dtype == sin.dtype == torch.bfloat16
        and cos.is_contiguous()
        and sin.is_contiguous()
        and cos.shape == sin.shape
        and cos.shape[-1] == half,
        "cos / sin must be contiguous BF16 [positions, rope_dim // 2]",
    )
    _check(positions.dim() == 1 and positions.numel() >= tokens, "positions [>= T]")
    table_bytes = cos.numel() * cos.element_size()
    _check(table_bytes < 2**31, "cos / sin tables too large")
    if has_query:
        _check(
            query.dtype == torch.bfloat16 and query.is_contiguous(),
            "query must be contiguous BF16",
        )

    kv_stride = values_stride = scales_stride = 0
    kv_ptr = qat_ptr = values_ptr = scales_ptr = 0
    pool_ptr = pool_scale_ptr = batches_ptr = cu_ptr = slots_ptr = 0
    meta_sizes = (0, 0, 0)
    ring_kind, ring_start, window_key = "", 0, (1, 0, 1, 0)
    meta_bytes = 4
    pos_bytes = _index_bytes(positions)
    positions_size = tokens * pos_bytes  # only the first T are read
    if kv_half:
        _check(
            kv is not None
            and kv.dtype == torch.bfloat16
            and kv.dim() == 2
            and tuple(kv.shape) == (tokens, dim)
            and kv.stride(1) == 1,
            "kv must be BF16 [T, head_dim] with unit column stride",
        )
        kv_ptr, kv_stride = kv.data_ptr(), kv.stride(0)
    if qat is not None:
        _check(
            qat.dtype == torch.bfloat16
            and qat.is_contiguous()
            and qat.numel() == tokens * dim,
            "qat must be contiguous BF16 [T, head_dim]",
        )
        qat_ptr = qat.data_ptr()
    if values is not None:
        _check(
            values.dtype in (torch.float8_e4m3fn, torch.uint8)
            and scales.dtype in (torch.float8_e8m0fnu, torch.uint8),
            "values / scales must be E4M3 / E8M0 (or uint8) bytes",
        )
        values = values.view(tokens, dim)
        scales = scales.view(tokens, dim // 32)
        _check(
            values.stride(-1) == 1 and scales.stride(-1) == 1,
            "values / scales rows must have unit stride",
        )
        values_ptr, values_stride = values.data_ptr(), values.stride(0)
        scales_ptr, scales_stride = scales.data_ptr(), scales.stride(0)
    if ring is not None:
        pool, step, window = ring
        if isinstance(pool, tuple):
            pool, pool_scale = pool
            _check(
                pool.dtype == pool_scale.dtype == torch.uint8
                and pool.is_contiguous()
                and pool_scale.is_contiguous(),
                "a planar ring is contiguous uint8 (data, scale) planes",
            )
            ring_kind, pool_scale_ptr = "planar", pool_scale.data_ptr()
        else:
            _check(
                pool.dtype == torch.bfloat16
                and pool.is_contiguous()
                and pool.shape[-1] == dim,
                "Quantized rings require separate (data, scale) planes; "
                "a BF16 ring is contiguous [rows, head_dim]",
            )
            ring_kind = "bf16"
        pool_ptr = pool.data_ptr()
        meta_bytes = _index_bytes(step.batch_ids, step.cu_seqlens_q, step.slots)
        batches_ptr = step.batch_ids.data_ptr()
        cu_ptr = step.cu_seqlens_q.data_ptr()
        slots_ptr = step.slots.data_ptr()
        meta_sizes = tuple(
            t.numel() * t.element_size()
            for t in (step.batch_ids, step.cu_seqlens_q, step.slots)
        )
        _check(max(meta_sizes) < 2**31, "ring metadata too large")
        ring_start = int(window.ring_start)
        window_key = (
            int(window.ring_slots),
            int(window.slot_rows),
            int(window.ring_stride),
            int(window.run_rows),
        )

    sinks = [kv, cos, sin, positions, qat, values, scales]
    if ring is not None:
        sinks += [pool, step.batch_ids, step.cu_seqlens_q, step.slots]
        sinks += [pool_scale] if ring_kind == "planar" else []
    _check(
        query.is_cuda and all(t is None or t.device == query.device for t in sinks),
        "every tensor must be on the query's (CUDA) device",
    )

    launch = build_rope_quant_window(
        heads,
        dim,
        rope_dim,
        has_query=has_query,
        emit_qat=qat is not None,
        emit_packed=values is not None,
        ring=ring_kind,
        ring_slots=window_key[0],
        slot_rows=window_key[1],
        ring_stride=window_key[2],
        run_rows=window_key[3],
        pos_bytes=pos_bytes,
        meta_bytes=meta_bytes,
        q_threads=_Q_THREADS,
        kv_elems=16 if not has_query and tokens >= _KV16_MIN_TOKENS else 8,
    )
    with torch.cuda.device(query.device):
        _run_compiled(
            launch,
            query.data_ptr() if has_query else 0,
            kv_ptr,
            cos.data_ptr(),
            sin.data_ptr(),
            positions.data_ptr(),
            qat_ptr,
            values_ptr,
            scales_ptr,
            pool_ptr,
            pool_scale_ptr,
            batches_ptr,
            cu_ptr,
            slots_ptr,
            ring_start,
            kv_stride,
            values_stride,
            scales_stride,
            table_bytes,
            positions_size,
            *meta_sizes,
            tokens,
            fx.Stream(torch.cuda.current_stream(query.device)),
        )
