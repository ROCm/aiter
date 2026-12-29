# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""``flydsl_flash_attn_func`` on gfx11 (RDNA3 / RDNA3.5: gfx110x, gfx115x).

``flash_attn_func_gfx11`` validates the call and launches
``flash_attn_func_gfx11.py``: BSHD bf16 / f16, any sequence lengths with
no padding, self- and cross-attention, causal, GQA / MQA, ``head_dim % 8 ==
0``, packed QKV and fused projection views read in place, ``softmax_scale``,
``out=`` and an optional fp32 LSE. ``fmha_kernels.flydsl_flash_attn_func``
hands gfx11 devices here; its gfx1201 path is unchanged. gfx117x is not
served: its WMMA operands follow the gfx12 layout although the target is
gfx11.
"""

from __future__ import annotations

import json
import math
import warnings
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import torch

from ...fmha_kernels import (
    _FP8_DTYPES,
    _has_unsupported_internal_overlap,
    _storage_overlaps,
    _torch_dtype_to_str,
)
from .flash_attn_func_gfx11 import (
    LDS_LIMIT_BYTES,
    build_flash_attn_func_module_gfx11,
    lds_bytes,
)

__all__ = ["flash_attn_func_gfx11"]

# The kernel masks causal / tail keys at -1e30 in raw score units and applies
# softmax_scale afterwards; exp2 of their scaled, max-shifted score must be 0,
# which needs 1e30 * scale * log2(e) >= 128. 1e-28 gives 144.
_MIN_SOFTMAX_SCALE = 1e-28


@lru_cache(maxsize=64)
def _get_kernel_gfx11(
    device_index: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    causal: bool,
    dtype_str: str,
    softmax_scale: float | None,
    kv_tail: bool,
    num_waves: int,
    block_n: int,
    head_group: int | None,
    token_strides: tuple[int, int, int],
    head_strides: tuple[int, int, int],
    return_lse: bool,
    narrow_q: bool,
    split_kv: int,
    guard_v_store: bool,
    vt_rows: int,
):
    # device_index intentionally participates in the cache key.
    return build_flash_attn_func_module_gfx11(
        num_heads=num_heads,
        head_dim=head_dim,
        causal=causal,
        dtype_str=dtype_str,
        sm_scale=softmax_scale,
        kv_tail=kv_tail,
        num_waves=num_waves,
        block_n=block_n,
        vt_rows=vt_rows,
        head_group=head_group,
        head_strides=head_strides,
        narrow_q=narrow_q,
        split_kv=split_kv,
        guard_v_store=guard_v_store,
        q_token_stride=token_strides[0],
        k_token_stride=token_strides[1],
        v_token_stride=token_strides[2],
        num_kv_heads=num_kv_heads,
        return_lse=return_lse,
    )


def _gfx11_direct(
    t: torch.Tensor, allow_bhsd: bool = False, block: int = 512
) -> bool:
    """Check 128-bit loads and strides, ignoring singleton axes.

    gfx1151 also accepts dense BHSD and token-major views with gaps between
    heads, including Q/K/V views of [B, S, H, 3, D].
    """
    batch, seq, num_heads, head_dim = t.shape
    s_b, s_t, s_h, s_d = t.stride()
    # A dense BHSD view uses a separate bounded descriptor per head.
    # Normalize singleton axes in _gfx11_strides as for BSHD.
    if allow_bhsd and seq > 1 and num_heads > 1 and s_t == head_dim:
        return (
            s_d == 1
            and s_h == seq * head_dim
            and (batch == 1 or s_b == num_heads * s_h < 2**31)
            and t.data_ptr() % 16 == 0
        )
    if s_d != 1 or t.data_ptr() % 16:
        return False
    if batch > 1 and (s_b % 8 or not 0 <= s_b < 2**31):
        return False
    if num_heads > 1 and s_h != head_dim:
        if not allow_bhsd or s_h < head_dim or s_h % 8:
            return False
        # Keep the copy fallback if a new layout would exceed the padded
        # descriptor limit. Only the last head's D elements are required.
        width = (num_heads - 1) * s_h + head_dim
        tok = s_t if seq > 1 else width
        padded = -(-seq // block) * block
        return (
            tok >= width
            and tok % 8 == 0
            and ((padded - 1) * tok + width) * t.element_size() < 2**31
        )
    return seq == 1 or (s_t >= num_heads * head_dim and s_t % 8 == 0)


def _gfx11_strides(t: torch.Tensor) -> tuple[int, int, int]:
    """Normalize unused singleton strides and the per-head BHSD descriptor."""
    batch, seq, heads, dim = t.shape
    tok = t.stride(1)
    head = dim if heads == 1 or (seq > 1 and tok == dim) else t.stride(2)
    if seq == 1:
        tok = (heads - 1) * head + dim
    return tok, t.stride(0) if batch > 1 else 0, head


@lru_cache(maxsize=None)
def _gfx11_tuning(arch: str) -> tuple:
    """Load measured ranges once. Missing tables retain the original heuristic.

    split_kv partitions a single query across non-empty KV tile ranges.
    kv_padding_step groups masked KV columns into equal-cost increments.
    With equal round and tail costs, prefer the larger tile for reuse.
    vt_rows sets the number of keys per transposed V write.
    guard_v_store skips redundant writes to the transposed V tile.
    allow_narrow_q permits scalar Q loads for dense, element-aligned views.
    """
    if arch != "gfx1151":
        return ()
    path = Path(__file__).resolve().parents[2] / "configs" / "fmha" / f"{arch}.json"
    try:
        with path.open(encoding="utf-8") as f:
            rows = json.load(f)
    except FileNotFoundError:
        return ()

    rules = []
    for row in rows:
        causal = row["causal"]
        equal = row.get("equal_seqlen")
        min_ratio = row.get("min_q_per_kv", 1)
        max_ratio = row.get("max_q_per_kv", 2**63 - 1)
        dim = row["head_dim"]
        lo, hi = row["seq_q"]
        klo, khi = row.get("seq_kv", row["seq_q"])
        dtype = row.get("dtype")
        count = row.get("min_rows", 1)
        limit = row.get("max_rows", 2**63 - 1)
        multiple = row.get("group_multiple", 1)
        quantum = row.get("round_groups", 1)
        waves, tile = row["num_waves"], row["block_n"]
        cap = row.get("max_group", 0)
        vt_rows = row.get("vt_rows", 4 if tile >= 64 else 2)
        guard = row.get("guard_v_store", False)
        full = row.get("full_tiles", False)
        narrow = row.get("allow_narrow_q", False)
        kv_padding_step = row.get("kv_padding_step", 0)
        splits = row.get("split_kv", 1)
        if (
            row.keys() - {
                "causal", "equal_seqlen", "min_q_per_kv", "max_q_per_kv",
                "head_dim", "seq_q", "seq_kv", "dtype", "min_rows",
                "num_waves", "block_n", "max_group", "max_rows", "group_multiple", "full_tiles",
                "round_groups", "allow_narrow_q", "split_kv", "kv_padding_step", "guard_v_store", "vt_rows",
            }
            or type(causal) is not bool
            or ("equal_seqlen" in row and type(equal) is not bool)
            or dtype not in (None, "f16", "bf16")
            or not all(type(x) is int and x > 0 for x in (
                min_ratio, max_ratio, dim, lo, hi, klo, khi, count, limit, multiple, quantum, waves, tile
            ))
            or type(kv_padding_step) is not int or kv_padding_step < 0
            or type(vt_rows) is not int or vt_rows not in (2, 4, 8)
            or type(guard) is not bool
            or type(narrow) is not bool
            or type(splits) is not int or not 1 <= splits <= 32
            or (splits > 1 and (
                causal or hi != 1 or dim != 128 or waves != 1
                or (klo - 1) // tile + 1 < splits or limit * splits >= 2**31
            ))
            or min_ratio > max_ratio
            or count > limit or lo > hi or klo > khi or dim % 8 or tile % 16 or waves > 32
            or type(full) is not bool or type(cap) is not int or not 0 <= cap <= 32
            or lds_bytes(dim, tile, False) > LDS_LIMIT_BYTES
        ):
            raise ValueError(f"Invalid gfx11 FMHA rule in {path}: {row}")
        rules.append((
            causal, equal, min_ratio, max_ratio, dim, dtype, lo, hi, klo, khi,
            count, limit, multiple, quantum, waves, tile, cap, full, narrow, splits, kv_padding_step, guard, vt_rows,
        ))
    return tuple(rules)


@lru_cache(maxsize=512)
def _gfx11_override(arch, dtype, batch, sq, sk, heads, kv_heads, dim, causal):
    # The wrapper requires an integral number of query heads per KV head.
    q_per_kv = heads // kv_heads
    equal_seqlen = sq == sk
    rows = batch * heads * sq
    # Estimate padded query work including partially filled scheduling rounds.
    # Break ties on Q padding or KV tail handling, then prefer more reuse.
    choice = None
    best = None
    for rule in _gfx11_tuning(arch):
        (
            rule_causal, equal, min_ratio, max_ratio, d, dt, lo, hi, klo, khi,
            count, limit, multiple, quantum, waves, tile, cap, full, narrow, splits, kv_padding_step, guard, vt_rows,
        ) = rule
        if (
            dim == d and dt in (None, dtype) and causal == rule_causal
            and (equal is None or equal == equal_seqlen)
            and min_ratio <= q_per_kv <= max_ratio
            and lo <= sq <= hi and klo <= sk <= khi
            and count <= rows <= limit
        ):
            block_m = 16 * waves
            if full and (sq % block_m or sk % tile):
                continue
            blocks = -(-sq // block_m)
            groups = batch * heads * blocks
            if groups % multiple:
                continue
            rounded = -(-groups // quantum) * quantum
            if kv_padding_step:
                padding = -sk % tile
                tail = -(-padding // kv_padding_step)
                cost = (rounded * block_m, tail, -waves, -tile)
            else:
                cost = (rounded * block_m, blocks * block_m, -waves, tile)
            if best is None or cost < best:
                best = cost
                group = max(g for g in range(1, cap + 1) if heads % g == 0) if cap else None
                choice = waves, tile, group, narrow, splits, guard, vt_rows
    return choice


def _gfx11_config(
    arch: str,
    seq_q: int,
    seq_kv: int,
    num_heads: int,
    head_dim: int,
    *,
    batch: int,
    causal: bool,
) -> tuple[int, int, int | None]:
    """(num_waves, block_n, head_group) for the gfx11 kernel.

    On gfx1151, long head_dim-128 attention runs faster with 512-row query
    blocks and at most 8 heads walked together, which keeps fewer K/V pages
    live at once: 1.02x-1.10x with seq_q and seq_kv of 4096 or more. Short
    sequences, short K/V (cross-attention), head_dim below 128 and head_dim
    160 / 256 measured flat or slower with it, so they keep (16, 32, all heads).

    On gfx1100 (96 CUs) the same long head_dim-128 attention runs faster with
    128-row query blocks (8 waves), 1.04x-1.35x, all heads walked together;
    from 512 query blocks (batch x heads x 512-row blocks) 512-row blocks are
    faster still, 1.17x-1.20x, where 128-row blocks give 1.07x-1.10x. Between
    96 and 300 blocks the 512-row blocks swing from 0.80x to 1.25x with the
    block count, so they are not used there. Non-causal attention takes the
    gfx1100 configs only when the K/V length is not a multiple of 32: the
    256-row build loses about a fifth on the K/V tail block, while at K/V
    lengths that are multiples of 32 the 128-row blocks measured up to 9%
    slower and the 512-row ones up to 12% slower, so those keep
    (16, 32, all heads).
    """
    long_128 = head_dim == 128 and min(seq_q, seq_kv) >= 4096
    if arch == "gfx1151" and long_128:
        return 32, 32, max(g for g in range(1, 9) if num_heads % g == 0)
    if arch == "gfx1100" and long_128 and (causal or seq_kv % 32 != 0):
        blocks = batch * num_heads * -(-seq_q // 512)
        return (32 if blocks >= 512 else 8), 32, None
    return 16, 32, None


def flash_attn_func_gfx11(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    softmax_scale: float | None = None,
    stream: torch.cuda.Stream | None = None,
    out: torch.Tensor | None = None,
    return_lse: bool = False,
    arch: str = "",
    descales: tuple = (None, None, None),
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """``flydsl_flash_attn_func`` for a gfx11 device; the caller has checked
    that q, k and v are CUDA tensors on one device. ``arch`` is the base arch
    name (``gfx1151``), ``descales`` the q / k / v descales (FP8 only, so they
    must be None here). Returns ``out``, or ``(out, lse)`` with ``return_lse``
    (fp32 ``[B, H, Sq]``, natural log, as in flash-attn)."""
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError(
            f"expected 4D BSHD tensors, got {q.dim()}/{k.dim()}/{v.dim()} dimensions"
        )
    if k.shape != v.shape:
        raise ValueError(
            f"k/v shapes must match, got {tuple(k.shape)}/{tuple(v.shape)}"
        )
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError(f"q/k/v dtype must match: {q.dtype}/{k.dtype}/{v.dtype}")
    # K/V may have fewer heads than Q (GQA / MQA).
    heads_ok = q.shape[2] == k.shape[2] or (
        k.shape[2] > 0 and q.shape[2] % k.shape[2] == 0
    )
    if q.shape[0] != k.shape[0] or q.shape[3] != k.shape[3] or not heads_ok:
        raise ValueError(
            "q/k must share batch, num_heads (gfx11: num_heads a multiple of "
            "the K/V heads), and head dimension, got "
            f"{tuple(q.shape)}/{tuple(k.shape)}"
        )
    if stream is not None:
        if not isinstance(stream, torch.cuda.Stream):
            raise TypeError(
                "stream must be a torch.cuda.Stream or None, got "
                f"{type(stream).__name__}"
            )
        if stream.device != q.device:
            raise ValueError(f"stream must belong to {q.device}, got {stream.device}")

    batch, seq_q, num_heads, head_dim = q.shape
    seq_kv = k.shape[1]
    if batch == 0 or seq_q == 0 or seq_kv == 0 or num_heads == 0:
        raise ValueError(
            "batch, query sequence length, KV sequence length, and num_heads "
            "must all be non-zero"
        )
    if causal and seq_q != seq_kv:
        raise ValueError("causal cross-attention is not supported")
    if head_dim % 8 != 0:
        raise ValueError(f"gfx11 kernel requires head_dim % 8 == 0, got {head_dim}")

    if softmax_scale is not None:
        if torch.is_tensor(softmax_scale):
            if softmax_scale.numel() != 1:
                raise ValueError("softmax_scale must be a scalar")
            if softmax_scale.device.type != "cpu":
                raise ValueError("tensor softmax_scale must be on CPU")
            softmax_scale = softmax_scale.item()
        softmax_scale = float(softmax_scale)
        if not math.isfinite(softmax_scale) or softmax_scale <= 0:
            raise ValueError("softmax_scale must be finite and positive")
        if softmax_scale < _MIN_SOFTMAX_SCALE:
            raise ValueError(
                f"softmax_scale must be at least {_MIN_SOFTMAX_SCALE:g} on gfx11: "
                "the kernel masks keys at -1e30 in raw score units and applies "
                "the scale afterwards, so a smaller scale lets masked keys leak "
                "probability"
            )

    if q.dtype in _FP8_DTYPES:
        raise ValueError("the gfx11 kernel supports bf16/f16 only, got FP8 input")
    if any(scale is not None for scale in descales):
        raise ValueError("q/k/v descales are only valid for FP8 input")
    dtype_str = _torch_dtype_to_str(q.dtype)

    if out is not None:
        if out.shape != q.shape:
            raise ValueError(f"out must have shape {tuple(q.shape)}")
        if out.dtype != q.dtype:
            raise ValueError(f"out must have dtype {q.dtype}")
        if out.device != q.device:
            raise ValueError(f"out must be on {q.device}")
        if _has_unsupported_internal_overlap(out):
            raise ValueError(
                "out must not have internal overlap or unsupported striding"
            )
        if any(_storage_overlaps(out, tensor) for tensor in (q, k, v)):
            raise ValueError("out must not overlap q, k, v, or FP8 descale storage")
    tuned = None
    # LSE and plain output must use identical tiles and reduction order.
    if arch == "gfx1151":
        tuned = _gfx11_override(
            arch, dtype_str, batch, seq_q, seq_kv, num_heads, k.shape[2], head_dim, causal
        )
    if tuned is None:
        num_waves, block_n, head_group = _gfx11_config(
            arch, seq_q, seq_kv, num_heads, head_dim, batch=batch, causal=causal
        )
        allow_narrow_q, split_kv, guard_v_store = False, 1, False
        vt_rows = 4 if block_n >= 64 else 2
    else:
        num_waves, block_n, head_group, allow_narrow_q, split_kv, guard_v_store, vt_rows = tuned
    allow_bhsd = arch == "gfx1151"
    blocks = (16 * num_waves, block_n, block_n)
    direct = tuple(
        _gfx11_direct(t, allow_bhsd, block) for t, block in zip((q, k, v), blocks)
    )
    narrow_q = (
        allow_narrow_q and not direct[0] and q.is_contiguous()
        and q.data_ptr() % 2 == 0 and q.data_ptr() % 16 != 0
        and (batch == 1 or q.stride(0) < 2**31)
    )
    if narrow_q:
        direct = (True, direct[1], direct[2])
    materialized_inputs = not all(direct)
    temporary_output = out is not None and not out.is_contiguous()
    if materialized_inputs or temporary_output:
        parts = []
        if materialized_inputs:
            parts.append("non-contiguous Q/K/V")
        if temporary_output:
            parts.append("a non-contiguous out")
        warnings.warn(
            "flydsl_flash_attn_func materializes "
            + " and ".join(parts)
            + "; provide contiguous tensors to avoid the copy",
            stacklevel=3,
        )

    # A call on the current stream of the current device needs no device or
    # stream switch: the output is allocated and the kernel launched on that
    # same stream. The two context managers cost about as much host time as the
    # kernel takes on a 256-token call, so they are entered only for an explicit
    # stream or a tensor on another device. record_stream stays unconditional:
    # the caller may sit inside torch.cuda.stream(side) with tensors allocated
    # on another stream, whose allocator must not reuse the storage before this
    # launch has run.
    own_stream = stream is None and q.device.index == torch.cuda.current_device()
    with nullcontext() if own_stream else torch.cuda.device(q.device.index):
        launch_stream = (
            stream if stream is not None else torch.cuda.current_stream(q.device)
        )
        with nullcontext() if own_stream else torch.cuda.stream(launch_stream):
            for tensor in (q, k, v):
                tensor.record_stream(launch_stream)
            if out is not None:
                out.record_stream(launch_stream)

            # Plain BSHD, packed views and supported dense BHSD views
            # are read in place; anything else is copied. .contiguous() returns
            # an already-contiguous tensor as is, so a misaligned one is cloned.
            def _readable(t, readable):
                if readable:
                    return t
                c = t.contiguous()
                return (
                    c
                    if _gfx11_direct(c)
                    else t.clone(memory_format=torch.contiguous_format)
                )

            q_c, k_c, v_c = (_readable(t, ok) for t, ok in zip((q, k, v), direct))
            strides = [_gfx11_strides(t) for t in (q_c, k_c, v_c)]
            # Per-batch buffer descriptors address with 32-bit byte offsets. The
            # kernel reads and writes whole query / key blocks and relies on the
            # descriptor bound to drop the rows past seq_q / seq_kv, so the
            # padded rows must stay below 2 GiB as well: a padded row's own
            # offset (row x token stride) must not wrap onto a valid row.
            for t, seq, block, (tok, _, head) in zip(
                (q_c, k_c, v_c), (seq_q, seq_kv, seq_kv), blocks, strides
            ):
                # Include the dense BSHD output even when Q uses a per-head buffer.
                width = (t.shape[2] - 1) * head + head_dim
                rows = (-(-seq // block) * block - 1) * max(tok, width) + width
                if rows * t.element_size() >= 2**31:
                    raise ValueError(
                        "one batch slice of q/k/v, padded to the kernel's query / "
                        "key block, must be smaller than 2 GiB"
                    )
            # The kernel writes O as plain BSHD: allocate it that way (empty_like
            # would keep the strides of a dense permuted q, e.g. a seq-first
            # transpose) and write into out only if it is plain BSHD and aligned.
            write_in_place = (
                out is not None and out.is_contiguous() and out.data_ptr() % 16 == 0
            )
            o = (
                out
                if write_in_place
                else torch.empty(q.shape, dtype=q.dtype, device=q.device)
            )
            lse = (
                torch.empty(
                    batch, num_heads, seq_q, dtype=torch.float32, device=q.device
                )
                if return_lse
                else None
            )
            # The two kernels run on launch_stream. The temporary is both
            # allocated and consumed there, including during graph capture.
            partial = None
            if split_kv > 1:
                partial = torch.empty(
                    (batch, num_heads, split_kv, head_dim + 4),
                    device=q.device, dtype=torch.float32,
                )
            exe = _get_kernel_gfx11(
                device_index=q.device.index,
                num_heads=num_heads,
                num_kv_heads=k.shape[2],
                head_dim=head_dim,
                causal=causal,
                dtype_str=dtype_str,
                softmax_scale=softmax_scale,
                kv_tail=seq_kv % block_n != 0,
                num_waves=num_waves,
                block_n=block_n,
                head_group=head_group,
                token_strides=tuple(x[0] for x in strides),
                head_strides=tuple(x[2] for x in strides),
                return_lse=return_lse,
                narrow_q=narrow_q,
                split_kv=split_kv,
                guard_v_store=guard_v_store,
                vt_rows=vt_rows,
            )
            exe(
                q_c,
                k_c,
                v_c,
                o,
                batch,
                seq_q,
                seq_kv,
                stream=launch_stream,
                q_batch_stride=strides[0][1],
                k_batch_stride=strides[1][1],
                v_batch_stride=strides[2][1],
                lse=lse,
                partial=partial,
            )
            if out is not None and not write_in_place:
                out.copy_(o)
                o = out
    return (o, lse) if return_lse else o
