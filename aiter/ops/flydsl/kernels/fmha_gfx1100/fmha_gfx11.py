# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""``flydsl_flash_attn_func`` on gfx11 (RDNA3 / RDNA3.5: gfx110x, gfx115x).

``flash_attn_func_gfx11`` validates the call and launches
``flash_attn_func_gfx11.py``: BSHD bf16 / f16, any sequence lengths with
no padding, self- and cross-attention, causal, GQA / MQA, ``head_dim % 8 ==
0``, packed QKV and fused projection views read in place, ``softmax_scale``,
``out=`` and an optional fp32 LSE. ``fmha_kernels.flydsl_flash_attn_func``
hands gfx11 devices here; its gfx1201 path is unchanged.

``flash_attn_varlen_func_gfx11`` is the varlen form (packed THD +
``cu_seqlens``, bottom-right causal, GQA, LSE) behind
``fmha_kernels.flydsl_flash_attn_varlen_func``, and
``flash_attn_varlen_qkv_rope_fwd_gfx11`` the ViT attention from the packed
qkv projection with RoPE in the kernel. Both require explicit calls.
gfx117x is not served because its WMMA operands follow the gfx12 layout
although the target is gfx11.
"""

from __future__ import annotations

import json
import math
import warnings
from contextlib import nullcontext
from functools import cache, lru_cache
from pathlib import Path

import torch

from aiter.aot.flydsl import call_warm_up
from aiter.aot.flydsl.aot_launch import aot_factory

from ...fmha_kernels import (
    _FP8_DTYPES,
    _has_unsupported_internal_overlap,
    _storage_overlaps,
    _torch_dtype_to_str,
)
from .compact_index_gfx11 import STEP, build_compact_index
from .flash_attn_func_gfx11 import (
    LDS_LIMIT_BYTES,
    build_flash_attn_func_module_gfx11,
    lds_bytes,
)
from .flash_attn_varlen_func_gfx11 import launch_varlen

__all__ = [
    "flash_attn_func_gfx11",
    "flash_attn_varlen_func_gfx11",
    "flash_attn_varlen_qkv_rope_fwd_gfx11",
]

# The kernel masks causal / tail keys at -1e30 in raw score units and applies
# softmax_scale afterwards; exp2 of their scaled, max-shifted score must be 0,
# which needs 1e30 * scale * log2(e) >= 128. 1e-28 gives 144.
_MIN_SOFTMAX_SCALE = 1e-28
_BUFFER_LIMIT_BYTES = 2**31  # signed 32-bit offsets within a buffer descriptor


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
    group_queries: bool,
    sparse_block: int = 0,
    sparse_capacity: int = 0,
    compact_sparse: bool = False,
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
        group_queries=group_queries,
        sparse_block=sparse_block,
        sparse_capacity=sparse_capacity,
        compact_sparse=compact_sparse,
        double_buffer=not compact_sparse,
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


def _gfx11_direct(t: torch.Tensor, allow_bhsd: bool = False, block: int = 512) -> bool:
    """Check 128-bit loads and strides, ignoring singleton axes.

    gfx1151 also accepts dense BHSD and token-major views with gaps between
    heads, including Q/K/V views of [B, S, H, 3, D].
    """
    if t.ndim == 3:
        # Packed THD uses the varlen kernel, which expects dense heads.
        seq, num_heads, head_dim = t.shape
        s_t, s_h, s_d = t.stride()
        batch, s_b = 1, 0
        allow_bhsd = False
    else:
        batch, seq, num_heads, head_dim = t.shape
        s_b, s_t, s_h, s_d = t.stride()
    # A dense BHSD view uses a separate bounded descriptor per head.
    # Normalize singleton axes in _gfx11_strides as for BSHD.
    if allow_bhsd and seq > 1 and num_heads > 1 and s_t == head_dim:
        return (
            s_d == 1
            and s_h == seq * head_dim
            and (batch == 1 or s_b == num_heads * s_h < _BUFFER_LIMIT_BYTES)
            and t.data_ptr() % 16 == 0
        )
    if s_d != 1 or t.data_ptr() % 16:
        return False
    if batch > 1 and (s_b % 8 or not 0 <= s_b < _BUFFER_LIMIT_BYTES):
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
            and ((padded - 1) * tok + width) * t.element_size() < _BUFFER_LIMIT_BYTES
        )
    return seq == 1 or (s_t >= num_heads * head_dim and s_t % 8 == 0)


def _readable(t, direct=None):
    if direct is None:
        direct = _gfx11_direct(t)
    if direct:
        return t
    c = t.contiguous()
    # A contiguous view can still start at a misaligned address.
    return c if _gfx11_direct(c) else t.clone(memory_format=torch.contiguous_format)


def _gfx11_strides(t: torch.Tensor) -> tuple[int, int, int]:
    """Normalize unused singleton strides and the per-head BHSD descriptor."""
    batch, seq, heads, dim = t.shape
    tok = t.stride(1)
    head = dim if heads == 1 or (seq > 1 and tok == dim) else t.stride(2)
    if seq == 1:
        tok = (heads - 1) * head + dim
    return tok, t.stride(0) if batch > 1 else 0, head


def _gfx11_checked_strides(inputs, direct, blocks):
    """Return launch strides, or None if a padded descriptor would overflow."""
    strides = []
    # Padded rows must not wrap 32-bit byte offsets onto valid rows.
    # Account for the dense output even when Q uses per-head descriptors.
    for t, read_direct, block in zip(inputs, direct, blocks):
        batch, seq, heads, dim = t.shape
        if read_direct:
            tok, bat, head = _gfx11_strides(t)
        else:
            # _readable will materialize a contiguous BSHD copy.
            tok, head = heads * dim, dim
            bat = seq * tok if batch > 1 else 0
        width = (heads - 1) * head + dim
        rows = (-(-seq // block) * block - 1) * max(tok, width) + width
        if rows * t.element_size() >= _BUFFER_LIMIT_BYTES:
            return None
        strides.append((tok, bat, head))
    return strides


@cache
def _gfx11_tuning(arch: str) -> tuple:
    """Load measured ranges once. Missing tables retain the original heuristic.

    split_kv partitions a single query across non-empty KV tile ranges.
    kv_padding_step groups masked KV columns into equal-cost increments.
    With equal round and tail costs, prefer the larger tile for reuse.
    group_queries shares a workgroup across Q heads with the same K/V head.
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
        grouped = row.get("group_queries", False)
        full = row.get("full_tiles", False)
        narrow = row.get("allow_narrow_q", False)
        kv_padding_step = row.get("kv_padding_step", 0)
        splits = row.get("split_kv", 1)
        if (
            row.keys()
            - {
                "causal",
                "equal_seqlen",
                "min_q_per_kv",
                "max_q_per_kv",
                "head_dim",
                "seq_q",
                "seq_kv",
                "dtype",
                "min_rows",
                "num_waves",
                "block_n",
                "max_group",
                "max_rows",
                "group_multiple",
                "full_tiles",
                "round_groups",
                "allow_narrow_q",
                "split_kv",
                "kv_padding_step",
                "guard_v_store",
                "vt_rows",
                "group_queries",
            }
            or type(causal) is not bool
            or ("equal_seqlen" in row and type(equal) is not bool)
            or dtype not in (None, "f16", "bf16")
            or not all(
                type(x) is int and x > 0
                for x in (
                    min_ratio,
                    max_ratio,
                    dim,
                    lo,
                    hi,
                    klo,
                    khi,
                    count,
                    limit,
                    multiple,
                    quantum,
                    waves,
                    tile,
                )
            )
            or type(kv_padding_step) is not int
            or kv_padding_step < 0
            or type(vt_rows) is not int
            or vt_rows not in (2, 4, 8)
            or type(guard) is not bool
            or type(grouped) is not bool
            or (grouped and (causal or min_ratio < 2 or splits != 1 or cap))
            or type(narrow) is not bool
            or type(splits) is not int
            or not 1 <= splits <= 32
            or (
                splits > 1
                and (
                    causal
                    or hi != 1
                    or dim != 128
                    or waves != 1
                    or (klo - 1) // tile + 1 < splits
                    or limit * splits >= 2**31
                )
            )
            or min_ratio > max_ratio
            or count > limit
            or lo > hi
            or klo > khi
            or dim % 8
            or tile % 16
            or waves > 32
            or type(full) is not bool
            or type(cap) is not int
            or not 0 <= cap <= 32
            or lds_bytes(dim, tile, False) > LDS_LIMIT_BYTES
        ):
            raise ValueError(f"Invalid gfx11 FMHA rule in {path}: {row}")
        rules.append(
            (
                causal,
                equal,
                min_ratio,
                max_ratio,
                dim,
                dtype,
                lo,
                hi,
                klo,
                khi,
                count,
                limit,
                multiple,
                quantum,
                waves,
                tile,
                cap,
                full,
                narrow,
                splits,
                kv_padding_step,
                guard,
                vt_rows,
                grouped,
            )
        )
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
            rule_causal,
            equal,
            min_ratio,
            max_ratio,
            d,
            dt,
            lo,
            hi,
            klo,
            khi,
            count,
            limit,
            multiple,
            quantum,
            waves,
            tile,
            cap,
            full,
            narrow,
            splits,
            kv_padding_step,
            guard,
            vt_rows,
            grouped,
        ) = rule
        if (
            dim == d
            and dt in (None, dtype)
            and causal == rule_causal
            and (equal is None or equal == equal_seqlen)
            and min_ratio <= q_per_kv <= max_ratio
            and lo <= sq <= hi
            and klo <= sk <= khi
            and count <= rows <= limit
        ):
            block_m = 16 * waves
            # A grouped tile packs complete 16-row Q waves from one KV head.
            # Round the wave count once per KV head instead of once per Q head.
            if full and (sq % (16 if grouped else block_m) or sk % tile):
                continue
            if grouped:
                query_waves = -(-sq // 16) * q_per_kv
                blocks = -(-query_waves // waves)
                groups = batch * kv_heads * blocks
                padded_q = -(-(blocks * block_m) // q_per_kv)
            else:
                blocks = -(-sq // block_m)
                groups = batch * heads * blocks
                padded_q = blocks * block_m
            if groups % multiple:
                continue
            rounded = -(-groups // quantum) * quantum
            if kv_padding_step:
                padding = -sk % tile
                tail = -(-padding // kv_padding_step)
                cost = (rounded * block_m, tail, -waves, -tile)
            else:
                cost = (rounded * block_m, padded_q, -waves, tile)
            if best is None or cost < best:
                best = cost
                group = (
                    max(g for g in range(1, cap + 1) if heads % g == 0) if cap else None
                )
                choice = waves, tile, group, narrow, splits, guard, vt_rows, grouped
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


@cache
def _gfx1151_sparse_tuning():
    """Load exact compact-mask scheduling overrides independently of dense FMHA."""
    path = (
        Path(__file__).resolve().parents[2] / "configs" / "fmha" / "gfx1151_sparse.json"
    )
    try:
        with path.open(encoding="utf-8") as f:
            rows = json.load(f)
    except FileNotFoundError:
        return {}

    rules = {}
    for row in rows:
        dtype, block = row["dtype"], row["block"]
        batch, heads = row["batch"], row["heads"]
        sq, sk = row["seq_q"], row["seq_kv"]
        sparsity = row.get("sparsity")
        group = row["head_group"]
        if (
            dtype not in ("bf16", "f16")
            or any(
                type(x) is not int or x < 1
                for x in (block, batch, heads, sq, sk, group)
            )
            or block not in (64, 128)
            or sq % block
            or sk % block
            or heads % group
            or (sparsity is not None and not _valid_sparsity(sparsity))
        ):
            raise ValueError(f"invalid gfx1151 sparse tuning rule: {row}")
        key = (dtype, batch, heads, sq, sk, block, sparsity)
        if key in rules:
            raise ValueError(f"duplicate gfx1151 sparse tuning rule: {key}")
        rules[key] = group
    return rules


def _valid_sparsity(value):
    return type(value) in (float, int) and 0 <= value <= 1


def _gfx1151_sparse_head_group(dtype, batch, heads, sq, sk, block, sparsity):
    # Caller-supplied sparsity is a scheduling hint. Never read the mask on host.
    rules = _gfx1151_sparse_tuning()
    shape = (dtype, batch, heads, sq, sk, block)
    default = 2 if heads % 2 == 0 else 1
    return rules.get((*shape, sparsity), rules.get((*shape, None), default))


def _compact_row_limit(sk):
    # Each mask row reserves one int32 descriptor per physical KV step.
    # The GPU buffer bound is strict, including for an exactly 2 GiB table.
    return (_BUFFER_LIMIT_BYTES - 1) // ((sk // STEP) * 4)


def _compact_launch_shape(batch, heads, nq, sk):
    """Keep entire query heads together where possible. Never partition KV."""
    limit = _compact_row_limit(sk)
    if limit < 1:
        raise ValueError("one compact index row must be smaller than 2 GiB")
    if batch * heads * nq <= limit:
        return batch, heads, nq
    if heads * nq <= limit:
        return limit // (heads * nq), heads, nq
    if nq > limit:
        return 1, 1, limit
    # Balance head groups so e.g. 56 heads with room for 41 use 28 + 28
    # and share the same compiled kernel, instead of building for 41 and 15.
    per_launch = limit // nq
    groups = -(-heads // per_launch)
    return 1, -(-heads // groups), nq


def _compact_sparse_mask(mask, sizes, block):
    """Convert a validated boolean mask to ordered 16-key descriptors on device."""
    import flydsl.expr as fx

    from ..tensor_shim import _run_compiled, ptr_arg

    row_shape, nk = mask.shape[:-1], mask.size(-1)
    rows = math.prod(row_shape)
    capacity = nk * (block // STEP)
    if rows > _compact_row_limit(nk * block):
        raise ValueError("compact index buffer must be smaller than 2 GiB")
    stream = torch.cuda.current_stream(mask.device)
    mask.record_stream(stream)
    sizes.record_stream(stream)
    selected = mask.to(torch.int32, memory_format=torch.contiguous_format)
    indices = sizes.new_empty((*row_shape, capacity))
    counts = sizes.new_empty(row_shape)
    _run_compiled(
        build_compact_index(nk, block),
        ptr_arg(selected, fx.Int32),
        ptr_arg(sizes, fx.Int32),
        ptr_arg(indices, fx.Int32),
        ptr_arg(counts, fx.Int32),
        rows,
        stream,
    )
    return indices, counts


def _block_sparse_attn_gfx1151(
    q,
    k,
    v,
    indices=None,
    counts=None,
    sizes=None,
    *,
    block=64,
    mask=None,
    sparsity=None,
):
    """Inference only. BHSD inputs and BHSD output backed by BSHD storage.

    Supply either a boolean mask [B,H,Nq,Nk] or absolute int32 KV block IDs
    [B,H,Nq,C] with active counts [B,H,Nq]. The latter preserves caller order
    and requires unique in-range IDs and counts in [0,C]. Both use int32 sizes
    [Nk] in [0,block] for physically padded KV blocks. Empty rows return zero.

    The mask path compacts live key groups on device. It accepts ordinary V
    or a contiguous [B,H,Sk/16,D,16] tensor with the last two axes transposed
    ahead of time. Optional sparsity is the host-side target fraction of
    skipped blocks in [0,1]. It only selects a schedule. The mask alone
    determines the selected blocks and is never copied back to the host.
    Oversized index tables are built and consumed in independent ranges
    of batches, heads or query blocks on the current stream.
    """
    from aiter.jit.utils.chip_info import get_gfx_runtime_device

    compact = mask is not None
    if sparsity is not None and (not compact or not _valid_sparsity(sparsity)):
        raise ValueError("sparsity requires a mask and a host number in [0, 1]")
    if compact:
        if indices is not None or counts is not None:
            raise ValueError("pass either mask or indices and counts")
        metadata = (mask,)
    else:
        if indices is None or counts is None:
            raise ValueError("expected mask or both indices and counts")
        metadata = (indices, counts)
    if sizes is None:
        raise ValueError("expected valid KV block sizes")
    if not q.is_cuda or any(t.device != q.device for t in (k, v, sizes, *metadata)):
        raise ValueError("all sparse inputs must share a GPU")
    if q.ndim != 4 or k.ndim != 4 or q.shape[:2] != k.shape[:2]:
        raise ValueError("expected BHSD with matching batch and heads")
    batch, heads, sq, dim = q.shape
    sk = k.size(2)
    if (
        type(block) is not int
        or block not in (64, 128)
        or min(batch, heads, sq, sk) == 0
        or sq % block
        or sk % block
        or dim != 128
        or k.size(3) != dim
    ):
        raise ValueError("expected D=128 and nonempty padded 64 or 128 token blocks")
    if q.dtype not in (torch.float16, torch.bfloat16) or not (
        q.dtype == k.dtype == v.dtype
    ):
        raise ValueError("expected matching BF16 or FP16 inputs")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        raise ValueError("block sparse attention only supports inference")
    row_shape = (batch, heads, sq // block)
    nk = sk // block
    packed = compact and v.ndim == 5
    if packed:
        if (
            v.shape != (batch, heads, sk // STEP, dim, STEP)
            or not v.is_contiguous()
            or v.data_ptr() % 16
        ):
            raise ValueError("expected aligned contiguous packed V [B,H,Sk/16,D,16]")
    elif v.shape != k.shape:
        raise ValueError("expected V with the same shape as K")
    if sizes.shape != (nk,):
        raise ValueError("incorrect block size table geometry")
    if compact:
        if mask.shape != (*row_shape, nk) or mask.dtype != torch.bool:
            raise ValueError("expected boolean block mask [B,H,Nq,Nk]")
    elif (
        indices.ndim != 4
        or indices.shape[:-1] != row_shape
        or not 0 < indices.size(-1) <= nk
        or counts.shape != row_shape
    ):
        raise ValueError("incorrect block table geometry")
    for t in ((sizes,) if compact else (sizes, indices, counts)):
        if (
            t.dtype != torch.int32
            or not t.is_contiguous()
            or t.nbytes >= _BUFFER_LIMIT_BYTES
        ):
            raise ValueError("expected contiguous int32 metadata below 2 GiB")
    with torch.cuda.device(q.device):
        arch = get_gfx_runtime_device(q.device.index)
        if arch != "gfx1151":
            raise ValueError("block sparse attention requires gfx1151")
        if compact:
            if heads * max(sq, sk) * dim * q.element_size() >= _BUFFER_LIMIT_BYTES:
                raise ValueError("one sparse batch slice must be smaller than 2 GiB")
            chunks = _compact_launch_shape(*row_shape, sk)
            if chunks != row_shape:
                return _chunked_mask_forward(
                    q, k, v, sizes, block, arch, sparsity, mask, chunks
                )
        return _sparse_forward_part(
            q, k, v, sizes, block, arch, sparsity, mask, indices, counts
        )


def _chunked_mask_forward(q, k, v, sizes, block, arch, sparsity, mask, chunks):
    # Copy each result into the usual BSHD storage so the stream can reuse
    # the previous index table and partial output on the next launch.
    batch, heads, sq, dim = q.shape
    nb, nh, nr = chunks
    out = q.new_empty((batch, sq, heads, dim)).transpose(1, 2)
    for i in range(0, batch, nb):
        for j in range(0, heads, nh):
            part = (slice(i, i + nb), slice(j, j + nh))
            for r in range(0, sq // block, nr):
                tokens = (*part, slice(r * block, (r + nr) * block))
                rows = mask[part][..., r : r + nr, :]
                out[tokens].copy_(
                    _sparse_forward_part(
                        q[tokens], k[part], v[part], sizes, block, arch, sparsity, rows
                    )
                )
    return out


def _sparse_forward_part(
    q, k, v, sizes, block, arch, sparsity, mask, indices=None, counts=None
):
    compact = mask is not None
    if compact:
        indices, counts = _compact_sparse_mask(mask, sizes, block)
        if v.ndim == 4:
            v.record_stream(torch.cuda.current_stream(q.device))
            v = v.unflatten(2, (-1, STEP)).transpose(-1, -2).contiguous()
        v = v.view_as(k)
    out = _forward_gfx11(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        arch=arch,
        _sparse=(block, compact, sparsity, indices, counts, sizes),
    )
    return out.transpose(1, 2)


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
    """Dense gfx11 BSHD forward, with optional natural-log LSE."""
    return _forward_gfx11(
        q,
        k,
        v,
        causal=causal,
        softmax_scale=softmax_scale,
        stream=stream,
        out=out,
        return_lse=return_lse,
        arch=arch,
        descales=descales,
    )


def _forward_gfx11(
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
    _sparse=None,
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
    sparse_block = sparse_capacity = 0
    sparse_meta = None
    compact_sparse = False
    if _sparse is not None:
        sparse_block, compact_sparse, sparsity, *sparse_meta = _sparse
        sparse_capacity = sparse_meta[0].size(-1)
        # Four waves own 64 queries. Each step stages 16 keys of a logical block.
        head_group = 1
        if compact_sparse:
            head_group = _gfx1151_sparse_head_group(
                dtype_str, batch, num_heads, seq_q, seq_kv, sparse_block, sparsity
            )
        tuned = (4, 16, head_group, False, 1, False, 2, False)
    elif arch == "gfx1151":
        tuned = _gfx11_override(
            arch,
            dtype_str,
            batch,
            seq_q,
            seq_kv,
            num_heads,
            k.shape[2],
            head_dim,
            causal,
        )
    # A tuned tile can pad a large-stride view past the descriptor limit.
    # Retry the original tile once, including its layout and alignment checks.
    while True:
        if tuned is None:
            num_waves, block_n, head_group = _gfx11_config(
                arch, seq_q, seq_kv, num_heads, head_dim, batch=batch, causal=causal
            )
            allow_narrow_q, split_kv, guard_v_store = False, 1, False
            vt_rows = 4 if block_n >= 64 else 2
            group_queries = False
        else:
            (
                num_waves,
                block_n,
                head_group,
                allow_narrow_q,
                split_kv,
                guard_v_store,
                vt_rows,
                group_queries,
            ) = tuned
        allow_bhsd = arch == "gfx1151"
        blocks = (16 * num_waves, block_n, block_n)
        direct = tuple(
            _gfx11_direct(t, allow_bhsd, block) for t, block in zip((q, k, v), blocks)
        )
        narrow_q = (
            allow_narrow_q
            and not direct[0]
            and q.is_contiguous()
            and q.data_ptr() % 2 == 0
            and q.data_ptr() % 16 != 0
            and (batch == 1 or q.stride(0) < 2**31)
        )
        if narrow_q:
            direct = (True, direct[1], direct[2])
        strides = _gfx11_checked_strides((q, k, v), direct, blocks)
        if strides is not None:
            break
        if tuned is None or sparse_meta is not None:
            raise ValueError(
                "one batch slice of q/k/v, padded to the kernel's query / "
                "key block, must be smaller than 2 GiB"
            )
        tuned = None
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
            if sparse_meta is not None:
                for tensor in sparse_meta:
                    tensor.record_stream(launch_stream)
            if out is not None:
                out.record_stream(launch_stream)

            # Plain BSHD, packed views and supported dense BHSD views
            # are read in place; anything else is copied. .contiguous() returns
            # an already-contiguous tensor as is, so a misaligned one is cloned.
            q_c, k_c, v_c = (_readable(t, ok) for t, ok in zip((q, k, v), direct))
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
                    device=q.device,
                    dtype=torch.float32,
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
                group_queries=group_queries,
                sparse_block=sparse_block,
                sparse_capacity=sparse_capacity,
                compact_sparse=compact_sparse,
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
                sparse_meta=sparse_meta,
            )
            if out is not None and not write_in_place:
                out.copy_(o)
                o = out
    return (o, lse) if return_lse else o


# ---------------------------------------------------------------------------
# Varlen (packed THD + cu_seqlens) and the ViT qkv + RoPE + attention kernel.
# ---------------------------------------------------------------------------


@aot_factory("fmha_varlen_gfx11")
@lru_cache(maxsize=64)
def _get_varlen_kernel_gfx11(
    device: torch.device,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    causal: bool,
    dtype_str: str,
    softmax_scale: float | None,
    num_waves: int,
    block_n: int,
    vt_rows: int,
    head_group: int | None,
    token_strides: tuple[int, int, int],
    return_lse: bool,
    guard_idle: bool,
    rope: str | None = None,
    skew_v: bool = False,
    prefetch: bool = False,
):
    # Separate JIT launchers by device while sharing the exported object on disk.
    from .flash_attn_varlen_func_gfx11 import (
        build_flash_attn_varlen_func_module_gfx11,
    )

    return build_flash_attn_varlen_func_module_gfx11(
        rope=rope,
        skew_v=skew_v,
        prefetch=prefetch,
        guard_idle=guard_idle,
        num_heads=num_heads,
        head_dim=head_dim,
        causal=causal,
        dtype_str=dtype_str,
        sm_scale=softmax_scale,
        num_waves=num_waves,
        block_n=block_n,
        vt_rows=vt_rows,
        head_group=head_group,
        q_token_stride=token_strides[0],
        k_token_stride=token_strides[1],
        v_token_stride=token_strides[2],
        num_kv_heads=num_kv_heads,
        return_lse=return_lse,
    )


# Non-causal ViT bands measured on gfx1151. Each row gives the inclusive
# maximum Q length, then tiles for <= 4 and > 4 sequences. A tile specifies
# (waves, KV columns, transpose rows). Tuples of wave counts minimize padding.
_ALL_WAVES = (8, 12, 16)
_VIT_D64 = (
    (192, (_ALL_WAVES, 32, 2), (_ALL_WAVES, 32, 2)),
    (255, (8, 32, 2), (8, 32, 2)),
    (383, (8, 32, 2), (_ALL_WAVES, 32, 2)),
    (511, (8, 32, 2), (8, 32, 2)),
    (639, (_ALL_WAVES, 64, 4), (_ALL_WAVES, 32, 2)),
    (767, (8, 64, 2), (8, 64, 2)),
    (1023, (_ALL_WAVES, 64, 4), (_ALL_WAVES, 32, 2)),
    (None, (8, 64, 2), (8, 64, 2)),
)
# The padded K/V rows at D=72 favor 12 waves in more length bands.
_VIT_D72 = (
    (192, (_ALL_WAVES, 32, 2), (_ALL_WAVES, 32, 2)),
    (383, (8, 32, 2), (8, 32, 2)),
    (511, (_ALL_WAVES, 32, 2), (_ALL_WAVES, 32, 2)),
    (639, ((8, 12), 64, 2), (_ALL_WAVES, 32, 2)),
    (767, ((8, 12), 64, 2), (16, 32, 2)),
    (1023, ((12, 16), 64, 2), (16, 32, 2)),
    (1279, (_ALL_WAVES, 64, 2), (_ALL_WAVES, 32, 2)),
    (1535, (12, 64, 2), (12, 64, 2)),
    (2047, (12, 64, 2), ((12, 16), 64, 2)),
    (None, ((12, 16), 64, 2), ((12, 16), 64, 2)),
)


def _vit_tile(bands, max_q, batch):
    for limit, small, large in bands:
        if limit is None or max_q <= limit:
            waves, block_n, vt_rows = small if batch <= 4 else large
            if isinstance(waves, tuple):
                # Each wave computes 16 rows. Prefer more waves on a tie.
                waves = min(waves, key=lambda n: (-max_q % (16 * n), -n))
            return waves, block_n, None, vt_rows


def _gfx1151_vit_tile(dim, batch, length, dtype):
    """H16 self-attention with uniform lengths and contiguous Q/K/V on gfx1151."""
    if dim == 64:
        if batch == 1:
            if length == 264 and dtype == torch.bfloat16:
                return 4, 16
            if 512 <= length <= 768:
                return (7 if length == 512 else 8), 32
        elif 5 <= batch <= 16 and 257 <= length <= 320:
            return 4, 32
    elif dim == 72 and (
        (batch == 1 and length == 768) or (5 <= batch <= 16 and 897 <= length <= 960)
    ):
        return 12, 64
    return None


def _causal_tile(max_q, max_k, head_dim):
    # Smaller Q blocks balance work across the diagonal. A long prefill
    # or a large query chunk over a long prefix benefits from 256 rows.
    if head_dim <= 64:
        return 8, 64, None, 2
    if head_dim > 128:
        # A 64-key tile no longer fits in LDS at D=256.
        return 8, 32, None, 8
    chunk = max_k >= 2 * max_q
    if max_k >= 4096 and (max_q >= 6144 or (chunk and max_q >= 512)):
        return 16, 64, None, 8
    if chunk:
        return 8, 64, None, 8
    return 8, 32, None, 2


def _gfx1151_decode_tile(batch, heads, kv_heads, max_q, max_k):
    # Causal D64 with short queries. MHA and GQA reuse KV differently.
    if heads != kv_heads and batch == 1:
        if max_k <= 1024:
            return _causal_tile(max_q, max_k, 64)
        return 4, 48, None, 4
    if heads == kv_heads and batch <= 2:
        return 4, 32, None, 8
    if heads == 8 and kv_heads <= 2 and 11 <= batch <= 15:
        return 1, 32, None, 2
    if (heads, kv_heads) == (16, 4) and (
        (6 <= batch <= 8 and max_k >= 1536) or 11 <= batch <= 12
    ):
        return 1, 16, None, 8
    if (heads, kv_heads) == (14, 2) and 9 <= batch <= 12:
        return 1, 16, None, 8
    if (heads, kv_heads) == (16, 8) and batch >= 8 and max_k >= 4096:
        return 2, 48, None, 8
    if batch <= 3 or (heads != kv_heads and batch <= 8):
        return 2, 32, None, 8
    if heads == kv_heads and (batch <= 8 or heads >= 32):
        return 1, 16, None, 8
    return 2, 48, None, 8


@lru_cache(maxsize=256)
def _gfx11_varlen_config(
    arch: str,
    max_seqlen_q: int,
    max_seqlen_k: int,
    num_heads: int,
    head_dim: int,
    batch: int,
    causal: bool,
) -> tuple[int, int, int | None, int]:
    """Return (waves, block_n, head_group, vt_rows) for general varlen calls.

    The causal and ViT rules were selected on gfx1151 and are shared across
    gfx11. ViT bands use Q length even for cross-attention. The dense fallback
    is architecture-specific. Only that fallback can group heads, on gfx1151
    at D=128 with both lengths at least 4096.
    """
    if causal:
        return _causal_tile(max_seqlen_q, max_seqlen_k, head_dim)
    if head_dim <= 64:
        return _vit_tile(_VIT_D64, max_seqlen_q, batch)
    if head_dim <= 72:
        return _vit_tile(_VIT_D72, max_seqlen_q, batch)
    waves, block_n, head_group = _gfx11_config(
        arch, max_seqlen_q, max_seqlen_k, num_heads, head_dim, batch=batch, causal=False
    )
    return waves, block_n, head_group, 2


def _gfx11_varlen_rope_config(
    max_seqlen: int, num_heads: int, batch: int
) -> tuple[int, int]:
    """(num_waves, block_n) for the gfx11 varlen kernel with RoPE in the kernel.

    Every query block rotates the K tiles it walks, so fewer, larger query
    blocks pay less for it than in the plain varlen kernel. Measured on gfx1151
    with 16-head and 12-head head_dim-64 ViTs on the 863 cu_seqlens patterns of
    a recorded vLLM video workload (1-16 images of 144-8160 tokens), weighted by
    call count:

    - query tile: 128 rows (8 waves) for sequences under 512 tokens (192 and
      256 rows lost 1-7% there). Longer ones take 512 rows (32 waves) when that
      pads the longest sequence at most 3% more than 192 rows (12 waves) and
      still gives at least 64 workgroups; otherwise 256 rows (16 waves) from
      3000 tokens, which gained 2% over 192 rows, and 192 rows below.
    - KV tile: 64 keys (4-12% faster than 32) unless there are more than four
      sequences of under 512 tokens, where 32 keys keep more blocks resident.

    The default uses two keys per V transpose write. The caller adjusts
    the tiles for single-image RoPE on gfx1151.
    """
    block_n = 32 if max_seqlen < 512 and batch > 4 else 64
    if max_seqlen < 512:
        return 8, block_n

    def padded(rows: int) -> int:
        return -(-max_seqlen // rows) * rows

    big_blocks = -(-max_seqlen // 512) * num_heads * batch
    if padded(512) <= 1.03 * padded(192) and big_blocks >= 64:
        return 32, block_n
    return (16 if max_seqlen >= 3000 else 12), block_n


def _valid_cu_seqlens(cu, device):
    return (
        torch.is_tensor(cu)
        and cu.dtype == torch.int32
        and cu.dim() == 1
        and cu.numel() >= 2
        and cu.device == device
    )


def _varlen_output(out, shape, source):
    if out is not None and out.is_contiguous() and out.data_ptr() % 16 == 0:
        return out
    return source.new_empty(shape)


def _gfx11_varlen_unsupported_reason(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    *,
    softmax_scale=None,
    out=None,
) -> str | None:
    """Check the input contract before tile selection and buffer checks. Accept
    packed THD bf16 / f16 with ``head_dim % 8 == 0``, GQA by head ratio, int32
    ``cu_seqlens`` of equal length on the device, a float ``softmax_scale`` of at
    least 1e-28 and an ``out`` of q's shape, dtype and device. Causal takes
    separate tables: the mask is bottom-right aligned, as in flash-attn."""
    if not (torch.is_tensor(q) and q.is_cuda):
        return "q must be a CUDA tensor"
    device = q.device
    if not (k.device == device and v.device == device):
        return "q / k / v must be on one device"
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        return "q / k / v must be packed [total, heads, head_dim]"
    if k.shape != v.shape:
        return f"k / v shapes differ: {tuple(k.shape)} / {tuple(v.shape)}"
    if q.dtype not in (torch.bfloat16, torch.float16):
        return f"dtype {q.dtype} (bf16 / f16 only)"
    if not (q.dtype == k.dtype == v.dtype):
        return f"q / k / v dtype must match: {q.dtype} / {k.dtype} / {v.dtype}"
    _, num_heads, head_dim = q.shape
    _, num_kv_heads, kv_dim = k.shape
    if head_dim != kv_dim or head_dim % 8 != 0 or head_dim == 0:
        return f"head_dim {head_dim} / {k.shape[2]} (must match and be a multiple of 8)"
    if num_kv_heads < 1 or num_heads % num_kv_heads != 0:
        return f"{num_heads} heads over {num_kv_heads} K/V heads"
    if not _valid_cu_seqlens(cu_seqlens_q, device):
        return f"cu_seqlens_q must be a 1-D int32 tensor of 2+ entries on {device}"
    if cu_seqlens_k is not cu_seqlens_q and not _valid_cu_seqlens(cu_seqlens_k, device):
        return f"cu_seqlens_k must be a 1-D int32 tensor of 2+ entries on {device}"
    if cu_seqlens_q.numel() != cu_seqlens_k.numel():
        return "cu_seqlens_q / cu_seqlens_k lengths differ"
    try:
        max_q, max_k = int(max_seqlen_q), int(max_seqlen_k)
    except (TypeError, ValueError):
        return "max_seqlen_q / max_seqlen_k must be ints"
    if max_q < 1 or max_k < 0:
        return "max_seqlen_q must be at least 1 and max_seqlen_k at least 0"
    if softmax_scale is not None and (
        torch.is_tensor(softmax_scale) or not (0 < float(softmax_scale) < float("inf"))
    ):
        return "softmax_scale must be a positive finite float"
    if softmax_scale is not None and float(softmax_scale) < _MIN_SOFTMAX_SCALE:
        return (
            f"softmax_scale must be at least {_MIN_SOFTMAX_SCALE:g}: the kernel "
            "masks keys at -1e30 in raw score units and applies the scale "
            "afterwards, so a smaller scale lets masked keys leak probability"
        )
    if out is not None:
        if out.shape != q.shape or out.dtype != q.dtype or out.device != device:
            return "out must have q's shape, dtype and device"
        if _has_unsupported_internal_overlap(out):
            return "out must not have internal overlap or unsupported striding"
        # Other query blocks can still be reading K/V when this block writes O.
        if any(
            _storage_overlaps(out, t) for t in (q, k, v, cu_seqlens_q, cu_seqlens_k)
        ):
            return "out must not overlap an input"
    return None


@call_warm_up.replayed_entry(
    "flydsl_flash_attn_varlen_func",
    variants=f"{__package__}.varlen_replay:variants",
)
def flash_attn_varlen_func_gfx11(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    *,
    softmax_scale=None,
    causal=False,
    out=None,
    return_lse=False,
    arch="",
    allow_fallback=False,
):
    """``flydsl_flash_attn_varlen_func`` for a gfx11 device. Raises ValueError
    for unsupported calls. AOT replay can skip unsupported synthetic shapes
    with ``allow_fallback=True``. Returns ``out``
    (``[total_q, H, D]``), or ``(out, lse)`` with ``return_lse`` (lse fp32
    ``[H, total_q]``, flash-attn's varlen convention)."""
    why = _gfx11_varlen_unsupported_reason(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale=softmax_scale,
        out=out,
    )
    if why is not None:
        if allow_fallback:
            return None
        raise ValueError(
            f"flydsl_flash_attn_varlen_func (gfx11) does not take this call: {why}"
        )
    max_seqlen_q, max_seqlen_k = int(max_seqlen_q), int(max_seqlen_k)
    softmax_scale = None if softmax_scale is None else float(softmax_scale)
    causal = bool(causal)
    total_q, num_heads, head_dim = q.shape
    total_k, num_kv_heads, _ = k.shape
    batch = cu_seqlens_q.numel() - 1
    tile = None
    if (
        arch == "gfx1151"
        and not causal
        and not return_lse
        and num_heads == num_kv_heads == 16
        and head_dim in (64, 72)
        and max_seqlen_q == max_seqlen_k
        and total_q == total_k == batch * max_seqlen_q
    ):
        tile = _gfx1151_vit_tile(head_dim, batch, max_seqlen_q, q.dtype)
    if (
        tile is not None
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
    ):
        num_waves, block_n = tile
        head_group, vt_rows = None, 2
    elif (
        causal
        and arch == "gfx1151"
        and head_dim == 64
        and not return_lse
        and 1 <= max_seqlen_q <= 9
        and 1023 <= max_seqlen_k <= 8192
        and 1 <= batch <= 64
        and total_q == batch * max_seqlen_q
        and total_k == batch * max_seqlen_k
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
    ):
        num_waves, block_n, head_group, vt_rows = _gfx1151_decode_tile(
            batch, num_heads, num_kv_heads, max_seqlen_q, max_seqlen_k
        )
    elif (
        causal
        and arch == "gfx1151"
        and (num_heads, num_kv_heads, head_dim) == (8, 2, 128)
        and max_seqlen_q <= 16
        and 1 <= batch <= 64
        and 1024 <= max_seqlen_k <= 4096
        and total_q == batch * max_seqlen_q
        and total_k == batch * max_seqlen_k
        and q.dtype == torch.bfloat16
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
    ):
        # Short speculative decode uses one query block per head. Smaller
        # batches benefit from wider KV tiles on gfx1151.
        if batch <= 2:
            num_waves, block_n = 4, 48
        elif batch < 8:
            num_waves, block_n = 2, 32
        else:
            # One wave won with both fixed and rotating inputs at batches 24-30.
            num_waves = 1 if 24 <= batch <= 30 else 2
            block_n = 16
        head_group, vt_rows = None, 8
    else:
        num_waves, block_n, head_group, vt_rows = _gfx11_varlen_config(
            arch, max_seqlen_q, max_seqlen_k, num_heads, head_dim, batch, causal
        )
    if allow_fallback and lds_bytes(head_dim, block_n, False) > LDS_LIMIT_BYTES:
        return None
    # Switching the current device costs several microseconds; a 208-token ViT
    # image takes 13. Only do it when q lives on another device.
    device = q.device
    device_ctx = (
        nullcontext()
        if device.index == torch.cuda.current_device()
        else torch.cuda.device(device.index)
    )
    with device_ctx:
        stream = torch.cuda.current_stream(device.index)
        # Inputs may have been allocated on a different stream.
        for tensor in (q, k, v, cu_seqlens_q):
            tensor.record_stream(stream)
        if cu_seqlens_k is not cu_seqlens_q:
            cu_seqlens_k.record_stream(stream)
        if out is not None:
            out.record_stream(stream)
        q_c, k_c, v_c = _readable(q), _readable(k), _readable(v)
        cu_q, cu_k = cu_seqlens_q.contiguous(), cu_seqlens_k.contiguous()
        # Size-one token dimensions can have arbitrary strides. K and V
        # share a shape and dtype, but their packed row strides may differ.
        q_width = num_heads * head_dim
        kv_width = num_kv_heads * head_dim
        q_stride = q_c.stride(0) if total_q > 1 else q_width
        k_stride = k_c.stride(0) if total_k > 1 else kv_width
        v_stride = v_c.stride(0) if total_k > 1 else kv_width
        q_span = (max_seqlen_q - 1) * q_stride + q_width
        kv_span = (max_seqlen_k - 1) * max(k_stride, v_stride) + kv_width
        if max(q_span, kv_span) * q.element_size() >= _BUFFER_LIMIT_BYTES:
            if allow_fallback:
                return None
            raise ValueError("one sequence of q/k/v must be smaller than 2 GiB")
        o = _varlen_output(out, q.shape, q)
        if not allow_fallback and (
            q_c is not q
            or k_c is not k
            or v_c is not v
            or (out is not None and o is not out)
        ):
            warnings.warn(
                "flydsl_flash_attn_varlen_func copies Q/K/V or out. "
                "Use aligned packed inputs and a contiguous, aligned output.",
                stacklevel=4,
            )
        lse = (
            torch.empty(num_heads, total_q, dtype=torch.float32, device=device)
            if return_lse
            else None
        )
        exe = _get_varlen_kernel_gfx11.lazy(
            device=device,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            causal=causal,
            dtype_str=_torch_dtype_to_str(q.dtype),
            softmax_scale=softmax_scale,
            num_waves=num_waves,
            block_n=block_n,
            vt_rows=vt_rows,
            head_group=head_group,
            # The skew paid off on gfx1151 for plain varlen, not fused RoPE.
            skew_v=arch == "gfx1151" and head_dim in (64, 128, 256),
            # Only the longer causal D128 chunk tile benefits from the extra
            # live K/V operands. Keep the original order for LSE and short KV.
            prefetch=(
                arch == "gfx1151"
                and causal
                and not return_lse
                and head_dim == 128
                and (num_waves, block_n, vt_rows) == (8, 64, 8)
                and max_seqlen_k >= 128
            ),
            # Skip idle blocks when padding accounts for most of the grid.
            # Causal blocks may have no visible keys even with little padding.
            guard_idle=(
                total_q < batch * max_seqlen_q
                if causal
                else 2 * total_q < batch * max_seqlen_q
            ),
            token_strides=(q_stride, k_stride, v_stride),
            return_lse=return_lse,
        )
        launch_varlen(
            exe,
            q_c,
            k_c,
            v_c,
            o,
            cu_q,
            cu_k,
            batch,
            max_seqlen_q,
            stream=stream,
            return_lse=return_lse,
            rope=None,
            lse=lse,
        )
        if out is not None and o is not out:
            out.copy_(o)
            o = out
    return (o, lse) if return_lse else o


# Single-image H16 D64 on gfx1151, with matching QKV and RoPE dtypes.
# Inclusive token ranges and (waves, KV columns, transpose rows).
_GFX1151_ROPE_TILES = {
    "f16": ((1281, 1536, (12, 48, 2)),),
    "bf16": (
        (1345, 1408, (8, 64, 4)),
        (1409, 1440, (18, 96, 2)),
        (1441, 1536, (8, 64, 4)),
        (1537, 1600, (20, 80, 4)),
    ),
}


_ROPE_DTYPES = {torch.bfloat16: "bf16", torch.float16: "f16", torch.float32: "f32"}


@call_warm_up.replayed_entry(
    "flydsl_flash_attn_varlen_qkv_rope_fwd",
    variants=f"{__package__}.varlen_replay:variants",
)
def flash_attn_varlen_qkv_rope_fwd_gfx11(
    qkv: torch.Tensor,
    num_heads: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    softmax_scale: float | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """``flydsl_flash_attn_varlen_qkv_rope_fwd`` for a gfx11 device: the caller
    has checked the arch. Returns ``[total, H, D]`` (``out`` if given), or None
    when the call is not supported here, so the caller keeps its unfused path:
    bf16 / f16 qkv, ``head_dim % 16 == 0``, int32 ``cu_seqlens``, bf16, f16 or fp32
    ``cos`` / ``sin`` of ``[total, D/2]``, a float ``softmax_scale`` of at least
    1e-28."""
    if not (torch.is_tensor(qkv) and qkv.is_cuda) or num_heads < 1:
        return None
    if qkv.dim() == 0 or qkv.dtype not in (torch.bfloat16, torch.float16):
        return None
    device = qkv.device
    shape = qkv.shape
    total = shape[0]
    if len(shape) == 4:
        if shape[1] != 3 or shape[2] != num_heads:
            return None
        head_dim = shape[3]
        inner_ok = qkv.stride()[1:] == (num_heads * head_dim, head_dim, 1)
    elif qkv.dim() in (2, 3):
        if qkv.dim() == 3 and qkv.shape[1] != 1:
            return None
        width = qkv.shape[-1]
        if width % (3 * num_heads):
            return None
        head_dim = width // (3 * num_heads)
        inner_ok = qkv.stride(-1) == 1
    else:
        return None
    if not inner_ok or head_dim < 1 or head_dim % 16 != 0 or total < 1:
        return None
    tok = qkv.stride(0) if total > 1 else 3 * num_heads * head_dim
    if tok < num_heads * head_dim or tok % 8 != 0 or qkv.data_ptr() % 16 != 0:
        return None
    for t in (cos, sin):
        if (
            not torch.is_tensor(t)
            or t.dim() != 2
            or t.shape != (total, head_dim // 2)
            or t.dtype not in _ROPE_DTYPES
            or t.device != device
            or t.stride(1) != 1
            or (t.stride(0) * t.element_size()) % 16 != 0
            or t.data_ptr() % 16 != 0
        ):
            return None
    if cos.dtype != sin.dtype or cos.stride(0) != sin.stride(0):
        return None
    if not _valid_cu_seqlens(cu_seqlens, device):
        return None
    try:
        max_seqlen = int(max_seqlen)
    except (TypeError, ValueError):
        return None
    if max_seqlen < 1:
        return None
    if softmax_scale is not None:
        # Below the floor masked tail keys would leak probability.
        if torch.is_tensor(softmax_scale) or not (
            _MIN_SOFTMAX_SCALE <= float(softmax_scale) < float("inf")
        ):
            return None
        softmax_scale = float(softmax_scale)
    if out is not None and (
        out.shape != (total, num_heads, head_dim)
        or out.dtype != qkv.dtype
        or out.device != device
        or _has_unsupported_internal_overlap(out)
        or any(_storage_overlaps(out, t) for t in (qkv, cos, sin, cu_seqlens))
    ):
        return None
    # Per-sequence buffer descriptors address with 32-bit byte offsets.
    if ((max_seqlen - 1) * tok + 3 * num_heads * head_dim) * 2 >= _BUFFER_LIMIT_BYTES:
        return None
    if (
        (max_seqlen - 1) * cos.stride(0) + head_dim // 2
    ) * cos.element_size() >= _BUFFER_LIMIT_BYTES:
        return None

    batch = cu_seqlens.numel() - 1
    num_waves, block_n = _gfx11_varlen_rope_config(max_seqlen, num_heads, batch)
    rope = _ROPE_DTYPES[cos.dtype]
    vt_rows = 2
    if (
        num_waves == 12
        and batch == 1
        and num_heads == 16
        and head_dim == 64
        and rope in _GFX1151_ROPE_TILES
    ):
        from aiter.jit.utils.chip_info import get_gfx_runtime_device

        if get_gfx_runtime_device(device.index) == "gfx1151":
            if rope == "f16":
                # Fit up to five query blocks per head with at most 16 waves.
                vt_rows = 4
                if max_seqlen <= 5 * 16 * 16:
                    num_waves = max(8, -(-max_seqlen // (5 * 16)))
            if (
                qkv.dtype == cos.dtype
                and total == max_seqlen
                and qkv.is_contiguous()
                and cos.is_contiguous()
                and sin.is_contiguous()
            ):
                for lo, hi, tile in _GFX1151_ROPE_TILES[rope]:
                    if lo <= total <= hi:
                        num_waves, block_n, vt_rows = tile
                        break
    # Wide heads can fit a single 32-key tile even when 64 keys exceed LDS.
    if lds_bytes(head_dim, block_n, False) > LDS_LIMIT_BYTES:
        block_n = 32
        if lds_bytes(head_dim, block_n, False) > LDS_LIMIT_BYTES:
            return None
    head_group = None
    # All three accepted layouts have the same contiguous inner projection.
    q, k, v = qkv.view(total, 3, num_heads, head_dim).unbind(1)
    device_ctx = (
        nullcontext()
        if device.index == torch.cuda.current_device()
        else torch.cuda.device(device.index)
    )
    with device_ctx:
        stream = torch.cuda.current_stream(device.index)
        for tensor in (qkv, cu_seqlens, cos, sin):
            tensor.record_stream(stream)
        if out is not None:
            out.record_stream(stream)
        o = _varlen_output(out, (total, num_heads, head_dim), qkv)
        exe = _get_varlen_kernel_gfx11.lazy(
            device=device,
            num_heads=num_heads,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            causal=False,
            dtype_str=_torch_dtype_to_str(qkv.dtype),
            softmax_scale=softmax_scale,
            num_waves=num_waves,
            block_n=block_n,
            vt_rows=vt_rows,
            head_group=head_group,
            guard_idle=2 * total < batch * max_seqlen,
            token_strides=(tok, tok, tok),
            return_lse=False,
            rope=rope,
        )
        cu = cu_seqlens.contiguous()
        launch_varlen(
            exe,
            q,
            k,
            v,
            o,
            cu,
            cu,
            batch,
            max_seqlen,
            stream=stream,
            return_lse=False,
            rope=rope,
            cos=cos,
            sin=sin,
        )
        if out is not None and o is not out:
            out.copy_(o)
            o = out
    return o
