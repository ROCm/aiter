# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL fp8 paged unified attention on gfx950.

The fmha_gfx950 builder serves prefill and, by default, decode (1-token rows).
FlyDSL pa_decode takes shuffled-cache decode instead once ``pa_decode`` sets
``SUPPORTS_FP8_QUERY``. Causal calls outside the routing region return None so
the caller falls back to the Triton wrapper (Gluon on gfx950).
"""

from __future__ import annotations

import math
import os
from functools import lru_cache

import torch
from flydsl.utils.env import runtime as _flydsl_runtime

from aiter import logger
from aiter.ops.unified_attention import _pa_decode_env

from .kernels.flash_attn_func_fp8_gfx950 import (
    _FP8_MAX_FLAT_ELEMS,
    _fp8_auto_block_m,
    _fp8_rescale_threshold,
    _gpu_arch_cached,
    _is_valid_softmax_scale,
    _num_cu,
)
from .kernels.fmha_gfx950.flash_attn_fp8_gfx950 import (
    build_flash_attn_dualwave_swp_fp8_module,
)
from .kernels.fmha_gfx950.op_combine import dualwave_splitk_workspace_elems

__all__ = ["flydsl_unified_attention"]


def is_flydsl_available(device_index: int) -> bool:
    # The adapter's import boundary already handles an absent FlyDSL package.
    return _gpu_arch_cached(device_index) == "gfx950"


# Page size is structural, not a builder parameter: the paged path addresses KV
# in BLOCK_N-sized pages and BLOCK_N is pinned at 64 by the MFMA tile.
_PAGE_SIZE = 64
# Smaller cache pages (vLLM ROCM_AITER_FA uses 16) run on the packed linear body only.
_SUBPAGE_SIZES = (16, 32)

# Head dims the kernel builds: 128 everywhere, 256 only on the packed BN64 body over the linear cache.
_HEAD_DIM = 128
_PACKED_HEAD_DIMS = (128, 256)

# Vectorization width of the shuffled 5D KV cache: 16 fp8 elements = one
# 128-bit dwordx4.
_KV_VEC_SIZE = 16


# The default (unpacked) body stages the block table through a fixed LDS window of
# PAGED_BT_LDS_SIZE=2048 entries. Past that the stager writes only
# `local_tile < segment_tiles` slots and silently drops the remaining page ids --
# wrong output, not a fault -- so its KV length is capped here: 2048 pages * 64
# tokens = 131072 tokens. The packed BN64 body (_PACKED_BN64_GROUPS) reads page
# ids straight from the table with s_buffer_load and has no such cap.
_MAX_KV_TILES = 2048

_FP8_DTYPE = torch.float8_e4m3fn

# GQA group sizes routed to the packed BN64 body. Group 1 is deliberately absent:
# packing one head per group is a no-op, so it keeps the unpacked body.
_PACKED_BN64_GROUPS = (3, 4, 6, 8, 16)

# KV head count of the AOT-built keys (Qwen3-VL); aiter/aot/flydsl/unified_attention.py
# enrolls GQA groups _PACKED_BN64_GROUPS at this count.
_AOT_NUM_KV_HEADS = 4

# Packed BN64 split-KV (bf16 output, query rows > 1). Each q-block's KV tiles are split evenly into S parts;
# S is a power of two from the tiles-per-split target x, which aims to fill _SPLIT_FILL_WGS workgroups
# (_SPLIT_FILL_WGS / num_wgs), is capped so a split keeps at least _SPLIT_MIN_TILES 64-token tiles, and is
# floored so a split holds at most _SPLIT_MAX_TILES tiles. Fit on forced-split oracle data for single-sequence
# extend and causal prefill (2026-12-07 sweep); the min-tiles floor bounds the per-split partial and combine
# overhead. Decode (one row per sequence) keeps the single-pass body.
_SPLIT_FILL_WGS = 512
_SPLIT_MIN_TILES = 12
_SPLIT_MAX_TILES = 256
_SPLIT_ROUND_BIAS = 0.35
_SPLIT_S_MAX = 16


def _packed_kv_splits(
    num_wgs: int, max_seqlen_k: int, max_seqlen_q: int, total_q: int, num_seqs: int
) -> int:
    if max_seqlen_q == 1:
        return 1
    tiles = max_seqlen_k / _PAGE_SIZE
    x = max(
        min(_SPLIT_FILL_WGS / num_wgs, tiles / _SPLIT_MIN_TILES),
        tiles / _SPLIT_MAX_TILES,
    )
    if x <= 0:
        return 1
    s = 2 ** math.floor(math.log2(x) + _SPLIT_ROUND_BIAS)
    return max(1, min(_SPLIT_S_MAX, s))


# Per-tile split policy (CPU mirror of the planned device-side rule; not wired into dispatch). Each q tile j of a
# sequence gets its own S from c = its causal KV tile count and tot = the batch's total tile cost. F and TMIN are
# provisional, fitted on 21 rows; stage 4 refits them.
_SPLIT_TILE_F = 1536.0
_SPLIT_TILE_TMIN = 16


def _split_tile_cost_exact(q_lens, kv_lens, bq, hkv) -> int:
    # Per-tile cost = min(ceil((c + (j+1)*bq)/64), ceil(kv/64)), as init_tile_bounds computes it
    # (causal_end = q_start + BLOCK_M//G + delta, clamped by the KV tile count). With kv = c + q this equals
    # ceil((c + min((j+1)*bq, q))/64).
    total = 0
    for q, kv in zip(q_lens, kv_lens):
        c = kv - q
        for j in range(-(-q // bq)):
            total += min(-(-(c + (j + 1) * bq) // _PAGE_SIZE), -(-kv // _PAGE_SIZE))
    return total * hkv


def _split_tile_cost_total(q_lens, kv_lens, bq, hkv) -> float:
    # Closed form of the exact sum with the per-tile ceil replaced by +0.5 on average.
    total = 0.0
    for q, kv in zip(q_lens, kv_lens):
        c = kv - q
        nb = -(-q // bq)
        total += (
            nb * (c / 64 + 0.5) + bq * nb * (nb - 1) / 128 + (q - bq * (nb - 1)) / 64
        )
    return total * hkv


def _split_scap(
    max_seqlen_k: int, tmin: int = _SPLIT_TILE_TMIN, tmax: int = _SPLIT_MAX_TILES
) -> int:
    tiles_max = -(-max_seqlen_k // _PAGE_SIZE)
    x = max(tiles_max / tmin, tiles_max / tmax)
    if x <= 0:
        return 1
    s = 2 ** math.floor(math.log2(x) + _SPLIT_ROUND_BIAS)
    s = max(1, min(_SPLIT_S_MAX, s))
    return s if s >= 2 else 1


def _split_tile_s(
    c,
    tot,
    s_cap: int,
    F: float = _SPLIT_TILE_F,
    tmin: int = _SPLIT_TILE_TMIN,
    tmax: int = _SPLIT_MAX_TILES,
) -> int:
    # Division- and log-free, as the device evaluates it: x = max(min(F*c/tot, c/tmin), c/tmax) is compared
    # against 2**(k-0.35) by cross-multiplication
    # (floor(log2 x + 0.35) >= k <=> x >= 2**k / 2**0.35); e counts the thresholds k = 1..4 reached.
    bias = 2.0**_SPLIT_ROUND_BIAS
    e = 0
    for k in range(1, 5):
        t = (2.0**k) / bias
        # max(min(a, b), m) >= t <=> (a >= t or m >= t) and (b >= t or m >= t)
        ge = (F * c >= t * tot or c >= t * tmax) and (c >= t * tmin or c >= t * tmax)
        e += 1 if ge else 0
    return min(1 << e, max(1, min(_SPLIT_S_MAX, s_cap)))


def _split_tile_scap(max_seqlen_k, max_seqlen_q, total_q, num_seqs, hkv) -> int:
    # Grid y for the per-tile policy: an upper bound on every tile's _split_tile_s from host scalars.
    # _split_tile_s is monotone (non-decreasing in c, non-increasing in tot), so evaluate it at an upper bound
    # on c and a lower bound on tot with the same thresholds and rounding.
    # c: a tile's causal KV tile count is at most its sequence's, so c <= ceil(max_seqlen_k / 64).
    # tot: write _split_tile_cost_total's per-sequence term with a = bq (nb - 1) as
    # nb c / 64 + nb / 2 + a (nb - 2) / 128 + q / 64; a = 0 when nb = 1, so the third part is >= 0 and
    # term >= c_b / 64 + 1/2 + q_b / 64 (nb >= 1, c_b = kv_b - q_b >= 0 under causal). The longest-KV sequence
    # has c >= max_seqlen_k - max_seqlen_q, so
    # tot >= Hkv * ((max_seqlen_k - max_seqlen_q) / 64 + num_seqs / 2 + total_q / 64).
    # Tight when one sequence dominates the cost; loose (up to 8x) when many sequences carry long contexts,
    # which only adds dead workgroups that exit at entry.
    c_max = -(-max_seqlen_k // _PAGE_SIZE)
    tot_lb = hkv * (
        max(max_seqlen_k - max_seqlen_q, 0) / 64.0 + num_seqs / 2.0 + total_q / 64.0
    )
    return _split_tile_s(c_max, tot_lb, _SPLIT_S_MAX)


def _cap_splits_for_workspace(
    splits: int, total_q: int, num_q_heads: int, head_dim: int
) -> int:
    # Writers use a 32-bit byte voffset and the C ABI passes the shape as i32.
    s = 1
    while (
        s * 2 <= splits
        and dualwave_splitk_workspace_elems(total_q, num_q_heads, s * 2, head_dim) * 4
        <= 2**32
    ):
        s *= 2
    return s


# Lanes per wave in packed BN64's cu_seqlens_q scan.
_SCAN_LANES = 64

# batch_chunks is a compile-time unroll of the scan, so it is bucketed to keep the
# key space (and the AOT list) finite. The kernel tolerates an oversized value:
# lanes past the batch re-read the last entry and are masked out of the vote.
# Above 32 chunks the kernel spills (VGPR/SGPR scratch) and the scan cost grows
# with the chunk count, so 32 is the ceiling: B <= 2047.
_BATCH_CHUNK_BUCKETS = (1, 2, 4, 8, 16, 32)
_MAX_BATCH_NONCAUSAL = _BATCH_CHUNK_BUCKETS[-1] * _SCAN_LANES - 1
# Causal batches past this chunk count decline to the Triton wrapper (it has a
# causal path), so only non-causal enrolls the larger buckets.
_CAUSAL_MAX_BATCH_CHUNKS = 8


def _buckets_for(causal: bool) -> tuple:
    if causal:
        return tuple(b for b in _BATCH_CHUNK_BUCKETS if b <= _CAUSAL_MAX_BATCH_CHUNKS)
    return _BATCH_CHUNK_BUCKETS


def _bucket_batch_chunks(num_seqs: int, causal: bool):
    """Smallest bucket covering ceil((num_seqs + 1) / 64) chunks, or None."""
    need = -(-(num_seqs + 1) // _SCAN_LANES)
    for bucket in _buckets_for(causal):
        if need <= bucket:
            return bucket
    return None


# A/B prototype: AITER_UA_XCD_REMAP=<g> puts g adjacent slots (all KV heads) of the packed BN64 grid on one
# XCD per visit (0 = off). AITER_UA_XCD_INTERLEAVE=auto|0|1 overrides the rank-major order choice.
_XCD_REMAP = int(os.environ.get("AITER_UA_XCD_REMAP", "0"))
if _XCD_REMAP not in (0, 1, 2, 4, 8, 16):
    raise ValueError(
        f"AITER_UA_XCD_REMAP must be one of 0,1,2,4,8,16, got {_XCD_REMAP}"
    )
_XCD_INTERLEAVE = os.environ.get("AITER_UA_XCD_INTERLEAVE", "auto")
if _XCD_INTERLEAVE not in ("auto", "0", "1"):
    raise ValueError(
        f"AITER_UA_XCD_INTERLEAVE must be auto, 0 or 1, got {_XCD_INTERLEAVE!r}"
    )

# Test-only: AITER_UA_SPLIT_SCAP=<n> raises the split-KV grid's S_cap above the host's s so dead split workgroups
# exist (0 = S_cap is s); AITER_UA_WS_NAN_FILL=1 NaN-fills the workspace before launch, proving unused rows are
# never read. Read at import, like the XCD knobs, so S_cap reaches the kernel cache key.
_SPLIT_SCAP_FORCE = int(os.environ.get("AITER_UA_SPLIT_SCAP", "0"))
if _SPLIT_SCAP_FORCE not in (0, 1, 2, 4, 8, 16):
    raise ValueError(
        f"AITER_UA_SPLIT_SCAP must be one of 0,1,2,4,8,16, got {_SPLIT_SCAP_FORCE}"
    )
_WS_NAN_FILL = os.environ.get("AITER_UA_WS_NAN_FILL", "0") == "1"

# AITER_UA_SPLIT_POLICY=host|tile. tile: causal multi-sequence split-KV batches pick a per-tile split count on
# device (_split_tile_s); grid y is the host bound _split_tile_scap. Read at import into the kernel cache key.
_SPLIT_POLICY = os.environ.get("AITER_UA_SPLIT_POLICY", "host")
if _SPLIT_POLICY not in ("host", "tile"):
    raise ValueError(
        f"AITER_UA_SPLIT_POLICY must be host or tile, got {_SPLIT_POLICY!r}"
    )
# AITER_UA_SPLIT_TILE_MAX_WGS: tile policy engages only when the host grid has at most this many WGs; default
# 2 x num_cu (None). A full grid gains nothing from splitting and pays for the combine launch.
_SPLIT_TILE_MAX_WGS = (
    int(os.environ["AITER_UA_SPLIT_TILE_MAX_WGS"])
    if "AITER_UA_SPLIT_TILE_MAX_WGS" in os.environ
    else None
)
_SPLIT_TILE_PARAMS = (
    _SPLIT_TILE_F,
    _SPLIT_TILE_TMIN,
    _SPLIT_MAX_TILES,
    _SPLIT_ROUND_BIAS,
)


# Packed BN64 adds batch_chunks and interleaved to the key, so it is several times
# the base config space; a thrash would retrace (~75 ms per flyc.compile).
@lru_cache(maxsize=512)
def _get_kernel(
    num_heads: int,
    num_kv_heads: int,
    causal: bool,
    out_dtype_str: str,
    shuffled_kv_cache: bool,
    rescale_threshold: float,
    block_m: int,
    packed_bn64: bool = False,
    batch_chunks: int = 1,
    interleaved: bool = False,
    kv_strides: tuple | None = None,
    kv_page_size: int = _PAGE_SIZE,
    head_dim: int = _HEAD_DIM,
    num_kv_splits: int = 1,
    xcd_remap: int = 0,
    split_tile: tuple | None = None,
):
    """Cache only build-time specializations, not runtime batch/sequence sizes.

    ``packed_bn64`` selects the conventional BN64 body with the GQA group packed
    into M; that body fixes block_m=128 itself, so ``block_m`` is ignored for it.
    It alone takes ``batch_chunks`` (64-lane cu_seqlens_q scan chunks, at least
    ceil((num_seqs + 1) / 64)) and ``interleaved`` (rank-major q-block order).
    ``kv_strides`` is the linear cache's (page, token, head) stride, None when dense.
    """
    variant = (
        {
            "body_variant": "conventional_bn64",
            "gqa_pack_m": True,
            "batch_chunks": batch_chunks,
            "interleaved": interleaved,
            "xcd_remap": xcd_remap,
            "split_tile": split_tile,
        }
        if packed_bn64
        else {}
    )
    return build_flash_attn_dualwave_swp_fp8_module(
        num_heads=num_heads,
        head_dim=head_dim,
        num_kv_heads=num_kv_heads,
        causal=causal,
        varlen=True,
        cross_seqlen=True,
        paged=True,
        kv_cache_layout="shuffled" if shuffled_kv_cache else "linear",
        out_dtype=out_dtype_str,
        rescale_threshold=rescale_threshold,
        block_m=block_m,
        batch_interleave_group=1,
        num_kv_splits=num_kv_splits,
        kv_strides=kv_strides,
        kv_page_size=kv_page_size,
        **variant,
    )


# FlyDSL pa_decode route for all-decode calls on the shuffled fp8 KV cache. The
# partition cap is a host-only rule; the GPU planner refreshes task bounds.
_PA_DECODE_TILE = 256  # pa_decode's fixed context_partition_size
_PA_DECODE_MAX_NP = 32
# Target workgroups per CU for one launch. Measured best on gfx950 for both
# pa_decode tile variants: 144 VGPRs with wide KV addressing (3 WGs/CU resident)
# and 114 VGPRs without (4 resident). More WGs per CU adds partitions and reduce
# work without raising in-flight loads.
_PA_DECODE_WGS_PER_CU = 3


def _pa_decode_supports_fp8_query() -> bool:
    # The route below passes FP8 queries, which only a pa_decode that exports
    # SUPPORTS_FP8_QUERY accepts; without it the route stays dormant and decode
    # runs on the fmha kernel.
    try:
        from . import pa_decode
    except ModuleNotFoundError:
        return False
    return getattr(pa_decode, "SUPPORTS_FP8_QUERY", False)


# Dormant until pa_decode exports SUPPORTS_FP8_QUERY: the route, its workspace
# cache and their op_tests are kept so that unification only flips this flag.
_PA_DECODE_FP8_QUERY = _pa_decode_supports_fp8_query()


def _pa_decode_num_partitions(
    num_seqs: int, num_kv_heads: int, max_seqlen_k: int, num_cus: int
) -> int:
    """Static partition count NP: split each sequence into about
    three workgroups per CU across the GPU, but never less than one 256-token
    tile per partition. Python ints only."""
    fit = _PA_DECODE_WGS_PER_CU * num_cus // (num_seqs * num_kv_heads)
    hi = min(-(-max_seqlen_k // _PA_DECODE_TILE), _PA_DECODE_MAX_NP)
    return max(1, min(fit, hi))


def _pa_decode_ok(max_seqlen_q, shuffled_kv_cache, out, num_seqs) -> bool:
    """Layout/dtype gate on top of _supported (which already pins fp8 QKV,
    5D shuffled strides, page 64, D128, int32 index tensors, no softcap/alibi)."""
    return (
        _pa_decode_env() is not False
        and _PA_DECODE_FP8_QUERY
        and max_seqlen_q == 1
        and shuffled_kv_cache
        and out.dtype in (torch.bfloat16, torch.float16)
        and 0 < num_seqs <= 4096
    )


# One grow-only backing allocation per device/stream/head geometry. Calls use
# exact-sized views and record a planner refresh before attention/reduction.
# Serialized captures may share an allocation; retain captured allocations when
# growth replaces them. Uncaptured replacements are dropped. All eager calls and
# graph replays sharing storage must be ordered without overlap.
_PA_DECODE_WORKSPACES = {}
# Warn once per geometry when capture needs an unprepared or larger workspace.
_PA_DECODE_COLD_CAPTURE_WARNED = set()


def _route_pa_decode(
    q,
    k,
    v,
    out,
    seqused_k,
    max_seqlen_k,
    softmax_scale,
    block_table,
    q_descale,
    k_descale,
    v_descale,
    *,
    num_kv_heads,
    num_seqs,
):
    """All-decode call -> FlyDSL pa_decode with fp8 Q. seqused_k is already the
    per-sequence context length, so no cumulative-offset conversion is needed."""
    from .pa_decode import PADecodePlan, pa_decode, plan_pa_decode

    np_ = _pa_decode_num_partitions(
        num_seqs, num_kv_heads, int(max_seqlen_k), _num_cu(q.device)
    )
    with torch.cuda.device(q.device):
        stream = torch.cuda.current_stream(q.device)
        capacity = num_seqs * np_
        group = q.shape[1] // num_kv_heads
        key = (
            q.device.index,
            stream.cuda_stream,
            num_kv_heads,
            q.shape[1],
            q.shape[2],
            out.dtype,
        )
        state = _PA_DECODE_WORKSPACES.get(key)
        workspace = None if state is None else state["current"]
        capturing = torch.cuda.is_current_stream_capturing()
        if workspace is None or capacity > workspace["capacity"]:
            if capturing:
                if key not in _PA_DECODE_COLD_CAPTURE_WARNED:
                    _PA_DECODE_COLD_CAPTURE_WARNED.add(key)
                    logger.warning(
                        "[FlyDSL] unprepared paged-decode call during graph capture "
                        f"fell back to Triton (num_seqs={num_seqs}, "
                        f"num_heads={q.shape[1]}, num_kv_heads={num_kv_heads}, "
                        f"head_dim={q.shape[2]}). Make one uncaptured warmup call "
                        "with the same shape and stream before capture."
                    )
                return None
            backing_capacity = 1 << (capacity - 1).bit_length()
            scalar_elements = num_kv_heads * backing_capacity * group
            replacement = {
                "capacity": backing_capacity,
                "captured": False,
                "work_info": torch.empty(
                    (backing_capacity, 4), dtype=torch.int32, device=q.device
                ),
                "reduce_info": torch.empty(
                    (backing_capacity, 2), dtype=torch.int32, device=q.device
                ),
                "exp_sums": torch.empty(
                    scalar_elements, dtype=torch.float32, device=q.device
                ),
                "max_logits": torch.empty(
                    scalar_elements, dtype=torch.float32, device=q.device
                ),
                "temporary_output": torch.empty(
                    scalar_elements * q.shape[2], dtype=out.dtype, device=q.device
                ),
            }
            if state is None:
                state = {"current": replacement, "pinned": []}
                _PA_DECODE_WORKSPACES[key] = state
            else:
                if workspace["captured"]:
                    state["pinned"].append(workspace)
                state["current"] = replacement
            workspace = replacement

        shape = (num_kv_heads, capacity, group)
        scalar_elements = num_kv_heads * capacity * group
        exp_sums = workspace["exp_sums"][:scalar_elements].view(shape)
        max_logits = workspace["max_logits"][:scalar_elements].view(shape)
        temporary_output = workspace["temporary_output"][
            : scalar_elements * q.shape[2]
        ].view(*shape, q.shape[2])
        plan = PADecodePlan(
            work_info=workspace["work_info"][:capacity],
            reduce_info=workspace["reduce_info"][:num_seqs],
            num_kv_heads=num_kv_heads,
            max_partitions=np_,
            query_length=1,
        )
        if capturing:
            workspace["captured"] = True
        # Record every planner launch: lengths can change within a capture.
        plan = plan_pa_decode(seqused_k, num_kv_heads, query_length=1, plan=plan)
        pa_decode(
            out,
            q,
            k,
            v,
            seqused_k,
            block_table,
            float(softmax_scale),
            1,
            context_partition_size=_PA_DECODE_TILE,
            compute_type=_FP8_DTYPE,
            query_scale=q_descale.reshape(-1),
            key_scale=k_descale.reshape(-1),
            value_scale=v_descale.reshape(-1),
            work_plan=plan,
            max_context_length=int(max_seqlen_k),
            exp_sums=exp_sums,
            max_logits=max_logits,
            temporary_output=temporary_output,
        )
    return out


def _kv_strides_ok_5d(k, v, num_kv_heads, head_size) -> bool:
    """Validate the shuffled 5D KV-cache shape/strides.

    Layout: K = ``[num_blocks, kv_heads, head_size//x, block_size, x]``, V =
    ``[num_blocks, kv_heads, block_size//x, head_size, x]``, x = _KV_VEC_SIZE.
    Requires the trailing (vectorized) dim to be exactly ``x`` elements,
    contiguous, and the whole tensor row-major in that 5D shape -- the
    vectorized loaders assume the fixed byte-offset formula that only holds
    under that layout.
    """
    if k.dim() != 5 or v.dim() != 5:
        return False
    x = _KV_VEC_SIZE
    if head_size % x != 0 or _PAGE_SIZE % x != 0:
        return False
    k_shape = (k.shape[0], num_kv_heads, head_size // x, _PAGE_SIZE, x)
    v_shape = (v.shape[0], num_kv_heads, _PAGE_SIZE // x, head_size, x)
    if tuple(k.shape) != k_shape or tuple(v.shape) != v_shape:
        return False
    for t, shape in ((k, k_shape), (v, v_shape)):
        stride = 1
        for dim in reversed(range(5)):
            if t.stride(dim) != stride:
                return False
            stride *= shape[dim]
    return True


def _shapes_ok(
    q,
    out,
    k,
    v,
    block_table,
    cu_seqlens_q,
    seqused_k,
    max_seqlen_k,
    num_kv_heads,
    num_seqs,
    shuffled_kv_cache,
    q_descale,
    k_descale,
    v_descale,
) -> bool:
    """Exact shapes and devices the launcher addresses from Q alone.

    The kernel derives Q/O bounds and the Dv=D128 V addressing from Q and the
    head counts, so a smaller O or V (e.g. a column slice) must decline before
    any reshape can silently copy it.
    """
    if out.shape != q.shape:
        return False
    # Q/O are flattened and the C-ABI packs the dynamic dim as signed i32.
    if q.numel() >= _FP8_MAX_FLAT_ELEMS:
        return False
    if block_table.dim() != 2 or block_table.shape[0] < num_seqs:
        return False
    # Packed BN64 reads page ids straight from the table, so every KV page needs an entry in its row (the
    # default body stages the row in LDS and checks the width itself).
    packed = q.shape[1] // num_kv_heads in _PACKED_BN64_GROUPS
    page_size = _PAGE_SIZE if shuffled_kv_cache else k.shape[1]
    if packed and block_table.shape[1] < -(-max_seqlen_k // page_size):
        return False
    # Metadata is read as flat int32 vectors; the tensor adaptor needs a stride-1 axis.
    for meta in (seqused_k, cu_seqlens_q):
        if meta.dim() != 1 or meta.stride(0) != 1:
            return False
    if seqused_k.numel() != num_seqs or cu_seqlens_q.numel() != num_seqs + 1:
        return False
    if k.shape != v.shape and not shuffled_kv_cache:
        return False
    if k.dim() not in (4, 5) or v.dim() != k.dim():
        return False
    if k.shape[0] != v.shape[0]:
        return False
    if not shuffled_kv_cache and (
        k.shape[2:] != (num_kv_heads, q.shape[2])
        or k.shape[1] not in (_PAGE_SIZE, *_SUBPAGE_SIZES)
    ):
        return False
    # The shuffled K/V shapes are checked exactly in _kv_strides_ok_5d.
    return all(
        t.device == q.device
        for t in (
            out,
            k,
            v,
            block_table,
            cu_seqlens_q,
            seqused_k,
            q_descale,
            k_descale,
            v_descale,
        )
    )


def _strides_ok(
    q,
    out,
    k,
    v,
    block_table,
    num_query_heads,
    num_kv_heads,
    head_size,
    shuffled_kv_cache,
) -> bool:
    """Check the exact layout the kernel's two scalar strides imply.

    The launcher takes one ``stride_q_n`` and one ``stride_kv_n`` and derives
    every offset from them, so anything else must be declined rather than
    silently mis-addressed.
    """
    if q.stride(2) != 1 or q.stride(1) != head_size:
        return False
    if out.stride(2) != 1 or out.stride(1) != head_size:
        return False
    # One stride_q_n argument serves the Q read, the O write, and BOTH buffer
    # num_records bounds (init_descriptors), so Q and O must agree on it.
    if q.stride(0) != out.stride(0):
        return False
    # Flattening must remain a view with the row stride passed to the kernel.
    if block_table.stride(1) != 1 or block_table.stride(0) != block_table.shape[1]:
        return False
    # `_run_compiled` launches on `q.reshape(-1)` / `out.reshape(-1)`, baking
    # the tensor's full memref into the kernel cache signature. A padded
    # (non-flattenable) layout would make reshape return a silent COPY --
    # the kernel writes the copy, the caller's real `out` stays untouched.
    # Requiring stride(0) == flattened row size restricts acceptance to
    # layouts where reshape(-1) is a view; padded layouts decline and fall
    # through to the Triton wrapper.
    if q.stride(0) != num_query_heads * head_size:
        return False
    if out.stride(0) != num_query_heads * head_size:
        return False
    # The flag and the tensor rank must agree: the vectorized loader's
    # byte-offset formula would read the wrong memory on a mismatch.
    if shuffled_kv_cache:
        if k.dim() != 5 or v.dim() != 5:
            return False
        return _kv_strides_ok_5d(k, v, num_kv_heads, head_size)
    if k.dim() != 4 or v.dim() != 4:
        return False
    return _linear_kv_strides(k, v, num_kv_heads, head_size) is not False


def _linear_kv_strides(k, v, num_kv_heads, head_size):
    """(page, token, head) element strides of a linear [pages, page_size, Hkv, D] K/V pair.

    None for the dense layout (the AOT keys), False when the kernel cannot address
    it. K and V share one set of compile-time strides, so they must agree; a
    K|V-packed page (vLLM's LBHNC views) qualifies.
    """
    strides = k.stride()
    if v.stride() != strides or strides[3] != 1:
        return False
    page_size = k.shape[1]
    page_row = num_kv_heads * head_size
    if strides[:3] == (page_size * page_row, page_row, head_size):
        return None
    page, token, head = strides[:3]
    # Mirrors the traits check: 16-byte vectors, and each head's page tile inside
    # its page, since the partial-tile bound is page-relative.
    if (
        any(s <= 0 or s % _KV_VEC_SIZE for s in (page, token, head))
        or token < head_size
        or (num_kv_heads - 1) * head + (page_size - 1) * token + head_size > page
        or page >= _FP8_MAX_FLAT_ELEMS
    ):
        return False
    return page, token, head


def _page_view(t, kv_strides):
    """Rank-two i8 view of a paged K or V pool; a strided pool stays a view.

    Rank two avoids the C-ABI signed-i32 flat-pool shape overflow. The kernel only
    takes the base pointer and bounds every page itself, so a strided pool's rows
    are cut to the span its tiles touch, which stays inside the caller's storage.
    """
    t = _as_i8(t)
    if kv_strides is None:
        return t.reshape(t.shape[0], -1)
    page, token, head = kv_strides
    span = (t.shape[2] - 1) * head + (t.shape[1] - 1) * token + t.shape[3]
    return t.as_strided((t.shape[0], span), (page, 1))


def _dispatch_mode_ok(window_size, block_table, skip_reduce) -> bool:
    """Paged, full-window, non-reduce. The reduce flag belongs to a Triton
    layout this kernel does not read. Causal and non-causal are both built.

    ``shuffled_kv_cache`` is not gated here: ``_get_kernel`` selects the layout
    and ``_strides_ok`` validates the 5D K/V shape.
    """
    return window_size == (-1, -1) and block_table is not None and not skip_reduce


def _page_geometry_ok(block_size, max_seqlen_k, packed) -> bool:
    """Structural page shape, not tunable: 64-token pages (16/32 on the packed
    linear body, checked at launch); the unpacked body also needs KV within the
    staged block-table window."""
    return block_size in (_PAGE_SIZE, *_SUBPAGE_SIZES) and (
        packed or (max_seqlen_k + _PAGE_SIZE - 1) // _PAGE_SIZE <= _MAX_KV_TILES
    )


def _dtypes_ok(q, k, v, out, cu_seqlens_q, seqused_k, block_table) -> bool:
    """fp8 QKV, bf16/f16 output (both pack to 2 bytes), int32 index tensors."""
    return (
        q.dtype == _FP8_DTYPE
        and k.dtype == _FP8_DTYPE
        and v.dtype == _FP8_DTYPE
        and out.dtype in (torch.bfloat16, torch.float16)
        and cu_seqlens_q.dtype == torch.int32
        and seqused_k.dtype == torch.int32
        and block_table.dtype == torch.int32
    )


def _descales_ok(q_descale, k_descale, v_descale) -> bool:
    """Per-tensor fp8 descales are mandatory: the kernel reads all three to form
    c_logit_scale and the V dequant. numel()==1 admits both a 1-D [1] tensor and
    a 0-dim scalar; _as_1d_descale normalizes the latter before it reaches the
    kernel (see flydsl_unified_attention)."""
    return all(
        d is not None and d.dtype == torch.float32 and d.numel() == 1
        for d in (q_descale, k_descale, v_descale)
    )


def _as_1d_descale(d):
    """Normalize a 0-dim scalar descale to a 1-element 1-D tensor.

    vLLM passes per-tensor fp8 descales as 0-dim scalars (shape ()). FlyDSL's
    from_dlpack rejects those -- a scalar has no stride-1 axis to auto-mark
    layout-dynamic -- so widen to [1] here. reshape on a 0-dim tensor is a view,
    not a copy, and numel is unchanged so _descales_ok still passes. A scalar
    broadcast with ``expand`` (stride 0 on every axis longer than 1, as vLLM's
    ROCM_AITER_FA passes [num_seqs, num_kv_heads]) is narrowed to a [1] view of
    its one value. Passes None and other descales through untouched, so per-head
    ones stay declined."""
    if d is not None and d.ndim == 0:
        return d.reshape(1)
    if (
        d is not None
        and (d.ndim > 1 or d.numel() > 1)
        and all(s == 0 or n == 1 for n, s in zip(d.shape, d.stride()))
    ):
        return d.as_strided((1,), (1,))
    return d


def _geometry_ok(
    head_size, num_query_heads, num_kv_heads, shuffled_kv_cache=False
) -> bool:
    """Supported head dim and integral GQA (cu_seqlens length is owned by _shapes_ok)."""
    if num_query_heads % num_kv_heads:
        return False
    if head_size == _HEAD_DIM:
        return True
    return (
        head_size in _PACKED_HEAD_DIMS
        and not shuffled_kv_cache
        and num_query_heads // num_kv_heads in _PACKED_BN64_GROUPS
    )


def _no_unsupported_features(
    softcap, alibi_slopes, qq_bias, q_scales, output_scale
) -> bool:
    """Features the kernel has no path for; declining beats silently dropping."""
    return (
        softcap == 0
        and alibi_slopes is None
        and qq_bias is None
        and q_scales is None
        and output_scale is None
    )


def _sinks_ok(sinks) -> bool:
    """Sinks are not served by FlyDSL; auto-backend calls fall back to the
    Triton wrapper. Explicit-FlyDSL sinks calls raise instead."""
    return sinks is None


def _supported(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    max_seqlen_k,
    window_size,
    block_table,
    softcap,
    q_descale,
    k_descale,
    v_descale,
    num_kv_heads,
    block_size,
    num_seqs,
    q_scales,
    alibi_slopes,
    output_scale,
    qq_bias,
    sinks,
    shuffled_kv_cache,
    skip_reduce,
    softmax_scale,
) -> bool:
    """Return whether the configuration satisfies the FlyDSL device, dtype, feature,
    and layout requirements."""
    if not is_flydsl_available(q.device.index):
        return False
    # FMHA softmax masks in the unscaled domain; scale <= 0 or non-finite breaks it.
    if softmax_scale is None or not _is_valid_softmax_scale(softmax_scale):
        return False

    # Rank and positivity first: later checks index q.shape and take modulo.
    if q.dim() != 3 or num_kv_heads <= 0:
        return False
    head_size = q.shape[-1]
    num_query_heads = q.shape[1]

    return (
        _dispatch_mode_ok(window_size, block_table, skip_reduce)
        and _page_geometry_ok(
            block_size,
            max_seqlen_k,
            num_query_heads % num_kv_heads == 0
            and num_query_heads // num_kv_heads in _PACKED_BN64_GROUPS,
        )
        and _dtypes_ok(q, k, v, out, cu_seqlens_q, seqused_k, block_table)
        and _descales_ok(q_descale, k_descale, v_descale)
        and _geometry_ok(head_size, num_query_heads, num_kv_heads, shuffled_kv_cache)
        and _no_unsupported_features(
            softcap, alibi_slopes, qq_bias, q_scales, output_scale
        )
        and _sinks_ok(sinks)
        and _shapes_ok(
            q,
            out,
            k,
            v,
            block_table,
            cu_seqlens_q,
            seqused_k,
            max_seqlen_k,
            num_kv_heads,
            num_seqs,
            shuffled_kv_cache,
            q_descale,
            k_descale,
            v_descale,
        )
        and _strides_ok(
            q,
            out,
            k,
            v,
            block_table,
            num_query_heads,
            num_kv_heads,
            head_size,
            shuffled_kv_cache,
        )
    )


def _as_i8(t: torch.Tensor) -> torch.Tensor:
    """fp8 buffers are passed to flydsl as int8 views (the kernel builds i8-typed
    descriptors so DMA and register loads share one byte view)."""
    return t.view(torch.int8) if t.dtype == _FP8_DTYPE else t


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
    *,
    num_kv_heads,
    block_size,
    num_seqs,
    q_scales=None,
    alibi_slopes=None,
    output_scale=None,
    qq_bias=None,
    sinks=None,
    shuffled_kv_cache=False,
    skip_reduce=False,
):
    """Run unified attention on the FlyDSL fp8 gfx950 kernel.

    The positional parameters mirror ``unified_attention`` exactly so the hook is
    a mechanical forward. The keyword-only block is quantities the caller has
    already derived; recomputing them here would duplicate its layout unpacking.

    Returns ``out`` (written in place) if this configuration is supported, or
    ``None`` so the caller falls back to the Triton wrapper.
    """
    # vLLM passes per-tensor descales as 0-dim scalars, which FlyDSL's
    # from_dlpack rejects; widen to [1] (a view) before the gate sees them.
    q_descale = _as_1d_descale(q_descale)
    k_descale = _as_1d_descale(k_descale)
    v_descale = _as_1d_descale(v_descale)

    # vLLM may pad the table with extra rows; launchers take exactly num_seqs rows.
    # A short table is declined by _supported, so slice only after it passes.
    if not _supported(
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        seqused_k,
        max_seqlen_k,
        window_size,
        block_table,
        softcap,
        q_descale,
        k_descale,
        v_descale,
        num_kv_heads,
        block_size,
        num_seqs,
        q_scales,
        alibi_slopes,
        output_scale,
        qq_bias,
        sinks,
        shuffled_kv_cache,
        skip_reduce,
        softmax_scale,
    ):
        return None
    block_table = block_table[:num_seqs]
    head_size = q.shape[2]
    kv_strides = (
        None if shuffled_kv_cache else _linear_kv_strides(k, v, num_kv_heads, head_size)
    )
    page_size = _PAGE_SIZE if shuffled_kv_cache else k.shape[1]
    num_query_heads = q.shape[1]
    group = num_query_heads // num_kv_heads
    # AOT builds only the dense-layout keys at 64-token pages, and only groups 4/8/16 of the packed body.
    if _flydsl_runtime.run_only and (
        kv_strides is not None or page_size != _PAGE_SIZE or group in (3, 6)
    ):
        return None
    packed_bn64 = group in _PACKED_BN64_GROUPS
    if page_size != _PAGE_SIZE and not packed_bn64:
        return None

    if max_seqlen_q == 1:
        # FlyDSL exposes no stable runtime-options API, so read the parsed
        # run_only option directly (not os.environ, whose OptBool parse differs).
        run_only = _flydsl_runtime.run_only
        # Decode on the fmha kernel reuses the packed prefill keys, which AOT
        # builds only at _AOT_NUM_KV_HEADS; any other decode shape has no
        # artifact, so run-only deployments decline it. pa_decode has none either.
        if run_only and not (packed_bn64 and num_kv_heads == _AOT_NUM_KV_HEADS):
            return None
        if not run_only and _pa_decode_ok(
            max_seqlen_q, shuffled_kv_cache, out, num_seqs
        ):
            return _route_pa_decode(
                q,
                k,
                v,
                out,
                seqused_k,
                max_seqlen_k,
                softmax_scale,
                block_table,
                q_descale,
                k_descale,
                v_descale,
                num_kv_heads=num_kv_heads,
                num_seqs=num_seqs,
            )
        # Decode that pa_decode does not take (flag unset, linear cache, env off,
        # B > 4096) runs on the fmha kernel below as 1-token varlen rows. Auto
        # causal decode reaches here only when forced.

    out_dtype_str = "f16" if out.dtype == torch.float16 else "bf16"
    target_num_prgms = _num_cu(q.device)
    block_m = _fp8_auto_block_m(
        num_seqs,
        num_query_heads,
        int(max_seqlen_q),
        int(max_seqlen_k),
        target_num_prgms,
    )
    # Packed BN64 (paged; pipeline.py allows groups 1/3/4/6/8/16, only the packing
    # groups 3/4/6/8/16 are routed) folds the GQA group into the 128-row M tile:
    # one workgroup per KV head and 128 // group query tokens.
    # Everything else keeps one query head per workgroup.
    bn64_key = {}
    bn64_args = {}
    if packed_bn64:
        block_m = 128  # fixed by the body; keeps the cache key equal to the AOT job
        # cu_seqlens_q has num_seqs + 1 entries, one per scan lane.
        batch_chunks = _bucket_batch_chunks(num_seqs, bool(causal))
        if batch_chunks is None:
            if causal:
                return None
            raise ValueError(
                f"FlyDSL unified attention: non-causal batches are limited to "
                f"num_seqs <= {_MAX_BATCH_NONCAUSAL}, got {num_seqs}. The Triton "
                "wrapper has no non-causal path to fall back to, and the packed "
                "kernel's cu_seqlens_q scan (batch_chunks) spills above 32 chunks."
            )
        bn64_key = {
            "batch_chunks": batch_chunks,
            # A batch filling q at max_seqlen_q per sequence is uniform: rank-major order
            # is longest-first across it. Host ints only; the kernel re-checks, so a
            # ragged replay of a captured graph stays correct. Hkv >= 4 keeps launch order:
            # interleave measured slower there (h24k4 vextend geomean 0.877).
            "interleaved": (
                num_kv_heads < 4
                and bool(causal)
                and q.shape[0] == int(max_seqlen_q) * num_seqs
                if _XCD_INTERLEAVE == "auto"
                else _XCD_INTERLEAVE == "1"
            ),
            "xcd_remap": _XCD_REMAP,
        }
        bn64_args = {"total_q": int(q.shape[0])}
        # AOT builds only the single-pass keys.
        if (
            out_dtype_str == "bf16"
            and max_seqlen_q > 1
            and not _flydsl_runtime.run_only
        ):
            # Real q-blocks only: the grid's spare slots (one per sequence) exit at once.
            num_wgs = num_kv_heads * -(-int(q.shape[0]) // (128 // group))
            splits = _packed_kv_splits(
                num_wgs,
                int(max_seqlen_k),
                int(max_seqlen_q),
                int(q.shape[0]),
                num_seqs,
            )
            splits = _cap_splits_for_workspace(
                splits, int(q.shape[0]), num_query_heads, head_size
            )
            tile_max_wgs = (
                2 * _num_cu(q.device)
                if _SPLIT_TILE_MAX_WGS is None
                else _SPLIT_TILE_MAX_WGS
            )
            split_tile = (
                _SPLIT_POLICY == "tile"
                and bool(causal)
                and num_seqs > 1
                and num_wgs <= tile_max_wgs
            )
            if split_tile:
                # Each tile picks its own s on device; grid y bounds them all (kv_splits_rt = S_cap).
                splits = _cap_splits_for_workspace(
                    _split_tile_scap(
                        int(max_seqlen_k),
                        int(max_seqlen_q),
                        int(q.shape[0]),
                        num_seqs,
                        num_kv_heads,
                    ),
                    int(q.shape[0]),
                    num_query_heads,
                    head_size,
                )
                if splits > 1:
                    bn64_key["split_tile"] = _SPLIT_TILE_PARAMS
            if splits > 1:
                # Grid y is S_cap; host policy: every tile runs s splits (s_rt = s).
                s_cap = max(
                    splits,
                    _cap_splits_for_workspace(
                        _SPLIT_SCAP_FORCE, int(q.shape[0]), num_query_heads, head_size
                    ),
                )
                bn64_key["num_kv_splits"] = s_cap
                bn64_args["kv_splits"] = splits
                workspace = torch.empty(
                    dualwave_splitk_workspace_elems(
                        int(q.shape[0]), num_query_heads, s_cap, head_size
                    ),
                    dtype=torch.float32,
                    device=q.device,
                )
                if _WS_NAN_FILL:
                    workspace.fill_(float("nan"))
                bn64_args["workspace"] = workspace

    with torch.cuda.device(q.device.index):
        kernel = _get_kernel(
            num_query_heads,
            num_kv_heads,
            bool(causal),
            out_dtype_str,
            shuffled_kv_cache,
            _fp8_rescale_threshold(max_seqlen_k),
            block_m,
            packed_bn64=packed_bn64,
            kv_strides=kv_strides,
            kv_page_size=page_size,
            head_dim=head_size,
            **bn64_key,
        )
        q_flat, out_flat = _as_i8(q).reshape(-1), out.reshape(-1)
        # A reshape copy would leave the caller's output buffer unchanged.
        assert q_flat.data_ptr() == q.data_ptr()
        assert out_flat.data_ptr() == out.data_ptr()
        kernel(
            q_flat,
            _page_view(k, kv_strides),
            _page_view(v, kv_strides),
            out_flat,
            num_seqs,
            int(max_seqlen_q),
            num_kv_heads * head_size if kv_strides is None else kv_strides[1],
            q.stride(0),
            softmax_scale=float(softmax_scale),
            seq_len_kv=int(max_seqlen_k),
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=seqused_k,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            block_table=block_table.reshape(-1),
            block_table_stride=int(block_table.stride(0)),
            stream=torch.cuda.current_stream(q.device),
            **bn64_args,
        )
    return out
