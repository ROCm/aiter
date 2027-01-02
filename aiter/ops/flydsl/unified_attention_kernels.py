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
from functools import lru_cache, partial

import torch

# Not in FlyDSL's stable API list, and no stable replacement exists at the pinned
# FlyDSL; see the run_only note in flydsl_unified_attention.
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
from .kernels.fmha_gfx950.pipeline import (
    BN64_BLOCK_M,
    bn64_num_workgroups,
    paged_kv_span,
    paged_kv_strides_error,
)
from .kernels.fmha_gfx950.pipeline import (
    KV_SUBPAGE_SIZES as _SUBPAGE_SIZES,
)
from .unified_attention_settings import first_match, load_settings, prepare_rows

__all__ = ["flydsl_unified_attention", "packed_bn64_workgroups"]


def is_flydsl_available(device_index: int) -> bool:
    # The adapter's import boundary already handles an absent FlyDSL package.
    return _gpu_arch_cached(device_index) == "gfx950"


# The KV tile BLOCK_N is pinned at 64 by the MFMA tile, and 64 is the cache page
# of every layout. A linear cache on the packed body may also use the smaller
# _SUBPAGE_SIZES pages (vLLM ROCM_AITER_FA's 16), each tile then spanning several.
_PAGE_SIZE = 64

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

# Selection values; the reasons for them are next to the code that uses them.
_SETTINGS = load_settings()

# GQA group sizes routed to the packed BN64 body. Group 1 is deliberately absent:
# packing one head per group is a no-op, so it keeps the unpacked body.
_PACKED_BN64_GROUPS = (3, 4, 6, 8, 16)

# AOT enrollment tables (aiter/aot/flydsl/unified_attention.py enrolls exactly these and
# _aot_built reads them, so the run-only gate cannot drift from the enrolled key set).
# D128, Qwen3-VL: Hkv=4 at GQA groups 16/8/4, dense/K|V-packed/5D-shuffled at 64-token
# pages, causal and non-causal. Groups 3 and 6 of _PACKED_BN64_GROUPS are not enrolled at D128.
_AOT_NUM_KV_HEADS = 4
_AOT_D128_GROUPS = (16, 8, 4)
# D256, Qwen3.8 per-rank (Hkv, GQA group): causal, linear cache only; dense at 64-token pages,
# K|V-packed at 64 and _SUBPAGE_SIZES (vLLM presents 16-token pages).
_AOT_D256_HEADS = ((4, 6), (2, 6), (1, 6), (1, 3), (1, 16), (1, 8))

# (Hkv, GQA group) of the causal K|V-packed sub-page keys AOT builds: vLLM
# ROCM_AITER_FA's prefill for Qwen3-VL, Qwen3, Qwen3-Next and Qwen3.5 per GPU.
_AOT_SUBPAGE_HEADS = ((8, 4), (4, 8), (4, 16), (1, 8))

# Packed BN64 split-KV (bf16 output, query rows > 1). Each q-block's KV tiles are split evenly into S parts;
# S is a power of two from the tiles-per-split target x, which aims to fill _SPLIT_FILL_WGS workgroups
# (_SPLIT_FILL_WGS / num_wgs), is capped so a split keeps at least _SPLIT_MIN_TILES 64-token tiles, and is
# floored so a split holds at most _SPLIT_MAX_TILES tiles. Fit on forced-split oracle data for single-sequence
# extend and causal prefill; the min-tiles floor bounds the per-split partial and combine
# overhead. Decode (one row per sequence) keeps the single-pass body.
_SPLIT_KV = _SETTINGS["packed"]["split_kv"]
_SPLIT_FILL_WGS = _SPLIT_KV["fill_workgroups"]
_SPLIT_MIN_TILES = _SPLIT_KV["min_tiles"]
_SPLIT_MAX_TILES = _SPLIT_KV["max_tiles"]
_SPLIT_ROUND_BIAS = _SPLIT_KV["round_bias"]
_SPLIT_S_MAX = _SPLIT_KV["max_splits"]


def _packed_kv_splits(num_wgs: int, max_seqlen_k: int, max_seqlen_q: int) -> int:
    if max_seqlen_q == 1:
        return 1
    tiles = max_seqlen_k / _PAGE_SIZE
    x = max(
        min(_SPLIT_FILL_WGS / num_wgs, tiles / _SPLIT_MIN_TILES),
        tiles / _SPLIT_MAX_TILES,
    )
    # Only fires at max_seqlen_k == 0 (tiles == 0); also keeps math.log2(0) from raising.
    if x <= 0:
        return 1
    s = 2 ** math.floor(math.log2(x) + _SPLIT_ROUND_BIAS)
    return max(1, min(_SPLIT_S_MAX, s))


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


def packed_bn64_workgroups(total_q, num_query_heads, num_kv_heads, num_seqs):
    """Workgroups the packed BN64 launch runs for this call, or None when the GQA
    group does not take the packed body. Host ints; the router's occupancy rule
    reads it before the full gate."""
    if num_kv_heads <= 0 or num_query_heads % num_kv_heads:
        return None
    group = num_query_heads // num_kv_heads
    if group not in _PACKED_BN64_GROUPS:
        return None
    return bn64_num_workgroups(num_kv_heads, group, total_q, num_seqs)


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


# Whether this process asked for the warm-up of these kernels (or needs none).
_warmed_up = False


def _warm_up() -> None:
    """No build prebuilds these kernels, and they have no AOT cache: the first
    launch of a process runs the replay that compiles the router's key space
    into FlyDSL's cache (``aiter.aot.flydsl.unified_attention``), so each key
    then only traces. Not settled under ``COMPILE_ONLY``: a later launch asks."""
    global _warmed_up
    from aiter.aot.flydsl.aot_warm_up import warm_up_module

    _warmed_up = warm_up_module("unified_attention") is not None


def _kernel(*key, **variant):
    """The launcher of a key (``_get_kernel``), after this process's warm-up."""
    if not _warmed_up:
        _warm_up()
    return _get_kernel(*key, **variant)


# Rank-major order choice for packed BN64: "auto" applies the uniform-causal, Hkv < 4 rule at launch; "0"/"1"
# force it. Module attributes, not env reads, so tests override them with monkeypatch.setattr.
_XCD_INTERLEAVE = "auto"

# Test-only: a nonzero value raises the split-KV grid's S_cap above the host's s so dead split workgroups exist
# (0 = S_cap is s); _WS_NAN_FILL NaN-fills the workspace before launch, proving unused rows are never read.
_SPLIT_SCAP_FORCE = 0
_WS_NAN_FILL = False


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
    """Layout/dtype gate on top of _fmha_decline (which already pins fp8 QKV,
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


def _shapes_decline(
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
    packed,
) -> str | None:
    """Exact shapes and devices the launcher addresses from Q alone.

    The kernel derives Q/O bounds and the Dv=D128 V addressing from Q and the
    head counts, so a smaller O or V (e.g. a column slice) must decline before
    any reshape can silently copy it.
    """
    if out.shape != q.shape:
        return "out shape differs from q"
    # Q/O are flattened and the C-ABI packs the dynamic dim as signed i32.
    if q.numel() >= _FP8_MAX_FLAT_ELEMS:
        return "q has too many elements"
    if block_table.dim() != 2 or block_table.shape[0] < num_seqs:
        return "block table rank or row count"
    # Packed BN64 reads page ids straight from the table, so every KV page needs an entry in its row (the
    # default body stages the row in LDS and checks the width itself).
    k_shape = k.shape
    page_size = _PAGE_SIZE if shuffled_kv_cache else k_shape[1]
    if page_size != _PAGE_SIZE and not packed:
        return "sub-pages need the packed body"
    if packed and block_table.shape[1] < -(-max_seqlen_k // page_size):
        return "block table too narrow"
    # Metadata is read as flat int32 vectors; the tensor adaptor needs a stride-1 axis.
    for meta in (seqused_k, cu_seqlens_q):
        if meta.dim() != 1 or meta.stride(0) != 1:
            return "metadata is not a stride-1 vector"
    if seqused_k.numel() != num_seqs or cu_seqlens_q.numel() != num_seqs + 1:
        return "metadata length"
    if k_shape != v.shape and not shuffled_kv_cache:
        return "K and V shapes differ"
    if k.dim() not in (4, 5) or v.dim() != k.dim():
        return "K/V rank"
    if k_shape[0] != v.shape[0]:
        return "K and V page counts differ"
    if not shuffled_kv_cache and (
        k_shape[2:] != (num_kv_heads, q.shape[2])
        or k_shape[1] not in (_PAGE_SIZE, *_SUBPAGE_SIZES)
    ):
        return "linear K/V page shape"
    # The shuffled K/V shapes are checked exactly in _kv_strides_ok_5d.
    if not all(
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
    ):
        return "tensors are not on q's device"
    return None


def _strides_decline(
    q,
    out,
    k,
    v,
    block_table,
    num_query_heads,
    num_kv_heads,
    head_size,
    shuffled_kv_cache,
    kv_strides,
) -> str | None:
    """Check the exact layout the kernel's two scalar strides imply.

    The launcher takes one ``stride_q_n`` and one ``stride_kv_n`` and derives
    every offset from them, so anything else must be declined rather than
    silently mis-addressed. ``kv_strides`` is ``_linear_kv_strides`` of a
    linear cache.
    """
    if q.stride(2) != 1 or q.stride(1) != head_size:
        return "q head layout"
    if out.stride(2) != 1 or out.stride(1) != head_size:
        return "out head layout"
    # One stride_q_n argument serves the Q read, the O write, and BOTH buffer
    # num_records bounds (init_descriptors), so Q and O must agree on it.
    if q.stride(0) != out.stride(0):
        return "q and out row strides differ"
    # Flattening must remain a view with the row stride passed to the kernel.
    if block_table.stride(1) != 1 or block_table.stride(0) != block_table.shape[1]:
        return "block table is not contiguous"
    # `_run_compiled` launches on `q.reshape(-1)` / `out.reshape(-1)`, baking
    # the tensor's full memref into the kernel cache signature. A padded
    # (non-flattenable) layout would make reshape return a silent COPY --
    # the kernel writes the copy, the caller's real `out` stays untouched.
    # Requiring stride(0) == flattened row size restricts acceptance to
    # layouts where reshape(-1) is a view; padded layouts decline and fall
    # through to the Triton wrapper.
    if q.stride(0) != num_query_heads * head_size:
        return "q rows are padded"
    if out.stride(0) != num_query_heads * head_size:
        return "out rows are padded"
    # The flag and the tensor rank must agree: the vectorized loader's
    # byte-offset formula would read the wrong memory on a mismatch.
    if shuffled_kv_cache:
        if k.dim() != 5 or v.dim() != 5:
            return "shuffled K/V must be rank 5"
        if not _kv_strides_ok_5d(k, v, num_kv_heads, head_size):
            return "shuffled K/V shape or strides"
        return None
    if kv_strides is False:
        return "linear K/V strides"
    return None


def _linear_kv_strides(k, v, num_kv_heads, head_size):
    """(page, token, head) element strides of a linear [pages, page_size, Hkv, D] K/V pair.

    None for the dense layout (the AOT keys), False when the kernel cannot address
    it. K and V share one set of compile-time strides, so they must agree; a
    K|V-packed page (vLLM's LBHNC views) qualifies.
    """
    if k.dim() != 4 or v.dim() != 4:
        return False
    k_strides, v_strides = list(k.stride()), list(v.stride())
    if num_kv_heads == 1:
        # One KV head never steps the head stride (0 after expand), so it must not
        # split the dense key.
        k_strides[2] = v_strides[2] = head_size
    if k_strides != v_strides or k_strides[3] != 1:
        return False
    strides = tuple(k_strides[:3])
    page_size = k.shape[1]
    page_row = num_kv_heads * head_size
    if strides == (page_size * page_row, page_row, head_size):
        return None
    if paged_kv_strides_error(strides, num_kv_heads, head_size, page_size):
        return False
    return strides


def _packed_kv_strides(num_kv_heads, head_size, page_size):
    """_linear_kv_strides of vLLM's K|V-packed page: K and V are the halves of each
    head's [page, 2 * D] block of a [pages, Hkv, page, 2 * D] buffer."""
    return (
        num_kv_heads * page_size * 2 * head_size,
        2 * head_size,
        page_size * 2 * head_size if num_kv_heads > 1 else head_size,
    )


def _split_plan(
    num_kv_heads,
    num_query_heads,
    head_size,
    total_q,
    max_seqlen_q,
    max_seqlen_k,
):
    """(splits, s_cap) of a packed bf16 prefill or extend call; splits == 1 is the
    single-pass key. The router and AOT both call this, so the enrolled key is the
    one the router selects."""
    group = num_query_heads // num_kv_heads
    if total_q <= 0:
        # An empty shard has no work to split (and num_wgs == 0 divides below).
        return 1, 1
    # Real q-blocks only: the grid's spare slots (one per sequence) exit at once.
    num_wgs = num_kv_heads * -(-total_q // (BN64_BLOCK_M // group))
    splits = _packed_kv_splits(num_wgs, max_seqlen_k, max_seqlen_q)
    splits = _cap_splits_for_workspace(splits, total_q, num_query_heads, head_size)
    s_cap = splits
    if splits > 1:
        s_cap = max(
            splits,
            _cap_splits_for_workspace(
                _SPLIT_SCAP_FORCE, total_q, num_query_heads, head_size
            ),
        )
    return splits, s_cap


_INTERLEAVE_MAX_KV_HEADS = _SETTINGS["packed"]["interleave_max_kv_heads"]


def _interleaved(num_kv_heads, causal, total_q, max_seqlen_q, num_seqs) -> bool:
    """The rank-major launch-order hint. A batch filling q at max_seqlen_q per
    sequence is uniform: rank-major order is longest-first across it. Host ints
    only; the kernel re-checks, so a ragged replay of a captured graph stays
    correct. Hkv above _INTERLEAVE_MAX_KV_HEADS keeps launch order: interleave
    measured slower at Hkv 4 (h24k4 vextend geomean 0.877). AOT calls this too,
    so its jobs carry the keys the router selects."""
    if _XCD_INTERLEAVE != "auto":
        return _XCD_INTERLEAVE == "1"
    return (
        num_kv_heads <= _INTERLEAVE_MAX_KV_HEADS
        and causal
        and total_q == max_seqlen_q * num_seqs
    )


def _aot_built(
    head_size, num_kv_heads, group, page_size, kv_strides, causal, decode
) -> bool:
    """Whether AOT builds the key of a call that run-only must otherwise decline:
    decode reuses the packed prefill keys (the single-pass ones), and only vLLM's
    K|V-packed strides have strided or sub-page keys. D256 is exact against
    _AOT_D256_HEADS. At D128 other dense or shuffled 64-token prefill shapes are
    not listed here; they raise on a miss."""
    if head_size == 256:
        if not causal or (num_kv_heads, group) not in _AOT_D256_HEADS:
            return False
        # Dense (kv_strides None) is enrolled at 64-token pages only; sub-pages are K|V-packed.
        if kv_strides is None:
            return page_size == _PAGE_SIZE
        return kv_strides == _packed_kv_strides(num_kv_heads, head_size, page_size)
    packed = group in _PACKED_BN64_GROUPS
    # The packed body's groups outside _AOT_D128_GROUPS (3 and 6) have no D128 AOT keys.
    if packed and group not in _AOT_D128_GROUPS:
        return False
    if decode and not (packed and num_kv_heads == _AOT_NUM_KV_HEADS):
        return False
    if kv_strides is None and page_size == _PAGE_SIZE:
        return True
    if kv_strides != _packed_kv_strides(num_kv_heads, head_size, page_size):
        return False
    if page_size == _PAGE_SIZE:
        return packed and num_kv_heads == _AOT_NUM_KV_HEADS
    return causal and (num_kv_heads, group) in _AOT_SUBPAGE_HEADS


def _page_view(t, kv_strides):
    """Rank-two i8 view of a paged K or V pool; a strided pool stays a view.

    Rank two avoids the C-ABI signed-i32 flat-pool shape overflow. The kernel only
    takes the base pointer and bounds every page itself, so a strided pool's rows
    are cut to the span its tiles touch, which stays inside the caller's storage.
    """
    t = _as_i8(t)
    if kv_strides is None:
        return t.reshape(t.shape[0], -1)
    span = paged_kv_span(kv_strides, t.shape[2], t.shape[3], t.shape[1])
    return t.as_strided((t.shape[0], span), (kv_strides[0], 1))


def _dispatch_mode_decline(window_size, block_table, skip_reduce) -> str | None:
    """Paged, full-window, non-reduce. The reduce flag belongs to a Triton
    layout this kernel does not read. Causal and non-causal are both built.

    ``shuffled_kv_cache`` is not gated here: ``_get_kernel`` selects the layout
    and ``_strides_decline`` validates the 5D K/V shape.
    """
    if window_size != (-1, -1):
        return "sliding window"
    if block_table is None:
        return "not paged"
    if skip_reduce:
        return "skip_reduce"
    return None


def _page_geometry_decline(
    block_size, max_seqlen_k, shuffled_kv_cache, packed
) -> str | None:
    """Structural page shape, not tunable: 64-token pages, or _SUBPAGE_SIZES on a
    linear cache (_shapes_decline requires the packed body); the unpacked body also
    needs KV within the staged block-table window."""
    pages = (_PAGE_SIZE,) if shuffled_kv_cache else (_PAGE_SIZE, *_SUBPAGE_SIZES)
    if block_size not in pages:
        return "page size"
    if not (packed or (max_seqlen_k + _PAGE_SIZE - 1) // _PAGE_SIZE <= _MAX_KV_TILES):
        return "KV longer than the block-table window"
    return None


def _dtypes_decline(q, k, v, out, cu_seqlens_q, seqused_k, block_table) -> str | None:
    """fp8 QKV, bf16/f16 output (both pack to 2 bytes), int32 index tensors."""
    if not (q.dtype == _FP8_DTYPE and k.dtype == _FP8_DTYPE and v.dtype == _FP8_DTYPE):
        return "QKV is not fp8"
    if out.dtype not in (torch.bfloat16, torch.float16):
        return "out is not bf16/f16"
    if not (
        cu_seqlens_q.dtype == torch.int32
        and seqused_k.dtype == torch.int32
        and block_table.dtype == torch.int32
    ):
        return "index tensors are not int32"
    return None


def _descales_decline(q_descale, k_descale, v_descale) -> str | None:
    """Per-tensor fp8 descales are mandatory: the kernel reads all three to form
    c_logit_scale and the V dequant. They reach here through _as_1d_descale, so
    numel()==1 admits a [1] tensor, a 0-dim scalar and a broadcast scalar alike;
    per-head descales decline."""
    if not all(
        d is not None and d.dtype == torch.float32 and d.numel() == 1
        for d in (q_descale, k_descale, v_descale)
    ):
        return "descales are not per-tensor f32"
    return None


def _as_1d_descale(d):
    """Normalize a 0-dim scalar descale to a 1-element 1-D tensor.

    vLLM passes per-tensor fp8 descales as 0-dim scalars (shape ()). FlyDSL's
    from_dlpack rejects those -- a scalar has no stride-1 axis to auto-mark
    layout-dynamic -- so widen to [1] here. reshape on a 0-dim tensor is a view,
    not a copy, and numel is unchanged so _descales_decline still passes. A scalar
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


def _geometry_decline(
    head_size, num_query_heads, num_kv_heads, shuffled_kv_cache=False
) -> str | None:
    """Supported head dim and integral GQA (cu_seqlens length is owned by _shapes_decline)."""
    if num_query_heads % num_kv_heads:
        return "non-integral GQA group"
    if head_size == _HEAD_DIM:
        return None
    if not (
        head_size in _PACKED_HEAD_DIMS
        and not shuffled_kv_cache
        and num_query_heads // num_kv_heads in _PACKED_BN64_GROUPS
    ):
        return "head dim"
    return None


def _features_decline(
    softcap, alibi_slopes, qq_bias, q_scales, output_scale
) -> str | None:
    """Features the kernel has no path for; declining beats silently dropping."""
    if not (
        softcap == 0
        and alibi_slopes is None
        and qq_bias is None
        and q_scales is None
        and output_scale is None
    ):
        return "unsupported attention feature"
    return None


def _sinks_decline(sinks) -> str | None:
    """Sinks are not served by FlyDSL; auto-backend calls fall back to the
    Triton wrapper. Explicit-FlyDSL sinks calls raise instead."""
    return None if sinks is None else "sinks"


def _takes_packed(q_shape, num_kv_heads) -> bool:
    """Whether the GQA group of a D128/256 call takes the packed BN64 body. False
    for a malformed call, which both variant checks decline."""
    return (
        len(q_shape) == 3
        and num_kv_heads > 0
        and q_shape[1] % num_kv_heads == 0
        and q_shape[1] // num_kv_heads in _PACKED_BN64_GROUPS
    )


def _fmha_decline(
    packed: bool,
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
    kv_strides,
) -> str | None:
    """Why the D128/256 body picked by ``packed`` cannot serve the call, or None.
    ``kv_strides`` is ``_linear_kv_strides`` of a linear cache (None when
    shuffled). Batch limits, including ``num_seqs == 0``, are not checked. A
    narrow block table on the unpacked body passes and raises ValueError at
    launch."""
    if not is_flydsl_available(q.device.index):
        return "FlyDSL unavailable on this device"
    # FMHA softmax masks in the unscaled domain; scale <= 0 or non-finite breaks it.
    if softmax_scale is None or not _is_valid_softmax_scale(softmax_scale):
        return "softmax scale"

    # Rank and positivity first: later checks index q.shape and take modulo.
    q_shape = q.shape
    if len(q_shape) != 3 or num_kv_heads <= 0:
        return "q rank or KV head count"
    head_size = q_shape[-1]
    num_query_heads = q_shape[1]
    if _takes_packed(q_shape, num_kv_heads) != packed:
        return "GQA group takes the other body"

    return (
        _dispatch_mode_decline(window_size, block_table, skip_reduce)
        or _page_geometry_decline(block_size, max_seqlen_k, shuffled_kv_cache, packed)
        or _dtypes_decline(q, k, v, out, cu_seqlens_q, seqused_k, block_table)
        or _descales_decline(q_descale, k_descale, v_descale)
        or _geometry_decline(
            head_size, num_query_heads, num_kv_heads, shuffled_kv_cache
        )
        or _features_decline(softcap, alibi_slopes, qq_bias, q_scales, output_scale)
        or _sinks_decline(sinks)
        or _shapes_decline(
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
            packed,
        )
        or _strides_decline(
            q,
            out,
            k,
            v,
            block_table,
            num_query_heads,
            num_kv_heads,
            head_size,
            shuffled_kv_cache,
            kv_strides,
        )
    )


# The support checks of the two D128/256 variants.
_packed_decline = partial(_fmha_decline, True)
_unpacked_decline = partial(_fmha_decline, False)


# ---------------------------------------------------------------------------
# Muse D64 fp8_extend path
#
# The main D128 fmha builder above serves Qwen3-VL. The Muse model uses the
# D64 fp8_extend kernel: FP8 Q with q_descale=None as a runtime unit flag
# (k/v descales remain required f32[1] tensors), rank-5 shuffled KV cache with
# page 16 or 64, full or 2048 sliding window, optional head-RMSNorm x sigmoid
# output gate, bf16 output. These helpers validate and route that kernel
# without touching the D128 path's acceptance rules.
# ---------------------------------------------------------------------------
_MUSE_GQA = 8
_MUSE_KV_HEADS = (4, 2)  # TP4 (32Q/4KV) and TP8 (16Q/2KV), both GQA 8
_MUSE_PAGES = (16, 64)


def _muse_window_count(window_size):
    """Muse kernel window count: 0 for full (-1, -1), 2048 for (2047, 0)."""
    if window_size == (-1, -1):
        return 0
    try:
        w = tuple(window_size)
    except TypeError:
        return None
    if w == (2047, 0):
        return 2048
    return None


def _muse_descales_ok(q, q_descale, k_descale, v_descale) -> bool:
    """q_descale may be None (runtime unit flag, no tensor allocated); k and v
    descales must be one-element fp32 tensors on q's device."""
    for d, required in ((q_descale, False), (k_descale, True), (v_descale, True)):
        if d is None:
            if required:
                return False
            continue
        if (
            not isinstance(d, torch.Tensor)
            or d.dtype != torch.float32
            or d.numel() != 1
            or d.device != q.device
        ):
            return False
    return True


def _muse_shuffled_kv_ok(k, v, num_kv_heads, head_size, page) -> bool:
    """Rank-5 Muse layout: K [blk, kv, D/16, page, 16], V
    [blk, kv, page/16, D, 16], row-major contiguous, page 16 or 64, K/V outer
    strides equal."""
    if k.dim() != 5 or v.dim() != 5 or page not in _MUSE_PAGES:
        return False
    x = _KV_VEC_SIZE
    if head_size % x != 0:
        return False
    k_shape, v_shape = k.shape, v.shape
    if tuple(k_shape[1:]) != (num_kv_heads, head_size // x, page, x):
        return False
    if tuple(v_shape[1:]) != (num_kv_heads, page // x, head_size, x):
        return False
    if k_shape[0] != v_shape[0] or k_shape[0] <= 0:
        return False
    for t, shape in ((k, k_shape), (v, v_shape)):
        stride = 1
        for dim in reversed(range(5)):
            if t.stride(dim) != stride:
                return False
            stride *= shape[dim]
    return k.stride(0) == v.stride(0) and k.stride(1) == v.stride(1)


_MUSE_SPLIT_WORKSPACES: dict = {}
_MUSE_BALANCED_WORKSPACES: dict = {}
_MUSE_BALANCED_MAX_SEQS = 128
_MUSE_BALANCED_INLINE_MAX_SEQS = _SETTINGS["d64_balanced"]["inline_plan_max_seqs"]
_MUSE_BALANCED_INLINE_MIN_K = _SETTINGS["d64_balanced"]["inline_plan_min_keys"]
_MUSE_NO_SPLIT_MAX_TILES = _SETTINGS["d64_extend"]["no_split_max_tiles"]
_MUSE_NO_SPLIT_MAX_KEYS = _SETTINGS["d64_extend"]["no_split_max_keys"]
_MUSE_SEGMENT_ROWS = prepare_rows(_SETTINGS["d64_extend"]["segments"])


def _muse_pow2(n: int) -> int:
    return 1 << max(0, (max(int(n), 1) - 1).bit_length())


def _muse_auto_segments(
    max_seqlen_q,
    num_seqs: int,
    num_kv_heads: int,
    total_q: int | None = None,
    *,
    window: int = 0,
    max_seqlen_k: int = 0,
) -> int:
    """Muse split-KV segment count (at most 8) from the d64_extend settings.

    Uniform q8 launches the exact grid B*hkv*segments with no gap workgroups;
    other shapes keep grid_base=(total_q//16+B)*hkv. ``tiles`` counts 128-key
    tiles. Small key ranges, ragged q8 (total_q != 8*B) and q_len < 8 stay at 1.
    """
    q_len = int(max_seqlen_q)
    B = int(num_seqs)
    hkv = int(num_kv_heads)
    tq = int(total_q) if total_q is not None else q_len * B
    if q_len <= 1 or B <= 0 or hkv <= 0:
        return 1
    max_k = int(max_seqlen_k)
    effective_kv = min(max_k, window) if window and max_k > window else max_k
    nt = (effective_kv + q_len + 127) // 128
    if nt <= _MUSE_NO_SPLIT_MAX_TILES or max_k <= _MUSE_NO_SPLIT_MAX_KEYS:
        return 1
    if q_len == 8:
        if tq != 8 * B:
            return 1
        # Settings rows: a sliding window, and the full window up to 10 tiles,
        # take the largest S in (8, 4, 2) with grid*S <= 256 (one exact 256-WG
        # wave).
        mode = "q8_window" if window else "q8_full"
        grid = B * hkv
    elif q_len > 8:
        # Gap grid; the sliding and full window share one table. Its rows keep
        # q4k prefills (grid > 320) at 1.
        effective_kv = min(max_k, window + q_len) if window else max_k
        nt = (effective_kv + 127) // 128
        mode = "extend"
        grid = (tq // 16 + B) * hkv
    else:
        return 1
    return first_match(_MUSE_SEGMENT_ROWS, mode, grid, nt, B, q_len)


def _muse_validate_partials(
    partials,
    total_tokens: int,
    num_heads: int,
    device,
    *,
    min_segments: int = 1,
) -> int:
    """Validate split-KV partial buffers; returns max_segments (p_segs).

    Shape contract: O flat f32 with >= tokens*heads*p_segs*64 elements, M/L
    >= tokens*heads*p_segs elements, p_segs in [min_segments, 8]. Raises
    ValueError on malformed or too-small buffers (no silent p_segs growth)."""
    if not isinstance(partials, tuple) or len(partials) != 4:
        raise ValueError("partials must be a (O, M, L, max_segments) tuple")
    po, pm, pl, p_segs = partials
    if (
        isinstance(p_segs, bool)
        or not isinstance(p_segs, int)
        or p_segs < 1
        or p_segs > 8
    ):
        raise ValueError("partials max_segments must be an integer in [1, 8]")
    if p_segs < int(min_segments):
        raise ValueError("partials max_segments is smaller than segments")
    for t, name in ((po, "O"), (pm, "M"), (pl, "L")):
        if (
            not isinstance(t, torch.Tensor)
            or t.dtype != torch.float32
            or t.dim() != 1
            or t.device != device
        ):
            raise ValueError(
                f"partials {name} must be a flat float32 tensor on q's device"
            )
    tokens = int(total_tokens)
    heads = int(num_heads)
    if po.numel() < tokens * heads * p_segs * 64:
        raise ValueError(
            "partials O tensor is too small for tokens * heads * max_segments * 64"
        )
    if pm.numel() < tokens * heads * p_segs or pl.numel() < tokens * heads * p_segs:
        raise ValueError(
            "partials M/L tensors are too small for tokens * heads * max_segments"
        )
    return p_segs


def _muse_split_workspace(device, num_heads: int, total_tokens: int, segments: int):
    """Grow-only persistent fp32 partial workspace per (device, stream, heads).

    Returns (O, M, L, max_segments) flat 1-D views, or None when growth is
    needed inside CUDA graph capture (no allocations inside capture)."""
    idx = device.index
    if idx is None:
        idx = torch.cuda.current_device()
    dev = torch.device("cuda", idx)
    stream = torch.cuda.current_stream(idx).cuda_stream
    key = (idx, stream, int(num_heads))
    ent = _MUSE_SPLIT_WORKSPACES.get(key)
    if (
        ent is not None
        and ent["tok_cap"] >= total_tokens
        and ent["seg_cap"] >= segments
    ):
        if torch.cuda.is_current_stream_capturing():
            ent["captured"] = True
        return (ent["o"], ent["m"], ent["l"], ent["seg_cap"])
    if torch.cuda.is_current_stream_capturing():
        return None
    tok_cap = _muse_pow2(max(total_tokens, 0 if ent is None else ent["tok_cap"]))
    seg_cap = min(8, _muse_pow2(max(segments, 0 if ent is None else ent["seg_cap"])))
    from aiter.utility.graph_alloc import persistent_alloc

    with persistent_alloc(dev):
        parts_o = torch.empty(
            tok_cap * num_heads * seg_cap * 64, dtype=torch.float32, device=dev
        )
        parts_m = torch.empty(
            tok_cap * num_heads * seg_cap, dtype=torch.float32, device=dev
        )
        parts_l = torch.empty_like(parts_m)
    if ent is None:
        ent = {"pinned": []}
        _MUSE_SPLIT_WORKSPACES[key] = ent
    elif ent.get("captured"):
        ent["pinned"].append((ent["o"], ent["m"], ent["l"]))
    ent.update(
        tok_cap=tok_cap,
        seg_cap=seg_cap,
        o=parts_o,
        m=parts_m,
        l=parts_l,
        captured=False,
    )
    return (parts_o, parts_m, parts_l, seg_cap)


def _muse_balanced_grid_slots(num_seqs: int, hkv: int, max_seqlen_k: int | None) -> int:
    """Safe static slot-grid upper bound for the balanced plan (host-only).

    The plan computes seg=max(ceil(T*hkv/prog_live), 8) from device lengths and
    slots=sum ceil(t_i/seg). For any live count L and per-seq tiles <=
    ceil(max_k/64): sum ceil(t_i/seg) <= min(ceil(L*tmax/8), prog//hkv) + L - 1
    (T/seg <= T/8 and T/seg <= prog/hkv; ceil-sum adds L-1). This bound is
    monotone in L, so the candidates are L=1 (prog 512), L=min(B,5) (1024),
    and L=B for B>=6 (896). Conservative fallback when max_k is None."""
    B = int(num_seqs)
    hk = int(hkv)
    if B <= 0 or hk <= 0:
        return 1
    if max_seqlen_k is None:
        return 1024 // hk + B
    mk = int(max_seqlen_k)
    if mk <= 0:
        return 1024 // hk + B
    tile = 64
    tmax = (mk + tile - 1) // tile
    caps = []

    def cap(live: int, prog: int) -> int:
        return min((live * tmax + 7) // 8, prog // hk) + (live - 1)

    caps.append(cap(1, 512))
    if B >= 2:
        caps.append(cap(min(B, 5), 1024))
    if B >= 6:
        caps.append(cap(B, 896))
    return max(1, max(caps))


def _muse_balanced_workspace(device, hkv: int, num_seqs: int, max_seqlen_k=None):
    """Grow-only workspace for the balanced full-verify split path.

    Returns (work_info, seq_info, p_o, p_m, p_l, slots_cap) with slots_cap for
    this call (static grid), or None when growth is needed inside capture."""
    idx = device.index
    if idx is None:
        idx = torch.cuda.current_device()
    dev = torch.device("cuda", idx)
    stream = torch.cuda.current_stream(idx).cuda_stream
    key = (idx, stream, int(hkv))
    ent = _MUSE_BALANCED_WORKSPACES.get(key)
    if max_seqlen_k is not None:
        slots_need = _muse_balanced_grid_slots(num_seqs, hkv, max_seqlen_k)
    elif ent is not None and "grid_slots" in ent:
        slots_need = int(ent["grid_slots"])
    else:
        slots_need = 1024 // int(hkv) + int(num_seqs)
    if (
        ent is not None
        and ent["slots_cap"] >= slots_need
        and ent["seqs_cap"] >= num_seqs
    ):
        if torch.cuda.is_current_stream_capturing():
            ent["captured"] = True
        if max_seqlen_k is not None:
            ent["grid_slots"] = slots_need
        return (
            ent["work"],
            ent["seq_info"],
            ent["o"],
            ent["m"],
            ent["l"],
            slots_need,
        )
    if torch.cuda.is_current_stream_capturing():
        return None
    slots_cap = _muse_pow2(max(slots_need, 0 if ent is None else ent["slots_cap"]))
    seqs_cap = _muse_pow2(max(num_seqs, 0 if ent is None else ent["seqs_cap"]))
    from aiter.utility.graph_alloc import persistent_alloc

    with persistent_alloc(dev):
        work = torch.empty(slots_cap * 4, dtype=torch.int32, device=dev)
        seq_info = torch.empty(seqs_cap * 2, dtype=torch.int32, device=dev)
        p_o = torch.empty(slots_cap * hkv * 64 * 64, dtype=torch.float32, device=dev)
        p_m = torch.empty(slots_cap * hkv * 64, dtype=torch.float32, device=dev)
        p_l = torch.empty(slots_cap * hkv * 64, dtype=torch.float32, device=dev)
    if ent is None:
        ent = {"pinned": []}
        _MUSE_BALANCED_WORKSPACES[key] = ent
    elif ent.get("captured"):
        ent["pinned"].append(
            (ent["work"], ent["seq_info"], ent["o"], ent["m"], ent["l"])
        )
    ent.update(
        slots_cap=slots_cap,
        seqs_cap=seqs_cap,
        work=work,
        seq_info=seq_info,
        o=p_o,
        m=p_m,
        l=p_l,
        captured=False,
    )
    if max_seqlen_k is not None:
        ent["grid_slots"] = slots_need
    return (work, seq_info, p_o, p_m, p_l, slots_need)


def _route_muse_balanced(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    max_seqlen_k,
    softmax_scale,
    block_table,
    q_descale,
    k_descale,
    v_descale,
    output_gate,
    output_gate_norm_eps,
):
    from .kernels.muse_balanced_verify import (
        balanced_main,
        balanced_plan,
        balanced_reduce,
    )

    hkv = int(k.shape[1])
    num_seqs = int(seqused_k.numel())
    if num_seqs > _MUSE_BALANCED_MAX_SEQS:
        raise ValueError(
            f"Muse balanced verify supports at most {_MUSE_BALANCED_MAX_SEQS} sequences"
        )
    ws = _muse_balanced_workspace(q.device, hkv, num_seqs, max_seqlen_k)
    if ws is None:
        raise RuntimeError(
            "Muse balanced verify workspace growth is not allowed during CUDA "
            "graph capture; pre-warm the same stream and geometry before capture"
        )
    work, seq_info, p_o, p_m, p_l, slots_cap = ws
    inline_plan = (
        num_seqs <= _MUSE_BALANCED_INLINE_MAX_SEQS
        and int(max_seqlen_k) >= _MUSE_BALANCED_INLINE_MIN_K
    )
    dev_idx = q.device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    with torch.cuda.device(dev_idx):
        if not inline_plan:
            balanced_plan(seqused_k, work, seq_info, hkv, slots_cap)
        balanced_main(
            q,
            k,
            v,
            cu_seqlens_q,
            seqused_k,
            block_table,
            work,
            p_o,
            p_m,
            p_l,
            q_descale,
            k_descale,
            v_descale,
            float(softmax_scale),
            hkv,
            slots_cap,
            seq_info=seq_info,
            inline_plan=1 if inline_plan else 0,
        )
        balanced_reduce(
            out,
            cu_seqlens_q,
            seqused_k,
            seq_info,
            p_o,
            p_m,
            p_l,
            v_descale,
            output_gate=output_gate,
            output_gate_norm_eps=output_gate_norm_eps,
            hkv=hkv,
        )
    return out


def _muse_gate_ok(q, out, output_gate, output_gate_norm_eps) -> bool:
    """Gate is accepted only as the full pair (bf16 gate + positive eps) for
    D64 bf16 output; plain sigmoid gate stays on the Triton path."""
    if output_gate is None and output_gate_norm_eps is None:
        return True
    if output_gate is None or output_gate_norm_eps is None:
        return False
    try:
        eps = float(output_gate_norm_eps)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(eps) or eps <= 0.0:
        return False
    if q.shape[-1] != 64 or out.dtype != torch.bfloat16:
        return False
    if (  # noqa: SIM103
        not isinstance(output_gate, torch.Tensor)
        or output_gate.dtype != torch.bfloat16
        or output_gate.dim() != 2
        or output_gate.stride(1) != 1
        or tuple(output_gate.shape) != (q.shape[0], q.shape[1] * q.shape[2])
        or int(output_gate.stride(0)) < int(output_gate.shape[1])
        or output_gate.device != q.device
    ):
        return False
    return True


def _muse_extend_decline(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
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
    output_gate,
    output_gate_norm_eps,
    segments=None,
    partials=None,
) -> str | None:
    """Why the Muse D64 fp8_extend kernel (rank-5 shuffled page 16/64, full or
    window 2048, TP4/TP8 GQA 8, bf16 output, optional D64 gate) cannot serve the
    call, or None. Malformed ``partials`` raise. AOT enrolls a main key for
    every accepted call, so run-only needs no further check."""
    dev_idx = q.device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    if not is_flydsl_available(dev_idx):
        return "FlyDSL unavailable on this device"
    if softmax_scale is None or not _is_valid_softmax_scale(softmax_scale):
        return "softmax scale"
    if not causal or skip_reduce:
        return "non-causal or skip_reduce"
    window = _muse_window_count(window_size)
    if window is None:
        return "window size"
    if (
        softcap != 0
        or alibi_slopes is not None
        or qq_bias is not None
        or q_scales is not None
        or output_scale is not None
        or sinks is not None
    ):
        return "unsupported attention feature"
    q_shape = q.shape
    if len(q_shape) != 3 or num_kv_heads <= 0 or q_shape[0] <= 0:
        return "q rank, KV head count or empty q"
    if int(num_kv_heads) not in _MUSE_KV_HEADS:
        return "KV head count"
    head_size = int(q_shape[-1])
    num_query_heads = int(q_shape[1])
    if head_size != 64 or num_query_heads % num_kv_heads != 0:
        return "head dim or non-integral GQA group"
    gqa = num_query_heads // num_kv_heads
    if gqa != _MUSE_GQA:
        return "GQA group"
    if (
        q.dtype != _FP8_DTYPE
        or k.dtype != _FP8_DTYPE
        or v.dtype != _FP8_DTYPE
        or out.dtype != torch.bfloat16
        or out.shape != q_shape
    ):
        return "q/k/v/out dtype or out shape"
    if (
        q.stride(2) != 1
        or q.stride(1) != head_size
        or out.stride(2) != 1
        or out.stride(1) != head_size
    ):
        return "q or out head layout"
    if (
        cu_seqlens_q.dtype != torch.int32
        or seqused_k.dtype != torch.int32
        or block_table.dtype != torch.int32
        or cu_seqlens_q.dim() != 1
        or seqused_k.dim() != 1
        or cu_seqlens_q.stride(0) != 1
        or seqused_k.stride(0) != 1
        or block_table.dim() != 2
        or block_table.stride(1) != 1
        or block_table.stride(0) != block_table.shape[1]
    ):
        return "index tensor dtype or layout"
    if (
        num_seqs <= 0
        or num_seqs > 0xFFFF
        or seqused_k.numel() != num_seqs
        or cu_seqlens_q.numel() != num_seqs + 1
        or block_table.shape[0] < num_seqs
        or block_table.shape[1] < 1
    ):
        return "sequence count or index tensor length"
    try:
        max_k = int(max_seqlen_k)
    except (TypeError, ValueError):
        return "max_seqlen_k is not an integer"
    if max_k < 0 or block_table.shape[1] * int(block_size) < max_k:
        return "block table too narrow or negative max_seqlen_k"
    if not shuffled_kv_cache or k.dim() != 5:
        return "KV cache is not shuffled rank 5"
    if not _muse_shuffled_kv_ok(k, v, num_kv_heads, head_size, int(block_size)):
        return "shuffled K/V shape, page or strides"
    if not _muse_descales_ok(q, q_descale, k_descale, v_descale):
        return "descales"
    if not _muse_gate_ok(q, out, output_gate, output_gate_norm_eps):
        return "output gate"
    if segments is not None and (
        isinstance(segments, bool)
        or not isinstance(segments, int)
        or segments < 1
        or segments > 8
    ):
        return "segments is not an integer in [1, 8]"
    if partials is not None:
        _muse_validate_partials(
            partials,
            int(q.shape[0]),
            int(q.shape[1]),
            q.device,
            min_segments=int(segments or 1),
        )
    if any(
        t.device != q.device for t in (out, k, v, cu_seqlens_q, seqused_k, block_table)
    ):
        return "tensors are not on q's device"
    return None


def _muse_balanced_decline(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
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
    output_gate,
    output_gate_norm_eps,
    max_seqlen_q,
    segments,
    partials,
) -> str | None:
    """Why the balanced full-verify kernel cannot serve the call, or None. It
    takes full-window uniform q8 calls the extend check also accepts."""
    # Head dim first: int(max_seqlen_q) raises on values the D128/256 path
    # receives unexamined.
    if not (q.dim() == 3 and q.shape[-1] == 64):
        return "head dim"
    if segments is not None or partials is not None:
        return "explicit split-KV"
    if window_size != (-1, -1):
        return "sliding window"
    if not (int(max_seqlen_q) == 8 and q.shape[0] == 8 * int(num_seqs)):
        return "not uniform q8"
    if not int(num_seqs) <= _MUSE_BALANCED_MAX_SEQS:
        return "too many sequences"
    return _muse_extend_decline(
        q,
        k,
        v,
        out,
        cu_seqlens_q,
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
        output_gate,
        output_gate_norm_eps,
    )


def _route_muse_fp8_extend(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    max_seqlen_k,
    softmax_scale,
    window_size,
    block_table,
    q_descale,
    k_descale,
    v_descale,
    output_gate,
    output_gate_norm_eps,
    *,
    max_seqlen_q,
    num_seqs,
    num_kv_heads,
    segments=None,
    partials=None,
):
    """Launch the Muse fp8_extend kernel (and split-KV reduce when needed); returns out."""
    from .kernels.fp8_extend_muse import fp8_extend_attention

    window = _muse_window_count(window_size)
    dev_idx = q.device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    uniform_q8 = int(max_seqlen_q) == 8 and int(q.shape[0]) == 8 * int(num_seqs)
    if segments is None:
        chosen = _muse_auto_segments(
            max_seqlen_q,
            int(num_seqs),
            int(num_kv_heads),
            int(q.shape[0]),
            window=window,
            max_seqlen_k=int(max_seqlen_k) if max_seqlen_k is not None else 0,
        )
    else:
        chosen = int(segments)
    if chosen > 8:
        raise ValueError("segments must be in [1, 8]")
    if chosen > 1:
        if partials is None:
            ws = _muse_split_workspace(
                q.device, int(q.shape[1]), int(q.shape[0]), chosen
            )
            if ws is None:
                raise RuntimeError(
                    "Muse split-KV workspace growth is not allowed during CUDA "
                    "graph capture; pre-warm the same stream and geometry before "
                    "capture (workspace unavailable inside capture)"
                )
        else:
            _muse_validate_partials(
                partials,
                int(q.shape[0]),
                int(q.shape[1]),
                q.device,
                min_segments=chosen,
            )
            ws = partials
        with torch.cuda.device(dev_idx):
            fp8_extend_attention(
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
                float(softmax_scale),
                window=window,
                segments=chosen,
                partials=ws,
                uniform_q8=uniform_q8,
            )
            from .kernels.muse_extend_reduce import muse_extend_reduce

            muse_extend_reduce(
                out,
                v_descale,
                ws,
                chosen,
                int(q.shape[1]),
                output_gate=output_gate,
                output_gate_norm_eps=output_gate_norm_eps,
            )
        return out
    if partials is not None:
        raise ValueError(
            "partials requires segments > 1 (explicit segments=1 or auto segments 1)"
        )
    with torch.cuda.device(dev_idx):
        fp8_extend_attention(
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
            float(softmax_scale),
            window=window,
            output_gate=output_gate,
            output_gate_norm_eps=output_gate_norm_eps,
            segments=1,
            uniform_q8=uniform_q8,
        )
    return out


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
    output_gate=None,
    output_gate_norm_eps=None,
    segments: int | None = None,
    partials=None,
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

    # Muse fp8_extend: D64 rank-5 shuffled page 16/64 calls, plus any call
    # carrying the head-RMSNorm gate. D128 and non-Muse calls keep the main
    # D128 gate below unchanged; when a gate call cannot use the Muse kernel,
    # return None (the Triton fallback has no norm-gate semantics).
    muse_feature = output_gate is not None or output_gate_norm_eps is not None
    split_feature = segments is not None or partials is not None
    q_shape = q.shape
    muse_try = len(q_shape) == 3 and q_shape[-1] == 64
    if split_feature and not muse_try:
        return None
    if muse_try:
        muse_call = (
            q,
            k,
            v,
            out,
            cu_seqlens_q,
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
            output_gate,
            output_gate_norm_eps,
        )
        # Full verify q8 (full window) routes to the balanced device-plan kernel
        # unless the caller explicitly requested extend split segments.
        if _muse_balanced_decline(*muse_call, max_seqlen_q, segments, partials) is None:
            res = _route_muse_balanced(
                q,
                k,
                v,
                out,
                cu_seqlens_q,
                seqused_k,
                max_seqlen_k,
                softmax_scale,
                block_table,
                q_descale,
                k_descale,
                v_descale,
                output_gate,
                output_gate_norm_eps,
            )
            if res is not None:
                return res
            raise RuntimeError("Muse balanced verify returned no output")
        if _muse_extend_decline(*muse_call, segments, partials) is None:
            return _route_muse_fp8_extend(
                q,
                k,
                v,
                out,
                cu_seqlens_q,
                seqused_k,
                max_seqlen_k,
                softmax_scale,
                window_size,
                block_table,
                q_descale,
                k_descale,
                v_descale,
                output_gate,
                output_gate_norm_eps,
                max_seqlen_q=max_seqlen_q,
                num_seqs=num_seqs,
                num_kv_heads=num_kv_heads,
                segments=segments,
                partials=partials,
            )
    if muse_feature or split_feature:
        return None

    kv_strides = (
        None
        if shuffled_kv_cache
        else _linear_kv_strides(k, v, num_kv_heads, q_shape[-1])
    )
    packed_bn64 = _takes_packed(q_shape, num_kv_heads)
    fmha_decline = _packed_decline if packed_bn64 else _unpacked_decline
    # vLLM may pad the table with extra rows; launchers take exactly num_seqs rows.
    # A short table is declined by the check, so slice only after it passes.
    decline = fmha_decline(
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
        kv_strides,
    )
    if decline is not None:
        return None
    block_table = block_table[:num_seqs]
    head_size = q_shape[2]
    page_size = _PAGE_SIZE if shuffled_kv_cache else k.shape[1]
    num_query_heads = q_shape[1]
    group = num_query_heads // num_kv_heads

    # FlyDSL exposes no stable runtime-options API, so read the parsed run_only
    # option directly (not os.environ, whose OptBool parse differs). A run-only
    # deployment serves AOT artifacts only, so it declines what _aot_built says
    # has none; pa_decode has none either.
    run_only = _flydsl_runtime.run_only
    if run_only and not _aot_built(
        head_size,
        num_kv_heads,
        group,
        page_size,
        kv_strides,
        causal,
        max_seqlen_q == 1,
    ):
        return None

    if (
        max_seqlen_q == 1
        and not run_only
        and _pa_decode_ok(max_seqlen_q, shuffled_kv_cache, out, num_seqs)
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
        block_m = (
            BN64_BLOCK_M  # fixed by the body; keeps the cache key equal to the AOT job
        )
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
            "interleaved": _interleaved(
                num_kv_heads, bool(causal), int(q.shape[0]), int(max_seqlen_q), num_seqs
            ),
        }
        bn64_args = {"total_q": int(q.shape[0])}
        # The split choice must not depend on run_only: AOT replays this host code
        # and enrolls whichever key it picks, so run-only requests the same key.
        if out_dtype_str == "bf16" and max_seqlen_q > 1:
            splits, s_cap = _split_plan(
                num_kv_heads,
                num_query_heads,
                head_size,
                int(q.shape[0]),
                int(max_seqlen_q),
                int(max_seqlen_k),
            )
            if splits > 1:
                # Grid y is S_cap; host policy: every tile runs s splits (s_rt = s).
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
        kernel = _kernel(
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
