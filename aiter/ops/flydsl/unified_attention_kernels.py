# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL fp8 paged unified attention on gfx950.

The fmha_gfx950 builder serves prefill and, by default, decode (1-token rows).
FlyDSL pa_decode takes shuffled-cache decode instead once ``pa_decode`` sets
``SUPPORTS_FP8_QUERY``. Causal calls outside the routing region return None so
the caller falls back to the Triton wrapper (Gluon on gfx950).
"""

from __future__ import annotations

import os
from functools import lru_cache

import torch

# Not in FlyDSL's stable API list, and no stable replacement exists at the pinned
# FlyDSL; see the run_only note in flydsl_unified_attention.
from flydsl.utils.env import runtime as _flydsl_runtime

from aiter import logger
from aiter.ops.unified_attention import _device_of, _pa_decode_env

from .kernels.flash_attn_func_fp8_gfx950 import (
    _FP8_AUTOSPLIT_MAX_WS_BYTES,
    _FP8_LONG_SEQ,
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
from .kernels.fmha_gfx950_d64 import fp8_extend_gfx950 as _fp8_extend_gfx950
from .kernels.fmha_gfx950_d64.fp8_extend_gfx950 import P_MAX_LOG2

__all__ = ["flydsl_unified_attention", "packed_bn64_workgroups"]


def is_flydsl_available(device_index: int) -> bool:
    # The adapter's import boundary already handles an absent FlyDSL package.
    return _gpu_arch_cached(device_index) == "gfx950"


# The KV tile BLOCK_N is pinned at 64 by the MFMA tile, and 64 is the cache page
# of every layout. A linear cache on the packed body may also use the smaller
# _SUBPAGE_SIZES pages (vLLM ROCM_AITER_FA's 16), each tile then spanning several.
_PAGE_SIZE = 64

# Head dim is fixed by the kernel (it raises on anything else).
_HEAD_DIM = 128

# Vectorization width of the shuffled 5D KV cache: 16 fp8 elements = one
# 128-bit dwordx4.
_KV_VEC_SIZE = 16


# The block table is staged through a fixed LDS window of PAGED_BT_LDS_SIZE=2048
# entries. Past that the stager writes only `local_tile < segment_tiles` slots
# and silently drops the remaining page ids -- wrong output, not a fault -- so
# the KV length must be capped here: 2048 pages * 64 tokens = 131072 tokens.
_MAX_KV_TILES = 2048

_FP8_DTYPE = torch.float8_e4m3fn

# GQA group sizes routed to the packed BN64 body. Group 1 is deliberately absent:
# packing one head per group is a no-op, so it keeps the unpacked body.
_PACKED_BN64_GROUPS = (4, 8, 16)

# KV head count of the AOT-built keys (Qwen3-VL); aiter/aot/flydsl/unified_attention.py
# enrolls GQA groups _PACKED_BN64_GROUPS at this count.
_AOT_NUM_KV_HEADS = 4

# (Hkv, GQA group) of the causal K|V-packed sub-page keys AOT builds: vLLM
# ROCM_AITER_FA's prefill for Qwen3-VL, Qwen3, Qwen3-Next and Qwen3.5 per GPU.
_AOT_SUBPAGE_HEADS = ((8, 4), (4, 8), (4, 16), (1, 8))

# Packed BN64 split-KV (bf16 output, query rows > 1). Splits are picked against one resident round of
# workgroups (WGs per CU x CUs): each q-block's KV tiles are split evenly, and the split count minimises
# rounds(s) / s + _SPLIT_COST * s, the second term standing for partial stores plus combine (measured 2-3% of the
# kernel per extra split). Each split keeps at least _SPLIT_MIN_TILES 64-token tiles. A grid that already
# fills a round keeps the single-pass body (prefill).
_SPLIT_COST = 0.01
_SPLIT_MIN_TILES = 32
_SPLIT_MAX = 16
# Split counts the router may pick. A few values keep the key space (and the AOT list) finite:
# every count is its own compiled kernel.
_SPLIT_CHOICES = (1, 2, 3, 4, 6, 8)


def _packed_kv_splits(num_wgs: int, max_seqlen_k: int, slots: int) -> int:
    if num_wgs >= slots:
        return 1
    tiles = -(-max_seqlen_k // _PAGE_SIZE)
    cap = max(1, min(_SPLIT_MAX, tiles // _SPLIT_MIN_TILES))
    return min(
        [s for s in _SPLIT_CHOICES if s <= cap],
        key=lambda s: -(-num_wgs * s // slots) / s + _SPLIT_COST * s,
    )


def _packed_q_block_wgs(num_kv_heads: int, group: int, total_q: int) -> int:
    """Real q-blocks of a packed BN64 launch (the grid's spare slots, one per
    sequence, exit at once). The AOT split jobs steer their shapes with it."""
    return num_kv_heads * -(-total_q // (BN64_BLOCK_M // group))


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


# Packed BN64 adds batch_chunks, interleaved and the split count to the key, so it is
# several times the base config space (the AOT jobs alone are ~1000 keys); a thrash
# would retrace (~75 ms per flyc.compile).
@lru_cache(maxsize=2048)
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
        head_dim=_HEAD_DIM,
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
    if page_size != _PAGE_SIZE and not packed:
        return False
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
        k.shape[2:] != (num_kv_heads, _HEAD_DIM)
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
    kv_strides,
) -> bool:
    """Check the exact layout the kernel's two scalar strides imply.

    The launcher takes one ``stride_q_n`` and one ``stride_kv_n`` and derives
    every offset from them, so anything else must be declined rather than
    silently mis-addressed. ``kv_strides`` is ``_linear_kv_strides`` of a
    linear cache.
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
    return kv_strides is not False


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


def _aot_strided_enrolled(num_kv_heads, group, page_size, kv_strides, causal) -> bool:
    """Whether AOT enrolls this strided or sub-page key: only vLLM's K|V-packed
    strides, at _AOT_NUM_KV_HEADS for 64-token pages and at _AOT_SUBPAGE_HEADS
    (causal) below."""
    if kv_strides != _packed_kv_strides(num_kv_heads, _HEAD_DIM, page_size):
        return False
    if page_size == _PAGE_SIZE:
        return group in _PACKED_BN64_GROUPS and num_kv_heads == _AOT_NUM_KV_HEADS
    return causal and (num_kv_heads, group) in _AOT_SUBPAGE_HEADS


def _aot_built(num_kv_heads, group, page_size, kv_strides, causal, decode) -> bool:
    """Whether AOT builds the key of a call that run-only must otherwise decline:
    decode reuses the packed prefill keys, built at _AOT_NUM_KV_HEADS, and only
    vLLM's K|V-packed strides have strided or sub-page keys. Other dense or
    shuffled 64-token prefill shapes are not listed here; they raise on a miss."""
    packed = group in _PACKED_BN64_GROUPS
    if decode and not (packed and num_kv_heads == _AOT_NUM_KV_HEADS):
        return False
    if kv_strides is None and page_size == _PAGE_SIZE:
        return True
    return _aot_strided_enrolled(num_kv_heads, group, page_size, kv_strides, causal)


def _split_aot_built(
    num_kv_heads,
    group,
    page_size,
    kv_strides,
    causal,
    splits,
    rescale_threshold,
) -> bool:
    """Whether AOT builds the split-KV key of a packed BN64 bf16 call. Unlike the
    single-pass key, the dense and shuffled 64-token layouts are enrolled at
    _AOT_NUM_KV_HEADS only. At the short-KV threshold the split cap
    (_SPLIT_MIN_TILES tiles per split) leaves only two splits, so no other count
    has a key there."""
    if splits not in _SPLIT_CHOICES[1:] or group not in _PACKED_BN64_GROUPS:
        return False
    if rescale_threshold == _fp8_rescale_threshold(_FP8_LONG_SEQ) and splits != 2:
        return False
    if kv_strides is None and page_size == _PAGE_SIZE:
        return num_kv_heads == _AOT_NUM_KV_HEADS
    return _aot_strided_enrolled(num_kv_heads, group, page_size, kv_strides, causal)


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


def _dispatch_mode_ok(window_size, block_table, skip_reduce) -> bool:
    """Paged, full-window, non-reduce. The reduce flag belongs to a Triton
    layout this kernel does not read. Causal and non-causal are both built.

    ``shuffled_kv_cache`` is not gated here: ``_get_kernel`` selects the layout
    and ``_strides_ok`` validates the 5D K/V shape.
    """
    return window_size == (-1, -1) and block_table is not None and not skip_reduce


def _page_geometry_ok(block_size, max_seqlen_k, shuffled_kv_cache) -> bool:
    """Structural page shape, not tunable: 64-token pages, or _SUBPAGE_SIZES on a
    linear cache (_shapes_ok requires the packed body), and KV within the staged
    block-table window."""
    pages = (_PAGE_SIZE,) if shuffled_kv_cache else (_PAGE_SIZE, *_SUBPAGE_SIZES)
    return (
        block_size in pages
        and (max_seqlen_k + _PAGE_SIZE - 1) // _PAGE_SIZE <= _MAX_KV_TILES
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


def _descales_ok(q_descale, k_descale, v_descale, device=None) -> bool:
    """Per-tensor fp8 descales are mandatory: the kernel reads all three to form
    c_logit_scale and the V dequant. They reach here through _as_1d_descale, so
    numel()==1 admits a [1] tensor, a 0-dim scalar and a broadcast scalar alike;
    per-head descales decline. With ``device``, each must also live on it: the
    kernel dereferences the raw pointer on the launch device."""
    return all(
        d is not None
        and d.dtype == torch.float32
        and d.numel() == 1
        and (device is None or d.device == device)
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
    if d is None or (d.ndim == 1 and d.numel() == 1):
        return d
    if d.ndim == 0:
        return d.reshape(1)
    if (d.ndim > 1 or d.numel() > 1) and all(
        s == 0 or n == 1 for n, s in zip(d.shape, d.stride())
    ):
        return d.as_strided((1,), (1,))
    return d


def _geometry_ok(head_size, num_query_heads, num_kv_heads) -> bool:
    """Fixed head dim and integral GQA (cu_seqlens length is owned by _shapes_ok)."""
    return head_size == _HEAD_DIM and num_query_heads % num_kv_heads == 0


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
    kv_strides,
) -> bool:
    """Return whether the configuration satisfies the FlyDSL device, dtype, feature,
    and layout requirements. ``kv_strides`` is ``_linear_kv_strides`` of a linear
    cache (None when shuffled)."""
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
        and _page_geometry_ok(block_size, max_seqlen_k, shuffled_kv_cache)
        and _dtypes_ok(q, k, v, out, cu_seqlens_q, seqused_k, block_table)
        and _descales_ok(q_descale, k_descale, v_descale)
        and _geometry_ok(head_size, num_query_heads, num_kv_heads)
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
            kv_strides,
        )
    )


_FP8_EXTEND_HEAD_SIZES = (64, 128)
_FP8_EXTEND_GQA = (1, 2, 4, 8, 16, 32)
_FP8_EXTEND_MAX_WINDOW = 2048


def _fp8_extend_window(window_size):
    """Sliding-window length for fp8_extend, or None when unsupported. (-1, -1)
    is full attention (0); (w - 1, 0) is a window of w keys."""
    if window_size == (-1, -1):
        return 0
    left, right = window_size
    if right == 0 and 0 <= left < _FP8_EXTEND_MAX_WINDOW:
        return left + 1
    return None


# The launcher keys AOT builds for fp8_extend (aiter/aot/flydsl/fp8_extend.py):
# the Muse head_dim 64 / GQA 8 shapes, K|V-packed 16-token pages, exact softmax.
_AOT_EXTEND_KV_HEADS = (4, 2)
_AOT_EXTEND_WINDOWS = (0, 2048)
_AOT_EXTEND_SOFTMAX_SCALE = 64**-0.5 * 5.4730064863875
# logb = max(8, num_seqs.bit_length()) is compile-time: AOT builds only the
# bucket of fewer than 256 sequences.
_AOT_EXTEND_MAX_SEQS = 255


def _fp8_extend_aot_built(q, k, softmax_scale, window_size, num_seqs) -> bool:
    """Whether the launcher key of this call is one the AOT build compiles, so a
    run-only process can serve it from the prebuilt cache. Mirrors the key fields
    of ``fp8_extend_gfx950._launcher``; other calls decline rather than miss."""
    window = _fp8_extend_window(window_size)
    hk = k.shape[2]
    return (
        q.shape[-1] == 64
        and window in _AOT_EXTEND_WINDOWS
        and hk in _AOT_EXTEND_KV_HEADS
        and q.shape[1] == 8 * hk
        and num_seqs <= _AOT_EXTEND_MAX_SEQS
        and k.shape[1] == 16
        and tuple(k.stride()[:3]) == (hk * 16 * 128, 128, 16 * 128)
        and float(softmax_scale) == _AOT_EXTEND_SOFTMAX_SCALE
        and os.environ.get("AITER_FLYDSL_FP8_EXTEND_EXP_FREE", "0") != "1"
    )


def _fp8_extend_supported(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    max_seqlen_q,
    seqused_k,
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
    softmax_scale,
    max_seqlen_k=0,
):
    """(ok, reason) for the Muse fp8_extend kernel (head_dim 64/128, sliding window)."""
    # The router's memoised runtime arch query; None index is the current device.
    if _device_of(q)[0] != "gfx950":
        return False, "not gfx950"
    if not causal:
        return False, "non-causal"
    if shuffled_kv_cache or block_table is None or skip_reduce:
        return False, "shuffled cache, no block table or skip_reduce"
    if softmax_scale is None or not _is_valid_softmax_scale(softmax_scale):
        return False, "invalid softmax_scale"
    if q.dim() != 3 or k.dim() != 4 or v.dim() != 4 or num_kv_heads <= 0:
        return False, "rank"
    if not (
        q.dtype == k.dtype == v.dtype == _FP8_DTYPE and out.dtype == torch.bfloat16
    ):
        return False, "dtype"
    if (
        cu_seqlens_q.dtype != torch.int32
        or seqused_k.dtype != torch.int32
        or block_table.dtype != torch.int32
    ):
        return False, "index dtype"
    head_size = q.shape[-1]
    if head_size not in _FP8_EXTEND_HEAD_SIZES or k.shape[3] != head_size:
        return False, "head_dim"
    if q.shape[1] % num_kv_heads or q.shape[1] // num_kv_heads not in _FP8_EXTEND_GQA:
        return False, "gqa ratio"
    if k.shape[2] != num_kv_heads or v.shape[2] != num_kv_heads:
        return False, "kv heads"
    if _fp8_extend_window(window_size) is None:
        return False, "window"
    # The kernel loads one page id per pair of 16-row blocks, so a page of an odd
    # number (> 1) of blocks would read the wrong page or head.
    if k.shape[1] != block_size or not (
        block_size == 16 or (block_size > 0 and block_size % 32 == 0)
    ):
        return False, "page size"
    if any(
        t.device != q.device for t in (out, k, v, cu_seqlens_q, seqused_k, block_table)
    ):
        return False, "device"
    # The kernel reads the table with an unchecked bound, so a short table must decline.
    if block_table.dim() != 2 or block_table.shape[1] < -(
        -int(max_seqlen_k) // block_size
    ):
        return False, "block table width"
    # Equal strides alone admit a V with a different page count.
    if k.shape != v.shape:
        return False, "kv shape"
    if k.stride() != v.stride() or k.stride(-1) != 1 or block_table.stride(1) != 1:
        return False, "kv strides"
    # The launcher addresses K/V rows and Q tokens in 4-byte words (kv_s1 // 4,
    # q_off // 4), so a stride that is not a multiple of 4 would truncate.
    if k.stride(1) % 4 or q.stride(0) % 4:
        return False, "stride alignment"
    if (
        q.stride(2) != 1
        or q.stride(1) != head_size
        or out.stride(2) != 1
        or out.stride(1) != head_size
        or out.shape != q.shape
    ):
        return False, "q/out layout"
    if not (softcap == 0 and alibi_slopes is None and qq_bias is None):
        return False, "unsupported feature"
    if q_scales is not None or output_scale is not None or sinks is not None:
        return False, "unsupported feature"
    if not _descales_ok(q_descale, k_descale, v_descale, q.device):
        return False, "descales"
    if cu_seqlens_q.dim() != 1 or seqused_k.dim() != 1:
        return False, "index rank"
    if not (cu_seqlens_q.is_contiguous() and seqused_k.is_contiguous()):
        return False, "index layout"
    if block_table.shape[0] < num_seqs or seqused_k.shape[0] != num_seqs:
        return False, "num_seqs"
    if cu_seqlens_q.shape[0] != num_seqs + 1:
        return False, "cu_seqlens_q length"
    # Pure decode stays with the decode kernels; only mixed batches reach here.
    if max_seqlen_q == 1:
        return False, "decode"
    # Length-1 rows are correct (blk_rows clamp zero-fills, q-blocks past a row's
    # end exit) and split over KV on long contexts, so they are served by default;
    # AITER_FLYDSL_FP8_EXTEND_DECODE_ROWS=0 declines them.
    # The env is read per call (tests patch it), but only when the heuristic fails.
    if (
        not (num_seqs == 1 or q.shape[0] > (num_seqs - 1) * max_seqlen_q + 1)
        and os.environ.get("AITER_FLYDSL_FP8_EXTEND_DECODE_ROWS", "1") == "0"
    ):
        return False, "possible length-1 rows"
    return True, ""


# The gate reads tensor metadata only (shapes, strides, dtypes, devices; never a
# value), so its (ok, reason) is a pure function of the key built in
# _fp8_extend_gate. It runs on every call and small shapes are host-bound.
_FP8_EXTEND_GATE_MEMO: dict = {}
_FP8_EXTEND_GATE_MEMO_MAX = 1024


def _fp8_extend_gate(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    max_seqlen_q,
    seqused_k,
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
    softmax_scale,
    max_seqlen_k=0,
):
    """``_fp8_extend_supported`` memoised on every input it reads. A call whose key
    cannot be built (None table, non-int scalars, unhashable window) runs the gate
    unmemoised, which is always correct."""
    args = (
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        max_seqlen_q,
        seqused_k,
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
        softmax_scale,
        max_seqlen_k,
    )
    # An int hashes by value; a tensor-like scalar would hash by identity and could
    # serve a stale decision after it changes, so only exact ints are keyed.
    if (
        block_table is None
        or type(max_seqlen_q) is not int
        or type(max_seqlen_k) is not int
        or type(num_seqs) is not int
        or type(block_size) is not int
        or type(num_kv_heads) is not int
    ):
        return _fp8_extend_supported(*args)
    try:
        key = (
            # The router's memoised runtime arch (tests patch it), so a device that
            # changes arch is not served another's decision.
            _device_of(q)[0],
            bool(causal),
            bool(shuffled_kv_cache),
            bool(skip_reduce),
            # window as the gate consumes it (None when unsupported); max_seqlen_*,
            # num_seqs, block_size, num_kv_heads by value.
            _fp8_extend_window(window_size),
            max_seqlen_q,
            max_seqlen_k,
            num_seqs,
            block_size,
            num_kv_heads,
            # softmax_scale and the feature arguments enter the gate only as these
            # predicates.
            softmax_scale is not None and bool(_is_valid_softmax_scale(softmax_scale)),
            bool(softcap == 0)
            and alibi_slopes is None
            and qq_bias is None
            and q_scales is None
            and output_scale is None
            and sinks is None,
            # The per-tensor descales: dtype float32 and one element each.
            q_descale is not None
            and q_descale.dtype == torch.float32
            and q_descale.numel() == 1
            and k_descale is not None
            and k_descale.dtype == torch.float32
            and k_descale.numel() == 1
            and v_descale is not None
            and v_descale.dtype == torch.float32
            and v_descale.numel() == 1,
            # Descale devices: the gate declines one off q.device.
            tuple(
                d.device if d is not None else None
                for d in (q_descale, k_descale, v_descale)
            ),
            # The gate's length-1-row decline: the heuristic (q.shape and the ints
            # above are keyed) and the env, read per call because the tests patch it
            # and, as in the gate, only when the heuristic fails.
            not (num_seqs == 1 or q.shape[0] > (num_seqs - 1) * max_seqlen_q + 1)
            and os.environ.get("AITER_FLYDSL_FP8_EXTEND_DECODE_ROWS", "1") == "0",
            # Every tensor the gate inspects, by shape, strides (is_contiguous
            # follows from both), dtype and device.
            q.shape,
            q.stride(),
            q.dtype,
            q.device,
            k.shape,
            k.stride(),
            k.dtype,
            k.device,
            v.shape,
            v.stride(),
            v.dtype,
            v.device,
            out.shape,
            out.stride(),
            out.dtype,
            out.device,
            cu_seqlens_q.shape,
            cu_seqlens_q.stride(),
            cu_seqlens_q.dtype,
            cu_seqlens_q.device,
            seqused_k.shape,
            seqused_k.stride(),
            seqused_k.dtype,
            seqused_k.device,
            block_table.shape,
            block_table.stride(),
            block_table.dtype,
            block_table.device,
        )
        hit = _FP8_EXTEND_GATE_MEMO.get(key)
    except (TypeError, ValueError, AttributeError, RuntimeError):
        return _fp8_extend_supported(*args)
    if hit is None:
        hit = _fp8_extend_supported(*args)
        if len(_FP8_EXTEND_GATE_MEMO) >= _FP8_EXTEND_GATE_MEMO_MAX:
            _FP8_EXTEND_GATE_MEMO.clear()
        _FP8_EXTEND_GATE_MEMO[key] = hit
    return hit


def flydsl_fp8_extend(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    softmax_scale,
    window_size,
    block_table,
    q_descale,
    k_descale,
    v_descale,
    num_seqs,
    max_seqlen_k=0,
):
    """Run the FlyDSL fp8_extend kernel; returns ``out`` (written in place).

    Calls the launcher directly rather than through a checking wrapper: the gate
    already checked everything extend asserts (dtypes, strides, int32 metadata,
    one-element f32 descales), and its casts are no-ops here, so they only cost
    host time on a launch-bound path."""
    # Compilation, the workspace cache and capture checks read the ambient device,
    # so a Q on a non-current GPU needs its own context for the whole call.
    with torch.cuda.device(q.device):
        _fp8_extend_gfx950.fp8_extend_attention(
            q,
            k,
            v,
            out,
            cu_seqlens_q,
            seqused_k,
            block_table if block_table.shape[0] == num_seqs else block_table[:num_seqs],
            q_descale,
            k_descale,
            v_descale,
            float(softmax_scale),
            window=_fp8_extend_window(window_size),
            bias=P_MAX_LOG2,
            # Opt-in exp-free softmax, for measurement; default keeps the exp path
            # (arXiv:2611.09225). Read per call: the AOT replay and the tests switch it within one process.
            exp_free=os.environ.get("AITER_FLYDSL_FP8_EXTEND_EXP_FREE", "0") == "1",
            # Enables split-KV of length-1 rows.
            max_seqlen_k=int(max_seqlen_k),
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

    # _supported requires head dim _HEAD_DIM (_geometry_ok), so a rank-3 q of any
    # other head dim skips it and its stride analysis, straight to fp8_extend.
    fp8_extend_only = q.dim() == 3 and q.shape[-1] != _HEAD_DIM
    kv_strides = (
        None
        if shuffled_kv_cache or fp8_extend_only
        else _linear_kv_strides(k, v, num_kv_heads, q.shape[-1])
    )
    # vLLM may pad the table with extra rows; launchers take exactly num_seqs rows.
    # A short table is declined by _supported, so slice only after it passes.
    if fp8_extend_only or not _supported(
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
    ):
        # Only D64 or windowed calls try fp8_extend; a D128 full-window decline
        # stays a decline (Triton/Gluon serves it).
        if q.dim() != 3 or (q.shape[-1] != 64 and window_size == (-1, -1)):
            return None
        ok, _ = _fp8_extend_gate(
            q,
            k,
            v,
            out,
            cu_seqlens_q,
            max_seqlen_q,
            seqused_k,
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
            softmax_scale,
            max_seqlen_k,
        )
        if not ok:
            return None
        # Run-only serves prebuilt artifacts only: decline a key AOT did not build.
        if _flydsl_runtime.run_only and not _fp8_extend_aot_built(
            q, k, softmax_scale, window_size, num_seqs
        ):
            return None
        return flydsl_fp8_extend(
            q,
            k,
            v,
            out,
            cu_seqlens_q,
            seqused_k,
            softmax_scale,
            window_size,
            block_table,
            q_descale,
            k_descale,
            v_descale,
            num_seqs,
            max_seqlen_k,
        )
    if block_table.shape[0] != num_seqs:
        block_table = block_table[:num_seqs]
    page_size = _PAGE_SIZE if shuffled_kv_cache else k.shape[1]
    num_query_heads = q.shape[1]
    group = num_query_heads // num_kv_heads
    packed_bn64 = group in _PACKED_BN64_GROUPS

    # FlyDSL exposes no stable runtime-options API, so read the parsed run_only
    # option directly (not os.environ, whose OptBool parse differs). A run-only
    # deployment serves AOT artifacts only, so it declines what _aot_built says
    # has none; pa_decode has none either.
    run_only = _flydsl_runtime.run_only
    if run_only and not _aot_built(
        num_kv_heads, group, page_size, kv_strides, causal, max_seqlen_q == 1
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

    # One query-length-1 row caps M at (B-1)*S+1, so a larger M has no decode rows.
    # Possibly mixed: BN64 pads decode rows to full tiles, slower than the fallback.
    # Non-causal has no fallback, so it stays on FlyDSL.
    if (
        causal
        and max_seqlen_q != 1
        and not (num_seqs == 1 or q.shape[0] > (num_seqs - 1) * max_seqlen_q + 1)
    ):
        return None

    out_dtype_str = "f16" if out.dtype == torch.float16 else "bf16"
    target_num_prgms = _num_cu(q.device)
    block_m = _fp8_auto_block_m(
        num_seqs,
        num_query_heads,
        int(max_seqlen_q),
        int(max_seqlen_k),
        target_num_prgms,
    )
    # Packed BN64 (paged, single-pass, D128; pipeline.py allows groups 1/4/8/16,
    # only the packing groups 4/8/16 are routed) folds the GQA group into the
    # 128-row M tile: one workgroup per KV head and 128 // group query tokens.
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
            # A batch filling q at max_seqlen_q per sequence is uniform: rank-major order
            # is longest-first across it. Host ints only; the kernel re-checks, so a
            # ragged replay of a captured graph stays correct.
            "interleaved": bool(causal) and q.shape[0] == int(max_seqlen_q) * num_seqs,
        }
        bn64_args = {"total_q": int(q.shape[0])}
        if out_dtype_str == "bf16" and max_seqlen_q > 1:
            # Real q-blocks only: the grid's spare slots (one per sequence) exit at once.
            num_wgs = _packed_q_block_wgs(num_kv_heads, group, int(q.shape[0]))
            # Resident WGs per CU: 3 (waves_per_eu in the builder).
            slots = 3 * target_num_prgms
            splits = _packed_kv_splits(num_wgs, int(max_seqlen_k), slots)
            # Split-KV binds the workspace and the combine grid to this call's
            # max_seqlen_q, but a replay may redistribute the same total rows over
            # other lengths and leave rows unwritten. A capture keeps the single-pass
            # body, which reads the lengths on the device.
            if splits > 1:
                with torch.cuda.device(q.device):
                    if torch.cuda.is_current_stream_capturing():
                        splits = 1
            # The workspace is sized by num_seqs * max_seqlen_q, not the token count,
            # so one long sequence among short ones can ask for gigabytes (and pass
            # the 32-bit buffer offsets). Past the fp8 cap the call stays single-pass,
            # decided before the run-only check so both modes pick the same key.
            if splits > 1:
                ws_elems = dualwave_splitk_workspace_elems(
                    num_seqs, num_query_heads, int(max_seqlen_q), splits, _HEAD_DIM
                )
                if ws_elems * 4 > _FP8_AUTOSPLIT_MAX_WS_BYTES:
                    splits = 1
            # Run-only serves AOT keys only: a split count without one falls back
            # to the single-pass key, which the gate above has already cleared.
            if (
                splits > 1
                and run_only
                and not _split_aot_built(
                    num_kv_heads,
                    group,
                    page_size,
                    kv_strides,
                    bool(causal),
                    splits,
                    _fp8_rescale_threshold(max_seqlen_k),
                )
            ):
                splits = 1
            if splits > 1:
                bn64_key["num_kv_splits"] = splits
                bn64_args["workspace"] = torch.empty(
                    ws_elems,
                    dtype=torch.float32,
                    device=q.device,
                )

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
            num_kv_heads * _HEAD_DIM if kv_strides is None else kv_strides[1],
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
