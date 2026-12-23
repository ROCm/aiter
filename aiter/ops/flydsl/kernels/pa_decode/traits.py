# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors

"""Compile-time specialization and storage layout for paged-attention decode."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import flydsl.expr as fx
import torch
from flydsl.runtime.device import get_rocm_arch

from aiter.jit.utils.chip_info import get_cdna4_num_xcds
from aiter.utility import dtypes

from ..tensor_shim import fx_to_torch_dtype, torch_to_fx_dtype

MFMA_MNK = 16  # M=N=16; query rows are padded to M-tiles.
# One i64 operand pack/lane covers K32, including in K128 layouts.
FP8_PACK_K = 32
BF16_PACK_K = 16
BF16_KV_SUPPORTED_ARCHS = ("gfx942", "gfx950")
WAVE = 64
# Accumulator elements/lane are independent of MFMA K.
MFMA_ACC_ELEMS = MFMA_MNK * MFMA_MNK // WAVE
LOG2E = 1.4426950408889634
KV_COMPUTE_BLOCK = 256
MXFP4_V_BF16_CHUNK_BYTES = 16 * 16 * 16
# Keeps the f32 O accumulator from overflowing; the epilogue undoes it.
MXFP4_P_EXP_SHIFT = 20
BF16_LDS_LIMIT_BYTES = 64 * 1024
# gfx950 streamed BF16 tiles past that limit keep Q in LDS (BF16_STREAM_Q_LDS)
# for at most two M-tiles: their O, P and score registers then fit without
# spilling.
BF16_Q_LDS_MAX_ROWS = 2 * MFMA_MNK
MXFP4_LDS_LIMIT_BYTES = 160 * 1024
PAGE_ID_STAGE_LIMIT = 4096  # i32 page ids, 16 KiB of LDS.
LDS_BYTES_PER_CU = 160 * 1024  # gfx950; NHD runs only there.
# K/V streaming on gfx942 and gfx950 (PaDecodeTraits.STREAM_KV): lane K-row
# bytes from which a single (gfx950: 512) or two M-tiles stream on busy grids
# and from which every tile streams, head groups per K load piece, K pieces and
# V head chunks in flight.
STREAM_KV_ROW_BYTES = 384
STREAM_KV_TWO_MTILE_ROW_BYTES = 256
STREAM_KV_MTILES_ROW_BYTES = 1024
STREAM_K_GROUPS = 4
STREAM_K_DEPTH = 2
STREAM_V_DEPTH = 4
# gfx950 tiles of three or more M-tiles issue the next tile's page ids ahead of
# V (PaDecodeTraits.PAGES_EARLY) from this host bound on a task's KV tiles
# (max_tiles_per_task). With a bound of 8 or less (large-batch short varlen)
# FP8 per-tensor rows ran up to 5% slower; from 9, 0.99-1.38x (most 1.02x+).
PAGES_EARLY_MIN_TILES = 9
# BF16_STREAM_Q_LDS tiles load K in two-group pieces and V two head chunks
# deep: four-group pieces or deeper V spill their two D1024 M-tiles.
STREAM_Q_LDS_K_GROUPS = 2
STREAM_Q_LDS_V_DEPTH = 2
D256_PIPE_MAX_ROWS = 2 * MFMA_MNK
_NHD_V_BUF_BYTES = 4 * 64 * 256
# KV cache formats as FlyDSL element types of the cache tensors' torch dtypes.
# MXFP4 is E2M1 pairs with one E8M0 scale per 32 values; raw uint8 views of its
# bytes are MXFP4 too.
FP8_KV_DTYPES = (fx.Float8E4M3FN, fx.Float8E4M3FNUZ)
MXFP4_KV_DTYPE = fx.Float4E2M1FNx2
# NVFP4 K/V (gfx1250, see ``nvfp4_kv``): the same packed e2m1 bytes with one E4M3
# scale per 16 values. Per (page, kv head) the caches are token-major:
# [128, D // 2] payload bytes and [128, D // 16] scale bytes. The
# wave pipeline keeps NVFP4_RING pages in flight per wave, NVFP4_SLOT_BYTES each
# (K and V payload [32, 64], K and V scales [32, 8] padded to 256 B). Rings of
# 2/3/4 pages measured 75.3/74.9/74.3 us at 512 rows; 4 costs 18 KB more LDS
# and over 256 VGPRs.
NVFP4_RING = 3
NVFP4_SLOT_BYTES = 4608
PA_KV_DTYPES = (*FP8_KV_DTYPES, fx.BFloat16, MXFP4_KV_DTYPE)
PA_QUERY_DTYPES = (fx.Float16, fx.BFloat16, fx.Float8E4M3FN)


def _pa_fx_dtype(role, dtype, supported):
    if not isinstance(dtype, torch.dtype):
        raise TypeError(f"PA {role} dtype must be a torch.dtype, got {dtype!r}")
    try:
        fx_dtype = torch_to_fx_dtype(dtype)
    except ValueError:
        fx_dtype = None
    if fx_dtype not in supported:
        raise ValueError(f"Unsupported PA {role} dtype {dtype}")
    return fx_dtype


def pa_fx_dtypes(kv_dtype, query_dtype):
    """FlyDSL element types of the KV cache's and the query's torch dtypes.

    ``torch.uint8`` KV is MXFP4: ``dtypes.fp4x2`` is uint8 on torch builds
    without ``float4_e2m1fn_x2``. A value that is not a torch dtype, such as the
    former ``"fp8"`` strings, raises TypeError; an unsupported dtype ValueError.
    """
    if kv_dtype == torch.uint8:
        kv_fx = MXFP4_KV_DTYPE
    else:
        kv_fx = _pa_fx_dtype("KV", kv_dtype, PA_KV_DTYPES)
    return kv_fx, _pa_fx_dtype("query", query_dtype, PA_QUERY_DTYPES)


def nvfp4_kv(kv_dtype, kv_scale_dtype):
    """Whether K/V of ``kv_dtype`` with block scales of ``kv_scale_dtype`` are NVFP4.

    NVFP4 and MXFP4 store the same packed e2m1 bytes (``dtypes.fp4x2``, or uint8);
    NVFP4 scales each 16 values by an E4M3, MXFP4 each 32 by an E8M0, so the scale
    dtype tells them apart.
    """
    return (
        kv_dtype in (torch.uint8, dtypes.fp4x2)
        and kv_scale_dtype == torch.float8_e4m3fn
    )


def d256_pipe(
    arch,
    kv_dtype,
    head_dim,
    block_size,
    query_length,
    query_group_size,
) -> bool:
    """gfx950 FP8 head 256, page 16/64, <= two M-tiles.

    Uniform query length; rows = query_length * query_group_size fit two
    16-row M-tiles that share one K/V stream. Packed caches support both V
    layouts, per-tensor/per-token scales and sliding windows.
    """
    return (
        "gfx95" in arch
        and kv_dtype in FP8_KV_DTYPES
        and head_dim == 256
        and block_size in (16, 64)
        and query_length * query_group_size <= D256_PIPE_MAX_ROWS
    )


def d256_page64_pipe(
    arch, kv_dtype, head_dim, block_size, query_length, query_group_size
) -> bool:
    """The page-64 shapes of ``d256_pipe``, the only ones NHD supports."""
    return block_size == 64 and d256_pipe(
        arch, kv_dtype, head_dim, block_size, query_length, query_group_size
    )


def nhd_max_query_length(arch, kv_dtype, head_dim, block_size, query_group_size) -> int:
    """Longest uniform query the NHD layout runs, or 0 for unsupported shapes."""
    if query_group_size < 1 or not d256_page64_pipe(
        arch, kv_dtype, head_dim, block_size, 1, query_group_size
    ):
        return 0
    return D256_PIPE_MAX_ROWS // query_group_size


def require_nhd_pipe(
    arch, kv_dtype, head_dim, block_size, query_length, query_group_size
) -> None:
    """Raise ``NotImplementedError`` unless the NHD layout can run this shape."""
    if query_length > nhd_max_query_length(
        arch, kv_dtype, head_dim, block_size, query_group_size
    ):
        raise NotImplementedError(
            "NHD pa_decode requires gfx950, FP8 KV, head 256, page 64, "
            "and a uniform query_length * query_group_size "
            f"of at most {D256_PIPE_MAX_ROWS} rows"
        )


def max_tiles_per_task(num_seqs, work_capacity, num_partitions, max_context_length):
    """Host bound on the KV tiles one dense planned task owns.

    A sequence's task count is at least min(tiles, num_partitions) and the plan
    spends work_capacity - num_seqs extra tasks in proportion to tiles.
    """
    max_tiles = -(-max_context_length // KV_COMPUTE_BLOCK)
    extra = work_capacity - num_seqs
    by_budget = -(-num_seqs * max_tiles // extra) if extra > 0 else max_tiles
    return min(max_tiles, max(-(-max_tiles // num_partitions), by_budget))


def gfx950_trims_grid(
    grid_slots,
    work_capacity,
    num_kv_heads,
    query_splits,
    split_major,
    sliding_window=0,
) -> bool:
    """Whether a gfx950 tile launch keeps only ``grid_slots`` of the plan slots.

    ``grid_slots`` is the host's bound on the slots a call's tasks can fill.
    A trimmed grid launches slot-major, so a task's query splits and KV heads
    keep the XCD of its slot, and no head or split queues behind empty slots.
    A grid of one KV head and one split keeps every slot: its empty slots
    dispatch last and cost nothing. Split-major grids of more than two KV
    heads, and windowed split-major grids of two, keep every slot too: their
    heads and splits already dispatch first, and slot-major over a few slots
    packs them onto a few XCDs (windowed single-sequence decode with 8 KV
    heads ran 3-8% slower trimmed: one query split with warm KV, two with
    cold KV; windowed single-sequence MTP with 2 KV heads 4-9% slower with
    cold KV). Windowed query splits of one KV head gain trimmed (1.01-1.13x
    with cold KV).
    """
    return (
        grid_slots < work_capacity
        and num_kv_heads * query_splits > 1
        and (
            not split_major
            or num_kv_heads == 1
            or (num_kv_heads == 2 and sliding_window == 0)
        )
    )


def _nhd_single_cta_bytes(
    stage_pages: int, m_tiles: int, per_token: bool, single_tile_plan: bool
) -> int:
    """LDS bytes for one NHD CTA with a single V buffer.

    Per M-tile: one P slot (16 rows of 256 FP8 plus 16 B padding), 16 Q scales,
    and the cross-wave max and sum slots; then the four V page ids. Per-token
    rows drop the bank-pad column and add K/V scales for every tile token plus
    one V-scale-max slot. Then the staged page ids and the V buffer.
    Single-tile plans keep one set of K/V scales; other plans keep two.
    ``PaDecodeTraits.create`` checks this against the real layout.
    """
    p_slot = MFMA_MNK * (KV_COMPUTE_BLOCK + 16)
    q_scales = MFMA_MNK * 4
    nwarp_pad = 4 if per_token else 5
    max_and_sum = 2 * MFMA_MNK * nwarp_pad * 4
    # Single-tile plans have no next-tile prefetch to protect with a second buffer.
    scale_buffers = 1 if single_tile_plan else 2
    scales = (
        scale_buffers * 2 * KV_COMPUTE_BLOCK * 4 + nwarp_pad * 4 if per_token else 0
    )
    base = m_tiles * (p_slot + q_scales + max_and_sum) + 16 + scales
    base += stage_pages * 4
    return ((base + 15) & ~15) + _NHD_V_BUF_BYTES


def stage_page_capacity(
    num_seqs,
    work_capacity,
    num_partitions,
    max_context_length,
    block_size,
    sliding_window=0,
    query_length=1,
) -> int:
    """Page ids to stage per task, or 0 to keep table reads in the tile loop."""
    if sliding_window > 0:
        # Planning apportions the visible MTP window union, rather than the
        # whole context. Its unaligned tile bound also bounds staged ids.
        window_tiles = (
            sliding_window + query_length - 2 + KV_COMPUTE_BLOCK - 1
        ) // KV_COMPUTE_BLOCK + 1
        max_context_length = min(max_context_length, window_tiles * KV_COMPUTE_BLOCK)
    tiles = max_tiles_per_task(
        num_seqs, work_capacity, num_partitions, max_context_length
    )
    pages = tiles * (KV_COMPUTE_BLOCK // block_size)
    if pages > PAGE_ID_STAGE_LIMIT:
        return 0
    return max(256, 1 << max(pages - 1, 0).bit_length())


def _bf16_lds_bytes(head_dim, query_rows, block_size):
    """Match the untuned BF16 Q/P alias and cross-wave scratch layout."""
    m_tiles = (query_rows + MFMA_MNK - 1) // MFMA_MNK
    qp_bytes = max(m_tiles * MFMA_MNK * head_dim * 2, MFMA_MNK * (512 + 16))
    max_sum_bytes = (m_tiles + 1) * MFMA_MNK * 5 * 4
    pages_per_chunk = (64 + block_size - 1) // block_size
    return qp_bytes + max_sum_bytes + 4 * pages_per_chunk * 4


def resolve_causal(causal, query_length, kv_dtype):
    """Validate the mask for this KV dtype and normalize single-query decode."""
    if not isinstance(causal, bool):
        raise TypeError("causal must be a bool")
    if not causal and query_length > 1 and kv_dtype in (torch.uint8, dtypes.fp4x2):
        raise NotImplementedError("FP4 KV requires causal masking for query_length > 1")
    return causal and query_length > 1


def _bf16_q_lds_bytes(head_dim, query_rows, block_size):
    """Match the BF16_STREAM_Q_LDS layout: padded Q rows that stay, and a
    private P, row-max and Lsum slot per M-tile."""
    m_tiles = (query_rows + MFMA_MNK - 1) // MFMA_MNK
    q_bytes = m_tiles * MFMA_MNK * (head_dim * 2 + 16)
    p_bytes = m_tiles * MFMA_MNK * (KV_COMPUTE_BLOCK * 2 + 16)
    max_sum_bytes = 2 * m_tiles * MFMA_MNK * 5 * 4
    pages_per_chunk = (64 + block_size - 1) // block_size
    return q_bytes + p_bytes + max_sum_bytes + 4 * pages_per_chunk * 4


class PaDecodeCacheKey(NamedTuple):
    """Tile specialization key. ``select`` builds it by keyword and ``create``
    reads it by name, so a field one change adds and another misses fails
    loudly instead of shifting the rest. Tests read the last two by position."""

    head_dim: int
    query_group_size: int
    block_size: int
    num_partitions: int
    softmax_scale: float | None
    query_dtype: object
    per_token_kv: bool
    query_length: int
    trans_v: bool
    wide_kv_addressing: bool
    BUFFER_KV: bool
    prefetch_v: bool
    PER_TOKEN_M1: bool
    query_splits: int
    single_tile_plan: bool
    sliding_window: int
    causal: bool
    kv_dtype: object
    mask_unowned_kv: bool
    direct_output: bool
    sparse_grid: bool
    busy_grid: bool
    two_per_cu: bool
    stream_busy: bool
    split_major: bool
    xcd_query_remap: int
    pages_early: bool
    one_tile_tasks: bool
    nhd_layout: bool
    NHD_V_BUFS: int
    D256_PIPE: bool
    stage_pages: int


@dataclass(frozen=True)
class PaDecodeSchedule:
    """Select the cache key without constructing the full kernel layout."""

    cache_key: tuple[object, ...]
    is_gfx950: bool
    is_gfx942: bool
    PER_TOKEN_M1: bool

    @classmethod
    def select(
        cls,
        *,
        head_dim: int,
        query_group_size: int,
        block_size: int,
        num_seqs: int,
        num_kv_heads: int,
        num_compute_units: int,
        work_capacity: int,
        num_partitions: int = 1,
        softmax_scale: float | None = None,
        query_dtype: torch.dtype = torch.float16,
        kv_dtype: torch.dtype,
        per_token_kv: bool = False,
        query_length: int = 1,
        trans_v: bool = True,
        wide_kv_addressing: bool = False,
        kv_buffer_u32: bool = False,
        query_splits: int | None = None,
        max_context_length: int | None = None,
        sliding_window: int = 0,
        trans_k: bool = True,
        mask_unowned_kv: bool = True,
        causal: bool = True,
        direct_output: bool = False,
        grid_slots: int | None = None,
        bound_below_table_width: bool = True,
    ) -> PaDecodeSchedule:
        """Choose the existing policy from host-known grid and query bounds.

        ``kv_dtype`` and ``query_dtype`` are torch dtypes, as in
        ``compile_pa_decode_tile``; this is their one conversion to FlyDSL types.
        ``grid_slots`` (gfx950) is the plan slots a bounded call may launch; see
        ``gfx950_trims_grid``. It changes only the launch order.
        ``bound_below_table_width`` (gfx950) says the caller passed a
        ``max_context_length`` below the block table's width. When it is
        False, ``max_context_length`` is the table's width: the caller passed
        no bound, or one that reaches the width. That includes an exact-width
        table bounded by its longest row, which the host cannot tell from a
        padded table whose live rows may all be short, so rules that need
        short tasks to stay short do not apply (per-tensor FP8
        ``pages_early``).
        """
        if isinstance(work_capacity, bool) or not isinstance(work_capacity, int):
            raise TypeError("work_capacity must be a positive int")
        if work_capacity < 1:
            raise ValueError("work_capacity must be positive")
        if not trans_k and trans_v:
            raise NotImplementedError(
                "Non-transposed key cache requires a non-transposed value cache"
            )
        nhd_layout = not trans_k
        causal = resolve_causal(causal, query_length, kv_dtype)
        arch = str(get_rocm_arch()).split(":", 1)[0]
        is_gfx950 = "gfx95" in arch
        is_gfx942 = arch == "gfx942"
        kv_dtype, query_dtype = pa_fx_dtypes(kv_dtype, query_dtype)
        if direct_output and not (
            kv_dtype == MXFP4_KV_DTYPE
            or ((is_gfx950 or is_gfx942) and num_partitions == 1)
        ):
            raise NotImplementedError(
                "direct_output requires gfx1250, MXFP4 or a one-partition "
                "gfx942/gfx950 plan"
            )
        # The MMAs read FP8 as the arch's format: FNUZ on gfx94x, OCP elsewhere
        # (gfx950, and gfx1250, whose schedule the tests still query).
        arch_fp8 = fx.Float8E4M3FNUZ if "gfx94" in arch else fx.Float8E4M3FN
        if kv_dtype in FP8_KV_DTYPES and kv_dtype != arch_fp8:
            raise ValueError(
                f"FP8 KV on {arch} must be {fx_to_torch_dtype(arch_fp8)}, "
                f"got {fx_to_torch_dtype(kv_dtype)}"
            )
        if kv_dtype == MXFP4_KV_DTYPE:
            if arch != "gfx950":
                # gfx1250 MXFP4 tiles come from gfx1250_tile_traits instead.
                raise ValueError(
                    "the gfx942/gfx950 PA decode schedule takes MXFP4 KV only "
                    f"on gfx950 (gfx1250 selects gfx1250_tile_traits); got {arch}"
                )
            if query_dtype not in (fx.BFloat16, fx.Float8E4M3FN):
                raise ValueError("MXFP4 KV requires a BF16 or FP8 query")
            # MXFP4 KV is per-token KV: each cache row carries its own e8m0
            # scales, so every MXFP4 schedule is a per-token one.
            per_token_kv = True
        elif kv_dtype == fx.BFloat16:
            if arch not in BF16_KV_SUPPORTED_ARCHS:
                raise ValueError(
                    f"BF16 PA decode requires gfx942 or gfx950; got {arch}"
                )
            if query_dtype != fx.BFloat16:
                raise ValueError("BF16 KV requires a BF16 query")
            if per_token_kv:
                raise ValueError("BF16 KV does not use quantization scales")
            if not trans_v:
                raise ValueError("BF16 KV requires a vectorized-5D value cache")
        elif query_dtype == fx.Float8E4M3FN:
            raise ValueError("An FP8 query needs MXFP4 KV")
        TUNED_SHAPE = (
            kv_dtype in FP8_KV_DTYPES
            and is_gfx950
            and head_dim == 128
            and block_size in (16, 128)
        )
        TUNED_PER_TOKEN = TUNED_SHAPE and query_dtype == fx.BFloat16 and per_token_kv
        # Scalar KV scheduling also supports FP16 queries and multiple query rows.
        TUNED_SCALAR = TUNED_SHAPE and trans_v and not per_token_kv

        partition_workgroups = num_seqs * num_kv_heads * num_partitions
        assert query_length >= 1, f"query_length must be >= 1, got {query_length}"
        split_workgroups = work_capacity * num_kv_heads
        # KV tiles of the sequences before capacity bounds them; None when the
        # context bound is unknown.
        tile_demand = None
        single_tile_plan = False
        if sliding_window == 0 and max_context_length is not None:
            context_tiles = (
                max_context_length + KV_COMPUTE_BLOCK - 1
            ) // KV_COMPUTE_BLOCK
            tile_demand = num_seqs * num_kv_heads * context_tiles
            split_workgroups = min(split_workgroups, tile_demand)
        if sliding_window > 0:
            # Bound the unaligned MTP window union, excluding padding CTAs.
            window_tiles = (
                sliding_window + query_length - 2 + KV_COMPUTE_BLOCK - 1
            ) // KV_COMPUTE_BLOCK + 1
            tile_demand = num_seqs * num_kv_heads * window_tiles
            split_workgroups = min(split_workgroups, tile_demand)
            # For n nonempty sequences, T <= n * window_tiles and the budget
            # leaves >= n * (window_tiles - 1) extras. Prefix apportionment
            # therefore gives each visible tile its own task, even after refresh.
            single_tile_plan = (
                num_partitions >= window_tiles
                and work_capacity >= num_seqs * window_tiles
            )

        def bf16_q_lds(splits):
            """gfx950 streamed BF16 rows past the 64 KiB Q/P limit keep Q in
            LDS (BF16_STREAM_Q_LDS) for up to two M-tiles."""
            rows = (query_length // splits) * query_group_size
            return (
                is_gfx950
                and kv_dtype == fx.BFloat16
                and head_dim * 2 >= STREAM_KV_MTILES_ROW_BYTES
                and rows <= BF16_Q_LDS_MAX_ROWS
                and _bf16_q_lds_bytes(head_dim, rows, block_size) <= LDS_BYTES_PER_CU
            )

        # A gfx950 BF16 head-128 CTA of eight M-tiles (e.g. MTP8 G16) fills
        # the 512-entry VGPR+AGPR pool and spills 11-23 VGPRs to scratch (whose
        # reloads wait behind the K/V loads on vmcnt); four fit (page 64: 356
        # VGPRs; page 128 runs the fused MTP tile, 240). Page-16 rows lost
        # split (0.90x at batch 64 x 8K).
        bf16_d128_split = (
            is_gfx950
            and kv_dtype == fx.BFloat16
            and head_dim == 128
            and block_size >= 64
            and sliding_window == 0
            and query_length % 2 == 0
            and query_length * query_group_size == 8 * MFMA_MNK
        )
        if query_splits is None:
            # Single-tile page128 MTP4 tolerates more split-query CTAs per CU.
            split_weight = (
                1
                if single_tile_plan
                and query_length == 4
                and block_size == 128
                and trans_v
                else query_length
            )
            query_splits = 1
            if (
                TUNED_PER_TOKEN
                and (num_kv_heads == 1 or sliding_window == 0)
                and query_length in (2, 4)
                and query_group_size == 16
                and split_weight * split_workgroups <= 2 * num_compute_units
            ):
                query_splits = query_length
            elif (
                TUNED_PER_TOKEN
                and sliding_window == 0
                and query_length == 4
                and query_group_size == 8
                and block_size == 128
                and trans_v
                and 2 * split_workgroups <= num_compute_units
            ):
                query_splits = 2
            elif (
                ("gfx94" in arch or is_gfx950)
                and kv_dtype != MXFP4_KV_DTYPE
                and query_length * query_group_size > MFMA_MNK
                and (kv_dtype == fx.BFloat16 or head_dim <= 128)
                # gfx950 per-token FP8 keeps its fused MTP tiles (G16 q3/q4)
                # and its tuned two-M-tile splits above; wider per-token
                # tiles (MTP8 G8: four M-tiles in one CTA) split like FP8
                # per-tensor ones. gfx950 MTP plans hold capacity to one or
                # two slots per CU whatever the load, so its FP8 split also
                # bounds the tiles (eight per CU).
                and (
                    not is_gfx950
                    or kv_dtype == fx.BFloat16
                    or (
                        (
                            not per_token_kv
                            or (
                                query_length * query_group_size >= 4 * MFMA_MNK
                                and not (
                                    query_length in (3, 4) and query_group_size == 16
                                )
                            )
                        )
                        and tile_demand is not None
                        and tile_demand <= 8 * num_compute_units
                    )
                )
            ):
                # MTP tiles with idle CUs: per-CTA latency dominates,
                # so split the query positions over more CTAs (re-reading K/V
                # from L2). Split FP8 (to D128; D256 measured 0.93-1.05x) into
                # single-M-tile CTAs while about three fit per CU, else in two
                # while two fit; BF16 Q/P tiles twice the size split in two
                # only while one fits per CU. A sliding window bounds each
                # task to a few tiles, so windowed MTP splits on busier grids:
                # FP8 always into single M-tiles, BF16 while four fit per CU.
                if kv_dtype == fx.BFloat16:
                    if query_length % 2 == 0 and (
                        2 * split_workgroups
                        <= (
                            4 * num_compute_units
                            if sliding_window > 0
                            else (
                                2 * num_compute_units
                                if head_dim <= 64
                                # gfx950 D128 at 128 tasks ran 1.02-1.05x
                                # slower split with cold KV.
                                else (
                                    num_compute_units // 2
                                    if is_gfx950 and head_dim <= 128
                                    else num_compute_units
                                )
                            )
                        )
                        # Four D128 M-tiles hold 360 VGPRs; on busy gfx942
                        # grids two split-major CTAs of two M-tiles share K/V
                        # and fit two per CU (D192 and two-M-tile rows, and
                        # gfx950, measured slower).
                        or (
                            "gfx94" in arch
                            and head_dim == 128
                            and query_length * query_group_size >= 4 * MFMA_MNK
                            and split_workgroups > num_compute_units
                        )
                    ):
                        query_splits = 2
                elif (
                    query_length % 4 == 0
                    # gfx950 splits no finer than one full M-tile per CTA:
                    # G8 MTP4 in four (8-row CTAs) ran 1.10x slower.
                    and (
                        not is_gfx950
                        or query_length // 4 * query_group_size >= MFMA_MNK
                    )
                    and (
                        sliding_window > 0
                        or (
                            4 * split_workgroups <= 3 * num_compute_units
                            # gfx950 plain V: past one split CTA per CU, four
                            # splits ran 1.07-1.14x slower with cold KV (102-128
                            # tasks); two splits still gain there.
                            and (
                                not is_gfx950
                                or trans_v
                                or 4 * split_workgroups <= num_compute_units
                            )
                        )
                    )
                ):
                    query_splits = 4
                elif query_length % 2 == 0 and split_workgroups <= (
                    # gfx950 MTP rows too narrow for four full-M-tile splits
                    # (G6/G8 MTP4, G4/G6 MTP8) split in two only while each
                    # split CTA has a CU: at two per CU (FP8 per-tensor G8
                    # MTP4 D128, page 64/128, about 256 tasks) they ran 7-16%
                    # slower warm than unsplit tiles.
                    num_compute_units // 2
                    if is_gfx950
                    and query_length % 4 == 0
                    and query_length // 4 * query_group_size < MFMA_MNK
                    else num_compute_units
                ):
                    query_splits = 2
            # Split those rows in two on every grid; with the XCD remap below
            # both halves read K/V through one L2 (page 128 1.47-1.80x, page
            # 64 1.03-1.07x; busy grids included). Head-256 four-M-tile CTAs
            # stream K/V instead (STREAM_KV). D192 does not spill, D512
            # two-M-tile rows spill little: their split lost to the second K/V
            # read (0.53-0.94x).
            if bf16_d128_split and query_splits == 1:
                query_splits = 2
            if kv_dtype == fx.BFloat16:
                # Native BF16 doubles Q's LDS footprint. Select the smallest
                # split that fits, keeping the packed reducer rows unchanged.
                # gfx950 keeps two M-tiles of Q in LDS instead
                # (BF16_STREAM_Q_LDS) while the fewer split CTAs still cover
                # every CU, so each task streams its K/V half as often (D1024
                # MTP4: 1.35-1.60x). Idle grids keep the finer split's CTAs
                # (0.80-0.94x). The context bound may be a padded table's
                # width, so short live rows look busy: below eight sequences
                # (times KV heads) they ran 0.82-0.95x.
                q_lds_grid = tile_demand is not None and num_seqs * num_kv_heads >= 8
                while query_splits <= query_length and (
                    query_length % query_splits
                    or (
                        _bf16_lds_bytes(
                            head_dim,
                            (query_length // query_splits) * query_group_size,
                            block_size,
                        )
                        > BF16_LDS_LIMIT_BYTES
                        and not (
                            q_lds_grid
                            and split_workgroups * query_splits >= num_compute_units
                            and bf16_q_lds(query_splits)
                        )
                    )
                ):
                    query_splits += 1
                if query_splits > query_length:
                    raise ValueError(
                        "BF16 PA query group exceeds the 64 KiB LDS limit, "
                        f"even with one query position per CTA: head_dim={head_dim}, "
                        f"query_group_size={query_group_size}"
                    )
        if kv_dtype == fx.BFloat16:
            assert query_splits >= 1, "query_splits must be positive"
        else:
            assert query_splits in (1, 2, 4), "query_splits must be one of 1, 2, 4"
        assert query_length % query_splits == 0, "query_splits must divide query_length"
        if kv_dtype == fx.BFloat16:
            lds_bytes = _bf16_lds_bytes(
                head_dim, (query_length // query_splits) * query_group_size, block_size
            )
            if lds_bytes > BF16_LDS_LIMIT_BYTES and not bf16_q_lds(query_splits):
                raise ValueError(
                    f"BF16 PA query_splits={query_splits} requires {lds_bytes} LDS "
                    "bytes, exceeding the 64 KiB limit; increase query_splits"
                )
        QUERIES_PER_CTA = query_length // query_splits
        TOTAL_ROWS = query_length * query_group_size
        CTA_ROWS = QUERIES_PER_CTA * query_group_size
        M_TILES = (CTA_ROWS + MFMA_MNK - 1) // MFMA_MNK
        MTP4_FUSED = (
            TUNED_PER_TOKEN
            and query_length in (3, 4)
            and query_group_size == 16
            and M_TILES == 4
        )
        BUFFER_KV = (
            kv_buffer_u32 and MTP4_FUSED and wide_kv_addressing and block_size == 128
        )

        # K is consumed once per tile: a nontemporal load keeps those lines from
        # evicting V, which is still being merged in L2. V prefetch only stays
        # live if the page-id load is not on the same in-order vmcnt chain, so
        # the host-bounded page list is staged in LDS before the tile loop.
        D256_PIPE = d256_pipe(
            arch,
            kv_dtype,
            head_dim,
            block_size,
            query_length,
            query_group_size,
        )
        if nhd_layout:
            require_nhd_pipe(
                arch,
                kv_dtype,
                head_dim,
                block_size,
                query_length,
                query_group_size,
            )
        # Splitting would change the CTA's rows and re-read K/V per split.
        assert (
            not D256_PIPE or query_splits == 1
        ), "the head-256 page-16/64 pipe keeps all query rows in one CTA"
        stage_pages = 0
        if (D256_PIPE or kv_dtype == MXFP4_KV_DTYPE) and max_context_length is not None:
            stage_pages = stage_page_capacity(
                num_seqs,
                work_capacity,
                num_partitions,
                max_context_length,
                block_size,
                sliding_window,
                query_length,
            )
        # Two V buffers overlap the next tile's DMA with PV. One buffer is
        # faster only when the grid is wider than the CU count and two
        # single-buffered CTAs still fit in LDS and registers. Staged page ids
        # can use the room the second CTA needs; then two buffers win. Two
        # M-tiles exceed the 256 VGPRs a second CTA per SIMD allows.
        one_v_buf = (
            nhd_layout
            and split_workgroups > num_compute_units
            and M_TILES == 1
            and 2
            * _nhd_single_cta_bytes(
                stage_pages, M_TILES, per_token_kv, single_tile_plan
            )
            <= LDS_BYTES_PER_CU
        )
        NHD_V_BUFS = 2 if nhd_layout and not one_v_buf else 1

        if kv_dtype == MXFP4_KV_DTYPE:
            if not stage_pages:
                raise ValueError(
                    "MXFP4 PA reads page ids from LDS: pass max_context_length "
                    "and keep the pages of a task within PAGE_ID_STAGE_LIMIT"
                )
            if block_size != 128 or head_dim != 128 or M_TILES != 1:
                raise NotImplementedError(
                    "MXFP4 PA supports head_dim 128, block 128, one M-tile"
                )
        # More CTAs than CUs hold work, so occupancy outweighs a single CTA's
        # latency (STREAM_KV; gfx942 V prefetch and WAVES_PER_EU_2).
        busy_grid = split_workgroups * query_splits > num_compute_units
        # Two waves per SIMD only pay when two CTAs per CU have work.
        # Only gfx942 reads it (WAVES_PER_EU_2): elsewhere it would only key
        # identical kernels twice.
        two_per_cu = (
            "gfx94" in arch
            and busy_grid
            and split_workgroups * query_splits >= 2 * num_compute_units
        )
        # gfx942: a sliding window bounds every task to a few tiles, so
        # streaming them only pays from three CTAs per CU (BF16 MTP4 D128
        # windows on MI308X at 1.2-2.4 per CU ran 0.83-0.91x, from 3.6 per CU
        # 1.15-1.27x). Only D128 was measured: D192/D256 MTP4 G16 windows of
        # 512-1024 tokens ran 4-12% slower with the rule on MI300X, so they
        # stream on every busy grid as before.
        stream_busy = busy_grid and (
            sliding_window == 0
            or "gfx94" not in arch
            or head_dim != 128
            or split_workgroups * query_splits > 3 * num_compute_units
        )
        # gfx942 one-partition decode on sparse grids walks each task in two
        # tile groups per CTA (DUAL_GROUP, mirrored from create()).
        gfx942_dual_group = (
            "gfx94" in arch
            and (direct_output or num_partitions == 1)
            and split_workgroups * query_splits <= num_compute_units
            and query_length == 1
            and sliding_window == 0
            and head_dim == 128
            and not single_tile_plan
        )
        # Prefetch supported single-M query tiles independently of grid size.
        prefetch_v = (
            D256_PIPE
            or (
                TUNED_PER_TOKEN and QUERIES_PER_CTA == 1 and 8 <= query_group_size <= 16
            )
            or (TUNED_SCALAR and TOTAL_ROWS <= MFMA_MNK)
            # Past D256 the prefetched V gather fills the 512-entry VGPR+AGPR
            # pool (from D384 it spills to scratch); D320 gains nothing from it.
            or (
                is_gfx950
                and (kv_dtype == fx.BFloat16)
                and block_size == 16
                and QUERIES_PER_CTA == 1
                and TOTAL_ROWS <= MFMA_MNK
                and head_dim <= 256
            )
            # gfx942: issuing a single M-tile's V loads at the tile start hides
            # them behind QK and softmax (FP8 to D256, BF16 page16 D128). FP8
            # per-tensor page128 vectorized V only gains on busy grids, FP8
            # per-token D256 page64 only on small ones.
            or (
                "gfx94" in arch
                and M_TILES == 1
                and (
                    (
                        kv_dtype in FP8_KV_DTYPES
                        and head_dim <= 256
                        and (
                            busy_grid
                            or per_token_kv
                            or block_size != 128
                            or not trans_v
                        )
                        and not (
                            busy_grid
                            and per_token_kv
                            and head_dim > 128
                            and block_size == 64
                        )
                    )
                    # BF16 page16 dual-group decode ran 0.97x with it.
                    or (
                        kv_dtype == fx.BFloat16
                        and block_size == 16
                        and head_dim <= 128
                        and not gfx942_dual_group
                    )
                )
            )
        )
        # Keep the tuned page/scale layout selection separate from V prefetch.
        PER_TOKEN_M1 = (
            prefetch_v
            and per_token_kv
            and (
                query_splits > 1
                or block_size == 16
                or not trans_v
                or partition_workgroups <= num_compute_units
                or (single_tile_plan and split_workgroups <= 2 * num_compute_units)
            )
        )
        # Split CTAs launch split-major, so a task's splits dispatch together
        # instead of after every slot of the previous split. BF16 head-dim
        # splits forced by LDS only gain when tasks are long. Several KV heads
        # launch head-major on small grids, where the plan's empty slots
        # otherwise delay every head after the first. gfx950 gains only while
        # the tasks, counted before query splits, fill at most a quarter of the
        # CUs (on fuller grids slot-major order ran up to 1.25x faster), and
        # not for BF16 rows past D128 (0.91-0.93x on LDS-forced splits).
        split_major = (
            "gfx94" in arch
            or (
                is_gfx950
                and kv_dtype != MXFP4_KV_DTYPE
                and (kv_dtype in FP8_KV_DTYPES or head_dim <= 128)
                # Per-token FP8 (TUNED_PER_TOKEN) gains only while the plan has
                # empty slots to skip; on full plans split-major ran 1.01-1.10x
                # slower (UT mtp4-g16-page128-merge and -direct, cold KV).
                and (
                    not per_token_kv or split_workgroups < work_capacity * num_kv_heads
                )
                and split_workgroups <= num_compute_units // 4
            )
        ) and (
            (
                query_splits > 1
                and (
                    kv_dtype in FP8_KV_DTYPES
                    or head_dim <= 256
                    or (
                        max_context_length is not None
                        and max_tiles_per_task(
                            num_seqs, work_capacity, num_partitions, max_context_length
                        )
                        >= 4
                    )
                )
            )
            or (num_kv_heads > 1 and not busy_grid)
        )
        # A gfx950 grid trimmed to the slots its tasks fill has no empty slots
        # for split-major to skip; split-major would only spread a task's
        # splits and heads over the XCDs (MTP, 2 KV heads, batch 1 x 1K, cold
        # KV: split-major ran up to 5% slower).
        trimmed_grid = (
            is_gfx950
            and grid_slots is not None
            and gfx950_trims_grid(
                grid_slots,
                work_capacity,
                num_kv_heads,
                query_splits,
                split_major,
                sliding_window,
            )
        )
        if trimmed_grid:
            split_major = False
        # A gfx950 decode grid (one query position) of two KV heads that fits
        # the CUs starts every CTA at once, so no head queues behind empty
        # slots and split-major only changes where the CTAs land. Slot-major
        # ran 0.6-1.5% faster with warm KV and 2.4-2.6% with cold KV (NHD
        # head-256 page-64 two-head token rows); MTP grids keep split-major.
        if (
            is_gfx950
            and split_major
            and query_splits == 1
            and query_length == 1
            and num_kv_heads == 2
            and work_capacity * num_kv_heads <= num_compute_units
        ):
            split_major = False
        # gfx950 deals workgroups round-robin over its XCDs. On a busy
        # slot-major grid, split k of a task follows split 0 on the same XCD
        # one launch wave later, after that XCD's L2 has dropped the task's
        # K/V. The tile then renumbers its CTAs so that a task's splits sit
        # next to each other in one XCD's dispatch order and share its L2
        # (the XCD count, 0 for the launch order). Two-way splits of rows
        # below D512 gain only on page-128 grids without per-token scales,
        # either with empty plan slots (1.06-1.15x) or with 8-16 KV tiles per
        # task and vectorized V (1.04-1.14x). Shorter tasks ran 0.94-1.00x,
        # longer BF16 ones 0.99x, page 16 0.95-1.00x, plain-V FP8 0.98-0.99x
        # with cold KV, and per-token FP8 0.95-0.97x with cold KV (0.98x warm
        # with empty slots). The BF16 head-128 rows split to stop spilling
        # always remap (page-64 rows ran 0.96-1.00x split alone). A
        # trimmed grid already keeps a task's splits on the XCD of its slot:
        # below D512, three- and four-way splits ran 0.91-0.98x remapped there
        # (two-way 1.06-1.12x). Below D512 they lose under a sliding window
        # too (FP8 q8 G8 windows of 2000-4097 tokens and 128-token windows
        # with sinks: 0.93-0.98x, most with cold KV), so those keep the
        # launch order. So do two-way splits under a window of at most two
        # 256-token tiles (128-token windows with sinks: 0.95-0.98x, cold
        # and warm), and every windowed split from D512 (windows of
        # 2048-4097 tokens: 1.00-1.08x warm, 0.90-0.97x with cold KV).
        xcd_query_remap = 0
        if (
            is_gfx950
            and busy_grid
            and query_splits > 1
            and not split_major
            and not direct_output
            and (
                head_dim >= 512
                or query_splits == 2
                or (not trimmed_grid and sliding_window == 0)
            )
            and not (
                sliding_window > 0
                and (
                    head_dim >= 512
                    or (sliding_window + query_length - 2 + KV_COMPUTE_BLOCK - 1)
                    // KV_COMPUTE_BLOCK
                    + 1
                    <= 2
                )
            )
            and (
                query_splits >= 3
                or head_dim >= 512
                or (bf16_d128_split and query_splits == 2)
                or (
                    block_size == 128
                    and not per_token_kv
                    and (
                        split_workgroups < work_capacity * num_kv_heads
                        or (
                            sliding_window == 0
                            and trans_v
                            and max_context_length is not None
                            and 8
                            <= max_tiles_per_task(
                                num_seqs,
                                work_capacity,
                                num_partitions,
                                max_context_length,
                            )
                            <= 16
                        )
                    )
                )
            )
        ):
            try:
                xcd_query_remap = get_cdna4_num_xcds(num_compute_units)
            except ValueError:
                # A CU count that is not whole XCDs (e.g. a CU mask).
                pass
            if xcd_query_remap < 2:
                xcd_query_remap = 0
        # gfx950 per-tensor FP8 and BF16 tiles of three or more M-tiles load V
        # at the tile start; once a task can own many KV tiles they issue the
        # next tile's page ids ahead of that V (PaDecodeTraits.PAGES_EARLY).
        # BF16 head-128 page-128 rows run the fused MTP tile instead. A bound
        # that is not below the table's width says nothing about the live
        # rows: FP8 tasks of a few tiles ran 2-4% slower with early page ids
        # (padded 131072-token tables, 8-32 rows of 256-4096 tokens). So FP8
        # needs a caller bound below the width; exact-width tables bounded by
        # their longest row look the same as padded ones and go without.
        pages_early = False
        if (
            is_gfx950
            and M_TILES > 2
            and block_size != 16
            and not per_token_kv
            and kv_dtype in (FP8_KV_DTYPES + (fx.BFloat16,))
            and not (kv_dtype == fx.BFloat16 and head_dim == 128 and block_size == 128)
            and not D256_PIPE
            and not single_tile_plan
            and max_context_length is not None
            and (bound_below_table_width or kv_dtype == fx.BFloat16)
        ):
            task_context = (
                min(max_context_length, window_tiles * KV_COMPUTE_BLOCK)
                if sliding_window > 0
                else max_context_length
            )
            pages_early = (
                max_tiles_per_task(
                    num_seqs, work_capacity, num_partitions, task_context
                )
                >= PAGES_EARLY_MIN_TILES
            )
        # gfx950: every planned task owns one 256-token KV tile. Under a
        # window that is single_tile_plan. Without one, a bound of t tiles
        # does the same when num_partitions >= t and the plan holds t slots
        # per sequence: each sequence gets at least min(tiles,
        # num_partitions) tasks and the remaining capacity in proportion to
        # its tiles, as in the window case.
        # Only create()'s WIDE_KV_PAGE_BASE rule reads it, so it is set only
        # where that rule can take it (BF16 multi-query page-64/128 tiles of
        # wide caches below head 256); elsewhere it would only key identical
        # kernels twice.
        one_tile_tasks = (
            is_gfx950
            and kv_dtype == fx.BFloat16
            and trans_v
            and block_size >= 64
            and wide_kv_addressing
            and query_length > 1
            and (head_dim <= 128 or (head_dim < 256 and M_TILES <= 2))
            and (
                single_tile_plan
                or (
                    sliding_window == 0
                    and max_context_length is not None
                    and num_partitions >= context_tiles
                    and work_capacity >= num_seqs * context_tiles
                )
            )
        )
        cache_key = PaDecodeCacheKey(
            head_dim=head_dim,
            query_group_size=query_group_size,
            block_size=block_size,
            num_partitions=num_partitions,
            softmax_scale=softmax_scale,
            query_dtype=query_dtype,
            per_token_kv=per_token_kv,
            query_length=query_length,
            trans_v=trans_v,
            wide_kv_addressing=wide_kv_addressing,
            BUFFER_KV=BUFFER_KV,
            prefetch_v=prefetch_v,
            PER_TOKEN_M1=PER_TOKEN_M1,
            query_splits=query_splits,
            single_tile_plan=single_tile_plan,
            sliding_window=sliding_window,
            causal=causal,
            kv_dtype=kv_dtype,
            mask_unowned_kv=bool(mask_unowned_kv),
            direct_output=direct_output,
            # At most one CTA per CU: room for two four-wave groups per CTA.
            sparse_grid=split_workgroups * query_splits <= num_compute_units,
            busy_grid=busy_grid,
            two_per_cu=two_per_cu,
            stream_busy=stream_busy,
            split_major=split_major,
            xcd_query_remap=xcd_query_remap,
            pages_early=pages_early,
            one_tile_tasks=one_tile_tasks,
            nhd_layout=nhd_layout,
            NHD_V_BUFS=NHD_V_BUFS,
            D256_PIPE=D256_PIPE,
            stage_pages=stage_pages,
        )
        return cls(
            cache_key=cache_key,
            is_gfx950=is_gfx950,
            is_gfx942=is_gfx942,
            PER_TOKEN_M1=PER_TOKEN_M1,
        )


@dataclass(frozen=True)
class PaDecodeTraits:
    """Selected PA specialization shared by the kernel's operation helpers.

    Scheduling inputs only select the policy; the cache key records that policy
    and preserves the caller's scale/window values before normalization.
    """

    cache_key: tuple[object, ...]

    # Selected specialization and query shape.
    head_dim: int
    query_group_size: int
    block_size: int
    softmax_scale: float
    per_token_kv: bool
    query_length: int
    causal: bool
    trans_v: bool
    wide_kv_addressing: bool
    mask_unowned_kv: bool
    query_splits: int
    sliding_window: int
    single_tile_plan: bool
    prefetch_v: bool
    buffer_plan_output: bool
    D256_PIPE: bool
    stage_page_capacity: int
    nhd_layout: bool
    NHD_V_BUFS: int

    # Element formats and instruction policy.
    FP8_MAX: float | None
    OUT_DTYPE: type
    query_dtype: type
    DIRECT: bool
    kv_dtype: type
    PV_BF16: bool
    sMxfp4VBf16_off: int
    KV_VECTOR_WIDTH: int
    QP_ELEM_BYTES: int
    Q_ABSMAX_F32: bool
    UNIQUE_SCALE_STAGING: bool
    WIDE_FP8_MFMA: bool
    PACKS_PER_MFMA: int
    MTP4_FUSED: bool
    MTP4_PREFETCH_V: bool
    FP8_MTP4_LEAN: bool
    FP8_MTP4_Q_LDS: bool
    FP8_MTP4_PAGES_AHEAD: bool
    BF16_MTP_FUSED: bool
    BF16_STREAM_Q_LDS: bool
    BF16_DECODE_NT_KV: bool
    FP8_DECODE_NT_V: bool
    DECODE_Q_EARLY: bool
    FP8_SCALES_AFTER_Q: bool
    FP8_LOOP_SCALES_LATE: bool
    DECODE_LAST_V_AFTER_QK: bool
    Q_ROW_BYTES: int
    QK_AGROUP: int
    BUFFER_KV: bool
    WIDE_KV_PAGE_BASE: bool
    WIDE_KV_ILP_SCHED: bool
    WIDE_KV_NT: bool
    PAGE16_VPIPE: bool
    PAGE16_PAGES_FIRST: bool
    PAGE16_EARLY_K: bool
    STREAM_KV: bool
    WAVES_PER_EU_2: bool
    GFX942_Q_EARLY: bool
    PAGES_EARLY: bool
    SPLIT_MAJOR: bool
    XCD_QUERY_REMAP: int
    REUSE_KV_PAGES: bool
    SCALES_BEFORE_CURRENT_V: bool
    M1_SCALE_BEFORE_MASK: bool

    # Tile geometry, register operands, and loop-carried state.
    QUERIES_PER_CTA: int
    TOTAL_ROWS: int
    CTA_ROWS: int
    M_TILES: int
    P_BUFFERS: int
    NWARP: int
    TOK_PER_WARP: int
    NCHUNK: int
    PAGES_PER_CHUNK: int
    KV_EXTENT: int
    RGROUP_QUARTERS: int
    QK_CHUNK_ELEMS: int
    QKHE_LOOP: int
    N_SUBCHUNKS: int
    QCHUNK: int
    QLOAD_UNIT: int
    N_QLOADS: int
    VHE_CHUNKS: int
    VHE_SIZE: int
    OP_ELEMS: int
    NVOPS: int
    STEPS_PER_PAGE: int
    STEPS_PER_CHUNK: int
    BLOCK_THREADS: int
    IS_GFX950: bool
    IS_GFX942: bool
    packed_q_absmax: bool
    DUAL_GROUP: bool
    STAGE_PAGES: int
    GROUP_LDS_BYTES: int
    CTA_THREADS: int
    K_SLOT: int
    V_SLOT: int
    STATE_PER_M: int
    V_DATA_SLOT: int

    # LDS byte offsets; Q and P intentionally share storage.
    f32: int
    sP_off: int
    SP_ROW_BYTES: int
    sQscale_off: int
    NWARP_PAD: int
    sLmax_off: int
    sLsum_off: int
    sVPage_off: int
    KV_BUF_STRIDE: int
    sKScale_off: int
    sVScale_off: int
    sVScaleMax_off: int
    sPages_off: int
    sVnhd_off: int
    nhd_buf_bytes: int
    nhd_page_bytes: int
    NHD_TOKS_PER_DMA: int
    NHD_DMAS: int
    NHD_K_LOADS: int
    total_bytes: int

    def o_slot(self, m: int, vh: int) -> int:
        return 2 + self.STATE_PER_M * m + vh

    def m_slot(self, m: int) -> int:
        return 2 + self.STATE_PER_M * m + self.VHE_CHUNKS

    def l_slot(self, m: int) -> int:
        return 2 + self.STATE_PER_M * m + self.VHE_CHUNKS + 1

    @classmethod
    def create(cls, schedule: PaDecodeSchedule) -> PaDecodeTraits:
        """Derive the immutable kernel layout after a specialization cache miss."""
        cache_key = schedule.cache_key
        head_dim = cache_key.head_dim
        query_group_size = cache_key.query_group_size
        block_size = cache_key.block_size
        _num_partitions = cache_key.num_partitions
        softmax_scale = cache_key.softmax_scale
        query_dtype = cache_key.query_dtype
        # The flag below drives the f32 per-token scale tensors and their LDS
        # buffers. MXFP4's per-token scales are the e8m0 bytes it loads with
        # its rows, so its kernel keeps that machinery off.
        per_token_kv = cache_key.per_token_kv and cache_key.kv_dtype != MXFP4_KV_DTYPE
        query_length = cache_key.query_length
        trans_v = cache_key.trans_v
        wide_kv_addressing = cache_key.wide_kv_addressing
        BUFFER_KV = cache_key.BUFFER_KV
        prefetch_v = cache_key.prefetch_v
        PER_TOKEN_M1 = cache_key.PER_TOKEN_M1
        query_splits = cache_key.query_splits
        single_tile_plan = cache_key.single_tile_plan
        sliding_window = cache_key.sliding_window
        causal = cache_key.causal
        kv_dtype = cache_key.kv_dtype
        mask_unowned_kv = cache_key.mask_unowned_kv
        DIRECT = cache_key.direct_output
        SPARSE_GRID = cache_key.sparse_grid
        two_per_cu = cache_key.two_per_cu
        stream_busy = cache_key.stream_busy
        SPLIT_MAJOR = cache_key.split_major
        nhd_layout = cache_key.nhd_layout
        NHD_V_BUFS = cache_key.NHD_V_BUFS
        D256_PIPE = cache_key.D256_PIPE
        stage_page_capacity = cache_key.stage_pages
        is_gfx950 = schedule.is_gfx950
        is_gfx942 = schedule.is_gfx942
        # MXFP4 V is widened to bf16 in LDS, so both run the bf16 PV MFMA.
        PV_BF16 = kv_dtype in (fx.BFloat16, MXFP4_KV_DTYPE)
        TUNED_SHAPE = (
            kv_dtype in FP8_KV_DTYPES
            and is_gfx950
            and head_dim == 128
            and block_size in (16, 128)
        )
        TUNED_PER_TOKEN = TUNED_SHAPE and query_dtype == fx.BFloat16 and per_token_kv
        TUNED_SCALAR = TUNED_SHAPE and trans_v and not per_token_kv
        QUERIES_PER_CTA = query_length // query_splits
        TOTAL_ROWS = query_length * query_group_size

        buffer_plan_output = (
            is_gfx950
            and head_dim == 128
            and query_dtype in (fx.BFloat16, fx.Float8E4M3FN)  # bf16 output
            and 0 < TOTAL_ROWS * head_dim * 2 <= 0x7FFFFFFF
        )
        # Larger windows have identical visibility for int32 context lengths.
        sliding_window = min(sliding_window, 2**31 - 1)
        # Q and P are quantized to the FP8 KV format, an MXFP4 cache's Q to the scaled
        # MFMA's E4M3; BF16 KV quantizes nothing.
        q_fp8 = (
            kv_dtype
            if kv_dtype in FP8_KV_DTYPES
            else fx.Float8E4M3FN if kv_dtype == MXFP4_KV_DTYPE else None
        )
        FP8_MAX = None if q_fp8 is None else torch.finfo(fx_to_torch_dtype(q_fp8)).max

        assert (
            head_dim % MFMA_MNK == 0
        ), f"head_dim {head_dim} must be a multiple of {MFMA_MNK}"
        assert block_size in (
            16,
            64,
            128,
        ), f"pa_decode_tile only supports block_size in (16, 64, 128), got {block_size}"
        # The output is bf16 for bf16 and e4m3 queries (e4m3 needs MXFP4 KV), else f16.
        OUT_DTYPE = fx.Float16 if query_dtype == fx.Float16 else fx.BFloat16
        KV_VECTOR_WIDTH = 8 if PV_BF16 else 16
        # Q in LDS: bf16 for BF16 KV, e4m3 bytes otherwise (MXFP4 included).
        QP_ELEM_BYTES = 2 if kv_dtype == fx.BFloat16 else 1

        assert (
            head_dim % 64 == 0
        ), f"pa_decode_tile only supports head_dim that's a multiple of 64, got {head_dim}"
        # Query rows flatten as (MTP, GQA).
        CTA_ROWS = QUERIES_PER_CTA * query_group_size
        M_TILES = (CTA_ROWS + MFMA_MNK - 1) // MFMA_MNK
        ROWS_PADDED = M_TILES * MFMA_MNK
        # Avoid repeated BF16 max packing/unpacking.
        Q_ABSMAX_F32 = sliding_window > 0 and TUNED_PER_TOKEN
        # Stage each token's scales once rather than once per rgroup.
        UNIQUE_SCALE_STAGING = (
            sliding_window > 0
            and TUNED_PER_TOKEN
            and block_size == 128
            and trans_v
            and query_group_size == 16
            and query_length == 1
            and single_tile_plan == prefetch_v
        )
        # K128 consumes four K32 packs without changing cache/LDS layouts.
        # Only the per-token MTP shape also takes the fused schedule.
        PER_TOKEN_WIDE = (
            TUNED_PER_TOKEN and query_length in (3, 4) and query_group_size == 16
        )
        WIDE_FP8_MFMA = PER_TOKEN_WIDE or D256_PIPE
        PACK_K = BF16_PACK_K if PV_BF16 else FP8_PACK_K
        MFMA_K = 128 if WIDE_FP8_MFMA else PACK_K
        PACKS_PER_MFMA = MFMA_K // PACK_K
        MTP4_FUSED = PER_TOKEN_WIDE and M_TILES == 4
        MTP4_PREFETCH_V = MTP4_FUSED and (
            block_size == 16 or not wide_kv_addressing or BUFFER_KV
        )
        # gfx950 FP8 MTP4 tiles: scores stay frag * k_scale and the positive
        # per-row scale folds into exp2's FMA; each chunk's P is multiplied by
        # one v_scale / v_max factor, shared by the M-tiles, before the FP8
        # pack, and PV's output is scaled back by v_max (the PV MFMA itself
        # takes unit scales).
        FP8_MTP4_LEAN = (
            is_gfx950
            and MTP4_FUSED
            and not single_tile_plan
            and (softmax_scale is None or softmax_scale > 0)
        )
        # They reread Q operands from LDS every tile (P no longer aliases Q),
        # which frees the registers loop-invariant Q held.
        FP8_MTP4_Q_LDS = FP8_MTP4_LEAN
        # Its page128 tiles carry the next tile's K/V page ids in registers:
        # the next scales load at tile start and land in LDS before the
        # second barrier, off the first barrier's path. The first tile's
        # scales go ahead of its K and V on vmcnt.
        FP8_MTP4_PAGES_AHEAD = FP8_MTP4_Q_LDS and MTP4_PREFETCH_V and block_size == 128
        # gfx950 BF16 multi-query tiles: Q stays in padded LDS rows, every
        # M-tile owns a private P/Lsum slot (one publication barrier), V is
        # carried across tiles and K16 packs pair into K32 MFMAs. The resident
        # set then fits 256 registers, two CTAs per CU.
        BF16_MTP_FUSED = (
            is_gfx950
            and (kv_dtype == fx.BFloat16)
            and head_dim == 128
            and block_size == 128
            and 1 < M_TILES <= 4
            and sliding_window == 0
            # max(scale * s) = scale * max(s) lets the scale fold into exp2.
            and (softmax_scale is None or softmax_scale > 0)
        )
        # gfx950 BF16 single-M-tile decode reads every K and V byte once:
        # stream both nontemporally. A cache that stays MALL-resident across
        # calls loses that reuse (MiniMax-M3 b4 8K replayed hot: ~0.96x); cold
        # KV, as in serving, gains.
        BF16_DECODE_NT_KV = (
            is_gfx950
            and (kv_dtype == fx.BFloat16)
            and head_dim == 128
            and block_size == 128
            and M_TILES == 1
            and sliding_window == 0
            and not BUFFER_KV
        )
        # gfx950 FP8 single-M-tile page-128 decode reads every V byte once:
        # stream V nontemporally. K stays cached: streaming it too slowed the
        # short single-tile tasks, and on page 16 streaming fights the V pipe.
        FP8_DECODE_NT_V = (
            is_gfx950
            and kv_dtype in FP8_KV_DTYPES
            and head_dim == 128
            and block_size == 128
            and M_TILES == 1
            and sliding_window == 0
            and not BUFFER_KV
        )
        # gfx950 single-M-tile decode (BF16, or FP8 with a full 16-row tile)
        # issues Q ahead of the page ids and stages it while K is in flight.
        DECODE_Q_EARLY = (
            BF16_DECODE_NT_KV
            or (
                is_gfx950
                and kv_dtype in FP8_KV_DTYPES
                and head_dim == 128
                and M_TILES == 1
                and sliding_window == 0
                and (
                    (block_size == 128 and CTA_ROWS == MFMA_MNK)
                    # Scalar page 16 also covers partial tiles: padded rows
                    # load the last real row and are never staged.
                    or (block_size == 16 and not per_token_kv)
                )
            )
            # The scalar head-256 pipe and BF16 page 16 take the same early Q.
            # (Per-token head-256 orders its scale loads ahead of K instead.)
            or (
                is_gfx950
                and D256_PIPE
                and not per_token_kv
                and M_TILES == 1
                and sliding_window == 0
            )
            or (
                is_gfx950
                and (kv_dtype == fx.BFloat16)
                and block_size == 16
                and M_TILES == 1
                and sliding_window == 0
            )
        )
        # gfx950 per-token FP8 page128 tiles that load Q early stage the
        # first tile's scales after Q, so Q quantizes while K is in flight.
        FP8_SCALES_AFTER_Q = (
            is_gfx950
            and kv_dtype in FP8_KV_DTYPES
            and per_token_kv
            and head_dim == 128
            and block_size == 128
            and sliding_window == 0
            and not D256_PIPE
            and (MTP4_FUSED or DECODE_Q_EARLY)
        )
        # Its peeled last tile loads no next K, so V issues right behind QK
        # and overlaps the softmax barriers instead of following them.
        DECODE_LAST_V_AFTER_QK = BF16_DECODE_NT_KV
        # QK K chunks per Q operand read: K registers die chunk by chunk.
        QK_AGROUP = 2
        TUNE_PAGE128 = block_size == 128 and (PER_TOKEN_M1 or TUNED_SCALAR)
        PAGE16_VPIPE = prefetch_v and block_size == 16
        # gfx950 scalar-scale page-16 pipes load the next tile's page ids
        # ahead of the current V: staging them then waits on vmcnt without
        # draining V, which stays in flight through the softmax.
        PAGE16_PAGES_FIRST = (
            is_gfx950
            and PAGE16_VPIPE
            and not per_token_kv
            and not D256_PIPE
            and not single_tile_plan
        )
        # FP8 also issues the next K from those ids right after QK instead of
        # after the P barrier. BF16's next K is twice the registers and slower.
        PAGE16_EARLY_K = PAGE16_PAGES_FIRST and kv_dtype != fx.BFloat16
        # A whole next-tile K prefetch plus the tile's V gather spills once a
        # lane's K row reaches STREAM_KV_MTILES_ROW_BYTES (gfx942 and gfx950);
        # stream K and V per chunk instead. MTP M-tiles share each streamed
        # chunk. From STREAM_KV_ROW_BYTES a single M-tile
        # (STREAM_KV_TWO_MTILE_ROW_BYTES for two) no longer spills but runs at
        # one wave per SIMD; streaming trades its K prefetch for occupancy,
        # which only pays when more CTAs than CUs hold work. gfx950's fused
        # BF16 MTP and head-256 pipes keep their own schedules.
        kv_row_bytes = head_dim * QP_ELEM_BYTES
        STREAM_KV = (
            kv_dtype != MXFP4_KV_DTYPE
            and not MTP4_FUSED
            and not BF16_MTP_FUSED
            and not D256_PIPE
            and not prefetch_v
            and (
                kv_row_bytes >= STREAM_KV_MTILES_ROW_BYTES
                or (
                    M_TILES == 1
                    and stream_busy
                    # gfx950 384 B rows (BF16 D192) ran 1.04x slower streamed.
                    and kv_row_bytes >= (512 if is_gfx950 else STREAM_KV_ROW_BYTES)
                )
                or (
                    M_TILES == 2
                    and stream_busy
                    and kv_row_bytes >= STREAM_KV_TWO_MTILE_ROW_BYTES
                )
                # gfx950 BF16 head-256 CTAs of four M-tiles spill unstreamed
                # (186 VGPRs) and fit streamed (505 VGPRs, no spill), which
                # beats splitting them in two (K/V read twice): 1.04-1.18x.
                or (
                    is_gfx950
                    and kv_dtype == fx.BFloat16
                    and head_dim == 256
                    and M_TILES == 4
                    and sliding_window == 0
                )
            )
        )
        # gfx950 BF16 page-64/128 tiles on a >= 2 GiB cache address K/V as a
        # 64-bit page base plus a 32-bit in-page offset instead of one 64-bit
        # element offset per load (one hoisted 64-bit pointer per load made
        # the D512/D1024 tiles spill). A K load's 16 tokens lie in one page,
        # so its base is wave-uniform (SGPRs) and the load takes the
        # SGPR-base, 32-bit VGPR-offset global form; V lanes span pages and
        # keep a per-lane base. See PaDecodeKVLoader.load_k_chunk_wide.
        # Streamed two-M-tile head-256 tiles (busy grids) keep the 64-bit
        # element offsets: with page bases they ran at 0.78-0.94x the speed
        # (ATOM-style busy calls 0.65-0.85x), warm and cold. Unstreamed
        # two-M-tile and streamed four-M-tile head-256 tiles gain from them.
        # Below head 256 page bases pay only once a task owns more than one
        # 256-token KV tile (1.04-1.49x; e.g. windows of 1024-8192 tokens
        # over a few tasks a sequence, uniform 1K-32K batches of 128-256
        # rows). Multi-query tiles whose tasks the host knows to own one
        # tile ran 0.86-0.98x with them (short windows over many tasks,
        # short or single bounded sequences), so they keep the offsets;
        # head-192 tiles of more than two M-tiles still gain (1.12x).
        WIDE_KV_PAGE_BASE = (
            is_gfx950
            and (kv_dtype == fx.BFloat16)
            and trans_v
            and block_size >= 64
            and wide_kv_addressing
            and not BUFFER_KV
            and not nhd_layout
            and not BF16_DECODE_NT_KV
            and not BF16_MTP_FUSED
            and not (STREAM_KV and M_TILES == 2 and head_dim == 256)
            and not (
                cache_key.one_tile_tasks
                and query_length > 1
                and (head_dim <= 128 or (head_dim < 256 and M_TILES <= 2))
            )
        )
        # Their head-512/1024 multi-query tiles hold 418-479 of the 512
        # registers, and the default occupancy scheduler then issues a K load
        # and waits for it at once (head 512: six vmcnt(1) waits in a row per
        # tile). The iterative ILP scheduling strategy keeps more loads in
        # flight (compile_pa_decode_tile picks it). Single-query tiles stream
        # at their memory roof and keep the default, as do the other head
        # sizes (head 128: iterative ILP 0.98x; the streamed head-256
        # four-M-tile tile: max ILP 0.88x).
        WIDE_KV_ILP_SCHED = (
            WIDE_KV_PAGE_BASE and query_length > 1 and head_dim in (512, 1024)
        )
        # With one query split, a page-base tile is the only reader of its
        # K/V lines, and a >= 2 GiB cache cannot stay in the caches between
        # calls: load K and V nontemporally. Query-split tiles keep cached
        # loads, as their sibling CTAs re-read the same lines from L2.
        WIDE_KV_NT = WIDE_KV_PAGE_BASE and query_splits == 1
        # Two streamed BF16 M-tiles past the 64 KiB Q/P limit (gfx950 selects
        # them only on loaded grids) keep Q in padded LDS rows and reread each
        # K piece's Q operands there: as registers, two M-tiles of D1024 Q
        # (256 VGPRs) spill. The CTA runs alone on its CU either way.
        BF16_STREAM_Q_LDS = (
            is_gfx950
            and kv_dtype == fx.BFloat16
            and STREAM_KV
            and M_TILES > 1
            and _bf16_lds_bytes(head_dim, CTA_ROWS, block_size) > BF16_LDS_LIMIT_BYTES
        )
        # Multi-M-tile FP8 D128 needs 260-272 VGPRs, one wave per SIMD; capped
        # at 256 it spills about ten and runs two, which pays on busy grids.
        # A streamed single M-tile with a 512-byte K row (BF16 D256) fits 256
        # without spilling.
        WAVES_PER_EU_2 = (
            not is_gfx950
            and two_per_cu
            and (
                (
                    kv_dtype in FP8_KV_DTYPES
                    and head_dim == 128
                    and M_TILES > 1
                    and not STREAM_KV
                )
                or (
                    STREAM_KV
                    and M_TILES == 1
                    and 512 <= kv_row_bytes < STREAM_KV_MTILES_ROW_BYTES
                )
            )
        )
        REUSE_KV_PAGES = PER_TOKEN_M1 or (D256_PIPE and per_token_kv)
        # gfx950 per-token FP8 B>=2 decode loops (their tiles always have a
        # next tile) store the next tile's scales after PV, so the scale vmcnt
        # wait does not drain next K and current V ahead of the softmax.
        FP8_LOOP_SCALES_LATE = (
            FP8_SCALES_AFTER_Q
            and M_TILES == 1
            and not REUSE_KV_PAGES
            and not PAGE16_VPIPE
            and not single_tile_plan
        )
        # NHD V is DMA'd into LDS. A plain-V reload here would overwrite that
        # gather, so per-token NHD keeps the DMA schedule.
        SCALES_BEFORE_CURRENT_V = (
            WIDE_FP8_MFMA
            and PER_TOKEN_M1
            and (block_size == 16 or not trans_v)
            and not nhd_layout
        )
        # Scale before masking to avoid -inf * 0 and a second mask. NHD is
        # faster with the scale folded into exp2.
        M1_SCALE_BEFORE_MASK = PER_TOKEN_M1 or (D256_PIPE and not nhd_layout) or PV_BF16
        # The d256 pipe gives each M-tile a private P and Lsum slot so one barrier
        # publishes all of them.
        P_BUFFERS = (
            M_TILES
            if MTP4_FUSED or D256_PIPE or BF16_MTP_FUSED or STREAM_KV
            else 2 if TUNE_PAGE128 and M_TILES == 3 else 1
        )
        # PV uses V=A, P=B: output [head-dim, query-row=lane16].
        NWARP = 4  # 4 waves / CTA
        TOK_PER_WARP = KV_COMPUTE_BLOCK // NWARP
        assert (
            KV_COMPUTE_BLOCK == NWARP * TOK_PER_WARP
        ), "KV tile must split evenly across warps"
        assert (
            TOK_PER_WARP == NWARP * MFMA_MNK
        ), "per-warp token ownership must match the MFMA chunk layout"
        NCHUNK = TOK_PER_WARP // MFMA_MNK  # 4
        # A warp owns 64 tokens: four page-16s, one page-64, or half a page-128.
        PAGES_PER_CHUNK = (TOK_PER_WARP + block_size - 1) // block_size
        KV_EXTENT = (1 << 42) if wide_kv_addressing else (1 << 30)
        assert (
            head_dim % (NWARP * MFMA_MNK) == 0
        ), "head_dim must split across the 4 warps for PV"

        # Four 16-element QK loads form each 64-element fetch group.
        RGROUP_QUARTERS = 4
        QK_CHUNK_ELEMS = 16
        QKHE_LOOP = head_dim // (RGROUP_QUARTERS * QK_CHUNK_ELEMS)
        assert (
            QKHE_LOOP >= 1
        ), f"head_dim {head_dim} must be at least {RGROUP_QUARTERS * QK_CHUNK_ELEMS}"
        # QK operand-pack count, not the number of MFMA instructions.
        N_SUBCHUNKS = head_dim // PACK_K
        assert N_SUBCHUNKS % PACKS_PER_MFMA == 0, "QK packs must fill whole MFMA atoms"
        assert KV_COMPUTE_BLOCK % MFMA_K == 0, "PV tokens must fill whole MFMA atoms"

        # Absmax's lane16 butterfly fixes the Q chunk count at 16.
        NQCHUNK = 16
        QCHUNK = (
            head_dim // NQCHUNK
        )  # f16 elements per lane's load chunk (8 for head_dim=128, 4 for head_dim=64)
        # Loads are at most 128 bits; larger chunks must not leave an unloaded tail.
        assert PV_BF16 or QCHUNK <= 8 or QCHUNK % 8 == 0, (
            f"head_dim {head_dim} is unsupported: head_dim//{NQCHUNK} ({QCHUNK}) must "
            f"be <= 8 or a multiple of 8"
        )
        QLOAD_UNIT = min(8, QCHUNK) if QCHUNK % 8 == 0 or QCHUNK <= 8 else 4
        N_QLOADS = QCHUNK // QLOAD_UNIT

        VHE_CHUNKS = head_dim // (
            NWARP * MFMA_MNK
        )  # 2 for head_dim=128, 1 for head_dim=64
        if kv_dtype == MXFP4_KV_DTYPE:
            VHE_CHUNKS = head_dim // MFMA_MNK
        VHE_SIZE = head_dim // VHE_CHUNKS
        OP_ELEMS = MFMA_ACC_ELEMS  # PV C-fragment elements/lane/chunk
        # BF16 has sixteen K16 packs; FP8 has eight K32 or two K128 instructions.
        NVOPS = KV_COMPUTE_BLOCK // PACK_K
        STEPS_PER_PAGE = block_size // KV_VECTOR_WIDTH
        STEPS_PER_CHUNK = min(block_size, TOK_PER_WARP) // KV_VECTOR_WIDTH

        if softmax_scale is None:
            softmax_scale = 1.0 / (head_dim**0.5)
        BLOCK_THREADS = NWARP * WAVE  # 256

        K_SLOT, V_SLOT = 0, 1
        # Per-M-tile loop-carried state after K/V: output chunks, max, and denom.
        STATE_PER_M = VHE_CHUNKS + 2
        V_DATA_SLOT = 2 + STATE_PER_M * M_TILES

        # LDS holds Q/P, cross-wave max/sum, V page IDs and FP8 scales.
        # PV output and online-softmax state remain in registers.
        f32 = 4
        # Tiles that reread Q every tile pad its rows like P's.
        Q_ROW_BYTES = head_dim * QP_ELEM_BYTES + (
            16 if BF16_MTP_FUSED or FP8_MTP4_Q_LDS or BF16_STREAM_Q_LDS else 0
        )
        sQ_bytes = ROWS_PADDED * Q_ROW_BYTES
        # First-QK's max barrier retires all sQ reads before P overwrites it.
        # Still-live Q scales stay outside the aliased, 16-byte-aligned Q/P regions.
        # Fused BF16 tiles keep Q live, so P follows it instead of aliasing it.
        Q_STAYS = BF16_MTP_FUSED or FP8_MTP4_Q_LDS or BF16_STREAM_Q_LDS
        sP_off = sQ_bytes if Q_STAYS else 0
        # Padding avoids 32-bank conflicts while preserving ds_read_b128 alignment.
        SP_ROW_BYTES = KV_COMPUTE_BLOCK * QP_ELEM_BYTES + 16
        sP_bytes = P_BUFFERS * MFMA_MNK * SP_ROW_BYTES
        sQscale_off = sP_off + sP_bytes if Q_STAYS else max(sQ_bytes, sP_bytes)
        sQscale_bytes = 0 if (kv_dtype == fx.BFloat16) else ROWS_PADDED * f32
        # Tuned rows need 16-byte vector alignment; other paths use bank padding.
        NWARP_PAD = (
            NWARP
            if TUNE_PAGE128 or PER_TOKEN_M1 or MTP4_FUSED or BF16_MTP_FUSED
            else NWARP + 1
        )
        # Phase-split slices sLmax per M-tile so all pass-1 writes share one barrier.
        sLmax_off = sQscale_off + sQscale_bytes
        sLsum_off = sLmax_off + M_TILES * MFMA_MNK * NWARP_PAD * f32
        sVPage_off = sLsum_off + P_BUFFERS * MFMA_MNK * NWARP_PAD * f32
        sVPage_bytes = NWARP * PAGES_PER_CHUNK * 4  # i32
        # Double buffering prevents next-tile prefetch from clobbering live scales.
        KV_BUF_STRIDE = (
            2 * NWARP * TOK_PER_WARP * f32
        )  # k-region + v-region, one buffer
        KV_SCALE_BUFFERS = 1 if single_tile_plan else 2
        sKScale_off = sVPage_off + sVPage_bytes
        sVScale_off = sKScale_off + NWARP * TOK_PER_WARP * f32
        sKVScale_bytes = KV_SCALE_BUFFERS * KV_BUF_STRIDE if per_token_kv else 0
        sVScaleMax_off = sKScale_off + sKVScale_bytes
        sVScaleMax_bytes = (
            NWARP_PAD * f32 if per_token_kv else 0
        )  # m-independent: one cross-warp slot
        total_bytes = sVScaleMax_off + sVScaleMax_bytes
        assert not BF16_STREAM_Q_LDS or total_bytes == _bf16_q_lds_bytes(
            head_dim, CTA_ROWS, block_size
        ), "BF16_STREAM_Q_LDS LDS no longer matches select()'s byte rule"
        # gfx942/gfx950 one-partition decode tasks walk all of a sequence's
        # tiles in one CTA (sparse grids: at most one CTA per CU). Two
        # four-wave groups take alternate tiles, each with its own LDS copy,
        # and merge once at the end, so each SIMD interleaves two independent
        # tile chains.
        DUAL_GROUP = (
            # gfx942 wider heads already take up to 512 VGPRs per wave, so an
            # eight-wave CTA of them cannot launch.
            (is_gfx950 or (is_gfx942 and head_dim == 128))
            and (DIRECT or _num_partitions == 1)
            and SPARSE_GRID
            # The head-256 pipe's waves leave no room for a second group.
            and not D256_PIPE
            and not per_token_kv
            and query_length == 1
            and sliding_window == 0
            and M_TILES == 1
            and not single_tile_plan
            and not BF16_MTP_FUSED
            and not MTP4_FUSED
            and not STREAM_KV
        )
        # Page ids for the task's tiles, one i32 each, staged before the loop.
        # Dual MXFP4 groups stage only their own (alternate) tiles' ids, so
        # each copy of the layout holds half of them.
        STAGE_PAGES = stage_page_capacity
        if DUAL_GROUP and (kv_dtype == MXFP4_KV_DTYPE) and stage_page_capacity:
            pages_per_tile = KV_COMPUTE_BLOCK // block_size
            STAGE_PAGES = (
                -(-(stage_page_capacity // pages_per_tile) // 2) * pages_per_tile
            )
        sPages_off = total_bytes
        total_bytes += STAGE_PAGES * 4
        # NHD V: per warp one page of row-major token rows (head_dim bytes each)
        # with XOR-swizzled 16-byte bands; see PaDecodeKVLoader.nhd_v_dma.
        # An LDS-DMA writes LDSbase + M0 + lane*16, one wave-uniform 1 KiB run
        # per instruction.
        nhd_page_bytes = block_size * head_dim
        nhd_buf_bytes = NWARP * nhd_page_bytes
        NHD_TOKS_PER_DMA = (WAVE * 16) // head_dim
        NHD_DMAS = block_size // NHD_TOKS_PER_DMA
        NHD_K_LOADS = NCHUNK * QKHE_LOOP
        sVnhd_off = (total_bytes + 15) & ~15
        if nhd_layout:
            # Lane L loads band L&15 of token L>>4: one 16-lane group covers
            # one 256-byte row, so head_dim must be 256. Warp w stages one page
            # of the tile, so the page must be TOK_PER_WARP tokens.
            assert (
                NHD_TOKS_PER_DMA == WAVE // 16 and head_dim == 256
            ), "NHD V DMA maps one 16-lane group to one 256-byte token row"
            assert block_size == TOK_PER_WARP, "NHD V DMA stages one page per warp"
            assert NHD_DMAS * WAVE * 16 == nhd_page_bytes
            assert sVnhd_off + nhd_buf_bytes == _nhd_single_cta_bytes(
                stage_page_capacity, M_TILES, per_token_kv, single_tile_plan
            ), "NHD single-buffer LDS no longer matches the buffer-count rule"
            total_bytes = sVnhd_off + NHD_V_BUFS * nhd_buf_bytes
            assert (
                total_bytes <= LDS_BYTES_PER_CU
            ), f"NHD LDS {total_bytes} B exceeds {LDS_BYTES_PER_CU} B"
        # Wave-private bf16 V staging for MXFP4; also holds the wave's O at the end.
        sMxfp4VBf16_off = (total_bytes + 15) // 16 * 16
        if kv_dtype == MXFP4_KV_DTYPE:
            total_bytes = sMxfp4VBf16_off + NWARP * NCHUNK * MXFP4_V_BF16_CHUNK_BYTES
            if total_bytes > MXFP4_LDS_LIMIT_BYTES:
                raise ValueError(
                    f"MXFP4 PA needs {total_bytes} LDS bytes, over the "
                    f"{MXFP4_LDS_LIMIT_BYTES} B of gfx950"
                )

        GROUP_LDS_BYTES = (total_bytes + 15) // 16 * 16
        # MXFP4 stages V and page ids per group: both copies must fit.
        DUAL_GROUP = DUAL_GROUP and (
            kv_dtype != MXFP4_KV_DTYPE or 2 * GROUP_LDS_BYTES <= MXFP4_LDS_LIMIT_BYTES
        )
        CTA_THREADS = BLOCK_THREADS * (2 if DUAL_GROUP else 1)
        return cls(
            cache_key=cache_key,
            IS_GFX950=is_gfx950,
            IS_GFX942=is_gfx942,
            # gfx942 head-1024 tiles already spill; the packed Q prologue shifts
            # their allocation (per-tensor transposed-V b64 32K: 0.87x).
            packed_q_absmax=is_gfx950 or (is_gfx942 and head_dim <= 256),
            DUAL_GROUP=DUAL_GROUP,
            STAGE_PAGES=STAGE_PAGES,
            GROUP_LDS_BYTES=GROUP_LDS_BYTES,
            CTA_THREADS=CTA_THREADS,
            head_dim=head_dim,
            query_group_size=query_group_size,
            block_size=block_size,
            softmax_scale=softmax_scale,
            per_token_kv=per_token_kv,
            query_length=query_length,
            causal=causal,
            trans_v=trans_v,
            wide_kv_addressing=wide_kv_addressing,
            mask_unowned_kv=mask_unowned_kv,
            query_splits=query_splits,
            sliding_window=sliding_window,
            single_tile_plan=single_tile_plan,
            prefetch_v=prefetch_v,
            buffer_plan_output=buffer_plan_output,
            D256_PIPE=D256_PIPE,
            stage_page_capacity=stage_page_capacity,
            nhd_layout=nhd_layout,
            NHD_V_BUFS=NHD_V_BUFS,
            FP8_MAX=FP8_MAX,
            OUT_DTYPE=OUT_DTYPE,
            query_dtype=query_dtype,
            DIRECT=DIRECT,
            kv_dtype=kv_dtype,
            PV_BF16=PV_BF16,
            sMxfp4VBf16_off=sMxfp4VBf16_off,
            KV_VECTOR_WIDTH=KV_VECTOR_WIDTH,
            QP_ELEM_BYTES=QP_ELEM_BYTES,
            Q_ABSMAX_F32=Q_ABSMAX_F32,
            UNIQUE_SCALE_STAGING=UNIQUE_SCALE_STAGING,
            WIDE_FP8_MFMA=WIDE_FP8_MFMA,
            PACKS_PER_MFMA=PACKS_PER_MFMA,
            MTP4_FUSED=MTP4_FUSED,
            MTP4_PREFETCH_V=MTP4_PREFETCH_V,
            FP8_MTP4_LEAN=FP8_MTP4_LEAN,
            FP8_MTP4_Q_LDS=FP8_MTP4_Q_LDS,
            FP8_MTP4_PAGES_AHEAD=FP8_MTP4_PAGES_AHEAD,
            BF16_MTP_FUSED=BF16_MTP_FUSED,
            BF16_STREAM_Q_LDS=BF16_STREAM_Q_LDS,
            BF16_DECODE_NT_KV=BF16_DECODE_NT_KV,
            FP8_DECODE_NT_V=FP8_DECODE_NT_V,
            DECODE_Q_EARLY=DECODE_Q_EARLY,
            FP8_SCALES_AFTER_Q=FP8_SCALES_AFTER_Q,
            FP8_LOOP_SCALES_LATE=FP8_LOOP_SCALES_LATE,
            DECODE_LAST_V_AFTER_QK=DECODE_LAST_V_AFTER_QK,
            Q_ROW_BYTES=Q_ROW_BYTES,
            QK_AGROUP=QK_AGROUP,
            BUFFER_KV=BUFFER_KV,
            WIDE_KV_PAGE_BASE=WIDE_KV_PAGE_BASE,
            WIDE_KV_ILP_SCHED=WIDE_KV_ILP_SCHED,
            WIDE_KV_NT=WIDE_KV_NT,
            PAGE16_VPIPE=PAGE16_VPIPE,
            PAGE16_PAGES_FIRST=PAGE16_PAGES_FIRST,
            PAGE16_EARLY_K=PAGE16_EARLY_K,
            STREAM_KV=STREAM_KV,
            WAVES_PER_EU_2=WAVES_PER_EU_2,
            # gfx942 issues Q loads before the first K tile's page and K loads,
            # so Q staging does not wait behind them on the in-order vmcnt
            # chain. Streamed kernels start with K pieces and gain nothing.
            # gfx942 tiles that load V at the tile start (V prefetch, MTP
            # M-tiles) issue the next tile's page-table read before those V
            # loads: FP8 per-tensor single M-tiles and MTP except BF16 with
            # two M-tiles, which measured slower. gfx950 does so on the
            # unstreamed long-task tiles the host marks (cache_key.pages_early).
            PAGES_EARLY=(
                (
                    not is_gfx950
                    and kv_dtype != MXFP4_KV_DTYPE
                    and not D256_PIPE
                    and not single_tile_plan
                    and not STREAM_KV
                    and not MTP4_FUSED
                    and (
                        (
                            prefetch_v
                            and M_TILES == 1
                            and kv_dtype in FP8_KV_DTYPES
                            and not per_token_kv
                        )
                        or M_TILES > 2
                        or (M_TILES == 2 and kv_dtype in FP8_KV_DTYPES)
                    )
                )
                or (
                    is_gfx950
                    and cache_key.pages_early
                    and not STREAM_KV
                    and not MTP4_FUSED
                    and not BF16_MTP_FUSED
                )
            ),
            SPLIT_MAJOR=SPLIT_MAJOR,
            XCD_QUERY_REMAP=cache_key.xcd_query_remap,
            GFX942_Q_EARLY=(
                not is_gfx950 and kv_dtype != MXFP4_KV_DTYPE and not STREAM_KV
            ),
            REUSE_KV_PAGES=REUSE_KV_PAGES,
            SCALES_BEFORE_CURRENT_V=SCALES_BEFORE_CURRENT_V,
            M1_SCALE_BEFORE_MASK=M1_SCALE_BEFORE_MASK,
            QUERIES_PER_CTA=QUERIES_PER_CTA,
            TOTAL_ROWS=TOTAL_ROWS,
            CTA_ROWS=CTA_ROWS,
            M_TILES=M_TILES,
            P_BUFFERS=P_BUFFERS,
            NWARP=NWARP,
            TOK_PER_WARP=TOK_PER_WARP,
            NCHUNK=NCHUNK,
            PAGES_PER_CHUNK=PAGES_PER_CHUNK,
            KV_EXTENT=KV_EXTENT,
            RGROUP_QUARTERS=RGROUP_QUARTERS,
            QK_CHUNK_ELEMS=QK_CHUNK_ELEMS,
            QKHE_LOOP=QKHE_LOOP,
            N_SUBCHUNKS=N_SUBCHUNKS,
            QCHUNK=QCHUNK,
            QLOAD_UNIT=QLOAD_UNIT,
            N_QLOADS=N_QLOADS,
            VHE_CHUNKS=VHE_CHUNKS,
            VHE_SIZE=VHE_SIZE,
            OP_ELEMS=OP_ELEMS,
            NVOPS=NVOPS,
            STEPS_PER_PAGE=STEPS_PER_PAGE,
            STEPS_PER_CHUNK=STEPS_PER_CHUNK,
            BLOCK_THREADS=BLOCK_THREADS,
            K_SLOT=K_SLOT,
            V_SLOT=V_SLOT,
            STATE_PER_M=STATE_PER_M,
            V_DATA_SLOT=V_DATA_SLOT,
            f32=f32,
            sP_off=sP_off,
            SP_ROW_BYTES=SP_ROW_BYTES,
            sQscale_off=sQscale_off,
            NWARP_PAD=NWARP_PAD,
            sLmax_off=sLmax_off,
            sLsum_off=sLsum_off,
            sVPage_off=sVPage_off,
            KV_BUF_STRIDE=KV_BUF_STRIDE,
            sKScale_off=sKScale_off,
            sVScale_off=sVScale_off,
            sVScaleMax_off=sVScaleMax_off,
            sPages_off=sPages_off,
            sVnhd_off=sVnhd_off,
            nhd_buf_bytes=nhd_buf_bytes,
            nhd_page_bytes=nhd_page_bytes,
            NHD_TOKS_PER_DMA=NHD_TOKS_PER_DMA,
            NHD_DMAS=NHD_DMAS,
            NHD_K_LOADS=NHD_K_LOADS,
            total_bytes=total_bytes,
        )


@dataclass(frozen=True)
class Gfx1250Traits:
    head_dim: int
    query_group_size: int
    block_size: int
    softmax_scale: float
    query_dtype: str
    per_token_kv: bool
    query_length: int
    trans_v: bool
    sliding_window: int
    compute_dtype: str = "fp8"
    direct_output: bool = False
    query_splits: int = 1
    merge_partitions: bool = False
    # Workgroups per sequence cluster that merges its partitions; 0 disables.
    cluster_merge: int = 0
    # Grids within two CTAs per CU stage BF16 page16 pairs per wave.
    wide_bf16_page16: bool = False
    # Grids within two CTAs per CU stage two FP8 page128 pages per step.
    wide_fp8_page128: bool = False
    # Grids within one CTA per CU stage two BF16 page128 pages per step.
    wide_bf16_page128: bool = False
    # Grids beyond four CTAs per CU keep 64-token FP8 page16 steps.
    narrow_fp8_page16: bool = False
    # Sequences sharing one cluster of cluster_merge * cluster_seqs CTAs.
    cluster_seqs: int = 1
    # Grids within one CTA per CU, where copy latency rather than bandwidth
    # bounds a task.
    latency_grid: bool = False
    # Cluster CTAs take fixed runs of steps across the block table's width and
    # keep their partials at slot sequence * cluster_merge + part.
    cluster_steps: bool = False
    # Page128 cluster CTAs take fixed runs of tiles sized by the host, with
    # partials at slot sequence * cluster_merge + part.
    cluster_runs: bool = False
    # Quantized final output: "fp8" emits OCP FP8 with one FP32 descale per
    # logical query token, "mxfp8" with one E8M0 scale per 32 elements
    # (group-local, no LDS).
    quant_dtype: str | None = None
    # With quant_dtype, False drops the BF16/FP16 store of the final output.
    store_output: bool = True
    # MXFP4 without a plan: ``work`` holds context lengths, CTA s runs sequence
    # s whole and stores its final rows.
    plan_free: bool = False
    # MXFP4 partials: plan slots a CTA may run (2: adjacent tiles fuse).
    fuse_tasks: int = 1
    # MXFP4 cluster merges: each wave stores its own partial (slot NWARP p +
    # wave of CTA p) for the cluster merge, instead of the CTA merging its
    # waves through LDS first.
    wave_partials: bool = False
    # MXFP4 64-row CTAs: wave 2 g + p owns M-tiles 2 g, 2 g + 1 and the 64
    # tokens [64 p, +64) of each page; partners (0, p) and (1, p) dequantize
    # half the dims each and swap them through LDS.
    wave_pairs: bool = False
    # MXFP4 decode CTAs of one M-tile: wave w scores its own 64 tokens but
    # dequantizes dim block w of all 256 and runs its PV against every wave's
    # P, exchanged through LDS each tile; no merge of the waves' outputs.
    wave_dims: bool = False
    # With fuse_tasks 2, CTAs of this size resident at once
    # (mxfp4_gfx1250_resident_ctas): a CTA runs two slots only when the
    # plan's live tasks need more CTAs than this.
    resident_ctas: int = 0
    causal: bool = True

    WAVE = 32
    NWARP = 4
    BLOCK_THREADS = NWARP * WAVE
    FP8_MAX = 448.0
    # MXFP4 merge scratch: per wave and M-tile a [16 rows][MXFP4_O_STRIDE] f32
    # output tile (the row pad keeps the lane-per-row b128 stores bank-conflict
    # free), then per-wave row maxima and sums.
    MXFP4_O_STRIDE = 132
    MXFP4_O_BYTES = 16 * MXFP4_O_STRIDE * 4

    @property
    def mxfp4(self):
        return self.compute_dtype == "mxfp4"

    @property
    def merged_output(self):
        # Tasks of multi-partition sequences merge partials in the tile kernel.
        return self.merge_partitions or self.cluster_merge > 0

    @property
    def bf16_packed(self):
        # Page16 gathers one vector-8 page per wave. Page128 keeps resident
        # Q/accumulator registers bounded and two pages within LDS.
        return (
            self.bf16
            and self.trans_v
            and self.head_dim in (64, 128, 256)
            and (
                self.block_size == 16
                or (
                    self.block_size == 128 and (self.head_dim <= 128 or self.rows <= 32)
                )
            )
        )

    @property
    def bf16_page16_packed(self):
        return self.bf16_packed and self.block_size == 16

    @property
    def bf16_page128_packed(self):
        return self.bf16_packed and self.block_size == 128

    @property
    def page16_wide(self):
        # One FP8 D128 query tile over page16 caches stages two pages per wave,
        # halving the softmax exchanges per token.
        return (
            not self.narrow_fp8_page16
            and self.packed_lds
            and self.block_size == 16
            and self.head_dim == 128
            and self.m_tiles == 1
            and self.sliding_window == 0
        )

    @property
    def page128_pair(self):
        # One D128 FP8 query tile over page128 caches on a small grid stages
        # two pages per softmax step.
        return (
            self.wide_fp8_page128
            and self.packed_lds
            and self.block_size == 128
            and self.head_dim == 128
            and self.m_tiles == 1
            and self.sliding_window == 0
        )

    @property
    def bf16_page128_pair(self):
        # One D128 BF16 query tile over page128 caches on a one-CTA-per-CU
        # grid stages two pages per softmax step.
        return (
            self.wide_bf16_page128
            and self.bf16_page128_packed
            and self.head_dim == 128
            and self.m_tiles == 1
            and self.sliding_window == 0
        )

    @property
    def early_second_stage(self):
        # On latency-bound grids, double-buffered page16 steps issue the second
        # stage in the prologue: short sparse tasks overlap both copies. Fuller
        # grids and page128 pairs lose more to the earlier copy than they gain.
        return (
            self.latency_grid
            and self.block_size == 16
            and self.use_tdm
            and self.buffers == 2
            and (self.packed_lds or self.bf16_page16_packed)
        )

    @property
    def stage_tdm_ops(self):
        # TDM copies one wave issues for a whole stage; partial stages issue
        # at least as many.
        if self.page16_wide:
            return 2 * self.page16_pages
        if self.page128_pair:
            return 4
        if self.bf16_page16_packed:
            return 2 * (self.TOKENS // 64)
        return 2

    @property
    def stage_async_ops(self):
        # Asynchronous scale copies a wave issues for a whole stage (wave 0
        # alone for page128; others issue none). Partial stages issue none.
        if not self.per_token_kv:
            return 0
        if self.page128_pair:
            return 4
        return 2

    @property
    def page16_pages(self):
        # page16 pages each wave stages per softmax step (four lost accuracy
        # for no consistent gain).
        return 2

    @property
    def TOKENS(self):
        # Page-sized transfers amortize page/scale staging and softmax exchange.
        # Windowed rows retain 64-token normalization for FP8 accuracy.
        if self.page16_wide:
            return 64 * self.page16_pages
        if self.page128_pair or self.bf16_page128_pair:
            return 256
        if (
            self.bf16_page16_packed
            and self.wide_bf16_page128
            and self.head_dim == 128
            and self.m_tiles == 1
            and self.sliding_window == 0
        ):
            # One-CTA-per-CU grids stage four BF16 page16 pages per wave.
            return 256
        return (
            128
            if self.bf16_page128_packed
            or self.page16_wide
            or (
                self.bf16_page16_packed
                and self.wide_bf16_page16
                and self.head_dim == 128
                and self.m_tiles == 1
                and self.sliding_window == 0
            )
            or (
                self.packed_lds
                and self.head_dim in (128, 256)
                and self.block_size >= 128
                and self.sliding_window == 0
            )
            else 64
        )

    @property
    def quant_output(self):
        return self.quant_dtype is not None

    @property
    def quant_mx(self):
        return self.quant_dtype == "mxfp8"

    @property
    def nvfp4(self):
        return self.compute_dtype == "nvfp4"

    @property
    def bf16(self):
        return self.compute_dtype == "bf16"

    @property
    def elem_bytes(self):
        return 2 if self.bf16 else 1

    @property
    def chunk(self):
        return 16 // self.elem_bytes

    @property
    def kv_dtype(self):
        return fx.BFloat16 if self.bf16 else fx.Float8E4M3FN

    @property
    def rows(self):
        return self.query_length * self.query_group_size // self.query_splits

    @property
    def m_tiles(self):
        # Wave pairs own two M-tiles a pair: four, the last padded if needed.
        return 4 if self.wave_pairs else (self.rows + 15) // 16

    @property
    def q_stride(self):
        return self.head_dim * self.elem_bytes + 16

    @property
    def q_tiles(self):
        # The widest BF16 MTP tile fits by staging one query tile at a time.
        full = self.m_tiles * 16 * self.q_stride
        return (
            1 if full + self.kv_stride + self.p_bytes + 576 > 327680 else self.m_tiles
        )

    @property
    def q_bytes(self):
        return 0 if self.bf16_page128_packed else self.q_tiles * 16 * self.q_stride

    @property
    def fp8_multi_tile(self):
        # Bound resident Q/output fragments: D128 fits four query tiles,
        # D256 fits two. Both reuse K/V operands in their staged LDS layout;
        # page16 and windowed attention retain 64-token chunks.
        # A one-token window does not amortize resident operand setup.
        return (
            self.compute_dtype == "fp8"
            and self.head_dim in (128, 256)
            and self.block_size >= 16
            and self.sliding_window != 1
            and 2 <= self.m_tiles
            and self.m_tiles * self.head_dim <= 512
        )

    @property
    def packed_lds(self):
        # FP8 cache layout is independent of scalar or per-token scales.
        # Each wave gathers 16-token V chunks from either cache layout;
        # page16 has the same byte order with or without the singleton axis.
        # Plain D128/page64 single-M tiles retain the faster padded pipeline.
        # Multiple query tiles reuse packed chunks and K128 WMMA without
        # fetching K/V again for each query tile.
        return (
            self.compute_dtype == "fp8"
            and self.head_dim in (128, 256)
            and self.block_size >= 16
            and (self.m_tiles == 1 or self.fp8_multi_tile)
            and (
                self.trans_v
                or self.head_dim != 128
                or self.block_size != 64
                or self.m_tiles != 1
            )
        )

    @property
    def k_bytes(self):
        if self.bf16_packed:
            return self.TOKENS * self.head_dim * self.elem_bytes
        return self.TOKENS * (self.head_dim if self.packed_lds else self.q_stride)

    @property
    def v_stride(self):
        return self.TOKENS * self.elem_bytes + 16

    @property
    def v_bytes(self):
        if self.bf16_packed:
            return self.TOKENS * self.head_dim * self.elem_bytes
        return self.head_dim * (self.TOKENS if self.packed_lds else self.v_stride)

    @property
    def kv_stride(self):
        return (
            self.k_bytes
            + self.v_bytes
            + (0 if self.bf16_packed else 2 * self.TOKENS * 4)
        )

    @property
    def p_bytes(self):
        return 16 * self.v_stride

    @property
    def causal_rows(self):
        # One query token sees the same keys either way, so it keeps the causal
        # row bound. The wave-pair tiles bound every row causally; longer
        # non-causal blocks keep the shared tiles.
        return self.causal or self.query_length == 1

    @property
    def wave_query_tiles(self):
        # Wave pairs share two query tiles and keep scores, P and output in
        # registers: softmax needs no cross-wave exchange until the pair merge.
        # fp8_multi_tile bounds four query tiles to D128.
        return (
            self.fp8_multi_tile
            and self.m_tiles == self.NWARP
            and self.async_page
            and self.causal_rows
        )

    @property
    def bf16_wave_query_tiles(self):
        # Four query tiles over BF16 page128 caches: wave pairs share two
        # tiles, P stays in registers, and a page needs only its buffer barrier.
        # Packed page128 limits D256 to 32 rows, so this selects D64 and D128.
        return (
            self.bf16_page128_packed and self.m_tiles == self.NWARP and self.causal_rows
        )

    @property
    def async_page(self):
        # Two packed buffers overlap page DMA and asynchronous per-token scale
        # copies with QK/softmax/PV. Windowed tiles keep synchronous staging.
        return self.packed_lds and self.block_size == 128 and self.sliding_window == 0

    @property
    def page16_async_scales(self):
        # Each wave copies one page's contiguous FP32 token scales into LDS.
        return (
            self.packed_lds
            and self.block_size == 16
            and self.per_token_kv
            and self.sliding_window == 0
        )

    @property
    def buffers(self):
        if self.packed_lds:
            # Multi-tile 64-token chunks overlap gathered pages or windowed
            # staging just like the 128-token asynchronous page path.
            return (
                2
                if self.async_page or self.block_size == 16 or self.fp8_multi_tile
                else 1
            )
        return (
            2 if self.q_bytes + 2 * self.kv_stride + self.p_bytes + 576 <= 327680 else 1
        )

    @property
    def p_offset(self):
        return self.q_bytes + self.buffers * self.kv_stride

    @property
    def stats_offset(self):
        if self.nvfp4:
            # Past the wave rings; only the merge's arrival flag lives here.
            return NVFP4_RING * self.NWARP * NVFP4_SLOT_BYTES
        return self.p_offset + self.p_bytes

    @property
    def quant_offset(self):
        # Per-wave maxima of the FP8 output epilogue's gcd(GQA, 16)-row units.
        # No loop stage uses them, so a wave can publish its maxima while
        # others still read P.
        if self.nvfp4:
            # Past the merge's arrival flag: the post-loop wave merge aliases
            # the rings, which other waves may still read.
            return self.stats_offset + 16
        return self.stats_offset + 576

    # Wave dims LDS: 2 buffers x waves x M-tiles of the P operand (32 lanes x 32
    # B), then of the rows' alpha (16 x 4 B), then the rows' final (max, sum).
    def dims_p_offset(self, buf, wave, m):
        return ((buf * self.NWARP + wave) * self.m_tiles + m) * 1024

    def dims_alpha_offset(self, buf, wave, m):
        return (
            2 * self.NWARP * self.m_tiles * 1024
            + ((buf * self.NWARP + wave) * self.m_tiles + m) * 64
        )

    @property
    def dims_stats_offset(self):
        return 2 * self.NWARP * self.m_tiles * (1024 + 64)

    @property
    def mxfp4_stats_offset(self):
        return self.NWARP * self.m_tiles * self.MXFP4_O_BYTES

    @property
    def quant_unit(self):
        # Rows behind one per-wave LDS maximum (a token is
        # query_group_size // quant_unit of them); sizes the maxima region
        # at quant_offset.
        return math.gcd(self.query_group_size, 16)

    @property
    def total_bytes(self):
        if self.mxfp4:
            # Only the wave merge after the tile loop uses LDS: per wave and
            # M-tile the outputs, row maxima and sums, then each wave's four
            # block scales S_b.
            merge = (
                self.mxfp4_stats_offset
                + 2 * self.NWARP * self.m_tiles * 16 * 4
                + self.NWARP * 16
            )
            if self.wave_pairs:
                # Swap area: 2 buffers x 2 halves x 8 dim tiles x 32 lanes x 32 B.
                return max(merge, 2 * 2 * 8 * 32 * 32)
            if self.wave_dims:
                return self.dims_stats_offset + self.NWARP * self.m_tiles * 16 * 8
            return merge
        units = self.m_tiles * 16 // self.quant_unit
        # MXFP8 groups are lane-local: no maxima in LDS.
        per_token = self.quant_output and not self.quant_mx
        return self.quant_offset + (units * self.NWARP * 4 if per_token else 0)

    @property
    def use_tdm(self):
        # Packed FP8 tiles retain the cache layout for TDM transfers. Other
        # per-token D128+ tiles also benefit from scalar address generation.
        # BF16 descriptors fit D64-512; row padding requires a power-of-two
        # interval <= 1024 bytes.
        return (
            (
                self.bf16
                or self.packed_lds
                or (self.per_token_kv and self.head_dim >= 128)
            )
            and self.head_dim * self.elem_bytes <= 1024
            and self.head_dim & (self.head_dim - 1) == 0
        )

    @property
    def q_dtype(self):
        # The output's element type: MXFP4 writes bf16 for e4m3 queries too.
        return fx.BFloat16 if self.query_dtype == "bf16" or self.mxfp4 else fx.Float16
