# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Host-side inputs of the gfx950 Sol^3 attention kernel (MHA v4 mode 4): three-level routing of
each query tile over the KV blocks and, inside the uncertain blocks, over individual keys.
"""

from __future__ import annotations

import functools
from typing import Any, NamedTuple

import torch
import triton

from aiter.ops.triton._triton_kernels.attention.sol3_route import (
    SOL3_CLASSIFY_DECIDE,
    SOL3_CLASSIFY_RISK,
    _sol3_classify_kernel,
    _sol3_cut_kernel,
    _sol3_finalize_kernel,
    _sol3_kstats_kernel,
    _sol3_ratio_kernel,
    _sol3_scan_kernel,
    _sol3_token_kernel,
)
from aiter.ops.triton.attention.sol_attn_pool import POOL_AUX_VARIANCE, sol_attn_pool
from aiter.ops.triton.utils.device_info import get_num_xcds
from aiter.ops.triton.utils.tuned_config_utils import get_tuned_kernel_config

__all__ = ["SOL3_TS_KV", "SOL3_TS_QO", "sol3_prepare"]

# The geometry of the BF16 Sol^3 row. The MXFP6 row pools 128-key blocks.
SOL3_TS_QO = 256
SOL3_TS_KV = 64

_LOG2E = 1.4426950408889634
# The kernel streams the remaining counts in whole pooled tiles of BLOCK_N blocks; smaller test
# blocks keep a 64-column row.
_REMAINING_ROW_QUANTUM = 64
_TOKEN_FALLBACK = triton.Config(
    {"BLOCK_I": 32, "BLOCK_T": 128, "CHUNKS": 8}, num_warps=4
)
_CLASSIFY_FALLBACK = triton.Config(
    {"BLOCK_R": 16, "BLOCK_J": 64, "CHUNKS": 4}, num_warps=4
)
# KV block splits of the pooled-key statistics, and the blocks each split sums at a time.
_KSTATS_SPLITS = 16
_KSTATS_TILE = 16
# The covariance ratio samples every 16th whole KV block, but at least 32 of them where there are:
# the token cut is no closer to the one from every key's score with denser sampling, but drifts
# from it with fewer samples. SPLIT_KEYS is the sampled keys per program.
_RATIO_STRIDE = 16
_RATIO_MIN_SAMPLES = 32
_RATIO_FALLBACK = triton.Config({"BLOCK_I": 64, "SPLIT_KEYS": 512}, num_warps=4)
_FINALIZE_FALLBACK = triton.Config({"BLOCK_B": 128, "SPLIT": 256}, num_warps=2)
# The widest slice of a work item's earlier blocks the finalize kernel sums at a time.
_FINALIZE_PREFIX_TILE = 2048
_CUT_TILE = (8, 32)
_SCAN_TILE = 1024


@functools.cache
def _config(kernel: str, fallback: triton.Config) -> triton.Config:
    return get_tuned_kernel_config("attention", "SOL3_ROUTE", kernel, fallback)


@torch.compiler.assume_constant_result
def _token_tile() -> tuple[int, int, int, int]:
    """(BLOCK_I, BLOCK_T, CHUNKS, num_warps), read eagerly under torch.compile."""
    config = _config("_sol3_token_kernel", _TOKEN_FALLBACK)
    kw = config.kwargs
    return kw["BLOCK_I"], kw["BLOCK_T"], kw["CHUNKS"], config.num_warps


@torch.compiler.assume_constant_result
def _classify_tile() -> tuple[int, int, int, int]:
    """(BLOCK_R, BLOCK_J, CHUNKS, num_warps), read eagerly under torch.compile."""
    config = _config("_sol3_classify_kernel", _CLASSIFY_FALLBACK)
    kw = config.kwargs
    return kw["BLOCK_R"], kw["BLOCK_J"], kw["CHUNKS"], config.num_warps


@torch.compiler.assume_constant_result
def _ratio_tile() -> tuple[int, int, int]:
    """(BLOCK_I, SPLIT_KEYS, num_warps), read eagerly under torch.compile."""
    config = _config("_sol3_ratio_kernel", _RATIO_FALLBACK)
    kw = config.kwargs
    return kw["BLOCK_I"], kw["SPLIT_KEYS"], config.num_warps


@torch.compiler.assume_constant_result
def _num_xcds() -> int:
    """The device's XCD count, read eagerly under torch.compile."""
    return get_num_xcds()


@torch.compiler.assume_constant_result
def _finalize_tile() -> tuple[int, int, int]:
    """(BLOCK_B, SPLIT, num_warps), read eagerly under torch.compile."""
    config = _config("_sol3_finalize_kernel", _FINALIZE_FALLBACK)
    return config.kwargs["BLOCK_B"], config.kwargs["SPLIT"], config.num_warps


def sol3_prepare(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta1: float = 1.9,
    beta2: float = 0.0,
    beta3: float = 1.125,
    softmax_scale: float | None = None,
    BLOCK_M: int = SOL3_TS_QO,
    BLOCK_N: int = SOL3_TS_KV,
    force_block_mask: torch.Tensor | None = None,
    local_band: bool = True,
    token_capacity: int | None = None,
    v_absmax: bool = False,
) -> dict[str, Any]:
    """
    Route Q against K/V for Sol^3 attention and build every kernel input from that routing.

    Each query tile i is summarized by its mean q_i, and each KV block j by its key mean k_j, value
    mean, per-dimension key variance and value spread. With s = softmax_scale * log2(e):

    1. Full: s * q_i . k_j > mu_i + beta1 * sigma_i, where mu_i and sigma_i are the mean and the
       standard deviation of that score over the blocks, from the block means' first two moments.
       The blocks of the local band and of force_block_mask are Full too.
    2. Pure: a block that is not Full and whose risk, the score plus the log of its value mass
       plus its second-order key term, is below the row mean of the risk plus beta2 times its
       standard deviation. Every other block is Mixed.
    3. Inside Mixed blocks, the keys whose score s * bf16(q_i) . k_t exceeds the mean plus beta3
       times the standard deviation over the row's Mixed keys are computed exactly. The mean is
       exact, from the key means. Each Mixed block's score variance is estimated as
       s^2 * sum_d q_id^2 kvar_jd times a per-row ratio for cross-channel key covariance,
       sum_t (bf16(q_i) . (k_t - k_j))^2 / sum_j n_j sum_d q_id^2 kvar_jd over every 16th
       whole block, or more densely to sample at least 32 blocks.

    The kernel computes Full blocks and the selected keys exactly, and adds one pooled key per
    other block, weighted by the number of its keys not computed exactly.

    q: (batch, seqlen_q, nheads_q, d) BF16. k, v: (batch, seqlen_k, nheads_kv, d) BF16, with
        nheads_q a multiple of nheads_kv and d a power of two.
    beta1, beta2, beta3: the thresholds above, in standard deviations.
    softmax_scale: the kernel's score scale, d ** -0.5 by default. Levels 1 and 3 do not depend on
        it, but the risk does.
    BLOCK_M, BLOCK_N: the (q_tile, kv_tile) of the row that will run. BLOCK_N is the pooling block.
    force_block_mask: bool, broadcastable to (batch, nheads_q, num_q_tiles, num_kv_blocks). These
        blocks are Full whatever the routing selects.
    local_band: make the blocks near each query tile's diagonal Full. Turn it off for attention
        between unrelated sequences.
    token_capacity: the number of key ids the token table holds, batch * nheads_q * num_q_tiles *
        seqlen_k // 8 by default; on Wan 2.2 the routing selects 3 to 7% of the keys. A work item
        whose keys do not fit gets its Mixed blocks that have a selected key computed as Full
        instead, so the result stays correct but slower.
    v_absmax: also return V's per-block channel |max|, taken while pooling V, for
        quantize_v_mxfp6_fp6_p_fp8_e8m0.

    Returns a dict with:
        mean_k, mean_v: BF16 (batch, num_kv_blocks, nheads_kv, d) pooled K/V, contiguous.
        kv_block_indices, lut_start, lut_count: int32 ragged LUT of the Full blocks. Work item
            w's span starts at w * num_kv_blocks; only the spans are meaningful.
        block_remaining: uint8 (num_work_items, remaining_Ds), each block's number of keys that
            are not computed exactly, 0 past num_kv_blocks.
        token_ids, token_start, token_count: int32 selected key ids per work item. token_ids
            holds token_capacity entries; only the spans are meaningful.
        full_mask, mixed_mask: bool (batch, nheads_q, num_q_tiles, num_kv_blocks), the final
            routing, for reference comparisons.
        token_overflow: int32 scalar tensor, the number of work items over the token capacity.
        num_q_tiles, num_kv_blocks, remaining_Ds, token_capacity: Python ints.
        v_absmax: fp32 (batch * nheads_kv, num_kv_blocks, d) with v_absmax, else None.

    Work items are indexed (b * nheads_q + h) * num_q_tiles + q_tile throughout. Every output
    shape depends only on the input shapes, so this is traceable under
    torch.compile(fullgraph=True), where it runs as the custom op aiter::sol3_prepare. Inductor
    would recompile the routing kernels without tt.pointer_range=32 on their pointers, which on
    AMD loses the buffer loads and costs about 0.1 ms per call on Wan 2.2.
    """
    _check_inputs(q, k, v, BLOCK_N, force_block_mask)
    geometry = _geometry(q, k, BLOCK_M, BLOCK_N, token_capacity)
    if not 0 < geometry.token_capacity < 2**31:
        raise ValueError(
            f"token_capacity must be in [1, 2**31), got {geometry.token_capacity}"
        )
    args = (
        q,
        k,
        v,
        beta1,
        beta2,
        beta3,
        softmax_scale,
        BLOCK_M,
        BLOCK_N,
        force_block_mask,
        local_band,
        token_capacity,
        v_absmax,
    )
    if not torch.compiler.is_compiling():
        return _sol3_prepare(*args)
    plan = dict(zip(_PLAN_TENSORS, _sol3_prepare_op(*args)))
    if not v_absmax:
        plan["v_absmax"] = None
    plan.update(
        num_q_tiles=geometry.num_q_tiles,
        num_kv_blocks=geometry.num_kv_blocks,
        remaining_Ds=geometry.remaining_Ds,
        token_capacity=geometry.token_capacity,
    )
    return plan


# The plan's tensors in the order aiter::sol3_prepare returns them.
_PLAN_TENSORS = (
    "mean_k",
    "mean_v",
    "kv_block_indices",
    "lut_start",
    "lut_count",
    "block_remaining",
    "token_ids",
    "token_start",
    "token_count",
    "full_mask",
    "mixed_mask",
    "token_overflow",
    "v_absmax",
)


class _Geometry(NamedTuple):
    num_q_tiles: int
    num_kv_blocks: int
    num_items: int
    remaining_Ds: int
    token_capacity: int


def _geometry(
    q: torch.Tensor,
    k: torch.Tensor,
    BLOCK_M: int,
    BLOCK_N: int,
    token_capacity: int | None,
) -> _Geometry:
    batch, seqlen_q, nhead_q, _ = q.shape
    seqlen_k = k.shape[1]
    num_q_tiles = triton.cdiv(seqlen_q, BLOCK_M)
    num_kv_blocks = triton.cdiv(seqlen_k, BLOCK_N)
    num_items = batch * nhead_q * num_q_tiles
    quantum = max(_REMAINING_ROW_QUANTUM, BLOCK_N)
    if token_capacity is None:
        token_capacity = max(1, num_items * seqlen_k // 8)
    return _Geometry(
        num_q_tiles,
        num_kv_blocks,
        num_items,
        quantum * triton.cdiv(num_kv_blocks, quantum),
        token_capacity,
    )


def _check_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    BLOCK_N: int,
    force_block_mask: torch.Tensor | None,
) -> None:
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("q, k and v must be 4D (batch, seqlen, nheads, d)")
    if (
        q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
    ):
        raise ValueError("sol3_prepare takes BF16 q, k and v")
    batch, _, nhead_q, head_dim = q.shape
    nhead_kv = k.shape[2]
    if k.shape[0] != batch or v.shape[:3] != k.shape[:3] or k.shape[3] != head_dim:
        raise ValueError(
            "k and v must share (batch, seqlen_k, nheads_kv) and q's head dim"
        )
    if nhead_q % nhead_kv != 0:
        raise ValueError("nheads_q must be a multiple of nheads_kv")
    if head_dim & (head_dim - 1):
        raise ValueError(f"sol3_prepare needs a power-of-two head dim, got {head_dim}")
    if BLOCK_N not in (16, 32, 64, 128):
        raise ValueError(f"BLOCK_N must be 16, 32, 64 or 128, got {BLOCK_N}")
    if k.stride(3) != 1:
        raise ValueError("k must have a contiguous last dimension")
    if force_block_mask is not None and force_block_mask.dtype != torch.bool:
        raise ValueError(f"force_block_mask must be bool, got {force_block_mask.dtype}")


def _sol3_prepare(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta1: float,
    beta2: float,
    beta3: float,
    softmax_scale: float | None,
    BLOCK_M: int,
    BLOCK_N: int,
    force_block_mask: torch.Tensor | None,
    local_band: bool,
    token_capacity: int | None,
    v_absmax: bool,
) -> dict[str, Any]:
    batch, _, nhead_q, head_dim = q.shape
    seqlen_k, nhead_kv = k.shape[1], k.shape[2]
    num_q_tiles, num_kv_blocks, num_items, remaining_Ds, token_capacity = _geometry(
        q, k, BLOCK_M, BLOCK_N, token_capacity
    )
    rows = nhead_q // nhead_kv * num_q_tiles
    if softmax_scale is None:
        softmax_scale = head_dim**-0.5
    s2 = softmax_scale * _LOG2E
    dev = q.device

    k_mean, k_var = sol_attn_pool(
        k, BLOCK_N, torch.float32, aux=POOL_AUX_VARIANCE, aux_dtype=torch.float32
    )
    v_block_absmax = (
        torch.empty(
            (batch * nhead_kv, num_kv_blocks, head_dim), dtype=torch.float32, device=dev
        )
        if v_absmax
        else None
    )
    v_mean, v_var = sol_attn_pool(
        v,
        BLOCK_N,
        torch.bfloat16,
        aux=POOL_AUX_VARIANCE,
        aux_dtype=torch.float32,
        absmax=v_block_absmax,
    )
    q_mean, _ = sol_attn_pool(q, BLOCK_M, torch.float32)

    ratio_i, ratio_keys, ratio_warps = _ratio_tile()
    sampled_per_split = max(1, ratio_keys // BLOCK_N)
    whole_blocks = seqlen_k // BLOCK_N
    sample_stride = min(_RATIO_STRIDE, max(1, whole_blocks // _RATIO_MIN_SAMPLES))
    num_sampled = triton.cdiv(whole_blocks, sample_stride)
    ratio_splits = max(1, triton.cdiv(num_sampled, sampled_per_split))
    ratio = torch.empty((num_items, ratio_splits, 2), dtype=torch.float32, device=dev)
    _sol3_ratio_kernel[(triton.cdiv(rows, ratio_i), ratio_splits, batch * nhead_kv)](
        q_mean,
        k,
        k_mean,
        k_var,
        ratio,
        num_q_tiles,
        rows,
        nhead_q,
        nhead_kv,
        sample_stride,
        num_sampled,
        sampled_per_split,
        ratio_splits,
        q_mean.stride(0),
        q_mean.stride(1),
        q_mean.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k_mean.stride(0),
        k_mean.stride(1),
        k_mean.stride(2),
        BLOCK_I=ratio_i,
        BLOCK_N=BLOCK_N,
        HEAD_DIM=head_dim,
        num_warps=ratio_warps,
    )

    full = torch.empty((num_items, num_kv_blocks), dtype=torch.bool, device=dev)
    mixed = torch.empty_like(full)
    shift = torch.empty(num_items, dtype=torch.float32, device=dev)
    qbar = torch.empty((num_items, head_dim), dtype=torch.bfloat16, device=dev)
    if force_block_mask is not None:
        forced = force_block_mask.expand(
            batch, nhead_q, num_q_tiles, num_kv_blocks
        ).contiguous()
    else:
        forced = full
    splits = min(_KSTATS_SPLITS, num_kv_blocks)
    part = torch.empty(
        (batch * nhead_kv, splits, 4, head_dim), dtype=torch.float32, device=dev
    )
    _sol3_kstats_kernel[(batch * nhead_kv, splits)](
        k_mean,
        k_var,
        v_var,
        part,
        seqlen_k,
        num_kv_blocks,
        triton.cdiv(num_kv_blocks, splits),
        splits,
        nhead_kv,
        k_mean.stride(0),
        k_mean.stride(1),
        k_mean.stride(2),
        BLOCK_N=BLOCK_N,
        BLOCK_J=_KSTATS_TILE,
        HEAD_DIM=head_dim,
    )

    block_r, block_j, classify_chunks, classify_warps = _classify_tile()
    classify_spans = triton.cdiv(num_kv_blocks, block_j * classify_chunks)
    use_beta2 = beta2 != 0.0
    risk = torch.empty(
        (num_items, classify_spans if use_beta2 else 1, 2),
        dtype=torch.float32,
        device=dev,
    )
    stats = torch.empty((num_items, classify_spans, 3), dtype=torch.float32, device=dev)

    classify_groups = triton.cdiv(rows, block_r)
    classify_programs = classify_groups * classify_spans * batch * nhead_kv
    num_xcds = _num_xcds()

    def classify(pass_id):
        _sol3_classify_kernel[(classify_programs,)](
            q_mean,
            k_mean,
            k_var,
            v_var,
            part,
            risk,
            forced,
            full,
            mixed,
            shift,
            qbar,
            ratio,
            stats,
            seqlen_k,
            num_q_tiles,
            num_kv_blocks,
            splits,
            classify_spans,
            ratio_splits,
            rows,
            nhead_q,
            nhead_kv,
            q_mean.stride(0),
            q_mean.stride(1),
            q_mean.stride(2),
            k_mean.stride(0),
            k_mean.stride(1),
            k_mean.stride(2),
            classify_groups,
            classify_programs,
            s2,
            0.5 * softmax_scale * softmax_scale * _LOG2E,
            beta1,
            beta2,
            PASS=pass_id,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            LOCAL_BAND=local_band,
            HAS_FORCE=force_block_mask is not None,
            USE_BETA2=use_beta2,
            BLOCK_R=block_r,
            BLOCK_J=block_j,
            CHUNKS=classify_chunks,
            HEAD_DIM=head_dim,
            NUM_XCDS=num_xcds,
            num_warps=classify_warps,
        )

    if use_beta2:
        classify(SOL3_CLASSIFY_RISK)
    classify(SOL3_CLASSIFY_DECIDE)

    block_i, block_t, chunks, num_warps = _token_tile()
    if block_t < BLOCK_N:
        # A tile tuned for smaller blocks covers the same keys a span in fewer, wider steps.
        chunks = max(1, chunks * block_t // BLOCK_N)
        block_t = BLOCK_N
    if block_t % BLOCK_N:
        raise ValueError(
            f"token tile {block_t} is not a whole number of {BLOCK_N}-key blocks"
        )
    # A second stage's key prefetch costs a 128-key tile more occupancy than it hides.
    token_stages = 1 if block_t >= 128 else 2
    num_spans = triton.cdiv(seqlen_k, block_t * chunks)
    counts = torch.empty((num_items, num_kv_blocks), dtype=torch.int32, device=dev)
    bits = torch.empty(
        (num_items, num_kv_blocks, max(2, BLOCK_N // 32)), dtype=torch.int32, device=dev
    )
    cut = torch.empty(num_items, dtype=torch.float32, device=dev)
    token_ids = torch.empty(token_capacity, dtype=torch.int32, device=dev)
    token_groups = triton.cdiv(rows, block_i)
    token_programs = token_groups * num_spans * batch * nhead_kv

    # Classify sums the block scores about the row's mean block score, which keeps the sum of
    # squares from cancelling for a row whose scores sit far from zero.
    cut_w, cut_s = _CUT_TILE
    _sol3_cut_kernel[(triton.cdiv(num_items, cut_w),)](
        stats,
        shift,
        cut,
        num_items,
        classify_spans,
        beta3,
        BLOCK_W=cut_w,
        BLOCK_S=cut_s,
    )
    _sol3_token_kernel[(token_programs,)](
        qbar,
        k,
        mixed,
        cut,
        counts,
        bits,
        seqlen_k,
        rows,
        num_kv_blocks,
        num_spans,
        nhead_kv,
        token_groups,
        token_programs,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        s2,
        BLOCK_I=block_i,
        BLOCK_T=block_t,
        CHUNKS=chunks,
        BLOCK_N=BLOCK_N,
        HEAD_DIM=head_dim,
        NUM_XCDS=num_xcds,
        num_warps=num_warps,
        num_stages=token_stages,
    )

    total = counts.sum(dim=-1, dtype=torch.int32)
    token_count = torch.empty(num_items, dtype=torch.int32, device=dev)
    token_start = torch.empty_like(token_count)
    token_overflow = torch.empty((), dtype=torch.int32, device=dev)
    _sol3_scan_kernel[(1,)](
        total,
        token_count,
        token_start,
        token_overflow,
        num_items,
        token_capacity,
        BLOCK_W=_SCAN_TILE,
    )

    block_remaining = torch.empty(
        (num_items, remaining_Ds), dtype=torch.uint8, device=dev
    )
    kv_block_indices = torch.empty(
        num_items * num_kv_blocks, dtype=torch.int32, device=dev
    )
    lut_start = torch.empty(num_items, dtype=torch.int32, device=dev)
    lut_count = torch.empty_like(lut_start)
    block_b, split, finalize_warps = _finalize_tile()
    split_blocks = min(split, remaining_Ds)
    block_b = min(block_b, split_blocks)
    if split_blocks % block_b:
        raise ValueError(
            f"finalize split {split_blocks} is not a whole number of {block_b}-block tiles"
        )
    _sol3_finalize_kernel[(num_items, triton.cdiv(remaining_Ds, split_blocks))](
        counts,
        bits,
        total,
        token_start,
        token_count,
        full,
        mixed,
        block_remaining,
        token_ids,
        kv_block_indices,
        lut_start,
        lut_count,
        seqlen_k,
        num_kv_blocks,
        remaining_Ds,
        split_blocks,
        BLOCK_B=block_b,
        BLOCK_N=BLOCK_N,
        BLOCK_P=min(triton.next_power_of_2(num_kv_blocks), _FINALIZE_PREFIX_TILE),
        num_warps=finalize_warps,
    )

    return {
        "mean_k": k_mean.to(torch.bfloat16),
        "mean_v": v_mean,
        "kv_block_indices": kv_block_indices,
        "lut_start": lut_start,
        "lut_count": lut_count,
        "block_remaining": block_remaining,
        "token_ids": token_ids,
        "token_start": token_start,
        "token_count": token_count,
        "full_mask": full.view(batch, nhead_q, num_q_tiles, num_kv_blocks),
        "mixed_mask": mixed.view(batch, nhead_q, num_q_tiles, num_kv_blocks),
        "token_overflow": token_overflow,
        "num_q_tiles": num_q_tiles,
        "num_kv_blocks": num_kv_blocks,
        "remaining_Ds": remaining_Ds,
        "token_capacity": token_capacity,
        "v_absmax": v_block_absmax,
    }


@torch.library.custom_op(
    "aiter::sol3_prepare",
    mutates_args=(),
    schema="(Tensor q, Tensor k, Tensor v, float beta1, float beta2, float beta3, "
    "float? softmax_scale, int BLOCK_M, int BLOCK_N, Tensor? force_block_mask, "
    "bool local_band, int? token_capacity, bool v_absmax) -> Tensor[]",
)
def _sol3_prepare_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta1: float,
    beta2: float,
    beta3: float,
    softmax_scale: float | None,
    BLOCK_M: int,
    BLOCK_N: int,
    force_block_mask: torch.Tensor | None,
    local_band: bool,
    token_capacity: int | None,
    v_absmax: bool,
) -> list[torch.Tensor]:
    """_sol3_prepare's tensors in _PLAN_TENSORS order, an empty v_absmax standing for None."""
    plan = _sol3_prepare(
        q,
        k,
        v,
        beta1,
        beta2,
        beta3,
        softmax_scale,
        BLOCK_M,
        BLOCK_N,
        force_block_mask,
        local_band,
        token_capacity,
        v_absmax,
    )
    if plan["v_absmax"] is None:
        plan["v_absmax"] = q.new_empty(0, dtype=torch.float32)
    return [plan[name] for name in _PLAN_TENSORS]


@_sol3_prepare_op.register_fake
def _sol3_prepare_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta1: float,
    beta2: float,
    beta3: float,
    softmax_scale: float | None,
    BLOCK_M: int,
    BLOCK_N: int,
    force_block_mask: torch.Tensor | None,
    local_band: bool,
    token_capacity: int | None,
    v_absmax: bool,
) -> list[torch.Tensor]:
    batch, _, nhead_q, head_dim = q.shape
    nhead_kv = k.shape[2]
    num_q_tiles, num_kv_blocks, num_items, remaining_Ds, token_capacity = _geometry(
        q, k, BLOCK_M, BLOCK_N, token_capacity
    )
    pooled = (batch, num_kv_blocks, nhead_kv, head_dim)
    mask = (batch, nhead_q, num_q_tiles, num_kv_blocks)
    per_item = lambda: q.new_empty(num_items, dtype=torch.int32)
    absmax = (batch * nhead_kv, num_kv_blocks, head_dim) if v_absmax else (0,)
    return [
        q.new_empty(pooled, dtype=torch.bfloat16),
        q.new_empty(pooled, dtype=torch.bfloat16),
        q.new_empty(num_items * num_kv_blocks, dtype=torch.int32),
        per_item(),
        per_item(),
        q.new_empty((num_items, remaining_Ds), dtype=torch.uint8),
        q.new_empty(token_capacity, dtype=torch.int32),
        per_item(),
        per_item(),
        q.new_empty(mask, dtype=torch.bool),
        q.new_empty(mask, dtype=torch.bool),
        q.new_empty((), dtype=torch.int32),
        q.new_empty(absmax, dtype=torch.float32),
    ]
