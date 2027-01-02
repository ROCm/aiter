# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

# user interface

import functools
import math
import os
from typing import NamedTuple

import torch
import triton
import triton.language as tl

import aiter
from aiter import dtypes
from aiter.jit.core import is_experimental_enabled
from aiter.jit.utils.asm_guard import require_gfx1250_asm
from aiter.jit.utils.chip_info import get_cu_num, get_gfx, get_gfx_runtime
from aiter.ops.asm.asm_utils import get_gfx_from_device
from aiter.ops.asm.mla_decode_v4 import (
    is_mla_v4_fused_eligible,
    mla_decode_v4_asm,
    mla_decode_v4_fused_asm_gfx1250,
    mla_decode_v4_ps_asm,
    mla_v4_fused_slot_f32,
)
from aiter.ops.attention import (
    _mla_decode_launch_plan,
    _MlaBackendId,
    _MlaHeadPlanKind,
    mla_ps64_qh128_fp8_asm_fwd,
)
from aiter.plugin import route as _route

_FLYDSL_MLA_REDUCE_TARGET_GFX = ("gfx942", "gfx950")
_FLYDSL_MLA_REDUCE_TARGET_H = 16
_FLYDSL_MLA_REDUCE_TARGET_DV = 512


def _flydsl_mla_reduce_supported(
    partial_output: torch.Tensor,
    partial_lse: torch.Tensor,
    final_output: torch.Tensor,
    max_seqlen_q: int,
    num_kv_splits: int,
) -> bool:
    """Whether a single-token decode reduction is within FlyDSL's scope."""
    if (
        get_gfx() not in _FLYDSL_MLA_REDUCE_TARGET_GFX
        or isinstance(max_seqlen_q, bool)
        or max_seqlen_q != 1
    ):
        return False
    tensors = (partial_output, partial_lse, final_output)
    if not all(
        isinstance(tensor, torch.Tensor) and tensor.is_contiguous()
        for tensor in tensors
    ):
        return False
    if (
        partial_output.dtype != dtypes.fp32
        or partial_lse.dtype != dtypes.fp32
        or partial_output.device != final_output.device
        or partial_lse.device != final_output.device
    ):
        return False
    if (
        partial_output.ndim != 4
        or partial_output.size(1) != 1
        or partial_lse.ndim != 4
        or tuple(partial_lse.shape)
        != (
            partial_output.size(0),
            1,
            partial_output.size(-2),
            1,
        )
    ):
        return False
    if final_output.ndim != 3:
        return False
    if (
        partial_output.size(-2) != _FLYDSL_MLA_REDUCE_TARGET_H
        or partial_output.size(-1) != _FLYDSL_MLA_REDUCE_TARGET_DV
        or tuple(final_output.shape[1:])
        != (_FLYDSL_MLA_REDUCE_TARGET_H, _FLYDSL_MLA_REDUCE_TARGET_DV)
    ):
        return False
    if final_output.dtype not in (dtypes.bf16, dtypes.fp16):
        return False
    return (
        isinstance(num_kv_splits, int)
        and not isinstance(num_kv_splits, bool)
        and (num_kv_splits == 0 or num_kv_splits <= get_cu_num())
    )


def _flydsl_qh64_bf16_decode_plan(
    q,
    kv_buffer,
    o,
    kv_indptr,
    kv_indices,
    max_seqlen_q,
    page_size,
    nhead_kv,
    q_scale,
    kv_scale,
    return_logits,
    cp_world_size,
    g_kv_indptr,
) -> int:
    """Number of FlyDSL CTAs per sequence, or zero to keep the existing path.

    The kernel takes one query per batch. With max_seqlen_q == 1, total_q == B
    means that every batch has exactly one query, so the check needs no read of
    qo_indptr on the host.
    """
    if (
        get_gfx_runtime() != "gfx950"
        or isinstance(max_seqlen_q, bool)
        or max_seqlen_q != 1
        or page_size != 1
        or nhead_kv != 1
        or return_logits
        or q_scale is not None
        or kv_scale is not None
        or cp_world_size != 1
        or g_kv_indptr is not None
    ):
        return 0
    if q.dtype != dtypes.bf16 or kv_buffer.dtype != dtypes.bf16:
        return 0
    if q.ndim != 3 or kv_buffer.ndim != 4 or o.ndim != 3:
        return 0
    batch = kv_indptr.numel() - 1
    qk_dim = q.shape[-1]
    if not (
        qk_dim in (512, 576)
        and tuple(q.shape) == (batch, 64, qk_dim)
        and tuple(kv_buffer.shape[1:]) == (1, 1, qk_dim)
        and tuple(o.shape) == (batch, 64, 512)
        and o.dtype == dtypes.bf16
        and kv_indptr.ndim == kv_indices.ndim == 1
        and kv_indptr.dtype == dtypes.i32
        and kv_indices.dtype == dtypes.i32
        and kv_indptr.is_contiguous()
        and kv_indices.is_contiguous()
        and q.is_contiguous()
        and kv_buffer.is_contiguous()
        and o.is_contiguous()
    ):
        return 0
    return _flydsl_qh64_num_splits(batch, kv_indices.numel(), qk_dim)


# (max mean KV capacity, min batch) for one CTA per 576-wide sequence.
# Above 2048, skewed lengths make this path slower than split-KV ASM.
_FLYDSL_QH64_MIN_BATCH = ((256, 1), (512, 16), (1024, 64), (2048, 128))


def _flydsl_qh64_num_splits(batch: int, kv_capacity: int, qk_dim: int) -> int:
    """Use only host-visible capacity. Actual lengths are read on each replay."""
    if batch <= 0:
        return 0
    # MI355X, including the merge: at KV 640, 8 splits help tiny batches;
    # 4 keep the grid within 256 CUs up to B=63. At KV 512 the merge
    # outweighs the gain past B=32. Keep the original long-KV ASM policy.
    min_kv = 512 if batch <= 32 else 640
    if (
        batch < 64
        and kv_capacity >= min_kv * batch
        and (qk_dim == 512 or kv_capacity <= 1024 * batch)
    ):
        return 8 if batch <= 8 else 4
    # The ASM backend requires 576-wide rows. Never send native 512 to it
    # because a length falls outside a performance tuning table.
    if qk_dim == 512:
        return 1
    for max_kv, min_batch in _FLYDSL_QH64_MIN_BATCH:
        if kv_capacity <= max_kv * batch and batch >= min_batch:
            return 1
    return 0


def _flydsl_mla_reduce_enabled() -> bool:
    """Opt-in gate for the FlyDSL MLA reduce port.

    Default behavior is unchanged: production calls the HIP ``aiter.mla_reduce_v1``.
    Set ``AITER_MLA_REDUCE_FLYDSL=1`` to route through the FlyDSL port instead.
    The opt-in scope is H=16, Dv=512 single-token decode. MTP decode and prefill
    use the HIP path; the latter is routed directly by its caller rather than
    inferred from ``max_seqlen_q``. Calls outside the permitted ABI and shape scope
    use the HIP path.
    Not memoized, so the env var can be toggled at runtime.
    """
    from flydsl.utils.env import EnvManager, OptBool

    class _Env(EnvManager):
        enabled = OptBool(False, env_var="AITER_MLA_REDUCE_FLYDSL")

    return bool(_Env().enabled)


def _mla_decode_reduce_v1_dispatch(
    partial_output,
    partial_lse,
    reduce_indptr,
    reduce_final_map,
    reduce_partial_map,
    max_seqlen_q,
    num_kv_splits,
    final_output,
    final_lse,
):
    """Dispatch a decode MLA reduction to HIP (default) or FlyDSL (opt-in).

    Signature mirrors ``aiter.mla_reduce_v1`` (num_kv_splits at slot 7, between
    max_seqlen_q and final_output) so it is a drop-in swap. The HIP kernel uses
    max(SM_count, num_kv_splits); 0 means "auto" (SM_count). FlyDSL derives its
    regular launch grid from num_cu + CSR width and uses num_kv_splits as the
    split-K engagement budget.

    The FlyDSL device-adaptive split-K gate (``actual_max_splits`` = the true
    ``max_t(n_splits)`` over active tiles) is resolved inside the FlyDSL wrapper
    from ``reduce_indptr`` via a capture-safe warmup cache, so this seam does not
    thread it. The HIP path ignores it entirely.
    """
    if _flydsl_mla_reduce_enabled() and _flydsl_mla_reduce_supported(
        partial_output,
        partial_lse,
        final_output,
        max_seqlen_q,
        num_kv_splits,
    ):
        from aiter.ops.flydsl import flydsl_mla_reduce_v1

        flydsl_mla_reduce_v1(
            partial_output.view(partial_output.size(0), *partial_output.shape[-2:]),
            partial_lse.view(partial_lse.size(0), -1),
            reduce_indptr,
            reduce_final_map,
            reduce_partial_map,
            max_seqlen_q,
            final_output,
            final_lse,
            num_kv_splits=num_kv_splits,
        )
        return
    aiter.mla_reduce_v1(
        partial_output,
        partial_lse,
        reduce_indptr,
        reduce_final_map,
        reduce_partial_map,
        max_seqlen_q,
        num_kv_splits,
        final_output,
        final_lse,
    )


@triton.jit(do_not_specialize=["BATCH_NUM"])
def _fwd_kernel_stage2_asm(
    Mid_O,
    Mid_lse,
    O,
    Final_lse,
    qo_indptr,
    kv_indptr,
    kv_last_page_lens,
    num_kv_splits_indptr,
    valid_split_count,
    stride_mid_ob: tl.int64,
    stride_mid_oh: tl.int64,
    stride_mid_os: tl.int64,
    stride_obs: tl.int64,
    stride_oh: tl.int64,
    stride_lse_bs: tl.int64,
    page_size: tl.constexpr,
    KV_INDPTR_IS_PAGE_LEVEL: tl.constexpr,
    MAYBE_FINAL_OUT: tl.constexpr,
    HAS_FINAL_LSE: tl.constexpr,
    USE_VALID_SPLIT_COUNT_REDUCE: tl.constexpr,
    BATCH_NUM,
    BLOCK_DV: tl.constexpr,
    Lv: tl.constexpr,
    mgc: tl.constexpr,
    CAUSAL_PER_QUERY: tl.constexpr = False,
):
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    cur_qo_start = tl.load(qo_indptr + cur_batch)
    cur_qo_end = tl.load(qo_indptr + cur_batch + 1)
    cur_split_start = tl.load(num_kv_splits_indptr + cur_batch)
    cur_split_end = tl.load(num_kv_splits_indptr + cur_batch + 1)
    num_max_kv_splits = tl.load(num_kv_splits_indptr + BATCH_NUM)
    cur_kv_start = tl.load(kv_indptr + cur_batch)
    cur_kv_end = tl.load(kv_indptr + cur_batch + 1)
    cur_kv_seq_len = cur_kv_end - cur_kv_start
    if KV_INDPTR_IS_PAGE_LEVEL:
        cur_kv_page_count = cur_kv_seq_len
        cur_kv_seq_len = tl.where(
            cur_kv_page_count > 0,
            (cur_kv_page_count - 1) * page_size
            + tl.load(kv_last_page_lens + cur_batch),
            0,
        )
    offs_d = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lv

    offs_logic = cur_qo_start * stride_mid_ob + cur_head * stride_mid_oh
    offs_v = offs_logic * Lv + offs_d
    num_valid_kv_splits = tl.minimum(
        cur_split_end - cur_split_start, tl.cdiv(cur_kv_seq_len, mgc)
    )
    if USE_VALID_SPLIT_COUNT_REDUCE:
        num_valid_kv_splits = tl.minimum(
            num_valid_kv_splits, tl.load(valid_split_count + cur_batch)
        )
    FINAL_OUT = MAYBE_FINAL_OUT and num_max_kv_splits == BATCH_NUM

    for cur_qo in range(cur_qo_start, cur_qo_end):
        query_valid_splits = num_valid_kv_splits
        if CAUSAL_PER_QUERY:
            # Bottom-right alignment: all heads of this query share one KV prefix.
            visible_kv = tl.maximum(0, cur_kv_seq_len - cur_qo_end + cur_qo + 1)
            query_valid_splits = tl.minimum(
                query_valid_splits, tl.cdiv(visible_kv, mgc)
            )
        if FINAL_OUT:
            input_ptr = Mid_O.to(tl.pointer_type(O.type.element_ty))
            out = tl.load(
                input_ptr
                + Lv * (cur_qo * stride_mid_os + cur_head * stride_mid_oh)
                + offs_d,
                mask=mask_d,
                other=0.0,
            )
            tl.store(
                O + cur_qo * stride_obs + cur_head * stride_oh + offs_d,
                out,
                mask=mask_d,
            )
        else:
            e_sum = 0.0
            e_max = -float("inf")
            acc = tl.zeros((BLOCK_DV,), dtype=tl.float32)
            for split_kv_id in range(query_valid_splits):
                tv = tl.load(
                    Mid_O + offs_v + split_kv_id * stride_mid_os * Lv,
                    mask=mask_d,
                    other=0.0,
                )
                tlogic = tl.load(Mid_lse + offs_logic + split_kv_id * stride_mid_os)
                n_e_max = tl.maximum(tlogic, e_max)

                old_scale = tl.exp(e_max - n_e_max)
                acc *= old_scale
                exp_logic = tl.exp(tlogic - n_e_max)
                acc += exp_logic * tv

                e_sum = e_sum * old_scale + exp_logic
                e_max = n_e_max
            offs_logic += stride_mid_ob
            offs_v += stride_mid_ob * Lv
            # No valid split (empty sequence): e_sum == 0, define O = 0.
            tl.store(
                O + cur_qo * stride_obs + cur_head * stride_oh + offs_d,
                tl.where(e_sum > 0, acc / e_sum, 0.0),
                mask=mask_d,
            )
            if HAS_FINAL_LSE:
                tl.store(
                    Final_lse + cur_qo * stride_lse_bs + cur_head,
                    e_max + tl.log(e_sum),
                )


@triton.jit
def _fwd_kernel_stage2_dchunk(
    Mid_O,  # [total_q, num_kv_splits, num_heads, Lv] fp32
    Mid_lse,  # [total_q, num_kv_splits, num_heads, 1] fp32
    O,
    qo_indptr,
    kv_indptr,
    num_kv_splits_indptr,
    valid_split_count,
    stride_mid_ob: tl.int64,
    stride_mid_oh: tl.int64,
    stride_mid_os: tl.int64,
    stride_obs: tl.int64,
    stride_oh: tl.int64,
    Lv: tl.constexpr,
    mgc: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    D_CHUNK: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    SHORT_BLOCK: tl.constexpr,
):
    """_fwd_kernel_stage2_asm for v4 nm decode, with Lv split across grid axis
    2 and the splits reduced as one [MAX_SPLITS, D_CHUNK] tile. With at most
    half of them valid (short KV) the extra CTAs cost more than a serial merge:
    chunk 0 merges the row SHORT_BLOCK splits at a time, the rest exit.
    """
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    chunk = tl.program_id(2)

    kv_len = tl.load(kv_indptr + cur_batch + 1) - tl.load(kv_indptr + cur_batch)
    num_valid = tl.minimum(
        tl.load(num_kv_splits_indptr + cur_batch + 1)
        - tl.load(num_kv_splits_indptr + cur_batch),
        tl.cdiv(kv_len, mgc),
    )
    num_valid = tl.minimum(num_valid, tl.load(valid_split_count + cur_batch))
    qo_start = tl.load(qo_indptr + cur_batch)
    qo_end = tl.load(qo_indptr + cur_batch + 1)

    if num_valid > MAX_SPLITS // 2:
        offs_d = chunk * D_CHUNK + tl.arange(0, D_CHUNK)
        mask_d = offs_d < Lv
        splits = tl.arange(0, MAX_SPLITS)
        valid = splits < num_valid
        for cur_qo in range(qo_start, qo_end):
            base = cur_qo * stride_mid_ob + cur_head * stride_mid_oh
            lse = tl.load(
                Mid_lse + base + splits * stride_mid_os,
                mask=valid,
                other=-float("inf"),
            )
            w = tl.where(valid, tl.exp(lse - tl.max(lse, axis=0)), 0.0)
            v = tl.load(
                Mid_O + (base + splits[:, None] * stride_mid_os) * Lv + offs_d[None, :],
                mask=valid[:, None] & mask_d[None, :],
                other=0.0,
            )
            e_sum = tl.sum(w, axis=0)
            acc = tl.where(e_sum > 0, tl.sum(w[:, None] * v, axis=0) / e_sum, 0.0)
            tl.store(
                O + cur_qo * stride_obs + cur_head * stride_oh + offs_d,
                acc,
                mask=mask_d,
            )
    elif chunk == 0:
        offs_d = tl.arange(0, BLOCK_DV)
        mask_d = offs_d < Lv
        for cur_qo in range(qo_start, qo_end):
            base = cur_qo * stride_mid_ob + cur_head * stride_mid_oh
            # Finite, so a split with lse == -inf gets weight 0, not NaN.
            e_max = -3.0e38
            e_sum = 0.0
            acc = tl.zeros([BLOCK_DV], dtype=tl.float32)
            for split_start in range(0, num_valid, SHORT_BLOCK):
                splits = split_start + tl.arange(0, SHORT_BLOCK)
                valid = splits < num_valid
                lse = tl.load(
                    Mid_lse + base + splits * stride_mid_os,
                    mask=valid,
                    other=-float("inf"),
                )
                v = tl.load(
                    Mid_O
                    + (base + splits[:, None] * stride_mid_os) * Lv
                    + offs_d[None, :],
                    mask=valid[:, None] & mask_d[None, :],
                    other=0.0,
                )
                n_e_max = tl.maximum(tl.max(lse, axis=0), e_max)
                old_scale = tl.exp(e_max - n_e_max)
                w = tl.exp(lse - n_e_max)
                acc = acc * old_scale + tl.sum(w[:, None] * v, axis=0)
                e_sum = e_sum * old_scale + tl.sum(w, axis=0)
                e_max = n_e_max
            # No valid split (empty sequence): e_sum == 0, define O = 0.
            tl.store(
                O + cur_qo * stride_obs + cur_head * stride_oh + offs_d,
                tl.where(e_sum > 0, acc / e_sum, 0.0),
                mask=mask_d,
            )


def _launch_stage2_dchunk(
    logits,
    attn_lse,
    output,
    qo_indptr,
    kv_indptr,
    split_indptr,
    valid_split_count,
    num_seqs,
    num_heads,
    num_kv_splits,
    Lv,
    mgc,
):
    max_splits = triton.next_power_of_2(num_kv_splits)
    # The tile stays within 4K fp32 elements (no VGPR spill at waves_per_eu=4
    # on wave64).
    d_chunk = min(256, max(32, 4096 // max_splits), triton.next_power_of_2(Lv))
    _fwd_kernel_stage2_dchunk[(num_seqs, num_heads, triton.cdiv(Lv, d_chunk))](
        logits,
        attn_lse,
        output,
        qo_indptr,
        kv_indptr,
        split_indptr,
        valid_split_count,
        attn_lse.stride(0),
        attn_lse.stride(2),
        attn_lse.stride(1),
        output.stride(0),
        output.stride(1),
        Lv=Lv,
        mgc=mgc,
        BLOCK_DV=triton.next_power_of_2(Lv),
        D_CHUNK=d_chunk,
        MAX_SPLITS=max_splits,
        SHORT_BLOCK=max(1, min(4, max_splits // 2)),
        num_warps=1,
        num_stages=2,
        waves_per_eu=4,
    )


@functools.lru_cache
def _get_num_kv_splits(
    num_kv_splits,
    bs,
    total_kv,
    nhead,
    max_seqlen_q,
    dtype,
    tg_factor=1,
    ignore_total_kv=0,
):
    # ignore_total_kv: experiment switch (default 0 = legacy behavior). When 1,
    # the split-count search ignores `total_kv` entirely: the auto-search keeps
    # only the CU-occupancy factor (drops the avg_kv / (avg_kv + overhead*i) HBM
    # term) and the fp8 min-block cap is skipped. This yields the pure
    # occupancy-driven pick (fill bs_occ*splits into cu_num, capped at 16),
    # independent of how long each sequence's KV is.
    # tg_factor: number of thread-groups (workgroups) the kernel launches per
    # (seq, kv-split) along the head dim. Default 1. For variants that synthesize
    # a larger logical head count from multiple WGs -- e.g. the v4 nm gqa=128
    # path runs gdx=ceil(128/64)=2 WGs per (seq, split) -- the GPU's CU occupancy
    # is driven by `bs * tg_factor * num_kv_splits`, not `bs * num_kv_splits`.
    # Only the occupancy term scales; avg_kv, the fp8 block cap, and the indptr
    # all stay keyed on the real `bs`. The auto-search keeps V3's cap of 16.
    if num_kv_splits is None:
        cu_num = get_cu_num()
        avg_kv = total_kv / bs
        overhead = 84.1
        # Head-group workgroup multiplier feeding CU occupancy. Two sources:
        #   - tg_factor (caller-supplied): the v4 nm wrapper passes
        #     ceil(num_heads/64) so gqa=128 (2 head-group WGs) is counted as 2x.
        #   - wg_per_split (auto, from main): qh128 decode on gfx1250 launches 2
        #     head-group workgroups per (batch, split) along x (mirrors gdx = 2
        #     for gqa=128 in asm_mla.cu, where z stays the plain kv split id).
        # Take the max so either path applies; for V3 callers (tg_factor=1) the
        # gfx1250 auto-rule still kicks in, and for v4 callers the explicit
        # tg_factor governs.
        is_gfx1250 = get_gfx() in ("gfx1250", "gfx1250-strict")
        wg_per_split = 2 if nhead == 128 and is_gfx1250 else 1
        bs_occ = bs * max(tg_factor, wg_per_split)
        if ignore_total_kv:
            # Occupancy-only: drop the avg_kv HBM term so the pick depends solely
            # on how well bs_occ*i fills cu_num (ties -> smallest i).
            tmp = [
                (
                    bs_occ * i / ((bs_occ * i + cu_num - 1) // cu_num * cu_num),
                    i,
                )
                for i in range(1, 17)
            ]
        else:
            tmp = [
                (
                    bs_occ
                    * i
                    / ((bs_occ * i + cu_num - 1) // cu_num * cu_num)
                    * avg_kv
                    / (avg_kv + overhead * i),
                    i,
                )
                for i in range(1, 17)
            ]
        num_kv_splits = max(tmp, key=lambda x: x[0])[1]

    get_block_n_fp8 = {
        8: 64,
        16: 128,
        24: 128,
        32: 128,
        48: 64,
        64: 64,
        128: 32,
        256: 32,
        384: 32,
        512: 32,
    }

    if dtype == dtypes.fp8 and not ignore_total_kv:
        min_block_n = get_block_n_fp8[int(nhead * max_seqlen_q)]
        # ceil(avg_kv / min_block_n) computed in pure integers (avg_kv = total_kv/bs).
        num_kv_splits = min(
            num_kv_splits,
            (total_kv + bs * min_block_n - 1) // (bs * min_block_n),
        )
        if num_kv_splits > 1:
            num_kv_splits = min(
                num_kv_splits,
                int(abs(total_kv / bs - max_seqlen_q) // min_block_n) + 1,
            )

    return num_kv_splits


def get_meta_param(
    num_kv_splits,
    bs,
    total_kv,
    nhead,
    max_seqlen_q,
    dtype,
    tg_factor=1,
    ignore_total_kv=0,
):
    """Pick the split count and build the matching uniform split indptr.

    Only the split count is cached: an indptr returned from the cache is
    captured into a CUDA graph as a bare pointer with no producing kernel, so
    replay reads recycled storage once the entry is evicted. Eviction is
    routine, since `total_kv` is part of the key and moves almost every decode
    step. Rebuilding the indptr per call records `torch.arange` into the graph,
    so every replay re-initialises the buffer.
    """
    num_kv_splits = _get_num_kv_splits(
        num_kv_splits,
        bs,
        total_kv,
        nhead,
        max_seqlen_q,
        dtype,
        tg_factor,
        ignore_total_kv,
    )
    num_kv_splits_indptr = torch.arange(
        0, (bs + 1) * num_kv_splits, num_kv_splits, dtype=torch.int, device="cuda"
    )

    return num_kv_splits, num_kv_splits_indptr


# Per-arch v4 nm decode latency model used to pick `num_kv_splits`:
#
#   t(i) ~= L + W(i) * (C + A * kv_len / i) + [i > 1] * (S + D * num_seqs * i)
#   W(i)  = ceil(num_seqs * tg_factor * i / cu_num)   (workgroup waves)
#
# A is the per-token KV cost of one workgroup, C the per-wave fixed cost, and
# S + D * num_seqs * i the FP32 partial write + stage-2 merge that every split
# launch pays. The occupancy-only pick (ignore_total_kv=1) instead rewards
# filling whole multiples of cu_num, e.g. 13-16 splits for 49-119 seqs whose KV
# fits one wave.
#
# gfx950: least-squares fit (relative error) on MI355X, gqa=128, qSeqLen=1,
# CUDA-graph replay, 1..16 splits over uniform-KV shapes (7..448 seqs, kv_len
# 192..8320). Archs without an entry keep the occupancy-only pick.
_V4_NM_SPLIT_COST = {
    "gfx950": (12.74, 3.21, 0.0300, 3.38, 0.076),  # L, C, A, S, D (us)
}
_V4_NM_MAX_SPLITS = 16


@functools.lru_cache(maxsize=1024)
def _v4_nm_pick_num_kv_splits(cost, num_seqs, tg_factor, kv_len, cu_num):
    """Split count minimizing the latency model above with coefficients `cost`."""
    L, C, A, S, D = cost
    kv_len = max(1, kv_len)
    best_cost, best_splits = None, 1
    for i in range(1, _V4_NM_MAX_SPLITS + 1):
        waves = -(-num_seqs * tg_factor * i // cu_num)
        t = L + waves * (C + A * kv_len / i)
        if i > 1:
            t += S + D * num_seqs * i
        if best_cost is None or t < best_cost:
            best_cost, best_splits = t, i
    return best_splits


def get_mla_v4_nm_num_kv_splits(num_seqs, num_heads, kv_len) -> int:
    """`num_kv_splits` for `mla_decode_fwd_v4_nm` (host only, no device work).

    `num_seqs` / `num_heads` are the decode call's `qo_indptr.shape[0] - 1`
    and `q.size(1)`; `kv_len` is the per-seq KV length to plan for (the
    longest one the call can see). Minimizes the latency model above where
    the arch has coefficients, and is the wrapper's own occupancy-only pick
    elsewhere. The matching `split_indptr` is the uniform
    `[0, s, 2s, ..., num_seqs * s]`; any prefix of a longer uniform buffer is
    one, so callers can keep a constant buffer per split count and slice it
    instead of writing one per call.
    """
    tg_factor = max(1, -(-num_heads // 64))  # ceil(num_heads / 64)
    cost = _V4_NM_SPLIT_COST.get(get_gfx())
    if cost is not None:
        num_kv_splits = _v4_nm_pick_num_kv_splits(
            cost, num_seqs, tg_factor, int(kv_len), get_cu_num()
        )
    else:
        num_kv_splits, _ = get_meta_param(
            None,
            num_seqs,
            num_seqs * max(1, int(kv_len)),
            num_heads,
            1,
            dtypes.fp8,
            tg_factor,
            1,  # ignore_total_kv, as in mla_decode_fwd_v4_nm
        )
    return num_kv_splits


# Workspace of the persistent v4 nm decode kernel (mla_decode_v4_ps_asm).
# cnt: [0, 2*65536) row counters, [2*65536, +16*512) reserved,
# [.., +4*1024) group counters.
_V4_NM_PS_CNT_INTS = 2 * 65536 + 16 * 512 + 4 * 1024
_V4_NM_PS_ARANGE = 65537
_V4_NM_PS_MAX_PARTITIONS = 1024


class MlaV4NmPsWorkspace(NamedTuple):
    """Scratch of `mla_decode_fwd_v4_nm_ps`; build it with
    `get_mla_v4_nm_ps_workspace`. P = `desc.size(0)` partitions."""

    o_acc: torch.Tensor  # [2P, 128, 512] fp32 split partials
    lse_acc: torch.Tensor  # [2P, 128] fp32 split partials
    desc: torch.Tensor  # [P, 8] int32 in-kernel plan
    cnt: torch.Tensor  # int32 merge counters, zero at rest
    arange: torch.Tensor  # int32 arange, read-only


def get_mla_v4_nm_ps_workspace(device="cuda", num_partitions=128) -> MlaV4NmPsWorkspace:
    """Allocate a workspace for `mla_decode_fwd_v4_nm_ps`.

    One workspace may serve any number of calls that are ordered on the GPU
    (same stream, or one CUDA graph replayed at a time); calls that can run
    concurrently need one workspace each. Nothing carries over between calls,
    so one workspace can be reused across batch sizes and graphs. Allocate it
    outside CUDA-graph capture.
    """
    if not 1 <= num_partitions <= _V4_NM_PS_MAX_PARTITIONS:
        raise ValueError(
            f"num_partitions must be in [1, {_V4_NM_PS_MAX_PARTITIONS}], "
            f"got {num_partitions}"
        )
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "get_mla_v4_nm_ps_workspace: allocate the workspace before "
            "CUDA-graph capture"
        )
    P = num_partitions
    i32 = {"dtype": dtypes.i32, "device": device}
    return MlaV4NmPsWorkspace(
        o_acc=torch.empty(2 * P, 128, 512, dtype=dtypes.fp32, device=device),
        lse_acc=torch.empty(2 * P, 128, dtype=dtypes.fp32, device=device),
        desc=torch.empty(P, 8, **i32),
        cnt=torch.zeros(_V4_NM_PS_CNT_INTS, **i32),
        arange=torch.arange(_V4_NM_PS_ARANGE, **i32),
    )


# Persistent MLA-decode kernel gate: the persistent kernel
# ("mla_a16w16_qh16..._ps") is slower than the non-persistent split-KV kernel
# ("mla_dec_stage1...") above a concurrency threshold (~batch 16-64 on gfx950 bf16
# 16-head decode). Fall back to non-persistent at/above the batch threshold.
# Env-tunable (0 disables the gate). Provisional default pending microbench
# calibration (AIOSS-5156).
_MLA_DECODE_PERSISTENT_MAX_BATCH_DEFAULT = 32


@functools.lru_cache(maxsize=1)
def _persistent_mla_decode_max_batch():
    """Cached read of AITER_MLA_DECODE_PERSISTENT_MAX_BATCH (read once per process)."""
    try:
        return int(
            os.getenv(
                "AITER_MLA_DECODE_PERSISTENT_MAX_BATCH",
                _MLA_DECODE_PERSISTENT_MAX_BATCH_DEFAULT,
            )
        )
    except (TypeError, ValueError):
        return _MLA_DECODE_PERSISTENT_MAX_BATCH_DEFAULT


def _fold_seqlen_indptr(indptr, fold_factor, *, total_q=None):
    """Repeat each batch's seqlen ``fold_factor`` times (head-folding pseudo-batches)."""
    # A single query request has indptr [0, total_q]. For multiple requests,
    # the total alone cannot prove uniformity, and max_seqlen_q can be a sparse
    # scheduling granularity.
    if total_q is not None and total_q > 0 and indptr.numel() == 2:
        return torch.arange(
            0,
            (fold_factor + 1) * total_q,
            total_q,
            dtype=indptr.dtype,
            device=indptr.device,
        )
    lens = indptr[1:] - indptr[:-1]
    folded_lens = lens.repeat_interleave(fold_factor)
    cumsum = torch.cumsum(folded_lens, dim=0).to(indptr.dtype)
    out = torch.nn.functional.pad(cumsum, (1, 0), value=0)
    return out


def _use_persistent_mla_decode(bs, nhead, max_seqlen_q, q_dtype, kv_dtype):
    """Whether to keep the persistent MLA decode kernel.

    True keeps the caller's persistent request; False falls back to the
    non-persistent split-KV kernel at/above the concurrency (batch) threshold.
    Scoped to the characterized gfx950 bf16 16-head single-token decode profile.
    """
    is_regression_profile = (
        get_gfx() == "gfx950"
        and q_dtype == dtypes.bf16
        and kv_dtype == dtypes.bf16
        and nhead == 16
        and max_seqlen_q == 1
    )
    if not is_regression_profile:
        return True

    max_batch = _persistent_mla_decode_max_batch()

    # max_batch <= 0 disables the gate (always keep persistent).
    if max_batch <= 0:
        return True
    return bs < max_batch


def mla_decode_fwd_ds32(
    q_nope_buffer,  # [total_s, H, D_NOPE]          fp8
    q_rope_buffer,  # [total_s, H, D_ROPE]          bf16
    kv_nope_buffer,  # [total_tokens, D_NOPE]  fp8
    kv_rope_buffer,  # [total_tokens, D_ROPE]  bf16
    o,  # [total_s, H, D_NOPE] bf16 (allocated if None)
    qo_indptr,
    kv_indptr,
    kv_indices,
    kv_last_page_lens,
    max_seqlen_q,
    page_size=1,
    nhead_kv=1,
    sm_scale=None,  # 1.0 / (qk_head_dim**0.5)
    # aiter persistent metadata (generated by the caller) -- this path reuses it.
    num_kv_splits=None,
    work_meta_data=None,  # accepted for API parity; unused by this stage1
    work_indptr=None,
    work_info_set=None,
    reduce_indptr=None,
    reduce_final_map=None,
    reduce_partial_map=None,
    intra_batch_mode=False,  # accepted for API parity; unused
    q_scale=None,  # [total_s, H, D_SCALE]         E8M0 uint8 or float factors
    kv_scale=None,  # [total_tokens, D_SCALE] E8M0 uint8 or float factors
    return_lse=False,
):
    """Opus MLA decode fp8 with 3-buffer paged KV (nope / scale / rope), gfx950 only.

    Reuses aiter's metadata (work_indptr/work_info_set) and reduce (mla_reduce_v1):
    stage1 writes per-split partials to logits/attn_lse (or the final o for no-split
    work items), then mla_reduce_v1 combines the splits. NoPE is per-block
    E8M0-scaled fp8; RoPE is bf16; V is the NoPE part.
    """
    assert get_gfx() == "gfx950", "mla_decode_fwd_ds32 is only supported on gfx950"
    device = q_nope_buffer.device
    total_s, H, d_nope = q_nope_buffer.shape
    d_rope = q_rope_buffer.shape[-1]
    nhead, v_head_dim = H, d_nope

    if sm_scale is None:
        sm_scale = 1.0 / ((d_nope + d_rope) ** 0.5)
    if o is None:
        o = torch.empty((total_s, H, d_nope), dtype=dtypes.bf16, device=device)

    num_partials = reduce_partial_map.size(0)
    logits = torch.empty(
        (num_partials * max_seqlen_q, 1, nhead, v_head_dim),
        dtype=dtypes.fp32,
        device=device,
    )
    attn_lse = torch.empty(
        (num_partials * max_seqlen_q, 1, nhead, 1), dtype=dtypes.fp32, device=device
    )
    final_lse = (
        torch.empty((total_s, nhead), dtype=dtypes.fp32, device=device)
        if return_lse
        else torch.empty(0, dtype=dtypes.fp32, device=device)
    )

    aiter.opus_mla_decode_mxfp8_fwd(
        q_nope_buffer,
        q_scale,
        q_rope_buffer,
        kv_nope_buffer,
        kv_scale,
        kv_rope_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        work_indptr,
        work_info_set,
        page_size,
        sm_scale,
        logits,
        attn_lse,
        o,
        final_lse,
    )

    aiter.mla_reduce_v1(
        logits,
        attn_lse,
        reduce_indptr,
        reduce_final_map,
        reduce_partial_map,
        max_seqlen_q,
        num_kv_splits,
        o,
        final_lse if return_lse else None,
    )
    return o, (final_lse if return_lse else None)


@functools.cache
def _mla_cpu_scale_on_device(device_index: int, value: float) -> torch.Tensor:
    # Keep these immutable tensors alive across calls and streams. Framework
    # scales are normally fixed; a changed CPU value gets a separate entry.
    with torch.cuda.device(device_index):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Warm up mla_decode_fwd with these CPU scale values on the Q "
                "device before CUDA graph capture, or pass GPU FP32 scales"
            )
        return torch.tensor([value], dtype=torch.float32, device=f"cuda:{device_index}")


def _mla_scale_on_device(scale, q: torch.Tensor, name: str) -> torch.Tensor:
    if scale is None:
        return _mla_cpu_scale_on_device(q.device.index, 1.0)
    if (
        not isinstance(scale, torch.Tensor)
        or scale.dtype != torch.float32
        or scale.numel() != 1
        or not scale.is_contiguous()
    ):
        raise ValueError(f"{name} must be a contiguous FP32 scalar tensor")
    if scale.device.type == "cpu":
        value = float(scale.item())  # CPU only; never synchronize GPU metadata.
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return _mla_cpu_scale_on_device(q.device.index, value)
    if scale.device != q.device:
        raise ValueError(f"{name} must be on CPU or the Q device ({q.device})")
    return scale


def _check_mla_qh128_inputs(q, kv, out, seq_lens, page_table, lse):
    """Validate the public contract without reading any GPU tensor contents."""
    if get_gfx() not in ("gfx1250", "gfx1250-strict"):
        raise RuntimeError("kv_shuffled MLA ASM requires gfx1250")
    if not isinstance(q, torch.Tensor) or not q.is_cuda:
        raise RuntimeError("Q must be a GPU tensor")
    if q.ndim != 3 or q.shape[1:] != (128, 576):
        raise RuntimeError("Q must be [B,128,576]")
    batch = q.shape[0]

    def check(tensor, name, dtype, shape=None, contiguous=True):
        if not isinstance(tensor, torch.Tensor) or tensor.device != q.device:
            raise RuntimeError(f"{name} must be on the Q device")
        if tensor.dtype != dtype:
            raise RuntimeError(f"{name} has an unsupported dtype; expected {dtype}")
        if shape is not None and tuple(tensor.shape) != shape:
            raise RuntimeError(f"{name} must be {shape}, got {tuple(tensor.shape)}")
        if contiguous and not tensor.is_contiguous():
            raise RuntimeError(f"{name} must be contiguous")

    check(q, "Q", torch.float8_e4m3fn, contiguous=False)
    if (
        q.stride(2) != 1
        or q.stride(1) not in (576, 768)
        or q.stride(0) != 128 * q.stride(1)
    ):
        raise RuntimeError("Q requires dense batches with head stride 576 or 768")
    check(kv, "KV", torch.float8_e4m3fn)
    if kv.ndim != 4 or kv.shape[1:] != (1, 64, 576) or kv.shape[0] == 0:
        raise RuntimeError("KV must be contiguous [physical_pages,1,64,576]")
    check(out, "out", torch.bfloat16, (batch, 128, 512))
    if seq_lens is None or page_table is None:
        raise ValueError("seq_lens and page_table are required")
    check(seq_lens, "seq_lens", torch.int32, (batch,))
    check(page_table, "page_table", torch.int32, contiguous=False)
    if (
        page_table.ndim != 2
        or page_table.shape[0] != batch
        or page_table.stride(1) != 1
        or page_table.stride(0) <= 0
    ):
        raise RuntimeError("page_table requires [B,max_pages] with unit inner stride")
    if lse is not None:
        check(lse, "lse", torch.float32, (batch, 128))


def mla_decode_fwd_qh128_asm(
    q: torch.Tensor,
    kv: torch.Tensor,
    out: torch.Tensor,
    *,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    q_scale: torch.Tensor,
    kv_scale: torch.Tensor,
    softmax_scale: float,
    lse: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode gfx1250 QH128 FP8 MLA with kv-shuffled page64 KV.

    Q is [B,128,576] FP8 E4M3FN, with head stride 576 or 768 bytes, and one
    query per sequence. Writes preallocated contiguous BF16 out[B,128,512]
    and optional natural-log FP32 lse[B,128]. Returns out.

    Contiguous FP8 KV is [physical_pages,1,64,576], with separate NoPE/RoPE
    planes tiled into 16-token x 16-dimension blocks. Provide GPU int32
    contiguous seq_lens[B] and page_table[B,max_pages] with unit inner stride.
    Invalid lengths/page IDs produce O=0 and LSE=-inf; unused KV/page-table
    padding may be poisoned.

    The cache writer must produce the kv-shuffled layout; shapes cannot
    verify its bytes. Segmented page64 KV is not supported. This entry point
    does not repack KV or convert metadata.

    q_scale and kv_scale are required GPU FP32 scalar tensors on Q's device.
    For unit scales, create tensors containing 1.0 once during initialization,
    before graph capture, and reuse them for each call. Used inputs/scales
    must be finite. Empty sequences produce O=0, LSE=-inf. No split-K,
    partial logits, or host metadata synchronization. Warm up the native
    module on the target device before graph capture. The native launcher
    uses the Q device's current stream. Callers manage tensor lifetimes
    and dependencies across streams.
    """
    require_gfx1250_asm("mla_decode_fwd_qh128_asm")
    _check_mla_qh128_inputs(q, kv, out, seq_lens, page_table, lse)
    if q_scale is None or kv_scale is None:
        raise ValueError(
            "q_scale and kv_scale are required; create and reuse FP32 [1] "
            "tensors containing 1.0 for unit scales"
        )
    for name, scale in (("q_scale", q_scale), ("kv_scale", kv_scale)):
        if (
            not isinstance(scale, torch.Tensor)
            or scale.device != q.device
            or scale.dtype != torch.float32
            or scale.numel() != 1
            or not scale.is_contiguous()
        ):
            raise ValueError(f"{name} must be a GPU FP32 scalar on the Q device")
    if not math.isfinite(softmax_scale):
        raise ValueError("softmax_scale must be finite")
    mla_ps64_qh128_fp8_asm_fwd(
        q, kv, seq_lens, page_table, out, lse, q_scale, kv_scale, float(softmax_scale)
    )
    return out


def _mla_decode_fwd_kv_shuffled(
    q, kv, o, seq_lens, page_table, sm_scale, q_scale, kv_scale, return_lse
):
    require_gfx1250_asm("mla_ps64_qh128_fp8_asm_fwd")
    _check_mla_qh128_inputs(q, kv, o, seq_lens, page_table, None)
    q_scale = _mla_scale_on_device(q_scale, q, "q_scale")
    kv_scale = _mla_scale_on_device(kv_scale, q, "kv_scale")
    final_lse = (
        torch.empty((q.shape[0], 128), dtype=torch.float32, device=q.device)
        if return_lse
        else None
    )
    softmax_scale = 576**-0.5 if sm_scale is None else float(sm_scale)
    if not math.isfinite(softmax_scale):
        raise ValueError("softmax_scale must be finite")
    mla_ps64_qh128_fp8_asm_fwd(
        q, kv, seq_lens, page_table, o, final_lse, q_scale, kv_scale, softmax_scale
    )
    return o, final_lse


def _check_mla_qh64_shuffled_inputs(q, kv, out, qo, indptr, indices, last, splits):
    """Check the packed CSR contract without synchronizing GPU metadata."""
    if get_gfx() not in ("gfx1250", "gfx1250-strict"):
        raise RuntimeError("kv_shuffled QH64 requires gfx1250")
    if not isinstance(q, torch.Tensor) or not q.is_cuda:
        raise ValueError("Q must be a GPU tensor")
    if q.ndim != 3 or q.shape[1:] != (64, 576):
        raise ValueError("Q must be [total_q,64,576]")
    total_q = q.shape[0]

    def check(tensor, name, dtype, shape=None, contiguous=True):
        if not isinstance(tensor, torch.Tensor) or tensor.device != q.device:
            raise ValueError(f"{name} must be on the Q device")
        if tensor.dtype != dtype:
            raise ValueError(f"{name} has an unsupported dtype; expected {dtype}")
        if shape is not None and tuple(tensor.shape) != shape:
            raise ValueError(f"{name} must be {shape}")
        if contiguous and not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")

    check(q, "Q", dtypes.fp8, contiguous=False)
    if q.stride() != (64 * 768, 768, 1):
        raise ValueError(
            "kv_shuffled QH64 requires Q head stride 768 and dense batches"
        )
    check(kv, "KV", dtypes.fp8)
    if (
        kv.ndim != 4
        or kv.shape[1:] not in ((1, 64, 576), (64, 1, 576))
        or kv.stride(0) != 64 * 576
    ):
        raise ValueError("KV must be contiguous [P,1,64,576] or [P,64,1,576]")
    check(out, "out", torch.bfloat16, (total_q, 64, 512))
    if any(t is None for t in (qo, indptr, indices, last)):
        raise ValueError(
            "kv_shuffled QH64 requires CSR metadata "
            "(qo_indptr/kv_indptr/kv_indices/kv_last_page_lens)"
        )
    check(qo, "qo_indptr", torch.int32)
    if qo.ndim != 1 or qo.numel() < 1:
        raise ValueError("qo_indptr must be one-dimensional [B+1]")
    batch = qo.numel() - 1
    if batch == 0 and total_q != 0:
        raise ValueError("nonempty Q requires at least one batch in qo_indptr")
    check(indptr, "kv_indptr", torch.int32, (batch + 1,))
    check(indices, "kv_indices", torch.int32)
    if indices.ndim != 1:
        raise ValueError("kv_indices must be one-dimensional")
    check(last, "kv_last_page_lens", torch.int32, (batch,))
    if splits is not None and (
        isinstance(splits, bool) or not isinstance(splits, int) or splits < 1
    ):
        raise ValueError("num_kv_splits must be a positive integer or None")


@triton.jit
def _mla_page_csr_indptr(Lens, Indptr, Last, B: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.arange(0, BLOCK)
    lengths = tl.load(Lens + rows, rows < B, other=0)
    counts = (lengths + 63) // 64
    ends = tl.cumsum(counts, 0)
    tl.store(Indptr, 0)
    tl.store(Indptr + rows + 1, ends, rows < B)
    tl.store(Last + rows, tl.where(lengths > 0, (lengths - 1) % 64 + 1, 0), rows < B)


@triton.jit
def _mla_page_csr_indices(
    Table, Indptr, Indices, ROW_STRIDE, COLS: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    start = tl.load(Indptr + row)
    count = tl.load(Indptr + row + 1) - start
    mask = (cols < count) & (cols < COLS)
    pages = tl.load(Table + row * ROW_STRIDE + cols, mask, other=0)
    tl.store(Indices + start + cols, pages, mask)


def mla_decode_prepare_page_csr(
    seq_lens, block_tables, kv_indptr, kv_indices, kv_last_page_lens
):
    """Write page64 CSR into caller-owned buffers, once per scheduling step.

    Inputs are GPU int32 lengths[B] and a dense physical page table[B,C]
    with unit inner stride. Outputs are contiguous int32 [B+1], [>=B*C],
    and [B]. All tensors share a device. No allocation or host synchronization;
    buffers may be reused by graph replay. Only indices[:kv_indptr[-1]] are
    valid. Empty rows use zero pages and last-page length zero.

    Caller guarantees 0 <= seq_lens <= C*64 and valid physical page IDs for
    each live page. Padded requests must have length zero. Contents are not
    read back to the host for validation.
    """
    if not isinstance(seq_lens, torch.Tensor) or not seq_lens.is_cuda:
        raise ValueError("seq_lens must be a GPU int32 vector")
    tensors = (seq_lens, block_tables, kv_indptr, kv_indices, kv_last_page_lens)
    if any(
        not isinstance(t, torch.Tensor)
        or t.device != seq_lens.device
        or t.dtype != torch.int32
        for t in tensors
    ):
        raise ValueError("page CSR tensors must be int32 on the seq_lens device")
    if seq_lens.ndim != 1 or not seq_lens.is_contiguous():
        raise ValueError("seq_lens must be contiguous [B]")
    batch = seq_lens.numel()
    if (
        block_tables.ndim != 2
        or block_tables.shape[0] != batch
        or block_tables.stride(1) != 1
    ):
        raise ValueError("block_tables must be [B,C] with unit inner stride")
    if (
        kv_indptr.shape != (batch + 1,)
        or kv_last_page_lens.shape != (batch,)
        or kv_indices.ndim != 1
        or kv_indices.numel() < block_tables.numel()
        or any(not t.is_contiguous() for t in tensors[2:])
    ):
        raise ValueError("page CSR outputs require contiguous [B+1], [>=B*C], [B]")
    _mla_page_csr_indptr[(1,)](
        seq_lens,
        kv_indptr,
        kv_last_page_lens,
        B=batch,
        BLOCK=triton.next_power_of_2(max(1, batch)),
    )
    if batch and block_tables.shape[1]:
        _mla_page_csr_indices[(batch, triton.cdiv(block_tables.shape[1], 256))](
            block_tables,
            kv_indptr,
            kv_indices,
            block_tables.stride(0),
            COLS=block_tables.shape[1],
            BLOCK=256,
        )
    return kv_indptr, kv_indices, kv_last_page_lens


# The real dispatch, kept apart from the registered contract: see
# `_mla_decode_fwd_routed` for why the routed form does not return `logits`
# as its own value, and `mla_decode_fwd` for the public entry point.
def _mla_decode_fwd_native(
    q: torch.Tensor,
    kv_buffer: torch.Tensor,
    o: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_lens: torch.Tensor,
    max_seqlen_q: int,
    page_size: int = 1,
    nhead_kv: int = 1,
    sm_scale: float | None = None,  # 1.0 / (qk_head_dim**0.5)
    logit_cap: float = 0.0,
    num_kv_splits: int | None = None,  # for experts only!!!
    num_kv_splits_indptr: torch.Tensor | None = None,  # for experts only!!!
    work_meta_data: torch.Tensor | None = None,
    work_indptr: torch.Tensor | None = None,
    work_info_set: torch.Tensor | None = None,
    reduce_indptr: torch.Tensor | None = None,
    reduce_final_map: torch.Tensor | None = None,
    reduce_partial_map: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
    kv_scale: torch.Tensor | None = None,
    intra_batch_mode: bool = False,
    return_logits: bool = False,
    return_lse: bool = False,
    # round-robin context-parallel (CP): when cp_world_size > 1 the local KV is a
    # round-robin shard of a global sequence (global pos p -> rank p % W). The
    # kernel maps a local kv index j back to its global position g(j)=j*W+r to
    # apply the causal mask on GLOBAL positions. g_kv_indptr carries the GLOBAL
    # per-request kv_indptr (global KV length). cp_world_size==1 disables it.
    g_kv_indptr: torch.Tensor | None = None,
    cp_world_size: int = 1,
    cp_rank: int = 0,
    causal: bool = True,
    kv_layout: str = "token_major",
    seq_lens: torch.Tensor | None = None,
    page_table: torch.Tensor | None = None,
    kv_csr_layout: str = "page",
    fast_mode: bool = True,
    *,
    q_aux: torch.Tensor | None = None,
    kv_aux: torch.Tensor | None = None,
    nvfp4_params: torch.Tensor | None = None,
    nvfp4_lse: torch.Tensor | None = None,
    has_partials: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """MLA decode with explicit KV byte-layout selection. Not public; see
    `mla_decode_fwd`.

    For gfx950 BF16 token-major decode with 64 query heads, one KV head,
    one query per sequence and page size 1, FlyDSL accepts matching contiguous
    Q and KV widths of 512 or 576. QK uses the full input width, V the first
    512 elements. Native 512 requires CP=1, no descales and no partial logits.

    ``has_partials=False`` declares that the persistent work plan has no split
    rows (``reduce_indptr[-1] == 0``, e.g. ``kv_granularity`` covers each row).
    The split buffers are then left empty and the reduce launch is skipped;
    stage 1 writes every row to ``o`` directly. The planner output lives on the
    GPU, so only the caller can know this; passing False for a plan that has
    split rows makes stage 1 write past the empty split buffers.

    ``token_major`` preserves the existing segmented page64 dispatch.
    ``kv_shuffled`` on gfx1250 supports FP8 Q/KV, BF16 O and page64.
    QH64 uses CSR metadata, a 768-byte Q head stride, multiple
    queries per sequence, and split-K reduction. QH128 uses one query and
    dense ``seq_lens[B]`` /
    ``page_table[B,max_pages]`` and no splitting; its CSR arguments may be None.
    The cache writer must already supply shuffled NoPE/RoPE planes.

    QH128 returns ``(o, lse)``; QH64 preserves the CSR return contract
    (partial logits when splitting, final output in ``o``). ``return_lse``
    requests natural-log FP32 final LSE. CPU FP32 scalar scales are cached
    on Q's device by value; None means 1. Warm up before graph capture or
    supply GPU scales. Shuffled kernels do not support persistent scheduling
    or CP. QH64 applies bottom-right causal masking: query i sees
    max(0, kv_len - q_len + i + 1) tokens; ``causal=False`` sees all KV.
    Fully masked queries return O=0 and LSE=-inf. Query lengths come from
    qo_indptr and must not exceed max_seqlen_q; its last entry must equal
    total_q. CSR contents remain the caller's responsibility, without a GPU
    synchronization in dispatch. ``causal`` has no effect for one query.

    For shuffled QH64, ``kv_csr_layout="page"`` (default) counts physical
    page IDs in CSR and uses ``kv_last_page_lens`` for the final page length.
    ``"token"`` counts tokens and stores slot IDs ``page_id * 64 + offset``.
    Each sequence starts at offset zero and has consecutive slots within
    each logical page; arbitrary sparse token gathers are unsupported. CSR
    rows are packed without rounding their starts or lengths to 64. The
    kernel reads one slot per logical page and derives exact lengths from
    indptr, ignoring last-page values (the tensor is still required).
    Physical ``page_size`` remains 64. Token CSR is only supported by the
    shuffled QH64 path; it does not change the KV byte layout.

    ``nvfp4_n128`` uses separate packed q/q_aux and kv_buffer/kv_aux tensors,
    page CSR, H128 and one query per request. Provide nvfp4_params prepared by
    prepare_mla_nvfp4_params; it owns the softmax scale and fixed NVFP4 gains,
    so leave sm_scale/q_scale/kv_scale unset. This backend requires
    return_lse=False; nvfp4_lse is optional and remains untouched.
    No planner, split-K, CP or implicit conversion.

    Output: the attention is written in place into ``o``, and ``o`` is the
    result. The call returns ``(logits, lse)``. With ``return_logits=False``,
    ``logits`` is the implementation's scratch -- the per-split partial
    results, or a view of ``o`` when nothing was split -- so callers read
    ``o``, never it, and a provider may return ``o`` there. With
    ``return_logits=True`` the caller reads the per-split partial results: a
    provider must return them or decline. ``lse`` is the natural-log FP32 final LSE
    ``[total_q, nhead]`` when ``return_lse`` is set; without it the second
    element is unspecified (None or scratch).
    """
    if kv_layout == "nvfp4_n128":
        from aiter.ops.mla_nvfp4 import mla_decode_nvfp4_fwd

        if max_seqlen_q != 1 or page_size != 64 or nhead_kv != 1:
            raise ValueError(
                "nvfp4_n128 requires max_seqlen_q=1, page_size=64, nhead_kv=1"
            )
        if kv_csr_layout != "page" or num_kv_splits not in (None, 1):
            raise ValueError("nvfp4_n128 requires page CSR and num_kv_splits=1")
        if return_logits or logit_cap != 0 or intra_batch_mode:
            raise ValueError(
                "nvfp4_n128 has no partial logits, logit cap or persistent mode"
            )
        if cp_world_size != 1 or cp_rank != 0 or g_kv_indptr is not None:
            raise ValueError("nvfp4_n128 does not support context parallelism")
        if any(
            x is not None
            for x in (
                num_kv_splits_indptr,
                work_meta_data,
                work_indptr,
                work_info_set,
                reduce_indptr,
                reduce_final_map,
                reduce_partial_map,
                seq_lens,
                page_table,
            )
        ):
            raise ValueError(
                "nvfp4_n128 uses page CSR without planner or dense metadata"
            )
        if any(x is not None for x in (sm_scale, q_scale, kv_scale)):
            raise ValueError(
                "NVFP4 scales are encoded in nvfp4_params; omit scalar scales"
            )
        if q_aux is None or kv_aux is None or nvfp4_params is None:
            raise ValueError("nvfp4_n128 requires q_aux, kv_aux and nvfp4_params")
        if qo_indptr is not None and (
            qo_indptr.dtype != torch.int32
            or qo_indptr.device != q.device
            or qo_indptr.shape != (q.shape[0] + 1,)
            or not qo_indptr.is_contiguous()
        ):
            raise ValueError("qo_indptr must be int32 [B+1], containing [0,1,...,B]")
        return mla_decode_nvfp4_fwd(
            q,
            q_aux,
            kv_buffer,
            kv_aux,
            o,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            params=nvfp4_params,
            lse=nvfp4_lse,
            return_lse=return_lse,
        )
    if any(x is not None for x in (q_aux, kv_aux, nvfp4_params, nvfp4_lse)):
        raise ValueError("NVFP4 auxiliary tensors require kv_layout='nvfp4_n128'")
    if kv_csr_layout not in ("page", "token"):
        raise ValueError(f"unknown MLA kv_csr_layout: {kv_csr_layout!r}")
    kv_indptr_is_token_level = kv_csr_layout == "token"
    if kv_indptr_is_token_level and (
        kv_layout != "kv_shuffled" or q.ndim != 3 or q.shape[1] != 64
    ):
        raise ValueError("token CSR requires kv_shuffled QH64")
    kv_shuffled_flag = 0
    # ATOM's QH128 dense path must route before accessing any CSR metadata.
    if kv_layout == "kv_shuffled":
        if q.ndim != 3 or q.shape[1] not in (64, 128):
            raise ValueError(
                "kv_shuffled Q must be QH64 (CSR) or QH128 (dense page table)"
            )
        if q.shape[1] == 128:
            if max_seqlen_q != 1 or page_size != 64 or nhead_kv != 1:
                raise ValueError(
                    "kv_shuffled MLA ASM requires max_seqlen_q=1, page_size=64, "
                    "and nhead_kv=1"
                )
            if num_kv_splits not in (None, 1):
                raise ValueError("kv_shuffled MLA ASM does not support KV splitting")
            if return_logits:
                raise ValueError("kv_shuffled MLA ASM does not return partial logits")
            if logit_cap > 0:
                raise ValueError("kv_shuffled MLA ASM does not support logit_cap")
            if cp_world_size != 1 or cp_rank != 0 or g_kv_indptr is not None:
                raise ValueError(
                    "kv_shuffled MLA ASM does not support context parallelism"
                )
            if intra_batch_mode or any(
                metadata is not None
                for metadata in (
                    num_kv_splits_indptr,
                    work_meta_data,
                    work_indptr,
                    work_info_set,
                    reduce_indptr,
                    reduce_final_map,
                    reduce_partial_map,
                )
            ):
                raise ValueError(
                    "kv_shuffled MLA ASM does not use split/persistent metadata"
                )
            return _mla_decode_fwd_kv_shuffled(
                q,
                kv_buffer,
                o,
                seq_lens,
                page_table,
                sm_scale,
                q_scale,
                kv_scale,
                return_lse,
            )
        if (
            isinstance(max_seqlen_q, bool)
            or not isinstance(max_seqlen_q, int)
            or max_seqlen_q < 1
            or page_size != 64
            or nhead_kv != 1
        ):
            raise ValueError(
                "kv_shuffled QH64 requires positive integer max_seqlen_q, "
                "page_size=64, and nhead_kv=1"
            )
        if not isinstance(causal, bool):
            raise ValueError("causal must be a bool")
        if logit_cap > 0:
            raise ValueError("kv_shuffled QH64 does not support logit_cap")
        if cp_world_size != 1 or cp_rank != 0 or g_kv_indptr is not None:
            raise ValueError("kv_shuffled QH64 does not support context parallelism")
        if intra_batch_mode or any(
            metadata is not None
            for metadata in (
                work_meta_data,
                work_indptr,
                work_info_set,
                reduce_indptr,
                reduce_final_map,
                reduce_partial_map,
                seq_lens,
                page_table,
            )
        ):
            raise ValueError(
                "kv_shuffled QH64 requires CSR, without dense/persistent metadata"
            )
        _check_mla_qh64_shuffled_inputs(
            q,
            kv_buffer,
            o,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            num_kv_splits,
        )
        if q.shape[0] > (qo_indptr.numel() - 1) * max_seqlen_q:
            raise ValueError("total_q exceeds B * max_seqlen_q")
        if num_kv_splits_indptr is not None and (
            not isinstance(num_kv_splits_indptr, torch.Tensor)
            or num_kv_splits_indptr.device != q.device
            or num_kv_splits_indptr.dtype != torch.int32
            or not num_kv_splits_indptr.is_contiguous()
            or num_kv_splits_indptr.shape != qo_indptr.shape
        ):
            raise ValueError(
                "num_kv_splits_indptr must be contiguous int32 [B+1] on Q device"
            )
        q_scale = _mla_scale_on_device(q_scale, q, "q_scale")
        kv_scale = _mla_scale_on_device(kv_scale, q, "kv_scale")
        sm_scale = 576**-0.5 if sm_scale is None else float(sm_scale)
        if not math.isfinite(sm_scale):
            raise ValueError("softmax_scale must be finite")
        kv_shuffled_flag = 1
        if q.shape[0] == 0:
            return o, (
                torch.empty((0, 64), dtype=torch.float32, device=q.device)
                if return_lse
                else None
            )
    elif kv_layout != "token_major":
        raise ValueError(f"unknown MLA kv_layout: {kv_layout!r}")

    device = q.device
    assert logit_cap <= 0, f"{logit_cap=} is not support yet"
    if kv_buffer.dtype != torch.uint8:
        _, _, _, qk_head_dim = kv_buffer.shape
    else:
        _, _, qk_head_dim = q.shape

    if sm_scale is None:
        sm_scale = 1.0 / (qk_head_dim**0.5)

    ori_total_s, ori_nhead, _ori_v_head_dim = o.shape
    total_s, nhead, v_head_dim = o.shape
    bs = qo_indptr.shape[0] - 1
    total_kv = kv_indices.shape[0]

    flydsl_splits = 0
    if not kv_shuffled_flag:
        flydsl_splits = _flydsl_qh64_bf16_decode_plan(
            q,
            kv_buffer,
            o,
            kv_indptr,
            kv_indices,
            max_seqlen_q,
            page_size,
            nhead_kv,
            q_scale,
            kv_scale,
            return_logits,
            cp_world_size,
            g_kv_indptr,
        )
    if flydsl_splits:
        from aiter.ops.flydsl.mla_kernels import flydsl_mla_decode_qh64_bf16_gfx950

        lse = torch.empty((bs, nhead), dtype=dtypes.fp32, device=device)
        flydsl_mla_decode_qh64_bf16_gfx950(
            q,
            kv_buffer,
            kv_indptr,
            kv_indices,
            o,
            lse,
            sm_scale,
            num_splits=flydsl_splits,
        )
        return o, (lse if return_lse else None)

    persistent_mode = work_meta_data is not None

    # Above the concurrency threshold the persistent kernel is slower, so
    # fall back to the non-persistent split-KV path (which rebuilds its own
    # num_kv_splits and ignores work_meta_data). See _use_persistent_mla_decode.
    #
    # Scope: only the dense vLLM-style decode (num_kv_splits left to aiter) is
    # gated. Callers that pass an explicit num_kv_splits -- the sparse/expert
    # op paths -- depend on the persistent kernel's work_meta_data layout; the
    # non-persistent fallback can't honor their top-k/split scheme and would
    # return wrong results, so never downgrade them.
    if persistent_mode and num_kv_splits is None:
        persistent_mode = _use_persistent_mla_decode(
            bs, nhead, max_seqlen_q, q.dtype, kv_buffer.dtype
        )

    io_transformed = False
    qseqlen_folded = False

    if not persistent_mode:
        if kv_shuffled_flag:
            if num_kv_splits is None:
                if total_kv == 0:
                    num_kv_splits = 1
                else:
                    # Convert CSR capacity to tokens. Each query launches one QH64
                    # workgroup, so the block size stays 64 for every Q length.
                    num_kv_splits, num_kv_splits_indptr = get_meta_param(
                        None,
                        bs,
                        total_kv if kv_indptr_is_token_level else total_kv * page_size,
                        nhead,
                        1,
                        q.dtype,
                        tg_factor=max_seqlen_q,
                    )
            if num_kv_splits_indptr is None:
                num_kv_splits_indptr = (
                    torch.arange(bs + 1, dtype=torch.int32, device=device)
                    * num_kv_splits
                )
        elif num_kv_splits is None or num_kv_splits_indptr is None:
            num_kv_splits, num_kv_splits_indptr = get_meta_param(
                num_kv_splits, bs, total_kv, nhead, max_seqlen_q, q.dtype
            )
        mgc = (
            64
            if nhead in [8, 16]
            and (max_seqlen_q == 1 or (nhead == 8 and max_seqlen_q == 2))
            else 16
        )
        mgc = (
            32
            if (
                nhead == 128 and q.dtype == dtypes.fp8 and kv_buffer.dtype == dtypes.fp8
            )
            or (
                nhead == 64
                and q.dtype == dtypes.bf16
                and kv_buffer.dtype == dtypes.bf16
                and max_seqlen_q == 1
            )
            else mgc
        )
        # gfx950 fp8 qh64 (qt64) kernel interleaves SUB_KV=64 tiles across splits and
        # skips splits without a tile, so only the first cdiv(kv, 64) splits are written.
        if (
            nhead == 64
            and q.dtype == dtypes.fp8
            and kv_buffer.dtype == dtypes.fp8
            and (max_seqlen_q == 1 or kv_shuffled_flag)
        ):
            mgc = 64
        # gfx950 bf16 gqa32 kernel (qh16_m16x4_n32x1) deals SUB_KV=32 tiles to splits
        # round-robin and skips splits without a tile, so only the first
        # cdiv(kv, 32) splits are written. gfx942's gqa32 kernel uses 16-token tiles.
        if (
            nhead == 32
            and q.dtype == dtypes.bf16
            and kv_buffer.dtype == dtypes.bf16
            and max_seqlen_q == 1
            and get_gfx() == "gfx950"
        ):
            mgc = 32
        # gfx950 bf16 gqa128 kernels (a16w16_qh128_qseqlen4 and its msk0 build) do
        # the same with SUB_KV=32 tiles. Causal qlen > 1 runs the masked subQ128
        # prefill build instead, which uses 16-token tiles like gfx942.
        # Stage 1 picks the kernel from the live device, so match it here.
        if (
            nhead == 128
            and q.dtype == dtypes.bf16
            and kv_buffer.dtype == dtypes.bf16
            and not (causal and max_seqlen_q > 1)
            and get_gfx_runtime() == "gfx950"
        ):
            mgc = 32
        # gfx950 fp8 gqa16 qlen1 kernel (a8w8_qh16_qseqlen1) does the same with
        # SUB_KV=128 tiles.
        if (
            nhead == 16
            and q.dtype == dtypes.fp8
            and kv_buffer.dtype == dtypes.fp8
            and max_seqlen_q == 1
            and get_gfx() == "gfx950"
        ):
            mgc = 128

        # QH64's BF16 direct-output epilogue does not write LSE. Request FP32
        # partials and merge even a single split when the caller needs LSE.
        fp32_single_split_lse = (
            return_lse
            and num_kv_splits == 1
            and nhead == 64
            and (max_seqlen_q == 1 or kv_shuffled_flag)
            and get_gfx() in ("gfx1250", "gfx1250-strict")
            and q.dtype == dtypes.fp8
            and kv_buffer.dtype == dtypes.fp8
        )
        MAYBE_FINAL_OUT = not fp32_single_split_lse

        if nhead in [8, 16] and max_seqlen_q == 1:
            MAYBE_FINAL_OUT = False

        logits = (
            o.view((total_s, num_kv_splits, nhead, v_head_dim))
            if (
                num_kv_splits == 1
                and not fp32_single_split_lse
                and (
                    q.dtype == dtypes.fp8
                    or (q.dtype == dtypes.bf16 and max_seqlen_q == 4)
                    or (
                        q.dtype == dtypes.bf16
                        and kv_buffer.dtype == dtypes.bf16
                        and nhead == 32
                    )
                    or (
                        q.dtype == dtypes.bf16
                        and kv_buffer.dtype == dtypes.bf16
                        and nhead == 8
                    )
                )
            )
            else torch.empty(
                (total_s, num_kv_splits, nhead, v_head_dim),
                dtype=dtypes.fp32,
                device=device,
            )
        )

        attn_lse = torch.empty(
            (total_s, num_kv_splits, nhead, 1), dtype=dtypes.fp32, device=device
        )
        final_lse = (
            torch.empty((total_s, nhead), dtype=dtypes.fp32, device=device)
            if return_lse
            else None
        )

        # Per-batch valid KV split count writeback buffer. Always allocated (and
        # passed to stage1) so the asm kernel has a valid destination; whether
        # stage2 actually uses it is gated by use_valid_split_count_reduce.
        # Initialized to num_kv_splits so a min() against it is a no-op until the
        # kernel overwrites it with the real (smaller) valid count.
        valid_split_count = torch.full(
            (bs,), num_kv_splits, dtype=dtypes.i32, device=device
        )
        use_valid_split_count_reduce = int(num_kv_splits > 1)

        require_gfx1250_asm("mla_decode_stage1_asm_fwd")
        aiter.mla_decode_stage1_asm_fwd(
            q,
            kv_buffer,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            num_kv_splits_indptr,
            None,
            None,
            None,
            max_seqlen_q,
            page_size,
            nhead_kv,
            sm_scale,
            logits,
            attn_lse,
            o,
            final_lse,
            q_scale,
            kv_scale,
            g_kv_indptr,
            cp_world_size,
            cp_rank,
            valid_split_count,
            use_valid_split_count_reduce,
            causal,
            kv_shuffled=kv_shuffled_flag,
            kv_indptr_is_token_level=kv_indptr_is_token_level,
        )

        if (
            num_kv_splits == 1
            and not fp32_single_split_lse
            and (
                q.dtype == dtypes.fp8
                or (q.dtype == dtypes.bf16 and max_seqlen_q == 4)
                or (
                    q.dtype == dtypes.bf16
                    and kv_buffer.dtype == dtypes.bf16
                    and nhead == 32
                )
                or (
                    q.dtype == dtypes.bf16
                    and kv_buffer.dtype == dtypes.bf16
                    and nhead == 8
                )
            )
        ):
            lse = final_lse if return_lse else attn_lse
            return logits.view(total_s, nhead, v_head_dim), lse

        Lv = v_head_dim
        BLOCK_DV = triton.next_power_of_2(Lv)
        grid = (bs, nhead)
        extra_kargs = {"waves_per_eu": 4}
        # bf16 128-head causal qlen > 1 runs the masked prefill kernel. It skips
        # the splits past a query's last token, so stage 2 must skip them too.
        masked_qh128_bf16 = (
            get_gfx() in ("gfx942", "gfx950")
            and nhead == 128
            and max_seqlen_q > 1
            and q.dtype == dtypes.bf16
            and kv_buffer.dtype == dtypes.bf16
        )

        has_final_lse = final_lse is not None
        final_lse_buf = (
            final_lse
            if has_final_lse
            else torch.empty((1,), dtype=dtypes.fp32, device=device)
        )

        _fwd_kernel_stage2_asm[grid](
            logits,
            attn_lse,
            o,
            final_lse_buf,
            qo_indptr,
            kv_indptr,
            kv_last_page_lens,
            num_kv_splits_indptr,
            valid_split_count,
            attn_lse.stride(0),
            attn_lse.stride(2),
            attn_lse.stride(1),
            o.stride(0),
            o.stride(1),
            final_lse_buf.stride(0) if has_final_lse else 0,
            page_size=page_size,
            KV_INDPTR_IS_PAGE_LEVEL=page_size > 1 and not kv_indptr_is_token_level,
            MAYBE_FINAL_OUT=MAYBE_FINAL_OUT,
            HAS_FINAL_LSE=has_final_lse,
            USE_VALID_SPLIT_COUNT_REDUCE=use_valid_split_count_reduce,
            BATCH_NUM=bs,
            BLOCK_DV=BLOCK_DV,
            Lv=Lv,
            mgc=mgc,
            CAUSAL_PER_QUERY=bool(causal and (kv_shuffled_flag or masked_qh128_bf16)),
            # One (token, head) per CTA, no cross-lane reduction: the merge is
            # memory-latency bound, so max occupancy (num_warps=1) beats wider
            # tiles. Measured 1.7-1.9x over num_warps=4 on gfx950 decode shapes.
            num_warps=1,
            num_stages=2,
            **extra_kargs,
        )
        if fp32_single_split_lse:
            return o, final_lse
    else:
        head_plan, max_splits = _mla_decode_launch_plan(
            ori_nhead,
            max_seqlen_q,
            q.dtype,
            kv_buffer.dtype,
            fast_mode,
            intra_batch_mode,
            page_size,
            cp_world_size,
            g_kv_indptr is not None,
            q_scale is not None and kv_scale is not None,
        )
        if num_kv_splits is None:
            num_kv_splits = max_splits
        use_ps1_asm = head_plan.backend == _MlaBackendId.PS1_FP8_ASM
        use_flydsl_ps1 = use_ps1_asm or head_plan.backend == _MlaBackendId.FLYDSL_PS1
        if use_flydsl_ps1:
            pass
        elif head_plan.plan in (
            _MlaHeadPlanKind.NATIVE,
            _MlaHeadPlanKind.ACCEPTED_NON_NATIVE,
        ):
            # Natively support cases
            pass
        elif head_plan.plan == _MlaHeadPlanKind.FOLDED:
            fold_factor = head_plan.qk_batch_ratio
            nhead = head_plan.kernel_num_heads
            total_s = ori_total_s * fold_factor
            if max_seqlen_q == 1:
                q = q.view(total_s, nhead, -1)
            else:
                q = (
                    q.reshape(
                        ori_total_s // max_seqlen_q,
                        max_seqlen_q,
                        ori_nhead // nhead,
                        nhead,
                        -1,
                    )
                    .permute(0, 2, 1, 3, 4)
                    .reshape(total_s, nhead, -1)
                )
                o_orig = o

            o = o.view(total_s, nhead, -1)

            qo_indptr = _fold_seqlen_indptr(qo_indptr, fold_factor, total_q=ori_total_s)
            if g_kv_indptr is not None:
                g_kv_indptr = _fold_seqlen_indptr(g_kv_indptr, fold_factor)
                # Each pseudo-batch shares the original batch's local kv begin.
                kv_indptr = torch.cat(
                    [kv_indptr[:-1].repeat_interleave(fold_factor), kv_indptr[-1:]]
                )
            io_transformed = True
        else:
            assert False, f"{nhead=} and {max_seqlen_q=} not supported"

        split_rows = reduce_partial_map.size(0) * max_seqlen_q if has_partials else 0
        logits = torch.empty(
            (split_rows, 1, nhead, v_head_dim),
            dtype=dtypes.fp32,
            device=device,
        )
        attn_lse = torch.empty(
            (split_rows, 1, nhead, 1),
            dtype=dtypes.fp32,
            device=device,
        )
        final_lse = (
            torch.empty((total_s, nhead), dtype=dtypes.fp32, device=device)
            if return_lse
            else None
        )

        use_hk = head_plan.backend == _MlaBackendId.HK

        use_opus = head_plan.backend == _MlaBackendId.OPUS

        if use_ps1_asm:
            aiter.mla_ps1_fp8_asm_fwd(
                logits.view(-1, nhead, v_head_dim),
                attn_lse.view(-1, nhead),
                o,
                final_lse,
                q,
                kv_buffer,
                kv_indices,
                work_indptr,
                work_info_set,
                sm_scale,
                q_scale,
                kv_scale,
                max_seqlen_q,
                causal,
                qo_indptr,
                kv_indptr,
                g_kv_indptr,
                cp_world_size,
                cp_rank,
            )
        elif use_flydsl_ps1 and q.dtype == dtypes.bf16:
            from aiter.ops.flydsl.mla_kernels import flydsl_mla_pagesize1_bf16_bf16

            flydsl_mla_pagesize1_bf16_bf16(
                logits.view(-1, nhead, v_head_dim),
                attn_lse.view(-1, nhead),
                o,
                q,
                kv_buffer,
                kv_indices,
                work_indptr,
                work_info_set,
                sm_scale,
                final_lse=final_lse,
                max_seqlen_q=max_seqlen_q,
                causal=causal,
                qo_indptr=qo_indptr,
                kv_indptr=kv_indptr,
                g_kv_indptr=g_kv_indptr,
                cp_world_size=cp_world_size,
                cp_rank=cp_rank,
            )
        elif use_flydsl_ps1:
            from aiter.ops.flydsl.mla_kernels import flydsl_mla_pagesize1_fp8_fp8

            flydsl_mla_pagesize1_fp8_fp8(
                logits.view(-1, nhead, v_head_dim),
                attn_lse.view(-1, nhead),
                o,
                q,
                kv_buffer,
                kv_indices,
                work_indptr,
                work_info_set,
                sm_scale,
                q_scale=q_scale,
                kv_scale=kv_scale,
                final_lse=final_lse,
                max_seqlen_q=max_seqlen_q,
                causal=causal,
                qo_indptr=qo_indptr,
                kv_indptr=kv_indptr,
                g_kv_indptr=g_kv_indptr,
                cp_world_size=cp_world_size,
                cp_rank=cp_rank,
            )
        elif use_opus:
            aiter.opus_mla_decode_fwd(
                q,
                kv_buffer,
                qo_indptr,
                kv_indptr,
                kv_indices,
                work_indptr,
                work_info_set,
                page_size,
                sm_scale,
                logits,
                attn_lse,
                o,
                final_lse,
                q_scale=q_scale,
                kv_scale=kv_scale,
                max_seqlen_q=max_seqlen_q,
                causal=causal,
                g_kv_indptr=g_kv_indptr,
                cp_world_size=cp_world_size,
                cp_rank=cp_rank,
            )
        elif use_hk:
            aiter.hk_mla_v32_decode_fwd(
                q,
                kv_buffer,
                qo_indptr,
                kv_indptr,
                kv_indices,
                kv_last_page_lens,
                work_indptr,
                work_info_set,
                max_seqlen_q,
                sm_scale,
                logits,
                attn_lse,
                o,
            )
        else:
            require_gfx1250_asm("mla_decode_stage1_asm_fwd")
            aiter.mla_decode_stage1_asm_fwd(
                q,
                kv_buffer,
                qo_indptr,
                kv_indptr,
                kv_indices,
                kv_last_page_lens,
                num_kv_splits_indptr,
                work_meta_data,
                work_indptr,
                work_info_set,
                max_seqlen_q,
                page_size,
                nhead_kv,
                sm_scale,
                logits,
                attn_lse,
                o,
                final_lse,
                q_scale,
                kv_scale,
                g_kv_indptr,
                cp_world_size,
                cp_rank,
                None,
                0,
                causal,
            )

        if has_partials:
            _mla_decode_reduce_v1_dispatch(
                logits,
                attn_lse,
                reduce_indptr,
                reduce_final_map,
                reduce_partial_map,
                max_seqlen_q,
                num_kv_splits,
                o,
                final_lse,
            )

    if io_transformed:
        if return_logits:
            logits = logits.view(-1, 1, ori_nhead, v_head_dim)

        if max_seqlen_q == 1 or qseqlen_folded:
            q = q.view(ori_total_s, ori_nhead, -1)
            o = o.view(ori_total_s, ori_nhead, -1)
            if final_lse is not None:
                final_lse = final_lse.view(ori_total_s, ori_nhead)
        else:
            new_o = (
                o.reshape(
                    ori_total_s // max_seqlen_q,
                    ori_nhead // nhead,
                    max_seqlen_q,
                    nhead,
                    -1,
                )
                .permute(0, 2, 1, 3, 4)
                .reshape(ori_total_s, ori_nhead, -1)
                .contiguous()
            )
            o_orig.set_(new_o)
            o = o_orig

            if final_lse is not None:
                final_lse = (
                    final_lse.reshape(
                        ori_total_s // max_seqlen_q,
                        ori_nhead // nhead,
                        max_seqlen_q,
                        nhead,
                    )
                    .permute(0, 2, 1, 3)
                    .reshape(ori_total_s, ori_nhead)
                    .contiguous()
                )

    return logits, final_lse


def _mla_decode_fwd_fake(
    q: torch.Tensor,
    kv_buffer: torch.Tensor,
    o: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_lens: torch.Tensor,
    max_seqlen_q: int,
    page_size: int = 1,
    nhead_kv: int = 1,
    sm_scale: float | None = None,
    logit_cap: float = 0.0,
    num_kv_splits: int | None = None,
    num_kv_splits_indptr: torch.Tensor | None = None,
    work_meta_data: torch.Tensor | None = None,
    work_indptr: torch.Tensor | None = None,
    work_info_set: torch.Tensor | None = None,
    reduce_indptr: torch.Tensor | None = None,
    reduce_final_map: torch.Tensor | None = None,
    reduce_partial_map: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
    kv_scale: torch.Tensor | None = None,
    intra_batch_mode: bool = False,
    return_lse: bool = False,
    g_kv_indptr: torch.Tensor | None = None,
    cp_world_size: int = 1,
    cp_rank: int = 0,
    causal: bool = True,
    kv_layout: str = "token_major",
    seq_lens: torch.Tensor | None = None,
    page_table: torch.Tensor | None = None,
    kv_csr_layout: str = "page",
    fast_mode: bool = True,
    *,
    q_aux: torch.Tensor | None = None,
    kv_aux: torch.Tensor | None = None,
    nvfp4_params: torch.Tensor | None = None,
    nvfp4_lse: torch.Tensor | None = None,
    has_partials: bool = True,
) -> torch.Tensor:
    """`lse` shaped but not filled -- a size-0 placeholder when `return_lse`
    is False, since a custom op cannot return `None`. Depends only on `o`'s
    own shape: see `_mla_decode_fwd_routed` for why that is enough.
    """
    total_s, nhead, _ = o.shape
    if return_lse:
        return torch.empty((total_s, nhead), dtype=dtypes.fp32, device=o.device)
    return torch.empty((0,), dtype=dtypes.fp32, device=o.device)


@_route(
    op="mla_decode_fwd",
    version=3,
    supersedes={1: "a later aiter release", 2: "a later aiter release"},
    fake=_mla_decode_fwd_fake,
    mutates_args=["o"],
)
def _mla_decode_fwd_routed(
    q: torch.Tensor,
    kv_buffer: torch.Tensor,
    o: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_lens: torch.Tensor,
    max_seqlen_q: int,
    page_size: int = 1,
    nhead_kv: int = 1,
    sm_scale: float | None = None,
    logit_cap: float = 0.0,
    num_kv_splits: int | None = None,
    num_kv_splits_indptr: torch.Tensor | None = None,
    work_meta_data: torch.Tensor | None = None,
    work_indptr: torch.Tensor | None = None,
    work_info_set: torch.Tensor | None = None,
    reduce_indptr: torch.Tensor | None = None,
    reduce_final_map: torch.Tensor | None = None,
    reduce_partial_map: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
    kv_scale: torch.Tensor | None = None,
    intra_batch_mode: bool = False,
    return_lse: bool = False,
    g_kv_indptr: torch.Tensor | None = None,
    cp_world_size: int = 1,
    cp_rank: int = 0,
    causal: bool = True,
    kv_layout: str = "token_major",
    seq_lens: torch.Tensor | None = None,
    page_table: torch.Tensor | None = None,
    kv_csr_layout: str = "page",
    fast_mode: bool = True,
    *,
    q_aux: torch.Tensor | None = None,
    kv_aux: torch.Tensor | None = None,
    nvfp4_params: torch.Tensor | None = None,
    nvfp4_lse: torch.Tensor | None = None,
    has_partials: bool = True,
) -> torch.Tensor:
    """MLA decode: writes the attention result in place into `o`. Returns
    `lse`, the natural-log FP32 final LSE `[total_q, nhead]` when
    `return_lse`, else a size-0 placeholder; `o` is the result, and this
    contract never returns `return_logits=True`'s partial logits -- see
    `mla_decode_fwd`, whose docstring this contract is a narrowing of.
    """
    _, lse = _mla_decode_fwd_native(
        q,
        kv_buffer,
        o,
        qo_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_lens,
        max_seqlen_q,
        page_size=page_size,
        nhead_kv=nhead_kv,
        sm_scale=sm_scale,
        logit_cap=logit_cap,
        num_kv_splits=num_kv_splits,
        num_kv_splits_indptr=num_kv_splits_indptr,
        work_meta_data=work_meta_data,
        work_indptr=work_indptr,
        work_info_set=work_info_set,
        reduce_indptr=reduce_indptr,
        reduce_final_map=reduce_final_map,
        reduce_partial_map=reduce_partial_map,
        q_scale=q_scale,
        kv_scale=kv_scale,
        intra_batch_mode=intra_batch_mode,
        return_logits=False,
        return_lse=return_lse,
        g_kv_indptr=g_kv_indptr,
        cp_world_size=cp_world_size,
        cp_rank=cp_rank,
        causal=causal,
        kv_layout=kv_layout,
        seq_lens=seq_lens,
        page_table=page_table,
        kv_csr_layout=kv_csr_layout,
        fast_mode=fast_mode,
        q_aux=q_aux,
        kv_aux=kv_aux,
        nvfp4_params=nvfp4_params,
        nvfp4_lse=nvfp4_lse,
        has_partials=has_partials,
    )
    # `_native`'s first result is `o` itself or a view/scratch of it the
    # caller is contractually told never to read when `return_logits` is
    # False (see `mla_decode_fwd`'s docstring) -- so this contract never
    # returns it; `o` is already the caller's own tensor via `mutates_args`.
    # `lse` may be `None` here (every branch but one substitutes a real
    # tensor only when `return_lse`); `mla_decode_fwd` restores that `None`
    # for its own caller, so this placeholder is this contract's business
    # alone.
    if lse is None:
        return torch.empty((0,), dtype=dtypes.fp32, device=o.device)
    return lse


# Routed on the public entry point: it is the op's one spelling, it takes no
# backend pin, and `@compile_ops` sits on the asm bindings beneath it. The
# contract is the whole signature, schedule metadata included: a provider with
# its own schedule reads what it needs from it and ignores the rest -- except
# `return_logits`, dropped entirely rather than pinned: `o` cannot stand in
# for the partial `logits` a caller may read, so only an explicit
# `return_logits=False` is routed; the default (None) and True stay on
# `_mla_decode_fwd_native`, unregistered, with their original results.
#
# v2 added has_partials, a hint that only permits skipping work: a v1
# provider that ignores it still computes the v2 result, so v1 stays
# accepted. v3 drops `logits`/`return_logits` from the registered contract:
# with `return_logits=False`, the per-split partial result `logits` is
# documented as unread by the caller (see `mla_decode_fwd`) and, depending on
# dispatch, is sometimes a view onto the mutated `o` itself -- a `fake`
# cannot assert a result doesn't alias its own mutated argument when
# sometimes it does. `o` already satisfies the contract wherever `logits`
# would have (the native path already returns `o` itself in one such
# branch), so the registered form just always uses it, and the `lse`-alone
# return follows `mla_paged_decode`'s precedent for the same reason: a custom
# op cannot return `Optional[Tensor]`, so "no lse" is a size-0 tensor instead
# of `None`, translated back to `None` here for the opted-in caller.
def mla_decode_fwd(
    q: torch.Tensor,
    kv_buffer: torch.Tensor,
    o: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_lens: torch.Tensor,
    max_seqlen_q: int,
    page_size: int = 1,
    nhead_kv: int = 1,
    sm_scale: float | None = None,  # 1.0 / (qk_head_dim**0.5)
    logit_cap: float = 0.0,
    num_kv_splits: int | None = None,  # for experts only!!!
    num_kv_splits_indptr: torch.Tensor | None = None,  # for experts only!!!
    work_meta_data: torch.Tensor | None = None,
    work_indptr: torch.Tensor | None = None,
    work_info_set: torch.Tensor | None = None,
    reduce_indptr: torch.Tensor | None = None,
    reduce_final_map: torch.Tensor | None = None,
    reduce_partial_map: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
    kv_scale: torch.Tensor | None = None,
    intra_batch_mode: bool = False,
    return_logits: bool | None = None,
    return_lse: bool = False,
    # round-robin context-parallel (CP): when cp_world_size > 1 the local KV is a
    # round-robin shard of a global sequence (global pos p -> rank p % W). The
    # kernel maps a local kv index j back to its global position g(j)=j*W+r to
    # apply the causal mask on GLOBAL positions. g_kv_indptr carries the GLOBAL
    # per-request kv_indptr (global KV length). cp_world_size==1 disables it.
    g_kv_indptr: torch.Tensor | None = None,
    cp_world_size: int = 1,
    cp_rank: int = 0,
    causal: bool = True,
    kv_layout: str = "token_major",
    seq_lens: torch.Tensor | None = None,
    page_table: torch.Tensor | None = None,
    kv_csr_layout: str = "page",
    fast_mode: bool = True,
    *,
    q_aux: torch.Tensor | None = None,
    kv_aux: torch.Tensor | None = None,
    nvfp4_params: torch.Tensor | None = None,
    nvfp4_lse: torch.Tensor | None = None,
    has_partials: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """MLA decode with explicit KV byte-layout selection -- the neutral name
    for this op; see `_mla_decode_fwd_native` for the dispatch and
    `_mla_decode_fwd_routed` for the registered contract.

    `return_logits` picks the path, and the default keeps the result every
    existing caller already gets:

    - ``None`` (default): `_mla_decode_fwd_native`, unrouted, returning
      exactly what this function returned before routing existed -- including
      the per-split FP32 partial `logits` that some dispatch branches hand
      back as the first result, which existing callers (e.g.
      op_tests/test_mla_persistent.py) read.
    - ``False``: an explicit "I only need `o` / `lse`". Routed through
      `_mla_decode_fwd_routed`, so a provider may serve it; returns
      ``(o, lse)`` with `o` mutated in place and `lse` ``None`` unless
      `return_lse`.
    - ``True``: the real per-split partial logits, native and unrouted, since
      the registered contract never returns them (see
      `_mla_decode_fwd_routed`).
    """
    if return_logits is not False:
        return _mla_decode_fwd_native(
            q,
            kv_buffer,
            o,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            max_seqlen_q,
            page_size=page_size,
            nhead_kv=nhead_kv,
            sm_scale=sm_scale,
            logit_cap=logit_cap,
            num_kv_splits=num_kv_splits,
            num_kv_splits_indptr=num_kv_splits_indptr,
            work_meta_data=work_meta_data,
            work_indptr=work_indptr,
            work_info_set=work_info_set,
            reduce_indptr=reduce_indptr,
            reduce_final_map=reduce_final_map,
            reduce_partial_map=reduce_partial_map,
            q_scale=q_scale,
            kv_scale=kv_scale,
            intra_batch_mode=intra_batch_mode,
            return_logits=bool(return_logits),
            return_lse=return_lse,
            g_kv_indptr=g_kv_indptr,
            cp_world_size=cp_world_size,
            cp_rank=cp_rank,
            causal=causal,
            kv_layout=kv_layout,
            seq_lens=seq_lens,
            page_table=page_table,
            kv_csr_layout=kv_csr_layout,
            fast_mode=fast_mode,
            q_aux=q_aux,
            kv_aux=kv_aux,
            nvfp4_params=nvfp4_params,
            nvfp4_lse=nvfp4_lse,
            has_partials=has_partials,
        )
    lse = _mla_decode_fwd_routed(
        q,
        kv_buffer,
        o,
        qo_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_lens,
        max_seqlen_q,
        page_size=page_size,
        nhead_kv=nhead_kv,
        sm_scale=sm_scale,
        logit_cap=logit_cap,
        num_kv_splits=num_kv_splits,
        num_kv_splits_indptr=num_kv_splits_indptr,
        work_meta_data=work_meta_data,
        work_indptr=work_indptr,
        work_info_set=work_info_set,
        reduce_indptr=reduce_indptr,
        reduce_final_map=reduce_final_map,
        reduce_partial_map=reduce_partial_map,
        q_scale=q_scale,
        kv_scale=kv_scale,
        intra_batch_mode=intra_batch_mode,
        return_lse=return_lse,
        g_kv_indptr=g_kv_indptr,
        cp_world_size=cp_world_size,
        cp_rank=cp_rank,
        causal=causal,
        kv_layout=kv_layout,
        seq_lens=seq_lens,
        page_table=page_table,
        kv_csr_layout=kv_csr_layout,
        fast_mode=fast_mode,
        q_aux=q_aux,
        kv_aux=kv_aux,
        nvfp4_params=nvfp4_params,
        nvfp4_lse=nvfp4_lse,
        has_partials=has_partials,
    )
    return o, (lse if return_lse else None)


# V4.0 layout constants (mirrored from op_tests/test_mla_v4_persistent.py).
_V40_DIM_NOPE = 448
_V40_DIM_ROPE = 64
_V40_DIM_QK_PACKED = 512  # NOPE 448 + dup-E8M0 14 + unused trailing pad 50


def mla_v40_decode_fwd(
    q,  # [total_q, nhead, 512]                         FP8 (NOPE+scale+pad)
    q_rope,  # [total_q, nhead, 64]                          BF16
    kv_buffer,  # [num_page, page_size, 1, 512]                 FP8
    kv_buffer_rope,  # [num_page, page_size, 1, 64]                  BF16
    o,  # [total_q, nhead, 512]                         BF16
    qo_indptr,
    kv_indptr,
    kv_indices,
    kv_last_page_lens,
    max_seqlen_q,
    work_indptr,
    work_info_set,
    reduce_indptr,
    reduce_final_map,
    reduce_partial_map,
    sm_scale=None,  # default 1.0/sqrt(512)
    return_lse=False,
    attn_sink=None,  # optional [nhead] fp32: per-head sink logit (virtual K, zero V)
):
    """
    V4.0 MLA decode router. Picks a suitable backend (HK persistent today;
    asm / triton / gluon / flydsl as they land) given the layout, dtype, and
    target chip. Writes attention output into `o` in-place; returns
    `(logits, final_lse)` for the caller (final_lse is None unless
    return_lse=True).

    attn_sink (optional): [nhead] fp32. Per-head bias logit treated as a
    virtual K column with zero V. The kernel folds it into the LAST
    split's running denominator (gated by kv_offset == 0); the reducer's
    standard formula then routes exp(sink) into the global denominator
    exactly once.
    """
    device = q.device
    total_s, nhead, v_head_dim = o.shape

    assert q.shape[-1] == _V40_DIM_QK_PACKED, (
        f"mla_v40_decode_fwd: packed Q last dim must be {_V40_DIM_QK_PACKED}, "
        f"got q.shape={tuple(q.shape)}"
    )
    assert kv_buffer.shape[-1] == _V40_DIM_QK_PACKED, (
        f"mla_v40_decode_fwd: packed KV last dim must be {_V40_DIM_QK_PACKED}, "
        f"got kv_buffer.shape={tuple(kv_buffer.shape)}"
    )
    assert q_rope.shape[-1] == _V40_DIM_ROPE, (
        f"mla_v40_decode_fwd: Q rope last dim must be {_V40_DIM_ROPE}, "
        f"got q_rope.shape={tuple(q_rope.shape)}"
    )
    assert kv_buffer_rope.shape[-1] == _V40_DIM_ROPE, (
        f"mla_v40_decode_fwd: KV rope last dim must be {_V40_DIM_ROPE}, "
        f"got kv_buffer_rope.shape={tuple(kv_buffer_rope.shape)}"
    )

    if sm_scale is None:
        sm_scale = 1.0 / ((_V40_DIM_NOPE + _V40_DIM_ROPE) ** 0.5)  # 1/sqrt(512)

    page_size = kv_buffer.shape[1]

    logits = torch.empty(
        (reduce_partial_map.size(0) * max_seqlen_q, 1, nhead, v_head_dim),
        dtype=dtypes.fp32,
        device=device,
    )
    attn_lse = torch.empty(
        (reduce_partial_map.size(0) * max_seqlen_q, 1, nhead, 1),
        dtype=dtypes.fp32,
        device=device,
    )
    final_lse = (
        torch.empty((total_s, nhead), dtype=dtypes.fp32, device=device)
        if return_lse
        else None
    )

    use_hk = (
        get_gfx() == "gfx950"
        and nhead * max_seqlen_q in (64, 128)
        and q.dtype == dtypes.fp8
        and kv_buffer.dtype == dtypes.fp8
        and q_rope.dtype == dtypes.bf16
        and kv_buffer_rope.dtype == dtypes.bf16
        and page_size in (1, 64)
        and is_experimental_enabled()
    )

    if use_hk:
        aiter.hk_mla_v40_decode_fwd(
            q,
            q_rope,
            kv_buffer,
            kv_buffer_rope,
            qo_indptr,
            kv_indices,
            kv_last_page_lens,
            work_indptr,
            work_info_set,
            max_seqlen_q,
            sm_scale,
            logits,
            attn_lse,
            o,
            attn_sink,
        )
    else:
        # TODO: dispatch to asm / triton / gluon / flydsl V4.0 backends once
        # they land. Today HK is the only available implementation.
        raise NotImplementedError(
            f"mla_v40_decode_fwd: no backend available for "
            f"gfx={get_gfx()} nhead={nhead} max_seqlen_q={max_seqlen_q} "
            f"q.dtype={q.dtype} kv_buffer.dtype={kv_buffer.dtype} "
            f"q_rope.dtype={q_rope.dtype} kv_buffer_rope.dtype={kv_buffer_rope.dtype} "
            f"page_size={page_size} experimental={is_experimental_enabled()}"
        )

    aiter.mla_reduce_v1(
        logits,
        attn_lse,
        reduce_indptr,
        reduce_final_map,
        reduce_partial_map,
        max_seqlen_q,
        0,
        o,
        final_lse,
    )

    return logits, final_lse


def mla_prefill_fwd(
    q,  # [num_seqs, num_heads, head_size]
    kv_buffer,  # [num_page, page_size, num_kv_heads, kv_lora_rank + qk_rope_head_dim]
    o,  # [num_seqs, num_heads, v_head_dim]
    qo_indptr,
    kv_indptr,
    kv_indices,
    kv_last_page_lens,
    max_seqlen_q,
    sm_scale=None,  # 1.0 / (qk_head_dim**0.5)
    logit_cap=0.0,
    num_kv_splits=None,  # for experts only!!!
):
    require_gfx1250_asm("mla_prefill_asm_fwd")
    device = q.device
    _num_page, _page_size, _nhead_kv, qk_head_dim = kv_buffer.shape
    assert logit_cap <= 0, f"{logit_cap=} is not support yet"
    if sm_scale is None:
        sm_scale = 1.0 / (qk_head_dim**0.5)
    bs, nhead, v_head_dim = o.shape

    num_kv_splits = 1

    logits = o.view(bs, num_kv_splits, nhead, v_head_dim)
    # logits = torch.empty(
    #     (bs, num_kv_splits, nhead, v_head_dim), dtype=dtypes.fp32, device=device
    # )
    attn_lse = torch.empty(
        (bs, num_kv_splits, nhead, 1), dtype=dtypes.fp32, device=device
    )

    aiter.mla_prefill_asm_fwd(
        q,
        kv_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_lens,
        max_seqlen_q,
        sm_scale,
        logits,
        attn_lse,
    )

    # return logits.view(bs, nhead, v_head_dim).to(o.dtype), attn_lse
    return o.view(bs, nhead, v_head_dim), attn_lse


def mla_prefill_ps_fwd(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    output: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_page_indices: torch.Tensor,
    work_indptr: torch.Tensor | None,
    work_info_set: torch.Tensor | None,
    max_seqlen_q: int,
    is_causal: bool,
    reduce_indptr: torch.Tensor | None = None,
    reduce_final_map: torch.Tensor | None = None,
    reduce_partial_map: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    return_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Returns `(output, final_lse)`, where `final_lse` is `None` unless `return_lse`.

    `return_lse` should match the `need_lse` used to build the metadata.
    """
    require_gfx1250_asm("mla_prefill_ps_asm_fwd")
    device = Q.device
    total_s, nhead, v_head_dim = output.shape
    if softmax_scale is None:
        softmax_scale = 1.0 / (v_head_dim**0.5)

    tile_q = 256
    logits = torch.empty(
        (reduce_partial_map.size(0) * tile_q, nhead, v_head_dim),
        dtype=dtypes.fp32,
        device=device,
    )
    attn_lse = torch.empty(
        (reduce_partial_map.size(0) * tile_q, nhead), dtype=dtypes.fp32, device=device
    )
    final_lse = (
        torch.empty((total_s, nhead), dtype=dtypes.fp32, device=device)
        if return_lse
        else None
    )

    aiter.mla_prefill_ps_asm_fwd(
        Q,
        K,
        V,
        qo_indptr,
        kv_indptr,
        kv_page_indices,
        work_indptr,
        work_info_set,
        max_seqlen_q,
        softmax_scale,
        is_causal,
        logits,
        attn_lse,
        output,
        q_scale,
        k_scale,
        v_scale,
    )

    aiter.mla_reduce_v1(
        logits,
        attn_lse,
        reduce_indptr,
        reduce_final_map,
        reduce_partial_map,
        tile_q,
        0,
        output,
        final_lse,
    )

    return output.view(total_s, nhead, v_head_dim), final_lse


@triton.jit
def _mla_prefill_reduce_kernel(
    # Input tensors
    partial_output_ptr,  # [padded_num_tokens * available_tgs, num_head_q, v_head_dim]
    partial_lse_ptr,  # [padded_num_tokens * available_tgs, num_head_q]
    # Metadata tensors
    reduce_indptr_ptr,  # [num_reduce_groups + 1]
    reduce_final_map_ptr,  # [num_reduce_groups, 2]: [qo_start, qo_end]
    reduce_partial_map_ptr,  # [num_partial_tiles]: [partial_qo_loc]
    # Output tensor
    output_ptr,  # [total_tokens, num_head_q, v_head_dim]
    # Strides
    stride_po_tok,
    stride_po_head,
    stride_po_dim,
    stride_lse_tok,
    stride_lse_head,
    stride_o_tok,
    stride_o_head,
    stride_o_dim,
    # Constants
    TILE_Q: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    MAX_PARTIALS: tl.constexpr,
):
    """
    Each program processes one (reduce_group, head, token) combination.
    Grid: (num_reduce_groups, num_heads, TILE_Q)

    All heads are uniformly split and reduced together.
    """
    group_id = tl.program_id(0)
    head_id = tl.program_id(1)
    tok_offset = tl.program_id(2)  # q_tile

    # Load reduce group metadata (read once per block)
    start_idx = tl.load(reduce_indptr_ptr + group_id)
    end_idx = tl.load(reduce_indptr_ptr + group_id + 1)
    num_partials = end_idx - start_idx

    if num_partials == 0:
        return

    # Load final map: [qo_start, qo_end]
    final_map_offset = group_id * 2
    qo_start = tl.load(reduce_final_map_ptr + final_map_offset + 0)
    qo_end = tl.load(reduce_final_map_ptr + final_map_offset + 1)

    q_len = qo_end - qo_start
    tok_id = tok_offset

    # Skip if beyond valid range
    if tok_id >= q_len:
        return

    # compute max LSE and collect LSE values
    max_lse = -float("inf")
    lse_values = tl.zeros((MAX_PARTIALS,), dtype=tl.float32) - float("inf")

    for p_idx in range(num_partials):
        if p_idx < num_partials:
            partial_qo_loc = tl.load(reduce_partial_map_ptr + start_idx + p_idx)

            lse_offset = (
                partial_qo_loc + tok_id
            ) * stride_lse_tok + head_id * stride_lse_head
            lse = tl.load(partial_lse_ptr + lse_offset)

            is_valid = lse == lse  # noqa: PLR0124
            lse = tl.where(is_valid, lse, -float("inf"))

            lse_values = tl.where(tl.arange(0, MAX_PARTIALS) == p_idx, lse, lse_values)

            # Update max
            max_lse = tl.maximum(max_lse, lse)

    # compute sum_exp
    sum_exp = 0.0
    for p_idx in tl.static_range(MAX_PARTIALS):
        if p_idx < num_partials:
            # Extract the lse value for this partition
            lse = tl.sum(tl.where(tl.arange(0, MAX_PARTIALS) == p_idx, lse_values, 0.0))
            exp_val = tl.exp(lse - max_lse)
            sum_exp += exp_val

    final_lse = max_lse + tl.log(sum_exp)

    # accumulate weighted outputs in chunks
    # Process V_HEAD_DIM in chunks of BLOCK_DIM
    num_dim_blocks = tl.cdiv(V_HEAD_DIM, BLOCK_DIM)

    for dim_block_id in range(num_dim_blocks):
        dim_offs = dim_block_id * BLOCK_DIM + tl.arange(0, BLOCK_DIM)
        dim_mask = dim_offs < V_HEAD_DIM

        acc = tl.zeros((BLOCK_DIM,), dtype=tl.float32)

        for p_idx in tl.static_range(MAX_PARTIALS):
            if p_idx < num_partials:
                partial_qo_loc = tl.load(reduce_partial_map_ptr + start_idx + p_idx)

                # Extract lse value
                lse = tl.sum(
                    tl.where(tl.arange(0, MAX_PARTIALS) == p_idx, lse_values, 0.0)
                )

                scale = tl.exp(lse - final_lse)

                # load partial output
                out_offset = (
                    (partial_qo_loc + tok_id) * stride_po_tok
                    + head_id * stride_po_head
                    + dim_offs * stride_po_dim
                )
                partial_out = tl.load(
                    partial_output_ptr + out_offset, mask=dim_mask, other=0.0
                )

                # Handle NaN in output (NaN != NaN)
                is_valid_out = partial_out == partial_out  # noqa: PLR0124
                partial_out = tl.where(is_valid_out, partial_out, 0.0)

                acc += scale * partial_out

        output_offset = (
            (qo_start + tok_id) * stride_o_tok
            + head_id * stride_o_head
            + dim_offs * stride_o_dim
        )
        tl.store(
            output_ptr + output_offset,
            acc.to(output_ptr.dtype.element_ty),
            mask=dim_mask,
        )


def mla_prefill_reduce_triton(
    partial_output: torch.Tensor,  # [padded_num_tokens * available_tgs, num_head_q, v_head_dim]
    partial_lse: torch.Tensor,  # [padded_num_tokens * available_tgs, num_head_q]
    reduce_indptr: torch.Tensor,  # [num_reduce_groups + 1], int32
    reduce_final_map: torch.Tensor,  # [num_reduce_groups, 2], int32: [qo_start, qo_end]
    reduce_partial_map: torch.Tensor,  # [num_partial_tiles], int32: [partial_qo_loc]
    output: torch.Tensor,  # [total_tokens, num_head_q, v_head_dim], output buffer
    tile_q: int = 256,  # Q tile size (for padding)
    max_partials_static: (
        int | None
    ) = None,  # Maximum number of partials, defaults to num_cu
) -> None:
    """Triton version of mla_prefill_reduce.
    All heads are uniformly split and reduced together.
    """
    MAX_PARTIALS_STATIC = (
        max_partials_static if max_partials_static is not None else get_cu_num()
    )

    num_reduce_groups = reduce_indptr.shape[0] - 1
    _, num_heads, v_head_dim = partial_output.shape

    if num_reduce_groups == 0:
        return

    # Check max_partials doesn't exceed the fixed constant in kernel
    max_partials = 0
    for i in range(num_reduce_groups):
        num_p = (reduce_indptr[i + 1] - reduce_indptr[i]).item()
        max_partials = max(max_partials, num_p)

    if max_partials > MAX_PARTIALS_STATIC:
        raise ValueError(
            f"max_partials={max_partials} exceeds MAX_PARTIALS_STATIC={MAX_PARTIALS_STATIC}. "
            "Consider increasing MAX_PARTIALS_STATIC."
        )

    # Choose block size for v_head_dim chunks
    BLOCK_DIM = 64
    if v_head_dim <= 64:
        BLOCK_DIM = triton.next_power_of_2(v_head_dim)

    # Grid: (num_reduce_groups, num_heads, TILE_Q)
    grid = (num_reduce_groups, num_heads, tile_q)

    _mla_prefill_reduce_kernel[grid](
        partial_output,
        partial_lse,
        reduce_indptr,
        reduce_final_map,
        reduce_partial_map,
        output,
        # Strides
        partial_output.stride(0),
        partial_output.stride(1),
        partial_output.stride(2),
        partial_lse.stride(0),
        partial_lse.stride(1),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        # Constants
        TILE_Q=tile_q,
        V_HEAD_DIM=v_head_dim,
        BLOCK_DIM=BLOCK_DIM,
        MAX_PARTIALS=MAX_PARTIALS_STATIC,
        num_warps=4,
    )


def mla_prefill_reduce(
    partial_output: torch.Tensor,  # [padded_num_tokens * available_tgs, num_head_q, v_head_dim]
    partial_lse: torch.Tensor,  # [padded_num_tokens * available_tgs, num_head_q]
    reduce_indptr: torch.Tensor,  # [num_reduce_groups + 1], int32
    reduce_final_map: torch.Tensor,  # [num_reduce_groups, 2], int32: [qo_start, qo_end]
    reduce_partial_map: torch.Tensor,  # [num_partial_tiles], int32: [partial_qo_loc]
    output: torch.Tensor,  # [total_tokens, num_head_q, v_head_dim], output buffer
    tile_q: int = 256,  # Q tile size (for padding)
    use_triton: bool = True,  # Whether to use Triton kernel
) -> None:

    if True:
        try:
            return mla_prefill_reduce_triton(
                partial_output,
                partial_lse,
                reduce_indptr,
                reduce_final_map,
                reduce_partial_map,
                output,
                tile_q,
            )
        except Exception as e:  # noqa: BLE001
            print(f"Warning: Triton reduce failed ({e}), falling back to PyTorch")

    # torch implementation, just for reference
    num_reduce_groups = reduce_indptr.shape[0] - 1
    device = partial_output.device
    dtype = partial_output.dtype
    _, num_heads, _v_head_dim = partial_output.shape

    for group_id in range(num_reduce_groups):
        start_idx = reduce_indptr[group_id].item()  # 0
        end_idx = reduce_indptr[group_id + 1].item()  # 2
        num_partials = end_idx - start_idx

        if num_partials == 0:
            continue

        final_map = reduce_final_map[group_id]
        qo_start = final_map[0].item()
        qo_end = final_map[1].item()

        q_len = qo_end - qo_start  # actual length (may be < tile_q for last tile)
        read_len = tile_q

        # Collect partial indices
        partial_indices = []
        for partial_idx in range(start_idx, end_idx):
            partial_qo_loc = reduce_partial_map[partial_idx].item()
            partial_indices.append(partial_qo_loc)

        # Process all heads together
        for head_idx in range(num_heads):
            partial_lses = []
            partial_outputs = []

            for partial_qo_loc in partial_indices:
                lse = partial_lse[partial_qo_loc : partial_qo_loc + read_len, head_idx]
                partial_lses.append(lse)

                out = partial_output[
                    partial_qo_loc : partial_qo_loc + read_len, head_idx, :
                ]
                partial_outputs.append(out)

            if len(partial_lses) == 0:
                continue

            partial_lses = torch.stack(partial_lses, dim=0)  # [K, tile_q]
            partial_outputs = torch.stack(partial_outputs, dim=0)  # [K, tile_q, D]

            nan_mask = torch.isnan(partial_lses)  # [K, tile_q]
            neg_inf = torch.tensor(float("-inf"), device=device, dtype=dtype)
            zero = torch.tensor(0.0, device=device, dtype=dtype)

            partial_lses_clean = torch.where(nan_mask, neg_inf, partial_lses)

            max_lse = torch.max(partial_lses_clean, dim=0)[0]  # [tile_q]

            # Compute sum_exp (NaN values contribute 0 to sum)
            # exp(-inf - max) = 0, so NaN values are automatically excluded
            sum_exp = torch.sum(
                torch.where(
                    nan_mask, zero, torch.exp(partial_lses - max_lse.unsqueeze(0))
                ),
                dim=0,
            )

            final_lse = max_lse + torch.log(sum_exp)

            scales = torch.exp(partial_lses_clean - final_lse.unsqueeze(0)).unsqueeze(
                -1
            )  # [K, tile_q, 1]

            nan_output_mask = torch.isnan(partial_outputs)  # [K, tile_q, D]
            partial_outputs_clean = torch.where(nan_output_mask, zero, partial_outputs)

            final_output = torch.sum(
                partial_outputs_clean * scales, dim=0
            )  # [tile_q, v_head_dim]

            output[qo_start:qo_end, head_idx, :] = final_output[:q_len, :]


def _mla_decode_fwd_v4_nm_resolve_num_kv_splits(
    num_seqs: int,
    total_kv: int,
    num_heads: int,
    max_seqlen_q: int,
    dtype: torch.dtype,
    num_kv_splits: int | None,
) -> int:
    """Host-only split-count resolution shared by the native launch and its
    fake: both must agree on `num_kv_splits` when it is not given explicitly,
    since it sizes `logits` / `attn_lse`. Depends only on shapes/dtype, never
    on tensor contents, so it is meta-tensor-safe.
    """
    tg_factor = max(1, -(-num_heads // 64))  # ceil(num_heads / 64)
    # v4 nm forces occupancy-only split selection (ignore_total_kv=1): see
    # `_mla_decode_fwd_v4_nm_native`.
    return _get_num_kv_splits(
        num_kv_splits,
        num_seqs,
        total_kv,
        num_heads,
        max_seqlen_q,
        dtype,
        tg_factor,
        ignore_total_kv=1,
    )


# ---------------------------------------------------------------------------
# DSv4 MLA -- additive entry point. Does NOT touch any existing
#   gqa_ratio=64, sub_Q=64, page_size=1, q_dtype=fp8, kv_dtype=fp8
# ---------------------------------------------------------------------------
def _mla_decode_fwd_v4_nm_native(
    q: torch.Tensor,  # [total_query_len, num_heads, head_size]   FP8 packed Q+e8m0
    qrope: torch.Tensor,  # [total_query_len, num_heads, kv_rotary]   BF16
    kv_buffer: torch.Tensor,  # [num_page, page_size, num_kv_heads, dim_qk_packed]
    kvrope: torch.Tensor,  # [num_page, page_size, num_kv_heads, kv_rotary]
    output: torch.Tensor,  # [total_query_len, num_heads, v_head_dim]  BF16 (used for out_16_nosplit=1)
    qo_indptr: torch.Tensor,  # [num_seqs+1]
    kv_indptr: torch.Tensor,  # [num_seqs+1]
    kv_page_indices: torch.Tensor,  # [num_page_used]
    max_seqlen_q: int,
    *,
    sink: torch.Tensor,  # REQUIRED [num_heads] FP32 -- attention sink logit
    split_indptr: (
        torch.Tensor | None
    ) = None,  # [num_seqs+1] int32; auto-built by get_meta_param if None
    sm_scale: float | None = None,  # ignored on v4 nm; kernel hardcodes 1/sqrt(512)
    out_16_nosplit: int = 0,  # DEPRECATED/IGNORED: derived internally from num_kv_splits (V3-style)
    num_kv_splits: (
        int | None
    ) = None,  # None -> auto-pick via V3 get_meta_param heuristic
    logits: torch.Tensor | None = None,
    attn_lse: torch.Tensor | None = None,
    kv_last_page_lens: (
        torch.Tensor | None
    ) = None,  # [num_seqs] int32; OPTIONAL, defaults None. Unused on
    # the nm path (page_size=1 -> kv_seq_len comes from the token-level kv_indptr).
    # None flows through to a nullptr kernarg; the host guards the deref and the
    # kernel never loads through it, so no buffer is allocated.
) -> tuple[torch.Tensor, torch.Tensor]:
    """v4 MLA decode forward: the real launch, with `logits` / `attn_lse`
    settled. Not public; see `mla_decode_fwd_v4_nm`.

    Loads and launches the shipped `.co` directly from Python
    (aiter/ops/asm/mla_decode_v4.py). Returns
    `(logits, attn_lse)` -- both 4D, in **kernel-native layout**:
        logits:   [total_q, num_kv_splits, num_heads, v_head_dim]   FP32
        attn_lse: [total_q, num_kv_splits, num_heads, 1]            FP32
    where `total_q = num_seqs * max_seqlen_q` and
    `num_heads = num_kv_heads * gqa_ratio` (gqa-flattened, mirrors V3
    convention).

    Single-pass mode (`num_kv_splits == 1`):
      V3-style: the kernel ALWAYS writes the final packed-BF16 result straight
      into `output` (zero-copy). `out_16_nosplit` is derived internally (=1
      here) and the caller-facing arg is ignored. The returned `logits` is a
      BF16 view aliased onto `output` (shape [total_q, 1, num_heads,
      v_head_dim]); read the per-token result from `output` (or `logits[:, 0]`,
      same bytes). There is no separate FP32 partial to reduce.

    Split-count selection (`num_kv_splits`):
      `None` (default) auto-picks the split count via V3's `get_meta_param`
      heuristic (CU-occupancy x HBM-efficiency, capped by the fp8 min block
      for the kernel tile) -- identical to `mla_decode_fwd`'s non-persistent
      path. Pass an explicit int to override. Note V4 nm is always
      non-persistent, so only that branch of `get_meta_param` applies.
      Callers that know their per-seq KV length (and CUDA-graph callers,
      whose `kv_page_indices` is typically capacity-sized) should pick it
      with `get_mla_v4_nm_num_kv_splits` and pass it with the uniform
      `split_indptr` `[0, s, 2s, ...]`.

    Multi-pass mode (`num_kv_splits > 1`):
      1. If `split_indptr` is None, build a uniform one:
         `[0, N, 2N, ..., bs*N]` so every seq uses all N passes. When
         `num_kv_splits` is auto-picked, `get_meta_param` returns this
         indptr directly.
      2. Force `out_16_nosplit = 0` -- the kernel's bf16-direct-write path
         does not support multi-pass.
      3. After the kernel returns FP32 partials, a triton kernel
         (`_fwd_kernel_stage2_dchunk` on small gfx950 grids, else V3's
         `_fwd_kernel_stage2_asm`) performs the FlashAttention LSE merge across
         `num_kv_splits` and writes the result into the BF16 `output` tensor.

    Fused multi-pass (gfx1250, `2 <= num_kv_splits <= 16`, variant listed in
    `mla_v4_fused_asm.csv`, e.g. qh32 decode):
      stage1 and the cross-split merge run in ONE cluster launch (no triton
      stage2); the final BF16 result is written into `output`. The fp32
      partial scratch uses a padded slot of `(num_heads + 1) * v_head_dim`
      elements, so it is allocated here unless the caller passes `logits` in
      that native shape `[total_q, num_kv_splits, (num_heads+1)*v_head_dim]`
      (a caller `logits` in the regular 4D shape is ignored). The returned
      `logits` / `attn_lse` are kernel scratch, viewed as
      `[total_q, num_kv_splits, num_heads, v_head_dim]` / the regular lse
      shape; read the result from `output`. `num_kv_splits > 16` keeps the
      stage1 + stage2 path. Set `AITER_MLA_V4_FUSED=0` to force stage1 +
      stage2 everywhere.

      `sink` (REQUIRED, keyword-only):
      Per-Q-head attention sink logit, total `num_heads` FP32 values
      (= `num_kv_heads * gqa_ratio`). Adds a virtual K-column of logit
      `sink[h]` to the softmax denominator for head `h`; the same
      value is shared across ALL q_token positions.

    """
    require_gfx1250_asm("mla_decode_v4_asm")
    runtime_gfx = get_gfx_from_device(q.device)
    num_seqs = qo_indptr.shape[0] - 1
    num_heads = q.size(1)
    v_head_dim = output.size(2)
    num_kv_heads = kv_buffer.size(2)
    gqa_ratio = num_heads // num_kv_heads

    # ---- sink shape / dtype validation -----------------------------------
    expected_sink_size = num_heads
    if sink.dtype != dtypes.fp32:
        raise ValueError(
            f"mla_decode_fwd_v4_nm: `sink` must be FP32, got {sink.dtype}."
        )
    if not sink.is_contiguous():
        raise ValueError(
            f"mla_decode_fwd_v4_nm: `sink` must be contiguous (the kernel "
            f"reads it as a flat fp32 buffer). Got strides={sink.stride()}."
        )
    if sink.numel() != expected_sink_size:
        raise ValueError(
            f"mla_decode_fwd_v4_nm: `sink` numel {sink.numel()} != expected "
            f"{expected_sink_size} (= num_heads = "
            f"num_kv_heads({num_kv_heads}) * gqa_ratio({gqa_ratio})). "
            f"Accepted shapes: ({num_heads},) flat or "
            f"({num_kv_heads}, {gqa_ratio}) 2D row-major. Under-sized "
            f"buffers silently OOB into HBM padding. "
        )
    if sink.device != q.device:
        raise ValueError(
            f"mla_decode_fwd_v4_nm: `sink` must live on the same device as "
            f"`q` (got sink={sink.device}, q={q.device})."
        )

    # ---- V3-style split-count + split_indptr resolution -------------------
    # Port of mla_decode_fwd's non-persistent branch (line ~204), adapted to
    # V4 nm's stricter buffer contract. V4 nm is always non-persistent, so we
    # only need that branch (no work_meta_data / persistent path).
    #
    #   num_kv_splits is None  -> auto-pick via get_meta_param's
    #       CU-occupancy x HBM-efficiency heuristic (and take the matching
    #       uniform indptr it returns, an int32/torch.int cuda tensor).
    #   num_kv_splits given     -> RESPECT it verbatim. The caller may have
    #       pre-allocated logits/attn_lse sized to exactly this split count
    #       (see test_v4_nm_multi_split_covers_full_kv), so we must NOT route
    #       an explicit value back through get_meta_param's fp8 cap (which
    #       could shrink it and desync the buffer shapes). Only synthesize a
    #       uniform split_indptr if the caller didn't pass one.
    # The fused kernel does not consume split_indptr and therefore only supports
    # the uniform map synthesized below. Conservatively retain the two-stage
    # path whenever the caller supplies a map; inspecting a CUDA tensor here
    # would introduce a host synchronization and break graph capture.
    fused_split_map_is_uniform = split_indptr is None
    total_kv = kv_page_indices.shape[0]
    if num_kv_splits is None or split_indptr is None:
        tg_factor = max(1, -(-num_heads // 64))  # ceil(num_heads / 64)
        # v4 nm forces occupancy-only split selection: ignore total_kv so the
        # split count is driven purely by CU occupancy (drops the avg_kv HBM
        # term + fp8 min-block cap in get_meta_param).
        ignore_total_kv = 1
        meta_num_kv_splits, meta_split_indptr = get_meta_param(
            num_kv_splits,
            num_seqs,
            total_kv,
            num_heads,
            max_seqlen_q,
            q.dtype,
            tg_factor,
            ignore_total_kv,
        )
        if num_kv_splits is None:
            num_kv_splits = meta_num_kv_splits
        if split_indptr is None:
            split_indptr = meta_split_indptr.to(device=q.device, dtype=torch.int32)

    out_16_nosplit = 1 if num_kv_splits == 1 else 0

    # ---- Allocate splitData / splitLse in KERNEL-NATIVE layout --------------
    # kernel-native layout:   [num_seqs, max_seqlen_q, num_kv_splits, num_heads, v_head_dim]
    # where num_heads = num_kv_heads * gqa_ratio (the gqa-flattened head dim
    # used by V3's `_fwd_kernel_stage2_asm` triton merge).
    #
    # The reference host harness then transposes `(max_seqlen_q,
    # num_kv_splits)` *before* its host-side reduce so
    # the public-facing dump shape becomes
    #   [num_seqs, num_kv_splits, num_kv_heads, max_seqlen_q*gqa_ratio, v_head_dim]
    # We *don't* do that reorder here. Instead we keep the kernel-native
    # layout and feed it straight into `_fwd_kernel_stage2_asm` which
    # takes explicit per-axis stride args.
    #
    # The 4D contiguous view `[total_q, num_kv_splits, num_heads, dv]` is
    # bit-equivalent to the kernel's native write order because:
    #   total_q (= num_seqs * max_seqlen_q) is contiguous-row-major over
    #   (batch, q_logical), exactly matching the kernel's outer two axes.
    total_q = num_seqs * max_seqlen_q
    num_heads = num_kv_heads * gqa_ratio  # gqa-flattened head dim

    expected_logits_shape = (total_q, num_kv_splits, num_heads, v_head_dim)
    expected_lse_shape = (total_q, num_kv_splits, num_heads, 1)

    fused = (
        is_mla_v4_fused_eligible(q, kv_buffer, max_seqlen_q, num_kv_splits)
        if fused_split_map_is_uniform
        else False
    )
    if fused:
        slot = mla_v4_fused_slot_f32(num_heads, v_head_dim)
        fused_logits_shape = (total_q, num_kv_splits, slot)
        if logits is not None and tuple(logits.shape) == fused_logits_shape:
            scratch = logits
        elif logits is None or tuple(logits.shape) == expected_logits_shape:
            # Write-only scratch: empty splits are never read back.
            scratch = torch.empty(
                fused_logits_shape, dtype=dtypes.fp32, device=q.device
            )
        else:
            raise ValueError(
                f"mla_decode_fwd_v4_nm: caller-provided `logits` has shape "
                f"{tuple(logits.shape)}, expected {fused_logits_shape} (fused "
                f"native) or {expected_logits_shape}."
            )
        if attn_lse is None:
            attn_lse = torch.empty(
                expected_lse_shape, dtype=dtypes.fp32, device=q.device
            )
        elif tuple(attn_lse.shape) != expected_lse_shape:
            raise ValueError(
                f"mla_decode_fwd_v4_nm: caller-provided `attn_lse` has shape "
                f"{tuple(attn_lse.shape)}, expected {expected_lse_shape}."
            )
        mla_decode_v4_fused_asm_gfx1250(
            q,
            qrope,
            kv_buffer,
            kvrope,
            qo_indptr,
            kv_indptr,
            kv_page_indices,
            sink,
            scratch,
            attn_lse,
            output,
            max_seqlen_q,
            int(num_kv_splits),
            kv_last_page_lens,
        )
        logits = scratch.as_strided(
            expected_logits_shape,
            (num_kv_splits * slot, slot, v_head_dim, 1),
        )
        return logits, attn_lse

    if out_16_nosplit != 0:
        # V3-style zero-copy final output. When out_16_nosplit=1 (single-pass),
        # the kernel writes the final DENSELY-PACKED BF16 result into ptr_R
        # (= the `logits`/splitData buffer).
        logits = output.view(expected_logits_shape)
    elif logits is None:
        logits = torch.empty(
            expected_logits_shape,
            dtype=dtypes.fp32,
            device=q.device,
        )
    elif tuple(logits.shape) != expected_logits_shape:
        raise ValueError(
            f"mla_decode_fwd_v4_nm: caller-provided `logits` has shape "
            f"{tuple(logits.shape)}, expected {expected_logits_shape} "
            f"(kernel-native layout: [total_q, num_kv_splits, num_heads, v_head_dim] "
            f"with total_q=num_seqs*max_seqlen_q and num_heads=num_kv_heads*gqa_ratio). "
            f"NOTE: this differs from the older 5D shape "
            f"[num_seqs, num_kv_splits, num_kv_heads, max_seqlen_q*gqa_ratio, v_head_dim]; "
            f"the wrapper now keeps the kernel-native layout to skip a permute+copy "
            f"and feed `_fwd_kernel_stage2_asm` directly. Pass logits=None to let "
            f"the wrapper allocate, or update your shape to the new layout."
        )
    if attn_lse is None:
        attn_lse = torch.empty(
            expected_lse_shape,
            dtype=dtypes.fp32,
            device=q.device,
        )
    elif tuple(attn_lse.shape) != expected_lse_shape:
        raise ValueError(
            f"mla_decode_fwd_v4_nm: caller-provided `attn_lse` has shape "
            f"{tuple(attn_lse.shape)}, expected {expected_lse_shape}. See the "
            f"note in the `logits` shape error above for details."
        )

    # softmax_scale is ignored by the v4 nm kernel (hardcodes 1/sqrt(512));
    # we still pass *something* through to satisfy the C ABI.
    sm_scale_arg = 0.0 if sm_scale is None else float(sm_scale)

    # Per-seq valid split count writeback buffer (mirrors the stage1 path above).
    # Left uninitialized: the valid-split-exporting decode kernel writes the real
    # (valid) count before stage2 reads it, so pre-filling is dead work.
    valid_split_count = torch.empty((num_seqs,), dtype=dtypes.i32, device=q.device)

    use_valid_split_count_reduce = int(num_kv_splits > 1)

    mla_decode_v4_asm(
        q,
        qrope,
        kv_buffer,
        kvrope,
        qo_indptr,
        kv_indptr,
        kv_page_indices,
        split_indptr,
        sink,
        logits,
        attn_lse,
        output,
        valid_split_count,
        max_seqlen_q,
        sm_scale_arg,
        int(out_16_nosplit),
        int(num_kv_splits),
        use_valid_split_count_reduce,
        kv_last_page_lens,  # tail: unused on nm path, None -> nullptr
    )

    # ---- Cross-split FlashAttention merge (triton stage 2) ----------------
    if num_kv_splits > 1:
        device = logits.device
        Lv = v_head_dim
        BLOCK_DV = triton.next_power_of_2(Lv)
        # mgc = reduce's per-split KV granularity. On gfx950 the v4 nm decode
        # tiles at SUB_KV=32, so mgc must be 32 (not 64): otherwise cdiv(kv, mgc)
        # floors below the per-seq valid split count the kernel exports and drops
        # a short seq's splits (that mismatch is what previously required the host
        # ragged rebuild). Other archs keep the original mgc=64 for the gqa16/8
        # single-token tile.
        if max_seqlen_q == 1 and num_heads in (8, 16):
            mgc = 32 if runtime_gfx == "gfx950" else 64
        else:
            mgc = 16

        # One CTA per (seq, head) underfills the GPU on a small grid; larger
        # grids are bandwidth-bound. Tuned on gfx950 for auto-pick split counts.
        if (
            runtime_gfx == "gfx950"
            and num_kv_splits <= _V4_NM_MAX_SPLITS
            and num_seqs * num_heads <= 2048
        ):
            _launch_stage2_dchunk(
                logits,
                attn_lse,
                output,
                qo_indptr,
                kv_indptr,
                split_indptr,
                valid_split_count,
                num_seqs,
                num_heads,
                num_kv_splits,
                Lv,
                mgc,
            )
            return logits, attn_lse

        final_lse_buf = torch.empty((1,), dtype=dtypes.fp32, device=device)

        _fwd_kernel_stage2_asm[(num_seqs, num_heads)](
            logits,  # Mid_O   [total_q, num_kv_splits, num_heads, dv]
            attn_lse,  # Mid_lse [total_q, num_kv_splits, num_heads, 1]
            output,  # final O [total_q, num_heads, dv]   BF16
            final_lse_buf,
            qo_indptr,
            kv_indptr,
            kv_last_page_lens,
            split_indptr,  # num_kv_splits_indptr
            valid_split_count,  # [num_seqs] i32; written by the asm kernel
            attn_lse.stride(0),  # stride_mid_ob = num_kv_splits * num_heads
            attn_lse.stride(2),  # stride_mid_oh = 1
            attn_lse.stride(1),  # stride_mid_os = num_heads
            output.stride(0),  # stride_obs    = num_heads * v_head_dim
            output.stride(1),  # stride_oh     = v_head_dim
            0,  # stride_lse_bs (unused, HAS_FINAL_LSE=False)
            page_size=1,  # v4 nm KV cache is page_size=1
            KV_INDPTR_IS_PAGE_LEVEL=False,  # page_size=1 -> token-level indptr
            # The kernel only writes the packed-BF16 result in place when
            # num_kv_splits == 1, which never reaches this merge. A
            # caller-supplied split_indptr with one split per seq on a wider
            # grid still gets FP32 partials, so the in-place copy (keyed on
            # split_indptr[-1] == num_seqs) must stay off.
            MAYBE_FINAL_OUT=False,
            HAS_FINAL_LSE=False,
            USE_VALID_SPLIT_COUNT_REDUCE=int(num_kv_splits > 1),
            BATCH_NUM=num_seqs,
            BLOCK_DV=BLOCK_DV,
            Lv=Lv,
            mgc=mgc,
            # One (token, head) per CTA, no cross-lane reduction: the merge is
            # memory-latency bound, so max occupancy (num_warps=1) beats wider
            # tiles. Measured 1.7-1.9x over num_warps=4 on gfx950 decode shapes.
            num_warps=1,
            num_stages=2,
            waves_per_eu=4,
        )

    return logits, attn_lse


def _mla_decode_fwd_v4_nm_fake(
    q: torch.Tensor,
    qrope: torch.Tensor,
    kv_buffer: torch.Tensor,
    kvrope: torch.Tensor,
    output: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_page_indices: torch.Tensor,
    max_seqlen_q: int,
    *,
    sink: torch.Tensor,
    split_indptr: torch.Tensor | None = None,
    sm_scale: float | None = None,
    out_16_nosplit: int = 0,
    num_kv_splits: int | None = None,
    kv_last_page_lens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(logits, attn_lse)` shaped but not filled -- always FP32 and
    contiguous, matching what :func:`_mla_decode_fwd_v4_nm_routed` always
    returns (never the BF16 view onto `output`, or the fused kernel's padded
    scratch, that :func:`_mla_decode_fwd_v4_nm_native` may use internally).

    Depends only on shapes/dtype (never tensor contents), so it needs no
    device work: `num_kv_splits`, when not given, is resolved the same way
    the native launch resolves it (see
    `_mla_decode_fwd_v4_nm_resolve_num_kv_splits`), both keyed on shapes alone.
    """
    num_seqs = qo_indptr.shape[0] - 1
    num_heads = q.size(1)
    v_head_dim = output.size(2)
    total_q = num_seqs * max_seqlen_q
    resolved_splits = int(
        _mla_decode_fwd_v4_nm_resolve_num_kv_splits(
            num_seqs,
            kv_page_indices.shape[0],
            num_heads,
            max_seqlen_q,
            q.dtype,
            num_kv_splits,
        )
    )
    logits = torch.empty(
        (total_q, resolved_splits, num_heads, v_head_dim),
        dtype=dtypes.fp32,
        device=q.device,
    )
    attn_lse = torch.empty(
        (total_q, resolved_splits, num_heads, 1),
        dtype=dtypes.fp32,
        device=q.device,
    )
    return logits, attn_lse


@_route(
    op="mla_decode_fwd_v4_nm",
    version=2,
    supersedes={1: "a later aiter release"},
    fake=_mla_decode_fwd_v4_nm_fake,
    mutates_args=["output"],
)
def _mla_decode_fwd_v4_nm_routed(
    q: torch.Tensor,
    qrope: torch.Tensor,
    kv_buffer: torch.Tensor,
    kvrope: torch.Tensor,
    output: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_page_indices: torch.Tensor,
    max_seqlen_q: int,
    *,
    sink: torch.Tensor,
    split_indptr: torch.Tensor | None = None,
    sm_scale: float | None = None,
    out_16_nosplit: int = 0,
    num_kv_splits: int | None = None,
    kv_last_page_lens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """v4 MLA decode forward. Writes the attention result in place into
    `output`; also returns `(logits, attn_lse)`, both freshly allocated FP32
    [total_q, num_kv_splits, num_heads, v_head_dim] / [..., 1] scratch -- see
    `mla_decode_fwd_v4_nm` for the full contract and `out_16_nosplit` /
    multi-pass / fused-kernel behaviour `output` goes through internally.

    `logits` never aliases `output` here, unlike the buffered form: see
    `mla_decode_fwd_v4_nm`'s docstring for why.
    """
    logits, attn_lse = _mla_decode_fwd_v4_nm_native(
        q,
        qrope,
        kv_buffer,
        kvrope,
        output,
        qo_indptr,
        kv_indptr,
        kv_page_indices,
        max_seqlen_q,
        sink=sink,
        split_indptr=split_indptr,
        sm_scale=sm_scale,
        out_16_nosplit=out_16_nosplit,
        num_kv_splits=num_kv_splits,
        logits=None,
        attn_lse=None,
        kv_last_page_lens=kv_last_page_lens,
    )
    # `_native`'s `logits` may be a BF16 view onto `output` (single-pass) or a
    # strided view into fused padded scratch (gfx1250 fused multi-pass); both
    # disagree with the fake's plain contiguous FP32 tensor, and the first
    # aliases a mutated argument besides. `.to()` only copies when the dtype
    # actually differs, and `.contiguous()` only copies when the tensor
    # is not already contiguous, so the already-fresh-FP32-contiguous case
    # (ordinary multi-pass, not fused) pays nothing extra here.
    logits = logits.to(dtype=dtypes.fp32).contiguous()
    return logits, attn_lse


def mla_decode_fwd_v4_nm(
    q: torch.Tensor,  # [total_query_len, num_heads, head_size]   FP8 packed Q+e8m0
    qrope: torch.Tensor,  # [total_query_len, num_heads, kv_rotary]   BF16
    kv_buffer: torch.Tensor,  # [num_page, page_size, num_kv_heads, dim_qk_packed]
    kvrope: torch.Tensor,  # [num_page, page_size, num_kv_heads, kv_rotary]
    output: torch.Tensor,  # [total_query_len, num_heads, v_head_dim]  BF16 (used for out_16_nosplit=1)
    qo_indptr: torch.Tensor,  # [num_seqs+1]
    kv_indptr: torch.Tensor,  # [num_seqs+1]
    kv_page_indices: torch.Tensor,  # [num_page_used]
    max_seqlen_q: int,
    *,
    sink: torch.Tensor,  # REQUIRED [num_heads] FP32 -- attention sink logit
    split_indptr: (
        torch.Tensor | None
    ) = None,  # [num_seqs+1] int32; auto-built by get_meta_param if None
    sm_scale: float | None = None,  # ignored on v4 nm; kernel hardcodes 1/sqrt(512)
    out_16_nosplit: int = 0,  # DEPRECATED/IGNORED: derived internally from num_kv_splits (V3-style)
    num_kv_splits: (
        int | None
    ) = None,  # None -> auto-pick via V3 get_meta_param heuristic
    logits: torch.Tensor | None = None,
    attn_lse: torch.Tensor | None = None,
    kv_last_page_lens: (
        torch.Tensor | None
    ) = None,  # [num_seqs] int32; OPTIONAL, defaults None.
) -> tuple[torch.Tensor, torch.Tensor]:
    """v4 MLA decode forward -- the neutral name for this op; see
    `_mla_decode_fwd_v4_nm_native` for the math and
    `_mla_decode_fwd_v4_nm_routed` for the registered contract.

    Writes the attention result in place into `output` either way. Naming
    `logits` or `attn_lse` bypasses routing, for the same reason
    `fused_dual_rmsnorm_mxfp8_quant` bypasses on its output buffers: the
    allocating (routed) form always hands back a FRESH, non-aliasing FP32
    tensor for `logits`, while the single-pass kernel's native zero-copy path
    writes its BF16 result straight through `logits` as a view onto `output`
    (no separate FP32 partial exists to copy from). A `fake` cannot assert a
    tensor doesn't alias its own mutated argument when sometimes it does, so
    the routed form never takes that path: it always pays one small
    cast+copy instead for the no-split (and gfx1250 fused) cases. This
    wrapper then restores the single-pass result callers have always
    received -- a BF16 view onto `output` -- so the routed default returns
    the same tensor as before; only the gfx1250 fused multi-pass `logits`
    differs, as a contiguous FP32 copy of the same values instead of a
    strided view into kernel scratch. Naming `logits` / `attn_lse` reaches
    `_mla_decode_fwd_v4_nm_native` directly, unchanged.
    """
    if logits is None and attn_lse is None:
        logits, attn_lse = _mla_decode_fwd_v4_nm_routed(
            q,
            qrope,
            kv_buffer,
            kvrope,
            output,
            qo_indptr,
            kv_indptr,
            kv_page_indices,
            max_seqlen_q,
            sink=sink,
            split_indptr=split_indptr,
            sm_scale=sm_scale,
            out_16_nosplit=out_16_nosplit,
            num_kv_splits=num_kv_splits,
            kv_last_page_lens=kv_last_page_lens,
        )
        if logits.size(1) == 1:
            # Single pass: the native launch returns `logits` as a BF16 view
            # onto `output` (the result is written there zero-copy), and
            # existing callers read it. The routed contract must return a
            # fresh FP32 copy instead (see `_mla_decode_fwd_v4_nm_routed`),
            # so hand back the same view the native path always gave; its
            # values are `output`'s, whoever served the call.
            logits = output.view(logits.shape)
        return logits, attn_lse
    return _mla_decode_fwd_v4_nm_native(
        q,
        qrope,
        kv_buffer,
        kvrope,
        output,
        qo_indptr,
        kv_indptr,
        kv_page_indices,
        max_seqlen_q,
        sink=sink,
        split_indptr=split_indptr,
        sm_scale=sm_scale,
        out_16_nosplit=out_16_nosplit,
        num_kv_splits=num_kv_splits,
        logits=logits,
        attn_lse=attn_lse,
        kv_last_page_lens=kv_last_page_lens,
    )


def _mla_decode_fwd_v4_nm_ps_native(
    q_packed: torch.Tensor,  # [N, 128, 512] FP8 packed Q+e8m0
    q_rope: torch.Tensor,  # [N, 128, 64] BF16
    kv_packed: torch.Tensor,  # [rows, ..., 512] FP8 packed KV pool, page_size 1
    kv_rope: torch.Tensor,  # [rows, ..., 64] BF16
    kv_indptr: torch.Tensor,  # [>= N+1] int32
    kv_page_indices: torch.Tensor,  # [*] int32
    sink: torch.Tensor,  # [128] FP32 attention sink logit
    return_lse: bool = False,
    workspace: MlaV4NmPsWorkspace | None = None,
    out: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,  # [N, 128] FP32, used when return_lse
) -> tuple[torch.Tensor, torch.Tensor]:
    """The ASM launch, with the workspace and output buffers settled. Not
    public.

    Always returns ``(out, lse)``: when ``return_lse`` is False, ``lse`` is a
    size-0 placeholder rather than ``None``, so the pair's arity never
    depends on ``return_lse`` (what :func:`_mla_decode_fwd_v4_nm_ps_fake`
    needs to declare a fixed schema). The public function un-pairs it.
    """
    require_gfx1250_asm("mla_decode_v4_ps_asm")
    if workspace is None:
        workspace = get_mla_v4_nm_ps_workspace(device=q_packed.device)
    if out is None:
        out = torch.empty(
            (q_packed.size(0), 128, 512), dtype=dtypes.bf16, device=q_packed.device
        )
    lse_arg: torch.Tensor | None
    if not return_lse:
        lse_arg = None
    elif lse is None:
        lse_arg = torch.empty(
            (q_packed.size(0), 128), dtype=dtypes.fp32, device=q_packed.device
        )
    else:
        lse_arg = lse
    mla_decode_v4_ps_asm(
        q_packed,
        q_rope,
        kv_packed,
        kv_rope,
        kv_indptr,
        kv_page_indices,
        sink,
        *workspace,
        out,
        lse_arg,
    )
    if lse_arg is None:
        lse_arg = torch.empty((0,), dtype=dtypes.fp32, device=q_packed.device)
    return out, lse_arg


def _mla_decode_fwd_v4_nm_ps_fake(
    q_packed: torch.Tensor,
    q_rope: torch.Tensor,
    kv_packed: torch.Tensor,
    kv_rope: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_page_indices: torch.Tensor,
    sink: torch.Tensor,
    return_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(out, lse)`` shaped but not filled; ``lse`` is size-0 when
    ``return_lse`` is False. See :func:`mla_decode_fwd_v4_nm_ps`: the
    workspace never appears here because no schema can express
    `MlaV4NmPsWorkspace`, and the routed form always derives one of its own.
    """
    out = torch.empty(
        (q_packed.size(0), 128, 512), dtype=dtypes.bf16, device=q_packed.device
    )
    if return_lse:
        lse = torch.empty(
            (q_packed.size(0), 128), dtype=dtypes.fp32, device=q_packed.device
        )
    else:
        lse = torch.empty((0,), dtype=dtypes.fp32, device=q_packed.device)
    return out, lse


@_route(
    op="mla_decode_fwd_v4_nm_ps",
    version=2,
    supersedes={1: "a later aiter release"},
    fake=_mla_decode_fwd_v4_nm_ps_fake,
)
def _mla_decode_fwd_v4_nm_ps_routed(
    q_packed: torch.Tensor,
    q_rope: torch.Tensor,
    kv_packed: torch.Tensor,
    kv_rope: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_page_indices: torch.Tensor,
    sink: torch.Tensor,
    return_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """v4 nm decode (128 heads, one query token per row) with the persistent
    kernel: one launch that plans the KV split over an internally derived
    workspace's partitions from `kv_indptr`, runs the attention and merges
    the split partials, so no split plan or stage-2 merge is needed.

    Writes the attention result into a freshly allocated `out` [N, 128, 512]
    BF16 and returns `(out, lse)`; `lse` is the natural-log LSE [N, 128] FP32
    (sink included) when `return_lse`, else a size-0 placeholder.
    """
    return _mla_decode_fwd_v4_nm_ps_native(
        q_packed,
        q_rope,
        kv_packed,
        kv_rope,
        kv_indptr,
        kv_page_indices,
        sink,
        return_lse,
    )


def mla_decode_fwd_v4_nm_ps(
    q_packed: torch.Tensor,  # [N, 128, 512] FP8 packed Q+e8m0
    q_rope: torch.Tensor,  # [N, 128, 64] BF16
    kv_packed: torch.Tensor,  # [rows, ..., 512] FP8 packed KV pool, page_size 1
    kv_rope: torch.Tensor,  # [rows, ..., 64] BF16
    kv_indptr: torch.Tensor,  # [>= N+1] int32
    kv_page_indices: torch.Tensor,  # [*] int32
    sink: torch.Tensor,  # [128] FP32 attention sink logit
    workspace: MlaV4NmPsWorkspace | None = None,
    out: torch.Tensor | None = None,  # [N, 128, 512] BF16
    return_lse: bool = False,
    lse: torch.Tensor | None = None,  # [N, 128] FP32, used when return_lse
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """v4 nm decode (128 heads, one query token per row) with the persistent
    kernel -- the neutral name for this op; see
    :func:`_mla_decode_fwd_v4_nm_ps_routed` for the math.

    `workspace` comes from `get_mla_v4_nm_ps_workspace`; see its sharing
    rule. Returns `out`, or `(out, lse)` with the natural-log LSE [N, 128]
    FP32 (sink included) when `return_lse`; `out` / `lse` are allocated
    when not given.

    Naming `workspace`, `out` or `lse` bypasses routing, for the same reason
    `fused_dual_rmsnorm_mxfp8_quant` bypasses on its output buffers: the
    routed contract cannot take `workspace` at all (no schema expresses
    `MlaV4NmPsWorkspace`), so it derives one fresh on every call. That
    derived workspace is not free: at the default `num_partitions=128` it is
    an `o_acc` of `2*128 x 128 x 512` FP32 (~64 MiB) plus a small `lse_acc`,
    `desc` and `cnt`/`arange` index tensors, two of which (`cnt`, `arange`)
    are themselves filled by a kernel launch -- all allocated and relaunched
    on *every* call that omits `workspace`. A caller that reuses a
    `workspace` across calls or CUDA-graph replays -- the reason
    `get_mla_v4_nm_ps_workspace` exists -- must therefore pass it explicitly,
    which runs AITER's own kernel directly; this also avoids the real crash
    risk of the omitted-workspace form, since `get_mla_v4_nm_ps_workspace`
    raises `RuntimeError` if it is ever reached while a CUDA graph is
    capturing (allocation is not legal mid-capture), so a hot-path or
    capture-time caller should always pass `workspace` explicitly rather
    than rely on this default.
    """
    # `workspace` keeps its default of `None` here (rather than staying a
    # mandatory argument, or gaining a separate opt-in sentinel) so that
    # omitting it is what makes a call provider-eligible, matching every
    # other routed op in this module (`mla_decode_fwd_v4_nm`'s `logits` /
    # `attn_lse`, `mla_decode_fwd`'s `return_logits`): a mandatory
    # `workspace` would make this op permanently unroutable, since every
    # call would then name it and bypass routing, defeating the point of
    # registering it at all. No pre-existing caller is affected by this
    # default: before this change `workspace` had no default, so every call
    # site that compiles today already names it explicitly and keeps
    # bypassing routing exactly as before. The default only matters to new
    # call sites that are written to opt into provider dispatch, and for
    # those the cost and the capture-time `RuntimeError` above are
    # documented and tested rather than silent.
    if workspace is None and out is None and lse is None:
        out_, lse_ = _mla_decode_fwd_v4_nm_ps_routed(
            q_packed,
            q_rope,
            kv_packed,
            kv_rope,
            kv_indptr,
            kv_page_indices,
            sink,
            return_lse,
        )
    else:
        out_, lse_ = _mla_decode_fwd_v4_nm_ps_native(
            q_packed,
            q_rope,
            kv_packed,
            kv_rope,
            kv_indptr,
            kv_page_indices,
            sink,
            return_lse,
            workspace,
            out,
            lse,
        )
    return (out_, lse_) if return_lse else out_
