# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Raw ctypes bindings of the opus MLA kernels.

Each op is the C entry point of the same name in csrc/kernels/mla/opus_mla_{decode,prefill}_fwd.cu.
ctypes binds positionally, so the argument order here must match the C signature one for one.
"""

import torch

from ...jit.core import compile_ops

DECODE_MD_NAME = "module_mla_decode_opus"
PREFILL_MD_NAME = "module_mla_prefill_opus"


# ---------------------------------------------------------------------------
# Decode
# ---------------------------------------------------------------------------


@compile_ops(DECODE_MD_NAME, ffi_type="ctypes")
def opus_mla_decode_mxfp8_fwd(
    q_nope: torch.Tensor,  # [total_q, H, D_NOPE]      fp8
    q_scale: torch.Tensor,  # [total_q, H, D_SCALE]     uint8 (E8M0)
    q_rope: torch.Tensor,  # [total_q, H, D_ROPE]      bf16
    kv_nope: torch.Tensor,  # [total_tokens, D_NOPE]    fp8
    kv_scale: torch.Tensor,  # [total_tokens, D_SCALE]   uint8 (E8M0)
    kv_rope: torch.Tensor,  # [total_tokens, D_ROPE]    bf16
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    work_indptr: torch.Tensor,
    work_info_set: torch.Tensor,
    page_size: int,
    softmax_scale: float,
    logits: torch.Tensor,  # aiter split_output [num_partials,1,H,D_NOPE] fp32
    attn_lse: torch.Tensor,  # aiter split_lse    [num_partials,1,H,1]      fp32
    out: torch.Tensor,  # final [total_q, H, D_NOPE] bf16
    final_lse: torch.Tensor | None = None,
) -> None: ...


@compile_ops(DECODE_MD_NAME, ffi_type="ctypes")
def opus_mla_decode_fwd(
    q: torch.Tensor,  # [total_q, H, 576] bf16 or fp8 (merged nope+rope)
    kv: torch.Tensor,  # [total_tokens, ..., 576] same dtype as q, page_size == 1
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    work_indptr: torch.Tensor,
    work_info_set: torch.Tensor,
    page_size: int,
    softmax_scale: float,
    logits: torch.Tensor,  # aiter split_output [num_partials,1,H,512] fp32
    attn_lse: torch.Tensor,  # aiter split_lse    [num_partials,1,H,1]   fp32
    out: torch.Tensor,  # final [total_q, H, 512] bf16
    final_lse: torch.Tensor | None = None,  # [total_q, H] fp32
    q_scale: torch.Tensor | None = None,  # fp8: float[1] per-tensor descale
    kv_scale: torch.Tensor | None = None,  # fp8: float[1] per-tensor descale
    max_seqlen_q: int = -1,  # fp8: required, picks the kernel; bf16: unused
    causal: bool = True,  # fp8: mask across the max_seqlen_q query tokens
    g_kv_indptr: torch.Tensor | None = None,  # fp8 round-robin CP: GLOBAL kv_indptr
    cp_world_size: int = 1,  # fp8 round-robin CP: number of ranks, 1 = no CP
    cp_rank: int = 0,  # fp8 round-robin CP: this rank
) -> None: ...


@compile_ops(DECODE_MD_NAME, ffi_type="ctypes")
def opus_mla_decode_supported(fp8: bool, nhead: int, max_seqlen_q: int) -> int:
    """1 if :func:`opus_mla_decode_fwd` has a build for ``nhead`` x ``max_seqlen_q``."""


# Flat-row decode; aiter/ops/opus/mla_flat.py drives both.


@compile_ops(DECODE_MD_NAME, ffi_type="ctypes")
def opus_mla_decode_flat_plan(
    kv_indptr: torch.Tensor,  # [B+1] int32, host, rank-local
    qo_indptr: torch.Tensor | None,  # [B+1] int32, host; None for a uniform q_len batch
    q_len: int,  # ignored when qo_indptr is given
    num_heads: int,
    num_workers: int,
    balance: bool,
    bucketed: bool,  # ragged: group an XCD's requests by chunk depth
    num_xcd: int,
    item_cap: int,
    max_units: int,
    plan: torch.Tensor,  # int32, host: [num_workers+1 | item_cap*8 | max_units*4]
    stats: torch.Tensor,  # int32 [2], host: work items, merge units
) -> None: ...


@compile_ops(DECODE_MD_NAME, ffi_type="ctypes")
def opus_mla_decode_flat_fwd(
    q: torch.Tensor,  # [total_q, H, 576] fp8
    kv: torch.Tensor,  # [total_tokens, 576] fp8, page_size == 1
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    work_indptr: torch.Tensor,  # plan sections, on the GPU
    work_info: torch.Tensor,
    unit_info: torch.Tensor,
    o_accum: torch.Tensor,  # [item_cap * 128, 512] bf16
    lse_accum: torch.Tensor,  # [item_cap * 128] fp32
    out: torch.Tensor,  # [total_q, H, 512] bf16
    lse: torch.Tensor,  # [total_q, H] fp32
    q_scale: torch.Tensor,  # float[1] per-tensor descale
    kv_scale: torch.Tensor,  # float[1] per-tensor descale
    softmax_scale: float,
    causal: bool,
    g_kv_indptr: torch.Tensor | None,  # round-robin CP: GLOBAL kv_indptr
    cp_world_size: int,
    cp_rank: int,
    deep_reduce: bool,
) -> None: ...


# ---------------------------------------------------------------------------
# Sparse prefill
# ---------------------------------------------------------------------------


@compile_ops(PREFILL_MD_NAME, ffi_type="ctypes")
def opus_mla_v4_prefill_a16w16_gfx950_fwd(
    q: torch.Tensor,
    unified_kv: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor | None,  # [H] fp32
    out: torch.Tensor,
    softmax_scale: float,
    num_splits: int = 1,
    partial_o: torch.Tensor | None = None,  # [N, num_splits, H, 512] fp32
    partial_max: torch.Tensor | None = None,  # [N, num_splits, H] fp32
    partial_sum: torch.Tensor | None = None,  # [N, num_splits, H] fp32
) -> None: ...


@compile_ops(PREFILL_MD_NAME, ffi_type="ctypes")
def opus_mla_v4_prefill_a16w16_gfx1250_fwd(
    q: torch.Tensor,
    unified_kv: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor | None,  # [H] fp32
    out: torch.Tensor,
    softmax_scale: float,
    num_splits: int = 1,
    partial_o: torch.Tensor | None = None,  # [N, num_splits, H, 512] fp32
    partial_max: torch.Tensor | None = None,  # [N, num_splits, H] fp32
    partial_sum: torch.Tensor | None = None,  # [N, num_splits, H] fp32
) -> None: ...


@compile_ops(PREFILL_MD_NAME, ffi_type="ctypes")
def opus_mla_v4_prefill_a8w8_vllm_gfx950_fwd(
    q: torch.Tensor,  # [N, H, 512] bf16, quantized in the kernel prologue
    unified_kv: torch.Tensor,  # [nb, block_size, 584] uint8 vLLM fp8_ds_mla (prefix)
    kv_indices_prefix: torch.Tensor,  # global slots phys_block * block_size + pos
    kv_indptr_prefix: torch.Tensor,
    kv: torch.Tensor,  # [nb, block_size, 584] uint8 vLLM fp8_ds_mla (extend)
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor | None,  # [H] fp32
    out: torch.Tensor,
    softmax_scale: float,
    num_splits: int = 1,
    partial_o: torch.Tensor | None = None,  # [N, num_splits, H, 512] fp32
    partial_max: torch.Tensor | None = None,  # [N, num_splits, H] fp32
    partial_sum: torch.Tensor | None = None,  # [N, num_splits, H] fp32
) -> None: ...


@compile_ops(PREFILL_MD_NAME, ffi_type="ctypes")
def opus_mla_v4_prefill_a8w8_vllm_mxfp8_gfx950_fwd(
    q: torch.Tensor,  # [N, H, 512] bf16, quantized in the kernel prologue
    unified_kv: torch.Tensor,  # [nb, block_size, 584] uint8 vLLM fp8_ds_mla (prefix)
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv: torch.Tensor,  # [nb, block_size, 584] uint8 vLLM fp8_ds_mla (extend)
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor | None,  # [H] fp32
    out_data: torch.Tensor,  # [N, H * 512] e4m3
    out_scale: torch.Tensor,  # [N, H * 16] uint8 (E8M0)
    positions: torch.Tensor | None,  # [N] int64 / int32, with cos_sin_cache
    cos_sin_cache: torch.Tensor | None,  # [P, 64] fp32 = [cos(32) | sin(32)]
    softmax_scale: float,
    num_splits: int = 1,
    partial_o: torch.Tensor | None = None,  # [N, num_splits, H, 512] fp32
    partial_max: torch.Tensor | None = None,  # [N, num_splits, H] fp32
    partial_sum: torch.Tensor | None = None,  # [N, num_splits, H] fp32
) -> None: ...


@compile_ops(PREFILL_MD_NAME, ffi_type="ctypes")
def opus_mla_v4_prefill_a8w8_gfx950_fwd(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    unified_kv_nope: torch.Tensor,
    unified_kv_rope: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv_nope: torch.Tensor,
    kv_rope: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor | None,  # [H] fp32
    out: torch.Tensor,
    softmax_scale: float,
    num_splits: int = 1,
    partial_o: torch.Tensor | None = None,  # [N, num_splits, H, 512] fp32
    partial_max: torch.Tensor | None = None,  # [N, num_splits, H] fp32
    partial_sum: torch.Tensor | None = None,  # [N, num_splits, H] fp32
) -> None: ...


@compile_ops(PREFILL_MD_NAME, ffi_type="ctypes")
def opus_mla_v4_prefill_a8w8_gfx1250_fwd(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    unified_kv_nope: torch.Tensor,
    unified_kv_rope: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv_nope: torch.Tensor,
    kv_rope: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor | None,  # [H] fp32
    out: torch.Tensor,
    softmax_scale: float,
    num_splits: int = 1,
    partial_o: torch.Tensor | None = None,  # [N, num_splits, H, 512] fp32
    partial_max: torch.Tensor | None = None,  # [N, num_splits, H] fp32
    partial_sum: torch.Tensor | None = None,  # [N, num_splits, H] fp32
) -> None: ...


@compile_ops(PREFILL_MD_NAME, ffi_type="ctypes")
def opus_mla_v41_prefill_a8w8_gfx950_fwd(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    unified_kv: torch.Tensor,
    unified_kv_scale: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv: torch.Tensor,
    kv_scale: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor | None,  # [H] fp32
    out: torch.Tensor,
    softmax_scale: float,
    num_splits: int = 1,
    partial_o: torch.Tensor | None = None,  # [N, num_splits, H, 512] fp32
    partial_max: torch.Tensor | None = None,  # [N, num_splits, H] fp32
    partial_sum: torch.Tensor | None = None,  # [N, num_splits, H] fp32
) -> None: ...


@compile_ops(PREFILL_MD_NAME, ffi_type="ctypes")
def opus_mla_v41_prefill_a8w4_gfx950_fwd(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    unified_kv: torch.Tensor,
    unified_kv_scale: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv: torch.Tensor,
    kv_scale: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor | None,  # [H] fp32
    out: torch.Tensor,
    softmax_scale: float,
    num_splits: int = 1,
    partial_o: torch.Tensor | None = None,  # [N, num_splits, H, 512] fp32
    partial_max: torch.Tensor | None = None,  # [N, num_splits, H] fp32
    partial_sum: torch.Tensor | None = None,  # [N, num_splits, H] fp32
) -> None: ...


@compile_ops(PREFILL_MD_NAME, ffi_type="ctypes")
def opus_mla_v41_prefill_a8w8_gfx1250_fwd(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    unified_kv: torch.Tensor,
    unified_kv_scale: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv: torch.Tensor,
    kv_scale: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor | None,  # [H] fp32
    out: torch.Tensor,
    softmax_scale: float,
    num_splits: int = 1,
    partial_o: torch.Tensor | None = None,  # [N, num_splits, H, 512] fp32
    partial_max: torch.Tensor | None = None,  # [N, num_splits, H] fp32
    partial_sum: torch.Tensor | None = None,  # [N, num_splits, H] fp32
) -> None: ...
