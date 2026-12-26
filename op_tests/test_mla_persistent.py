# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import contextlib
import itertools
import math
import os
import random
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx, get_gfx_runtime
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")
torch.set_printoptions(sci_mode=False)


def dump_mla_metadata_v1_txt(
    filepath: str | Path,
    *,
    batch: int,
    q_seq_len: int,
    max_num_blocks: int,
    work_q: int,
    work_kv: int,
    work_indptr: torch.Tensor,
    work_info_set: torch.Tensor,
    col_width: int = 5,
) -> None:
    """
    Dump MLA v1 persistent metadata to a text file.

    Per-TG columns use the first work item in that TG (work_indptr[tg]).
    work_info_set columns: batch_idx, partial_index, q_start, q_end, kv_start, kv_end, ...
    """
    path = Path(filepath)
    wi = work_indptr.detach().cpu().to(torch.int64).tolist()
    wis = work_info_set.detach().cpu().to(torch.int32)
    total_tgs = len(wi) - 1
    w = col_width

    def tg_first_work_row(tg: int):
        if tg < 0 or tg >= total_tgs:
            return None
        w0 = int(wi[tg])
        w1 = int(wi[tg + 1])
        if w0 >= w1 or w0 >= wis.shape[0]:
            return None
        return wis[w0]

    def line_for(name: str, pick) -> str:
        parts = []
        for tg in range(total_tgs):
            row = tg_first_work_row(tg)
            parts.append(pick(row) if row is not None else 0)
        nums = " ".join(f"{v:>{w}}" for v in parts)
        return f"{name}:\n    {nums}\n"

    work_ind_line = " ".join(f"{int(v):>{w}}" for v in wi)

    lines = [
        (
            f"batch:{batch}, q_seq_len:{q_seq_len}, max_num_blocks:{max_num_blocks}, "
            f"work_q:{work_q}, work_kv:{work_kv}, total_tgs:{total_tgs}\n"
        ),
        line_for("bs_indptr", lambda r: int(r[0].item())),
        line_for("partial_indptr", lambda r: int(r[1].item())),
        line_for("w_q_start", lambda r: int(r[2].item())),
        line_for("w_q_end", lambda r: int(r[3].item())),
        line_for("w_kv_start", lambda r: int(r[4].item())),
        line_for("w_kv_end", lambda r: int(r[5].item())),
        f"work_indptr:\n    {work_ind_line}\n",
    ]
    path.write_text("".join(lines), encoding="utf-8")


# current supported case in ps decode MLA: mtp == 0, 1, 2, 3 (decode_qlen = 1, 2, 3, 4)
# qdtype bf16, kdtype bf16: nhead16
# qdtype fp8, kdtype fp8: nhead16, nhead128
# qdtype fp8, kdtype fp8: nhead32, max_seqlen_qo=4
# qdtype fp8, kdtype bf16: nhead16


def check_support(dtype, kv_dtype, nhead):
    if dtype == dtypes.fp8 and kv_dtype == dtypes.bf16:
        return False
    return not (dtype == dtypes.bf16 and nhead == 32 and get_gfx() == "gfx942")


def check_fold_seqlen_indptr_cuda_graph_capture():
    """Keep single-request offsets and padded empty ranges under graph replay."""
    cases = (
        ([0, 2], 2, [0, 2, 4, 6]),
        ([0, 2, 3, 3], 3, [0, 2, 4, 6, 7, 8, 9, 9, 9, 9]),
    )
    inputs = [
        (torch.tensor(indptr, dtype=torch.int32, device="cuda"), total_q)
        for indptr, total_q, _ in cases
    ]

    warmup_stream = torch.cuda.Stream()
    warmup_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup_stream):
        for indptr, total_q in inputs:
            aiter.mla._fold_seqlen_indptr(indptr, 3, total_q=total_q)
    torch.cuda.current_stream().wait_stream(warmup_stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        folded = [
            aiter.mla._fold_seqlen_indptr(indptr, 3, total_q=total_q)
            for indptr, total_q in inputs
        ]
    graph.replay()
    for actual, (_, _, expected) in zip(folded, cases):
        torch.testing.assert_close(actual, actual.new_tensor(expected), atol=0, rtol=0)


def init_3buffer_kv_cache(
    num_page: int,
    page_size: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    scale_dim: int,
) -> tuple:
    """
    Initialize KV cache for 3BUFFER layout with FP8 quantization.

    Generates random KV cache data and applies per-channel quantization to the nope buffer.

    Args:
        num_page: Number of pages
        page_size: Size of each page (block size)
        kv_lora_rank: Rank of KV LoRA (nope dimension)
        qk_rope_head_dim: Dimension of RoPE (rope dimension)
        scale_dim: Number of scale factors per nope buffer

    Returns:
        tuple containing:
            - kv_buffer: Concatenated buffer (BF16), shape (num_page, page_size, 1, kv_lora_rank + qk_rope_head_dim)
            - kv_nope_buffer_fp8: Quantized nope buffer (FP8), shape (num_page, page_size, 1, kv_lora_rank)
            - kv_nope_scale_factors_fp32: Scale factors (FP32), shape (num_page, page_size, 1, scale_dim)
            - kv_rope_buffer_bf16: Rope buffer (BF16), shape (num_page, page_size, 1, qk_rope_head_dim)
            - kv_nope_buffer_fp32: Original nope buffer (FP32), shape (num_page, page_size, 1, kv_lora_rank)
    """
    assert (
        kv_lora_rank % scale_dim == 0
    ), f"kv_lora_rank ({kv_lora_rank}) must be divisible by scale_dim ({scale_dim})"

    kv_nope_buffer_fp32 = torch.randn(
        (num_page, page_size, 1, kv_lora_rank), dtype=torch.float32
    )
    kv_rope_buffer_bf16 = torch.randn(
        (num_page, page_size, 1, qk_rope_head_dim),
        dtype=torch.bfloat16,
    )

    # Create full KV buffer (for golden reference without quantization)
    kv_buffer = torch.cat(
        [kv_nope_buffer_fp32.to(torch.bfloat16), kv_rope_buffer_bf16], dim=-1
    )

    # Generate random scale factors
    scale_values = [1.0, 2.0, 4.0, 8.0]
    # scale_values = [1.0, 1.0, 1.0, 1.0]
    scale_indices = torch.randint(
        0, len(scale_values), size=(num_page, page_size, 1, scale_dim)
    )
    # Vectorized gather (avoid a per-element Python loop over a CUDA tensor,
    # which is catastrophically slow for large num_page, e.g. b=256 c=81920).
    _scale_values_t = torch.tensor(
        scale_values, dtype=torch.float32, device=scale_indices.device
    )
    kv_nope_scale_factors_fp32 = _scale_values_t[scale_indices].to(torch.float32)

    # Apply per-channel scaling and quantize to FP8
    kv_nope_scaled_buffer = kv_nope_buffer_fp32.reshape(
        num_page, page_size, 1, scale_dim, kv_lora_rank // scale_dim
    ) / kv_nope_scale_factors_fp32.reshape(num_page, page_size, 1, scale_dim, 1)

    kv_nope_buffer_fp8 = kv_nope_scaled_buffer.reshape(
        num_page, page_size, 1, kv_lora_rank
    ).to(dtypes.fp8)

    return (
        kv_buffer,
        kv_nope_buffer_fp8,
        kv_nope_scale_factors_fp32,
        kv_rope_buffer_bf16,
        kv_nope_buffer_fp32,
    )


def init_3buffer_q_buffer(
    total_q_len: int,
    nhead: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    scale_dim: int,
) -> tuple:

    assert (
        qk_nope_head_dim % scale_dim == 0
    ), f"qk_nope_head_dim ({qk_nope_head_dim}) must be divisible by scale_dim ({scale_dim})"

    q_nope_buffer_fp32 = torch.randn(
        (total_q_len, nhead, qk_nope_head_dim), dtype=torch.float32
    )
    q_rope_buffer_bf16 = torch.randn(
        (total_q_len, nhead, qk_rope_head_dim),
        dtype=torch.bfloat16,
    )

    # Create full Q buffer (for golden reference without quantization)
    q_buffer = torch.cat(
        [q_nope_buffer_fp32.to(torch.bfloat16), q_rope_buffer_bf16], dim=-1
    )

    # Generate random scale factors
    scale_values = [1.0, 2.0, 4.0, 8.0]
    # scale_values = [1.0, 1.0, 1.0, 1.0]
    scale_indices = torch.randint(
        0, len(scale_values), size=(total_q_len, nhead, scale_dim)
    )
    _scale_values_t = torch.tensor(
        scale_values, dtype=torch.float32, device=scale_indices.device
    )
    q_nope_scale_factors_fp32 = _scale_values_t[scale_indices].to(torch.float32)

    # Apply per-channel scaling and quantize to FP8
    q_nope_scaled_buffer = q_nope_buffer_fp32.reshape(
        total_q_len, nhead, scale_dim, qk_nope_head_dim // scale_dim
    ) / q_nope_scale_factors_fp32.reshape(total_q_len, nhead, scale_dim, 1)

    q_nope_buffer_fp8 = q_nope_scaled_buffer.reshape(
        total_q_len, nhead, qk_nope_head_dim
    ).to(dtypes.fp8)

    return (
        q_buffer,
        q_nope_buffer_fp8,
        q_nope_scale_factors_fp32,
        q_rope_buffer_bf16,
        q_nope_buffer_fp32,
    )


def split_3buffer_kv_cache(
    kv_buffer_bytes: torch.Tensor,
    page_size: int,
    nhead_kv: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    scale_dim: int,
) -> tuple:
    """
    Split concatenated KV cache buffer back into 3 separate buffers.

    This is the inverse operation of concatenating after flattening last 3 dimensions.

    Args:
        kv_buffer_bytes: Concatenated buffer (uint8), shape (num_page, page_size*656)
                        where 656 = 512(nope) + 16(scale) + 128(rope)
        page_size: Size of each page (block size)
        nhead_kv: Number of heads in the KV cache
        kv_lora_rank: Rank of KV LoRA (nope dimension)
        qk_rope_head_dim: Dimension of RoPE (rope dimension)
        scale_dim: Number of scale factors per nope buffer

    Returns:
        tuple containing:
            - kv_nope_buffer_fp8: Quantized nope buffer (FP8), shape (num_page, page_size, 1, kv_lora_rank)
            - kv_nope_scale_factors_fp32: Scale factors (FP32), shape (num_page, page_size, 1, scale_dim)
            - kv_rope_buffer_bf16: Rope buffer (BF16), shape (num_page, page_size, 1, qk_rope_head_dim)
    """
    num_page = kv_buffer_bytes.shape[0]

    nope_total_bytes = page_size * nhead_kv * kv_lora_rank * 1  # FP8: 1 byte/elem
    scale_total_bytes = page_size * nhead_kv * scale_dim * 4  # FP32: 4 bytes/elem
    rope_total_bytes = page_size * nhead_kv * qk_rope_head_dim * 2  # BF16: 2 bytes/elem

    nope_flat = kv_buffer_bytes[:, 0:nope_total_bytes]
    scale_flat = kv_buffer_bytes[
        :, nope_total_bytes : nope_total_bytes + scale_total_bytes
    ]
    rope_flat = kv_buffer_bytes[
        :,
        nope_total_bytes
        + scale_total_bytes : nope_total_bytes
        + scale_total_bytes
        + rope_total_bytes,
    ]

    nope_bytes = nope_flat.reshape(num_page, page_size, nhead_kv, kv_lora_rank * 1)
    scale_bytes = scale_flat.reshape(num_page, page_size, nhead_kv, scale_dim * 4)
    rope_bytes = rope_flat.reshape(num_page, page_size, nhead_kv, qk_rope_head_dim * 2)

    # Convert bytes back to original dtypes
    kv_nope_buffer_fp8 = (
        nope_bytes.contiguous()
        .view(dtypes.fp8)
        .reshape(num_page, page_size, nhead_kv, kv_lora_rank)
    )

    kv_nope_scale_factors_fp32 = (
        scale_bytes.contiguous()
        .view(torch.float32)
        .reshape(num_page, page_size, nhead_kv, scale_dim)
    )

    kv_rope_buffer_bf16 = (
        rope_bytes.contiguous()
        .view(torch.bfloat16)
        .reshape(num_page, page_size, nhead_kv, qk_rope_head_dim)
    )

    return kv_nope_buffer_fp8, kv_nope_scale_factors_fp32, kv_rope_buffer_bf16


def cal_diff(
    x: torch.Tensor, y: torch.Tensor, name: str, use_fp8: bool = False
) -> None:
    x, y = x.double(), y.double()
    # RMSE = ((x - y) * (x - y)).mean().sqrt().item()
    cos_diff = 1 - 2 * (x * y).sum().item() / max((x * x + y * y).sum().item(), 1e-12)
    if use_fp8:
        assert cos_diff < 3e-2
    else:
        assert cos_diff < 1e-5


def ref_masked_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    dtype,
    is_causal=True,
    q_scale=None,
    kv_scale=None,
    causal_diagonal=None,
    fp8_p_scale=None,
):
    if q_scale is not None:
        scale *= q_scale
    if kv_scale is not None:
        scale *= kv_scale
    attn_weights = torch.einsum("qhd,khd->hqk", query.float(), key.float()) * scale

    if is_causal:
        s_q = query.shape[0]
        s_k = key.shape[0]
        diagonal = causal_diagonal if causal_diagonal is not None else s_k - s_q
        attn_bias = torch.zeros(s_q, s_k, dtype=query.dtype)
        temp_mask = torch.ones(s_q, s_k, dtype=torch.bool).tril(diagonal=diagonal)
        attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
        attn_bias.to(query.dtype)
        attn_weights += attn_bias

    lse = attn_weights.logsumexp(dim=-1)
    m = attn_weights.max(-1).values
    attn_weights_exp = torch.exp(attn_weights - m.unsqueeze(-1))
    l = attn_weights_exp.sum(-1)
    if fp8_p_scale is not None:
        attn_weights_fp8 = (attn_weights_exp * fp8_p_scale).to(dtypes.fp8)
        attn_weights_exp = attn_weights_fp8.to(torch.float)

    out = torch.einsum("hqk,khd->qhd", attn_weights_exp.float(), value.float())
    out = out / l.transpose(0, 1).unsqueeze(-1)
    if fp8_p_scale is not None:
        out = out / fp8_p_scale
    if kv_scale is not None:
        out *= kv_scale
    return out.to(dtype), lse


def torch_mla_extend_3buffer(
    q,  # [total_q, nheads, headdim_q]
    kvc_cache,  # [num_page, page_size*(nhead_kv*(kv_lora_rank+scale_dim+qk_rope_head_dim))]
    qo_indptr,
    kv_indptr,
    kv_indices,
    kv_last_page_lens,
    page_size,
    nhead_kv,
    sm_scale,
    kv_lora_rank,
    qk_rope_head_dim,
    dtype,
    is_causal=True,
    q_scale=None,
    kv_scale=None,
    scale_dim=4,
):
    num_page = kvc_cache.shape[0]
    kv_nope_buffer_fp8, kv_nope_scale_factors_fp32, kv_rope_buffer_bf16 = (
        split_3buffer_kv_cache(
            kvc_cache, page_size, nhead_kv, kv_lora_rank, qk_rope_head_dim, scale_dim
        )
    )

    kv_nope_buffer_fp32 = kv_nope_buffer_fp8.to(torch.float32).reshape(
        num_page, page_size, nhead_kv, scale_dim, -1
    ) * kv_nope_scale_factors_fp32.reshape(num_page, page_size, nhead_kv, scale_dim, 1)
    kvc_cache_bf16 = torch.cat(
        [
            kv_nope_buffer_fp32.reshape(num_page, page_size, nhead_kv, kv_lora_rank).to(
                torch.bfloat16
            ),
            kv_rope_buffer_bf16,
        ],
        dim=-1,
    )

    return torch_mla_extend(
        q,
        kvc_cache_bf16,
        qo_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_lens,
        sm_scale,
        kv_lora_rank,
        qk_rope_head_dim,
        dtype,
        is_causal,
        q_scale,
        kv_scale,
    )


def torch_mla_extend(
    q,  # [total_q, nheads, headdim_q]
    kvc_cache,  # [num_page, page_size, nhead_kv, qk_head_dim]
    qo_indptr,
    kv_indptr,
    kv_indices,
    kv_last_page_lens,
    sm_scale,
    kv_lora_rank,
    qk_rope_head_dim,
    dtype,
    is_causal=True,
    q_scale=None,
    kv_scale=None,
):
    _num_page, page_size, _nhead_kv, _ = kvc_cache.shape
    is_fp8_q = q.dtype == dtypes.fp8
    is_fp8_kvc = kvc_cache.dtype == dtypes.fp8

    if is_fp8_q:
        q = q.to(torch.float)

    if is_fp8_kvc:
        kvc_cache = kvc_cache.to(torch.float)

    qs = torch.tensor_split(q, qo_indptr.tolist()[1:])
    kvc = torch.index_select(kvc_cache, 0, kv_indices)
    kvs = torch.tensor_split(kvc, kv_indptr.tolist()[1:])
    bs = qo_indptr.shape[0] - 1

    os = []
    lses = []
    for i in range(bs):
        if qs[i].shape[0] == 0:
            continue
        cur_num_page = kvs[i].shape[0]
        real_kv_seq_len = (cur_num_page - 1) * page_size + kv_last_page_lens.tolist()[i]
        kvc = kvs[i].flatten(0, 1)[:real_kv_seq_len,]
        q = qs[i]
        k = kvc
        v, _ = torch.split(kvc, [kv_lora_rank, qk_rope_head_dim], dim=-1)
        o, lse = ref_masked_attention(
            q,
            k,
            v,
            sm_scale,
            dtype,
            is_causal=is_causal,
            q_scale=q_scale,
            kv_scale=kv_scale,
            fp8_p_scale=1.0 if is_fp8_q else None,
        )
        os.append(o)
        lses.append(lse)
    o = torch.concat(os)
    # Each lse is (nheads, seq_q_i); concatenate query positions along dim=1, then (total_q, nheads).
    lse = torch.concat(lses, dim=1).transpose(0, 1)
    return o, lse


def _ds32_to_e8m0(s):
    """Convert per-block scale factors to the E8M0 exponent byte the ds_32 kernel
    expects. Accepts uint8 (already E8M0) or float (factor -> exponent byte)."""
    if s is None or s.dtype == torch.uint8:
        return s
    return (
        ((s.to(torch.float32).view(torch.int32) >> 23) & 0xFF)
        .to(torch.uint8)
        .contiguous()
    )


def torch_mla_extend_ds32(
    q_nope_fp8,  # [total_q, nhead,   kv_lora_rank]      fp8
    q_rope_bf16,  # [total_q, nhead,   qk_rope_head_dim]  bf16
    kv_nope_fp8,  # [num_page, page_size, nhead_kv, kv_lora_rank]     fp8
    kv_rope_bf16,  # [num_page, page_size, nhead_kv, qk_rope_head_dim] bf16
    q_scale,  # [total_q, nhead,   scale_dim]
    kv_scale,  # [num_page, page_size, nhead_kv, scale_dim]
    qo_indptr,
    kv_indptr,
    kv_indices,
    kv_last_page_lens,
    page_size,
    nhead_kv,
    sm_scale,
    kv_lora_rank,
    qk_rope_head_dim,
    dtype,
    is_causal=True,
    scale_dim=4,
):
    """DSA v3.2 (ds_32) golden reference. Extends torch_mla_extend by dequantizing
    the split fp8-NoPE / bf16-RoPE Q and KV buffers per the dsa_v32_splitkv.hpp
    formulas, then delegating the attention itself to torch_mla_extend.

    Dequant (dsa_v32_splitkv.hpp): each 32-wide NoPE block d is scaled by its
    E8M0/fp32 factor -> x_deq = x_fp8 * scale[block]. QK^T uses the full
    [NoPE_deq | RoPE] vector (D_QK = kv_lora_rank + qk_rope_head_dim); softmax is
    scaled by sm_scale; V is the dequantized NoPE part only (D_V = kv_lora_rank).
    """
    total_q, nhead = q_nope_fp8.shape[0], q_nope_fp8.shape[1]
    num_page = kv_nope_fp8.shape[0]

    # Accept E8M0 exponent bytes (kernel format) or fp32 factors. E8M0 byte b
    # represents the power-of-two factor 2^(b-127); this matches the kernel's
    # `bit_cast<float>(e8m0 << 23)` dequant so the ref aligns with out_ref.
    def _scale_to_factor(s):
        if s.dtype == torch.uint8:
            return torch.exp2(s.to(torch.float32) - 127.0)
        return s.to(torch.float32)

    q_scale = _scale_to_factor(q_scale)
    kv_scale = _scale_to_factor(kv_scale)

    # --- Dequantize Q: NoPE_fp8 * per-block scale, then concat RoPE ---
    q_nope_deq = (
        (
            q_nope_fp8.to(torch.float32).reshape(total_q, nhead, scale_dim, -1)
            * q_scale.reshape(total_q, nhead, scale_dim, 1)
        )
        .reshape(total_q, nhead, kv_lora_rank)
        .to(torch.bfloat16)
    )
    q = torch.cat([q_nope_deq, q_rope_bf16], dim=-1)  # [total_q, nhead, D_QK]

    # --- Dequantize KV: NoPE_fp8 * per-block scale, then concat RoPE ---
    kv_nope_deq = (
        (
            kv_nope_fp8.to(torch.float32).reshape(
                num_page, page_size, nhead_kv, scale_dim, -1
            )
            * kv_scale.reshape(num_page, page_size, nhead_kv, scale_dim, 1)
        )
        .reshape(num_page, page_size, nhead_kv, kv_lora_rank)
        .to(torch.bfloat16)
    )
    kvc_cache = torch.cat(
        [kv_nope_deq, kv_rope_bf16], dim=-1
    )  # [num_page, page_size, nhead_kv, D_QK]

    # Attention (QK over D_QK, softmax*sm_scale, V = NoPE part) via the base path.
    return torch_mla_extend(
        q,
        kvc_cache,
        qo_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_lens,
        sm_scale,
        kv_lora_rank,
        qk_rope_head_dim,
        dtype,
        is_causal,
    )


def torch_mla_extend_split_kv(
    q,  # [total_q, nheads, headdim_q]
    kvc_cache,  # [num_page, page_size, nhead_kv, qk_head_dim]
    qo_indptr,
    kv_indptr,
    kv_indices,
    kv_last_page_lens,
    sm_scale,
    kv_lora_rank,
    qk_rope_head_dim,
    dtype,
    work_meta_data,
    work_info_set,
    work_indptr,
    max_seqlen_q,
    is_causal=True,
    q_scale=None,
    kv_scale=None,
    fast_mode=True,
    intra_batch_mode=False,
    plan_dtypes=None,
):

    _num_page, page_size, _nhead_kv, _ = kvc_cache.shape
    total_q, nheads, _ = q.shape
    dev = kvc_cache.device
    is_fp8_q = q.dtype == dtypes.fp8
    is_fp8_kvc = kvc_cache.dtype == dtypes.fp8
    if plan_dtypes is None:
        plan_dtypes = (q.dtype, kvc_cache.dtype)

    if is_fp8_q:
        q = q.to(torch.float)

    if is_fp8_kvc:
        kvc_cache = kvc_cache.to(torch.float)

    kvc = torch.index_select(kvc_cache, 0, kv_indices)
    kvs = torch.tensor_split(kvc, kv_indptr.tolist()[1:])
    num_works = work_indptr[-1].item()
    partial_records = []  # (partial_qo_loc, o, lse) for kv-split (partial) works
    final_out = torch.empty(total_q, nheads, kv_lora_rank, dtype=dtype, device=dev)
    final_lse = torch.empty(total_q, nheads, dtype=torch.float32, device=dev)

    io_transformed = False
    q_ratio = 1
    # Read the head fold from the planner rules mla_decode_fwd and
    # get_mla_metadata_v1 use, for the planner mode the metadata was built with.
    fold_factor = aiter.get_mla_decode_shape_support(
        nheads,
        max_seqlen_q,
        *plan_dtypes,
        fast_mode=fast_mode,
        intra_batch_mode=intra_batch_mode,
        page_size=page_size,
    ).fold_factor
    if fold_factor > 1:
        # mla_decode_fwd views qo as (total_s * fold_factor, nheads // fold_factor)
        ori_nheads = nheads
        nheads = nheads // fold_factor
        total_s = total_q * fold_factor
        if max_seqlen_q == 1:
            q_ratio = fold_factor
            q = q.view(total_s, nheads, -1)
        else:
            q_ratio = fold_factor
            q = (
                q.reshape(
                    total_q // max_seqlen_q,
                    max_seqlen_q,
                    ori_nheads // nheads,
                    nheads,
                    -1,
                )
                .permute(0, 2, 1, 3, 4)
                .reshape(total_s, nheads, -1)
            )
        final_out = final_out.view(total_s, nheads, -1)
        final_lse = final_lse.view(total_s, nheads)
        io_transformed = True

    for work_idx in range(num_works):
        row = work_info_set[work_idx]
        batch_idx = row[0].item() // q_ratio
        partial_qo_loc = row[1].item()
        qo_start = row[2].item()
        qo_end = row[3].item()
        if qo_start == qo_end:
            continue
        kv_start = row[4].item()
        # kv_end = row[5].item()
        kv_offset = row[6].item()
        cur_num_page = kvs[batch_idx].shape[0]
        cur_real_kv_seq_len = (
            cur_num_page - 1
        ) * page_size + kv_last_page_lens.tolist()[batch_idx]
        real_sum_kv_seq_len = (
            kv_indptr.tolist()[batch_idx] * page_size + cur_real_kv_seq_len
        )

        slice_k = kvc.flatten(0, 1)[
            kv_start * page_size : real_sum_kv_seq_len - kv_offset
        ]
        slice_q = q[qo_start:qo_end]

        v, _ = torch.split(slice_k, [kv_lora_rank, qk_rope_head_dim], dim=-1)

        if partial_qo_loc != -1:
            out_dtype = torch.float32
        else:
            out_dtype = dtype

        # Compute correct causal diagonal for this split chunk
        # In the original full-batch attention, q[i] attends to k[j] if j <= i + (total_kv - total_q)
        # For a split chunk, we need to account for the position offsets of Q and KV within the batch
        causal_diagonal = None
        if is_causal:
            if q_ratio > 1:
                # Folded head layout: qo_start/qo_end index the folded token
                # space, where every (batch, head-group) pair is its own batch of
                # max_seqlen_q tokens starting at row[0] * max_seqlen_q. qo_indptr
                # only describes the unfolded batches, so measuring the query
                # offset against it shifts the diagonal by head_group *
                # max_seqlen_q for every group past the first.
                q_local_start = qo_start - row[0].item() * max_seqlen_q
                total_q_len = max_seqlen_q
            else:
                q_local_start = qo_start - qo_indptr[batch_idx].item()
                total_q_len = (
                    qo_indptr[batch_idx + 1].item() - qo_indptr[batch_idx].item()
                )
            kv_local_start = (kv_start - kv_indptr[batch_idx].item()) * page_size
            causal_diagonal = (
                q_local_start - kv_local_start + cur_real_kv_seq_len - total_q_len
            )

        o, lse = ref_masked_attention(
            slice_q,
            slice_k,
            v,
            sm_scale,
            out_dtype,
            is_causal=is_causal,
            q_scale=q_scale,
            kv_scale=kv_scale,
            causal_diagonal=causal_diagonal,
            fp8_p_scale=1.0 if is_fp8_q else None,
        )

        if partial_qo_loc == -1:
            final_out[qo_start:qo_end, :, :] = o
            final_lse[qo_start:qo_end, :] = lse.transpose(0, 1)  # [seq_q, num_heads]
        else:
            partial_records.append((partial_qo_loc, o, lse))

    if partial_records:
        dv = partial_records[0][1].shape[-1]
        buf_rows = max(loc + o.shape[0] for loc, o, _ in partial_records)
        partial_o = torch.zeros(buf_rows, nheads, dv, dtype=torch.float32, device=dev)
        partial_lse = torch.full(
            (buf_rows, nheads), float("-inf"), dtype=torch.float32, device=dev
        )
        for loc, o, lse in partial_records:
            n = o.shape[0]
            partial_o[loc : loc + n] = o.to(torch.float32)
            partial_lse[loc : loc + n] = lse.transpose(0, 1).to(torch.float32)
    else:
        partial_o = torch.empty(
            0, nheads, kv_lora_rank, dtype=torch.float32, device=dev
        )
        partial_lse = torch.empty(0, nheads, dtype=torch.float32, device=dev)
    partial_o = torch.where(
        torch.isnan(partial_o), torch.zeros_like(partial_o), partial_o
    )

    partial_lse = torch.where(
        torch.isnan(partial_lse),
        torch.full_like(partial_lse, float("-inf")),
        partial_lse,
    )

    return (partial_o, partial_lse, final_out, final_lse, io_transformed)


def torch_mla_reduce_v1(
    partial_output: torch.Tensor,  # [max(reduce_partial_map)+s, h, dv]
    partial_lse: torch.Tensor,  # [max(reduce_partial_map)+s, h]
    reduce_indptr: torch.Tensor,  # [#work + 1]
    reduce_final_map: torch.Tensor,  # [#work, 2] or None
    reduce_partial_map: torch.Tensor,  # [reduce_indptr[-1]]
    max_seqlen_q: int,
    final_output: torch.Tensor,  # [bs, h, dv]
    final_lse: torch.Tensor,  # [bs, h] or None
) -> None:
    device = partial_output.device
    dtype = partial_output.dtype

    # Check input types
    assert partial_output.dtype == torch.float32, "partial_output must be float32"
    assert partial_lse.dtype == torch.float32, "partial_lse must be float32"

    num_reduce_tile = reduce_indptr.shape[0] - 1
    num_heads = partial_output.shape[1]
    head_dim = final_output.shape[2]

    if num_reduce_tile == 0:
        return

    # Process each reduce tile
    for tile_idx in range(num_reduce_tile):
        reduce_tile_start = reduce_indptr[tile_idx].item()
        reduce_tile_end = reduce_indptr[tile_idx + 1].item()

        if reduce_tile_start == reduce_tile_end:
            continue

        num_splits = reduce_tile_end - reduce_tile_start

        # Get reduce partial map for this tile
        tile_reduce_partial_map = reduce_partial_map[reduce_tile_start:reduce_tile_end]

        # Determine final output location
        if reduce_final_map is not None:
            # Use provided final map
            q_start = reduce_final_map[tile_idx, 0].item()
            q_end = reduce_final_map[tile_idx, 1].item()
        else:
            # Compute from reduce_partial_map
            if num_splits >= 2:
                reduce_partial_map_0 = tile_reduce_partial_map[0].item()
                reduce_partial_map_1 = tile_reduce_partial_map[1].item()
                qo_len = reduce_partial_map_1 - reduce_partial_map_0
                q_start = tile_idx * qo_len
                q_end = (tile_idx + 1) * qo_len
            else:
                # Fallback: use max_seqlen_q
                q_start = tile_idx * max_seqlen_q
                q_end = (tile_idx + 1) * max_seqlen_q

        # Process each sequence position and head
        for seq_idx in range(q_start, q_end):
            for head_idx in range(num_heads):
                local_seq_idx = seq_idx - q_start
                partial_lses = []
                partial_outputs = []

                for split_idx in range(num_splits):
                    partial_qo_loc = tile_reduce_partial_map[split_idx].item()

                    partial_buffer_idx = partial_qo_loc + local_seq_idx

                    # Get LSE value
                    if (
                        partial_buffer_idx < partial_lse.shape[0]
                        and head_idx < partial_lse.shape[1]
                    ):
                        lse_val = partial_lse[partial_buffer_idx, head_idx].item()
                        # Handle NaN
                        if math.isnan(lse_val):
                            lse_val = float("-inf")
                    else:
                        lse_val = float("-inf")

                    # Get output values
                    if (
                        partial_buffer_idx < partial_output.shape[0]
                        and head_idx < partial_output.shape[1]
                    ):
                        out_vals = partial_output[
                            partial_buffer_idx, head_idx, :
                        ].clone()
                        # Handle NaN
                        out_vals = torch.where(
                            torch.isnan(out_vals), torch.zeros_like(out_vals), out_vals
                        )
                    else:
                        out_vals = torch.zeros(head_dim, dtype=dtype, device=device)

                    partial_lses.append(lse_val)
                    partial_outputs.append(out_vals)

                if len(partial_lses) == 0:
                    continue

                # Numerically stable online reduction (matching C++ implementation)
                # Start with first split
                if len(partial_lses) == 0:
                    continue

                # Initialize with first split
                max_lse = partial_lses[0]
                reg_out = partial_outputs[0].clone()  # [head_dim]
                sum_e_lse = 1.0

                # Online update for remaining splits
                for split_idx in range(1, num_splits):
                    lse = partial_lses[split_idx]
                    oaccu = partial_outputs[split_idx]  # [head_dim]

                    # Update max LSE
                    new_max_lse = max(max_lse, lse)

                    # Compute scales
                    old_scale = math.exp(max_lse - new_max_lse)
                    new_scale = math.exp(lse - new_max_lse)

                    # Update output: old_scale * reg_out + new_scale * oaccu
                    reg_out = old_scale * reg_out + new_scale * oaccu

                    # Update sum
                    max_lse = new_max_lse
                    sum_e_lse = sum_e_lse * old_scale + new_scale

                # Normalize by sum_e_lse
                if sum_e_lse > 0 and not math.isnan(sum_e_lse):
                    reg_out = reg_out / sum_e_lse
                else:
                    # Handle edge case
                    reg_out = torch.zeros_like(reg_out)

                # Write to final output
                final_output[seq_idx, head_idx, :] = reg_out.to(final_output.dtype)

                # Compute and write final LSE if needed
                if final_lse is not None:
                    if sum_e_lse > 0 and not math.isnan(sum_e_lse):
                        final_lse_val = max_lse + math.log(sum_e_lse)
                    else:
                        final_lse_val = float("inf")
                    final_lse[seq_idx, head_idx] = final_lse_val


def torch_mla_split_kv_and_reduce(
    q,
    kv_cache,
    qo_indptr,
    kv_indptr,
    kv_indices,
    kv_last_page_lens,
    sm_scale,
    kv_lora_rank,
    qk_rope_head_dim,
    dtype,
    work_meta_data,
    work_info_set,
    work_indptr,
    reduce_indptr,
    reduce_final_map,
    reduce_partial_map,
    max_seqlen_q,
    is_causal=True,
    q_scale=None,
    kv_scale=None,
    fast_mode=True,
    intra_batch_mode=False,
    plan_dtypes=None,
):
    total_q, nhead, _ = q.shape
    partial_out, partial_lse, split_out, split_lse, io_transformed = (
        torch_mla_extend_split_kv(
            q,
            kv_cache,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            sm_scale,
            kv_lora_rank,
            qk_rope_head_dim,
            dtype=dtype,
            work_meta_data=work_meta_data,
            work_info_set=work_info_set,
            work_indptr=work_indptr,
            max_seqlen_q=max_seqlen_q,
            is_causal=is_causal,
            q_scale=q_scale,
            kv_scale=kv_scale,
            fast_mode=fast_mode,
            intra_batch_mode=intra_batch_mode,
            plan_dtypes=plan_dtypes,
        )
    )

    torch_mla_reduce_v1(
        partial_out,
        partial_lse,
        reduce_indptr,
        reduce_final_map,
        reduce_partial_map,
        max_seqlen_q,
        split_out,
        split_lse,
    )

    if io_transformed:
        if max_seqlen_q == 1:
            split_out = split_out.reshape(total_q, nhead, kv_lora_rank)
            split_lse = split_lse.reshape(total_q, nhead)
        else:
            split_out = (
                split_out.reshape(
                    total_q // max_seqlen_q,
                    nhead // 16,
                    max_seqlen_q,
                    16,
                    -1,
                )
                .permute(0, 2, 1, 3, 4)
                .reshape(total_q, nhead, kv_lora_rank)
                .contiguous()
            )
            split_lse = (
                split_lse.reshape(
                    total_q // max_seqlen_q,
                    nhead // 16,
                    max_seqlen_q,
                    16,
                )
                .permute(0, 2, 1, 3)
                .reshape(total_q, nhead)
                .contiguous()
            )

    return partial_out, partial_lse, split_out, split_lse


def torch_mla_extend_3buffer_split_kv_and_reduce(
    q,  # [total_q, nheads, headdim_q]
    kvc_cache,  # [num_page, page_size*(nhead_kv*(kv_lora_rank+scale_dim+qk_rope_head_dim))]
    qo_indptr,
    kv_indptr,
    kv_indices,
    kv_last_page_lens,
    page_size,
    nhead_kv,
    sm_scale,
    kv_lora_rank,
    qk_rope_head_dim,
    dtype,
    work_meta_data,
    work_info_set,
    work_indptr,
    reduce_indptr,
    reduce_final_map,
    reduce_partial_map,
    max_seqlen_q,
    is_causal=True,
    q_scale=None,
    kv_scale=None,
    scale_dim=4,
    fast_mode=True,
    intra_batch_mode=False,
):

    num_page = kvc_cache.shape[0]
    kv_nope_buffer_fp8, kv_nope_scale_factors_fp32, kv_rope_buffer_bf16 = (
        split_3buffer_kv_cache(
            kvc_cache, page_size, nhead_kv, kv_lora_rank, qk_rope_head_dim, scale_dim
        )
    )

    kv_nope_buffer_fp32 = kv_nope_buffer_fp8.to(torch.float32).reshape(
        num_page, page_size, nhead_kv, scale_dim, -1
    ) * kv_nope_scale_factors_fp32.reshape(num_page, page_size, nhead_kv, scale_dim, 1)
    kvc_cache_bf16 = torch.cat(
        [
            kv_nope_buffer_fp32.reshape(num_page, page_size, nhead_kv, kv_lora_rank).to(
                torch.bfloat16
            ),
            kv_rope_buffer_bf16,
        ],
        dim=-1,
    )

    return torch_mla_split_kv_and_reduce(
        q,
        kvc_cache_bf16,
        qo_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_lens,
        sm_scale,
        kv_lora_rank,
        qk_rope_head_dim,
        dtype,
        work_meta_data,
        work_info_set,
        work_indptr,
        reduce_indptr,
        reduce_final_map,
        reduce_partial_map,
        max_seqlen_q,
        is_causal,
        q_scale,
        kv_scale,
        fast_mode=fast_mode,
        intra_batch_mode=intra_batch_mode,
        # mla_decode_fwd plans the byte KV buffer as fp8.
        plan_dtypes=(q.dtype, dtypes.fp8),
    )


# get_mla_metadata_v1 planner per mode: (fast_mode, intra_batch_mode).
# fast -> v1_2, v1_0 -> the -nps default, v1_1 -> neither flag.
MLA_METADATA_MODES = {
    "fast": (True, False),
    "v1_0": (False, True),
    "v1_1": (False, False),
}


def _make_mla_metadata(
    qo_indptr,
    kv_indptr,
    kv_last_page_lens,
    nhead,
    nhead_kv,
    dtype,
    kvtype,
    page_size,
    max_seqlen_qo,
    decode_qlen,
    max_split_per_batch,
    non_persistent_mode=False,
    causal=True,
    is_cp_round_robin=False,
    metadata_mode=None,
    kv_granularity=None,
):
    if metadata_mode is None:
        metadata_mode = "v1_0" if non_persistent_mode else "fast"
    fast_mode, intra_batch_mode = MLA_METADATA_MODES[metadata_mode]
    if kv_granularity is None:
        kv_granularity = max(
            page_size,
            32 if nhead == 64 and dtype == dtypes.fp8 and kvtype == dtypes.fp8 else 16,
        )
    names = (
        "work_meta_data",
        "work_indptr",
        "work_info_set",
        "reduce_indptr",
        "reduce_final_map",
        "reduce_partial_map",
    )
    info = aiter.get_mla_metadata_info_v1(
        qo_indptr.numel() - 1,
        max_seqlen_qo,
        nhead,
        dtype,
        kvtype,
        is_sparse=False,
        fast_mode=fast_mode,
        num_kv_splits=max_split_per_batch,
        intra_batch_mode=intra_batch_mode,
    )
    metadata = {
        name: torch.empty(shape, dtype=buffer_dtype, device=qo_indptr.device)
        for name, (shape, buffer_dtype) in zip(names, info)
    }
    aiter.get_mla_metadata_v1(
        qo_indptr,
        kv_indptr,
        kv_last_page_lens,
        nhead // nhead_kv,
        nhead_kv,
        causal and not is_cp_round_robin,
        metadata["work_meta_data"],
        metadata["work_info_set"],
        metadata["work_indptr"],
        metadata["reduce_indptr"],
        metadata["reduce_final_map"],
        metadata["reduce_partial_map"],
        page_size=page_size,
        kv_granularity=kv_granularity,
        max_seqlen_qo=int(max_seqlen_qo),
        uni_seqlen_qo=decode_qlen,
        fast_mode=fast_mode,
        max_split_per_batch=max_split_per_batch,
        intra_batch_mode=intra_batch_mode,
        dtype_q_nope=dtype,
        dtype_kv_nope=kvtype,
        is_cp_round_robin=is_cp_round_robin,
    )
    return metadata


@benchmark()
def test_mla(
    ctx_lens,
    batch_size,
    nhead,
    kv_lora_rank,
    qk_nope_head_dim,
    qk_rope_head_dim,
    v_head_dim,
    dtype,
    kvtype,
    page_size,
    varlen,
    decode_qlen,
    max_split_per_batch,
    non_persistent_mode,
    paged_layout,
    scale_dim,
    return_lse,
    causal,
    metadata_mode=None,
    kv_granularity=None,
    pad_batches=0,
):
    ret = {}

    out_dtype = torch.bfloat16
    kv_max_sz = (
        65536 * 32
    )  # calculated by rest of mem after weight loaded in frameworks
    num_page = (kv_max_sz + page_size - 1) // page_size

    qo_indptr = torch.zeros(batch_size + 1, dtype=torch.int)
    kv_indptr = torch.zeros(batch_size + 1, dtype=torch.int)
    seq_lens_qo = torch.empty(batch_size, dtype=torch.int)
    seq_lens_kv = torch.empty(batch_size, dtype=torch.int)
    kv_block_nums = torch.empty(batch_size, dtype=torch.int)
    kv_last_page_lens = torch.ones(batch_size, dtype=torch.int)
    if varlen:
        for i in range(batch_size):
            # seq_lens_kv[i] = max(random.normalvariate(ctx_lens, ctx_lens / 2), ctx_lens)
            seq_lens_kv[i] = random.uniform(5, ctx_lens)
            seq_lens_qo[i] = max(
                min(random.normalvariate(ctx_lens, ctx_lens / 2), ctx_lens), 1
            )
            kv_block_nums[i] = (seq_lens_kv[i] + page_size - 1) // page_size
            if seq_lens_kv[i] % page_size == 0:
                kv_last_page_lens[i] = page_size
            else:
                kv_last_page_lens[i] = seq_lens_kv[i] % page_size
    else:
        seq_lens_kv.fill_(ctx_lens)
        seq_lens_qo.fill_(ctx_lens)
        kv_block_nums.fill_((ctx_lens + page_size - 1) // page_size)
        if ctx_lens % page_size == 0:
            kv_last_page_lens.fill_(page_size)
        else:
            kv_last_page_lens.fill_(ctx_lens % page_size)

    # Trailing CUDA-graph padding rows: no queries and no KV.
    num_real = batch_size - pad_batches
    seq_lens_kv[num_real:] = 0
    kv_block_nums[num_real:] = 0
    kv_last_page_lens[num_real:] = page_size

    kv_indptr[1 : batch_size + 1] = torch.cumsum(kv_block_nums, dim=0)
    num_page = kv_indptr[-1].item()
    kv_indices = torch.randperm(num_page, dtype=torch.int)
    qo_indptr[1 : batch_size + 1] = torch.cumsum(seq_lens_qo, dim=0)
    max_seqlen_qo = seq_lens_qo.max().item()
    # max_seqlen_kv = seq_lens_kv.max().item()
    # total_qo = qo_indptr[-1].item()
    total_kv = seq_lens_kv.sum().item()

    kv_buffer = torch.randn(
        (num_page, page_size, 1, kv_lora_rank + qk_rope_head_dim),
        dtype=torch.bfloat16,
    )

    kv_nope_scale_factors_fp32 = None
    kv_nope_buffer_fp8 = None
    kv_rope_buffer_bf16 = None

    if paged_layout == "3BUFFER" or paged_layout == "DS32_OPUS":
        (
            kv_buffer,
            kv_nope_buffer_fp8,
            kv_nope_scale_factors_fp32,
            kv_rope_buffer_bf16,
            _,
        ) = init_3buffer_kv_cache(
            num_page, page_size, kv_lora_rank, qk_rope_head_dim, scale_dim
        )

    # for none absorb (mha)
    qk_head_dim = kv_lora_rank + qk_rope_head_dim
    sm_scale = 1.0 / (qk_head_dim**0.5)

    # us_asm = None
    # if batch_size * ctx_lens * nhead < 32 * 8192 * 16:
    #     us_asm = test_absorb_prefill()
    torch.cuda.empty_cache()
    nhead_kv = 1

    # ############################## absorb: decode
    # seq_lens_qo = torch.randint(1, 5, (batch_size,), dtype=torch.int)
    # if nhead == 16 and decode_qlen != 1:
    #     return
    seq_lens_qo.fill_(decode_qlen)
    seq_lens_qo[num_real:] = 0

    max_seqlen_qo = seq_lens_qo.max().item()
    qo_indptr[1 : batch_size + 1] = torch.cumsum(seq_lens_qo, dim=0)
    total_q = qo_indptr[-1].item()
    q = torch.randn((total_q, nhead, qk_head_dim), dtype=torch.bfloat16)
    if paged_layout == "DS32_OPUS":
        (
            q,
            q_nope_buffer_fp8,
            q_nope_scale_factors_fp32,
            q_rope_buffer_bf16,
            _,
        ) = init_3buffer_q_buffer(
            total_q, nhead, qk_nope_head_dim, qk_rope_head_dim, scale_dim
        )

    # troch implementation
    out_ref, lse_ref = torch_mla_extend(
        q,
        kv_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_lens,
        sm_scale,
        kv_lora_rank,
        qk_rope_head_dim,
        is_causal=causal,
        dtype=out_dtype,
    )

    # It is necessary to limit the size of the tensor in the DP mode
    # so reduce the split_num in the DP mode.
    if nhead >= 128:
        gpu = torch.cuda.current_device()
        device_properties = torch.cuda.get_device_properties(gpu)
        cu_num = device_properties.multi_processor_count
        max_split_per_batch = min(
            (cu_num + batch_size - 1) // batch_size, max_split_per_batch
        )

    if metadata_mode is None:
        metadata_mode = "v1_0" if non_persistent_mode else "fast"
    fast_mode, intra_batch_mode = MLA_METADATA_MODES[metadata_mode]
    metadata = _make_mla_metadata(
        qo_indptr,
        kv_indptr,
        kv_last_page_lens,
        nhead,
        nhead_kv,
        dtype,
        kvtype,
        page_size,
        max_seqlen_qo,
        decode_qlen if pad_batches == 0 else -1,
        max_split_per_batch,
        causal=causal,
        metadata_mode=metadata_mode,
        kv_granularity=kv_granularity,
    )
    work_meta_data = metadata["work_meta_data"]
    work_indptr = metadata["work_indptr"]
    work_info_set = metadata["work_info_set"]
    reduce_indptr = metadata["reduce_indptr"]
    reduce_final_map = metadata["reduce_final_map"]
    reduce_partial_map = metadata["reduce_partial_map"]

    if os.environ.get("DUMP_MLA_METADATA", ""):
        kv_gran = max(page_size, 16)
        max_num_blocks = max(
            (int(seq_lens_kv[i].item()) + kv_gran - 1) // kv_gran
            for i in range(batch_size)
        )
        num_works = int(work_indptr[-1].item())
        if num_works > 0:
            r0 = work_info_set[0, :6].detach().cpu()
            hdr_work_q = int(r0[3].item() - r0[2].item())
        else:
            hdr_work_q = int(max_seqlen_qo)
        dump_mla_metadata_v1_txt(
            os.environ.get("MLA_METADATA_DUMP_PATH", "mla_metadata_dump.txt"),
            batch=batch_size,
            q_seq_len=int(max_seqlen_qo),
            max_num_blocks=max_num_blocks,
            work_q=hdr_work_q,
            work_kv=kv_gran,
            work_indptr=work_indptr,
            work_info_set=work_info_set,
        )

    def test_absorb_decode_bf16_fp8():
        out_asm = torch.empty((total_q, nhead, v_head_dim), dtype=out_dtype).fill_(-1)
        kv_buffer_fp8, kv_scale = aiter.per_tensor_quant(kv_buffer, quant_dtype=kvtype)

        out_ref_fp8, _lse_ref_fp8 = torch_mla_extend(
            q,
            kv_buffer_fp8,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            sm_scale,
            kv_lora_rank,
            qk_rope_head_dim,
            dtype=out_dtype,
            is_causal=causal,
            q_scale=None,
            kv_scale=kv_scale,
        )

        (attn_logits, _attn_lse), us_asm_decode = run_perftest(
            aiter.mla.mla_decode_fwd,
            q,
            kv_buffer_fp8.view(num_page, page_size, nhead_kv, qk_head_dim),
            out_asm,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            max_seqlen_qo,
            page_size,
            nhead_kv,
            sm_scale,
            num_kv_splits=max_split_per_batch,
            work_meta_data=work_meta_data,
            work_indptr=work_indptr,
            work_info_set=work_info_set,
            reduce_indptr=reduce_indptr,
            reduce_final_map=reduce_final_map,
            reduce_partial_map=reduce_partial_map,
            intra_batch_mode=intra_batch_mode,
            fast_mode=fast_mode,
            kv_scale=kv_scale,
            causal=causal,
        )

        err = checkAllclose(
            out_ref_fp8,
            out_asm,
            msg=f"mla_decode-absorb_fp8    [golden fp8 vs aiter_asm]: {us_asm_decode:>8.2f} us......",
        )

        if not non_persistent_mode:
            partial_out_ref, _partial_lse_ref, split_out_ref, _split_lse_ref = (
                torch_mla_split_kv_and_reduce(
                    q,
                    kv_buffer_fp8,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    kv_last_page_lens,
                    sm_scale,
                    kv_lora_rank,
                    qk_rope_head_dim,
                    dtype=out_dtype,
                    work_meta_data=work_meta_data,
                    work_info_set=work_info_set,
                    work_indptr=work_indptr,
                    reduce_indptr=reduce_indptr,
                    reduce_final_map=reduce_final_map,
                    reduce_partial_map=reduce_partial_map,
                    max_seqlen_q=max_seqlen_qo,
                    is_causal=causal,
                    q_scale=None,
                    kv_scale=kv_scale,
                    fast_mode=fast_mode,
                    intra_batch_mode=intra_batch_mode,
                )
            )

            checkAllclose(
                split_out_ref,
                out_asm,
                msg=f"mla_decode-absorb_fp8    [golden fp8 split_out_ref vs aiter_asm]: {us_asm_decode:>8.2f} us......",
            )
            if partial_out_ref.shape[0] > 0:
                checkAllclose(
                    partial_out_ref,
                    attn_logits[: partial_out_ref.shape[0]].flatten(0, 1),
                    msg=f"mla_decode-absorb_fp8    [partial_out_ref vs attn_logits]: {us_asm_decode:>8.2f} us......",
                )
        cal_diff(out_ref_fp8, out_asm, "out", True)
        return err, us_asm_decode

    def test_absorb_decode_bf16():
        kv_last_page_lens = torch.ones(batch_size, dtype=torch.int)
        out_asm = torch.empty((total_q, nhead, v_head_dim), dtype=out_dtype).fill_(-1)
        (attn_logits, attn_lse), us_asm_decode = run_perftest(
            aiter.mla.mla_decode_fwd,
            q,
            kv_buffer.view(num_page, page_size, nhead_kv, qk_head_dim),
            out_asm,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            max_seqlen_qo,
            page_size,
            nhead_kv,
            sm_scale,
            num_kv_splits=max_split_per_batch,
            work_meta_data=work_meta_data,
            work_indptr=work_indptr,
            work_info_set=work_info_set,
            reduce_indptr=reduce_indptr,
            reduce_final_map=reduce_final_map,
            reduce_partial_map=reduce_partial_map,
            intra_batch_mode=intra_batch_mode,
            fast_mode=fast_mode,
            return_lse=return_lse,
            causal=causal,
        )

        err = checkAllclose(
            out_ref,
            out_asm,
            msg=f"mla_decode-absorb    [golden vs aiter_asm]: {us_asm_decode:>8.2f} us......",
        )
        if not non_persistent_mode and return_lse:
            checkAllclose(
                lse_ref,
                attn_lse.reshape(total_q, nhead),
                msg=f"mla_decode-absorb    [lse_ref vs attn_lse]: {us_asm_decode:>8.2f} us......",
            )
        if not non_persistent_mode:
            partial_out_ref, _partial_lse_ref, split_out_ref, _split_lse_ref = (
                torch_mla_split_kv_and_reduce(
                    q,
                    kv_buffer,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    kv_last_page_lens,
                    sm_scale,
                    kv_lora_rank,
                    qk_rope_head_dim,
                    dtype=out_dtype,
                    work_meta_data=work_meta_data,
                    work_info_set=work_info_set,
                    work_indptr=work_indptr,
                    reduce_indptr=reduce_indptr,
                    reduce_final_map=reduce_final_map,
                    reduce_partial_map=reduce_partial_map,
                    max_seqlen_q=max_seqlen_qo,
                    is_causal=causal,
                    fast_mode=fast_mode,
                    intra_batch_mode=intra_batch_mode,
                )
            )

            checkAllclose(
                split_out_ref,
                out_asm,
                msg=f"mla_decode-absorb    [golden split_out_ref vs aiter_asm]: {us_asm_decode:>8.2f} us......",
            )
            # FlyDSL returns o when return_logits=False. Its internal splits
            # do not correspond to the persistent planner's partial rows.
            flydsl_qh64 = aiter.mla._flydsl_qh64_bf16_decode_plan(
                q,
                kv_buffer.view(num_page, page_size, nhead_kv, qk_head_dim),
                out_asm,
                kv_indptr,
                kv_indices,
                max_seqlen_qo,
                page_size,
                nhead_kv,
                None,
                None,
                False,
                1,
                None,
            )
            if partial_out_ref.shape[0] > 0 and not flydsl_qh64:
                checkAllclose(
                    partial_out_ref,
                    attn_logits[: partial_out_ref.shape[0]].flatten(0, 1),
                    msg=f"mla_decode-absorb    [partial_out_ref vs attn_logits]: {us_asm_decode:>8.2f} us......",
                )
        return err, us_asm_decode

    def test_absorb_decode_fp8():
        # Use the kv_last_page_lens computed in the outer scope (varlen / ctx_lens
        # aware). The previous unconditional ones() overwrite was correct only
        # for page_size == 1.
        out_asm = torch.empty((total_q, nhead, v_head_dim), dtype=out_dtype).fill_(-1)

        q_fp8, q_scale = aiter.per_tensor_quant(q, quant_dtype=dtypes.fp8)
        # Q and KV are both bf16 randn, so amax quantization gives them similar
        # scales. Quantizing KV against half the FP8 range keeps
        # q_scale / kv_scale <= ~0.6 even when Q has the larger amax, so a kernel
        # that applies q_scale to V fails.
        kv_buffer_fp8, kv_scale = aiter.per_tensor_quant(
            kv_buffer,
            quant_dtype=dtypes.fp8,
            dtypeMax=0.5 * torch.finfo(dtypes.fp8).max,
        )

        out_ref_fp8, lse_ref_fp8 = torch_mla_extend(
            q_fp8 if dtype == dtypes.fp8 else q,
            kv_buffer_fp8,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            sm_scale,
            kv_lora_rank,
            qk_rope_head_dim,
            dtype=out_dtype,
            is_causal=causal,
            q_scale=q_scale,
            kv_scale=kv_scale,
        )

        (attn_logits, attn_lse), us_asm_decode = run_perftest(
            aiter.mla.mla_decode_fwd,
            q_fp8 if dtype == dtypes.fp8 else q,
            kv_buffer_fp8.view(num_page, page_size, nhead_kv, qk_head_dim),
            out_asm,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            max_seqlen_qo,
            page_size,
            nhead_kv,
            sm_scale,
            num_kv_splits=max_split_per_batch,
            q_scale=q_scale,
            kv_scale=kv_scale,
            work_meta_data=work_meta_data,
            work_indptr=work_indptr,
            work_info_set=work_info_set,
            reduce_indptr=reduce_indptr,
            reduce_final_map=reduce_final_map,
            reduce_partial_map=reduce_partial_map,
            intra_batch_mode=intra_batch_mode,
            fast_mode=fast_mode,
            return_lse=return_lse,
            causal=causal,
        )

        err = checkAllclose(
            out_ref_fp8,
            out_asm,
            msg=f"mla_decode-absorb_fp8    [golden fp8 vs aiter_asm]: {us_asm_decode:>8.2f} us......",
        )
        if not non_persistent_mode and return_lse:
            checkAllclose(
                lse_ref_fp8,
                attn_lse.reshape(total_q, nhead),
                msg=f"mla_decode-absorb_fp8    [lse_ref_fp8 vs attn_lse]: {us_asm_decode:>8.2f} us......",
            )

        if not non_persistent_mode:
            partial_out_ref, _partial_lse_ref, split_out_ref, _split_lse_ref = (
                torch_mla_split_kv_and_reduce(
                    q_fp8 if dtype == dtypes.fp8 else q,
                    kv_buffer_fp8,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    kv_last_page_lens,
                    sm_scale,
                    kv_lora_rank,
                    qk_rope_head_dim,
                    dtype=out_dtype,
                    work_meta_data=work_meta_data,
                    work_info_set=work_info_set,
                    work_indptr=work_indptr,
                    reduce_indptr=reduce_indptr,
                    reduce_final_map=reduce_final_map,
                    reduce_partial_map=reduce_partial_map,
                    max_seqlen_q=max_seqlen_qo,
                    is_causal=causal,
                    q_scale=q_scale,
                    kv_scale=kv_scale,
                    fast_mode=fast_mode,
                    intra_batch_mode=intra_batch_mode,
                )
            )

            split_err = checkAllclose(
                split_out_ref,
                out_asm,
                msg=f"mla_decode-absorb_fp8    [golden fp8 split_out_ref vs aiter_asm]: {us_asm_decode:>8.2f} us......",
            )
            # Enforce the gfx942 QH64 regression; retain warning-only checks for
            # unrelated shapes with pre-existing short-context FP8 mismatches.
            if nhead == 64 and get_gfx() == "gfx942":
                assert split_err < 0.05

            if partial_out_ref.shape[0] > 0:
                partial_err = checkAllclose(
                    partial_out_ref,
                    attn_logits[: partial_out_ref.shape[0]].flatten(0, 1),
                    msg=f"mla_decode-absorb_fp8    [partial_out_ref vs attn_logits]: {us_asm_decode:>8.2f} us......",
                )
                if nhead == 64 and get_gfx() == "gfx942":
                    assert partial_err < 0.05

        cal_diff(out_ref_fp8, out_asm, "out", True)
        return err, us_asm_decode

    def test_absorb_decode_3buffer():

        out_asm = torch.empty((total_q, nhead, v_head_dim), dtype=out_dtype).fill_(-1)

        # convert to bytes
        nope_bytes = kv_nope_buffer_fp8.view(torch.uint8)
        scale_bytes = kv_nope_scale_factors_fp32.view(torch.uint8)
        rope_bytes = kv_rope_buffer_bf16.view(torch.uint8)
        kv_buffer_bytes = torch.cat(
            [nope_bytes.flatten(1), scale_bytes.flatten(1), rope_bytes.flatten(1)],
            dim=-1,
        )

        out_ref_fp8, _lse_ref_fp8 = torch_mla_extend_3buffer(
            q,
            kv_buffer_bytes,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            page_size,
            nhead_kv,
            sm_scale,
            kv_lora_rank,
            qk_rope_head_dim,
            dtype=out_dtype,
            is_causal=causal,
            scale_dim=scale_dim,
        )

        (attn_logits, _attn_lse), us_asm_decode = run_perftest(
            aiter.mla.mla_decode_fwd,
            q,
            kv_buffer_bytes,
            out_asm,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            max_seqlen_qo,
            page_size,
            nhead_kv,
            sm_scale,
            num_kv_splits=max_split_per_batch,
            work_meta_data=work_meta_data,
            work_indptr=work_indptr,
            work_info_set=work_info_set,
            reduce_indptr=reduce_indptr,
            reduce_final_map=reduce_final_map,
            reduce_partial_map=reduce_partial_map,
            intra_batch_mode=intra_batch_mode,
            fast_mode=fast_mode,
            causal=causal,
        )

        err = checkAllclose(
            out_ref_fp8,
            out_asm,
            msg=f"mla_decode-absorb_fp8    [golden fp8 vs aiter_asm]: {us_asm_decode:>8.2f} us......",
        )

        if not non_persistent_mode:
            partial_out_ref, _partial_lse_ref, split_out_ref, _split_lse_ref = (
                torch_mla_extend_3buffer_split_kv_and_reduce(
                    q,
                    kv_buffer_bytes,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    kv_last_page_lens,
                    page_size,
                    nhead_kv,
                    sm_scale,
                    kv_lora_rank,
                    qk_rope_head_dim,
                    dtype=out_dtype,
                    work_meta_data=work_meta_data,
                    work_info_set=work_info_set,
                    work_indptr=work_indptr,
                    reduce_indptr=reduce_indptr,
                    reduce_final_map=reduce_final_map,
                    reduce_partial_map=reduce_partial_map,
                    max_seqlen_q=max_seqlen_qo,
                    is_causal=causal,
                    scale_dim=scale_dim,
                    fast_mode=fast_mode,
                    intra_batch_mode=intra_batch_mode,
                )
            )

            checkAllclose(
                split_out_ref,
                out_asm,
                msg=f"mla_decode-absorb_fp8    [golden fp8 split_out_ref vs aiter_asm]: {us_asm_decode:>8.2f} us......",
            )

            if partial_out_ref.shape[0] > 0:
                checkAllclose(
                    partial_out_ref,
                    attn_logits[: partial_out_ref.shape[0]].flatten(0, 1),
                    msg=f"mla_decode-absorb_fp8    [partial_out_ref vs attn_logits]: {us_asm_decode:>8.2f} us......",
                )

        cal_diff(out_ref_fp8, out_asm, "out", True)
        return err, us_asm_decode

    def test_absorb_decode_ds32_opus():

        out_asm = torch.empty((total_q, nhead, v_head_dim), dtype=out_dtype).fill_(-1)
        q_scale_e8m0 = _ds32_to_e8m0(q_nope_scale_factors_fp32)
        kv_scale_e8m0 = _ds32_to_e8m0(kv_nope_scale_factors_fp32)
        out_ref_fp8, _lse_ref_fp8 = torch_mla_extend_ds32(
            q_nope_buffer_fp8,
            q_rope_buffer_bf16,
            kv_nope_buffer_fp8,
            kv_rope_buffer_bf16,
            q_scale_e8m0,
            kv_scale_e8m0,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            page_size,
            nhead_kv,
            sm_scale,
            kv_lora_rank,
            qk_rope_head_dim,
            dtype=out_dtype,
            is_causal=True,
            scale_dim=scale_dim,
        )

        (_attn_logits, _attn_lse), us_asm_decode = run_perftest(
            aiter.mla.mla_decode_fwd_ds32,
            q_nope_buffer_fp8,
            q_rope_buffer_bf16,
            kv_nope_buffer_fp8,
            kv_rope_buffer_bf16,
            out_asm,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            max_seqlen_qo,
            page_size,
            nhead_kv,
            sm_scale,
            num_kv_splits=max_split_per_batch,
            work_meta_data=work_meta_data,
            work_indptr=work_indptr,
            work_info_set=work_info_set,
            reduce_indptr=reduce_indptr,
            reduce_final_map=reduce_final_map,
            reduce_partial_map=reduce_partial_map,
            intra_batch_mode=non_persistent_mode,
            q_scale=q_scale_e8m0,
            kv_scale=kv_scale_e8m0,
        )

        err = checkAllclose(
            out_ref_fp8,
            out_asm,
            msg=f"mla_decode-absorb_fp8    [golden fp8 vs aiter_asm]: {us_asm_decode:>8.2f} us......",
        )

        cal_diff(out_ref_fp8, out_asm, "out", True)
        return err, us_asm_decode

    err = None
    us_asm_decode = 1e12

    if paged_layout == "3BUFFER" and not non_persistent_mode:
        err, us_asm_decode = test_absorb_decode_3buffer()
    elif paged_layout == "DS32_OPUS" and not non_persistent_mode:
        err, us_asm_decode = test_absorb_decode_ds32_opus()
    elif dtype == torch.bfloat16 and kvtype == dtypes.fp8:
        err, us_asm_decode = test_absorb_decode_bf16_fp8()
    elif dtype == torch.bfloat16:
        err, us_asm_decode = test_absorb_decode_bf16()
    elif kvtype == dtypes.fp8:
        err, us_asm_decode = test_absorb_decode_fp8()

    ret["decode:err"] = err
    ret["decode:asm_576"] = us_asm_decode

    flops = decode_qlen * total_kv * nhead * (qk_head_dim + v_head_dim) * 2
    bytes = (
        total_kv * nhead_kv * qk_head_dim * (torch.finfo(kvtype).bits // 8)
        + total_q * nhead * qk_head_dim * (torch.finfo(dtype).bits // 8)
        + total_q * nhead * v_head_dim * (torch.finfo(out_dtype).bits // 8)
    )

    ret["decode:flops"] = flops
    ret["decode:bytes"] = bytes
    ret["decode:TFLOPS"] = flops / us_asm_decode / 1e6
    ret["decode:TB/s"] = bytes / us_asm_decode / 1e6

    return ret


def test_mla_v1_0_kv_tail():
    # v1_0 folds a 1-4 key tail into the previous split. gfx942 plans 16 splits per
    # row, so 17-20 keys end in one split at granularity 16; gfx950 plans
    # seqlen // 196 splits, so 513-516 keys do at granularity 256. 16 and 512 keep
    # their split count and are the controls.
    gfx = get_gfx()
    if gfx == "gfx942":
        kv_granularity, ctx_lens = 16, [16, 17, 18, 19, 20]
    elif gfx == "gfx950":
        kv_granularity, ctx_lens = 256, [512, 513, 514, 515, 516]
    else:
        return
    bad = {}
    for ctx_len in ctx_lens:
        ret = test_mla(
            ctx_lens=ctx_len,
            batch_size=1,
            nhead=16,
            kv_lora_rank=512,
            qk_nope_head_dim=512,
            qk_rope_head_dim=64,
            v_head_dim=512,
            dtype=dtypes.bf16,
            kvtype=dtypes.bf16,
            page_size=1,
            varlen=False,
            decode_qlen=1,
            max_split_per_batch=32,
            non_persistent_mode=True,
            paged_layout="LEGACY",
            scale_dim=16,
            return_lse=False,
            causal=True,
            metadata_mode="v1_0",
            kv_granularity=kv_granularity,
        )
        if ret["decode:err"] > 0.05:
            bad[ctx_len] = ret["decode:err"]
    assert not bad, (
        f"v1_0 decode mismatches the reference at kv_granularity {kv_granularity}: "
        + ", ".join(f"ctx_len {k} on {v:.1%} of outputs" for k, v in bad.items())
    )


def test_mla_xcd_wave_cap():
    # gfx950's XCD planner re-cuts a plan that spills past one wave of works
    # (AITER_MLA_XCD_WAVE_CAP, on by default). 128 heads, qlen 2, ctx 8192,
    # batch 11 spills: decode must match the reference with the cap on and
    # off, the two plans must differ (so this cell keeps covering the re-cut),
    # and in bf16 the same inputs decoded under both plans must agree row by
    # row (2% of the row's largest value): they differ only in where the KV is
    # split, so a lost or doubled fragment (6% or more) shows. fp8 is held to
    # the reference only: its decode output varies between calls on main, with
    # the cap on or off, so a row-by-row bound between two calls would flake.
    # The same cell with two zero-length batches appended (still qlen 2, so the
    # XCD planner serves it) must still be re-cut and stay inside the one wave
    # the re-cut fills: the planner gives an empty batch one group, and the
    # wave has room for both, so an empty batch must not push the plan past
    # its wave.
    if get_gfx() != "gfx950":
        return
    torch.manual_seed(0)
    nhead, qlen, ctx_len, batch_size = 128, 2, 8192, 11
    cu_num = torch.cuda.get_device_properties(0).multi_processor_count
    # test_mla's split budget at 128 heads
    max_split = min((cu_num + batch_size - 1) // batch_size, 32)
    qo_indptr = torch.arange(batch_size + 1, dtype=torch.int) * qlen
    kv_indptr = torch.arange(batch_size + 1, dtype=torch.int) * ctx_len
    last_page_lens = torch.ones(batch_size, dtype=torch.int)
    kv_indices = torch.randperm(batch_size * ctx_len, dtype=torch.int)
    one = torch.ones(1, dtype=torch.float)
    saved = os.environ.get("AITER_MLA_XCD_WAVE_CAP")
    try:
        for dtype in (dtypes.bf16, dtypes.fp8):
            kv = torch.randn(batch_size * ctx_len, 1, 1, 576).to(dtype)
            q = torch.randn(batch_size * qlen, nhead, 576).to(dtype)
            scales = {} if dtype == dtypes.bf16 else {"q_scale": one, "kv_scale": one}
            plans, outs = {}, {}
            for cap in ("1", "0"):
                os.environ["AITER_MLA_XCD_WAVE_CAP"] = cap
                meta = _make_mla_metadata(
                    qo_indptr,
                    kv_indptr,
                    last_page_lens,
                    nhead,
                    1,
                    dtype,
                    dtype,
                    1,
                    qlen,
                    qlen,
                    max_split,
                )
                works = int(meta["work_indptr"][-1].item())
                plans[cap] = meta["work_info_set"][:works].cpu()
                outs[cap] = torch.empty(
                    batch_size * qlen, nhead, 512, dtype=torch.bfloat16
                )
                aiter.mla.mla_decode_fwd(
                    q,
                    kv,
                    outs[cap],
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    last_page_lens,
                    qlen,
                    sm_scale=576**-0.5,
                    causal=True,
                    **scales,
                    **meta,
                )
                ret = test_mla(
                    ctx_lens=ctx_len,
                    batch_size=batch_size,
                    nhead=nhead,
                    kv_lora_rank=512,
                    qk_nope_head_dim=512,
                    qk_rope_head_dim=64,
                    v_head_dim=512,
                    dtype=dtype,
                    kvtype=dtype,
                    page_size=1,
                    varlen=False,
                    decode_qlen=qlen,
                    max_split_per_batch=32,
                    non_persistent_mode=False,
                    paged_layout="LEGACY",
                    scale_dim=16,
                    return_lse=False,
                    causal=True,
                )
                assert ret["decode:err"] <= 0.05, (
                    f"{dtype} with AITER_MLA_XCD_WAVE_CAP={cap}: decode mismatches "
                    f"the reference on {ret['decode:err']:.1%} of outputs"
                )
            assert not torch.equal(plans["1"], plans["0"]), (
                f"{dtype}: batch {batch_size} is no longer re-cut by the wave cap; "
                "pick a cell whose plan spills past one wave"
            )
            on, off = outs["1"].float(), outs["0"].float()
            ratio = (on - off).abs().amax(-1) / off.abs().amax(-1)
            aiter.logger.info(
                f"{dtype} wave cap: rows on vs off within {ratio.max():.4f}"
            )
            # measured on MI355X: bf16 0.008
            bad = ~(ratio <= 0.02)  # NaN fails
            assert dtype != dtypes.bf16 or not bad.any(), (
                f"{dtype}: {int(bad.sum())} (query, head) rows differ between the "
                "re-cut and the uncut plan by more than accumulation order"
            )

            # Two zero-length batches: the plan only. A causal qlen-2 decode of a
            # batch with no KV is outside the decode kernels' contract.
            qo_empty = torch.arange(batch_size + 3, dtype=torch.int) * qlen
            kv_empty = torch.cat([kv_indptr, kv_indptr[-1:].repeat(2)])
            last_empty = torch.ones(batch_size + 2, dtype=torch.int)
            busiest, plans = {}, {}
            for cap in ("1", "0"):
                os.environ["AITER_MLA_XCD_WAVE_CAP"] = cap
                meta = _make_mla_metadata(
                    qo_empty,
                    kv_empty,
                    last_empty,
                    nhead,
                    1,
                    dtype,
                    dtype,
                    1,
                    qlen,
                    qlen,
                    max_split,
                )
                works = meta["work_indptr"].long()
                busiest[cap] = int((works[1:] - works[:-1]).max())
                plans[cap] = meta["work_info_set"][: int(works[-1])].cpu()
            assert not torch.equal(
                plans["1"], plans["0"]
            ), f"{dtype}: with two empty batches the cell is no longer re-cut"
            assert busiest["1"] == 1, (
                f"{dtype}: with two empty batches the re-cut plan gives a CU "
                f"{busiest['1']} works; it should fit one wave"
            )
    finally:
        if saved is None:
            os.environ.pop("AITER_MLA_XCD_WAVE_CAP", None)
        else:
            os.environ["AITER_MLA_XCD_WAVE_CAP"] = saved


def check_fp8_gqa16_multi_tile_batch(
    decode_qlen: int, persistent: bool = True, return_lse: bool = False
) -> None:
    """gfx950 fp8 gqa16 decode with 128 rows of 3 KV tiles each.
    The waves of a workgroup share Q, K, V and softmax data through LDS. A
    missing s_barrier or s_waitcnt gives wrong rows only under load, so every
    call runs a full batch next to a copy on a side stream."""
    nhead, kv_lora_rank, qk_head_dim, num_kv = 16, 512, 576, 1 << 20
    batch_size, sm_scale = 128, 1.0 / 16
    one = torch.ones(1, dtype=torch.float)
    kv_buffer = torch.randn((num_kv, qk_head_dim)).to(dtypes.fp8)
    copy_src, copy_dst = torch.zeros(64 << 20), torch.empty(64 << 20)
    side_stream = torch.cuda.Stream()
    qo_indptr = torch.arange(batch_size + 1, dtype=torch.int) * decode_qlen
    kv_last_page_lens = torch.ones(batch_size, dtype=torch.int)
    num_bad = 0
    for kv_len in range(257, 385, 2):
        kv_indptr = torch.arange(batch_size + 1, dtype=torch.int) * kv_len
        kv_indices = torch.randint(0, num_kv, (batch_size * kv_len,), dtype=torch.int)
        q = torch.randn((batch_size * decode_qlen, nhead, qk_head_dim)) * 3
        q = q.to(dtypes.fp8)
        out = torch.empty(
            (batch_size * decode_qlen, nhead, kv_lora_rank), dtype=torch.bfloat16
        )
        if persistent:
            splits = _make_mla_metadata(
                qo_indptr,
                kv_indptr,
                kv_last_page_lens,
                nhead,
                1,
                dtypes.fp8,
                dtypes.fp8,
                1,
                decode_qlen,
                decode_qlen,
                1,
            )
        else:
            splits = {
                "num_kv_splits": 1,
                "num_kv_splits_indptr": torch.arange(batch_size + 1, dtype=torch.int),
            }
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            for _ in range(4):
                copy_dst.copy_(copy_src)
        aiter.mla.mla_decode_fwd(
            q,
            kv_buffer.view(-1, 1, 1, qk_head_dim),
            out,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            decode_qlen,
            sm_scale=sm_scale,
            q_scale=one,
            kv_scale=one,
            return_lse=return_lse,
            **splits,
        )
        torch.cuda.current_stream().wait_stream(side_stream)
        k = kv_buffer[kv_indices.long()].float().view(batch_size, kv_len, -1)
        q = q.float().view(batch_size, decode_qlen, nhead, -1)
        s = torch.einsum("bqhd,bkd->bqhk", q, k) * sm_scale
        last = kv_len - decode_qlen + torch.arange(decode_qlen).view(1, -1, 1, 1)
        s = s.masked_fill(torch.arange(kv_len) > last, float("-inf"))
        ref = torch.softmax(s, -1) @ k[:, None, :, :kv_lora_rank]
        err = (out.float().view_as(ref) - ref).abs().amax(-1)
        num_bad += int((err > 0.1 * ref.abs().amax(-1)).sum())
    assert num_bad == 0, (
        f"qlen {decode_qlen}, persistent {persistent}, lse {return_lse}: "
        f"{num_bad} wrong (row, query, head) outputs"
    )


# gfx950 bf16 decode, 64 Q heads, 1 KV head, qseqlen 1, page size 1
# (DeepSeek-V4.1-Flash: 640 KV tokens = SWA window 128 + index top-k 512).
_QH64_HEADS = 64
_QH64_KV_LORA_RANK = 512
_QH64_ROPE_DIM = 64
_QH64_HEAD_DIM = _QH64_KV_LORA_RANK + _QH64_ROPE_DIM
_QH64_SM_SCALE = 1.0 / math.sqrt(512)
# More than 4 GiB even at 1024 B per slot: the last slots require 64-bit addresses.
_QH64_NUM_KV = (1 << 22) + 1031


def _qh64_kv_lens(batch_size, ctx_len, varlen):
    if not varlen:
        return [ctx_len] * batch_size
    gen = torch.Generator(device="cpu").manual_seed(ctx_len + batch_size)
    lens = torch.randint(
        1, ctx_len + 1, (batch_size,), generator=gen, device="cpu"
    ).tolist()
    lens[0] = ctx_len
    return lens


def _qh64_indptr(kv_lens):
    kv_indptr = torch.zeros(len(kv_lens) + 1, dtype=torch.int)
    kv_indptr[1:] = torch.cumsum(torch.tensor(kv_lens, dtype=torch.int), 0)
    return kv_indptr


def _qh64_fill_metadata(metadata, qo_indptr, kv_indptr, kv_last_page_lens):
    # Writes the planner output into the existing buffers, as a CUDA-graph
    # caller does before each replay.
    aiter.get_mla_metadata_v1(
        qo_indptr,
        kv_indptr,
        kv_last_page_lens,
        _QH64_HEADS,
        1,
        True,
        metadata["work_meta_data"],
        metadata["work_info_set"],
        metadata["work_indptr"],
        metadata["reduce_indptr"],
        metadata["reduce_final_map"],
        metadata["reduce_partial_map"],
        page_size=1,
        kv_granularity=16,
        max_seqlen_qo=1,
        uni_seqlen_qo=1,
        fast_mode=True,
        max_split_per_batch=32,
        intra_batch_mode=False,
        dtype_q_nope=dtypes.bf16,
        dtype_kv_nope=dtypes.bf16,
        is_cp_round_robin=False,
    )


def _qh64_decode(
    q,
    kv_buffer,
    out,
    qo_indptr,
    kv_indptr,
    kv_indices,
    metadata,
    kv_last_page_lens=None,
    sm_scale=_QH64_SM_SCALE,
):
    if kv_last_page_lens is None:
        kv_last_page_lens = torch.ones(qo_indptr.numel() - 1, dtype=torch.int)
    _, lse = aiter.mla.mla_decode_fwd(
        q,
        kv_buffer.view(-1, 1, 1, kv_buffer.shape[-1]),
        out,
        qo_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_lens,
        1,
        sm_scale=sm_scale,
        num_kv_splits=32 if metadata else None,
        return_lse=True,
        **metadata,
    )
    return lse


def _qh64_reference(
    q, kv_buffer, qo_indptr, kv_indptr, kv_indices, sm_scale=_QH64_SM_SCALE
):
    # fp64, so denormal outputs are not flushed by the reference GEMM.
    ind = kv_indptr.tolist()
    idx = kv_indices.long()
    batch_size = qo_indptr.numel() - 1
    out = torch.empty(
        (batch_size, _QH64_HEADS, _QH64_KV_LORA_RANK), dtype=torch.float64
    )
    lse = torch.empty((batch_size, _QH64_HEADS), dtype=torch.float64)
    for b in range(batch_size):
        k = kv_buffer[idx[ind[b] : ind[b + 1]]].double()
        s = (q[b].double() @ k.T) * sm_scale
        lse[b] = torch.logsumexp(s, -1)
        out[b] = torch.softmax(s, -1) @ k[:, :_QH64_KV_LORA_RANK]
    return out, lse


def _qh64_backend(name):
    # Keep the shape guard intact. Only the 576-wide cases can force ASM.
    if name == "auto":
        return contextlib.nullcontext()
    return patch.object(
        aiter.mla, "_flydsl_qh64_num_splits", return_value={"asm": 0, "flydsl": 1}[name]
    )


_QH64_BACKENDS = ("asm", "flydsl")


def _qh64_check(out, lse, out_ref, lse_ref, value_scale, msg):
    # Outputs are compared after division by the KV scale, so tiny and large
    # values get the same relative tolerance.
    err = checkAllclose(
        (out_ref / value_scale).float(),
        (out.double() / value_scale).float(),
        rtol=1e-2,
        atol=1e-2,
        msg=f"{msg} out",
    )
    assert err == 0, f"{msg}: {err:.2%} of out elements outside tolerance"
    err_lse = checkAllclose(
        lse_ref.float(), lse.float(), rtol=1e-4, atol=2e-3, msg=f"{msg} lse"
    )
    assert err_lse == 0, f"{msg}: {err_lse:.2%} of lse elements outside tolerance"
    return err


@benchmark()
def test_mla_bf16_qh64_decode(
    batch_size, ctx_len, varlen, value_scale, qk_dim=_QH64_HEAD_DIM
):
    """gfx950 bf16 64-head decode through mla_decode_fwd.

    Covers uniform and variable KV lengths, lengths that are not a multiple of
    the 32-token tile, a KV pool larger than 4 GiB with its last slot in use,
    non-zero rope dims, and large and denormal outputs (#6750). Native 512
    uses production dispatch, not the 576-only ASM kernel. The output buffer
    starts as NaN, so an unwritten element fails the check."""
    kv_lens = _qh64_kv_lens(batch_size, ctx_len, varlen)
    total_kv = sum(kv_lens)
    kv_buffer = (torch.randn((_QH64_NUM_KV, qk_dim)) * value_scale).to(dtypes.bf16)
    kv_indices = torch.randint(0, _QH64_NUM_KV, (total_kv,), dtype=torch.int)
    kv_indices[-1] = _QH64_NUM_KV - 1
    q = torch.randn((batch_size, _QH64_HEADS, qk_dim)).to(dtypes.bf16)
    qo_indptr = torch.arange(batch_size + 1, dtype=torch.int)
    kv_indptr = _qh64_indptr(kv_lens)
    kv_last_page_lens = torch.ones(batch_size, dtype=torch.int)
    metadata = _make_mla_metadata(
        qo_indptr,
        kv_indptr,
        kv_last_page_lens,
        _QH64_HEADS,
        1,
        dtypes.bf16,
        dtypes.bf16,
        1,
        1,
        1,
        32,
    )
    out = torch.empty((batch_size, _QH64_HEADS, _QH64_KV_LORA_RANK), dtype=dtypes.bf16)
    out_ref, lse_ref = _qh64_reference(q, kv_buffer, qo_indptr, kv_indptr, kv_indices)
    # Native 512 should derive the same scale without a caller override.
    sm_scale = None if qk_dim == 512 else _QH64_SM_SCALE
    args = (
        q,
        kv_buffer,
        out,
        qo_indptr,
        kv_indptr,
        kv_indices,
        metadata,
        kv_last_page_lens,
        sm_scale,
    )
    flops = _QH64_HEADS * total_kv * 2 * (qk_dim + _QH64_KV_LORA_RANK)
    nbytes = (
        total_kv * qk_dim + batch_size * _QH64_HEADS * (qk_dim + _QH64_KV_LORA_RANK)
    ) * kv_buffer.element_size()
    splits = aiter.mla._flydsl_qh64_num_splits(batch_size, total_kv, qk_dim)
    ret = {"gfx": get_gfx_runtime(), "qk_dim": qk_dim, "auto splits": splits}
    backends = _QH64_BACKENDS if qk_dim == _QH64_HEAD_DIM else ()
    if qk_dim == 512 or splits > 1:
        backends += ("auto",)
    for name in backends:
        with _qh64_backend(name):
            out.fill_(float("nan"))
            lse = _qh64_decode(*args)
            err = _qh64_check(
                out,
                lse.reshape(batch_size, _QH64_HEADS),
                out_ref,
                lse_ref,
                value_scale,
                f"bf16 qh64 decode {name} d={qk_dim} b={batch_size} ctx={ctx_len} "
                f"varlen={varlen} scale={value_scale:g}",
            )
            _, us = run_perftest(_qh64_decode, *args)
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def check_bf16_qh64_decode_graph_replay(backend, batch_size=192, qk_dim=576):
    """A CUDA graph captured once must stay correct when the KV lengths and
    indices change between replays. A launch path that reads the lengths on
    the host, or builds a kernel for one length, fails here."""
    with _qh64_backend(backend):
        _check_bf16_qh64_decode_graph_replay(backend, batch_size, qk_dim)


def _check_bf16_qh64_decode_graph_replay(backend, batch_size, qk_dim):
    auto = backend == "auto"
    max_ctx = 640 if auto else 1024
    num_kv = batch_size * max_ctx + 1 if auto else _QH64_NUM_KV
    kv_buffer = torch.randn((num_kv, qk_dim)).to(dtypes.bf16)
    q = torch.randn((batch_size, _QH64_HEADS, qk_dim)).to(dtypes.bf16)
    qo_indptr = torch.arange(batch_size + 1, dtype=torch.int)
    kv_last_page_lens = torch.ones(batch_size, dtype=torch.int)
    kv_indptr = _qh64_indptr([640] * batch_size)
    kv_indices = torch.randint(1, num_kv, (batch_size * max_ctx,), dtype=torch.int)
    if auto:
        # No persistent metadata. Poison slot 0 and unused index capacity so
        # an inactive split cannot rely on reading a valid, finite KV row.
        metadata = {}
        kv_buffer[0].fill_(float("nan"))
        sm_scale = 0.0625
    else:
        metadata = _make_mla_metadata(
            qo_indptr,
            kv_indptr,
            kv_last_page_lens,
            _QH64_HEADS,
            1,
            dtypes.bf16,
            dtypes.bf16,
            1,
            1,
            1,
            32,
        )
        sm_scale = _QH64_SM_SCALE
    out = torch.empty((batch_size, _QH64_HEADS, _QH64_KV_LORA_RANK), dtype=dtypes.bf16)
    args = (
        q,
        kv_buffer,
        out,
        qo_indptr,
        kv_indptr,
        kv_indices,
        metadata,
        kv_last_page_lens,
        sm_scale,
    )

    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        _qh64_decode(*args)
    torch.cuda.current_stream().wait_stream(side_stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        lse = _qh64_decode(*args)

    cases = [(640, False), (128, False), (max_ctx, True), (33, True)]
    if auto:
        cases += [(0, False), (1, False), (639, True)]
    for ctx_len, varlen in cases:
        kv_lens = _qh64_kv_lens(batch_size, ctx_len, varlen)
        if auto and varlen:
            kv_lens[-1] = 0
        kv_indptr.copy_(_qh64_indptr(kv_lens))
        total_kv = sum(kv_lens)
        kv_indices.random_(1, num_kv)
        if auto:
            kv_indices[total_kv:].fill_(-1)
        else:
            _qh64_fill_metadata(metadata, qo_indptr, kv_indptr, kv_last_page_lens)
        out.fill_(float("nan"))
        lse.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        out_ref, lse_ref = _qh64_reference(
            q, kv_buffer, qo_indptr, kv_indptr, kv_indices[:total_kv], sm_scale
        )
        _qh64_check(
            out,
            lse.reshape(batch_size, _QH64_HEADS),
            out_ref,
            lse_ref,
            1.0,
            f"bf16 qh64 graph replay {backend} B={batch_size} D={qk_dim} ctx={ctx_len} varlen={varlen}",
        )


def check_bf16_qh64_dispatch():
    """Check the real shape guard, split boundaries and 576-wide ASM fallback."""
    plan = aiter.mla._flydsl_qh64_bf16_decode_plan

    def case(batch=192, mean_kv=640, nhead=64, dim=576, **kw):
        q = torch.empty((batch, nhead, dim), dtype=kw.pop("q_dtype", dtypes.bf16))
        kv_buffer = torch.empty((16, 1, 1, kw.pop("kv_dim", dim)), dtype=dtypes.bf16)
        o = torch.empty((batch, nhead, _QH64_KV_LORA_RANK), dtype=dtypes.bf16)
        if kw.pop("strided_o", False):
            o = torch.empty((batch, nhead, 2 * _QH64_KV_LORA_RANK), dtype=dtypes.bf16)[
                ..., :_QH64_KV_LORA_RANK
            ]
        args = {
            "max_seqlen_q": 1,
            "page_size": 1,
            "nhead_kv": 1,
            "q_scale": None,
            "kv_scale": None,
            "return_logits": False,
            "cp_world_size": 1,
            "g_kv_indptr": None,
        }
        args.update(kw)
        kv_indptr = torch.zeros(batch + 1, dtype=torch.int)
        kv_indices = torch.empty(batch * mean_kv, dtype=torch.int)
        return plan(q, kv_buffer, o, kv_indptr, kv_indices, **args)

    one = torch.ones(1, dtype=torch.float)
    assert case() == case(dim=512) == 1
    assert case(batch=128, mean_kv=1024)
    assert case(batch=16, mean_kv=128)
    assert case(batch=1, mean_kv=16)
    for dim in (512, 576):
        assert case(batch=1, dim=dim) == 8
        assert case(batch=8, dim=dim) == 8
        assert case(batch=9, dim=dim) == 4
        assert case(batch=63, dim=dim) == 4
        assert case(batch=64, dim=dim) == 1
        assert case(batch=32, mean_kv=512, dim=dim) == 4
        assert case(batch=33, mean_kv=512, dim=dim) == 1
        assert case(batch=33, mean_kv=639, dim=dim) <= 1
        assert case(batch=8, mean_kv=1024, dim=dim) == 8
        assert case(batch=8, mean_kv=511, dim=dim) <= 1
    assert case(batch=8, mean_kv=1025) == 0
    assert case(batch=1, mean_kv=8192, dim=512) == 8
    assert case(batch=192, mean_kv=8192, dim=512) == 1
    assert not case(dim=512, kv_dim=576)
    assert not case(dim=576, kv_dim=512)
    assert not case(dim=544)
    assert not case(batch=192, mean_kv=8192), "long KV must keep the ASM path"
    assert not case(nhead=128)
    assert not case(q_dtype=dtypes.fp8)
    assert not case(page_size=64)
    assert not case(max_seqlen_q=2)
    assert not case(nhead_kv=2)
    assert not case(q_scale=one, kv_scale=one)
    assert not case(return_logits=True)
    assert not case(cp_world_size=2)
    assert not case(strided_o=True)


def run_bf16_qh64_decode_checks():
    rows = []
    for batch_size, ctx_len in itertools.product(
        (1, 3, 192), (1, 31, 33, 640, 1024, 8192)
    ):
        rows.append(test_mla_bf16_qh64_decode(batch_size, ctx_len, False, 1.0))
    for batch_size, ctx_len in itertools.product((3, 192), (640, 8192)):
        rows.append(test_mla_bf16_qh64_decode(batch_size, ctx_len, True, 1.0))
    for value_scale in (100.0, 1e-37):
        rows.append(test_mla_bf16_qh64_decode(192, 640, False, value_scale))
    for batch_size in (1, 8, 9, 32, 48, 63, 64, 192):
        rows.append(test_mla_bf16_qh64_decode(batch_size, 640, False, 1.0, 512))
    rows.append(test_mla_bf16_qh64_decode(3, 8192, True, 1.0, 512))
    rows.append(test_mla_bf16_qh64_decode(32, 640, False, 1.0))
    df = pd.DataFrame(rows)
    aiter.logger.info(
        "mla bf16 qh64 decode summary (markdown):\n%s", df.to_markdown(index=False)
    )
    for backend in _QH64_BACKENDS:
        check_bf16_qh64_decode_graph_replay(backend)
    for batch_size, dim in itertools.product((8, 32), (512, 576)):
        check_bf16_qh64_decode_graph_replay("auto", batch_size, dim)
    check_bf16_qh64_decode_graph_replay("auto", 192, 512)
    aiter.logger.info("bf16 qh64 decode CUDA graph replay: passed")
    check_bf16_qh64_dispatch()
    aiter.logger.info("bf16 qh64 decode dispatch: passed")


_HEADS = 16
_KV_LEN = 2048
_KV_LORA_RANK = 512
_ROPE_DIM = 64
_HEAD_DIM = _KV_LORA_RANK + _ROPE_DIM
_PAGE_SIZE = 1
_SOFTMAX_SCALE = 1.0 / 16.0
# The kernels scale P to the top of the FP8 range before the cast: e4m3fn (gfx950)
# max 448, e4m3fnuz (gfx942) max 240. The long-tail score puts every tail P below
# the smallest normal FP8 value: e^-7 for e4m3fn, e^-8 for e4m3fnuz, whose normal
# range reaches one binade further down.
_FP8_P_SCALE = {"gfx942": 240.0, "gfx950": 448.0}
_LONG_TAIL_SCORE = {"gfx942": -2.0, "gfx950": -1.75}
# (nhead, q_len, persistent, page_size) per arch whose code objects scale P; others
# are skipped. gfx942 uses its QH64 kernel only with page size 64 (16-head fold else).
_P_SCALED = {"gfx942": {(16, 1, False, 1), (64, 1, True, 64)}}


def _make_case(
    *, long_tail: bool, nhead: int = _HEADS, q_len: int = 1, page_size=_PAGE_SIZE
):
    num_pages = _KV_LEN // page_size
    query = torch.zeros((q_len, nhead, _HEAD_DIM), device="cuda", dtype=torch.float32)
    query[..., _KV_LORA_RANK:] = 1.0
    cache = torch.ones(
        (num_pages, page_size, 1, _HEAD_DIM), device="cuda", dtype=torch.float32
    )
    cache[..., _KV_LORA_RANK:] = _LONG_TAIL_SCORE[get_gfx()] if long_tail else 0.0
    if long_tail:
        cache[0, 0, ..., _KV_LORA_RANK:] = 0.0
    qo_indptr = torch.tensor([0, q_len], device="cuda", dtype=torch.int32)
    kv_indptr = torch.tensor([0, num_pages], device="cuda", dtype=torch.int32)
    kv_indices = torch.arange(num_pages, device="cuda", dtype=torch.int32)
    last_pages = torch.full((1,), page_size, device="cuda", dtype=torch.int32)
    scale = torch.ones(1, device="cuda", dtype=torch.float32)
    return (
        query.to(dtypes.fp8),
        cache.to(dtypes.fp8),
        qo_indptr,
        kv_indptr,
        kv_indices,
        last_pages,
        scale,
    )


def _reference(query, cache, *, cp_world_size=1):
    query = query.float()
    cache = cache.flatten(0, 1).float()  # pages -> tokens
    outputs = [[], [], []]
    rank_lses = []
    for rank in range(cp_world_size):
        local_cache = cache[rank::cp_world_size]
        query_outputs = [[], [], []]
        query_lses = []
        for query_index in range(query.shape[0]):
            visible_tokens = (
                cache.shape[0] - query.shape[0] + query_index - rank
            ) // cp_world_size + 1
            for variant, p_scale in enumerate((None, 1.0, _FP8_P_SCALE[get_gfx()])):
                output, lse = ref_masked_attention(
                    query[query_index : query_index + 1],
                    local_cache,
                    local_cache[..., :_KV_LORA_RANK],
                    _SOFTMAX_SCALE,
                    torch.float32,
                    causal_diagonal=visible_tokens - 1,
                    fp8_p_scale=p_scale,
                )
                query_outputs[variant].append(output)
                if variant == 0:
                    query_lses.append(lse.transpose(0, 1))

        for variant in range(3):
            outputs[variant].append(torch.cat(query_outputs[variant]).flatten(0, 1))
        rank_lses.append(torch.cat(query_lses).flatten())
    rank_lses = torch.stack(rank_lses)
    weights = torch.softmax(rank_lses, dim=0).unsqueeze(-1)
    merged = tuple((torch.stack(values) * weights).sum(dim=0) for values in outputs)
    return (*merged, torch.logsumexp(rank_lses, dim=0))


def _run_aiter_rank(case, *, persistent, return_lse, cp_world_size, cp_rank):
    query, cache, qo_indptr, kv_indptr, kv_indices, last_pages, scale = case
    page_size = cache.shape[1]
    global_kv_indptr = kv_indptr if cp_world_size > 1 else None
    if cp_world_size > 1:
        kv_indices = kv_indices[cp_rank::cp_world_size].contiguous()
        kv_indptr = torch.tensor(
            [0, kv_indices.numel()], device=query.device, dtype=torch.int32
        )
    q_len, nhead = query.shape[:2]
    output = torch.full(
        (q_len, nhead, _KV_LORA_RANK),
        float("nan"),
        device=query.device,
        dtype=torch.bfloat16,
    )
    metadata = {}
    if persistent:
        metadata = _make_mla_metadata(
            qo_indptr,
            kv_indptr,
            last_pages,
            nhead,
            1,
            query.dtype,
            cache.dtype,
            page_size,
            q_len,
            q_len,
            1,
            is_cp_round_robin=cp_world_size > 1,
        )
    _, lse = aiter.mla.mla_decode_fwd(
        query,
        cache,
        output,
        qo_indptr,
        kv_indptr,
        kv_indices,
        last_pages,
        q_len,
        page_size,
        1,
        _SOFTMAX_SCALE,
        q_scale=scale,
        kv_scale=scale,
        num_kv_splits=1,
        return_lse=return_lse,
        causal=True,
        g_kv_indptr=global_kv_indptr,
        cp_world_size=cp_world_size,
        cp_rank=cp_rank,
        **metadata,
    )
    torch.cuda.synchronize()
    return output.flatten(0, 1).float(), (
        lse.flatten().float() if lse is not None else None
    )


def _run_aiter(case, *, persistent, return_lse, cp_world_size):
    results = [
        _run_aiter_rank(
            case,
            persistent=persistent,
            return_lse=return_lse,
            cp_world_size=cp_world_size,
            cp_rank=rank,
        )
        for rank in range(cp_world_size)
    ]
    if cp_world_size == 1:
        return results[0]
    rank_lses = torch.stack([result[1] for result in results])
    lse = torch.logsumexp(rank_lses, dim=0)
    weights = torch.exp(rank_lses - lse).unsqueeze(-1)
    output = (torch.stack([result[0] for result in results]) * weights).sum(dim=0)
    return output, lse


def _max_abs_error(actual, expected):
    return (actual - expected).abs().amax().item()


def test_mla_fp8_softmax_underflow(
    nhead=_HEADS,
    q_len=1,
    persistent=False,
    return_lse=False,
    cp_world_size=1,
    page_size=_PAGE_SIZE,
):
    gfx = get_gfx()
    if gfx not in _FP8_P_SCALE:
        print(f"Skipping: requires gfx942 or gfx950, got {gfx}")
        return
    if gfx in _P_SCALED and (nhead, q_len, persistent, page_size) not in _P_SCALED[gfx]:
        print(
            f"Skipping: no P-scaled {gfx} kernel for "
            f"{nhead=}, {q_len=}, {persistent=}, {page_size=}"
        )
        return
    if cp_world_size > 1:
        persistent = True
        return_lse = True
    run_args = {
        "persistent": persistent,
        "return_lse": return_lse,
        "cp_world_size": cp_world_size,
    }
    print(
        f"Case: {nhead=}, {q_len=}, {persistent=}, {return_lse=}, {cp_world_size=}, "
        f"{page_size=}",
        flush=True,
    )
    for long_tail in (False, True):
        case = _make_case(
            long_tail=long_tail, nhead=nhead, q_len=q_len, page_size=page_size
        )
        output, lse = _run_aiter(case, **run_args)
        fp32, unscaled, scaled, expected_lse = _reference(
            case[0], case[1], cp_world_size=cp_world_size
        )
        fp32_error = _max_abs_error(output, fp32)
        unscaled_error = _max_abs_error(output, unscaled)
        scaled_error = _max_abs_error(output, scaled)
        print(
            f"FP8 MLA softmax: {long_tail=}, out={output.mean().item():.6f}, "
            f"{fp32_error=:.6f}, {unscaled_error=:.6f}, {scaled_error=:.6f}"
        )
        assert fp32_error < 0.03, f"Softmax numerator mass mismatch: {fp32_error=:g}"
        if return_lse:
            lse_error = _max_abs_error(lse, expected_lse)
            print(f"LSE error: {lse_error=:.6f}")
            assert lse_error < 0.03, f"LSE mismatch: {lse_error=:g}"
        if long_tail:
            assert _max_abs_error(scaled, fp32) < 0.03
            assert _max_abs_error(unscaled, fp32) > 0.1


parser = argparse.ArgumentParser(
    formatter_class=argparse.RawTextHelpFormatter,
    description="config input of test",
)
parser.add_argument(
    "-k",
    "--kv_lora_rank",
    type=int,
    default=512,
    help="""kv lora rank.
    e.g.: -k 512""",
)
parser.add_argument(
    "-qn",
    "--qk_nope_head_dim",
    type=int,
    default=512,
    help="""qk nope head dim.
    e.g.: -qn 512""",
)
parser.add_argument(
    "-qr",
    "--qk_rope_head_dim",
    type=int,
    default=64,
    help="""qk rope head dim.
    e.g.: -qr 64""",
)
parser.add_argument(
    "-vh",
    "--v_head_dim",
    type=int,
    default=512,
    help="""v head dim.
    e.g.: -vh 512""",
)
parser.add_argument(
    "-blk",
    "--block_size",
    type=int,
    default=1,
    help="""Block size.
    e.g.: -blk 1""",
)
parser.add_argument(
    "-d",
    "--dtype",
    type=dtypes.str2Dtype,
    choices=[dtypes.d_dtypes["bf16"], dtypes.d_dtypes["fp8"]],
    nargs="*",
    default="bf16,fp8",
    metavar="{bf16, fp8}",
    help="""Data type of Q.
    e.g.: -d bf16""",
)
parser.add_argument(
    "-kvd",
    "--kv_dtype",
    type=dtypes.str2Dtype,
    choices=[dtypes.d_dtypes["bf16"], dtypes.d_dtypes["fp8"]],
    nargs="*",
    metavar="{bf16, fp8}",
    default="bf16,fp8",
    help="""Data type of KV.
    e.g.: -kvd bf16""",
)
parser.add_argument(
    "-c",
    "--ctxLen",
    type=int,
    nargs="*",
    default=[21, 64, 256, 512, 1200, 3200, 5200, 8192],
    help="""Context length.
    e.g.: -c 21""",
)
parser.add_argument(
    "-b",
    "--batchSize",
    type=int,
    nargs="*",
    default=[1, 3, 5, 16, 32, 64, 128, 256],
    help="""Batch size.
    e.g.: -b 16""",
)
parser.add_argument(
    "-n",
    "--nhead",
    type=dtypes.str2tuple,
    nargs="*",
    const=None,
    default=[(16, 1), (16, 2), (16, 4), (48, 1), (64, 1), (128, 2)],
    help="""Number of heads.
    e.g.: -n 16,1""",
)
parser.add_argument(
    "-ms",
    "--max_split_per_batch",
    type=int,
    nargs="*",
    default=[32],
    help="""kv seqlens max split num for per batch.
    e.g.: -ms 32""",
)
parser.add_argument(
    "--varlen",
    action="store_true",
    help="""variable kv seqlens per batch. Default: False.
    --varlen # True""",
)
parser.add_argument(
    "-nps",
    "--non_persistent_mode",
    action="store_true",
    help="""variable kv seqlens per batch. Default: False.
    --varlen # True""",
)
parser.add_argument(
    "-mm",
    "--metadata_mode",
    type=str,
    choices=list(MLA_METADATA_MODES),
    default=None,
    help="""get_mla_metadata_v1 planner: fast (v1_2), v1_0 or v1_1.
    Default: v1_0 with -nps, else fast.
    e.g.: -mm v1_1""",
)
parser.add_argument(
    "-pl",
    "--paged_layout",
    type=str,
    choices=["LEGACY", "3BUFFER", "DS32_OPUS"],
    default="LEGACY",
    help="""kv paged layout for persistent mode.
        LEGACY: kv buffer is common buffer with nope and rope parts.
        3BUFFER: kv buffer is 3-buffer with nope, kv_scale and rope parts.
        e.g.: -pl 3BUFFER""",
)
parser.add_argument(
    "-sd",
    "--scale_dim",
    type=int,
    default=16,
    help="""scale dim.
    e.g.: -sd 16""",
)
parser.add_argument(
    "-lse",
    "--return_lse",
    action="store_true",
    help="""return lse. Default: False.
    --lse # True""",
)
parser.add_argument(
    "--causal",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="""apply the causal mask across the decode_qlen query tokens. Default: True.
    Only matters for decode_qlen > 1; --no-causal needs a non-masked (msk0)
    kernel, which today exists for gfx950 bf16/bf16 persistent only.
    e.g.: --no-causal""",
)
parser.add_argument(
    "-pad",
    "--pad_batches",
    type=int,
    nargs="*",
    default=[0],
    help="""trailing CUDA-graph padding rows (no queries, no KV) per batch.
    Non-zero runs the planner with uni_seqlen_qo=-1. Default: 0.
    e.g.: -pad 0 1""",
)
parser.add_argument(
    "--softmax-underflow",
    action="store_true",
    help="Run gfx942/gfx950 FP8 persistent/LSE/CP uniform/long-tail checks (KV=2048, split=1).",
)
parser.add_argument(
    "--cp-world-size",
    type=int,
    choices=[1, 2],
    default=1,
    help="CP size for --softmax-underflow; CP=2 requires -n 16,4 or 32,4 and -lse.",
)


def main():
    args = parser.parse_args()
    if args.softmax_underflow:
        if not args.nhead or any(
            (nhead, q_len) not in ((16, 1), (16, 4), (64, 1), (32, 4), (8, 4))
            for nhead, q_len in args.nhead
        ):
            parser.error("For underflow, specify a supported head/query pair with -n")
        if args.non_persistent_mode:
            parser.error("Use test_mla.py for non-persistent underflow checks")
        if args.cp_world_size > 1 and (
            not args.return_lse
            or any(nhead not in (16, 32) or q_len != 4 for nhead, q_len in args.nhead)
        ):
            parser.error("CP underflow requires -n 16,4 and/or 32,4 with -lse")
        if args.block_size not in (1, 64) or (
            args.cp_world_size > 1 and args.block_size != 1
        ):
            parser.error("Underflow checks use -blk 1, or -blk 64 without CP")
        for nhead, q_len in args.nhead:
            test_mla_fp8_softmax_underflow(
                nhead=nhead,
                q_len=q_len,
                persistent=True,
                return_lse=args.return_lse,
                cp_world_size=args.cp_world_size,
                page_size=args.block_size,
            )
        return
    if args.cp_world_size != 1:
        parser.error("--cp-world-size is only supported with --softmax-underflow")
    for nhead, decode_qlen in args.nhead:
        df = []
        for (
            dtype,
            kvtype,
            ctx_len,
            batch_size,
            max_split_per_batch,
            pad_batches,
        ) in itertools.product(
            args.dtype,
            args.kv_dtype,
            args.ctxLen,
            args.batchSize,
            args.max_split_per_batch,
            args.pad_batches,
        ):
            if check_support(dtype, kvtype, nhead) and pad_batches < batch_size:
                ret = test_mla(
                    ctx_len,
                    batch_size,
                    nhead,
                    args.kv_lora_rank,
                    args.qk_nope_head_dim,
                    args.qk_rope_head_dim,
                    args.v_head_dim,
                    dtype,
                    kvtype,
                    args.block_size,
                    varlen=args.varlen,
                    decode_qlen=decode_qlen,
                    max_split_per_batch=max_split_per_batch,
                    non_persistent_mode=args.non_persistent_mode,
                    paged_layout=args.paged_layout,
                    scale_dim=args.scale_dim,
                    return_lse=args.return_lse,
                    causal=args.causal,
                    metadata_mode=args.metadata_mode
                    or ("v1_0" if args.non_persistent_mode else "fast"),
                    pad_batches=pad_batches,
                )
                df.append(ret)
        df = pd.DataFrame(df)
        df_md = df.to_markdown(index=False)
        aiter.logger.info("mla_persistent summary (markdown):\n%s", df_md)
    check_fold_seqlen_indptr_cuda_graph_capture()
    aiter.logger.info("_fold_seqlen_indptr cuda-graph capture: passed")
    test_mla_v1_0_kv_tail()
    aiter.logger.info("v1_0 KV tail end-to-end: passed")
    if get_gfx() == "gfx950":
        test_mla_xcd_wave_cap()
        aiter.logger.info("XCD wave cap re-cut on and off: passed")
        check_fp8_gqa16_multi_tile_batch(1)
        check_fp8_gqa16_multi_tile_batch(1, return_lse=True)
        aiter.logger.info("fp8 gqa16 qlen 1 multi-tile batch: passed")
    if get_gfx_runtime() == "gfx950":
        run_bf16_qh64_decode_checks()
    return df if args.nhead else None


if __name__ == "__main__":
    df = main()
