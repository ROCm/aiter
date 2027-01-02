# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
import random

import pytest
import torch

from aiter.ops.triton.attention.chunked_pa_prefill import chunked_prefill_paged_decode
from aiter.ops.triton.utils.types import str_to_torch_dtype

NUM_HEADS = [64]
NUM_QUERIES_PER_KV = [1, 8]
HEAD_SIZES = [128]
DTYPES = [torch.float16]
SLIDING_WINDOW = [0, 256, 1024]
KV_CACHE_DTYPES = ["auto", "fp8e4m3"]


@pytest.fixture(autouse=True)
def _require_gpu():
    assert torch.cuda.is_available(), "chunked_pa_prefill tests need a GPU"


def context_attention_fwd_torch(
    query,  # [num_tokens, H, D]
    k,  # [num_tokens, Hkv, D]
    v,  # [num_tokens, Hkv, D]
    output,  # [num_tokens, H, D]
    k_cache,  # [B, Hkv, D/8, Blk_sz, 8]
    v_cache,  # [B, Hkv, D, Blk_sz]
    b_start_loc,  # [B+1]
    b_seq_len,  # [B]
    k_scale,
    v_scale,
    alibi_slopes=None,
    sliding_window=None,
    sm_scale=None,
):
    # Setup
    num_blocks = b_seq_len.shape[0]
    head_dim = query.shape[-1]
    num_heads = query.shape[1]
    num_kv_heads = k.shape[1]
    num_queries_per_kv = num_heads // num_kv_heads
    device = query.device

    # Softmax scale fallback
    if sm_scale is None:
        sm_scale = 1.0 / (head_dim**0.5)

    is_kv_cache_fp8 = torch.finfo(k_cache.dtype).bits == 8

    # Cast all inputs to float32
    query = query.to(torch.float32)
    k = k.to(torch.float32)
    v = v.to(torch.float32)
    k_cache = k_cache.to(torch.float32)
    v_cache = v_cache.to(torch.float32)

    for b in range(num_blocks):
        q_start = b_start_loc[b]
        q_end = b_start_loc[b + 1]
        q_len = q_end - q_start
        ctx_len = b_seq_len[b] - q_len

        q = query[q_start:q_end]  # [q_len, H, D]
        k_local = k[q_start:q_end]  # [q_len, Hkv, D]
        v_local = v[q_start:q_end]  # [q_len, Hkv, D]

        for h in range(num_heads):
            kv_h = h // num_queries_per_kv

            qh = q[:, h]  # [q_len, D]

            kc = k_cache[:, kv_h]  # [B, D//8, Blk_sz, 8]
            kc = kc.permute(0, 2, 1, 3).reshape(-1, head_dim)  # [B * Blk_sz, D]
            kc = kc[:ctx_len]  # [ctx_len, D]

            vc = v_cache[:, kv_h]  # [B, D, Blk_sz]
            vc = vc.permute(0, 2, 1).reshape(-1, head_dim)  # [B * Blk_sz, D]
            vc = vc[:ctx_len]  # [ctx_len, D]

            if is_kv_cache_fp8:
                kc = kc * k_scale
                vc = vc * v_scale

            # Compute query against context
            qk_ctx = torch.matmul(qh, kc.T)
            qk_ctx *= sm_scale

            if sliding_window and sliding_window > 0:
                q_pos = torch.arange(ctx_len, ctx_len + q_len, device=device)
                k_pos = torch.arange(ctx_len, device=device)
                rel_dist = q_pos[:, None] - k_pos[None, :]
                qk_ctx = qk_ctx.masked_fill(rel_dist >= sliding_window, -1e4)

            elif alibi_slopes is not None:
                alibi_slope = alibi_slopes[h]
                q_pos = torch.arange(ctx_len, ctx_len + q_len, device=device)[:, None]
                k_pos = torch.arange(ctx_len, device=device)[None, :]
                rel_pos = k_pos - q_pos
                alibi_bias = rel_pos.to(torch.float32) * alibi_slope
                mask = (rel_pos <= 0) & (q_pos < b_seq_len[b])
                alibi_bias = torch.where(mask, alibi_bias, float("-inf"))
                qk_ctx += alibi_bias

            p_ctx = torch.softmax(qk_ctx, dim=-1)
            acc = torch.matmul(p_ctx, vc)

            # Compute query against itself (with causal mask)
            kh = k_local[:, kv_h]  # [q_len, D]
            vh = v_local[:, kv_h]  # [q_len, D]

            qk_self = torch.matmul(qh, kh.T)
            qk_self *= sm_scale

            causal_mask = torch.triu(
                torch.ones(q_len, q_len, dtype=torch.bool, device=device), 1
            )
            qk_self = qk_self.masked_fill(causal_mask, float("-inf"))

            if sliding_window and sliding_window > 0:
                q_pos = torch.arange(q_len, device=device)
                k_pos = torch.arange(q_len, device=device)
                rel_dist = q_pos[:, None] - k_pos[None, :]
                qk_self = qk_self.masked_fill(rel_dist >= sliding_window, -10000)

            if alibi_slopes is not None:
                alibi_slope = alibi_slopes[h]
                q_pos = torch.arange(q_len, device=device)[:, None]
                k_pos = torch.arange(q_len, device=device)[None, :]
                rel_pos = k_pos - q_pos
                alibi_bias = rel_pos.to(torch.float32) * alibi_slope
                mask = (rel_pos <= 0) & (q_pos < q_len)
                alibi_bias = torch.where(mask, alibi_bias, float("-inf"))
                qk_self += alibi_bias

            p_self = torch.softmax(qk_self, dim=-1)
            acc_self = torch.matmul(p_self, vh)

            # Output
            acc_total = acc + acc_self
            output[q_start:q_end, h] = acc_total.to(output.dtype)


def _get_alibi_slopes(total_num_heads: int, device: torch.device) -> torch.Tensor:
    closest_power_of_2 = 2 ** math.floor(math.log2(total_num_heads))
    base = torch.tensor(
        2 ** (-(2 ** -(math.log2(closest_power_of_2) - 3))),
        dtype=torch.float32,
        device=device,
    )
    powers = torch.arange(1, 1 + closest_power_of_2, dtype=torch.int32, device=device)
    slopes = torch.pow(base, powers)

    if closest_power_of_2 != total_num_heads:
        extra_base = torch.tensor(
            2 ** (-(2 ** -(math.log2(2 * closest_power_of_2) - 3))),
            dtype=torch.float32,
            device=device,
        )
        num_remaining_heads = min(
            closest_power_of_2, total_num_heads - closest_power_of_2
        )
        extra_powers = torch.arange(
            start=1,
            end=1 + 2 * num_remaining_heads,
            step=2,
            dtype=torch.int32,
            device=device,
        )
        slopes = torch.cat([slopes, torch.pow(extra_base, extra_powers)], dim=0)
    return slopes


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def _pack_kv_cache(
    k_cache: torch.Tensor, v_cache: torch.Tensor, block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transpose K and V caches to the layouts the kernel reads."""
    num_kv_heads = k_cache.shape[2]
    head_size = k_cache.shape[3]
    # K_cache[num_blocks, block_size, num_kv_heads, head_size]
    # -> K_cache[num_blocks, num_kv_heads, head_size/8, block_size, 8]
    k_packed = (
        k_cache.view(-1, block_size, num_kv_heads, head_size // 8, 8)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
    )
    # V_cache[num_blocks, block_size, num_kv_heads, head_size]
    # -> V_cache[num_blocks, num_kv_heads, head_size, block_size]
    v_packed = (
        v_cache.view(-1, block_size, num_kv_heads, head_size)
        .permute(0, 2, 3, 1)
        .contiguous()
    )
    return k_packed, v_packed


def input_helper(
    BS,
    MAX_SEQ_LEN,
    MAX_CTX_LEN,
    cache_size,
    block_size,
    max_block_per_request,
    num_heads: int,
    head_size: int,
    num_queries_per_kv: int,
    dtype: torch.dtype,
    kv_cache_dtype: str,
    device: str,
    use_alibi_slope: bool,
):
    seed_everything(0)

    if use_alibi_slope:
        alibi_slopes = _get_alibi_slopes(num_heads, device)

    query_lens = [random.randint(16, MAX_SEQ_LEN) for _ in range(BS)]
    ctx_lens = [random.randint(16, MAX_CTX_LEN) for _ in range(BS)]
    seq_lens = [a + b for a, b in zip(query_lens, ctx_lens)]
    num_kv_heads = num_heads // num_queries_per_kv

    num_tokens = sum(query_lens)
    query = torch.empty(num_tokens, num_heads, head_size, dtype=dtype, device=device)
    query.uniform_(-1e-3, 1e-3)
    output = torch.empty(num_tokens, num_heads, head_size, dtype=dtype, device=device)

    kv = torch.empty(
        sum(seq_lens), 2, num_kv_heads, head_size, dtype=dtype, device=device
    )
    kv.uniform_(-1e-3, 1e-3)
    key, value = kv.unbind(dim=1)

    if kv_cache_dtype == "auto":
        cache_dtype = dtype
    else:
        cache_dtype = str_to_torch_dtype[kv_cache_dtype]
    k_cache = torch.zeros(
        cache_size,
        block_size,
        num_kv_heads,
        head_size,
        dtype=cache_dtype,
        device=device,
    )
    v_cache = torch.zeros(
        cache_size,
        block_size,
        num_kv_heads,
        head_size,
        dtype=cache_dtype,
        device=device,
    )
    k = torch.zeros(
        sum(query_lens), num_kv_heads, head_size, dtype=dtype, device=device
    )
    v = torch.zeros(
        sum(query_lens), num_kv_heads, head_size, dtype=dtype, device=device
    )
    values = torch.arange(0, cache_size, dtype=torch.long, device=device)
    values = values[torch.randperm(cache_size, device=device)]
    block_table = values[: BS * max_block_per_request].view(BS, max_block_per_request)
    b_seq_len = torch.tensor(seq_lens, dtype=torch.long, device=device)
    b_ctx_len = torch.tensor(ctx_lens, dtype=torch.long, device=device)
    b_start_loc = torch.cumsum(
        torch.tensor([0] + query_lens, dtype=torch.long, device=device), dim=0
    )
    max_input_len = MAX_SEQ_LEN
    # copy kv to cache
    b_seq_start_loc = torch.cumsum(
        torch.tensor([0] + seq_lens[:-1], dtype=torch.long, device=device), dim=0
    )
    for i in range(BS):
        for j in range(query_lens[i]):
            k[b_start_loc[i] + j].copy_(key[b_seq_start_loc[i] + b_ctx_len[i] + j])
            v[b_start_loc[i] + j].copy_(value[b_seq_start_loc[i] + b_ctx_len[i] + j])
        cur_ctx = 0
        block_id = 0
        while cur_ctx < b_ctx_len[i]:
            start_loc = b_seq_start_loc[i] + cur_ctx
            if cur_ctx + block_size > b_ctx_len[i]:
                end_loc = b_seq_start_loc[i] + b_ctx_len[i]
            else:
                end_loc = start_loc + block_size
            start_slot = block_table[i, block_id] * block_size
            end_slot = start_slot + end_loc - start_loc
            k_cache.view(-1, num_kv_heads, head_size)[start_slot:end_slot].copy_(
                key[start_loc:end_loc]
            )
            v_cache.view(-1, num_kv_heads, head_size)[start_slot:end_slot].copy_(
                value[start_loc:end_loc]
            )
            cur_ctx += block_size
            block_id += 1
    k_cache, v_cache = _pack_kv_cache(k_cache, v_cache, block_size)
    k_scale = v_scale = torch.tensor(1.0, dtype=torch.float32, device=device)

    if use_alibi_slope:
        return (
            query,
            k,
            v,
            output,
            k_cache,
            v_cache,
            block_table,
            b_start_loc,
            b_seq_len,
            max_input_len,
            k_scale,
            v_scale,
            alibi_slopes,
        )
    else:
        return (
            query,
            k,
            v,
            output,
            k_cache,
            v_cache,
            block_table,
            b_start_loc,
            b_seq_len,
            max_input_len,
            k_scale,
            v_scale,
            None,
        )


@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("num_queries_per_kv", NUM_QUERIES_PER_KV)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kv_cache_dtype", KV_CACHE_DTYPES)
@pytest.mark.parametrize("sliding_window", SLIDING_WINDOW)
@torch.inference_mode()
def test_contexted_kv_attention(
    num_heads: int,
    num_queries_per_kv: int,
    head_size: int,
    sliding_window: int,
    dtype: torch.dtype,
    kv_cache_dtype: str,
) -> None:
    device = "cuda:0"
    (
        query,
        k,
        v,
        output,
        k_cache,
        v_cache,
        block_table,
        b_start_loc,
        b_seq_len,
        max_input_len,
        k_scale,
        v_scale,
        _,
    ) = input_helper(
        BS=10,
        MAX_SEQ_LEN=1024,
        MAX_CTX_LEN=1024,
        cache_size=640,
        block_size=32,
        max_block_per_request=64,
        num_heads=num_heads,
        head_size=head_size,
        num_queries_per_kv=num_queries_per_kv,
        dtype=dtype,
        kv_cache_dtype=kv_cache_dtype,
        device=device,
        use_alibi_slope=False,
    )
    output_torch = torch.empty_like(output)
    output_triton = output

    # Run Triton
    chunked_prefill_paged_decode(
        query,
        k,
        v,
        output_triton,
        kv_cache_dtype,
        k_cache,
        v_cache,
        block_table,
        b_start_loc,
        b_seq_len,
        max_input_len,
        k_scale,
        v_scale,
        sliding_window=sliding_window,
    )
    # Run Torch
    context_attention_fwd_torch(
        query,
        k,
        v,
        output_torch,
        k_cache,
        v_cache,
        b_start_loc,
        b_seq_len,
        k_scale,
        v_scale,
        sliding_window=sliding_window,
    )
    torch.testing.assert_close(output_triton, output_torch, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("num_queries_per_kv", NUM_QUERIES_PER_KV)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kv_cache_dtype", KV_CACHE_DTYPES)
@torch.inference_mode()
def test_contexted_kv_attention_alibi(
    num_heads: int,
    num_queries_per_kv: int,
    head_size: int,
    dtype: torch.dtype,
    kv_cache_dtype: str,
) -> None:
    device = "cuda:0"
    (
        query,
        k,
        v,
        output,
        k_cache,
        v_cache,
        block_table,
        b_start_loc,
        b_seq_len,
        max_input_len,
        k_scale,
        v_scale,
        alibi_slopes,
    ) = input_helper(
        BS=10,
        MAX_SEQ_LEN=1024,
        MAX_CTX_LEN=1024,
        cache_size=640,
        block_size=32,
        max_block_per_request=64,
        num_heads=num_heads,
        head_size=head_size,
        num_queries_per_kv=num_queries_per_kv,
        dtype=dtype,
        kv_cache_dtype=kv_cache_dtype,
        device=device,
        use_alibi_slope=True,
    )
    output_torch = torch.empty_like(output)
    output_triton = output

    # Run Triton
    chunked_prefill_paged_decode(
        query,
        k,
        v,
        output_triton,
        kv_cache_dtype,
        k_cache,
        v_cache,
        block_table,
        b_start_loc,
        b_seq_len,
        max_input_len,
        k_scale,
        v_scale,
        alibi_slopes=alibi_slopes,
    )
    # Run Torch
    context_attention_fwd_torch(
        query,
        k,
        v,
        output_torch,
        k_cache,
        v_cache,
        b_start_loc,
        b_seq_len,
        k_scale,
        v_scale,
        alibi_slopes=alibi_slopes,
    )

    torch.testing.assert_close(output_triton, output_torch, atol=1e-2, rtol=1e-2)


def _decode_case(
    query: torch.Tensor,
    key_ctx: torch.Tensor,
    value_ctx: torch.Tensor,
    block_size: int,
    sm_scale: float,
):
    """Run the decode path on one token and build the fp32 reference."""
    device = query.device
    num_kv_heads = key_ctx.shape[1]
    head_size = key_ctx.shape[2]
    seq_len = key_ctx.shape[0]
    k_full = torch.zeros(
        (1, block_size, num_kv_heads, head_size),
        dtype=query.dtype,
        device=device,
    )
    v_full = torch.zeros(
        (1, block_size, num_kv_heads, head_size),
        dtype=query.dtype,
        device=device,
    )
    k_full[0, :seq_len].copy_(key_ctx)
    v_full[0, :seq_len].copy_(value_ctx)
    k_cache, v_cache = _pack_kv_cache(k_full, v_full, block_size)
    key = torch.zeros((1, num_kv_heads, head_size), dtype=query.dtype, device=device)
    value = torch.zeros_like(key)
    output = torch.empty_like(query)
    block_table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 1], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    k_scale = torch.tensor(1.0, dtype=torch.float32, device=device)
    v_scale = torch.tensor(1.0, dtype=torch.float32, device=device)

    chunked_prefill_paged_decode(
        query,
        key,
        value,
        output,
        "auto",
        k_cache,
        v_cache,
        block_table,
        query_start_loc,
        seq_lens,
        1,
        k_scale,
        v_scale,
        sm_scale=sm_scale,
    )

    q = query.float()[0]
    k = key_ctx.float()
    v = value_ctx.float()
    num_queries_per_kv = q.shape[0] // k.shape[1]
    k = k.repeat_interleave(num_queries_per_kv, dim=1)
    v = v.repeat_interleave(num_queries_per_kv, dim=1)
    scores = torch.einsum("hd,shd->hs", q, k) * sm_scale
    probs = torch.softmax(scores, dim=-1)
    ref = torch.einsum("hs,shd->hd", probs, v)
    return output[0], ref


@torch.inference_mode()
def test_decode_fp16_qk_dot_no_overflow() -> None:
    seed_everything(0)
    head_size = 128
    block_size = 16
    query = torch.full((1, 4, head_size), 23.0, dtype=torch.float16, device="cuda")
    key_ctx = torch.full(
        (block_size, 4, head_size), 23.0, dtype=torch.float16, device="cuda"
    )
    value_ctx = torch.randn(
        block_size, 4, head_size, dtype=torch.float16, device="cuda"
    )
    output, ref = _decode_case(
        query, key_ctx, value_ctx, block_size, 1.0 / math.sqrt(head_size)
    )
    assert torch.isfinite(output).all(), "FP16 QK dot product overflowed"
    torch.testing.assert_close(output.float(), ref, atol=1e-2, rtol=1e-2)


@torch.inference_mode()
def test_decode_bf16_qk_dot_precision() -> None:
    seed_everything(0)
    head_size = 128
    block_size = 16
    query = torch.randn((1, 4, head_size), dtype=torch.bfloat16, device="cuda")
    key_ctx = torch.randn(
        (block_size, 4, head_size), dtype=torch.bfloat16, device="cuda"
    )
    value_ctx = torch.randn(
        (block_size, 4, head_size), dtype=torch.bfloat16, device="cuda"
    )
    output, ref = _decode_case(
        query, key_ctx, value_ctx, block_size, 1.0 / math.sqrt(head_size)
    )
    ref_rounded = ref.to(torch.bfloat16).float()
    rel_l2 = (torch.norm(output.float() - ref_rounded) / torch.norm(ref_rounded)).item()
    assert rel_l2 < 1e-3, f"BF16 QK dot product lost precision: rel_l2={rel_l2}"
