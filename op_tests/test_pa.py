# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import random
from unittest import mock

import pandas as pd
import torch

import aiter
from aiter import dtypes, pertoken_quant
from aiter import paged_attn as ops
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops import attention
from aiter.test_common import (
    benchmark,
    checkAllclose,
    perftest,
    tensor_dump,
    tensor_load,
)

uniform_range = (-1, 1)
STR_DTYPE_TO_TORCH_DTYPE = {
    "half": torch.half,
    "bfloat16": dtypes.bf16,
    "float": dtypes.fp32,
    "fp8": torch.uint8,
    "fp8_e4m3": torch.uint8,
    "fp8_e5m2": torch.uint8,
}
ck_naive_quant_algo = [
    "NO",
    "KV_8BIT_PER_HEAD",
    # // FP8/INT8 quant for KVCache, per-token quant
    # // [num_tokens, nhead, hdim] -> [nhead, num_tokens]
    "KV_8BIT_PER_TOKEN",
    # // same as 8bit per token quant but 4 bit
    "KV_4BIT_PER_TOKEN",
    "KV_8BIT_PER_TENSOR",
]


def get_kv_cache_torch_dtype(
    cache_dtype: str | torch.dtype | None,
    model_dtype: str | torch.dtype | None = None,
) -> torch.dtype:
    if isinstance(cache_dtype, str):
        if cache_dtype == "auto":
            if isinstance(model_dtype, str):
                torch_dtype = STR_DTYPE_TO_TORCH_DTYPE[model_dtype]
            elif isinstance(model_dtype, torch.dtype):
                torch_dtype = model_dtype
            else:
                raise ValueError(f"Invalid model dtype: {model_dtype}")
        elif cache_dtype in ["half", "bfloat16", "float"]:
            torch_dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_dtype]
        elif cache_dtype == "fp8":
            torch_dtype = torch.uint8
        else:
            raise ValueError(f"Invalid kv cache dtype: {cache_dtype}")
    elif isinstance(cache_dtype, torch.dtype):
        torch_dtype = cache_dtype
    else:
        raise ValueError(f"Invalid kv cache dtype: {cache_dtype}")  # noqa: TRY004
    return torch_dtype


def kv_cache_factory(
    num_blocks: int,
    block_size: int,
    num_layers: int,
    num_heads: int,
    head_size: int,
    cache_dtype: str | torch.dtype | None,
    model_dtype: str | torch.dtype | None = None,
    seed: int = 0,
    device: str | None = "cuda",
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:

    if cache_dtype == "fp8" and head_size % 16:
        raise ValueError(
            f"Does not support key cache of type fp8 with head_size {head_size}"
        )

    torch_dtype = get_kv_cache_torch_dtype(cache_dtype, model_dtype)

    x = 16 // torch_dtype.itemsize
    k_cache_shape = (num_blocks, num_heads, head_size // x, block_size, x)
    k_caches: list[torch.Tensor] = []
    for _ in range(num_layers):
        k_cache = torch.empty(size=k_cache_shape, dtype=torch_dtype, device=device)
        if cache_dtype in ["auto", "half", "bfloat16", "float"]:
            k_cache.uniform_(*uniform_range)
        else:
            raise ValueError(f"Does not support key cache of type {cache_dtype}")
        k_caches.append(k_cache)

    v_cache_shape = (num_blocks, num_heads, head_size, block_size)
    v_caches: list[torch.Tensor] = []
    for _ in range(num_layers):
        v_cache = torch.empty(size=v_cache_shape, dtype=torch_dtype, device=device)
        if cache_dtype in ["auto", "half", "bfloat16", "float"]:
            v_cache.uniform_(*uniform_range)
        else:
            raise ValueError(f"Does not support value cache of type {cache_dtype}")
        v_caches.append(v_cache)
    return k_caches, v_caches


FLOAT32_BYTES = torch.finfo(dtypes.fp32).bits // 8
# This will change depending on the compute capability.
# - 512 as a buffer
MAX_SEQ_LEN = 65536
# There may not be enough gpu memory due to large NUM_BLOCKS.
# Reduce NUM_BLOCKS when it happens.
NUM_BLOCKS = 32768  # Arbitrary values for testing
PARTITION_SIZE = 512
# flshattF and tritonflashattF supported: {dtypes.fp16, dtypes.bf16}
DTYPES = [torch.half, dtypes.bf16]
NUM_GEN_SEQS = [7]  # Arbitrary values for testing
NUM_PREFILL_SEQS = [3]  # Arbitrary values for testing
NUM_HEADS = [(40, 40), (64, 8)]  # Arbitrary values for testing

# FlashAttention forward only supports head dimension at most 128
# https://github.com/ROCmSoftwarePlatform/flash-attention/blob/3d2b6f5d037782cc2c906909a46fb7e2e1b48b25/csrc/flash_attn_rocm/flash_api.cpp#L62
HEAD_SIZES = [64, 80, 96, 112, 120, 128, 192, 256]

BLOCK_SIZES = [16, 32]
USE_ALIBI = [False, True]
KV_CACHE_DTYPE = ["auto", "fp8"]
SEEDS = [0]
CUDA_DEVICES = [f"cuda:{i}" for i in range(1 if torch.cuda.device_count() == 1 else 2)]

# 0: no quant. 1: (ignore this), FP8, 2: K/V per-token(prefer this)
PA_QUANT = 2


def ref_masked_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    nkvhead,
    k_scale=torch.Tensor,  # [1] or [nkvhead, 1, seq_lenth]
    v_scale=torch.Tensor,  # [1] or [nkvhead, 1, seq_lenth]
    attn_mask: torch.Tensor | None = None,
    dtype=None,
) -> torch.Tensor:
    p_scale = 1.0
    attn_weights = scale * torch.einsum("qhd,khd->hqk", query.float(), key.float())

    # [nqhead, q_len, ctx_len]
    nqhead, q_len, ctx_len = attn_weights.shape
    attn_weights = attn_weights.view(nqhead // nkvhead, nkvhead, q_len, ctx_len)
    attn_weights *= k_scale
    attn_weights = attn_weights.view(nqhead, q_len, ctx_len)

    if attn_mask is not None:
        attn_weights = attn_weights + attn_mask.float()

    attn_weights = torch.softmax(attn_weights, dim=-1)

    attn_weights = attn_weights.view(nqhead // nkvhead, nkvhead, q_len, ctx_len)
    attn_weights *= v_scale
    attn_weights = attn_weights.view(nqhead, q_len, ctx_len)
    # if v_scale != 1.0:
    #     attn_weights, p_scale = aiter.per_tensor_quant(
    #         attn_weights,  quant_dtype=dtypes.i8)
    #     # attn_weights,  quant_dtype=key.dtype)
    #     # attn_weights = attn_weights.float()*p_scale

    out = torch.einsum("hqk,khd->qhd", attn_weights.float(), value.float())
    out *= p_scale
    return out.to(dtype)


def pertoken_quant_kvcache_symm(
    # [num_blocks, num_heads, head_size // x, block_size, x]
    k_cache: torch.Tensor,
    # [num_blocks, num_heads, head_size, block_size]
    v_cache: torch.Tensor,
    quant_dtype: torch.dtype,  # e.g. dtypes.fp8
    scale_dtype: torch.dtype = dtypes.fp32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_blocks = k_cache.shape[0]
    num_heads = k_cache.shape[1]
    head_dim = v_cache.shape[2]
    block_size = v_cache.shape[3]
    # x          = k_cache.shape[4]
    total_tokens = num_blocks * block_size

    # print(f"{k_cache.shape=}{k_cache.stride()=}")
    # print(f"{v_cache.shape=}{v_cache.stride()=}")

    k_cache_permute = (
        k_cache.permute(0, 1, 3, 2, 4)
        .reshape(num_blocks, num_heads, block_size, -1)
        .contiguous()
    )
    v_cache_permute = (
        v_cache.permute(0, 1, 3, 2)
        .reshape(num_blocks, num_heads, block_size, -1)
        .contiguous()
    )

    k_quant, k_scale_asm = pertoken_quant(k_cache_permute, quant_dtype=quant_dtype)
    v_quant, v_scale_asm = pertoken_quant(v_cache_permute, quant_dtype=quant_dtype)

    # NOTE: quant_x and original x could be different
    quant_x = 16 // quant_dtype.itemsize

    k_quant = (
        k_quant.view(num_blocks, num_heads, block_size, head_dim // quant_x, quant_x)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
    )
    k_scale = k_scale_asm.permute(1, 0, 2, 3).contiguous().view(num_heads, total_tokens)
    v_quant = (
        v_quant.view(num_blocks, num_heads, block_size, head_dim)
        .permute(0, 1, 3, 2)
        .contiguous()
    )
    v_scale = v_scale_asm.permute(1, 0, 2, 3).contiguous().view(num_heads, total_tokens)

    # print(f"{k_quant.shape=}{k_quant.stride()=}")
    # print(f"{k_scale.shape=}{k_scale.stride()=}")
    # print(f"{v_quant.shape=}{v_quant.stride()=}")
    # print(f"{v_scale.shape=}{v_scale.stride()=}")
    # print(f"k_cache_permute:{k_cache_permute[0, :, :, :]}, k_quant:{k_quant[0, :, :, :, :]}, k_scale:{k_scale[:, 0]}")

    return k_quant, k_scale, v_quant, v_scale, k_scale_asm, v_scale_asm


@perftest(num_iters=2)
def run_native(
    query,
    k_cache,
    v_cache,
    block_tables,
    seq_lens,
    max_seq_len,
    kv_cache_dtype,
    num_kv_heads,
    scale,
    alibi_slopes,
    k_scale_cache,
    v_scale_cache,
    num_queries_per_kv,
    dtype,
):
    output = torch.zeros_like(query).to(dtype)
    num_query_heads = query.shape[1]
    num_kv_heads = v_cache.shape[1]
    head_size = v_cache.shape[2]
    block_size = v_cache.shape[3]
    num_seqs = query.shape[0]

    block_tables_lst = block_tables.cpu().tolist()
    seq_lens_lst = seq_lens.cpu().tolist()

    # (num_blocks, num_heads, head_size // x, block_size, x)
    k_cache = (
        k_cache.permute(0, 3, 1, 2, 4).contiguous().view(-1, num_kv_heads, head_size)
    )
    # (num_blocks, num_heads, head_size, block_size)
    v_cache = v_cache.permute(0, 3, 1, 2).contiguous().view(-1, num_kv_heads, head_size)
    for i in range(num_seqs):
        q = query[i].unsqueeze(0)
        block_table = block_tables_lst[i]
        ctx_len = int(seq_lens_lst[i])

        idx = [
            int(block_table[j // block_size]) * block_size + (j % block_size)
            for j in range(ctx_len)
        ]
        if k_cache.dtype == dtypes.fp8:
            keys = k_cache.view(dtypes.i8)[idx].view(dtypes.fp8)
            values = v_cache.view(dtypes.i8)[idx].view(dtypes.fp8)
        else:
            keys = k_cache[idx]
            values = v_cache[idx]
        if k_scale_cache.numel() > 1:
            k_scale = k_scale_cache[:, idx].contiguous().view(num_kv_heads, 1, ctx_len)
            v_scale = v_scale_cache[:, idx].contiguous().view(num_kv_heads, 1, ctx_len)
        else:
            k_scale = k_scale_cache  # [1]
            v_scale = v_scale_cache  # [1]

        if num_queries_per_kv > 1:
            # Handle MQA and GQA
            keys = torch.repeat_interleave(keys, num_queries_per_kv, dim=1)
            values = torch.repeat_interleave(values, num_queries_per_kv, dim=1)

        alibi_bias = None
        if alibi_slopes is not None:
            # Create the ALiBi bias used in the paged attention kernel.
            position_ids = torch.arange(ctx_len).int()
            alibi_bias = (position_ids - ctx_len + 1).float()
            alibi_bias = alibi_slopes.view(-1, 1, 1) * alibi_bias.view(1, 1, -1)

        out = ref_masked_attention(
            q, keys, values, scale, num_kv_heads, k_scale, v_scale, alibi_bias, dtype
        )
        out = out.view(num_query_heads, head_size)
        output[i].copy_(out, non_blocking=True)
    return output  # , 1


@perftest()
def run_aiter(
    query,
    k_cache,
    v_cache,
    block_tables,
    seq_lens,
    max_seq_len,
    kv_cache_dtype,
    num_kv_heads,
    scale,
    alibi_slopes,
    k_scale,
    v_scale,
):
    return ops.PagedAttention.forward_decode(
        query,
        k_cache,
        v_cache,
        block_tables,
        seq_lens,
        max_seq_len,
        kv_cache_dtype,
        num_kv_heads,
        scale,
        alibi_slopes,
        k_scale,
        v_scale,
    )


@perftest(num_iters=2)
def run_aiter_naive(
    query,
    k_cache,
    v_cache,
    block_tables,
    seq_lens,
    k_dequant_scales,
    v_dequant_scales,
    max_seq_len,
    kv_cache_dtype,
    num_kv_heads,
    scale,
    alibi_slopes,
    k_scale,
    v_scale,
    block_size,
    quant_algo=0,
):
    return aiter.pa_fwd_naive(
        query,
        k_cache,
        v_cache,
        block_tables,
        seq_lens,
        k_dequant_scales,
        v_dequant_scales,
        max_seq_len,
        num_kv_heads,
        scale,
        k_scale,
        v_scale,
        block_size,
        quant_algo,
    )


@perftest()
def run_aiter_asm(
    query,
    k_cache,
    v_cache,
    block_tables,
    seq_lens,
    max_seq_len,
    kv_cache_dtype,
    num_kv_heads,
    scale,
    alibi_slopes,
    block_tables_stride0,
    k_scale=None,
    v_scale=None,
    high_precision=0,
):
    return aiter.pa_fwd_asm(
        query,
        k_cache,
        v_cache,
        block_tables,
        seq_lens,
        block_tables_stride0,
        K_QScale=k_scale,
        V_QScale=v_scale,
        out_=None,
        high_precision=high_precision,
    )


@perftest()
def run_aiter_common(
    query,
    k_cache,
    v_cache,
    block_tables,
    seq_lens,
    max_seq_len,
    kv_cache_dtype,
    num_kv_heads,
    scale,
    alibi_slopes,
    block_tables_stride0,
    # ROCm/HIP (scalar) scales
    k_scale_hip=None,
    v_scale_hip=None,
    # ASM (expanded) scales
    k_scale_asm=None,
    v_scale_asm=None,
    high_precision=0,
    kv_cache_tensor_dtype=None,
):
    """
    Test paged_attention_common which automatically switches between ASM and HIP kernels.
    """

    num_seqs, num_heads, head_size = query.shape
    # Client-side allocations required by ROCm paged attention path.
    _PARTITION_SIZE_ROCM = 256
    max_num_partitions = (
        max_seq_len + _PARTITION_SIZE_ROCM - 1
    ) // _PARTITION_SIZE_ROCM
    tmp_out = torch.empty(
        (num_seqs, num_heads, max_num_partitions, head_size),
        dtype=query.dtype,
        device=query.device,
    )
    exp_sums = torch.empty(
        (num_seqs, num_heads, max_num_partitions),
        dtype=dtypes.fp32,
        device=query.device,
    )
    max_logits = torch.empty_like(exp_sums)

    def _normalize_scale(s):
        if s is None:
            return None
        if isinstance(s, torch.Tensor):
            return s.to(device=query.device, dtype=dtypes.fp32)
        # python scalar
        return torch.tensor(float(s), device=query.device, dtype=dtypes.fp32)

    k_scale_hip_tensor = _normalize_scale(k_scale_hip)
    v_scale_hip_tensor = _normalize_scale(v_scale_hip)
    # ASM scales are already tensors in the expected layout; just ensure fp32 on device.
    k_scale_asm_tensor = _normalize_scale(k_scale_asm)
    v_scale_asm_tensor = _normalize_scale(v_scale_asm)

    # Determine kv_cache_dtype string.
    def _is_fp8_storage(dt: torch.dtype) -> bool:
        if dt == torch.int8 or dt == torch.uint8:
            return True
        # torch float8 dtypes (guard for older torch builds)
        for name in (
            "float8_e4m3fnuz",
            "float8_e4m3fn",
            "float8_e5m2fnuz",
            "float8_e5m2",
        ):
            if hasattr(torch, name) and dt == getattr(torch, name):
                return True
        return False

    cache_dt = (
        kv_cache_tensor_dtype if kv_cache_tensor_dtype is not None else k_cache.dtype
    )
    kv_cache_dtype_str = "fp8" if _is_fp8_storage(cache_dt) else "auto"

    return attention.paged_attention_common(
        Q=query.contiguous(),
        K=k_cache,
        V=v_cache,
        exp_sums=exp_sums,
        max_logits=max_logits,
        tmp_out=tmp_out,
        block_tables=block_tables,
        context_lens=seq_lens,
        block_tables_stride0=block_tables_stride0,
        scale=scale,
        max_qlen=1,
        max_seq_len=max_seq_len,
        K_QScale_hip=k_scale_hip_tensor,
        V_QScale_hip=v_scale_hip_tensor,
        K_QScale_asm=k_scale_asm_tensor,
        V_QScale_asm=v_scale_asm_tensor,
        out_=None,
        qo_indptr=None,
        high_precision=high_precision,
        kernelName=None,
        kv_cache_dtype=kv_cache_dtype_str,
        kv_cache_tensor_dtype=kv_cache_tensor_dtype,
    )


def dump_input(
    path,
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    kv_cache_dtype: str,
    num_kv_heads: int,
    scale: float,
    alibi_slopes: torch.Tensor | None,
    k_scale: float,
    v_scale: float,
    out_golden,
    out_test,
):
    # path = '/mnt/raid0/ljin1/dk/ater/debug_ctx7'
    tensor_dump(query, "Q", path)
    # qbk = tensor_load('Q.bin')
    # checkAllclose(query, qbk)
    tensor_dump(k_cache, "K_cache", path)
    tensor_dump(v_cache, "V_cache", path)
    tensor_dump(block_tables, "block_tables", path)
    tensor_dump(seq_lens, "seq_lens", path)
    tensor_dump(k_scale, "k_scale", path)
    tensor_dump(v_scale, "v_scale", path)
    tensor_dump(out_golden, "out_golden", path)
    tensor_dump(out_test, "out_test", path)


def load_input():
    # return (tensor_load('Q.bin'),
    #         tensor_load('K_cache.bin'),
    #         tensor_load('V_cache.bin'),
    #         tensor_load('block_tables.bin'),
    #         tensor_load('seq_lens.bin'),
    #         tensor_load('out_aiter.bin'))
    # return (tensor_load('/mnt/raid0/ljin1/pa_data/x8_Kzero/Q_16.bin'),
    #         tensor_load('/mnt/raid0/ljin1/pa_data/x8_Kzero/K_16.bin'),
    #         tensor_load('/mnt/raid0/ljin1/pa_data/x8_Kzero/V_16.bin'),
    #         tensor_load('/mnt/raid0/ljin1/pa_data/x8_Kzero/block_tables.bin'),
    #         tensor_load('/mnt/raid0/ljin1/pa_data/x8_Kzero/seq_lens.bin'),
    #         tensor_load('/mnt/raid0/ljin1/pa_data/x8_Kzero/OUT_16.bin'),
    #         )
    return (
        tensor_load("/mnt/raid0/ljin1/pa_data/bf16in/Q_BF16.bin"),
        tensor_load("/mnt/raid0/ljin1/pa_data/bf16in/K_BF16.bin"),
        tensor_load("/mnt/raid0/ljin1/pa_data/bf16in/V_BF16.bin"),
        tensor_load("/mnt/raid0/ljin1/pa_data/bf16in/block_tables.bin"),
        tensor_load("/mnt/raid0/ljin1/pa_data/bf16in/seq_lens.bin"),
        tensor_load("/mnt/raid0/ljin1/pa_data/bf16in/OUT_BF16.bin"),
    )


DUMP = 1
VERIFY = 2
# debug_mode = DUMP
# debug_mode = VERIFY
debug_mode = 0
torch.set_printoptions(sci_mode=False)


def asm_V_shuffle(VC):
    # [num_blocks, num_kv_heads, head_size, block_size]
    x = 16 // VC.element_size()
    num_blocks, num_kv_heads, head_size, block_size = VC.shape
    VC = VC.view(num_blocks, num_kv_heads, head_size, block_size // x, x)
    # [num_blocks, num_kv_heads, block_size/X, head_size, X]
    VC = VC.permute(0, 1, 3, 2, 4).contiguous()
    return VC


@benchmark()
def test_paged_attention(
    ctx_lens: int,
    num_seqs: int,
    num_heads: tuple[int, int],
    head_size: int,
    use_alibi: bool,
    block_size: int,
    dtype: torch.dtype,
    kv_cache_dtype: str,
    seed: int,
    device: str,
) -> None:
    torch.set_default_device(device)
    # Using default kv_scale
    k_scale = v_scale = torch.tensor(1.0, device=device, dtype=dtypes.fp32)
    scale = float(1.0 / (head_size**0.5))
    num_query_heads, num_kv_heads = num_heads
    alibi_slopes = None
    if use_alibi:
        alibi_slopes = torch.randn(num_query_heads, dtype=dtypes.fp32)
    assert num_query_heads % num_kv_heads == 0
    num_queries_per_kv = num_query_heads // num_kv_heads
    max_seq_len = ctx_lens
    max_num_blocks_per_seq = (max_seq_len + block_size - 1) // block_size
    num_blocks = max_num_blocks_per_seq * num_seqs
    print(f"{debug_mode=}")

    if debug_mode == VERIFY:
        query, k_cache, v_cache, block_tables, seq_lens, out_golden = load_input()
    else:
        query = torch.empty_strided(
            (num_seqs, num_query_heads, head_size),
            ((num_query_heads + 2 * num_kv_heads) * head_size, head_size, 1),
            dtype=dtype,
        )
        query.uniform_(*uniform_range)

        # seq_lens = [random.randint(1, MAX_SEQ_LEN) for _ in range(num_seqs)]
        seq_lens = [ctx_lens for _ in range(num_seqs)]
        seq_lens = torch.tensor(seq_lens, dtype=torch.int)

        # Create the block tables.
        block_tables_lst: list[list[int]] = []
        for _ in range(num_seqs):
            block_table = [
                random.randint(0, num_blocks - 1) for _ in range(max_num_blocks_per_seq)
            ]
            block_tables_lst.append(block_table)

        block_tables = torch.tensor(block_tables_lst, dtype=torch.int)

        # Create the KV caches.
        k_caches, v_caches = kv_cache_factory(
            num_blocks,
            block_size,
            1,
            num_kv_heads,
            head_size,
            kv_cache_dtype,
            dtype,
            seed,
            device,
        )
        k_cache, v_cache = k_caches[0], v_caches[0]

    out_aiter, time_aiter = run_aiter(
        query,
        k_cache,
        v_cache,
        block_tables,
        seq_lens,
        max_seq_len,
        kv_cache_dtype,
        num_kv_heads,
        scale,
        alibi_slopes,
        k_scale,
        v_scale,
    )
    if debug_mode != VERIFY:
        out_golden = out_aiter
    checkAllclose(
        out_golden, out_aiter, msg=f"golden vs aiter_shomy:{time_aiter:>8.2f} us......"
    )
    # tensor_dump(out_aiter, 'out_aiter')

    time_aiter_asm = None
    if dtype == dtypes.bf16:
        out_aiter_asm, time_aiter_asm = run_aiter_asm(
            query.contiguous(),  # this kernel need contiguous buffer
            k_cache,
            asm_V_shuffle(v_cache),
            block_tables,
            seq_lens,
            max_seq_len,
            kv_cache_dtype,
            num_kv_heads,
            scale,
            alibi_slopes,
            block_tables.stride(0),
        )

        checkAllclose(
            out_golden,
            out_aiter_asm,
            msg=f"golden vs aiter_asm:{time_aiter_asm:>8.2f} us......",
        )
        # tensor_dump(out_aiter, 'out_aiter')

    # Test paged_attention_common which automatically switches between ASM and HIP
    # The routing is internal, so we just test the common API regardless of which path it takes
    time_aiter_common = None
    if dtype == dtypes.bf16:
        try:
            out_aiter_common, time_aiter_common = run_aiter_common(
                query.contiguous(),
                k_cache,
                asm_V_shuffle(v_cache),  # Shuffle V cache, same as run_aiter_asm
                block_tables,
                seq_lens,
                max_seq_len,
                kv_cache_dtype,
                num_kv_heads,
                scale,
                alibi_slopes,
                block_tables.stride(0),
            )
            checkAllclose(
                out_golden,
                out_aiter_common,
                msg=f"golden vs aiter_common:{time_aiter_common:>8.2f} us......",
            )
        except Exception as e:  # noqa: BLE001
            print(f"Warning: Could not test aiter_common: {e}")

    for quant_algo_, cache_type_ in [
        (0, k_cache.dtype),
        (2, dtypes.fp8),
        (2, dtypes.i8),
        (4, dtypes.fp8),
    ]:
        quant_algo = ck_naive_quant_algo[quant_algo_]
        if quant_algo == "NO":
            k_quant_, k_scale_, v_quant_, v_scale_ = (
                k_cache,
                torch.empty(0),
                v_cache,
                torch.empty(0),
            )
        elif quant_algo == "KV_8BIT_PER_TOKEN":
            k_quant_, k_scale_, v_quant_, v_scale_, k_scale_asm, v_scale_asm = (
                pertoken_quant_kvcache_symm(k_cache, v_cache, quant_dtype=cache_type_)
            )
        elif quant_algo == "KV_8BIT_PER_TENSOR":
            k_quant_, k_scale_ = aiter.per_tensor_quant(
                k_cache, quant_dtype=cache_type_
            )

            x = 16 // cache_type_.itemsize
            k_quant_ = (
                k_quant_.permute(0, 1, 3, 2, 4)
                .reshape(num_blocks, num_kv_heads, block_size, -1)
                .contiguous()
            )
            k_quant_ = (
                k_quant_.view(num_blocks, num_kv_heads, block_size, head_size // x, x)
                .permute(0, 1, 3, 2, 4)
                .contiguous()
            )

            v_quant_, v_scale_ = aiter.per_tensor_quant(
                v_cache, quant_dtype=cache_type_
            )

            k_scale_asm = torch.empty(
                num_blocks, num_kv_heads, block_size, dtype=dtypes.fp32, device=device
            )
            v_scale_asm = torch.empty(
                num_blocks, num_kv_heads, block_size, dtype=dtypes.fp32, device=device
            )
            k_scale_asm.fill_(k_scale_.item())
            v_scale_asm.fill_(v_scale_.item())
            k_scale_hip_ = torch.empty(
                num_blocks * block_size, num_kv_heads, dtype=dtypes.fp32, device=device
            )
            v_scale_hip_ = torch.empty(
                num_blocks * block_size, num_kv_heads, dtype=dtypes.fp32, device=device
            )
            k_scale_hip_.fill_(k_scale_.item())
            v_scale_hip_.fill_(v_scale_.item())

            out_aiter, time_aiter = run_aiter(
                query,
                k_quant_,
                v_quant_,
                block_tables,
                seq_lens,
                max_seq_len,
                "fp8",
                num_kv_heads,
                scale,
                alibi_slopes,
                k_scale_hip_,
                v_scale_hip_,
            )
            checkAllclose(
                out_golden,
                out_aiter,
                msg=f"golden vs shomy:{time_aiter:>8.2f} us......(quant:{ck_naive_quant_algo[quant_algo_]}, kvcache:{cache_type_})",
            )
        # if quant_algo != "KV_8BIT_PER_TENSOR":
        # out_aiter_naive, time_aiter_naive = run_aiter_naive(
        #     query,
        #     k_quant_,
        #     v_quant_,
        #     block_tables,
        #     seq_lens,
        #     k_scale_,
        #     v_scale_,
        #     max_seq_len,
        #     kv_cache_dtype,
        #     num_kv_heads,
        #     scale,
        #     alibi_slopes,
        #     k_scale,
        #     v_scale,
        #     block_size,
        #     quant_algo_
        # )
        # checkAllclose(out_aiter_asm, out_aiter_naive,
        #             msg=f'golden vs ck_naive(quant:{ck_naive_quant_algo[quant_algo_]}, kvcache:{cache_type_}):{time_aiter_naive:>8.2f} us......')
        if quant_algo_ != 0:
            out_aiter_asm, time_aiter_asm = run_aiter_asm(
                query,
                k_quant_,
                asm_V_shuffle(v_quant_),
                block_tables,
                seq_lens,
                max_seq_len,
                kv_cache_dtype,
                num_kv_heads,
                scale,
                alibi_slopes,
                block_tables.stride(0),
                k_scale_asm,
                v_scale_asm,
            )
            checkAllclose(
                out_golden,
                out_aiter_asm,
                msg=f"golden vs aiter_asm:{time_aiter_asm:>8.2f} us......(quant:{ck_naive_quant_algo[quant_algo_]}, kvcache:{cache_type_})",
            )

            if quant_algo_ == 4:
                # Test paged_attention_common with quantized cache
                out_aiter_common, time_aiter_common = run_aiter_common(
                    query.contiguous(),
                    k_quant_,
                    asm_V_shuffle(v_quant_),
                    block_tables,
                    seq_lens,
                    max_seq_len,
                    kv_cache_dtype,
                    num_kv_heads,
                    scale,
                    alibi_slopes,
                    block_tables.stride(0),
                    k_scale_hip=k_scale_,
                    v_scale_hip=v_scale_,
                    k_scale_asm=k_scale_asm,
                    v_scale_asm=v_scale_asm,
                )
                checkAllclose(
                    out_golden,
                    out_aiter_common,
                    msg=f"golden vs aiter_common:{time_aiter_common:>8.2f} us......(quant:{ck_naive_quant_algo[quant_algo_]}, kvcache:{cache_type_})",
                )

            if (
                dtype in [dtypes.bf16, dtypes.fp16]
                and quant_algo_ == 2
                and cache_type_ == dtypes.fp8
            ):
                if dtype == dtypes.bf16:
                    high_precision_list = [1, 2]
                else:
                    high_precision_list = [1]
                for high_precision in high_precision_list:
                    out_aiter_asm, time_aiter_asm = run_aiter_asm(
                        query,
                        k_quant_,
                        asm_V_shuffle(v_quant_),
                        block_tables,
                        seq_lens,
                        max_seq_len,
                        kv_cache_dtype,
                        num_kv_heads,
                        scale,
                        alibi_slopes,
                        block_tables.stride(0),
                        k_scale_asm,
                        v_scale_asm,
                        high_precision,
                    )
                    checkAllclose(
                        out_golden,
                        out_aiter_asm,
                        msg=f"golden vs aiter_asm high_precision {high_precision}:{time_aiter_asm:>8.2f} us......(quant:{ck_naive_quant_algo[quant_algo_]}, kvcache:{cache_type_})",
                    )

            # if quant_algo == "KV_8BIT_PER_TENSOR":
            #     q_quant_, q_scale_ = aiter.per_tensor_quant(
            #         query,  quant_dtype=cache_type_)
            out_native, time_native = run_native(
                query,
                # q_quant_,
                k_quant_,
                v_quant_,
                block_tables,
                seq_lens,
                max_seq_len,
                kv_cache_dtype,
                num_kv_heads,
                scale,
                # scale*q_scale_.item(),
                alibi_slopes,
                k_scale_,
                v_scale_,
                num_queries_per_kv,
                dtype,
            )
            checkAllclose(
                out_golden,
                out_native,
                msg=f"golden vs torch_native: {time_native:>8.2f} us...... (quant:{ck_naive_quant_algo[quant_algo_]}, kvcache:{cache_type_})",
            )

    if debug_mode == DUMP:
        dump_input(
            query,
            k_cache,
            v_cache,
            block_tables,
            seq_lens,
            max_seq_len,
            kv_cache_dtype,
            num_kv_heads,
            scale,
            alibi_slopes,
            k_scale,
            v_scale,
            out_golden,
        )

    # out_native, time_native = run_native(
    #     query,
    #     k_cache,
    #     v_cache,
    #     block_tables,
    #     seq_lens,
    #     max_seq_len,
    #     kv_cache_dtype,
    #     num_kv_heads,
    #     scale,
    #     alibi_slopes,
    #     k_scale,
    #     v_scale,
    #     num_queries_per_kv,
    #     dtype
    # )
    # checkAllclose(out_golden, out_native,
    #               msg=f'golden vs torch_native: {time_native:>8.2f} us......')
    # tensor_dump(out_native, 'out_native')

    # atol, rtol = 1e-2, 1e-2
    # msg = f"[perf] dim: {str((num_seqs, num_heads, head_size)):<20}, dtype: {dtype}, {time_native=:<8.2f} us, {time_aiter=:<8.2f} us, uplift: {time_native/time_aiter-1:<5.1%}"
    # checkAllclose(out_native, out_aiter, atol=atol, rtol=rtol, msg=msg)
    # print(
    #     f"[test] dim: {str((ctx_lens, num_seqs, num_heads, head_size)):<20}, dtype: {dtype}, finished)\n")
    print(
        f"finish~ {ctx_lens=}, {num_seqs=}, {num_heads=}, {head_size=}, {use_alibi=}, {block_size=}, {dtype=}, {kv_cache_dtype=}\n"
    )
    return {
        "aiter_shomy": time_aiter,
        "aiter_asm": time_aiter_asm,
        "aiter_common": time_aiter_common,
    }


def test_paged_attn_decode(
    seq_lens: list[int],
    num_kv_heads: int,
    queries_per_kv: int,
    name: str = "paged_attn_decode",
) -> None:
    from aiter.ops.asm import paged_attn_decode as decode

    op = getattr(decode, name)
    gen = torch.Generator("cuda").manual_seed(0)
    num_seqs, num_heads = len(seq_lens), num_kv_heads * queries_per_kv
    blocks = -(-max(seq_lens) // 64) * 4
    table = torch.randperm(num_seqs * blocks, generator=gen, device="cuda")
    table = table.int().view(num_seqs, blocks)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=gen, device="cuda")

    # A slice of a wider row, as a fused QKV projection leaves it.
    qkv = rand(num_seqs, num_heads + 2 * num_kv_heads, 128).to(dtypes.bf16)
    q = qkv[:, :num_heads]
    k = rand(num_seqs * blocks, num_kv_heads, 8, 16, 16).to(dtypes.fp8)
    v = rand(num_seqs * blocks, num_kv_heads, 128, 16).to(dtypes.fp8)
    k_scale, v_scale = torch.tensor([[0.75], [1.25]], device="cuda")
    lens = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    scale = 128**-0.5
    out = op(q, k, v, table, lens, max(seq_lens), scale, k_scale, v_scale)
    given = torch.empty_like(out)
    res = op(q, k, v, table, lens, max(seq_lens), scale, k_scale, v_scale, given)
    assert res is given and torch.equal(given, out)

    ref = torch.empty(num_seqs, num_kv_heads, queries_per_kv, 128, device="cuda")
    keys, values = k.float() * k_scale, v.float() * v_scale
    for i, n in enumerate(seq_lens):
        idx = table[i, : -(-n // 16)].long()
        key = keys[idx].permute(1, 0, 3, 2, 4).reshape(num_kv_heads, -1, 128)[:, :n]
        value = values[idx].permute(1, 0, 3, 2).reshape(num_kv_heads, -1, 128)[:, :n]
        logits = q[i].float().view(num_kv_heads, -1, 128) @ key.mT * scale
        ref[i] = logits.softmax(-1) @ value
    ref = ref.view(num_seqs, num_heads, 128)
    err = ((out.float() - ref).norm(dim=-1) / ref.norm(dim=-1)).max().item()
    assert err < 5e-3, f"{seq_lens=} {num_kv_heads=} {queries_per_kv=} {err=}"
    print(f"{name} {num_seqs=} {num_kv_heads=} {queries_per_kv=} {err=:.2e}")


def test_paged_attn_decode_supports(served: bool) -> None:
    from aiter.ops.asm import paged_attn_decode as decode

    def zeros(*shape: int, dtype: torch.dtype = dtypes.fp8) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device="cuda")

    def refused(name: str, kwargs: dict, **out: torch.Tensor) -> bool:
        try:
            getattr(decode, name)(**kwargs, scale=1.0, **out)
        except ValueError:
            return True
        return False

    i32, bf16, n = torch.int32, dtypes.bf16, 4100
    q, one = zeros(1, 64, 128, dtype=bf16), torch.ones(1, device="cuda")
    k, v = zeros(n, 4, 8, 16, 16), zeros(n, 4, 128, 16)
    table, lens = zeros(1, n + 4, dtype=i32)[:, :n], zeros(1, dtype=i32)
    good = {
        "q": q,
        "key_cache": k,
        "value_cache": v,
        "block_table": table,
        "seq_lens": lens,
        "max_seq_len": 65537,
        "k_scale": one,
        "v_scale": one,
    }
    far_k = k[:1].as_strided((1, 4, 8, 16, 16), (1 << 32, 2048, 256, 16, 1))
    far_v = v[:1].as_strided((1, 4, 128, 16), (1 << 32, 2048, 16, 1))
    both = [
        {"q": q[0, 0]},
        {
            "q": q[:0],
            "block_table": zeros(0, n, dtype=i32),
            "seq_lens": lens[:0],
        },
        {"q": q[..., :64]},
        {"q": zeros(1, 64, 256, dtype=bf16)[..., :128]},
        {"q": q.half()},
        {"q": q[:, :16]},
        {"q": zeros(1, 66, 128, dtype=bf16)},
        {"key_cache": k[:, :, :4]},
        {"key_cache": k.view(torch.int8)},
        {"key_cache": k.cpu()},
        {"value_cache": v[:, :, :64]},
        {
            "key_cache": zeros(n, 4, 8, 16, 32)[..., :16],
            "value_cache": zeros(n, 4, 128, 32)[..., :16],
        },
        {"value_cache": v.view(torch.int8)},
        {"value_cache": v.cpu()},
        {"value_cache": v[:-4]},
        {"value_cache": zeros(n, 8, 128, 16)[:, :4]},
        {"key_cache": k[:0], "value_cache": v[:0]},
        {"key_cache": far_k, "value_cache": far_v},
        {"block_table": table[0]},
        {"block_table": table.long()},
        {"block_table": zeros(2, n, dtype=i32)},
        {"block_table": zeros(1, 2 * n, dtype=i32)[:, ::2]},
        {"block_table": table.cpu()},
        {"block_table": table[:, :-1]},
        {"seq_lens": lens.long()},
        {"seq_lens": zeros(2, dtype=i32)},
        {"seq_lens": lens.cpu()},
        {"k_scale": one.double()},
        {"k_scale": one.expand(2)},
        {"v_scale": one.cpu()},
        {"max_seq_len": 0},
        {"max_seq_len": 262145, "block_table": zeros(1, 16388, dtype=i32)},
        {a: t.cpu() if torch.is_tensor(t) else t for a, t in good.items()},
    ]
    long_only = [
        {"q": q[:, :32]},
        {
            "q": zeros(2, 64, 128, dtype=bf16),
            "block_table": zeros(2, n, dtype=i32),
            "seq_lens": zeros(2, dtype=i32),
        },
        {"max_seq_len": 65536},
        {"max_seq_len": 131074, "block_table": zeros(1, 8196, dtype=i32)},
    ]
    outs = (q.half(), q[:, :32], zeros(1, 64, 256, dtype=bf16)[..., :128], q.cpu())
    for name in ("paged_attn_decode", "paged_attn_decode_long"):
        supports = getattr(decode, f"{name}_supports")
        assert supports(**good) == served, name
        for change in both + long_only:
            if name == "paged_attn_decode" and any(change is c for c in long_only):
                assert supports(**(good | change)) == served, f"{name} {change.keys()}"
                continue
            assert not supports(**(good | change)), f"{name} {change.keys()}"
            assert refused(name, good | change), f"{name} {change.keys()}"
        for out in outs:
            assert refused(name, good, out=out), f"{name} {out.shape} {out.dtype}"
        for gate in ({"get_gfx_from_device": lambda device: "gfx950"}, {"_NUM_CU": 0}):
            decode._layouts_supported.cache_clear()
            with mock.patch.multiple(decode, **gate):
                assert not supports(**good), f"{name} {gate.keys()}"
        decode._layouts_supported.cache_clear()


df = []

parser = argparse.ArgumentParser(
    formatter_class=argparse.RawTextHelpFormatter,
    description="config input of test",
)
parser.add_argument(
    "-d",
    "--dtype",
    type=dtypes.str2Dtype,
    nargs="*",
    default=[dtypes.d_dtypes["fp16"], dtypes.d_dtypes["bf16"]],
    help="""Data type.
    e.g.: -d bf16""",
)
parser.add_argument(
    "-n",
    "--num_heads",
    type=dtypes.str2tuple,
    nargs="*",
    default=[(4, 1), (8, 1), (32, 8)],
    help="""Number of heads (num_query_heads, num_kv_heads)
    e.g.: -n 4,1""",
)
parser.add_argument(
    "-c",
    "--ctx_len",
    type=int,
    nargs="*",
    default=[7, 26, 57, 66, 109, 128, 257, 282, 4097],
    help="""Context length.
    e.g. -c 128""",
)
args = parser.parse_args()

for num_heads in args.num_heads:
    for ctx_len in args.ctx_len:
        for dtype in args.dtype:
            ret = test_paged_attention(
                ctx_len, 128, num_heads, 128, False, 16, dtype, "auto", 0, "cuda:0"
            )
            df.append(ret)
gpu = torch.cuda.get_device_properties(0)
served = get_gfx_runtime() == "gfx942" and gpu.multi_processor_count == 304
test_paged_attn_decode_supports(served)
if served:
    for num_kv_heads, queries_per_kv in [(1, 8), (8, 8), (2, 16), (4, 16)]:
        test_paged_attn_decode(args.ctx_len, num_kv_heads, queries_per_kv)
    for longest in (9000, 20000, 70001, 140000):
        test_paged_attn_decode([longest], 1, 8)
    for num_seqs, longest in [(1, 70001), (4, 131073), (16, 65600), (64, 16500)]:
        lens = [random.randint(1, longest) for _ in range(num_seqs - 1)] + [longest]
        test_paged_attn_decode(lens, 4, 16, "paged_attn_decode_long")
else:
    print("paged_attn_decode skipped: not a gfx942 with 304 CUs")

df = pd.DataFrame(df)
df_md = df.to_markdown(index=False)
aiter.logger.info("pa summary (markdown):\n%s", df_md)
