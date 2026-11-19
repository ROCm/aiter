# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import random
import sys
from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl

from aiter.ops.triton.attention.unified_attention import (
    _is_gluon_available,
    is_2d_gluon_available,
    unified_attention,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.shuffle import shuffle_scale_batched, shuffle_weight
from aiter.ops.triton.utils.types import e4m3_dtype
from aiter.test_common import checkAllclose
from op_tests.triton_tests.quant.test_quant_mxfp4 import (
    torch_dynamic_mxfp4_quant,
)

DEVICE_ARCH = arch_info.get_arch()
IS_DEVICE_ARCH_GFX12 = DEVICE_ARCH in ("gfx1250",)


def shuffle_kv_cache(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
):
    """
    Shuffle key and value cache layout for optimized memory access.

        layout: (num_lanes, num_elements_per_thread)
            gfx1250: (16, 8) for BF16 and FP8.
            gfx950: (16, 8) for BF16 and (16, 16) for FP8.

        WMMA/MFMA instruction shape:
            BF16: 16x16x32
            FP8: 16x16x64
    """
    dtype = key_cache.dtype
    assert value_cache.dtype == dtype
    assert dtype in (torch.bfloat16, e4m3_dtype)

    num_blocks, block_size, num_kv_heads, head_size = key_cache.shape
    num_blocks_v, block_size_v, num_kv_heads_v, head_size_v = value_cache.shape
    assert block_size >= 16
    assert num_blocks == num_blocks_v
    assert num_kv_heads == num_kv_heads_v
    assert head_size == head_size_v
    assert block_size == block_size_v

    k_width = 16 // key_cache.element_size()
    key_cache_shuffled = key_cache.view(
        -1, block_size, num_kv_heads, head_size
    ).permute(0, 2, 3, 1)
    key_cache_shuffled = key_cache_shuffled.view(
        -1,
        num_kv_heads,
        head_size // k_width,
        k_width,
        block_size,
    )
    key_cache_shuffled = key_cache_shuffled.permute(0, 1, 2, 4, 3).contiguous()

    value_cache_shuffled = value_cache.view(
        -1, block_size, num_kv_heads, head_size
    ).permute(0, 2, 1, 3)
    value_cache_shuffled = value_cache_shuffled.view(
        -1,
        num_kv_heads,
        block_size // k_width,
        k_width,
        head_size,
    )
    value_cache_shuffled = value_cache_shuffled.permute(0, 1, 2, 4, 3).contiguous()

    return key_cache_shuffled, value_cache_shuffled


def dynamic_nvfp4_quant_kv_cache(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
):
    dtype = key_cache.dtype
    assert value_cache.dtype == dtype
    assert dtype == torch.bfloat16

    num_blocks, block_size, num_kv_heads, head_size = key_cache.shape
    num_blocks_v, block_size_v, num_kv_heads_v, head_size_v = value_cache.shape
    assert block_size >= 128
    assert num_blocks == num_blocks_v
    assert num_kv_heads == num_kv_heads_v
    assert head_size == head_size_v
    assert block_size == block_size_v

    key_cache_shuffled = key_cache.view(
        -1, block_size, num_kv_heads, head_size
    ).permute(0, 2, 1, 3)
    value_cache_shuffled = value_cache.view(
        -1, block_size, num_kv_heads, head_size
    ).permute(0, 2, 1, 3)

    quant_head_size = head_size // 2
    scale_width = head_size // 16

    def quant_and_shuffle(key_or_value_cache):
        cache_shuffled, cache_shuffled_scale = torch_dynamic_mxfp4_quant(
            key_or_value_cache, is_nvfp4=True
        )
        cache_shuffled_scale = cache_shuffled_scale.view(
            -1, num_kv_heads, block_size, scale_width
        )
        cache_shuffled = shuffle_weight(cache_shuffled, arch="gfx950").view(
            -1, num_kv_heads, block_size * quant_head_size
        )
        cache_shuffled_scale = shuffle_scale_batched(cache_shuffled_scale).view(
            -1, num_kv_heads, block_size * scale_width
        )
        cache_shuffled = torch.cat(
            [
                cache_shuffled.view(torch.uint8),
                cache_shuffled_scale.view(torch.uint8),
            ],
            dim=-1,
        ).contiguous()
        cache_shuffled = cache_shuffled.view(
            -1, num_kv_heads, block_size, quant_head_size + scale_width
        )
        return cache_shuffled

    key_cache_quant_and_shuffled = quant_and_shuffle(key_cache_shuffled)
    value_cache_quant_and_shuffled = quant_and_shuffle(value_cache_shuffled)

    return key_cache_quant_and_shuffled, value_cache_quant_and_shuffled


def uniform_random(shape, start=0, end=1, dtype=torch.float32, device="cuda"):
    return (end - start) * torch.rand(shape, dtype=dtype, device=device) + start


def generate_data(
    seq_lens,
    num_blocks=32768,
    block_size=32,
    head_size=64,
    v_head_size=None,
    num_heads=(16, 2),
    sliding_window=None,
    q_dtype=torch.bfloat16,
    kv_dtype=torch.bfloat16,
    out_dtype=torch.bfloat16,
    shuffled_kv_cache=False,
    use_q_descale=None,
    use_kv_descale=None,
    use_out_scale=False,
    device="cuda",
):
    torch.manual_seed(0)
    num_seqs = len(seq_lens)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads = num_heads[0]
    num_kv_heads = num_heads[1]
    assert num_query_heads % num_kv_heads == 0
    if v_head_size is None:
        v_head_size = head_size
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    if sliding_window is not None and sliding_window > 0:
        window_size = (sliding_window - 1, 0)
    else:
        window_size = (-1, -1)
    scale = head_size**-0.5

    # Descales default to "on for any non-bf16 input" unless the caller overrides.
    if use_q_descale is None:
        use_q_descale = q_dtype != torch.bfloat16
    if use_kv_descale is None:
        use_kv_descale = kv_dtype != torch.bfloat16

    # ---- query ----
    query = torch.randn(
        sum(query_lens), num_query_heads, head_size, dtype=torch.float32, device=device
    )
    query_scales = None
    if q_dtype == torch.uint8:
        query = query / 10
        maybe_quant_query = query.view(-1, head_size)
        maybe_quant_query, query_scales = torch_dynamic_mxfp4_quant(
            maybe_quant_query, is_nvfp4=True
        )
        maybe_quant_query = maybe_quant_query.view(-1, num_query_heads, head_size // 2)
        query_scales = query_scales.view(-1, num_query_heads, head_size // 16)
        query = query.to(e4m3_dtype)
    else:
        query = query.to(q_dtype)
        maybe_quant_query = query

    # ---- kv cache ----
    key_cache = torch.randn(
        num_blocks,
        block_size,
        num_kv_heads,
        head_size,
        dtype=torch.float32,
        device=device,
    )
    value_cache = torch.randn(
        num_blocks,
        block_size,
        num_kv_heads,
        v_head_size,
        dtype=torch.float32,
        device=device,
    )
    if kv_dtype == torch.uint8:
        key_cache_orig = key_cache.to(e4m3_dtype)
        value_cache_orig = value_cache.to(e4m3_dtype)
        key_cache, value_cache = dynamic_nvfp4_quant_kv_cache(
            key_cache.to(torch.bfloat16), value_cache.to(torch.bfloat16)
        )
    else:
        key_cache_orig = key_cache.to(kv_dtype)
        value_cache_orig = value_cache.to(kv_dtype)
        if shuffled_kv_cache:
            key_cache, value_cache = shuffle_kv_cache(key_cache_orig, value_cache_orig)
        else:
            key_cache, value_cache = key_cache_orig, value_cache_orig

    cu_query_lens = torch.tensor(
        [0] + query_lens, dtype=torch.int32, device=device
    ).cumsum(dim=0, dtype=torch.int32)
    kv_lens = torch.tensor(kv_lens, dtype=torch.int32, device=device)

    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    max_num_blocks_per_seq = (
        min(max_num_blocks_per_seq * num_seqs, num_blocks) // num_seqs
    )
    total_ind_count = num_seqs * max_num_blocks_per_seq
    values = torch.arange(0, total_ind_count, dtype=torch.int, device=device)
    values = values[torch.randperm(total_ind_count, device=device)]
    block_tables = values.view(num_seqs, max_num_blocks_per_seq).contiguous()

    sinks = torch.randn(num_query_heads, dtype=torch.float32, device=device)

    output = torch.empty(
        sum(query_lens), num_query_heads, v_head_size, dtype=out_dtype, device=device
    )

    # ---- descales / output scale ----
    q_descale = None
    k_descale = None
    v_descale = None
    output_scale = None
    if use_q_descale:
        q_descale = uniform_random(
            1, start=1e-4, end=1.0, dtype=torch.float32, device=device
        )
    if use_kv_descale:
        k_descale = uniform_random(
            1, start=1e-4, end=1.0, dtype=torch.float32, device=device
        )
        v_descale = uniform_random(
            1, start=1e-4, end=1.0, dtype=torch.float32, device=device
        )
    if use_out_scale:
        output_scale = 1.0 / uniform_random(
            1, start=1e-4, end=1.0, dtype=torch.float32, device=device
        )

    return (
        query,
        key_cache_orig,
        value_cache_orig,
        key_cache,
        value_cache,
        sinks,
        output,
        cu_query_lens,
        kv_lens,
        max_query_len,
        max_kv_len,
        scale,
        window_size,
        block_tables,
        maybe_quant_query,
        query_scales,
        q_descale,
        k_descale,
        v_descale,
        output_scale,
    )


def ref_paged_attn(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    query_lens: list[int],
    kv_lens: list[int],
    block_tables: torch.Tensor,
    scale: float,
    out_dtype: torch.dtype,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    sinks: torch.Tensor | None = None,
    q_descale: torch.Tensor | None = None,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
    output_scale: torch.Tensor | None = None,
    causal: int = 1,
) -> torch.Tensor:
    num_seqs = len(query_lens)
    _, block_size, num_kv_heads, head_size = key_cache.shape
    v_head_size = value_cache.shape[-1]
    outputs: list[torch.Tensor] = []
    start_idx = 0
    query = query.to(torch.float32)
    key_cache = key_cache.to(torch.float32)
    value_cache = value_cache.to(torch.float32)
    if q_descale is not None:
        query = query * q_descale
    if k_descale is not None:
        key_cache = key_cache * k_descale
    if v_descale is not None:
        value_cache = value_cache * v_descale
    for i in range(num_seqs):
        query_len = query_lens[i]
        kv_len = kv_lens[i]
        q = query[start_idx : start_idx + query_len]
        q *= scale

        num_kv_blocks = (kv_len + block_size - 1) // block_size
        block_indices = block_tables[i, :num_kv_blocks]

        k = key_cache[block_indices].view(-1, num_kv_heads, head_size)
        k = k[:kv_len]
        v = value_cache[block_indices].view(-1, num_kv_heads, v_head_size)
        v = v[:kv_len]

        if q.shape[1] != k.shape[1]:
            k = torch.repeat_interleave(k, q.shape[1] // k.shape[1], dim=1)
            v = torch.repeat_interleave(v, q.shape[1] // v.shape[1], dim=1)
        attn = torch.einsum("qhd,khd->hqk", q, k).float()
        empty_mask = torch.ones(query_len, kv_len, device=q.device, dtype=torch.float32)
        mask = torch.triu(empty_mask, diagonal=kv_len - query_len + 1).bool()
        if sliding_window is not None:
            sliding_window_mask = (
                torch.triu(
                    empty_mask, diagonal=kv_len - (query_len + sliding_window) + 1
                )
                .bool()
                .logical_not()
            )
            mask |= sliding_window_mask
        if soft_cap is not None and soft_cap > 0:
            attn = soft_cap * torch.tanh(attn / soft_cap)
        if causal:
            attn.masked_fill_(mask, float("-inf"))
        if sinks is not None:
            s_aux = sinks[:, None, None].repeat_interleave(attn.shape[-2], dim=-2)
            attn = torch.cat((attn, s_aux), dim=-1)
        attn = torch.softmax(attn, dim=-1).to(v.dtype)
        if sinks is not None:
            attn = attn[..., :-1]
        out = torch.einsum("hqk,khd->qhd", attn, v)
        outputs.append(out)
        start_idx += query_len

    out = torch.cat(outputs, dim=0)
    if output_scale is not None:
        out = out / output_scale

    return out.to(out_dtype)


@pytest.mark.parametrize(
    "seq_lens",
    [
        [(1, 1328)],
        [(1, 8192)] * 32,
        [(1, 523), (1, 37), (1, 2011)],
        [(1, 1328), (1, 523), (1, 37), (1, 2011), (1, 8192)],
    ],
)
@pytest.mark.parametrize("num_heads", [(64, 8), (8, 1)])
@pytest.mark.parametrize("head_size", [64])
@pytest.mark.parametrize("sliding_window", [None])
@pytest.mark.parametrize(
    "q_dtype, kv_dtype, o_dtype, block_size, use_out_scale",
    [
        (torch.bfloat16, torch.bfloat16, torch.bfloat16, 64, False),
        (torch.bfloat16, e4m3_dtype, torch.bfloat16, 128, False),
        (e4m3_dtype, e4m3_dtype, torch.bfloat16, 128, False),
        (e4m3_dtype, e4m3_dtype, e4m3_dtype, 128, True),
        (e4m3_dtype, torch.uint8, torch.bfloat16, 128, False),
        (torch.uint8, torch.uint8, torch.bfloat16, 128, False),
    ],
)
@pytest.mark.parametrize("soft_cap", [None])
@pytest.mark.parametrize("num_blocks", [32768])
@pytest.mark.parametrize("shuffled_kv_cache", [True, False])
@pytest.mark.parametrize("force_fp8_pv", [False, True])
@torch.inference_mode()
def test_triton_unified_attn_3d(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    sliding_window: int | None,
    block_size: int,
    soft_cap: float | None,
    num_blocks: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    o_dtype: torch.dtype,
    shuffled_kv_cache: bool,
    use_out_scale: bool,
    force_fp8_pv: bool,
) -> None:
    torch.cuda.empty_cache()

    if DEVICE_ARCH not in (
        "gfx950",
        "gfx1250",
    ):
        # gfx1250 -> Gluon
        # gfx950 -> Triton
        pytest.skip(f"skip {DEVICE_ARCH}")

    if force_fp8_pv and kv_dtype != torch.uint8:
        pytest.skip("force_fp8_pv_on_fp4_kv_cache only applies to an NVFP4 KV cache")
    if kv_dtype == torch.uint8:
        if DEVICE_ARCH not in ("gfx1250",):
            pytest.skip(f"NVFP4 KV cache requires {DEVICE_ARCH}")
        if not shuffled_kv_cache:
            pytest.skip("NVFP4 KV cache requires shuffled KV cache")

    if shuffled_kv_cache:
        if q_dtype == e4m3_dtype and kv_dtype == e4m3_dtype and block_size < 32:
            pytest.skip(
                "For A8W8 Unified Attention with pre-shuffled KV cache, only block_size >= 32 is supported"
            )

        num_stage_assume = 2
        kv_cache_shared_mem_size = (
            2 * num_stage_assume * block_size * head_size * kv_dtype.itemsize
        )
        LDS_limit = 327680 if IS_DEVICE_ARCH_GFX12 else 262144
        if kv_cache_shared_mem_size > LDS_limit:
            pytest.skip(
                f"Skipping test for KV cache LDS required memory = {kv_cache_shared_mem_size / 1024} kB > 320 kB"
            )

    # TODO: Uncomment after pytorch adds support for manual_seed
    torch.manual_seed(0)
    query_lens = [x[0] for x in seq_lens]

    (
        query,
        key_cache,
        value_cache,
        maybe_shuffled_key_cache,
        maybe_shuffled_value_cache,
        sinks,
        output,
        cu_query_lens,
        kv_lens,
        max_query_len,
        max_kv_len,
        scale,
        window_size,
        block_tables,
        maybe_quant_query,
        query_scales,
        q_descale,
        k_descale,
        v_descale,
        output_scale,
    ) = generate_data(
        seq_lens=seq_lens,
        num_blocks=num_blocks,
        block_size=block_size,
        head_size=head_size,
        num_heads=num_heads,
        sliding_window=sliding_window,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        out_dtype=o_dtype,
        shuffled_kv_cache=shuffled_kv_cache,
        use_out_scale=use_out_scale,
        device="cuda",
    )

    unified_attention(
        q=maybe_quant_query,
        k=maybe_shuffled_key_cache,
        v=maybe_shuffled_value_cache,
        out=output,
        cu_seqlens_q=cu_query_lens,
        seqused_k=kv_lens,
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_kv_len,
        softmax_scale=scale,
        causal=True,
        window_size=window_size,
        block_table=block_tables,
        softcap=soft_cap if soft_cap is not None else 0,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        q_scales=query_scales,
        output_scale=output_scale,
        sinks=sinks,
        shuffled_kv_cache=shuffled_kv_cache,
        force_fp8_pv_on_fp4_kv_cache=force_fp8_pv,
    )

    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
        out_dtype=o_dtype,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        output_scale=output_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        sinks=sinks,
    )

    atol, rtol = 1.5e-2, 1e-2
    if q_dtype != torch.bfloat16 or kv_dtype != torch.bfloat16:
        atol, rtol = 1.5e-1, 1.5e-1
    tol_err_ratio = 0.01
    assert (
        checkAllclose(
            output.to(torch.bfloat16),
            ref_output.to(torch.bfloat16),
            atol=atol,
            rtol=rtol,
            tol_err_ratio=tol_err_ratio,
            msg="unified_attn_3d output",
        )
        <= tol_err_ratio
    )


@pytest.mark.parametrize(
    "seq_lens",
    [
        [(512, 512)],
        [
            (1, 15),
            (12, 133),
            (12, 87),
            (1, 133),
            (2, 343),
            (567, 275),
            (34, 345),
            (777, 777),
            (454, 345),
            (1, 134),
        ],
    ],
)
@pytest.mark.parametrize("num_heads", [(8, 8), (8, 1)])
@pytest.mark.parametrize("head_size", [64, 128, 256, 512])
@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("sliding_window", [None, 256])
@pytest.mark.parametrize(
    "soft_cap",
    [None, 50.0],
)
@pytest.mark.parametrize(
    "num_blocks",
    [2048, 32768],
)
@pytest.mark.parametrize(
    "q_dtype, kv_dtype, out_dtype, use_q_descale, use_kv_descale, use_out_scale",
    [
        (torch.bfloat16, torch.bfloat16, torch.bfloat16, False, False, False),
        (torch.bfloat16, e4m3_dtype, torch.bfloat16, False, True, False),
        (e4m3_dtype, e4m3_dtype, torch.bfloat16, True, True, False),
        (torch.float16, torch.float16, torch.float16, False, False, False),
    ],
)
@pytest.mark.parametrize(
    "shuffled_kv_cache",
    [
        True,
        False,
    ],
)
@pytest.mark.parametrize("backend", ["triton", "gluon"])
@torch.inference_mode()
def test_triton_unified_attn(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    sliding_window: int | None,
    block_size: int,
    soft_cap: float | None,
    num_blocks: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    out_dtype: torch.dtype,
    use_q_descale: bool,
    use_kv_descale: bool,
    use_out_scale: bool,
    shuffled_kv_cache: bool,
    backend: str,  # "triton" | "gluon"
) -> None:
    if backend == "gluon" and not _is_gluon_available():
        pytest.skip(f"skip gluon backend, not available on {DEVICE_ARCH}")
    use_gluon_2d = is_2d_gluon_available(
        SimpleNamespace(
            q_dtype=q_dtype,
            kv_cache_dtype=kv_dtype,
            softcap=soft_cap,
            use_qq_bias=False,
            use_alibi_slopes=False,
            head_size=head_size,
            head_size_v=head_size,
            shuffled_kv_cache=shuffled_kv_cache,
            block_size=block_size,
            k_width=16 // kv_dtype.itemsize,
        ),
        backend,
    )
    torch.manual_seed(0)
    # shuffling only supported for gfx1250 gluon kernels
    if shuffled_kv_cache and not use_gluon_2d:
        pytest.skip("skip shuffled_kv_cache, 2d gluon not available")
    query_lens = [x[0] for x in seq_lens]
    kv_lens_list = [x[1] for x in seq_lens]
    (
        query,
        key_cache_orig,
        value_cache_orig,
        key_cache,
        value_cache,
        sinks,
        output,
        cu_query_lens,
        kv_lens,
        max_query_len,
        max_kv_len,
        scale,
        window_size,
        block_tables,
        _maybe_quant_query,
        _query_scales,
        q_descale,
        k_descale,
        v_descale,
        output_scale,
    ) = generate_data(
        seq_lens=seq_lens,
        num_blocks=num_blocks,
        block_size=block_size,
        head_size=head_size,
        num_heads=num_heads,
        sliding_window=sliding_window,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        out_dtype=out_dtype,
        shuffled_kv_cache=shuffled_kv_cache,
        use_q_descale=use_q_descale,
        use_kv_descale=use_kv_descale,
        use_out_scale=use_out_scale,
        device="cuda",
    )

    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=cu_query_lens,
        seqused_k=kv_lens,
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_kv_len,
        softmax_scale=scale,
        causal=True,
        window_size=window_size,
        block_table=block_tables,
        softcap=soft_cap if soft_cap is not None else 0,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        sinks=sinks,
        output_scale=output_scale,
        shuffled_kv_cache=shuffled_kv_cache,
        backend=backend,
    )

    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache_orig,
        value_cache=value_cache_orig,
        query_lens=query_lens,
        kv_lens=kv_lens_list,
        block_tables=block_tables,
        scale=scale,
        out_dtype=out_dtype,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        sinks=sinks,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        output_scale=output_scale,
    )

    atol, rtol = 1.5e-2, 1e-2
    is_fp8 = kv_dtype.itemsize == 1 or q_dtype.itemsize == 1
    if is_fp8:
        atol, rtol = 1.5e-1, 1.5e-1
    output = output.to(torch.float32)
    ref_output = ref_output.to(torch.float32)
    if is_fp8 and use_gluon_2d and (use_kv_descale or use_q_descale):
        # For fp8 allow up to 1% of elements to fall outside tolerance.
        # NOTE: fp8 + q/kv scaling causes around 0.1% mismatch with gluon kernel
        # Might be related to softmax trick to use pk_fma
        mismatch = torch.abs(output - ref_output) > atol + rtol * torch.abs(ref_output)
        mismatch_fraction = mismatch.float().mean().item()
        assert mismatch_fraction < 0.005, (
            f"fp8 mismatch fraction {mismatch_fraction:.4%} exceeds 0.5% "
            f"(max abs diff {torch.max(torch.abs(output - ref_output))})"
        )
    else:
        (
            torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtol),
            f"{torch.max(torch.abs(output - ref_output))}",
        )


@pytest.mark.parametrize(
    "seq_lens",
    [
        [(1, 1328)],
        [(1, 523), (1, 37), (1, 2011)],
        [(256, 256)],
        [(1, 137), (5, 1024), (1, 19)],
    ],
)
@pytest.mark.parametrize("num_heads", [(64, 8), (8, 1)])
@pytest.mark.parametrize(
    "head_size, v_head_size",
    [
        # MiMo decode: qk head wider than the value head
        (192, 128),
        # symmetric, must stay identical to the single-mask path
        (128, 128),
        # value head wider than qk, the reverse ordering
        (128, 192),
    ],
)
@pytest.mark.parametrize("block_size", [16, 64])
# fp8 prefill takes the SPLIT_UNMASKED_LOOP path on gfx950
@pytest.mark.parametrize(
    "q_dtype, kv_dtype",
    [(torch.bfloat16, torch.bfloat16), (e4m3_dtype, e4m3_dtype)],
)
@pytest.mark.parametrize("backend", ["triton", "gluon"])
@torch.inference_mode()
def test_triton_unified_attn_asym_head(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    v_head_size: int,
    block_size: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    backend: str,
) -> None:
    if backend == "gluon" and not _is_gluon_available():
        pytest.skip(f"skip gluon backend, not available on {DEVICE_ARCH}")
    torch.manual_seed(0)
    query_lens = [x[0] for x in seq_lens]
    kv_lens_list = [x[1] for x in seq_lens]

    (
        query,
        key_cache_orig,
        value_cache_orig,
        key_cache,
        value_cache,
        sinks,
        output,
        cu_query_lens,
        kv_lens,
        max_query_len,
        max_kv_len,
        scale,
        window_size,
        block_tables,
        _maybe_quant_query,
        _query_scales,
        q_descale,
        k_descale,
        v_descale,
        output_scale,
    ) = generate_data(
        seq_lens=seq_lens,
        block_size=block_size,
        head_size=head_size,
        v_head_size=v_head_size,
        num_heads=num_heads,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        device="cuda",
    )

    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=cu_query_lens,
        seqused_k=kv_lens,
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_kv_len,
        softmax_scale=scale,
        causal=True,
        window_size=window_size,
        block_table=block_tables,
        softcap=0,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        sinks=sinks,
        output_scale=output_scale,
        backend=backend,
    )

    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache_orig,
        value_cache=value_cache_orig,
        query_lens=query_lens,
        kv_lens=kv_lens_list,
        block_tables=block_tables,
        scale=scale,
        out_dtype=torch.bfloat16,
        sinks=sinks,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
    )

    atol, rtol = 1.5e-2, 1e-2
    if q_dtype != torch.bfloat16 or kv_dtype != torch.bfloat16:
        atol, rtol = 1.5e-1, 1.5e-1
    tol_err_ratio = 0.01
    assert (
        checkAllclose(
            output.to(torch.bfloat16),
            ref_output.to(torch.bfloat16),
            atol=atol,
            rtol=rtol,
            tol_err_ratio=tol_err_ratio,
            msg=f"unified_attn asym head qk={head_size} v={v_head_size}",
        )
        <= tol_err_ratio
    )


@pytest.mark.parametrize("case", ["shuffled_kv_cache", "out_qk_width"])
@torch.inference_mode()
def test_triton_unified_attn_asym_head_guards(case: str) -> None:
    head_size, v_head_size = 192, 128
    (
        query,
        _key_cache_orig,
        _value_cache_orig,
        key_cache,
        value_cache,
        sinks,
        output,
        cu_query_lens,
        kv_lens,
        max_query_len,
        max_kv_len,
        scale,
        window_size,
        block_tables,
        _maybe_quant_query,
        _query_scales,
        _q_descale,
        _k_descale,
        _v_descale,
        _output_scale,
    ) = generate_data(
        seq_lens=[(1, 523)],
        num_blocks=64,
        block_size=64,
        head_size=head_size,
        v_head_size=v_head_size,
        num_heads=(8, 1),
        device="cuda",
    )
    shuffled = case == "shuffled_kv_cache"
    if shuffled:
        # shuffle_kv_cache wants matching heads, so shuffle k and v on their own
        key_cache = shuffle_kv_cache(key_cache, key_cache)[0]
        value_cache = shuffle_kv_cache(value_cache, value_cache)[1]
    else:
        # the old convention: out sized by the qk head
        output = output.new_empty((*output.shape[:-1], head_size))

    with pytest.raises(AssertionError, match="value head size"):
        unified_attention(
            q=query,
            k=key_cache,
            v=value_cache,
            out=output,
            cu_seqlens_q=cu_query_lens,
            seqused_k=kv_lens,
            max_seqlen_q=max_query_len,
            max_seqlen_k=max_kv_len,
            softmax_scale=scale,
            causal=True,
            window_size=window_size,
            block_table=block_tables,
            softcap=0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            sinks=sinks,
            shuffled_kv_cache=shuffled,
            backend="triton",
        )


@pytest.mark.parametrize("backend", ["triton", "gluon"])
@torch.inference_mode()
def test_triton_unified_attn_packed_kv_over_2gib(backend: str) -> None:
    # vLLM passes k and v as strided views of one cache that packs k and v in
    # the last dim. Each view has fewer than 2 GiB of elements, but the view
    # spans more than 2 GiB, so blocks at the end need 64-bit offsets.
    if backend == "gluon" and not _is_gluon_available():
        pytest.skip(f"skip gluon backend, not available on {DEVICE_ARCH}")
    torch.manual_seed(0)
    num_blocks, block_size, num_kv_heads, head_size = 40000, 16, 8, 128
    num_query_heads = 64
    dtype = torch.bfloat16
    kv_cache = torch.empty(
        num_blocks, num_kv_heads, block_size, 2 * head_size, dtype=dtype, device="cuda"
    )
    kv_cache.uniform_(-1, 1)
    key_cache, value_cache = kv_cache.transpose(1, 2).split(head_size, dim=-1)
    assert key_cache.nelement() * key_cache.element_size() < 2**31
    assert key_cache[-1].data_ptr() - kv_cache.data_ptr() >= 2**31

    seq_lens = [(1, 1328), (4, 2011), (1, 37), (16, 523)]
    query_lens = [x[0] for x in seq_lens]
    kv_lens_list = [x[1] for x in seq_lens]
    max_blocks = max((kv + block_size - 1) // block_size for kv in kv_lens_list)
    # The blocks past 2 GiB, at the end of the cache.
    block_tables = torch.arange(
        num_blocks - len(seq_lens) * max_blocks,
        num_blocks,
        dtype=torch.int32,
        device="cuda",
    ).view(len(seq_lens), max_blocks)

    query = torch.randn(
        sum(query_lens), num_query_heads, head_size, dtype=dtype, device="cuda"
    )
    output = torch.empty_like(query)
    cu_query_lens = torch.tensor(
        [0] + query_lens, dtype=torch.int32, device="cuda"
    ).cumsum(dim=0, dtype=torch.int32)
    kv_lens = torch.tensor(kv_lens_list, dtype=torch.int32, device="cuda")
    scale = head_size**-0.5
    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=cu_query_lens,
        seqused_k=kv_lens,
        max_seqlen_q=max(query_lens),
        max_seqlen_k=max(kv_lens_list),
        softmax_scale=scale,
        causal=True,
        window_size=(-1, -1),
        block_table=block_tables,
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        backend=backend,
    )

    # Give the reference only the blocks in use.
    used = block_tables.flatten().long()
    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache[used].contiguous(),
        value_cache=value_cache[used].contiguous(),
        query_lens=query_lens,
        kv_lens=kv_lens_list,
        block_tables=torch.arange(used.numel(), device=block_tables.device).view(
            block_tables.shape
        ),
        scale=scale,
        out_dtype=dtype,
    )
    torch.testing.assert_close(output, ref_output, atol=1.5e-2, rtol=1e-2)


def _spec_verify_seq_lens(batch: int, max_query_len: int, seed: int):
    """Verify-step batch: mixed query lengths up to 1 + num_spec, mixed contexts."""
    rng = random.Random(seed)
    return [
        (rng.randint(1, max_query_len), rng.randint(max_query_len + 1, 3000))
        for _ in range(batch)
    ]


@pytest.mark.parametrize(
    "path, sliding_window", [("3d", None), ("2d", None), ("2d", 256), ("auto", None)]
)
@pytest.mark.parametrize("batch, seed", [(7, 0), (31, 1), (61, 2), (128, 3)])
@pytest.mark.parametrize("max_query_len", [4, 8])
@pytest.mark.parametrize("num_heads", [(16, 2), (16, 4), (16, 8), (16, 16)])
@pytest.mark.parametrize("head_size", [128, 256])
@torch.inference_mode()
def test_unified_attn_spec_verify_gfx1250(
    path: str,
    sliding_window: int | None,
    batch: int,
    seed: int,
    max_query_len: int,
    num_heads: tuple[int, int],
    head_size: int,
    monkeypatch,
) -> None:
    """Short multi-token queries (speculative-decode verify) on gfx1250: the 3D
    split-KV kernel, where query rows of one block have different causal horizons
    so a split segment can be partly or wholly past a row's horizon, and the 2D
    kernel with a BLOCK_M sized to the query rows."""
    if DEVICE_ARCH != "gfx1250":
        pytest.skip("gfx1250 Gluon kernels")
    if path != "auto":
        monkeypatch.setattr(
            sys.modules[unified_attention.__module__],
            "use_2d_kernel",
            lambda params, backend="triton": path == "2d",
        )
    torch.manual_seed(seed)
    seq_lens = _spec_verify_seq_lens(batch, max_query_len, seed)
    block_size = 16
    (
        query,
        key_cache,
        value_cache,
        shuffled_key_cache,
        shuffled_value_cache,
        _sinks,
        output,
        cu_query_lens,
        kv_lens,
        max_seqlen_q,
        max_kv_len,
        scale,
        window_size,
        block_tables,
        *_,
    ) = generate_data(
        seq_lens=seq_lens,
        num_blocks=batch * (3000 // block_size + 1) + 64,
        block_size=block_size,
        head_size=head_size,
        num_heads=num_heads,
        sliding_window=sliding_window,
        shuffled_kv_cache=True,
        device="cuda",
    )
    unified_attention(
        q=query,
        k=shuffled_key_cache,
        v=shuffled_value_cache,
        out=output,
        cu_seqlens_q=cu_query_lens,
        seqused_k=kv_lens,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_kv_len,
        softmax_scale=scale,
        causal=True,
        window_size=window_size,
        block_table=block_tables,
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        sinks=None,
        shuffled_kv_cache=True,
    )
    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=[q for q, _ in seq_lens],
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
        out_dtype=torch.bfloat16,
        sliding_window=sliding_window,
        soft_cap=None,
        sinks=None,
    )
    assert not output.isnan().any()
    torch.testing.assert_close(output, ref_output, atol=1.5e-2, rtol=1e-2)


@pytest.mark.parametrize("num_seqs", [1, 8, 112, 160, 1025])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("num_kv_heads", [1, 2, 8])
@pytest.mark.parametrize("tile_size", [16, 64, 128])
def test_gfx12_token_split_tiles_fused(num_seqs, dtype, num_kv_heads, tile_size):
    """AITER_GFX12_TOKEN_SPLIT_FUSED: the one-program token split gives bitwise the
    nine torch ops' segm_tiles, eagerly and on CUDA-graph replay with live lengths."""
    from aiter.ops.triton.attention import unified_attention as ua

    gen = torch.Generator().manual_seed(num_seqs * 31 + tile_size)
    for hi in (1, 4096, 190_000, 2_000_000):
        lens = torch.randint(0, hi + 1, (num_seqs,), generator=gen).to(dtype)
        lens[torch.rand(num_seqs, generator=gen) < 0.2] = 0
        lens = lens.cuda()
        ref = ua._gfx12_token_split_tiles_torch(lens, num_kv_heads, tile_size)
        out = ua._gfx12_token_split_tiles_fused(lens, num_kv_heads, tile_size)
        assert out.dtype == ref.dtype == torch.int32 and out.shape == ref.shape == (1,)
        assert torch.equal(out, ref), (hi, out.item(), ref.item())
        # a strided view (every other entry of a wider buffer)
        wide = torch.repeat_interleave(lens, 2)
        wide[1::2] = 7_777_777
        out = ua._gfx12_token_split_tiles_fused(wide[::2], num_kv_heads, tile_size)
        assert torch.equal(out, ref), (hi, out.item(), ref.item())

    live = torch.zeros(num_seqs, dtype=dtype, device="cuda")
    ua._gfx12_token_split_tiles_fused(live, num_kv_heads, tile_size)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = ua._gfx12_token_split_tiles_fused(live, num_kv_heads, tile_size)
    for _ in range(8):
        lens = torch.randint(0, 262_144, (num_seqs,), generator=gen).to(dtype)
        live.copy_(lens.cuda())
        graph.replay()
        ref = ua._gfx12_token_split_tiles_torch(live, num_kv_heads, tile_size)
        assert torch.equal(captured, ref), (captured.item(), ref.item())


@pytest.mark.parametrize("path", ["2d", "3d", "auto"])
@pytest.mark.parametrize("block_size", [64, 128])
@pytest.mark.parametrize("head_size", [128, 256])
@pytest.mark.parametrize("num_heads", [(4, 1), (16, 2)])
@pytest.mark.parametrize(
    "seq_lens",
    [
        [(1, 1328), (1, 523), (1, 37), (1, 2011), (1, 8192)],  # decode
        [(4, 3000)] * 8,  # spec-decode verify
        [(512, 512), (1024, 2048), (37, 1500)],  # prefill, with a cached prefix
    ],
)
@torch.inference_mode()
def test_triton_unified_attn_k4v8(
    path: str,
    block_size: int,
    head_size: int,
    num_heads: tuple[int, int],
    seq_lens: list[tuple[int, int]],
    monkeypatch,
) -> None:
    """A8K4V8 on gfx1250: fp8 Q, NVFP4 K (e2m1 values, one e4m3 scale per 16, shuffled; scales preshuffled per
    min(128, page) rows) and fp8 V (shuffled), through the 2D and 3D kernels. The reference reads the dequantized
    K and the fp8 V with its descale; P is fp8 in the PV WMMA, as for A8W8, so the bound is on the relative L2."""
    if DEVICE_ARCH != "gfx1250":
        pytest.skip("A8K4V8 runs on the gfx1250 Gluon kernels")
    from op_tests.op_benchmarks.triton import bench_unified_attention as bench

    if path != "auto":
        monkeypatch.setattr(
            sys.modules[unified_attention.__module__],
            "use_2d_kernel",
            lambda params, backend="triton": path == "2d",
        )
    torch.manual_seed(0)
    num_blocks = len(seq_lens) * max((k + block_size - 1) // block_size for _, k in seq_lens) + 16
    inp = bench.make_inputs(
        seq_lens=seq_lens,
        num_heads=num_heads,
        head_size_qk=head_size,
        head_size_v=head_size,
        block_size=block_size,
        num_blocks=num_blocks,
        fp8_q=True,
        fp8_kv=True,
        fp8_output=False,
        out_scale_value=1.0,
        nvfp4_kv=True,
        nvfp4_v=False,
    )
    value_cache = shuffle_kv_cache(inp["k_fp8"], inp["v_fp8"])[1]
    output = torch.full_like(inp["output"], float("nan"))
    unified_attention(
        q=inp["q_fp8"],
        k=inp["k_nvfp4"],
        v=value_cache,
        out=output,
        cu_seqlens_q=inp["cu_query_lens"],
        seqused_k=inp["kv_lens"],
        max_seqlen_q=inp["max_query_len"],
        max_seqlen_k=inp["max_kv_len"],
        softmax_scale=inp["scale"],
        causal=True,
        window_size=(-1, -1),
        block_table=inp["block_tables"],
        softcap=0,
        q_descale=inp["q_descale"],
        k_descale=inp["k_descale"],
        v_descale=inp["v_descale"],
        shuffled_kv_cache=True,
        backend="gluon",
    )
    ref = ref_paged_attn(
        query=inp["query_ref"],
        key_cache=inp["key_ref"],
        value_cache=inp["value_ref"],
        query_lens=inp["query_lens"],
        kv_lens=inp["kv_lens"],
        block_tables=inp["block_tables"],
        scale=inp["scale"],
        sliding_window=None,
        soft_cap=None,
        q_descale=None,
        k_descale=inp["k_descale"],
        v_descale=inp["v_descale"],
        output_scale=None,
        out_dtype=torch.bfloat16,
    ).float()
    out = output.float()
    assert not out.isnan().any()
    rel = ((out - ref).norm() / ref.norm()).item()
    assert rel < 0.04, f"relative L2 error {rel:.4f}"
    assert (out - ref).abs().max().item() < 0.15


@pytest.mark.parametrize("loop_variant", [1, 2])
@pytest.mark.parametrize("tile_size, block_m", [(128, 128), (256, 64)])
@pytest.mark.parametrize("block_size", [64, 128])
@pytest.mark.parametrize("num_heads", [(4, 1), (16, 2)])
@pytest.mark.parametrize(
    "seq_lens",
    [
        [(512, 512), (1024, 2048), (37, 1500)],  # prefill on cached prefixes
        [(2000, 9000), (129, 129), (700, 4097)],  # ragged tails, page-crossing lengths
    ],
)
@torch.inference_mode()
def test_triton_unified_attn_k4v8_loop_variant(
    loop_variant: int,
    tile_size: int,
    block_m: int,
    block_size: int,
    num_heads: tuple[int, int],
    seq_lens: list[tuple[int, int]],
    monkeypatch,
) -> None:
    """A8K4V8 prefill through the 2D kernel with the loop variant forced (1: reordered; 2: tensor-subtile split
    with the scaled QK WMMA on each key half), tiles of one or several pages, causal masks."""
    if DEVICE_ARCH != "gfx1250":
        pytest.skip("A8K4V8 runs on the gfx1250 Gluon kernels")
    from op_tests.op_benchmarks.triton import bench_unified_attention as bench

    mod = sys.modules[unified_attention.__module__]
    monkeypatch.setattr(mod, "use_2d_kernel", lambda params, backend="triton": True)
    orig = mod.get_unified_attention_config

    def forced(op, params, backend="triton", arch=None):
        cfg = orig(op, params, backend=backend, arch=arch)
        if op == "attn_2d":
            cfg.update(
                LOOP_VARIANT=loop_variant,
                TILE_SIZE=max(tile_size, block_size),
                BLOCK_M=block_m,
                NUM_BUFFERS=2,
                num_warps=4,
            )
        return cfg

    monkeypatch.setattr(mod, "get_unified_attention_config", forced)
    torch.manual_seed(0)
    num_blocks = len(seq_lens) * max((k + block_size - 1) // block_size for _, k in seq_lens) + 16
    inp = bench.make_inputs(
        seq_lens=seq_lens,
        num_heads=num_heads,
        head_size_qk=256,
        head_size_v=256,
        block_size=block_size,
        num_blocks=num_blocks,
        fp8_q=True,
        fp8_kv=True,
        fp8_output=False,
        out_scale_value=1.0,
        nvfp4_kv=True,
        nvfp4_v=False,
    )
    value_cache = shuffle_kv_cache(inp["k_fp8"], inp["v_fp8"])[1]
    output = torch.full_like(inp["output"], float("nan"))
    unified_attention(
        q=inp["q_fp8"],
        k=inp["k_nvfp4"],
        v=value_cache,
        out=output,
        cu_seqlens_q=inp["cu_query_lens"],
        seqused_k=inp["kv_lens"],
        max_seqlen_q=inp["max_query_len"],
        max_seqlen_k=inp["max_kv_len"],
        softmax_scale=inp["scale"],
        causal=True,
        window_size=(-1, -1),
        block_table=inp["block_tables"],
        softcap=0,
        q_descale=inp["q_descale"],
        k_descale=inp["k_descale"],
        v_descale=inp["v_descale"],
        shuffled_kv_cache=True,
        backend="gluon",
    )
    ref = ref_paged_attn(
        query=inp["query_ref"],
        key_cache=inp["key_ref"],
        value_cache=inp["value_ref"],
        query_lens=inp["query_lens"],
        kv_lens=inp["kv_lens"],
        block_tables=inp["block_tables"],
        scale=inp["scale"],
        sliding_window=None,
        soft_cap=None,
        q_descale=None,
        k_descale=inp["k_descale"],
        v_descale=inp["v_descale"],
        output_scale=None,
        out_dtype=torch.bfloat16,
    ).float()
    out = output.float()
    assert not out.isnan().any()
    rel = ((out - ref).norm() / ref.norm()).item()
    assert rel < 0.04, f"relative L2 error {rel:.4f}"
    assert (out - ref).abs().max().item() < 0.15


@triton.jit
def _sigmoid_mul_ref_kernel(x_ptr, g_ptr, out_ptr, stride_g, WIDTH: tl.constexpr):
    """x * sigmoid(gate) rounded as the unfused Qwen3.5 output gate (ATOM's
    sigmoid_mul): the sigmoid to the gate dtype, then the product to bf16."""
    row = tl.program_id(0)
    cols = tl.arange(0, WIDTH)
    x = tl.load(x_ptr + row * WIDTH + cols).to(tl.float32)
    g = tl.load(g_ptr + row * stride_g + cols)
    g = tl.sigmoid(g.to(tl.float32)).to(g.dtype).to(tl.float32)
    tl.store(out_ptr + row * WIDTH + cols, (x * g).to(tl.bfloat16))


@pytest.mark.parametrize("path", ["2d", "3d", "auto"])
@pytest.mark.parametrize("token_split", [False, True])
@pytest.mark.parametrize("select", [False, True])
@pytest.mark.parametrize(
    "seq_lens",
    [
        [(1, 1328), (1, 523), (1, 37), (1, 2011), (1, 8192)] * 3,  # decode
        [(5, 3000), (5, 129), (5, 7000)] * 5,  # MTP-4 verify rows
    ],
)
@torch.inference_mode()
def test_unified_attn_output_gate_rows_k4v8(
    path: str,
    token_split: bool,
    select: bool,
    seq_lens: list[tuple[int, int]],
    monkeypatch,
) -> None:
    """The output epilogue (Qwen3.5: out * sigmoid(gate), and only some rows) is
    bitwise the unfused attention followed by the sigmoid-mul and the row gather,
    on every path the attention can end on (2D, 3D + reduce_segments, 3D with one
    segment)."""
    if DEVICE_ARCH != "gfx1250":
        pytest.skip("A8K4V8 runs on the gfx1250 Gluon kernels")
    from op_tests.op_benchmarks.triton import bench_unified_attention as bench

    module = sys.modules[unified_attention.__module__]
    if path != "auto":
        monkeypatch.setattr(
            module,
            "use_2d_kernel",
            lambda params, backend="triton": path == "2d",
        )
    monkeypatch.setattr(module, "_GFX12_TOKEN_SPLIT", token_split)
    torch.manual_seed(0)
    block_size, head_size, num_heads = 128, 256, (4, 1)
    num_blocks = (
        len(seq_lens) * max((k + block_size - 1) // block_size for _, k in seq_lens)
        + 16
    )
    inp = bench.make_inputs(
        seq_lens=seq_lens,
        num_heads=num_heads,
        head_size_qk=head_size,
        head_size_v=head_size,
        block_size=block_size,
        num_blocks=num_blocks,
        fp8_q=True,
        fp8_kv=True,
        fp8_output=False,
        out_scale_value=1.0,
        nvfp4_kv=True,
        nvfp4_v=False,
    )
    value_cache = shuffle_kv_cache(inp["k_fp8"], inp["v_fp8"])[1]
    tokens = inp["q_fp8"].shape[0]
    width = num_heads[0] * head_size
    # The gate is a column slice of the QKV-gate projection's output.
    qkvg = 3 * torch.randn(tokens, 2 * width + 512, dtype=torch.bfloat16, device="cuda")
    gate = qkvg[:, :width]
    rows = None
    if select:
        # One row a sequence (its last), as the MTP drafter keeps.
        rows = (inp["cu_query_lens"][1:] - 1).to(torch.int64)

    def run(out, **kw):
        return unified_attention(
            q=inp["q_fp8"],
            k=inp["k_nvfp4"],
            v=value_cache,
            out=out,
            cu_seqlens_q=inp["cu_query_lens"],
            seqused_k=inp["kv_lens"],
            max_seqlen_q=inp["max_query_len"],
            max_seqlen_k=inp["max_kv_len"],
            softmax_scale=inp["scale"],
            causal=True,
            window_size=(-1, -1),
            block_table=inp["block_tables"],
            softcap=0,
            q_descale=inp["q_descale"],
            k_descale=inp["k_descale"],
            v_descale=inp["v_descale"],
            shuffled_kv_cache=True,
            backend="gluon",
            **kw,
        )

    plain = run(
        torch.empty(
            tokens, num_heads[0], head_size, dtype=torch.bfloat16, device="cuda"
        )
    )
    ref = torch.empty(tokens, width, dtype=torch.bfloat16, device="cuda")
    _sigmoid_mul_ref_kernel[(tokens,)](
        plain.reshape(tokens, width),
        gate,
        ref,
        gate.stride(0),
        WIDTH=width,
        enable_fp_fusion=False,
    )
    if rows is not None:
        ref = ref[rows]
    out = torch.full(
        (ref.shape[0], num_heads[0], head_size),
        float("nan"),
        dtype=torch.bfloat16,
        device="cuda",
    )
    fused = run(out, output_gate=gate, output_rows=rows)
    assert fused.data_ptr() == out.data_ptr()
    assert torch.equal(out.reshape(ref.shape), ref)

@pytest.mark.parametrize("path", ["2d", "3d", "auto"])
@pytest.mark.parametrize("split_reduce", [False, True])
@pytest.mark.parametrize("num_heads", [(16, 2), (4, 1)])
@pytest.mark.parametrize(
    "seq_lens",
    [
        [(4, 1328), (4, 523), (4, 37), (4, 20011), (4, 8192)] * 3,  # MTP-3 verify
        [(1, 1328), (1, 523), (1, 9000)] * 4,  # decode
        [(478, 478), (600, 3600), (1500, 1500)],  # prefill, with and without a prefix
    ],
)
@torch.inference_mode()
def test_unified_attn_output_gate_in_kernel_k4v8(
    path: str,
    split_reduce: bool,
    num_heads: tuple[int, int],
    seq_lens: list[tuple[int, int]],
    monkeypatch,
) -> None:
    """The output gate applied inside the kernels -- the gfx1250 2D kernel's epilogue
    (forced here at any context) and the 3D reduce (Triton reduce_segments, or
    reduce_segments_split_gluon with split_reduce) -- is bitwise the same attention
    followed by the unfused sigmoid-mul."""
    if DEVICE_ARCH != "gfx1250":
        pytest.skip("A8K4V8 runs on the gfx1250 Gluon kernels")
    from op_tests.op_benchmarks.triton import bench_unified_attention as bench

    module = sys.modules[unified_attention.__module__]
    if path != "auto":
        monkeypatch.setattr(
            module, "use_2d_kernel", lambda params, backend="triton": path == "2d"
        )
    monkeypatch.setattr(module, "_GFX12_TOKEN_SPLIT", True)
    monkeypatch.setattr(module, "_UA2D_FUSED_EPILOGUE_MIN_KV", 0)
    torch.manual_seed(0)
    block_size, head_size = 128, 256
    num_blocks = (
        len(seq_lens) * max((k + block_size - 1) // block_size for _, k in seq_lens)
        + 16
    )
    inp = bench.make_inputs(
        seq_lens=seq_lens,
        num_heads=num_heads,
        head_size_qk=head_size,
        head_size_v=head_size,
        block_size=block_size,
        num_blocks=num_blocks,
        fp8_q=True,
        fp8_kv=True,
        fp8_output=False,
        out_scale_value=1.0,
        nvfp4_kv=True,
        nvfp4_ref=False,
        nvfp4_v=False,
    )
    value_cache = shuffle_kv_cache(inp["k_fp8"], inp["v_fp8"])[1]
    tokens = inp["q_fp8"].shape[0]
    width = num_heads[0] * head_size
    qkvg = 3 * torch.randn(tokens, 2 * width + 1024, dtype=torch.bfloat16, device="cuda")
    gate = qkvg[:, :width]
    equal_q = len({q for q, _ in seq_lens}) == 1

    def run(out, **kw):
        return unified_attention(
            q=inp["q_fp8"],
            k=inp["k_nvfp4"],
            v=value_cache,
            out=out,
            cu_seqlens_q=inp["cu_query_lens"],
            seqused_k=inp["kv_lens"],
            max_seqlen_q=inp["max_query_len"],
            max_seqlen_k=inp["max_kv_len"],
            softmax_scale=inp["scale"],
            causal=True,
            window_size=(-1, -1),
            block_table=inp["block_tables"],
            softcap=0,
            q_descale=inp["q_descale"],
            k_descale=inp["k_descale"],
            v_descale=inp["v_descale"],
            shuffled_kv_cache=True,
            equal_seqlen_q=equal_q,
            split_reduce=split_reduce,
            backend="gluon",
            **kw,
        )

    plain = run(
        torch.empty(tokens, num_heads[0], head_size, dtype=torch.bfloat16, device="cuda")
    )
    ref = torch.empty(tokens, width, dtype=torch.bfloat16, device="cuda")
    _sigmoid_mul_ref_kernel[(tokens,)](
        plain.reshape(tokens, width),
        gate,
        ref,
        gate.stride(0),
        WIDTH=width,
        enable_fp_fusion=False,
    )
    out = torch.full(
        (tokens, num_heads[0], head_size), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    run(out, output_gate=gate)
    assert torch.equal(out.reshape(ref.shape), ref)


@pytest.mark.parametrize("batch, seed", [(1, 0), (13, 1), (64, 2)])
@pytest.mark.parametrize("block_size", [64, 128])
@torch.inference_mode()
def test_gfx12_token_split_tiles_precomputed(batch, seed, block_size, monkeypatch):
    """gfx12_token_split_tiles: a caller's tiles per segment at this launch's tile
    size and KV heads replace the split's own (bitwise the same output, nothing
    computed); at another tile size the split computes its own."""
    if DEVICE_ARCH != "gfx1250":
        pytest.skip("gfx1250 Gluon kernels")
    ua = sys.modules[unified_attention.__module__]
    monkeypatch.setattr(ua, "_GFX12_TOKEN_SPLIT", True)
    monkeypatch.setattr(ua, "use_2d_kernel", lambda params, backend="triton": False)
    torch.manual_seed(seed)
    seq_lens = [(1, int(n)) for n in torch.randint(1, 20000, (batch,))]
    (
        query,
        _key_cache,
        _value_cache,
        key_cache,
        value_cache,
        _sinks,
        output,
        cu_query_lens,
        kv_lens,
        max_seqlen_q,
        max_kv_len,
        scale,
        window_size,
        block_tables,
        *_,
    ) = generate_data(
        seq_lens=seq_lens,
        num_blocks=batch * (20000 // block_size + 1) + 8,
        block_size=block_size,
        head_size=256,
        num_heads=(4, 1),
        sliding_window=None,
        shuffled_kv_cache=True,
        device="cuda",
    )

    def run(**kwargs):
        out = torch.empty_like(output)
        unified_attention(
            q=query,
            k=key_cache,
            v=value_cache,
            out=out,
            cu_seqlens_q=cu_query_lens,
            seqused_k=kv_lens,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_kv_len,
            softmax_scale=scale,
            causal=True,
            window_size=window_size,
            block_table=block_tables,
            softcap=0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            sinks=None,
            shuffled_kv_cache=True,
            **kwargs,
        )
        return out

    ref = run()
    tiles = ua._gfx12_token_split_tiles_torch(kv_lens, 1, block_size)
    wrong_tile = (tiles, block_size * 2, 1)
    assert torch.equal(run(gfx12_token_split_tiles=wrong_tile), ref)

    def computed(*args):
        raise AssertionError("the split computed its own tiles")

    monkeypatch.setattr(ua, "_gfx12_token_split_tiles_torch", computed)
    monkeypatch.setattr(ua, "_gfx12_token_split_tiles_fused", computed)
    out = run(gfx12_token_split_tiles=(tiles, block_size, 1))
    assert torch.equal(out, ref)


@pytest.mark.parametrize("gate, select", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize(
    "seq_lens",
    [
        # MTP-3 verify rows, the token split's 128-segment grid, 2-40 live a sequence
        [(4, 41000), (4, 9000), (4, 23456), (4, 130), (4, 65000), (4, 2049)] * 2,
        # drafter decode, one row a sequence
        [(1, 41000), (1, 9001), (1, 23456), (1, 3), (1, 65000), (1, 2049)] * 2,
    ],
)
@torch.inference_mode()
def test_unified_attn_split_reduce_k4v8(
    seq_lens, gate: bool, select: bool, monkeypatch
):
    """reduce_segments_split_gluon (split_reduce=True) against the Triton
    reduce_segments it replaces, on the 3D kernel's own partials under the gfx1250
    token split (AITER_GFX12_TOKEN_SPLIT; MIN_TILES 16 / MAX_TILES 128 as Qwen3.5
    runs it). Another fp32 summation order, so not bitwise: the bf16 outputs match
    to within 2 ulps of the output (1e-6 of the values that differ), and the gate /
    row-selection epilogue is bitwise the Triton reduce's epilogue applied to the
    new reduce."""
    if DEVICE_ARCH != "gfx1250":
        pytest.skip("A8K4V8 runs on the gfx1250 Gluon kernels")
    from op_tests.op_benchmarks.triton import bench_unified_attention as bench

    module = sys.modules[unified_attention.__module__]
    monkeypatch.setattr(module, "_GFX12_TOKEN_SPLIT", True)
    monkeypatch.setattr(module, "_GFX12_TOKEN_SPLIT_MIN_TILES", 16)
    monkeypatch.setattr(module, "_GFX12_TOKEN_SPLIT_MAX_TILES", 128)
    monkeypatch.setattr(module, "use_2d_kernel", lambda params, backend="triton": False)
    torch.manual_seed(0)
    block_size, head_size, num_heads = 128, 256, (16, 2)
    num_blocks = sum((k + block_size - 1) // block_size for _, k in seq_lens) + 16
    inp = bench.make_inputs(
        seq_lens=seq_lens,
        num_heads=num_heads,
        head_size_qk=head_size,
        head_size_v=head_size,
        block_size=block_size,
        num_blocks=num_blocks,
        fp8_q=True,
        fp8_kv=True,
        fp8_output=False,
        out_scale_value=1.0,
        nvfp4_kv=True,
        nvfp4_v=False,
    )
    value_cache = shuffle_kv_cache(inp["k_fp8"], inp["v_fp8"])[1]
    tokens = inp["q_fp8"].shape[0]
    width = num_heads[0] * head_size
    kw = {}
    rows_out = tokens
    if gate:
        qkvg = 3 * torch.randn(
            tokens, 2 * width + 512, dtype=torch.bfloat16, device="cuda"
        )
        kw["output_gate"] = qkvg[:, :width]
    if select:
        kw["output_rows"] = (inp["cu_query_lens"][1:] - 1).to(torch.int64)
        rows_out = len(seq_lens)

    def run(split_reduce):
        out = torch.full(
            (rows_out, num_heads[0], head_size),
            float("nan"),
            dtype=torch.bfloat16,
            device="cuda",
        )
        unified_attention(
            q=inp["q_fp8"],
            k=inp["k_nvfp4"],
            v=value_cache,
            out=out,
            cu_seqlens_q=inp["cu_query_lens"],
            seqused_k=inp["kv_lens"],
            max_seqlen_q=inp["max_query_len"],
            max_seqlen_k=inp["max_kv_len"],
            softmax_scale=inp["scale"],
            causal=True,
            window_size=(-1, -1),
            block_table=inp["block_tables"],
            softcap=0,
            q_descale=inp["q_descale"],
            k_descale=inp["k_descale"],
            v_descale=inp["v_descale"],
            shuffled_kv_cache=True,
            equal_seqlen_q=True,
            backend="gluon",
            split_reduce=split_reduce,
            **kw,
        )
        return out

    calls = []
    kernel = module._reduce_segments_split_kernel_gfx1250

    class _Spy:
        def __getitem__(self, grid):
            calls.append(grid)
            return kernel[grid]

    monkeypatch.setattr(module, "_reduce_segments_split_kernel_gfx1250", _Spy())
    old = run(False)
    assert not calls
    new = run(True)
    assert calls, "split_reduce=True did not take reduce_segments_split_gluon"
    assert not new.isnan().any()
    a, b = old.float(), new.float()
    differ = a != b
    # a different fp32 summation order flips the bf16 rounding of a few outputs
    assert differ.float().mean().item() < 1e-3
    assert torch.allclose(a, b, rtol=2 * 2**-8, atol=1e-5)
    print(
        f"split reduce vs Triton reduce: {int(differ.sum())}/{differ.numel()} outputs"
        f" differ, max |diff| {(a - b).abs().max().item():.3g}"
    )


@pytest.mark.parametrize("gate, select", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize(
    "seq_lens",
    [
        # MTP-3 verify rows at the agentic contexts: 1-37 live segments of the token
        # split's 128 (one pass), and 69 / 128 live (two and four passes)
        [(4, 35000), (4, 9000), (4, 74000), (4, 130), (4, 56000), (4, 2049)],
        [(4, 140000), (4, 262000), (4, 65536), (4, 65537)],
        # drafter decode, one row a sequence, and a zero-length pad sequence
        [(1, 41000), (1, 9001), (1, 23456), (1, 3), (1, 65000), (1, 2048), (1, 0)],
    ],
)
@pytest.mark.parametrize(
    "config", [None, (64, 0, 2), (64, 64, 1), (32, 16, 4), "auto512", "auto2048"]
)
@torch.inference_mode()
def test_unified_attn_split_reduce_oneshot_k4v8(
    seq_lens, config, gate: bool, select: bool, monkeypatch
):
    """reduce_segments_split_oneshot_gluon (split_reduce_oneshot=True) is bitwise
    reduce_segments_split_gluon (the same statistics reduction, the same merge steps in
    the same order), on the 3D kernel's own partials under the gfx1250 token split, with
    and without the gate / row-selection epilogue, speculative or not, over one or
    several LDS passes; "auto<programs>": AITER_GFX12_SPLIT_REDUCE_ONESHOT_AUTO's
    (CHUNK, SPEC, warps) from the launch shape, with that token split size."""
    if DEVICE_ARCH != "gfx1250":
        pytest.skip("A8K4V8 runs on the gfx1250 Gluon kernels")
    from op_tests.op_benchmarks.triton import bench_unified_attention as bench

    module = sys.modules[unified_attention.__module__]
    monkeypatch.setattr(module, "_GFX12_TOKEN_SPLIT", True)
    monkeypatch.setattr(module, "_GFX12_TOKEN_SPLIT_MIN_TILES", 16)
    monkeypatch.setattr(module, "_GFX12_TOKEN_SPLIT_MAX_TILES", 128)
    monkeypatch.setattr(module, "use_2d_kernel", lambda params, backend="triton": False)
    if isinstance(config, str):
        monkeypatch.setattr(module, "_GFX12_SPLIT_REDUCE_ONESHOT_AUTO", True)
        monkeypatch.setattr(
            module, "_GFX12_TOKEN_SPLIT_PROGRAMS", int(config[len("auto") :])
        )
    elif config is not None:
        monkeypatch.setattr(module, "_GFX12_SPLIT_REDUCE_ONESHOT_CONFIG", config)
    torch.manual_seed(0)
    block_size, head_size, num_heads = 128, 256, (16, 2)
    num_blocks = sum((k + block_size - 1) // block_size for _, k in seq_lens) + 16
    inp = bench.make_inputs(
        seq_lens=seq_lens,
        num_heads=num_heads,
        head_size_qk=head_size,
        head_size_v=head_size,
        block_size=block_size,
        num_blocks=num_blocks,
        fp8_q=True,
        fp8_kv=True,
        fp8_output=False,
        out_scale_value=1.0,
        nvfp4_kv=True,
        nvfp4_ref=False,
        nvfp4_v=False,
    )
    value_cache = shuffle_kv_cache(inp["k_fp8"], inp["v_fp8"])[1]
    tokens = inp["q_fp8"].shape[0]
    width = num_heads[0] * head_size
    kw = {}
    rows_out = tokens
    if gate:
        qkvg = 3 * torch.randn(
            tokens, 2 * width + 512, dtype=torch.bfloat16, device="cuda"
        )
        kw["output_gate"] = qkvg[:, :width]
    if select:
        kw["output_rows"] = (inp["cu_query_lens"][1:] - 1).to(torch.int64)
        rows_out = len(seq_lens)

    def run(oneshot):
        out = torch.full(
            (rows_out, num_heads[0], head_size),
            float("nan"),
            dtype=torch.bfloat16,
            device="cuda",
        )
        unified_attention(
            q=inp["q_fp8"],
            k=inp["k_nvfp4"],
            v=value_cache,
            out=out,
            cu_seqlens_q=inp["cu_query_lens"],
            seqused_k=inp["kv_lens"],
            max_seqlen_q=inp["max_query_len"],
            max_seqlen_k=inp["max_kv_len"],
            softmax_scale=inp["scale"],
            causal=True,
            window_size=(-1, -1),
            block_table=inp["block_tables"],
            softcap=0,
            q_descale=inp["q_descale"],
            k_descale=inp["k_descale"],
            v_descale=inp["v_descale"],
            shuffled_kv_cache=True,
            equal_seqlen_q=True,
            backend="gluon",
            split_reduce=True,
            split_reduce_oneshot=oneshot,
            **kw,
        )
        return out

    calls = []
    kernel = module._reduce_segments_split_oneshot_kernel_gfx1250

    class _Spy:
        def __getitem__(self, grid):
            calls.append(grid)
            return kernel[grid]

    monkeypatch.setattr(module, "_reduce_segments_split_oneshot_kernel_gfx1250", _Spy())
    old = run(False)
    assert not calls
    new = run(True)
    assert calls, "split_reduce_oneshot=True did not take the one-shot reduce"
    # a zero-length (pad) sequence's rows are NaN either way
    live = torch.tensor(
        [k > 0 for q, k in seq_lens for _ in range(1 if select else q)], device="cuda"
    )
    assert not new[live].isnan().any()
    assert torch.equal(old[live].view(torch.int16), new[live].view(torch.int16))


@pytest.mark.parametrize(
    "shape, expected",
    [
        # (rows, query heads, segments, seqs, KV heads, head size v): Qwen3.5 decode,
        # token split of 512 programs, split reduce SB 8
        ((4, 16, 79, 1, 2, 256), (128, 64, 4)),  # 1 seq: ~79 live segments, one pass
        ((128, 16, 79, 32, 2, 256), (32, 0, 2)),  # 32 seqs: 8 live, LDS caps CHUNK
        ((480, 16, 128, 120, 2, 256), (8, 8, 2)),  # 120 seqs: CHUNK = SB
    ],
)
def test_gfx12_split_reduce_oneshot_config(shape, expected, monkeypatch):
    """AITER_GFX12_SPLIT_REDUCE_ONESHOT_AUTO's (CHUNK, SPEC, warps) rule; off, the
    fixed AITER_GFX12_SPLIT_REDUCE_ONESHOT_CONFIG."""
    module = sys.modules[unified_attention.__module__]
    monkeypatch.setattr(module, "_GFX12_SPLIT_REDUCE_CONFIG", (8, 2, 1))
    monkeypatch.setattr(module, "_GFX12_SPLIT_REDUCE_ONESHOT_CONFIG", (16, 8, 2))
    monkeypatch.setattr(module, "_GFX12_SPLIT_REDUCE_ONESHOT_AUTO", False)
    assert module.gfx12_split_reduce_oneshot_config(*shape) == (16, 8, 2)
    monkeypatch.setattr(module, "_GFX12_SPLIT_REDUCE_ONESHOT_AUTO", True)
    monkeypatch.setattr(module, "_GFX12_SPLIT_REDUCE_ONESHOT_AUTO_LDS", 64 << 20)
    monkeypatch.setattr(module, "_GFX12_TOKEN_SPLIT", True)
    monkeypatch.setattr(module, "_GFX12_TOKEN_SPLIT_PROGRAMS", 512)
    assert module.gfx12_split_reduce_oneshot_config(*shape) == expected


def _mx32_standalone(y: torch.Tensor):
    """The standalone 1x32 MXFP8 quant of bf16 [m, k] in the 1x32 GEMM's x-scale layout:
    (fp8 codes as uint8 [m, k], flat uint8 scales of pad32(m) * k / 32 bytes; n32k4 with
    0x7F pad rows from 32 rows, row-major in the first m * k / 32 bytes below)."""
    from aiter import dtypes
    from aiter.ops.quant import per_1x32_mx_quant_hip, per_group_quant_hip

    m, k = y.shape
    flat = torch.full(
        ((m + 31) // 32 * 32 * (k // 32),), 0x7F, dtype=torch.uint8, device=y.device
    )
    if m >= 32:
        q, s = per_group_quant_hip(
            y,
            quant_dtype=dtypes.fp8,
            group_size=32,
            scale_type=dtypes.fp8_e8m0,
            scale_layout_m32k4=True,
        )
        flat.copy_(s.view(torch.uint8).reshape(-1))
    else:
        q, s = per_1x32_mx_quant_hip(
            y, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0, shuffle=False
        )
        s = s.view(torch.uint8)[:m, : k // 32].contiguous()
        flat[: s.numel()].copy_(s.reshape(-1))
    return q.view(torch.uint8).view(m, k), flat


@pytest.mark.parametrize("path", ["oneshot", "split", "triton", "one_segment", "2d"])
@pytest.mark.parametrize("v_format", ["k4v8", "k4v4pt"])
@pytest.mark.parametrize(
    "seq_lens",
    [
        # 32 verify rows (n32k4 scales) with two pad sequences
        [(4, 35000), (4, 9000), (4, 74000), (4, 130), (4, 56000), (4, 2049)]
        + [(4, 0)] * 2,
        # 12 rows: row-major scales
        [(4, 20000), (4, 3000), (4, 0)],
        # 36 rows: n32k4 with 28 pad rows
        [(4, 41000), (4, 777)] * 4 + [(4, 65537)],
    ],
)
@torch.inference_mode()
def test_unified_attn_output_mx32_gfx1250(seq_lens, v_format, path, monkeypatch):
    """unified_attention(output_gate=g, output_mx32=(q, s)) is bitwise the bf16
    unified_attention(output_gate=g) followed by the standalone 1x32 quant, on every
    path: the one-shot split reduce (MX32 epilogue), and the paths that run the gate +
    quant launch after the attention (the non-one-shot split reduce, the Triton reduce,
    one segment, the 2D kernel). Pad sequences (context 0) are compared only for their
    n32k4 pad scale bytes."""
    if DEVICE_ARCH != "gfx1250":
        pytest.skip("A8K4V8 runs on the gfx1250 Gluon kernels")
    from op_tests.op_benchmarks.triton import bench_unified_attention as bench

    module = sys.modules[unified_attention.__module__]
    monkeypatch.setattr(module, "_GFX12_TOKEN_SPLIT", path != "one_segment")
    monkeypatch.setattr(module, "_GFX12_TOKEN_SPLIT_MIN_TILES", 16)
    monkeypatch.setattr(module, "_GFX12_TOKEN_SPLIT_MIN_TILES_FP4PT", 16)
    monkeypatch.setattr(module, "_GFX12_TOKEN_SPLIT_MAX_TILES", 128)
    monkeypatch.setattr(
        module, "use_2d_kernel", lambda params, backend="triton": path == "2d"
    )
    if path == "one_segment":
        monkeypatch.setattr(
            module, "_split_launch_config", lambda config: (1, int(config["TILE_SIZE"]))
        )
    torch.manual_seed(0)
    block_size, head_size, num_heads = 128, 256, (16, 2)
    num_blocks = sum((k + block_size - 1) // block_size for _, k in seq_lens) + 16
    inp = bench.make_inputs(
        seq_lens=seq_lens,
        num_heads=num_heads,
        head_size_qk=head_size,
        head_size_v=head_size,
        block_size=block_size,
        num_blocks=num_blocks,
        fp8_q=True,
        fp8_kv=True,
        fp8_output=False,
        out_scale_value=1.0,
        nvfp4_kv=True,
        nvfp4_ref=False,
        nvfp4_v=False,
    )
    if v_format == "k4v4pt":
        value_cache, _, v_descale = _fp4pt_v(inp)
    else:
        value_cache, v_descale = shuffle_kv_cache(inp["k_fp8"], inp["v_fp8"])[1], None
    tokens = inp["q_fp8"].shape[0]
    width = num_heads[0] * head_size
    qkvg = 3 * torch.randn(tokens, 2 * width + 1024, dtype=torch.bfloat16, device="cuda")
    gate = qkvg[:, :width]

    def run(mx32):
        out = torch.full(
            (tokens, num_heads[0], head_size),
            float("nan"),
            dtype=torch.bfloat16,
            device="cuda",
        )
        unified_attention(
            q=inp["q_fp8"],
            k=inp["k_nvfp4"],
            v=value_cache,
            out=out,
            cu_seqlens_q=inp["cu_query_lens"],
            seqused_k=inp["kv_lens"],
            max_seqlen_q=inp["max_query_len"],
            max_seqlen_k=inp["max_kv_len"],
            softmax_scale=inp["scale"],
            causal=True,
            window_size=(-1, -1),
            block_table=inp["block_tables"],
            softcap=0,
            q_descale=inp["q_descale"],
            k_descale=inp["k_descale"],
            v_descale=inp["v_descale"] if v_descale is None else v_descale,
            shuffled_kv_cache=True,
            equal_seqlen_q=True,
            backend="gluon",
            split_reduce=path in ("oneshot", "split"),
            split_reduce_oneshot=path == "oneshot",
            output_gate=gate,
            output_mx32=mx32,
        )
        return out

    ref_q, ref_s = _mx32_standalone(run(None).view(tokens, width))
    q = torch.empty(tokens, width, dtype=e4m3_dtype, device="cuda")
    s = torch.empty(
        (tokens + 31) // 32 * 32 * (width // 32), dtype=torch.uint8, device="cuda"
    )
    run((q, s))
    live = torch.tensor([k > 0 for n, k in seq_lens for _ in range(n)], device="cuda")
    kg = width // 32
    rows = torch.arange(tokens, device="cuda")[:, None]
    groups = torch.arange(kg, device="cuda")[None, :]
    if tokens >= 32:
        offs = (rows // 32) * (kg * 32) + (groups // 4) * 128 + (rows % 32) * 4
        offs = offs + groups % 4
        pad = torch.ones_like(s, dtype=torch.bool)
        pad[offs.reshape(-1)] = False
        assert bool((s[pad] == 0x7F).all()), "n32k4 pad rows must hold 0x7F"
    else:
        offs = rows * kg + groups
    assert torch.equal(q.view(torch.uint8)[live], ref_q[live])
    assert torch.equal(s[offs][live], ref_s[offs][live])


def _fp4pt_v(inp):
    """A8K4V4PT: make_inputs' value cache as an fp4pt V cache, its fp32 reference, and the
    v_descale of 1 the kernels take with it."""
    from op_tests.triton_tests.attention.test_unified_attention_k4v4pt import (
        fp4pt_quant_v_cache,
    )

    v, v_ref = fp4pt_quant_v_cache(inp["value_cache"])
    return v, v_ref, torch.ones(1, dtype=torch.float32, device="cuda")


@pytest.mark.parametrize("num_heads", [(16, 2), (8, 2)])
@pytest.mark.parametrize("kv", ["k4v8", "k4v4pt", "fp8", "bf16"])
@pytest.mark.parametrize("token_split", [False, True])
@pytest.mark.parametrize(
    "seq_lens",
    [
        # verifies wider than one query block (BLOCK_M 16: 2 tokens a block at GQA 8)
        [(5, 3000), (5, 129), (5, 7000)] * 2,  # 3 blocks, 2 warps x 32 rows
        [(6, 41000), (6, 2049), (6, 130)],
        [(8, 23456), (8, 300), (8, 9001), (8, 9)],  # 4 blocks
        [(8, 30000), (8, 77)],  # a small batch: 4 warps x 16 rows
        [(12, 9000), (12, 77)],  # 2 packed workgroups a sequence, on one XCD
        [(16, 20011), (16, 129), (16, 5000)],
        [(6, 50000)],  # one sequence of 3 blocks: blocks as workgroups, on one XCD
        [(8, 50000)],
        [(16, 2049)] * 2 + [(16, 0)],  # a trailing pad sequence without rows
        # ragged verifies keep their launch
        [(17, 23456), (4, 9000), (4, 130), (4, 5)],
    ],
)
@torch.inference_mode()
def test_unified_attn_qpack_gfx1250(
    seq_lens, token_split: bool, kv: str, num_heads: tuple[int, int], monkeypatch
) -> None:
    """gfx1250 3D kernel, A8K4V8 / A8K4V4PT / fp8 / bf16, GQA 8 / 4 (2 kv heads, d 256, page 128):
    a token-split speculative-decode verify of several query blocks a sequence runs them
    as the warps of one workgroup over one copy of each KV tile (_GFX12_3D_QPACK),
    bitwise the output of one block a workgroup (every warp runs the per-row
    instructions of a block), and for A8K4V8 / A8K4V4PT within the reference's bound; without the
    token split, and for a ragged batch, the launch is the tuned one."""
    if DEVICE_ARCH != "gfx1250":
        pytest.skip("gfx1250 Gluon kernels")
    from aiter.ops.triton.utils import unified_attention_utils as ua_utils
    from op_tests.op_benchmarks.triton import bench_unified_attention as bench

    module = sys.modules[unified_attention.__module__]
    monkeypatch.setattr(module, "_GFX12_TOKEN_SPLIT", token_split)
    monkeypatch.setattr(module, "_GFX12_TOKEN_SPLIT_MIN_TILES", 16)
    monkeypatch.setattr(module, "_GFX12_TOKEN_SPLIT_MAX_TILES", 128)
    monkeypatch.setattr(module, "use_2d_kernel", lambda params, backend="triton": False)
    # a ragged verify longer than 16 rows takes the prefill split (its own test)
    monkeypatch.setattr(module, "_GFX12_3D_PREFILL_SPLIT", False)
    torch.manual_seed(0)
    block_size, head_size = 128, 256
    # make_inputs draws the block tables from a permutation of num_seqs x the longest
    # context's pages
    num_blocks = (
        len(seq_lens) * max((k + block_size - 1) // block_size for _, k in seq_lens)
        + 16
    )
    inp = bench.make_inputs(
        seq_lens=[(q, max(k, 1)) for q, k in seq_lens],
        num_heads=num_heads,
        head_size_qk=head_size,
        head_size_v=head_size,
        block_size=block_size,
        num_blocks=num_blocks,
        fp8_q=kv != "bf16",
        fp8_kv=kv != "bf16",
        fp8_output=False,
        out_scale_value=1.0,
        nvfp4_kv=kv in ("k4v8", "k4v4pt"),
        nvfp4_v=False,
    )
    if kv == "bf16":
        k_shuf, v_shuf = shuffle_kv_cache(inp["key_cache"], inp["value_cache"])
    else:
        k_shuf, v_shuf = shuffle_kv_cache(inp["k_fp8"], inp["v_fp8"])
    value_ref, v_descale = inp["value_ref"], inp["v_descale"]
    if kv == "k4v4pt":
        v_shuf, value_ref, v_descale = _fp4pt_v(inp)
    key_cache = inp["k_nvfp4"] if kv in ("k4v8", "k4v4pt") else k_shuf
    kv_lens = inp["kv_lens"].clone()
    pad = torch.tensor([k == 0 for _, k in seq_lens], device=kv_lens.device)
    kv_lens[pad] = 0
    q_lens = [q for q, _ in seq_lens]
    equal_q = len(set(q_lens)) == 1
    query = inp["query"] if kv == "bf16" else inp["q_fp8"]
    if pad.any():
        # pad sequences have no query rows behind them
        query = query[: sum(q for (q, k) in seq_lens if k > 0)]
    launches = []
    qpack_fn = module._gfx12_3d_qpack

    def spy(params, config, split):
        launches.append(
            (config["BLOCK_M"], config["num_warps"], qpack_fn(params, config, split))
        )
        return launches[-1][2]

    monkeypatch.setattr(module, "_gfx12_3d_qpack", spy)

    def run(qpack):
        monkeypatch.setattr(module, "_GFX12_3D_QPACK", qpack)
        # _GFX12_3D_QPACK is read at import in production and is not part of the
        # fast-launch key: drop the recorded plans, so this call takes the launch path
        ua_utils._plans.clear()
        out = torch.full(
            (query.shape[0], num_heads[0], head_size),
            float("nan"),
            dtype=torch.bfloat16,
            device="cuda",
        )
        unified_attention(
            q=query,
            k=key_cache,
            v=v_shuf,
            out=out,
            cu_seqlens_q=inp["cu_query_lens"],
            seqused_k=kv_lens,
            max_seqlen_q=max(q_lens),
            max_seqlen_k=inp["max_kv_len"],
            softmax_scale=inp["scale"],
            causal=True,
            window_size=(-1, -1),
            block_table=inp["block_tables"],
            softcap=0,
            q_descale=inp["q_descale"],
            k_descale=inp["k_descale"],
            v_descale=v_descale,
            shuffled_kv_cache=True,
            equal_seqlen_q=equal_q,
            split_reduce=equal_q,
            split_reduce_oneshot=equal_q,
            backend="gluon",
        )
        return out

    single = run(False)
    packed = run(True)
    assert len(launches) == 2
    (tuned_m, tuned_w, off), (_, _, on) = launches
    assert off == (tuned_m, tuned_w, False)
    if (
        token_split
        and equal_q
        and max(q_lens) > tuned_m // (num_heads[0] // num_heads[1])
    ):
        assert on != off, on  # packed, or the XCD placement
    else:
        assert on == off, on
    assert not packed.isnan().any()
    assert torch.equal(packed.view(torch.int16), single.view(torch.int16))
    if kv not in ("k4v8", "k4v4pt") or pad.any():
        return
    ref = ref_paged_attn(
        query=inp["query_ref"],
        key_cache=inp["key_ref"],
        value_cache=value_ref,
        query_lens=inp["query_lens"],
        kv_lens=inp["kv_lens"],
        block_tables=inp["block_tables"],
        scale=inp["scale"],
        sliding_window=None,
        soft_cap=None,
        q_descale=None,
        k_descale=inp["k_descale"],
        v_descale=v_descale,
        output_scale=None,
        out_dtype=torch.bfloat16,
    ).float()
    out = packed.float()
    rel = ((out - ref).norm() / ref.norm()).item()
    assert rel < 0.04, f"relative L2 error {rel:.4f}"
    assert (out - ref).abs().max().item() < 0.15


@pytest.mark.parametrize(
    "seq_lens",
    [
        [(256, 30000)],
        [(455, 114000)],
        [(128, 200000)],
        [(64, 9000)],
        [(512, 20000)],
        [(128, 50000), (300, 20000)],
        [(200, 4000), (40, 60000), (17, 3000)],
        [(17, 23456), (4, 9000), (4, 130), (4, 5)],  # a ragged verify over 16 rows
    ],
)
@pytest.mark.parametrize("kv", ["k4v8", "k4v4pt"])
@torch.inference_mode()
def test_unified_attn_prefill_split_gfx1250(seq_lens, kv, monkeypatch) -> None:
    """gfx1250 3D kernel, A8K4V8 / A8K4V4PT (16 q / 2 kv heads, d 256, page 128), token split on:
    a prefill chunk that the attn_3d entry routes to the 3D split takes the entry's
    PREFILL_SPLIT_* workgroups and KV split (_gfx12_prefill_split), within the
    reference's bound, as the decode token split's launch is."""
    if DEVICE_ARCH != "gfx1250":
        pytest.skip("gfx1250 Gluon kernels")
    from aiter.ops.triton.utils import unified_attention_utils as ua_utils
    from op_tests.op_benchmarks.triton import bench_unified_attention as bench

    module = sys.modules[unified_attention.__module__]
    monkeypatch.setattr(module, "_GFX12_TOKEN_SPLIT", True)
    monkeypatch.setattr(module, "_GFX12_TOKEN_SPLIT_MIN_TILES", 16)
    monkeypatch.setattr(module, "_GFX12_TOKEN_SPLIT_MAX_TILES", 128)
    monkeypatch.setattr(module, "use_2d_kernel", lambda params, backend="triton": False)
    torch.manual_seed(0)
    block_size, head_size, num_heads = 128, 256, (16, 2)
    kv_total = [q + k for q, k in seq_lens]
    num_blocks = len(seq_lens) * max(triton.cdiv(k, block_size) for k in kv_total) + 16
    inp = bench.make_inputs(
        seq_lens=[(q, q + k) for q, k in seq_lens],
        num_heads=num_heads,
        head_size_qk=head_size,
        head_size_v=head_size,
        block_size=block_size,
        num_blocks=num_blocks,
        fp8_q=True,
        fp8_kv=True,
        fp8_output=False,
        out_scale_value=1.0,
        nvfp4_kv=True,
        nvfp4_v=False,
    )
    v_shuf = shuffle_kv_cache(inp["k_fp8"], inp["v_fp8"])[1]
    value_ref, v_descale = inp["value_ref"], inp["v_descale"]
    if kv == "k4v4pt":
        v_shuf, value_ref, v_descale = _fp4pt_v(inp)
    splits = []
    split_fn = module._gfx12_prefill_split

    def spy(params, route, tile_size):
        splits.append(split_fn(params, route, tile_size)[0])
        return split_fn(params, route, tile_size)

    monkeypatch.setattr(module, "_gfx12_prefill_split", spy)

    def run(prefill_split):
        monkeypatch.setattr(module, "_GFX12_3D_PREFILL_SPLIT", prefill_split)
        ua_utils._plans.clear()
        out = torch.full(
            (inp["q_fp8"].shape[0], num_heads[0], head_size),
            float("nan"),
            dtype=torch.bfloat16,
            device="cuda",
        )
        unified_attention(
            q=inp["q_fp8"],
            k=inp["k_nvfp4"],
            v=v_shuf,
            out=out,
            cu_seqlens_q=inp["cu_query_lens"],
            seqused_k=inp["kv_lens"],
            max_seqlen_q=max(q for q, _ in seq_lens),
            max_seqlen_k=inp["max_kv_len"],
            softmax_scale=inp["scale"],
            causal=True,
            window_size=(-1, -1),
            block_table=inp["block_tables"],
            softcap=0,
            q_descale=inp["q_descale"],
            k_descale=inp["k_descale"],
            v_descale=v_descale,
            shuffled_kv_cache=True,
            backend="gluon",
        )
        return out.float()

    token_split = run(False)
    assert not splits
    prefill = run(True)
    assert len(splits) == 1 and 2 <= splits[0] <= 32, splits
    assert not prefill.isnan().any()
    ref = ref_paged_attn(
        query=inp["query_ref"],
        key_cache=inp["key_ref"],
        value_cache=value_ref,
        query_lens=inp["query_lens"],
        kv_lens=inp["kv_lens"],
        block_tables=inp["block_tables"],
        scale=inp["scale"],
        sliding_window=None,
        soft_cap=None,
        q_descale=None,
        k_descale=inp["k_descale"],
        v_descale=v_descale,
        output_scale=None,
        out_dtype=torch.bfloat16,
    ).float()
    for out in (token_split, prefill):
        rel = ((out - ref).norm() / ref.norm()).item()
        assert rel < 0.04, f"relative L2 error {rel:.4f}"
        assert (out - ref).abs().max().item() < 0.15


@pytest.mark.parametrize(
    "seq_lens, splits",
    [
        ([(128, 30000)], None),
        ([(455, 114000)], None),
        ([(1024, 30000)], None),
        ([(768, 20000)], None),
        ([(300, 20000), (64, 50000)], None),
        # few tiles a split: ranges of 3+ tiles, a short tail joins the split before
        ([(128, 5000)], 16),
        ([(455, 5000)], 32),
        ([(64, 2500)], 8),
        ([(1024, 30000)], 32),
    ],
)
@pytest.mark.parametrize("gate", [False, True])
@pytest.mark.parametrize("kv", ["k4v8", "k4v4pt"])
@torch.inference_mode()
def test_unified_attn_prefill_2d_split_gfx1250(seq_lens, splits, gate, kv, monkeypatch) -> None:
    """gfx1250 2D kernel, A8K4V8 / A8K4V4PT (16 q / 2 kv heads, d 256, page 128): a prefill that
    the attn_2d entry's SPLIT_* keys split (_gfx12_2d_split) writes per-split partials
    that reduce_splits_heads merges (with the output gate), within the reference's
    bound; ``splits`` forces the split count."""
    if DEVICE_ARCH != "gfx1250":
        pytest.skip("gfx1250 Gluon kernels")
    from aiter.ops.triton.utils import unified_attention_utils as ua_utils
    from op_tests.op_benchmarks.triton import bench_unified_attention as bench

    module = sys.modules[unified_attention.__module__]
    monkeypatch.setattr(module, "use_2d_kernel", lambda params, backend="triton": True)
    chosen = []
    split_fn = module._gfx12_2d_split

    def spy(params, config):
        n, cfg = split_fn(params, dict(config, SPLIT_MIN_KV=0) if splits else config)
        if splits:
            n, cfg = splits, split_fn(params, dict(config, SPLIT_MIN_KV=0, SPLIT_PROGRAMS=1 << 20, SPLIT_MAX=splits, SPLIT_MIN_TILES=1))[1]
        chosen.append(n)
        return n, cfg

    monkeypatch.setattr(module, "_gfx12_2d_split", spy)
    torch.manual_seed(0)
    block_size, head_size, num_heads = 128, 256, (16, 2)
    num_blocks = len(seq_lens) * max(triton.cdiv(q + k, block_size) for q, k in seq_lens) + 16
    inp = bench.make_inputs(
        seq_lens=[(q, q + k) for q, k in seq_lens],
        num_heads=num_heads,
        head_size_qk=head_size,
        head_size_v=head_size,
        block_size=block_size,
        num_blocks=num_blocks,
        fp8_q=True,
        fp8_kv=True,
        fp8_output=False,
        out_scale_value=1.0,
        nvfp4_kv=True,
        nvfp4_v=False,
    )
    v_shuf = shuffle_kv_cache(inp["k_fp8"], inp["v_fp8"])[1]
    value_ref, v_descale = inp["value_ref"], inp["v_descale"]
    if kv == "k4v4pt":
        v_shuf, value_ref, v_descale = _fp4pt_v(inp)
    num_tokens = inp["q_fp8"].shape[0]
    output_gate = (
        torch.randn((num_tokens, num_heads[0] * head_size), dtype=torch.bfloat16, device="cuda")
        if gate
        else None
    )
    ua_utils._plans.clear()
    out = torch.full(
        (num_tokens, num_heads[0], head_size), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    unified_attention(
        q=inp["q_fp8"],
        k=inp["k_nvfp4"],
        v=v_shuf,
        out=out,
        cu_seqlens_q=inp["cu_query_lens"],
        seqused_k=inp["kv_lens"],
        max_seqlen_q=max(q for q, _ in seq_lens),
        max_seqlen_k=inp["max_kv_len"],
        softmax_scale=inp["scale"],
        causal=True,
        window_size=(-1, -1),
        block_table=inp["block_tables"],
        softcap=0,
        q_descale=inp["q_descale"],
        k_descale=inp["k_descale"],
        v_descale=v_descale,
        shuffled_kv_cache=True,
        backend="gluon",
        output_gate=output_gate,
    )
    assert chosen and chosen[0] >= 2, chosen
    assert not out.isnan().any()
    ref = ref_paged_attn(
        query=inp["query_ref"],
        key_cache=inp["key_ref"],
        value_cache=value_ref,
        query_lens=inp["query_lens"],
        kv_lens=inp["kv_lens"],
        block_tables=inp["block_tables"],
        scale=inp["scale"],
        sliding_window=None,
        soft_cap=None,
        q_descale=None,
        k_descale=inp["k_descale"],
        v_descale=v_descale,
        output_scale=None,
        out_dtype=torch.bfloat16,
    ).float()
    if gate:
        g = torch.sigmoid(output_gate.float()).view(num_tokens, num_heads[0], head_size)
        ref = (ref.to(torch.bfloat16).float() * g)
    rel = ((out.float() - ref).norm() / ref.norm()).item()
    assert rel < 0.04, f"relative L2 error {rel:.4f}"
    assert (out.float() - ref).abs().max().item() < 0.15
