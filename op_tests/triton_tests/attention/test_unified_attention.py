# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import functools
import math
import os
import random
import sys
from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl

from aiter.ops.triton.attention.unified_attention import (
    _DETERMINISTIC_PREFILL_ARCHS,
    _is_gluon_available,
    is_2d_gluon_available,
    unified_attention,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.shuffle import shuffle_scale_batched, shuffle_weight
from aiter.ops.triton.utils.types import e4m3_dtype
from aiter.ops.triton.utils.unified_attention_utils import (
    get_unified_attention_config,
)
from aiter.ops.unified_attention import unified_attention as public_unified_attention
from aiter.test_common import checkAllclose
from op_tests.triton_tests.quant.test_quant_mxfp4 import (
    torch_dynamic_mxfp4_quant,
)
from op_tests.triton_tests.utils.test_common_utils import (
    assert_no_gpu_memory_fault,
    run_in_subprocess,
)

DEVICE_ARCH = arch_info.get_arch()
IS_DEVICE_ARCH_GFX12 = DEVICE_ARCH in ("gfx1250", "gfx1250-strict")
requires_det_prefill = pytest.mark.skipif(
    DEVICE_ARCH not in _DETERMINISTIC_PREFILL_ARCHS,
    reason=f"requires one of {', '.join(_DETERMINISTIC_PREFILL_ARCHS)}",
)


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


# e2m1 magnitudes by code (bit 3 is the sign), and the round-to-nearest-even boundaries between them
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def _e2m1_rne_codes(x: torch.Tensor) -> torch.Tensor:
    """fp32 -> e2m1 codes (uint8, 0..15), round to nearest even, saturating at 6."""
    mag = x.abs().contiguous()
    bounds = torch.tensor(_E2M1_BOUNDS, dtype=x.dtype, device=x.device)
    # ties go to the lower code; a tie on an odd code's upper bound goes up, to the even code
    code = torch.bucketize(mag, bounds, right=False)
    tie = mag == bounds[code.clamp(max=len(_E2M1_BOUNDS) - 1)]
    code = code + (tie & (code % 2 == 1)).to(code.dtype)
    return (code | ((x < 0).to(code.dtype) << 3)).to(torch.uint8)


def fp4pt_quant_v_cache(value_cache: torch.Tensor, ref: bool = True):
    """A8K4V4PT's V cache (the reference writer for the fp4pt page layout).

    value_cache [num_blocks, block_size, num_kv_heads, head_size] (bf16/fp32) ->
      v: [num_blocks, num_kv_heads, block_size, head_size // 2 + 4] torch.float4_e2m1fn_x2, one
         (block, kv head) row = [block_size * head_size / 2 B e2m1, shuffled exactly as the NVFP4 V data
         (shuffle_weight, 16 x 16 B tiles) | block_size fp32 scales, token order]
      v_ref: the values the kernel reads, e2m1 * scale, fp32 [num_blocks, block_size, num_kv_heads,
         head_size] (None unless ref)
    Per (token, kv head): s = amax(|v|) / 6, e2m1 = rne(v / s) (s = 0 stores zeros).
    """
    num_blocks, block_size, num_kv_heads, head_size = value_cache.shape
    x = value_cache.permute(0, 2, 1, 3).to(torch.float32)  # [nb, kh, bs, d]
    scale = x.abs().amax(dim=-1, keepdim=True) / 6.0
    codes = _e2m1_rne_codes(x / torch.where(scale > 0, scale, 1.0))
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)  # low nibble = even element
    data = shuffle_weight(packed, arch="gfx950").reshape(
        num_blocks, num_kv_heads, block_size * head_size // 2
    )
    tail = scale.reshape(num_blocks, num_kv_heads, block_size).contiguous()
    v = (
        torch.cat([data.view(torch.uint8), tail.view(torch.uint8)], dim=-1)
        .contiguous()
        .view(num_blocks, num_kv_heads, block_size, head_size // 2 + 4)
        .view(torch.float4_e2m1fn_x2)
    )
    v_ref = None
    if ref:
        values = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=x.device)
        deq = values[(codes & 7).long()] * torch.where(codes >= 8, -1.0, 1.0) * scale
        v_ref = deq.permute(0, 2, 1, 3).contiguous()
    return v, v_ref


def fp4pt_dequant_v_cache(v: torch.Tensor) -> torch.Tensor:
    """Reads an fp4pt V cache back (inverse of fp4pt_quant_v_cache's layout): fp32 [num_blocks, block_size,
    num_kv_heads, head_size]. For checking a writer against the layout."""
    num_blocks, num_kv_heads, block_size, row = v.shape
    head_size = (row - 4) * 2
    raw = v.view(torch.uint8).reshape(num_blocks, num_kv_heads, -1)
    data = raw[..., : block_size * head_size // 2]
    scale = (
        raw[..., block_size * head_size // 2 :]
        .contiguous()
        .view(torch.float32)
        .reshape(num_blocks, num_kv_heads, block_size, 1)
    )
    # undo shuffle_weight's (16, 16) tiling of [block_size, head_size // 2] bytes
    packed = (
        data.reshape(
            num_blocks, num_kv_heads, block_size // 16, head_size // 2 // 32, 2, 16, 16
        )
        .permute(0, 1, 2, 5, 3, 4, 6)
        .reshape(num_blocks, num_kv_heads, block_size, head_size // 2)
    )
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(
        num_blocks, num_kv_heads, block_size, head_size
    )
    values = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=v.device)
    deq = values[(codes & 7).long()] * torch.where(codes >= 8, -1.0, 1.0) * scale
    return deq.permute(0, 2, 1, 3).contiguous()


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
    v_mean=0.0,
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
    if v_mean:
        # in place: a second fp32 copy of a large cache can run the GPU out of memory
        value_cache += v_mean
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
    qq_bias: torch.Tensor | None = None,
    bidirectional_query_block: bool = False,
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
        if bidirectional_query_block:
            mask[:, kv_len - query_len :] = False
        if soft_cap is not None and soft_cap > 0:
            attn = soft_cap * torch.tanh(attn / soft_cap)
        if qq_bias is not None:
            attn[:, :, kv_len - query_len :] += qq_bias[:query_len, :query_len]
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


def _assert_request_rel_l2(output, ref_output, seq_lens, bound=2e-2):
    """Bound each request's relative L2 error, and require zero rows for a
    zero-length request. A fixed atol would pass the small rows of a long-KV
    output, while one dropped 64-token KV tile gives ~0.06 against ~0.0025."""
    start = 0
    for q_len, kv_len in seq_lens:
        if q_len == 0:
            continue
        out_rows = output[start : start + q_len].float()
        ref_rows = ref_output[start : start + q_len].float()
        start += q_len
        if kv_len == 0:
            assert torch.equal(out_rows, torch.zeros_like(out_rows)), "kv_len 0"
            continue
        rel_err = ((out_rows - ref_rows).norm() / ref_rows.norm()).item()
        assert rel_err < bound, f"kv_len {kv_len}: relative L2 error {rel_err:.4f}"


@pytest.mark.skipif(DEVICE_ARCH != "gfx950", reason="requires gfx950")
@pytest.mark.parametrize("query_len", [1, 2, 4, 8])
@pytest.mark.parametrize("sliding_window", [2, 16])
@pytest.mark.parametrize(
    "q_dtype, kv_dtype, backend",
    [
        (torch.bfloat16, torch.bfloat16, "triton"),
        (e4m3_dtype, e4m3_dtype, "gluon"),
    ],
)
def test_unified_attention_bidirectional_query_block_reference(
    query_len, sliding_window, q_dtype, kv_dtype, backend
):
    seq_lens = [(query_len, 35 + query_len), (query_len, 52 + query_len)]
    data = generate_data(
        seq_lens,
        num_blocks=64,
        block_size=16,
        head_size=64,
        num_heads=(8, 2),
        sliding_window=sliding_window,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
    )
    (
        query,
        key_ref,
        value_ref,
        key_cache,
        value_cache,
        _,
        output,
        cu_query_lens,
        kv_lens,
        max_query_len,
        max_kv_len,
        scale,
        window_size,
        block_tables,
        kernel_query,
        _,
        q_descale,
        k_descale,
        v_descale,
        _,
    ) = data
    default_output = torch.empty_like(output)
    public_unified_attention(
        kernel_query,
        key_cache,
        value_cache,
        default_output,
        cu_query_lens,
        max_query_len,
        kv_lens,
        max_kv_len,
        scale,
        True,
        window_size,
        block_tables,
        0.0,
        q_descale,
        k_descale,
        v_descale,
        backend=backend,
    )
    public_unified_attention(
        kernel_query,
        key_cache,
        value_cache,
        output,
        cu_query_lens,
        max_query_len,
        kv_lens,
        max_kv_len,
        scale,
        True,
        window_size,
        block_tables,
        0.0,
        q_descale,
        k_descale,
        v_descale,
        backend=backend,
        bidirectional_query_block=True,
    )
    if query_len == 1:
        assert torch.equal(output.view(torch.int16), default_output.view(torch.int16))
    else:
        assert not torch.equal(output[0], default_output[0])
    expected = ref_paged_attn(
        query,
        key_ref,
        value_ref,
        [query_len, query_len],
        [kv_len for _, kv_len in seq_lens],
        block_tables,
        scale,
        output.dtype,
        sliding_window=sliding_window,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        bidirectional_query_block=True,
    )
    tolerance = 2e-2 if q_dtype == torch.bfloat16 else 1.5e-1
    torch.testing.assert_close(output, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.skipif(DEVICE_ARCH != "gfx950", reason="requires gfx950")
def test_unified_attention_bidirectional_query_block_default_unchanged():
    data = generate_data(
        [(4, 39)],
        num_blocks=16,
        block_size=16,
        head_size=64,
        num_heads=(8, 2),
        sliding_window=8,
    )
    args = (
        data[14],
        data[3],
        data[4],
        data[6],
        data[7],
        data[9],
        data[8],
        data[10],
        data[11],
        True,
        data[12],
        data[13],
        0.0,
        data[16],
        data[17],
        data[18],
    )
    public_unified_attention(*args, backend="triton")
    old = data[6].clone()
    public_unified_attention(*args, backend="triton", bidirectional_query_block=False)
    assert torch.equal(old.view(torch.int16), data[6].view(torch.int16))


def _call_unified_query_block_mode(
    data, backend="triton", bidirectional_query_block=False
):
    public_unified_attention(
        data[14],
        data[3],
        data[4],
        data[6],
        data[7],
        data[9],
        data[8],
        data[10],
        data[11],
        True,
        data[12],
        data[13],
        0.0,
        data[16],
        data[17],
        data[18],
        backend=backend,
        bidirectional_query_block=bidirectional_query_block,
    )
    return data[6]


def _call_bidirectional_query_block(data, backend="triton"):
    return _call_unified_query_block_mode(
        data, backend=backend, bidirectional_query_block=True
    )


@pytest.mark.skipif(DEVICE_ARCH != "gfx950", reason="requires gfx950")
@pytest.mark.parametrize("backend", ["triton", "gluon"])
def test_unified_attention_bidirectional_query_block_ragged(backend):
    seq_lens = [(1, 34), (2, 39), (4, 48), (8, 67)]
    data = generate_data(
        seq_lens,
        num_blocks=64,
        block_size=16,
        head_size=128,
        num_heads=(16, 4),
        sliding_window=3,
    )
    actual = _call_bidirectional_query_block(data, backend)
    expected = ref_paged_attn(
        data[0],
        data[1],
        data[2],
        [q_len for q_len, _ in seq_lens],
        [kv_len for _, kv_len in seq_lens],
        data[13],
        data[11],
        actual.dtype,
        sliding_window=3,
        bidirectional_query_block=True,
    )
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(DEVICE_ARCH != "gfx950", reason="requires gfx950")
@pytest.mark.parametrize("backend", ["triton", "gluon"])
def test_unified_attention_bidirectional_query_block_keeps_prior_current_tile(backend):
    # Later query tiles start their sliding context in the next 64-key tile.
    # The current query block starts at 63/127, so its first key is in the prior tile.
    seq_lens = [(8, 71), (7, 134)]
    data = generate_data(
        seq_lens,
        num_blocks=32,
        block_size=16,
        head_size=64,
        num_heads=(8, 2),
        sliding_window=2,
    )
    actual = _call_bidirectional_query_block(data, backend)
    expected = ref_paged_attn(
        data[0],
        data[1],
        data[2],
        [8, 7],
        [71, 134],
        data[13],
        data[11],
        actual.dtype,
        sliding_window=2,
        bidirectional_query_block=True,
    )
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(DEVICE_ARCH != "gfx950", reason="requires gfx950")
@pytest.mark.parametrize("head_size", [64, 128, 256])
@pytest.mark.parametrize("gqa_ratio", [1, 2, 4, 8])
def test_unified_attention_bidirectional_query_block_geometry(head_size, gqa_ratio):
    data = generate_data(
        [(4, 53)],
        num_blocks=16,
        block_size=16,
        head_size=head_size,
        num_heads=(8, 8 // gqa_ratio),
        sliding_window=9,
    )
    actual = _call_bidirectional_query_block(data)
    expected = ref_paged_attn(
        data[0],
        data[1],
        data[2],
        [4],
        [53],
        data[13],
        data[11],
        actual.dtype,
        sliding_window=9,
        bidirectional_query_block=True,
    )
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(DEVICE_ARCH != "gfx950", reason="requires gfx950")
def test_unified_attention_bidirectional_query_block_no_item(monkeypatch):
    data = generate_data(
        [(4, 53)],
        num_blocks=16,
        block_size=16,
        head_size=64,
        num_heads=(8, 2),
        sliding_window=9,
    )
    _call_bidirectional_query_block(data)

    def _fail_item(*_args, **_kwargs):
        raise AssertionError("unified_attention called Tensor.item")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "item", _fail_item)
        _call_bidirectional_query_block(data)


@pytest.mark.skipif(DEVICE_ARCH != "gfx950", reason="requires gfx950")
def test_unified_attention_bidirectional_query_block_torch_compile(
    monkeypatch,
):
    data = generate_data(
        [(4, 53)],
        num_blocks=16,
        block_size=16,
        head_size=64,
        num_heads=(8, 2),
        sliding_window=9,
    )
    module = sys.modules[unified_attention.__module__]
    original_config = module.get_unified_attention_config
    configs = {}

    def _record_config(op, params, backend):
        config = original_config(op, params, backend)
        configs[(op, backend)] = config.copy()
        return config

    monkeypatch.setattr(module, "get_unified_attention_config", _record_config)
    _call_bidirectional_query_block(data)
    monkeypatch.setattr(
        module,
        "get_unified_attention_config",
        lambda op, params, backend: configs[(op, backend)].copy(),
    )
    monkeypatch.setattr(module, "get_num_sms", lambda: 304)
    compiled = torch.compile(
        lambda: _call_bidirectional_query_block(data),
        backend="eager",
        fullgraph=True,
    )
    actual = compiled()
    assert torch.isfinite(actual).all()


@pytest.mark.skipif(DEVICE_ARCH != "gfx950", reason="requires gfx950")
@pytest.mark.parametrize("bidirectional_query_block", [False, True])
@pytest.mark.xfail(
    strict=True,
    reason=(
        "Existing unified_attention Inductor/fullgraph limitation: Dynamo traces "
        "the config loader's open(), before either default or bidirectional masking."
    ),
)
def test_unified_attention_fullgraph_inductor_existing_limitation(
    bidirectional_query_block,
):
    data = generate_data(
        [(4, 53)],
        num_blocks=16,
        block_size=16,
        head_size=64,
        num_heads=(8, 2),
        sliding_window=9,
    )
    compiled = torch.compile(
        lambda: _call_unified_query_block_mode(
            data, bidirectional_query_block=bidirectional_query_block
        ),
        fullgraph=True,
    )
    actual = compiled()
    assert torch.isfinite(actual).all()


@pytest.mark.skipif(DEVICE_ARCH != "gfx950", reason="requires gfx950")
def test_unified_attention_bidirectional_query_block_graph_replay():
    data = list(
        generate_data(
            [(4, 53)],
            num_blocks=16,
            block_size=16,
            head_size=64,
            num_heads=(8, 2),
            sliding_window=9,
        )
    )
    _call_bidirectional_query_block(data)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = _call_bidirectional_query_block(data)
    data[14].copy_(torch.randn_like(data[14]))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(actual).all()


@pytest.mark.skipif(DEVICE_ARCH != "gfx950", reason="requires gfx950")
@pytest.mark.parametrize("split", [False, True])
def test_unified_attention_bidirectional_query_block_gluon_routes(monkeypatch, split):
    data = generate_data(
        [(4, 257)],
        num_blocks=32,
        block_size=16,
        head_size=64,
        num_heads=(8, 2),
        sliding_window=33,
        q_dtype=e4m3_dtype,
        kv_dtype=e4m3_dtype,
    )
    module = sys.modules[unified_attention.__module__]
    calls = []
    monkeypatch.setattr(module, "_gfx950_split_grid", lambda params: split)
    if split:
        original_config = module.get_unified_attention_config

        def _config(op, params, backend):
            if op == "kv_split":
                return {"NUM_SEGMENTS": 2, "TILE_SIZE": 64}
            return original_config(op, params, backend)

        original = module._unified_attention_3d_gfx950

        def _spy(*args, **kwargs):
            calls.append(args[4])
            return original(*args, **kwargs)

        monkeypatch.setattr(module, "get_unified_attention_config", _config)
        monkeypatch.setattr(module, "_unified_attention_3d_gfx950", _spy)
    else:
        original = module._unified_attention_2d_gfx950

        def _spy(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(module, "_unified_attention_2d_gfx950", _spy)
    actual = _call_bidirectional_query_block(data, backend="gluon")
    assert calls == ([2] if split else [1])
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize(
    "seq_lens",
    [
        [(1, 1328)],
        [(1, 8192)] * 32,
        [(1, 523), (1, 37), (1, 2011)],
        [(1, 1328), (1, 523), (1, 37), (1, 2011), (1, 8192)],
        [(2, 8704), (7, 8704)],
        [(8, 8704)] * 32,
    ],
)
@pytest.mark.parametrize("num_heads", [(64, 8), (8, 1)])
@pytest.mark.parametrize("head_size", [64])
@pytest.mark.parametrize("sliding_window", [None, 2048])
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
@pytest.mark.parametrize("backend", ["triton", "gluon"])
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
    backend: str,  # "triton" | "gluon"
) -> None:
    torch.cuda.empty_cache()

    if DEVICE_ARCH not in (
        "gfx950",
        "gfx1250",
        "gfx1250-strict",
    ):
        # gfx1250 -> Gluon
        # gfx950 -> Gluon
        pytest.skip(f"skip {DEVICE_ARCH}")
    if backend == "triton" and DEVICE_ARCH != "gfx950":
        pytest.skip(f"skip triton backend on {DEVICE_ARCH}")

    if force_fp8_pv and kv_dtype != torch.uint8:
        pytest.skip("force_fp8_pv_on_fp4_kv_cache only applies to an NVFP4 KV cache")
    if kv_dtype == torch.uint8:
        if DEVICE_ARCH not in ("gfx1250", "gfx1250-strict"):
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
        backend=backend,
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


@pytest.mark.parametrize("seq_lens", [[(1, 1328), (1, 523), (1, 37), (1, 2011)]])
@pytest.mark.parametrize("num_heads", [(16, 8), (32, 4)])
@pytest.mark.parametrize("head_size", [64, 128, 256, 512])
@pytest.mark.parametrize("sliding_window", [None, 256])
@pytest.mark.parametrize("soft_cap", [None, 50.0])
@torch.inference_mode()
def test_triton_unified_attn_decode_page_size_1(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    sliding_window: int | None,
    soft_cap: float | None,
) -> None:
    """bf16 decode with one token per KV page, so each tile spans many pages."""
    query_lens = [x[0] for x in seq_lens]
    (
        query,
        key_cache,
        value_cache,
        _,
        _,
        _,
        output,
        cu_query_lens,
        kv_lens,
        max_query_len,
        max_kv_len,
        scale,
        window_size,
        block_tables,
        _,
        _,
        _,
        _,
        _,
        _,
    ) = generate_data(
        seq_lens=seq_lens,
        block_size=1,
        head_size=head_size,
        num_heads=num_heads,
        sliding_window=sliding_window,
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
        q_descale=None,
        k_descale=None,
        v_descale=None,
    )

    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
        out_dtype=torch.bfloat16,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
    )

    tol_err_ratio = 0.01
    assert (
        checkAllclose(
            output,
            ref_output.to(torch.bfloat16),
            atol=1.5e-2,
            rtol=1e-2,
            tol_err_ratio=tol_err_ratio,
            msg="unified_attn decode output",
        )
        <= tol_err_ratio
    )


@torch.inference_mode()
def test_triton_unified_attn_3d_long_kv() -> None:
    """Verify the Kimi-K3 DSpark draft shape with a 1M graph bound and 20K live KV."""
    if DEVICE_ARCH not in ("gfx942", "gfx950", "gfx1250"):
        pytest.skip(f"skip {DEVICE_ARCH}")
    torch.cuda.empty_cache()
    seq_lens = [(4, 20000), (4, 9000), (4, 300), (4, 13000)]
    (
        query,
        key_cache,
        value_cache,
        _,
        _,
        _,
        output,
        cu_query_lens,
        kv_lens,
        max_query_len,
        _,
        scale,
        window_size,
        block_tables,
        _,
        _,
        q_descale,
        k_descale,
        v_descale,
        _,
    ) = generate_data(
        seq_lens=seq_lens,
        num_blocks=1024,
        block_size=128,
        head_size=64,
        num_heads=(8, 2),
        q_dtype=torch.bfloat16,
        kv_dtype=e4m3_dtype,
        out_dtype=torch.bfloat16,
    )

    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=cu_query_lens,
        seqused_k=kv_lens,
        max_seqlen_q=max_query_len,
        max_seqlen_k=1 << 20,
        softmax_scale=scale,
        causal=True,
        window_size=window_size,
        block_table=block_tables,
        softcap=0,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
    )

    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=[x[0] for x in seq_lens],
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
        out_dtype=torch.bfloat16,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
    )

    _assert_request_rel_l2(output, ref_output, seq_lens)


def _length_aware_seq_lens(batch: str, query_len: int):
    if batch in ("skewed", "skewed_300", "skewed_empty"):
        # one long request among short ones, as a long-context draft batch; 300
        # requests take more than one step over seq_lens in the kernels
        rng = random.Random(7)
        short = [
            rng.randint(200, 3000) for _ in range(299 if batch == "skewed_300" else 31)
        ]
        if batch == "skewed_empty":
            # padded slots of a CUDA graph batch have no KV
            short = [0 if i % 8 == 0 else kv for i, kv in enumerate(short)]
        return [(query_len, 120_000)] + [(query_len, kv) for kv in short]
    if batch == "single_8k":
        return [(query_len, 8192)]
    if batch == "short_empty":
        return [(query_len, 1024)] * 7 + [(query_len, 0)]
    return [(query_len, 8192)] * 32


def _length_aware_pages(page_counts):
    """Return a KV cache size and block table with only the pages each request uses.

    Each request gets its own random pages, so skewed_300 does not need ~37 GB of K/V.
    """
    num_blocks = sum(page_counts) + 64  # spare pages no request owns
    rng = torch.Generator(device="cuda").manual_seed(0)
    block_tables = torch.randint(
        num_blocks,
        (len(page_counts), max(page_counts)),
        generator=rng,
        dtype=torch.int32,
        device="cuda",
    )
    counts = torch.tensor(page_counts, device="cuda")
    owned = torch.arange(block_tables.shape[1], device="cuda") < counts[:, None]
    pages = torch.randperm(num_blocks, generator=rng, device="cuda")
    block_tables[owned] = pages[: sum(page_counts)].to(torch.int32)
    return num_blocks, block_tables


@pytest.mark.parametrize(
    "batch, num_heads, max_query_len, option, seqused_k_dtype, captured_max_seqlen_k",
    [
        pytest.param("skewed", (8, 2), 1, None, torch.int32, False, id="decode-head"),
        pytest.param(
            "skewed", (8, 1), 1, "sinks", torch.int32, False, id="gqa8-fallback"
        ),
        pytest.param(
            "short_empty", (8, 2), 1, None, torch.int32, True, id="short-table"
        ),
        pytest.param(
            "single_8k", (64, 64), 1, None, torch.int32, True, id="single-row"
        ),
        pytest.param(
            "skewed_300", (8, 2), 2, None, torch.int32, False, id="verify-two-blocks"
        ),
        pytest.param(
            "skewed_empty", (8, 2), 4, None, torch.int64, True, id="verify-empty-int64"
        ),
        pytest.param(
            "uniform", (8, 2), 8, None, torch.int32, False, id="verify-full-query-block"
        ),
    ]
    + [
        pytest.param(
            "skewed", (8, 2), 4, option, torch.int32, False, id=f"verify-{option}"
        )
        for option in ("shuffled_kv_cache", "softcap", "qq_bias", "sinks")
    ],
)
@torch.inference_mode()
def test_triton_unified_attn_3d_length_aware_split(
    batch: str,
    num_heads: tuple[int, int],
    max_query_len: int,
    option: str | None,
    seqused_k_dtype: torch.dtype,
    captured_max_seqlen_k: bool,
) -> None:
    """Compare decode and verify with the real KV maximum or a 1M upper bound."""
    if DEVICE_ARCH not in ("gfx942", "gfx950"):
        pytest.skip(f"skip {DEVICE_ARCH}")
    if batch.endswith("_empty") and DEVICE_ARCH != "gfx950":
        pytest.skip("zero-length padded rows require the gfx950 split kernels")
    _check_split_outputs(
        _length_aware_seq_lens(batch, max_query_len),
        num_heads,
        option,
        seqused_k_dtype,
        captured_max_seqlen_k,
        pad_table=batch == "single_8k",
    )


@pytest.mark.skipif(DEVICE_ARCH != "gfx950", reason="requires gfx950")
@pytest.mark.parametrize(
    "num_seqs, overrides",
    [
        pytest.param(17, {16: 120_017}, id="partial-group-tail"),
        pytest.param(32, {1: 32_769, 2: 120_017}, id="multiple-candidates"),
        pytest.param(64, {1: 65_536, 32: 32_768, 33: 65_537}, id="group-thresholds"),
    ],
)
@torch.inference_mode()
def test_triton_unified_attn_3d_length_aware_decode(
    num_seqs: int, overrides: dict[int, int]
) -> None:
    """Check the last partial group and the outlier thresholds in adjacent groups."""
    lengths = [1 + (row * 7919) % 3000 for row in range(num_seqs)]
    lengths[0] = 0
    for row, length in overrides.items():
        lengths[row] = length
    _check_split_outputs(
        [(1, length) for length in lengths],
        (8, 2),
        None,
        torch.int64,
        True,
        pad_table=True,
    )


@torch.inference_mode()
def test_triton_unified_attn_3d_length_aware_masked_segments() -> None:
    """A long request's first merge blocks have only -inf maxima and its last segment's
    finite maximum is far below 0. The merge must keep it, not output 0."""
    kv_lens, query_len, block_size = [120000] + [256] * 7, 4, 128
    heads, kv_heads, head_size, num_seqs = 8, 2, 64, len(kv_lens)
    pages = triton.cdiv(max(kv_lens), block_size)
    q = torch.ones(
        num_seqs * query_len, heads, head_size, dtype=torch.bfloat16, device="cuda"
    )
    shape = (pages, block_size, kv_heads, head_size)
    k = torch.full(shape, -1.0, dtype=torch.float32, device="cuda").to(e4m3_dtype)
    v = torch.ones(shape, dtype=torch.float32, device="cuda").to(e4m3_dtype)
    one = torch.ones(1, dtype=torch.float32, device="cuda")
    out = torch.full_like(q, float("nan"))
    int32 = {"dtype": torch.int32, "device": "cuda"}
    unified_attention(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=torch.arange(num_seqs + 1, **int32) * query_len,
        seqused_k=torch.tensor(kv_lens, **int32),
        max_seqlen_q=query_len,
        max_seqlen_k=max(kv_lens),
        softmax_scale=2.0,  # each score is -64 * 2 = -128 before the ALiBi bias
        causal=True,
        window_size=(-1, -1),
        block_table=torch.arange(pages, **int32).repeat(num_seqs, 1),
        softcap=0,
        q_descale=None,
        k_descale=one,
        v_descale=one,
        # -1e37 per key of distance: all but the nearest ~34 keys score -inf
        alibi_slopes=torch.full((heads,), 1e37, dtype=torch.float32, device="cuda"),
        backend="triton",
    )
    # every value is 1, so any weighting of the visible keys gives 1
    torch.testing.assert_close(out, torch.ones_like(out))


def _check_split_outputs(
    seq_lens, num_heads, option, seqused_k_dtype, captured_max_seqlen_k, pad_table=False
):
    torch.cuda.empty_cache()
    block_size = 128
    max_query_len = max(query_len for query_len, _ in seq_lens)
    num_blocks, block_tables = _length_aware_pages(
        [triton.cdiv(kv, block_size) for _, kv in seq_lens]
    )
    if pad_table:
        block_tables = torch.nn.functional.pad(
            block_tables, (0, (1 << 20) // block_size - block_tables.shape[1])
        )
    shuffled_kv_cache = option == "shuffled_kv_cache"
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
        max_seqlen_q,
        max_kv_len,
        scale,
        window_size,
        _,  # block_tables come from _length_aware_pages
        _,
        _,
        q_descale,
        k_descale,
        v_descale,
        _,
    ) = generate_data(
        seq_lens=seq_lens,
        num_blocks=num_blocks,
        block_size=block_size,
        head_size=64,
        num_heads=num_heads,
        q_dtype=torch.bfloat16,
        kv_dtype=e4m3_dtype,
        out_dtype=torch.bfloat16,
        shuffled_kv_cache=shuffled_kv_cache,
    )
    # +10 puts exp(sink) near the 120K score sum, so each request moves >=24%
    sinks = sinks + 10.0 if option == "sinks" else None
    # the scores here are ~0.1; a cap of 0.1 moves each request ~5%, past the bound
    soft_cap = 0.1 if option == "softcap" else None
    qq_bias = None
    if option == "qq_bias":
        qq_bias = torch.randn(
            max_query_len, max_query_len, dtype=torch.float32, device="cuda"
        )

    output.fill_(float("nan"))  # the reduce must write every row
    unified_attention(
        q=query,
        k=maybe_shuffled_key_cache,
        v=maybe_shuffled_value_cache,
        out=output,
        cu_seqlens_q=cu_query_lens,
        seqused_k=kv_lens.to(seqused_k_dtype),
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=1 << 20 if captured_max_seqlen_k else max_kv_len,
        backend="triton",
        softmax_scale=scale,
        causal=True,
        window_size=window_size,
        block_table=block_tables,
        softcap=soft_cap or 0,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        sinks=sinks,
        qq_bias=qq_bias,
        shuffled_kv_cache=shuffled_kv_cache,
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
        soft_cap=soft_cap,
        sinks=sinks,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        qq_bias=qq_bias,
    )

    # a dropped or doubly merged segment moves it far past the bound
    _assert_request_rel_l2(output, ref_output, seq_lens)


@pytest.mark.parametrize(
    "seq_lens",
    [
        [(512, 512)],
        # crosses Q_GEQ_1024 so the large-prefill composite entries are hit
        [(1234, 1234)],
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
    backend: str | None,  # "triton" | "gluon" | None: the arch default
    v_head_size: int | None = None,
) -> None:
    v_head_size = head_size if v_head_size is None else v_head_size
    if backend == "gluon" and not _is_gluon_available():
        pytest.skip(f"skip gluon backend, not available on {DEVICE_ARCH}")
    use_gluon_2d = is_2d_gluon_available(
        SimpleNamespace(
            q_dtype=q_dtype,
            kv_cache_dtype=kv_dtype,
            v_cache_dtype=kv_dtype,
            softcap=soft_cap,
            use_qq_bias=False,
            use_alibi_slopes=False,
            head_size=head_size,
            head_size_v=v_head_size,
            shuffled_kv_cache=shuffled_kv_cache,
            block_size=block_size,
            k_width=16 // kv_dtype.itemsize,
            num_queries_per_kv=num_heads[0] // num_heads[1],
        ),
        backend,
    )
    torch.manual_seed(0)
    # the 1234-token prefill arm only needs the default block-table size;
    # the 32768-block variant would allocate a >250 GB fp32 KV cache
    if max(q for q, _ in seq_lens) > 1024 and num_blocks > 2048:
        pytest.skip("large-prefill shape only runs with the default block count")
    if shuffled_kv_cache and not use_gluon_2d:
        if DEVICE_ARCH in ("gfx942", "gfx950") and backend == "triton":
            # fp8 pages below 32 are a layout constraint of the shuffled
            # path (asserted upstream of the kernel)
            if kv_dtype == e4m3_dtype and q_dtype == e4m3_dtype and block_size < 32:
                pytest.skip("A8W8 shuffled KV cache requires block_size >= 32")
            # the shuffled Triton kernels pin TILE_SIZE to the page; at page 64
            # the stage-2 bf16 d512 prefill entry below Q_GEQ_1024 exceeds the
            # 64 KiB LDS, and the Triton compiler rejects it at launch
            oversize = (
                DEVICE_ARCH == "gfx942"
                and kv_dtype == torch.bfloat16
                and head_size == 512
                and block_size == 64
                and 1 < max(q for q, _ in seq_lens) < 1024
            )
            if oversize:
                pytest.xfail(
                    f"shuffled {kv_dtype} d{head_size} page {block_size} "
                    "exceeds LDS at compile time with the current table"
                )
        else:
            pytest.skip("skip shuffled_kv_cache, 2d gluon not available")
    # shuffle_kv_cache only defines the bf16 and fp8 layouts
    if shuffled_kv_cache and kv_dtype == torch.float16:
        pytest.skip("skip shuffled_kv_cache, fp16 shuffled layout not supported")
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
        v_head_size=v_head_size,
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


def ref_paged_attn_chunked(
    query: torch.Tensor,
    query_lens: list[int],
    kv_lens: list[int],
    block_tables: torch.Tensor,
    q_chunk: int = 128,
    **kwargs,
) -> torch.Tensor:
    """ref_paged_attn over chunks of query rows.

    A long prefill needs a [heads, q, kv] fp32 score tensor of tens of GB in one
    call. Rows [s, e) of a sequence see the keys of a sequence with e - s queries
    and kv_len - q_len + e keys, so each chunk is one smaller call.
    """
    outputs = []
    start = 0
    for i, (q_len, kv_len) in enumerate(zip(query_lens, kv_lens)):
        for s in range(0, q_len, q_chunk):
            e = min(s + q_chunk, q_len)
            outputs.append(
                ref_paged_attn(
                    query=query[start + s : start + e],
                    query_lens=[e - s],
                    kv_lens=[kv_len - q_len + e],
                    block_tables=block_tables[i : i + 1],
                    **kwargs,
                )
            )
        start += q_len
    return torch.cat(outputs)


# gpt-oss-120b long-context prefill: 64 query heads, 8 KV heads, head size 64.
# max_seqlen_q >= 9216 with an fp8 plain (not shuffled) KV cache selects the
# Q_GEQ_9216 gfx1250 Gluon entry. The query lengths are not multiples of the
# 256-row block, and the KV lengths are not multiples of the page, so the tail
# masks run.
_GPTOSS_SEQ_LENS = {
    "q9216_k9216": [(9216, 9216)],
    "q9300_k9300": [(9300, 9300)],
    "q16384_k49999": [(16384, 49999)],
    "q9216_k70000": [(9216, 70000)],
    "two_seqs": [(9216, 20000), (9500, 30001)],
}
# (seq_lens name, sliding_window, quant, shuffled_kv_cache, use_sinks)
_GPTOSS_CASES = [
    # fp8 Q/K/V full attention, plain KV cache: the LOOP_VARIANT 3 entry
    *[(name, None, "fp8", False, True) for name in _GPTOSS_SEQ_LENS],
    # the same entry without sinks
    ("q9300_k9300", None, "fp8", False, False),
    ("q16384_k49999", None, "fp8", False, False),
    # bf16 full attention: the old entry
    ("q9300_k9300", None, "bf16", True, True),
    ("q16384_k49999", None, "bf16", True, True),
    # gpt-oss sliding-window layers
    ("q9300_k9300", 128, "fp8", True, True),
    ("q9216_k70000", 128, "fp8", True, True),
    ("q9300_k9300", 128, "bf16", True, True),
]


@pytest.mark.parametrize(
    "seq_lens_name, sliding_window, quant, shuffled_kv_cache, use_sinks",
    [
        pytest.param(
            *case,
            id=(
                f"{case[0]}-sw{case[1]}-{case[2]}-"
                f"{'shuf' if case[3] else 'noshuf'}-{'sinks' if case[4] else 'nosinks'}"
            ),
        )
        for case in _GPTOSS_CASES
    ],
)
@torch.inference_mode()
def test_triton_unified_attn_gptoss_long_prefill(
    seq_lens_name: str,
    sliding_window: int | None,
    quant: str,
    shuffled_kv_cache: bool,
    use_sinks: bool,
) -> None:
    if DEVICE_ARCH not in ("gfx1250", "gfx1250-strict"):
        pytest.skip(
            f"gpt-oss long-context prefill configs are gfx1250 only: {DEVICE_ARCH}"
        )
    seq_lens = _GPTOSS_SEQ_LENS[seq_lens_name]
    num_heads = (64, 8)
    head_size = 64
    block_size = 64
    is_fp8 = quant == "fp8"
    q_dtype = kv_dtype = e4m3_dtype if is_fp8 else torch.bfloat16
    out_dtype = torch.bfloat16

    use_gluon_2d = is_2d_gluon_available(
        SimpleNamespace(
            q_dtype=q_dtype,
            kv_cache_dtype=kv_dtype,
            v_cache_dtype=kv_dtype,
            softcap=0,
            use_qq_bias=False,
            use_alibi_slopes=False,
            head_size=head_size,
            head_size_v=head_size,
            shuffled_kv_cache=shuffled_kv_cache,
            block_size=block_size,
            k_width=16 // kv_dtype.itemsize,
        ),
        "gluon",
    )
    if not use_gluon_2d:
        pytest.skip("2d gluon kernel not available for this configuration")

    torch.cuda.empty_cache()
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
        *_,
    ) = generate_data(
        seq_lens=seq_lens,
        num_blocks=2048,
        block_size=block_size,
        head_size=head_size,
        num_heads=num_heads,
        sliding_window=sliding_window,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        out_dtype=out_dtype,
        shuffled_kv_cache=shuffled_kv_cache,
        use_q_descale=False,
        use_kv_descale=False,
        # V with a non-zero mean gives an output of order 1. With a zero mean a
        # long context averages the output to about 0.01 and no tolerance can
        # tell a wrong output from a right one.
        v_mean=1.0,
        device="cuda",
    )
    assert max_query_len >= 9216

    q_descale = k_descale = v_descale = None
    if is_fp8:
        # Fixed descales near 1. A random descale in [1e-4, 1] scales the output down to the tolerance.
        q_descale = torch.tensor([0.9], dtype=torch.float32, device="cuda")
        k_descale = torch.tensor([1.1], dtype=torch.float32, device="cuda")
        v_descale = torch.tensor([0.8], dtype=torch.float32, device="cuda")

    # The sink must carry weight against thousands of keys. Then a wrong scale
    # of the sink term in the softmax denominator changes the output.
    visible_keys = sliding_window or min(kv for _, kv in seq_lens)
    sinks = sinks + math.log(visible_keys) if use_sinks else None

    # Unwritten rows must fail the comparison.
    output.fill_(float("nan"))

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
        shuffled_kv_cache=shuffled_kv_cache,
        backend="gluon",
    )

    ref_output = ref_paged_attn_chunked(
        query=query,
        query_lens=[q for q, _ in seq_lens],
        kv_lens=[kv for _, kv in seq_lens],
        block_tables=block_tables,
        key_cache=key_cache_orig,
        value_cache=value_cache_orig,
        scale=scale,
        out_dtype=out_dtype,
        sliding_window=sliding_window,
        sinks=sinks,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
    )

    # The tolerance is absolute. The output is of order 1 (see v_mean), so a
    # relative tolerance would only loosen it near zero.
    atol = 1e-1 if is_fp8 else 3e-2
    output = output.to(torch.float32)
    ref_output = ref_output.to(torch.float32)
    max_diff = torch.max(torch.abs(output - ref_output)).item()
    assert not torch.isnan(output).any(), "kernel left output rows unwritten"
    torch.testing.assert_close(
        output,
        ref_output,
        atol=atol,
        rtol=0,
        msg=lambda m: f"max abs diff {max_diff}, atol {atol}: {m}",
    )


# Query lengths that leave padded rows in the last query block (BLOCK_Q of 2/4/8),
# on the 3D split-KV path (long KV) and the 2D path (KV <= 512).
@pytest.mark.parametrize(
    "num_heads, query_len, kv_len",
    [
        ((32, 8), 3, 4096),
        ((32, 8), 4, 4096),
        ((16, 1), 3, 4096),
        ((32, 8), 3, 256),
        ((32, 8), 5, 256),
    ],
)
@torch.inference_mode()
def test_triton_unified_attn_qq_bias_padded_query_rows(
    num_heads: tuple[int, int], query_len: int, kv_len: int
) -> None:
    if DEVICE_ARCH in ("gfx1250", "gfx1250-strict"):
        pytest.skip("gfx1250 Gluon kernel does not mask padded qq_bias rows")
    seq_lens = [(query_len, kv_len)] * 2
    (
        query,
        key_cache_orig,
        value_cache_orig,
        key_cache,
        value_cache,
        _sinks,
        output,
        cu_query_lens,
        kv_lens,
        max_query_len,
        max_kv_len,
        scale,
        window_size,
        block_tables,
        *_,
    ) = generate_data(
        seq_lens=seq_lens,
        num_blocks=2048,
        block_size=16,
        head_size=128,
        num_heads=num_heads,
        device="cuda",
    )
    qq_bias = torch.randn(query_len, query_len, dtype=torch.float32, device="cuda")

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
        qq_bias=qq_bias,
        backend="triton",
    )

    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache_orig,
        value_cache=value_cache_orig,
        query_lens=[x[0] for x in seq_lens],
        kv_lens=[x[1] for x in seq_lens],
        block_tables=block_tables,
        scale=scale,
        out_dtype=output.dtype,
        qq_bias=qq_bias,
    )
    torch.testing.assert_close(
        output.to(torch.float32), ref_output.to(torch.float32), atol=1.5e-2, rtol=1e-2
    )


@pytest.mark.parametrize("seq_lens", [[(448, 1344)], [(400, 1200)]])
@torch.inference_mode()
def test_triton_unified_attn_3d_padded_query_rows_deterministic(
    seq_lens: list[tuple[int, int]],
) -> None:
    """Split-KV prefill gives the same output on each run. With 3 query heads
    for each KV head, BLOCK_M has rows past BLOCK_Q tokens. These rows must not
    store the segment stats of the next q block."""
    (
        query,
        _key_cache_orig,
        _value_cache_orig,
        key_cache,
        value_cache,
        _sinks,
        output,
        cu_query_lens,
        kv_lens,
        max_query_len,
        max_kv_len,
        scale,
        window_size,
        block_tables,
        *_,
    ) = generate_data(
        seq_lens=seq_lens,
        num_blocks=64,
        block_size=64,
        head_size=64,
        num_heads=(12, 4),
        device="cuda",
    )

    def run() -> torch.Tensor:
        out = torch.empty_like(output)
        unified_attention(
            q=query,
            k=key_cache,
            v=value_cache,
            out=out,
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
            backend="triton",
        )
        return out

    expected = run()
    for _ in range(20):
        assert torch.equal(run(), expected)


@pytest.mark.parametrize(
    "seq_lens, num_heads, block_size, sliding_window",
    [
        ([(4, 3000), (8, 40000), (1, 9000)], (16, 2), 16, 2048),
        ([(8, 8704)], (16, 2), 128, 2048),
        ([(8, 582), (1, 582)], (16, 2), 64, 512),
        ([(1, 8704)] * 4, (16, 2), 16, 2048),
        ([(128, 1100)], (32, 32), 64, 1024),
        ([(17, 1100)], (32, 32), 64, 1024),
    ],
)
@torch.inference_mode()
def test_triton_unified_attn_sw_verify_split(
    seq_lens, num_heads, block_size, sliding_window
):
    if DEVICE_ARCH != "gfx950" or not _is_gluon_available():
        pytest.skip("gfx950 gluon split dispatch")
    query_lens = [q for q, _ in seq_lens]
    kv_lens = [kv for _, kv in seq_lens]
    max_q = max(query_lens)
    q, k, v, _, _, sinks, out, cu_q, kv_lens_t, _, max_k, scale, window, table = (
        generate_data(
            seq_lens,
            num_blocks=len(seq_lens) * -(-max(kv_lens) // block_size),
            block_size=block_size,
            num_heads=num_heads,
            sliding_window=sliding_window,
        )[:14]
    )
    sinks = sinks + 8.0
    ref = ref_paged_attn(
        q,
        k,
        v,
        query_lens,
        kv_lens,
        table,
        scale,
        torch.bfloat16,
        sliding_window,
        sinks=sinks,
    ).float()

    first = [max(0, kv - ql - sliding_window + 1) // block_size for ql, kv in seq_lens]
    width = (sliding_window + max_q + block_size - 2) // block_size + 1
    index = torch.tensor(first, device="cuda")[:, None] + torch.arange(
        width, device="cuda"
    )
    trimmed_lens = [kv - fb * block_size for kv, fb in zip(kv_lens, first)]
    assert max(trimmed_lens) <= sliding_window + max_q + block_size - 2

    for block_table, lens, max_seqlen_k in [
        (table, kv_lens_t, max_k),
        (
            table.gather(1, index.clamp(max=table.shape[1] - 1)),
            torch.tensor(trimmed_lens, dtype=torch.int32, device="cuda"),
            max(trimmed_lens),
        ),
    ]:
        out = torch.empty_like(out)
        unified_attention(
            q=q,
            k=k,
            v=v,
            out=out,
            cu_seqlens_q=cu_q,
            max_seqlen_q=max_q,
            seqused_k=lens,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=scale,
            causal=True,
            window_size=window,
            block_table=block_table,
            softcap=0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            sinks=sinks,
        )
        torch.testing.assert_close(out.float(), ref, atol=1.5e-2, rtol=1e-2)


@pytest.mark.parametrize("num_segments", [2, 16])
@torch.inference_mode()
def test_triton_unified_attn_split_masked_row(num_segments, monkeypatch):
    """Key 64 is seen only by query 1; all logits are -128, so the output is all 1."""
    module = sys.modules[unified_attention.__module__]
    monkeypatch.setattr(module, "use_2d_kernel", lambda params, backend="triton": False)
    monkeypatch.setattr(
        module, "_split_launch_config", lambda config: (num_segments, 64)
    )
    head_size, block_size, query_len, seq_len = 64, 16, 2, 65
    num_blocks = triton.cdiv(seq_len, block_size)
    dtype = torch.bfloat16
    query = torch.ones(query_len, 1, head_size, dtype=dtype, device="cuda")
    key_cache = torch.full(
        (num_blocks, block_size, 1, head_size), -16.0, dtype=dtype, device="cuda"
    )
    value_cache = torch.ones_like(key_cache)
    output = torch.empty_like(query)
    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=torch.tensor([0, query_len], dtype=torch.int32, device="cuda"),
        seqused_k=torch.tensor([seq_len], dtype=torch.int32, device="cuda"),
        max_seqlen_q=query_len,
        max_seqlen_k=seq_len,
        softmax_scale=head_size**-0.5,
        causal=True,
        window_size=(-1, -1),
        block_table=torch.arange(num_blocks, dtype=torch.int32, device="cuda")[None],
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        backend="triton",
    )
    torch.testing.assert_close(
        output.float(), torch.ones_like(output, dtype=torch.float)
    )


@pytest.mark.parametrize(
    "seq_lens, num_heads, block_size",
    [
        ([(8, 10246)], (16, 2), 8192),
        ([(8, 6150), (1, 6150)], (8, 1), 4096),
    ],
)
@torch.inference_mode()
def test_triton_unified_attn_sw_split_no_sinks(seq_lens, num_heads, block_size):
    # a page much longer than a tile leaves 32+ empty leading segments, a whole
    # reduce chunk at head 256, which without sinks has no finite max
    if DEVICE_ARCH != "gfx950" or not _is_gluon_available():
        pytest.skip("gfx950 gluon split dispatch")

    sliding_window = 2048
    query_lens = [q for q, _ in seq_lens]
    kv_lens = [kv for _, kv in seq_lens]
    q, k, v, _, _, _, out, cu_q, kv_lens_t, max_q, max_k, scale, window, table = (
        generate_data(
            seq_lens,
            num_blocks=len(seq_lens) * -(-max(kv_lens) // block_size),
            block_size=block_size,
            head_size=256,
            num_heads=num_heads,
            sliding_window=sliding_window,
        )[:14]
    )
    ref = ref_paged_attn(
        q, k, v, query_lens, kv_lens, table, scale, torch.bfloat16, sliding_window
    ).float()

    unified_attention(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=cu_q,
        max_seqlen_q=max_q,
        seqused_k=kv_lens_t,
        max_seqlen_k=max_k,
        softmax_scale=scale,
        causal=True,
        window_size=window,
        block_table=table,
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
    )
    torch.testing.assert_close(out.float(), ref, atol=1.5e-2, rtol=1e-2)


def _skip_non_causal_non_uniform_decode_on_gfx1250(
    seq_lens: list[tuple[int, int]],
) -> None:
    uniform_decode = all(q == 1 for q, _ in seq_lens)
    if not uniform_decode and DEVICE_ARCH in ("gfx1250", "gfx1250-strict"):
        pytest.skip(
            "non-causal calls other than uniform decode raise on gfx1250 (not validated)"
        )


@pytest.mark.parametrize(
    "seq_lens",
    [
        # verify (3D split-KV): unaligned query_len, long KV, and a short request
        # where a causal result is far off
        [(5, 1328), (5, 37), (5, 8192)],
        # prefill (2D path, max_seqlen_k <= 512)
        [(512, 512)],
        # mixed decode, verify, and prefill with non-tile-aligned lengths
        [(1, 15), (12, 133), (567, 600), (34, 345), (777, 777)],
        # decode (ALL_DECODE=True)
        [(1, 1328), (1, 523), (1, 2011)],
    ],
    ids=["verify", "prefill", "mixed", "decode"],
)
@pytest.mark.parametrize(
    "q_dtype, kv_dtype, use_q_descale, use_kv_descale",
    [
        (torch.bfloat16, torch.bfloat16, False, False),
        (torch.bfloat16, e4m3_dtype, False, True),
        (e4m3_dtype, e4m3_dtype, True, True),
    ],
    ids=["bf16", "bf16_fp8kv", "fp8"],
)
@torch.inference_mode()
def test_unified_attn_non_causal(
    seq_lens: list[tuple[int, int]],
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    use_q_descale: bool,
    use_kv_descale: bool,
) -> None:
    """With causal=False every query token attends to all keys of its sequence."""
    _skip_non_causal_non_uniform_decode_on_gfx1250(seq_lens)
    _run_non_causal_case(
        seq_lens=seq_lens,
        num_heads=(8, 2),
        head_size=64,
        block_size=128,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        use_q_descale=use_q_descale,
        use_kv_descale=use_kv_descale,
        wrapper_fn=unified_attention,
    )


def _run_non_causal_case(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    block_size: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    use_q_descale: bool,
    use_kv_descale: bool,
    wrapper_fn,
    window_size: tuple[int, int] | None = None,
    soft_cap: float | None = None,
    use_sinks: bool = False,
    shuffled_kv_cache: bool = False,
) -> None:
    """Run one non-causal attention case through wrapper_fn and check it."""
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
        default_window_size,
        block_tables,
        _maybe_quant_query,
        _query_scales,
        q_descale,
        k_descale,
        v_descale,
        _output_scale,
    ) = generate_data(
        seq_lens=seq_lens,
        num_blocks=len(seq_lens) * -(-max(kv_lens_list) // block_size),
        block_size=block_size,
        head_size=head_size,
        num_heads=num_heads,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        out_dtype=torch.bfloat16,
        shuffled_kv_cache=shuffled_kv_cache,
        use_q_descale=use_q_descale,
        use_kv_descale=use_kv_descale,
        device="cuda",
    )
    sinks = sinks if use_sinks else None

    output.fill_(float("nan"))  # the kernels must write every row
    wrapper_fn(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=cu_query_lens,
        seqused_k=kv_lens,
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_kv_len,
        softmax_scale=scale,
        causal=False,
        window_size=default_window_size if window_size is None else window_size,
        block_table=block_tables,
        softcap=soft_cap if soft_cap is not None else 0,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        sinks=sinks,
        shuffled_kv_cache=shuffled_kv_cache,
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
        soft_cap=soft_cap,
        sinks=sinks,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        causal=0,
    )

    atol, rtol = 1.5e-2, 1e-2
    if kv_dtype.itemsize == 1 or q_dtype.itemsize == 1:
        atol, rtol = 1.5e-1, 1.5e-1
    torch.testing.assert_close(
        output.to(torch.float32), ref_output.to(torch.float32), atol=atol, rtol=rtol
    )
    # A query that misses a few of thousands of keys stays inside the elementwise
    # tolerance, so also bound each request's relative L2 error. For the short
    # requests a causal result is at least 0.14 off.
    rel_bound = 5e-2 if q_dtype.itemsize == 1 else 2e-2
    _assert_request_rel_l2(output, ref_output, seq_lens, bound=rel_bound)


@pytest.mark.parametrize(
    "seq_lens, kv_dtype, use_kv_descale, soft_cap, use_sinks, shuffled_kv_cache",
    [
        # 3D split-KV verify with bf16 and fp8 KV; logits are ~N(0, 1), so cap=2.0 bends them
        ([(4, 8704)] * 3 + [(4, 40)], torch.bfloat16, False, 2.0, True, False),
        ([(4, 8704)] * 3 + [(4, 40)], e4m3_dtype, True, 2.0, True, True),
        # 2D path (max_seqlen_k <= 512) with sinks, shuffled KV, and softcap
        (
            [(1, 15), (12, 133), (100, 345), (512, 512)],
            torch.bfloat16,
            False,
            None,
            True,
            True,
        ),
        (
            [(1, 15), (12, 133), (100, 345), (512, 512)],
            e4m3_dtype,
            True,
            2.0,
            False,
            False,
        ),
    ],
    ids=[
        "3d_bf16_softcap_sinks",
        "3d_fp8_softcap_sinks_shuffled",
        "2d_bf16_sinks_shuffled",
        "2d_fp8_softcap",
    ],
)
@torch.inference_mode()
def test_unified_attn_non_causal_features(
    seq_lens: list[tuple[int, int]],
    kv_dtype: torch.dtype,
    use_kv_descale: bool,
    soft_cap: float | None,
    use_sinks: bool,
    shuffled_kv_cache: bool,
) -> None:
    """Non-causal attention supports sinks, softcap, and a shuffled KV cache."""
    _skip_non_causal_non_uniform_decode_on_gfx1250(seq_lens)
    _run_non_causal_case(
        seq_lens=seq_lens,
        num_heads=(8, 2),
        head_size=64,
        block_size=128,
        q_dtype=torch.bfloat16,
        kv_dtype=kv_dtype,
        use_q_descale=False,
        use_kv_descale=use_kv_descale,
        wrapper_fn=unified_attention,
        soft_cap=soft_cap,
        use_sinks=use_sinks,
        shuffled_kv_cache=shuffled_kv_cache,
    )


@pytest.mark.parametrize(
    "seq_lens",
    [
        [(0, 64), (1, 64)],
        [(0, 1024), (1, 1024)],
    ],
    ids=["2d_empty_query_seq", "3d_empty_query_seq"],
)
@torch.inference_mode()
def test_unified_attn_non_causal_ragged_decode(
    seq_lens: list[tuple[int, int]],
) -> None:
    """Ragged non-causal decode with zero-query sequences stays on the varlen path."""
    _skip_non_causal_non_uniform_decode_on_gfx1250(seq_lens)
    _run_non_causal_case(
        seq_lens=seq_lens,
        num_heads=(8, 2),
        head_size=64,
        block_size=128,
        q_dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        use_q_descale=False,
        use_kv_descale=False,
        wrapper_fn=unified_attention,
    )


@pytest.mark.skipif(
    DEVICE_ARCH not in ("gfx950", "gfx942"),
    reason="deterministic decode is verified on gfx950 and gfx942 only",
)
@torch.inference_mode()
def test_unified_attn_non_causal_deterministic_batch_invariance() -> None:
    """Deterministic non-causal decode is bitwise identical for [1] and [0, 1], also
    with backend="gluon" on gfx942, which has no Gluon kernels."""
    block_size = 128
    seq_lens = [(0, 256), (1, 256)]
    (
        query,
        key_cache_orig,
        value_cache_orig,
        key_cache,
        value_cache,
        _sinks,
        out_ragged,
        cu_q_ragged,
        kv_lens_ragged,
        _max_q,
        max_kv_len,
        scale,
        window_size,
        block_tables_ragged,
        _maybe_quant_query,
        _query_scales,
        q_descale,
        k_descale,
        v_descale,
        _output_scale,
    ) = generate_data(
        seq_lens=seq_lens,
        num_blocks=len(seq_lens) * -(-256 // block_size),
        block_size=block_size,
        head_size=64,
        num_heads=(8, 2),
        q_dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        use_q_descale=False,
        use_kv_descale=False,
        device="cuda",
    )
    out_single = torch.full_like(out_ragged, float("nan"))
    out_ragged.fill_(float("nan"))

    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=out_single,
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
        seqused_k=kv_lens_ragged[1:].contiguous(),
        max_seqlen_q=1,
        max_seqlen_k=max_kv_len,
        softmax_scale=scale,
        causal=False,
        window_size=window_size,
        block_table=block_tables_ragged[1:].contiguous(),
        softcap=0,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        deterministic=True,
        backend="gluon",
    )
    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=out_ragged,
        cu_seqlens_q=cu_q_ragged,
        seqused_k=kv_lens_ragged,
        max_seqlen_q=1,
        max_seqlen_k=max_kv_len,
        softmax_scale=scale,
        causal=False,
        window_size=window_size,
        block_table=block_tables_ragged,
        softcap=0,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        deterministic=True,
        backend="gluon",
    )
    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache_orig,
        value_cache=value_cache_orig,
        query_lens=[0, 1],
        kv_lens=[256, 256],
        block_tables=block_tables_ragged,
        scale=scale,
        out_dtype=torch.bfloat16,
        causal=0,
    )
    torch.testing.assert_close(
        out_single.to(torch.float32),
        ref_output.to(torch.float32),
        atol=1.5e-2,
        rtol=1e-2,
    )
    assert torch.equal(out_single, out_ragged)


# sglang passes (sliding_window_size - 1, 0), which is (-1, 0) without a window
@pytest.mark.parametrize("query_len", [4, 1], ids=["verify", "decode"])
@pytest.mark.parametrize(
    "wrapper_fn",
    [unified_attention, public_unified_attention],
    ids=["direct", "public"],
)
@torch.inference_mode()
def test_unified_attn_non_causal_no_window(
    query_len: int,
    wrapper_fn,
) -> None:
    """Direct and public wrappers accept (-1, 0) as no-window for non-causal calls."""
    seq_lens = [(query_len, 8704)] * 3 + [(query_len, 40)]
    _skip_non_causal_non_uniform_decode_on_gfx1250(seq_lens)
    _run_non_causal_case(
        seq_lens=seq_lens,
        num_heads=(8, 2),
        head_size=64,
        block_size=128,
        q_dtype=torch.bfloat16,
        kv_dtype=e4m3_dtype,
        use_q_descale=False,
        use_kv_descale=True,
        wrapper_fn=wrapper_fn,
        window_size=(-1, 0),
    )


@pytest.mark.parametrize(
    "window_size, unsupported, match, query_len",
    [
        ((255, 0), None, "sliding window", 2),
        # decode runs on the causal kernels, but must still reject unsupported options
        ((255, 0), None, "sliding window", 1),
        ((-1, 128), None, "sliding window", 2),
        ((-1, -1), "alibi", "ALiBi", 2),
        ((-1, -1), "qq_bias", "query-query bias", 2),
        ((-1, -1), "fp4_q", "fp4 Q", 2),
        ((-1, -1), "fp4_kv", "fp4 Q or KV", 2),
        ((-1, -1), "fp4_v", "fp4 Q or KV", 2),
        ((-1, -1), "shuffled_non_pow2_head", "power-of-2 head size", 2),
    ],
    ids=[
        "left_window_verify",
        "left_window_decode",
        "right_window",
        "alibi",
        "qq_bias",
        "fp4_q",
        "fp4_kv",
        "fp4_v",
        "shuffled_non_pow2_head",
    ],
)
def test_unified_attn_non_causal_rejects_unsupported(
    window_size: tuple[int, int], unsupported: str | None, match: str, query_len: int
) -> None:
    q_dtype = torch.uint8 if unsupported == "fp4_q" else torch.bfloat16
    kv_dtype = torch.uint8 if unsupported == "fp4_kv" else torch.bfloat16
    shuffled = unsupported == "shuffled_non_pow2_head"
    head_size = 96 if shuffled else 64
    q = torch.empty(query_len, 1, head_size, dtype=q_dtype, device="cuda")
    kv = torch.empty(1, 16, 1, head_size, dtype=kv_dtype, device="cuda")
    v_dtype = torch.uint8 if unsupported == "fp4_v" else kv_dtype
    v = torch.empty(1, 16, 1, head_size, dtype=v_dtype, device="cuda")
    alibi = (
        torch.ones(1, dtype=torch.float32, device="cuda")
        if unsupported == "alibi"
        else None
    )
    qq_bias = (
        torch.zeros(query_len, query_len, dtype=torch.float32, device="cuda")
        if unsupported == "qq_bias"
        else None
    )
    with pytest.raises(ValueError, match=match):
        unified_attention(
            q=q,
            k=kv,
            v=v,
            out=torch.empty(
                query_len, 1, head_size, dtype=torch.bfloat16, device="cuda"
            ),
            cu_seqlens_q=torch.tensor([0, query_len], dtype=torch.int32, device="cuda"),
            seqused_k=torch.tensor([2], dtype=torch.int32, device="cuda"),
            max_seqlen_q=query_len,
            max_seqlen_k=2,
            softmax_scale=1.0,
            causal=False,
            window_size=window_size,
            block_table=torch.zeros(1, 1, dtype=torch.int32, device="cuda"),
            softcap=0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            alibi_slopes=alibi,
            qq_bias=qq_bias,
            shuffled_kv_cache=shuffled,
        )


@pytest.mark.parametrize("seq_lens", [[(2048, 2048)], [(1, 4096)] * 16])
@torch.inference_mode()
def test_unified_attn_gfx950_gluon_bf16_unbiased(seq_lens):
    # L sums P in fp32, so the PV MFMA must get P rounded to nearest in bf16.
    # A truncated P is low against L and makes the output too small.
    from aiter.ops.triton.attention import unified_attention as ua

    # Without the gfx950 kernel, backend="gluon" runs the Triton kernel.
    if DEVICE_ARCH != "gfx950" or ua._unified_attention_kernel_gfx950 is None:
        pytest.skip("gfx950 gluon kernel")
    query_lens = [q for q, _ in seq_lens]
    kv_lens = [kv for _, kv in seq_lens]
    q, k, v, _, _, _, out, cu_q, kv_lens_t, max_q, max_k, scale, window, table = (
        generate_data(
            seq_lens,
            num_blocks=len(seq_lens) * -(-max(kv_lens) // 64),
            block_size=64,
            head_size=128,
            num_heads=(8, 1),
        )[:14]
    )
    ref = ref_paged_attn(q, k, v, query_lens, kv_lens, table, scale, torch.float32)

    unified_attention(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=cu_q,
        max_seqlen_q=max_q,
        seqused_k=kv_lens_t,
        max_seqlen_k=max_k,
        softmax_scale=scale,
        causal=True,
        window_size=window,
        block_table=table,
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        backend="gluon",
    )
    err = out.float() - ref
    # mean signed relative error: -s for an output scaled by (1 - s)
    bias = ((err * ref.sign()).sum() / ref.abs().sum()).item()
    assert abs(bias) < 5e-4, f"bf16 output biased by {bias:.2e} against fp32"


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


# Query heads per KV head that are not a power of 2: 6 is Qwen2.5-1.5B, 7 is Qwen2.5-7B.
@pytest.mark.parametrize("num_heads", [(12, 2), (28, 4)])
@pytest.mark.parametrize("block_size", [1, 32])
@pytest.mark.parametrize(
    "seq_lens",
    [[(512, 512)], [(700, 900), (1, 130), (34, 345)]],
)
@torch.inference_mode()
def test_unified_attn_prefill_non_pow2_queries_per_kv_gfx1250(
    seq_lens: list[tuple[int, int]],
    block_size: int,
    num_heads: tuple[int, int],
    monkeypatch,
) -> None:
    """The gfx1250 2D Gluon kernel cannot compile these head counts, so a prefill
    must run on the Triton 2D kernel and match the reference."""
    if DEVICE_ARCH not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("gfx1250 Gluon kernels")
    if not _is_gluon_available():
        pytest.skip("skip gluon backend, not available")
    module = sys.modules["aiter.ops.triton.attention.unified_attention"]
    calls = []
    for name in ("_unified_attention_2d_gfx1250", "_unified_attention_2d_triton"):
        launch = getattr(module, name)

        def _spy(*args, _name=name, _launch=launch, **kwargs):
            calls.append(_name)
            return _launch(*args, **kwargs)

        monkeypatch.setattr(module, name, _spy)

    data = generate_data(
        seq_lens=seq_lens,
        num_blocks=4096,
        block_size=block_size,
        head_size=128,
        num_heads=num_heads,
    )
    query, key_cache, value_cache = data[:3]
    output, cu_query_lens, kv_lens, max_query_len, max_kv_len, scale = data[6:12]
    window_size, block_tables = data[12:14]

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
        backend="gluon",
    )
    assert calls == ["_unified_attention_2d_triton"]

    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=[x[0] for x in seq_lens],
        kv_lens=[x[1] for x in seq_lens],
        block_tables=block_tables,
        scale=scale,
        out_dtype=torch.bfloat16,
    )
    torch.testing.assert_close(
        output.to(torch.float32),
        ref_output.to(torch.float32),
        atol=1.5e-2,
        rtol=1e-2,
    )


# gfx950 gives head sizes 129-256 their own attn_2d prefill entries; 320 is the
# first size past them. The prefills are long enough to run the 2D kernel.
@pytest.mark.parametrize(
    "seq_lens",
    [[(1100, 2048)], [(1, 1500), (777, 1200), (600, 600)]],
)
@pytest.mark.parametrize("head_size", [160, 192, 256, 320])
@pytest.mark.parametrize("sliding_window", [None, 512])
@pytest.mark.parametrize(
    "q_dtype, kv_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, e4m3_dtype),
        (e4m3_dtype, e4m3_dtype),
    ],
)
@torch.inference_mode()
def test_triton_unified_attn_prefill_head_sizes(
    seq_lens: list[tuple[int, int]],
    head_size: int,
    sliding_window: int | None,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
) -> None:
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
        num_blocks=2048,
        block_size=64,
        head_size=head_size,
        num_heads=(16, 2),
        sliding_window=sliding_window,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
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
        backend="triton",
    )

    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache_orig,
        value_cache=value_cache_orig,
        query_lens=[x[0] for x in seq_lens],
        kv_lens=[x[1] for x in seq_lens],
        block_tables=block_tables,
        scale=scale,
        out_dtype=torch.bfloat16,
        sliding_window=sliding_window,
        sinks=sinks,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
    )

    atol, rtol = 1.5e-2, 1e-2
    if q_dtype != torch.bfloat16 or kv_dtype != torch.bfloat16:
        atol, rtol = 1.5e-1, 1.5e-1
    torch.testing.assert_close(
        output.to(torch.float32), ref_output.to(torch.float32), atol=atol, rtol=rtol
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


# Sequence lengths that are not a multiple of the 64-token tile, so with 16-token
# pages the last tile of each sequence overhangs its last page; 64-token pages
# take the one-page-per-tile loader. The block table is padded with 0 and block
# 0 holds NaN: the kernel must not gather K/V from block-table entries past a
# sequence's pages.
@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("dtype", [torch.bfloat16, e4m3_dtype])
@pytest.mark.parametrize("shuffled_kv_cache", [False, True])
@pytest.mark.parametrize("query_len", [1, 64])
@torch.inference_mode()
def test_unified_attn_padded_block_table_gfx950(
    block_size: int,
    dtype: torch.dtype,
    shuffled_kv_cache: bool,
    query_len: int,
) -> None:
    if DEVICE_ARCH != "gfx950" or not _is_gluon_available():
        pytest.skip("gfx950 gluon")
    seq_lens = [(query_len, kv_len) for kv_len in (66, 130, 201, 333)]
    kv_lens_list = [kv_len for _, kv_len in seq_lens]
    pages = [(kv_len + block_size - 1) // block_size for kv_len in kv_lens_list]
    (
        query,
        key_cache_orig,
        value_cache_orig,
        key_cache,
        value_cache,
        _,
        output,
        cu_query_lens,
        kv_lens,
        max_query_len,
        max_kv_len,
        scale,
        window_size,
        _,
        _,
        _,
        q_descale,
        k_descale,
        v_descale,
        _,
    ) = generate_data(
        seq_lens=seq_lens,
        num_blocks=1 + sum(pages),
        block_size=block_size,
        head_size=128,
        num_heads=(16, 2),
        q_dtype=dtype,
        kv_dtype=dtype,
        out_dtype=torch.bfloat16,
        shuffled_kv_cache=shuffled_kv_cache,
    )
    # Pages 1, 2, ... in order; block 0 only in the padding of each row.
    block_tables = torch.zeros(
        len(seq_lens), max(pages) + 4, dtype=torch.int32, device="cuda"
    )
    first = 1
    for i, n in enumerate(pages):
        block_tables[i, :n] = torch.arange(
            first, first + n, dtype=torch.int32, device="cuda"
        )
        first += n

    def run(block0_fill: float) -> torch.Tensor:
        key_cache[0] = block0_fill
        value_cache[0] = block0_fill
        out = torch.empty_like(output)
        unified_attention(
            q=query,
            k=key_cache,
            v=value_cache,
            out=out,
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
            shuffled_kv_cache=shuffled_kv_cache,
            backend="gluon",
        )
        return out

    # Bitwise, not just a NaN check: with fp8 a stale read changes the output
    # without making it NaN, by less than the fp8 tolerance.
    actual = run(float("nan"))
    assert torch.equal(actual, run(0.0)), "the kernel read block 0 past a sequence"

    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache_orig,
        value_cache=value_cache_orig,
        query_lens=[q for q, _ in seq_lens],
        kv_lens=kv_lens_list,
        block_tables=block_tables,
        scale=scale,
        out_dtype=actual.dtype,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
    ).to(torch.float32)
    actual = actual.to(torch.float32)
    if dtype.itemsize == 1:
        # As test_triton_unified_attn: fp8 with descales allows 0.5% of elements out.
        assert (
            checkAllclose(
                actual,
                ref_output,
                atol=1.5e-1,
                rtol=1.5e-1,
                tol_err_ratio=0.005,
                msg="unified_attn padded block table",
            )
            < 0.005
        )
    else:
        torch.testing.assert_close(actual, ref_output, atol=1.5e-2, rtol=1e-2)


def _run_block_table_before_unmapped_page(seq_lens, block_size, sliding_window):
    # Runs in a child process: a GPU memory fault aborts the whole process.
    from op_tests.test_batch_prefill import make_guarded_int32_tensor

    query_lens = [q for q, _ in seq_lens]
    kv_lens = [kv for _, kv in seq_lens]
    q, k, v, _, _, _, out, cu_q, kv_lens_t, max_q, max_k, scale, window, table = (
        generate_data(
            seq_lens,
            num_blocks=len(seq_lens) * -(-max(kv_lens) // block_size),
            block_size=block_size,
            head_size=128,
            num_heads=(48, 8),
            sliding_window=sliding_window,
        )[:14]
    )
    # The last sequence fills the last row, so a read past the row is a read
    # past the table, and the page after the table is not mapped.
    assert -(-kv_lens[-1] // block_size) == table.shape[1]
    guarded = make_guarded_int32_tensor(table, device=torch.cuda.current_device())
    unified_attention(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=cu_q,
        seqused_k=kv_lens_t,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        softmax_scale=scale,
        causal=True,
        window_size=window,
        block_table=guarded.view(table.shape),
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        backend="gluon",
    )
    torch.cuda.synchronize()
    ref = ref_paged_attn(
        q, k, v, query_lens, kv_lens, table, scale, torch.bfloat16, sliding_window
    )
    torch.testing.assert_close(out, ref, atol=1.5e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "seq_lens",
    [
        # speculative-decoding verify: the last sequence ends 6 tokens short of the row
        [(8, 1000), (8, 2045), (6, 4090)],
        [(512, 512), (256, 4096)],
        [(1, 1000), (1, 4096)],
    ],
)
@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("sliding_window", [None, 512])
def test_triton_unified_attn_block_table_before_unmapped_page(
    seq_lens, block_size, sliding_window
):
    # The gfx950 kernel loads block IDs two tiles ahead. The load must stay in
    # the block table also for the last row of the table.
    if DEVICE_ARCH != "gfx950" or not _is_gluon_available():
        pytest.skip("gfx950 gluon block-table prefetch")
    aiter_root = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    )
    child = (
        "import sys, torch\n"
        f"sys.path.insert(0, {aiter_root!r})\n"
        "from op_tests.triton_tests.attention.test_unified_attention import "
        "_run_block_table_before_unmapped_page as run\n"
        "with torch.inference_mode():\n"
        f"    run({seq_lens!r}, {block_size!r}, {sliding_window!r})\n"
    )
    result = run_in_subprocess(child, timeout=600)
    assert_no_gpu_memory_fault(
        result, "unified attention read past the end of the block table"
    )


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
    if DEVICE_ARCH not in ("gfx1250", "gfx1250-strict"):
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


@pytest.mark.parametrize("path", ["3d", "2d", "auto"])
@pytest.mark.parametrize("shuffled_kv_cache", [True, False])
@pytest.mark.parametrize("query_len", [4, 16, 32])
@pytest.mark.parametrize("num_heads", [(16, 2), (4, 1)])
@pytest.mark.parametrize("head_size", [128, 256])
@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("batch, num_pad", [(5, 0), (37, 3)])
@torch.inference_mode()
def test_unified_attn_equal_seqlen_q_gfx1250(
    path: str,
    shuffled_kv_cache: bool,
    query_len: int,
    num_heads: tuple[int, int],
    head_size: int,
    block_size: int,
    batch: int,
    num_pad: int,
    monkeypatch,
) -> None:
    """equal_seqlen_q=True on gfx1250: the kernels index seq i's queries at rows
    [i, i + 1) * max_seqlen_q instead of searching cu_seqlens_q. Covers one and
    several query blocks a sequence (query_len * num_queries_per_kv against
    BLOCK_M), both KV layouts, and trailing pad seqs as a DP-padded batch has
    them: no query rows behind them and seqused_k == 0, which must neither
    shift the real seqs' rows nor write past them."""
    if DEVICE_ARCH not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("gfx1250 Gluon kernels")
    if path == "3d" and not shuffled_kv_cache:
        pytest.skip("the gfx1250 3D Gluon kernel needs the shuffled KV cache")
    if path == "auto" and not shuffled_kv_cache:
        # short queries route to 3D, which without the shuffled cache is the Triton
        # 3D kernel; it misses the reference here with or without equal_seqlen_q
        pytest.skip("unshuffled short queries route to the Triton 3D kernel")
    if path != "auto":
        monkeypatch.setattr(
            sys.modules[unified_attention.__module__],
            "use_2d_kernel",
            lambda params, backend="triton": path == "2d",
        )
    rng = random.Random(batch * 1000 + query_len)
    seq_lens = [(query_len, rng.randint(query_len, 3000)) for _ in range(batch)]
    (
        query,
        key_cache_orig,
        value_cache_orig,
        key_cache,
        value_cache,
        _sinks,
        _output,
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
        shuffled_kv_cache=shuffled_kv_cache,
        device="cuda",
    )
    num_tokens = batch * query_len
    # Trailing pad seqs: cu_seqlens_q repeats the last offset, no KV, any block table.
    cu_seqlens_q = torch.cat([cu_query_lens, cu_query_lens[-1:].repeat(num_pad)])
    seqused_k = torch.cat(
        [kv_lens, torch.zeros(num_pad, dtype=kv_lens.dtype, device=kv_lens.device)]
    )
    block_table = torch.cat([block_tables, block_tables[:1].repeat(num_pad, 1)])
    # out is a view into a larger buffer: rows past the real tokens must stay intact.
    sentinel = 7.0
    out_buf = torch.full(
        (num_tokens + (num_pad + 1) * query_len, num_heads[0], head_size),
        sentinel,
        dtype=torch.bfloat16,
        device="cuda",
    )
    output = out_buf[:num_tokens]
    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=cu_seqlens_q,
        seqused_k=seqused_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_kv_len,
        softmax_scale=scale,
        causal=True,
        window_size=window_size,
        block_table=block_table,
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        sinks=None,
        shuffled_kv_cache=shuffled_kv_cache,
        equal_seqlen_q=True,
    )
    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache_orig,
        value_cache=value_cache_orig,
        query_lens=[q for q, _ in seq_lens],
        kv_lens=[k for _, k in seq_lens],
        block_tables=block_tables,
        scale=scale,
        out_dtype=torch.bfloat16,
    )
    assert not output.isnan().any()
    torch.testing.assert_close(output, ref_output, atol=1.5e-2, rtol=1e-2)
    assert (out_buf[num_tokens:] == sentinel).all(), "wrote past the real tokens"


@pytest.mark.parametrize(
    "seq_lens",
    [
        # uneven: a big chunk over a short context next to a few tokens over a long one
        # -> 3D above the program cap, with the split widened
        [(3000, 6000), (8, 20000)],
        # even and long: two 4000-token chunks over 20k contexts -> 2D, wider block/tile
        [(4000, 20000), (4000, 20000)],
        # fresh prompts: untouched by the hint
        [(2048, 2048), (1024, 1024)],
    ],
)
@pytest.mark.parametrize("with_hint", [True, False])
@torch.inference_mode()
def test_unified_attn_attn_work_gfx1250(seq_lens, with_hint: bool) -> None:
    """The optional attn_work hint (sum of q x (k - q / 2)) only steers the gfx1250
    prefill routing and config; the output must match the reference either way."""
    if DEVICE_ARCH not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("gfx1250 Gluon kernels")
    block_size, head_size, num_heads = 64, 256, (4, 1)
    (
        query,
        key_cache_orig,
        value_cache_orig,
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
        num_blocks=len(seq_lens) * (max(k for _, k in seq_lens) // block_size + 1) + 64,
        block_size=block_size,
        head_size=head_size,
        num_heads=num_heads,
        shuffled_kv_cache=True,
        device="cuda",
    )
    attn_work = int(sum(q * (k - q / 2) for q, k in seq_lens)) if with_hint else None
    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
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
        attn_work=attn_work,
    )
    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache_orig,
        value_cache=value_cache_orig,
        query_lens=[q for q, _ in seq_lens],
        kv_lens=[k for _, k in seq_lens],
        block_tables=block_tables,
        scale=scale,
        out_dtype=torch.bfloat16,
    )
    assert not output.isnan().any()
    torch.testing.assert_close(output, ref_output, atol=1.5e-2, rtol=1e-2)


def test_gfx1250_ua2d_register_store_gate() -> None:
    """The config flag is the register-store switch. Check it on any machine.

    The lookup uses the wider head, and the output dtype is not an axis, so
    those shapes follow that entry.
    """
    b, f, e, u = torch.bfloat16, torch.float16, e4m3_dtype, torch.uint8
    # name, q head, v head, G, page, q, kv, out, q len, tdm, tile
    cases = [
        ("bf16", 64, 64, 8, 64, b, b, b, 1, False, 64),
        ("fp16 q/kv", 64, 64, 8, 64, f, f, b, 1, False, 64),
        ("fp8 q/kv", 64, 64, 8, 64, e, e, b, 1, False, 128),
        ("bf16 q fp8 kv", 64, 64, 8, 64, b, e, b, 1, False, 64),
        ("nvfp4 kv", 64, 64, 8, 64, b, u, b, 1, False, 64),
        ("q head 64 v 32", 64, 32, 8, 64, b, b, b, 1, False, 64),
        ("q head 32 v 64", 32, 64, 8, 64, b, b, b, 1, False, 64),
        ("fp8 asymmetric", 64, 32, 8, 64, e, e, b, 1, False, 128),
        ("fp16 out", 64, 64, 8, 64, b, b, f, 1, False, 64),
        ("tp2", 64, 64, 4, 64, b, b, b, 1, True, 64),
        ("page 16", 64, 64, 8, 16, b, b, b, 1, True, 64),
        ("extend", 64, 64, 8, 64, b, b, b, 128, True, 64),
    ]
    for case in cases:
        name, hq, hv, group, page, q_dtype, kv_dtype, out_dtype, q_len, tdm, tile = case
        params = SimpleNamespace(
            head_size=hq,
            head_size_v=hv,
            max_seqlen_q=q_len,
            max_seqlen_k=4096,
            sliding_window=0,
            shuffled_kv_cache=True,
            q_dtype=q_dtype,
            kv_cache_dtype=kv_dtype,
            block_size=page,
            num_queries_per_kv=group,
            all_decode=q_len == 1,
            num_2d_prgms=1,
            num_sms=1,
            out=SimpleNamespace(dtype=out_dtype),
        )
        config = get_unified_attention_config(
            "attn_2d", params, backend="gluon", arch="gfx1250"
        )
        assert config["TILE_SIZE"] == tile, name
        assert config.pop("USE_TDM_STORE", True) is tdm, name

    rows = [
        ("bf16", b, b, 64),
        ("fp16 q/kv", f, f, 64),
        ("fp8 q/kv", e, e, 128),
        ("bf16 q fp8 kv", b, e, 64),
        ("nvfp4 kv", b, u, 64),
    ]

    def params(group, q_dtype, kv_dtype, window=0, seq_k=4096, shuffled=True):
        return SimpleNamespace(
            head_size=64,
            head_size_v=64,
            max_seqlen_q=1,
            max_seqlen_k=seq_k,
            sliding_window=window,
            shuffled_kv_cache=shuffled,
            q_dtype=q_dtype,
            kv_cache_dtype=kv_dtype,
            block_size=64,
            num_queries_per_kv=group,
            all_decode=True,
            num_2d_prgms=1,
            num_sms=1,
            out=SimpleNamespace(dtype=b),
        )

    def lookup(p):
        return get_unified_attention_config(
            "attn_2d", p, backend="gluon", arch="gfx1250"
        )

    # The store flag must survive changes to window, KV length, and shuffle axes.
    for name, qd, kd, tile in rows:
        for window in (0, 128):
            for seq_k in (1024, 4096):
                for shuffled in (False, True):
                    tag = f"{name} sw={window} sk={seq_k} shuffled={shuffled}"
                    p = params(8, qd, kd, window, seq_k, shuffled)
                    cfg = lookup(p)
                    assert cfg.pop("USE_TDM_STORE", True) is False, tag
                    assert cfg["TILE_SIZE"] == tile, tag

    # The flagged entries copy the tuning of the entries they replace. The G=4
    # shape resolves to those entries, so a retune of one of them shows up here.
    for name, qd, kd, _tile in rows:
        flagged = lookup(params(8, qd, kd))
        original = lookup(params(4, qd, kd))
        assert flagged.pop("USE_TDM_STORE", True) is False, name
        assert "USE_TDM_STORE" not in original, name
        assert flagged == original, name


@pytest.mark.parametrize("num_seqs", [4, 64])
@pytest.mark.parametrize(
    "dtype, shuffled",
    [
        (torch.bfloat16, False),
        (torch.bfloat16, True),
        (torch.float16, False),
        (e4m3_dtype, False),
    ],
)
@torch.inference_mode()
def test_gfx1250_gluon_ua2d_decode_register_store(
    num_seqs: int, dtype: torch.dtype, shuffled: bool, monkeypatch
) -> None:
    """Check public decode routing, both store flags, and numerical results.

    Graph replays must match the eager output bitwise.
    """
    if DEVICE_ARCH != "gfx1250":
        pytest.skip(f"gfx1250 Gluon 2D kernel only, not {DEVICE_ARCH}")

    random.seed(0)
    seq_lens = [(1, random.randint(1, 4096)) for _ in range(num_seqs)]
    (
        query,
        key_cache_orig,
        value_cache_orig,
        key_cache,
        value_cache,
        _sinks,
        output,
        cu_query_lens,
        kv_lens,
        max_query_len,
        max_kv_len,
        scale,
        window_size,
        block_tables,
        *_rest,
    ) = generate_data(
        seq_lens=seq_lens,
        num_blocks=num_seqs * 64 + 64,
        block_size=64,
        head_size=64,
        num_heads=(64, 8),
        sliding_window=128,
        q_dtype=dtype,
        kv_dtype=dtype,
        shuffled_kv_cache=shuffled,
        use_q_descale=False,
        use_kv_descale=False,
        device="cuda",
    )

    module = sys.modules[unified_attention.__module__]
    kernel = module._unified_attention_kernel_2d_gfx1250
    launches = []

    class CheckedLaunch:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def checked(**kwargs):
                assert kwargs["USE_TDM_STORE"] is False
                assert kwargs["USE_STORE_BUFFER_OP"] is False
                launches.append(grid)
                return launch(**kwargs)

            return checked

    monkeypatch.setattr(module, "_unified_attention_kernel_2d_gfx1250", CheckedLaunch())

    def run(out):
        unified_attention(
            q=query,
            k=key_cache,
            v=value_cache,
            out=out,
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
            sinks=None,
            shuffled_kv_cache=shuffled,
            backend="gluon",
        )

    eager = torch.empty_like(output)
    run(eager)
    assert launches, "public wrapper did not launch the gfx1250 Gluon 2D kernel"
    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache_orig,
        value_cache=value_cache_orig,
        query_lens=[q for q, _ in seq_lens],
        kv_lens=[k for _, k in seq_lens],
        block_tables=block_tables,
        scale=scale,
        out_dtype=torch.bfloat16,
        sliding_window=128,
        soft_cap=None,
        sinks=None,
    )
    atol, rtol = (1.5e-1, 1.5e-1) if dtype == e4m3_dtype else (1.5e-2, 1e-2)
    torch.testing.assert_close(eager, ref_output, atol=atol, rtol=rtol)

    graph_out = torch.empty_like(output)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(graph_out)
    for replay in range(32):
        graph_out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(graph_out, eager), f"graph replay {replay} differs"


def _ua_kv_inputs(
    seq_lens,
    num_heads,
    head_size,
    block_size,
    num_blocks,
    kv_format="k4v8",
    ref=True,
):
    """fp8 Q and an NVFP4 K cache with an fp8 V (kv_format "k4v8", the bench's a8k4v8) or an fp4pt V
    ("k4v4pt", a8k4v4pt), built by the benchmark's _make_ua_cache / _make_ua_rotating_inputs (they replaced
    the old bench.make_inputs in #6839). Keys as make_inputs gave them; value_cache is the V the kernels read
    (shuffled fp8, or fp4pt). ref: fp32 dequantized K (and fp4pt V) for the reference; the fp8 V reference
    is the fp8 cache with v_descale."""
    from op_tests.op_benchmarks.triton import bench_unified_attention as bench

    assert kv_format in ("k4v8", "k4v4pt")
    fmt = bench.KV_FORMATS["a8" + kv_format]
    k, v, k_ref, v_ref, k_descale, v_descale, scale = bench._make_ua_cache(
        fmt,
        num_heads[1],
        head_size,
        head_size,
        block_size,
        num_blocks,
        shuffled_kv_cache=True,
        ref=ref,
    )
    (
        q,
        output,
        cu_query_lens,
        kv_lens,
        query_lens,
        block_tables,
        q_descale,
        _q_scales,
        _out_scale,
        max_query_len,
        max_kv_len,
    ) = bench._make_ua_rotating_inputs(
        seq_lens=seq_lens,
        num_heads=num_heads,
        head_size_qk=head_size,
        head_size_v=head_size,
        block_size=block_size,
        num_blocks=num_blocks,
        prep_q=fmt.prep_q,
        fp8_output=False,
        out_scale_value=1.0,
    )
    return {
        "q_fp8": q,
        "k_nvfp4": k,
        "value_cache": v,
        "query_ref": q.to(torch.float32) * q_descale,
        "key_ref": k_ref,
        "value_ref": v_ref,
        "q_descale": q_descale,
        "k_descale": k_descale,
        "v_descale": v_descale,
        "output": output,
        "cu_query_lens": cu_query_lens,
        "kv_lens": kv_lens,
        "query_lens": query_lens,
        "block_tables": block_tables,
        "max_query_len": max_query_len,
        "max_kv_len": max_kv_len,
        "scale": scale,
    }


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
    K and the fp8 V with its descale; P is fp8 in the PV WMMA, as for A8W8, so the bound is on the relative L2.
    """
    if DEVICE_ARCH not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("A8K4V8 runs on the gfx1250 Gluon kernels")
    if path != "auto":
        monkeypatch.setattr(
            sys.modules[unified_attention.__module__],
            "use_2d_kernel",
            lambda params, backend="triton": path == "2d",
        )
    torch.manual_seed(0)
    num_blocks = (
        len(seq_lens) * max((k + block_size - 1) // block_size for _, k in seq_lens)
        + 16
    )
    inp = _ua_kv_inputs(seq_lens, num_heads, head_size, block_size, num_blocks)
    value_cache = inp["value_cache"]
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


# A8K4V4PT bounds on (relative L2, max abs) against the fp32 reference over the dequantized K / V. The reference
# sees exactly the e2m1 * scale values the kernel reads, so the per-token fp4 quantization error is not in the
# bound, only the kernel's own roundings: P * s / 2^E in fp8 e4m3, like A8K4V8's fp8 P, so A8K4V8's bound.
_K4V4PT_TOL = (0.04, 0.15)


@pytest.mark.parametrize("head_size", [128, 256])
# 12 / 2: 6 query heads per KV head, which the 2D kernel cannot run but the 3D kernel can
@pytest.mark.parametrize("num_heads", [(16, 2), (4, 1), (12, 2)])
@pytest.mark.parametrize(
    "seq_lens, equal_seqlen_q",
    [
        # decode: ALL_DECODE, one page short of a tile through 8k; a sequence shorter than one page
        ([(1, 1328), (1, 523), (1, 37), (1, 2011), (1, 8192)], True),
        # spec-decode verify (SPEC_DECODE), the Qwen MTP-3 shape
        ([(4, 3000)] * 8, True),
        # verify rows on the cu_seqlens_q search path, uneven contexts, a last page with 1 live slot
        ([(4, 1329), (4, 128), (4, 4097), (4, 640)], False),
    ],
)
@torch.inference_mode()
def test_triton_unified_attn_k4v4pt(
    head_size: int,
    num_heads: tuple[int, int],
    seq_lens: list[tuple[int, int]],
    equal_seqlen_q: bool,
) -> None:
    """A8K4V4PT on gfx1250 (3D kernel, 128-token pages): fp8 Q, NVFP4 K (as A8K4V8) and an fp4pt V (e2m1 in the
    NVFP4-V layout + one fp32 scale per token and KV head at the page row's tail). The reference is fp32
    attention over the dequantized K and V (e2m1 * scale)."""
    if DEVICE_ARCH != "gfx1250":
        pytest.skip("A8K4V4PT runs on the gfx1250 Gluon 3D kernel")
    torch.manual_seed(0)
    block_size = 128
    num_blocks = (
        len(seq_lens) * max((k + block_size - 1) // block_size for _, k in seq_lens)
        + 16
    )
    inp = _ua_kv_inputs(
        seq_lens, num_heads, head_size, block_size, num_blocks, kv_format="k4v4pt"
    )
    assert inp["value_cache"].dtype == torch.float4_e2m1fn_x2
    output = torch.full_like(inp["output"], float("nan"))
    unified_attention(
        q=inp["q_fp8"],
        k=inp["k_nvfp4"],
        v=inp["value_cache"],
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
        equal_seqlen_q=equal_seqlen_q,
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
        out_dtype=torch.float32,
    )
    out = output.float()
    assert not out.isnan().any()
    rel_max, abs_max = _K4V4PT_TOL
    rel = ((out - ref).norm() / ref.norm()).item()
    err = (out - ref).abs().max().item()
    assert rel < rel_max, f"relative L2 error {rel:.4f} (bound {rel_max})"
    assert err < abs_max, f"max abs error {err:.4f} (bound {abs_max})"


# A8K4V4PT prefill: no prefix, a cached prefix, and a long prefix (4096 new tokens over 20000 cached, the
# Qwen3.5 chunked-prefill shape whose 2D output gate is fused at any setting); a mixed batch on the
# cu_seqlens_q search path with partial last pages
_K4V4PT_PREFILL = [
    [(478, 478)],
    [(600, 3600)],
    [(1500, 1500)],
    [(4096, 4096 + 20000)],
    [(478, 478), (600, 3600), (37, 1500), (1500, 1500)],
]


@pytest.mark.parametrize("path", ["2d", "3d", "auto"])
@pytest.mark.parametrize("num_heads", [(16, 2), (4, 1)])
@pytest.mark.parametrize("gate", [False, True])
@pytest.mark.parametrize("seq_lens", _K4V4PT_PREFILL)
@torch.inference_mode()
def test_triton_unified_attn_k4v4pt_prefill(
    path: str,
    num_heads: tuple[int, int],
    gate: bool,
    seq_lens: list[tuple[int, int]],
    monkeypatch,
) -> None:
    """A8K4V4PT prefill on gfx1250 (d 256, 128-token pages): the 2D kernel (loop variants 1 / 2 at the configs these
    shapes select, tiles of one or two pages), the 3D kernel (prefill over a cached prefix, the PREFILL_MAX_2D_PRGMS
    route), and the router's choice. The reference is fp32 attention over the dequantized K and V (e2m1 * scale),
    with the A8K4V4PT decode bounds (_K4V4PT_TOL): the per-element roundings are the same (P in fp8), and the
    longer key sums only average them down.
    gate: the output gate (out * sigmoid(gate)), fused in the 2D kernel's epilogue at any context here, must be
    bitwise the ungated output followed by the unfused sigmoid-mul."""
    if DEVICE_ARCH != "gfx1250":
        pytest.skip("A8K4V4PT runs on the gfx1250 Gluon kernels")
    module = sys.modules[unified_attention.__module__]
    if path != "auto":
        monkeypatch.setattr(
            module, "use_2d_kernel", lambda params, backend="triton": path == "2d"
        )
    if gate:
        monkeypatch.setattr(module, "_UA2D_FUSED_EPILOGUE_MIN_KV", 0)
    torch.manual_seed(0)
    block_size, head_size = 128, 256
    num_blocks = (
        len(seq_lens) * max((k + block_size - 1) // block_size for _, k in seq_lens)
        + 16
    )
    inp = _ua_kv_inputs(
        seq_lens, num_heads, head_size, block_size, num_blocks, kv_format="k4v4pt"
    )

    def run(out, **kw):
        return unified_attention(
            q=inp["q_fp8"],
            k=inp["k_nvfp4"],
            v=inp["value_cache"],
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

    output = run(torch.full_like(inp["output"], float("nan")))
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
        out_dtype=torch.float32,
    )
    out = output.float()
    assert not out.isnan().any()
    rel_max, abs_max = _K4V4PT_TOL
    rel = ((out - ref).norm() / ref.norm()).item()
    err = (out - ref).abs().max().item()
    assert rel < rel_max, f"relative L2 error {rel:.4f} (bound {rel_max})"
    assert err < abs_max, f"max abs error {err:.4f} (bound {abs_max})"

    if gate:
        tokens = inp["q_fp8"].shape[0]
        width = num_heads[0] * head_size
        # the gate is a column slice of the QKV-gate projection's output
        qkvg = 3 * torch.randn(
            tokens, 2 * width + 1024, dtype=torch.bfloat16, device="cuda"
        )
        g = qkvg[:, :width]
        gated_ref = _sigmoid_mul_ref(output, g)
        gated = run(torch.full_like(inp["output"], float("nan")), output_gate=g)
        assert torch.equal(gated.reshape(gated_ref.shape), gated_ref)


@torch.inference_mode()
def test_unified_attn_k4v4pt_guards(monkeypatch) -> None:
    """A8K4V4PT runs only on the gfx1250 Gluon kernels: a sliding window, the Triton backend or a 2D call with a
    non-power-of-2 number of query heads per KV head raises NotImplementedError, and a plain uint8 V of the
    fp4pt shape is not taken for fp4pt (it is an NVFP4 V, whose page size differs)."""
    if DEVICE_ARCH != "gfx1250":
        pytest.skip("A8K4V4PT runs on the gfx1250 Gluon kernels")
    torch.manual_seed(0)
    seq_lens = [(32, 512), (17, 300)]
    block_size, head_size, num_heads = 128, 256, (16, 2)
    num_blocks = len(seq_lens) * 4 + 16
    inp = _ua_kv_inputs(
        seq_lens,
        num_heads,
        head_size,
        block_size,
        num_blocks,
        kv_format="k4v4pt",
        ref=False,
    )
    kw = {
        "q": inp["q_fp8"],
        "k": inp["k_nvfp4"],
        "out": inp["output"],
        "cu_seqlens_q": inp["cu_query_lens"],
        "seqused_k": inp["kv_lens"],
        "max_seqlen_q": inp["max_query_len"],
        "max_seqlen_k": inp["max_kv_len"],
        "softmax_scale": inp["scale"],
        "causal": True,
        "window_size": (-1, -1),
        "block_table": inp["block_tables"],
        "softcap": 0,
        "q_descale": inp["q_descale"],
        "k_descale": inp["k_descale"],
        "v_descale": inp["v_descale"],
        "shuffled_kv_cache": True,
        "backend": "gluon",
    }
    with pytest.raises(NotImplementedError, match="sliding window"):
        unified_attention(v=inp["value_cache"], **{**kw, "window_size": (127, 0)})
    with pytest.raises(NotImplementedError, match="A8K4V4PT"):
        unified_attention(v=inp["value_cache"], **{**kw, "backend": "triton"})
    with pytest.raises(AssertionError):
        unified_attention(v=inp["value_cache"].view(torch.uint8), **kw)

    # 6 query heads per KV head: a prefill routed to the 2D kernel has no Gluon kernel
    inp = _ua_kv_inputs(
        seq_lens,
        (12, 2),
        head_size,
        block_size,
        num_blocks,
        kv_format="k4v4pt",
        ref=False,
    )
    kw.update(
        q=inp["q_fp8"],
        k=inp["k_nvfp4"],
        out=inp["output"],
        cu_seqlens_q=inp["cu_query_lens"],
        seqused_k=inp["kv_lens"],
        block_table=inp["block_tables"],
        q_descale=inp["q_descale"],
        k_descale=inp["k_descale"],
        v_descale=inp["v_descale"],
    )
    monkeypatch.setattr(
        sys.modules[unified_attention.__module__],
        "use_2d_kernel",
        lambda params, backend="triton": True,
    )
    with pytest.raises(NotImplementedError, match="A8K4V4PT"):
        unified_attention(v=inp["value_cache"], **kw)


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


def _k4v8_gate_inputs(
    seq_lens, num_heads, block_size, head_size=256, equal_seqlen_q=None
):
    """A8K4V8 inputs (fp8 Q, NVFP4 K, shuffled fp8 V) and a run(out, **kw) launcher.
    equal_seqlen_q=None: on when every seq has the same query length (spec-decode
    verify / decode), as ATOM launches them."""
    num_blocks = (
        len(seq_lens) * max((k + block_size - 1) // block_size for _, k in seq_lens)
        + 16
    )
    inp = _ua_kv_inputs(
        seq_lens, num_heads, head_size, block_size, num_blocks, ref=False
    )
    value_cache = inp["value_cache"]
    equal_q = equal_seqlen_q
    if equal_q is None:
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
            backend="gluon",
            **kw,
        )

    return inp, run


def _sigmoid_mul_ref(plain, gate):
    tokens, width = gate.shape
    ref = torch.empty(tokens, width, dtype=torch.bfloat16, device="cuda")
    _sigmoid_mul_ref_kernel[(tokens,)](
        plain.reshape(tokens, width),
        gate,
        ref,
        gate.stride(0),
        WIDTH=width,
        enable_fp_fusion=False,
    )
    return ref


_K4V8_GATE_MTP_VERIFY = [(4, 1328), (4, 523), (4, 37), (4, 20011), (4, 8192)] * 3
_K4V8_GATE_DECODE = [(1, 1328), (1, 523), (1, 9000)] * 4
# prefill, with and without a prefix
_K4V8_GATE_PREFILL = [(478, 478), (600, 3600), (1500, 1500)]


@pytest.mark.parametrize("path", ["2d", "3d", "auto"])
@pytest.mark.parametrize("block_size", [64, 128])
@pytest.mark.parametrize("num_heads", [(16, 2), (4, 1)])
@pytest.mark.parametrize(
    "seq_lens, select",
    [
        (_K4V8_GATE_MTP_VERIFY, False),
        (_K4V8_GATE_DECODE, False),
        (_K4V8_GATE_PREFILL, False),
        (_K4V8_GATE_MTP_VERIFY, True),
        (_K4V8_GATE_DECODE, True),
    ],
)
@torch.inference_mode()
def test_unified_attn_output_gate_k4v8(
    path: str,
    block_size: int,
    num_heads: tuple[int, int],
    seq_lens: list[tuple[int, int]],
    select: bool,
    monkeypatch,
) -> None:
    """The output gate (Qwen3.5: out * sigmoid(gate)) is bitwise the unfused attention
    followed by the sigmoid-mul, on every path the attention can end on.
    select=False: the gate inside the kernels -- the gfx1250 2D kernel's epilogue (forced
    here at any context) and the 3D reduce_segments.
    select=True: only each sequence's last row (as the MTP drafter keeps), which the 2D
    kernel never fuses, so it runs the output epilogue; on the cu_seqlens_q search path.
    """
    if DEVICE_ARCH not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("A8K4V8 runs on the gfx1250 Gluon kernels")
    module = sys.modules[unified_attention.__module__]
    if path != "auto":
        monkeypatch.setattr(
            module, "use_2d_kernel", lambda params, backend="triton": path == "2d"
        )
    if not select:
        monkeypatch.setattr(module, "_UA2D_FUSED_EPILOGUE_MIN_KV", 0)
    torch.manual_seed(0)
    head_size = 256
    inp, run = _k4v8_gate_inputs(
        seq_lens,
        num_heads,
        block_size,
        head_size,
        equal_seqlen_q=False if select else None,
    )
    tokens = inp["q_fp8"].shape[0]
    width = num_heads[0] * head_size
    # The gate is a column slice of the QKV-gate projection's output.
    qkvg = 3 * torch.randn(
        tokens, 2 * width + 1024, dtype=torch.bfloat16, device="cuda"
    )
    gate = qkvg[:, :width]
    rows = (inp["cu_query_lens"][1:] - 1).to(torch.int64) if select else None

    plain = run(
        torch.empty(
            tokens, num_heads[0], head_size, dtype=torch.bfloat16, device="cuda"
        )
    )
    ref = _sigmoid_mul_ref(plain, gate)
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


def _gfx12_split_rebalance_tiles_torch(
    seqused_k: torch.Tensor, num_kv_heads: int, tile_size: int
) -> torch.Tensor:
    """Reference for _gfx12_split_rebalance_tiles: the same integer arithmetic as plain
    torch ops (nine kernels), [1] int32."""
    from aiter.ops.triton.attention import unified_attention as ua

    tiles = (seqused_k + (tile_size - 1)) // tile_size
    want = tiles.sum() * num_kv_heads
    want = (want + (ua._GFX12_UA_SPLIT_REBALANCE - 1)) // ua._GFX12_UA_SPLIT_REBALANCE
    return (
        want.clamp(
            ua._GFX12_UA_SPLIT_REBALANCE_MIN_TILES,
            ua._GFX12_UA_SPLIT_REBALANCE_MAX_TILES,
        )
        .to(torch.int32)
        .reshape(1)
    )


@pytest.mark.parametrize("num_seqs", [1, 8, 112, 160, 1025])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("num_kv_heads", [1, 2, 8])
@pytest.mark.parametrize("tile_size", [16, 64, 128])
def test_gfx12_split_rebalance_tiles(num_seqs, dtype, num_kv_heads, tile_size):
    """_gfx12_split_rebalance_tiles (one Triton program) gives bitwise the nine
    torch ops' segm_tiles, eagerly and on CUDA-graph replay with live lengths."""
    from aiter.ops.triton.attention import unified_attention as ua

    gen = torch.Generator().manual_seed(num_seqs * 31 + tile_size)
    for hi in (1, 4096, 190_000, 2_000_000):
        lens = torch.randint(0, hi + 1, (num_seqs,), generator=gen).to(dtype)
        lens[torch.rand(num_seqs, generator=gen) < 0.2] = 0
        lens = lens.cuda()
        ref = _gfx12_split_rebalance_tiles_torch(lens, num_kv_heads, tile_size)
        out = ua._gfx12_split_rebalance_tiles(lens, num_kv_heads, tile_size)
        assert out.dtype == ref.dtype == torch.int32 and out.shape == ref.shape == (1,)
        assert torch.equal(out, ref), (hi, out.item(), ref.item())
        # a strided view (every other entry of a wider buffer)
        wide = torch.repeat_interleave(lens, 2)
        wide[1::2] = 7_777_777
        out = ua._gfx12_split_rebalance_tiles(wide[::2], num_kv_heads, tile_size)
        assert torch.equal(out, ref), (hi, out.item(), ref.item())

    live = torch.zeros(num_seqs, dtype=dtype, device="cuda")
    ua._gfx12_split_rebalance_tiles(live, num_kv_heads, tile_size)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = ua._gfx12_split_rebalance_tiles(live, num_kv_heads, tile_size)
    for _ in range(8):
        lens = torch.randint(0, 262_144, (num_seqs,), generator=gen).to(dtype)
        live.copy_(lens.cuda())
        graph.replay()
        ref = _gfx12_split_rebalance_tiles_torch(live, num_kv_heads, tile_size)
        assert torch.equal(captured, ref), (captured.item(), ref.item())


@pytest.mark.parametrize("gate, select", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize(
    "seq_lens",
    [
        # MTP-3 verify rows, the split rebalance's 128-segment grid, 2-40 live a sequence
        [(4, 41000), (4, 9000), (4, 23456), (4, 130), (4, 65000), (4, 2049)] * 2,
        # drafter decode, one row a sequence
        [(1, 41000), (1, 9001), (1, 23456), (1, 3), (1, 65000), (1, 2049)] * 2,
    ],
)
@torch.inference_mode()
def test_unified_attn_split_rebalance_reduce_k4v8(
    seq_lens, gate: bool, select: bool, monkeypatch
):
    """The split rebalance reduce (reduce_segments_split_rebalance_gluon, always on for
    the split-rebalanced launch) against the Triton reduce_segments it replaces, on the
    3D kernel's own partials under the gfx1250 split rebalance (MIN_TILES 16 /
    MAX_TILES 128 as Qwen3.5 runs it). Another fp32 summation order, so not bitwise:
    the bf16 outputs match to within 2 ulps of the output (1e-6 of the values that
    differ), and the gate / row-selection epilogue is bitwise the Triton reduce's
    epilogue applied to the new reduce."""
    if DEVICE_ARCH not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("A8K4V8 runs on the gfx1250 Gluon kernels")
    module = sys.modules[unified_attention.__module__]
    monkeypatch.setattr(module, "_GFX12_UA_SPLIT_REBALANCE_MIN_TILES", 16)
    monkeypatch.setattr(module, "_GFX12_UA_SPLIT_REBALANCE_MAX_TILES", 128)
    monkeypatch.setattr(module, "use_2d_kernel", lambda params, backend="triton": False)
    torch.manual_seed(0)
    block_size, head_size, num_heads = 128, 256, (16, 2)
    # _ua_kv_inputs draws page ids from len(seq_lens) x the longest sequence's pages
    num_blocks = (
        len(seq_lens) * max((k + block_size - 1) // block_size for _, k in seq_lens)
        + 16
    )
    inp = _ua_kv_inputs(
        seq_lens, num_heads, head_size, block_size, num_blocks, ref=False
    )
    value_cache = inp["value_cache"]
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

    def run():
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
            **kw,
        )
        return out

    calls = []
    kernel = module._reduce_segments_split_rebalance_kernel_gfx1250

    class _Spy:
        def __getitem__(self, grid):
            calls.append(grid)
            return kernel[grid]

    monkeypatch.setattr(
        module, "_reduce_segments_split_rebalance_kernel_gfx1250", _Spy()
    )
    with monkeypatch.context() as m:
        # the reference: the Triton reduce_segments
        m.setattr(
            module, "is_reduce_split_rebalance_gluon_available", lambda *a, **k: False
        )
        old = run()
    assert not calls
    new = run()
    assert calls, "the split rebalance reduce did not run"
    assert not new.isnan().any()
    a, b = old.float(), new.float()
    differ = a != b
    # a different fp32 summation order flips the bf16 rounding of a few outputs
    assert differ.float().mean().item() < 1e-3
    assert torch.allclose(a, b, rtol=2 * 2**-8, atol=1e-5)
    print(
        f"split rebalance reduce vs Triton reduce: {int(differ.sum())}/"
        f"{differ.numel()} outputs differ, max |diff| {(a - b).abs().max().item():.3g}"
    )


@pytest.mark.parametrize("gate, select", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize(
    "seq_lens",
    [
        # MTP-3 verify rows at the agentic contexts: 1-37 live segments of the split
        # rebalance's 128 (one pass), and 69 / 128 live (two and four passes)
        [(4, 35000), (4, 9000), (4, 74000), (4, 130), (4, 56000), (4, 2049)],
        [(4, 140000), (4, 262000), (4, 65536), (4, 65537)],
        # drafter decode, one row a sequence, and a zero-length pad sequence
        [(1, 41000), (1, 9001), (1, 23456), (1, 3), (1, 65000), (1, 2048), (1, 0)],
    ],
)
@pytest.mark.parametrize("config", [(64, 0, 2), (64, 64, 1), (32, 16, 4)])
@torch.inference_mode()
def test_unified_attn_split_rebalance_reduce_configs_k4v8(
    seq_lens, config, gate: bool, select: bool, monkeypatch
):
    """The split rebalance reduce's (CHUNK, SPEC, NUM_WARPS) does not change its output:
    bitwise the default config's (the same statistics reduction, the same SB-segment
    merge steps in the same order), on the 3D kernel's own partials under the gfx1250
    split rebalance, with and without the gate / row-selection epilogue, speculative or
    not, over one or several LDS passes."""
    if DEVICE_ARCH not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("A8K4V8 runs on the gfx1250 Gluon kernels")
    module = sys.modules[unified_attention.__module__]
    monkeypatch.setattr(module, "_GFX12_UA_SPLIT_REBALANCE_MIN_TILES", 16)
    monkeypatch.setattr(module, "_GFX12_UA_SPLIT_REBALANCE_MAX_TILES", 128)
    monkeypatch.setattr(module, "use_2d_kernel", lambda params, backend="triton": False)
    torch.manual_seed(0)
    block_size, head_size, num_heads = 128, 256, (16, 2)
    # _ua_kv_inputs draws page ids from len(seq_lens) x the longest sequence's pages
    num_blocks = (
        len(seq_lens) * max((k + block_size - 1) // block_size for _, k in seq_lens)
        + 16
    )
    inp = _ua_kv_inputs(
        seq_lens, num_heads, head_size, block_size, num_blocks, ref=False
    )
    value_cache = inp["value_cache"]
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

    def run():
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
            **kw,
        )
        return out

    def run_config(config):
        chunk, spec, num_warps = config
        with monkeypatch.context() as m:
            m.setattr(module, "_GFX12_UA_SPLIT_REBALANCE_REDUCE_CHUNK", chunk)
            m.setattr(module, "_GFX12_UA_SPLIT_REBALANCE_REDUCE_SPEC", spec)
            m.setattr(module, "_GFX12_UA_SPLIT_REBALANCE_REDUCE_NUM_WARPS", num_warps)
            return run()

    calls = []
    kernel = module._reduce_segments_split_rebalance_kernel_gfx1250

    class _Spy:
        def __getitem__(self, grid):
            calls.append(grid)
            return kernel[grid]

    monkeypatch.setattr(
        module, "_reduce_segments_split_rebalance_kernel_gfx1250", _Spy()
    )
    old = run()
    assert len(calls) == 1, "the split rebalance reduce did not run"
    new = run_config(config)
    assert len(calls) == 2, "the split rebalance reduce did not run"
    # a zero-length (pad) sequence's rows are NaN either way
    live = torch.tensor(
        [k > 0 for q, k in seq_lens for _ in range(1 if select else q)], device="cuda"
    )
    assert not new[live].isnan().any()
    assert torch.equal(old[live].view(torch.int16), new[live].view(torch.int16))


def _decode_batch(
    reqs,
    key_cache,
    value_cache,
    window_size,
    sinks,
    kv_descale,
    shuffled_kv_cache,
    backend,
    deterministic,
):
    """Decode one query token per request; each request owns its block-table row."""
    device = key_cache.device
    num_seqs = len(reqs)
    kv_lens = [r["kv_len"] for r in reqs]
    max_blocks = max(r["blocks"].numel() for r in reqs)
    block_tables = torch.zeros(num_seqs, max_blocks, dtype=torch.int32, device=device)
    for i, r in enumerate(reqs):
        block_tables[i, : r["blocks"].numel()] = r["blocks"]
    query = torch.stack([r["q"] for r in reqs])
    output = torch.empty(query.shape, dtype=torch.bfloat16, device=device)
    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=torch.arange(num_seqs + 1, dtype=torch.int32, device=device),
        seqused_k=torch.tensor(kv_lens, dtype=torch.int32, device=device),
        max_seqlen_q=1,
        max_seqlen_k=max(kv_lens),
        softmax_scale=query.shape[-1] ** -0.5,
        causal=True,
        window_size=window_size,
        block_table=block_tables,
        softcap=0,
        q_descale=kv_descale,
        k_descale=kv_descale,
        v_descale=kv_descale,
        sinks=sinks,
        shuffled_kv_cache=shuffled_kv_cache,
        backend=backend,
        deterministic=deterministic,
    )
    return output


# bf16 on every shape, fp8 (with KV descales) on one.
@pytest.mark.parametrize(
    "num_heads,head_size,sliding_window,use_sinks,dtype",
    [
        ((32, 8), 128, None, False, torch.bfloat16),
        ((64, 8), 64, None, True, torch.bfloat16),
        ((64, 8), 64, 128, True, torch.bfloat16),
        ((8, 1), 256, None, False, torch.bfloat16),
        ((32, 8), 128, None, False, e4m3_dtype),
    ],
)
@pytest.mark.parametrize("block_size,shuffled_kv_cache", [(16, False), (64, True)])
@pytest.mark.parametrize("backend", ["triton", "gluon"])
@torch.inference_mode()
def test_triton_unified_attn_deterministic_decode(
    num_heads,
    head_size,
    sliding_window,
    use_sinks,
    dtype,
    block_size,
    shuffled_kv_cache,
    backend,
) -> None:
    """With deterministic=True a request decodes to the same bits in any batch.

    The request is decoded alone, then at a random position among batchmates
    of other KV lengths, at batch sizes that move the default heuristics
    (KV split count, 2d vs 3d grid, query-block width).
    """
    if DEVICE_ARCH not in ("gfx950", "gfx942"):
        pytest.skip(f"deterministic decode is not supported on {DEVICE_ARCH}")
    if backend == "gluon" and not _is_gluon_available():
        pytest.skip(f"skip gluon backend, not available on {DEVICE_ARCH}")
    if shuffled_kv_cache and backend != "gluon":
        pytest.skip("a shuffled cache is tested on the gluon kernels")
    rng = random.Random(0)
    torch.manual_seed(0)
    device = "cuda"
    num_query_heads, num_kv_heads = num_heads
    max_kv_len = 16384
    # A small read-only pool: every request, target and batchmates alike, reads
    # random pages of it, so the cache stays small at any batch size.
    num_blocks = 2 * max_kv_len // block_size
    key_ref = torch.randn(
        num_blocks,
        block_size,
        num_kv_heads,
        head_size,
        dtype=torch.bfloat16,
        device=device,
    ).to(dtype)
    value_ref = torch.randn(
        num_blocks,
        block_size,
        num_kv_heads,
        head_size,
        dtype=torch.bfloat16,
        device=device,
    ).to(dtype)
    key_cache, value_cache = key_ref, value_ref
    if shuffled_kv_cache:
        key_cache, value_cache = shuffle_kv_cache(key_ref, value_ref)
    kv_descale = (
        None
        if dtype == torch.bfloat16
        else torch.tensor([0.5], dtype=torch.float32, device=device)
    )
    sinks = (
        torch.randn(num_query_heads, dtype=torch.float32, device=device)
        if use_sinks
        else None
    )
    window_size = (sliding_window - 1, 0) if sliding_window else (-1, -1)

    def request(kv_len):
        n = (kv_len + block_size - 1) // block_size
        blocks = torch.randint(0, num_blocks, (n,), dtype=torch.int32, device=device)
        q = torch.randn(
            num_query_heads, head_size, dtype=torch.bfloat16, device=device
        ).to(dtype)
        return {"kv_len": kv_len, "blocks": blocks, "q": q}

    def decode(reqs, deterministic=True):
        return _decode_batch(
            reqs,
            key_cache,
            value_cache,
            window_size,
            sinks,
            kv_descale,
            shuffled_kv_cache,
            backend,
            deterministic,
        )

    for target_len in (1, 63, 64, 65, 2047, 2048, 12000):
        target = request(target_len)
        alone = decode([target])[0]
        ref = ref_paged_attn(
            query=target["q"].unsqueeze(0),
            key_cache=key_ref,
            value_cache=value_ref,
            query_lens=[1],
            kv_lens=[target_len],
            block_tables=target["blocks"].unsqueeze(0),
            scale=head_size**-0.5,
            out_dtype=torch.bfloat16,
            sliding_window=sliding_window,
            sinks=sinks,
            q_descale=kv_descale,
            k_descale=kv_descale,
            v_descale=kv_descale,
        )
        torch.testing.assert_close(alone, ref[0], atol=2e-2, rtol=2e-2)
        for bs in (2, 8, 33, 128):
            mates = [request(rng.randrange(1, max_kv_len)) for _ in range(bs - 1)]
            pos = rng.randrange(bs)
            reqs = mates[:pos] + [target] + mates[pos:]
            out = decode(reqs)
            assert torch.equal(out[pos], alone), (
                f"a {target_len}-token request decoded at position {pos} of {bs} "
                "differs from the same request alone"
            )
            if bs == 8:
                # Same attention as the default path, up to rounding.
                torch.testing.assert_close(
                    out, decode(reqs, deterministic=False), atol=2e-2, rtol=2e-2
                )


def test_triton_unified_attn_deterministic_rejects_unverified_arch(
    monkeypatch,
) -> None:
    from aiter.ops.triton.attention import unified_attention as ua

    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx90a")
    with pytest.raises(NotImplementedError, match="verified on gfx950, gfx942 only"):
        ua.unified_attention(
            q=None,
            k=None,
            v=None,
            out=None,
            cu_seqlens_q=None,
            max_seqlen_q=1,
            seqused_k=None,
            max_seqlen_k=1,
            softmax_scale=1.0,
            causal=True,
            window_size=(-1, -1),
            block_table=None,
            softcap=0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            deterministic=True,
        )


def _call_deterministic_extend(**overrides):
    q = torch.empty(4, 8, 64, dtype=torch.bfloat16, device="cuda")
    kv = torch.empty(4, 16, 8, 64, dtype=torch.bfloat16, device="cuda")
    kwargs = {
        "q": q,
        "k": kv,
        "v": kv,
        "out": torch.empty_like(q),
        "cu_seqlens_q": torch.tensor([0, 4], dtype=torch.int32, device="cuda"),
        "max_seqlen_q": 4,
        "seqused_k": torch.tensor([4], dtype=torch.int32, device="cuda"),
        "max_seqlen_k": 4,
        "softmax_scale": 0.125,
        "causal": True,
        "window_size": (-1, -1),
        "block_table": torch.zeros(1, 1, dtype=torch.int32, device="cuda"),
        "softcap": 0,
        "q_descale": None,
        "k_descale": None,
        "v_descale": None,
        "deterministic": True,
    }
    kwargs.update(overrides)
    unified_attention(**kwargs)


def test_triton_unified_attn_deterministic_extend_rejects_unverified_arch(
    monkeypatch,
) -> None:
    from aiter.ops.triton.attention import unified_attention as ua

    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx90a")
    with pytest.raises(
        NotImplementedError,
        match=r"prefill .* on gfx90a \(verified on gfx950, gfx942 only\)",
    ):
        _call_deterministic_extend()


def test_triton_unified_attn_deterministic_supported(monkeypatch) -> None:
    from aiter.ops.triton.attention import unified_attention as ua

    for arch, decode, prefill in (
        ("gfx950", True, True),
        # gfx942 prefill needs a head size, which this call does not pass
        ("gfx942", True, False),
        ("gfx90a", False, False),
    ):
        monkeypatch.setattr(ua, "DEVICE_ARCH", arch)
        assert ua.unified_attention_deterministic_supported() is decode
        assert ua.unified_attention_deterministic_supported(prefill=True) is prefill
    # gfx942 has deterministic decode but no Gluon kernels: the call would fail
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx942")
    assert not ua.unified_attention_deterministic_supported(backend="gluon")
    assert ua.unified_attention_deterministic_supported(backend="TRITON")
    # the helper checks what the call checks
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx950")
    supported = ua.unified_attention_deterministic_supported
    assert supported(prefill=True, q_dtype=torch.bfloat16, backend="Triton")
    assert not supported(prefill=True, kv_cache_dtype=e4m3_dtype)
    assert not supported(prefill=True, shuffled_kv_cache=True)
    assert not supported(prefill=True, backend="gluon")
    assert not supported(prefill=True, v_cache_dtype=e4m3_dtype)
    assert not supported(prefill=True, bidirectional_query_block=True)
    assert not supported(prefill=True, use_alibi_slopes=True)
    assert not supported(prefill=True, use_qq_bias=True)
    assert supported(kv_cache_dtype=e4m3_dtype)  # decode takes fp8 KV
    assert supported(use_alibi_slopes=True, use_qq_bias=True)


def test_triton_unified_attn_deterministic_prefill_rejects_large_head_size_gfx942(
    monkeypatch,
) -> None:
    from aiter.ops.triton.attention import unified_attention as ua

    # The refusal comes before any config read or kernel launch, so the tensors are
    # empty.
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx942")
    q = torch.empty(4, 8, 256, dtype=torch.bfloat16, device="cuda")
    kv = torch.empty(4, 16, 8, 256, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(
        NotImplementedError,
        match=r"prefill with head size 256 on gfx942 \(verified up to 128\)",
    ):
        _call_deterministic_extend(q=q, k=kv, v=kv, out=torch.empty_like(q))


def test_triton_unified_attn_deterministic_prefill_rejects_wide_v_head_gfx942(
    monkeypatch,
) -> None:
    from aiter.ops.triton.attention import unified_attention as ua

    # The limit applies to max(head_size, head_size_v): Q/K head size 64 with V head
    # size 256 is refused. The refusal comes before any config read or launch.
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx942")
    q = torch.empty(4, 8, 64, dtype=torch.bfloat16, device="cuda")
    k = torch.empty(4, 16, 8, 64, dtype=torch.bfloat16, device="cuda")
    v = torch.empty(4, 16, 8, 256, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(4, 8, 256, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(NotImplementedError, match="head size 256 on gfx942"):
        _call_deterministic_extend(q=q, k=k, v=v, out=out)


def test_triton_unified_attn_deterministic_supported_head_size(monkeypatch) -> None:
    from aiter.ops.triton.attention import unified_attention as ua

    supported = ua.unified_attention_deterministic_supported
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx942")
    assert not supported(prefill=True, head_size=256)
    assert supported(prefill=True, head_size=128)
    # the limit applies to max(head_size, head_size_v)
    assert not supported(prefill=True, head_size=64, head_size_v=256)
    assert supported(prefill=True, head_size=64, head_size_v=128)
    assert supported(prefill=True, head_size_v=128)
    # gfx942 prefill is verified per head size: an unknown one is unsupported
    assert not supported(prefill=True)
    # the limit is for prefill only
    assert supported(head_size=256)
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx950")
    assert supported(prefill=True, head_size=256)
    assert supported(prefill=True, head_size=64, head_size_v=256)
    assert supported(prefill=True)  # no head size limit on gfx950


@requires_det_prefill
def test_triton_unified_attn_deterministic_extend_rejects_gluon() -> None:
    with pytest.raises(NotImplementedError, match="Triton backend"):
        _call_deterministic_extend(backend="gluon")


@requires_det_prefill
def test_triton_unified_attn_deterministic_extend_rejects_position_biases() -> None:
    with pytest.raises(NotImplementedError, match="alibi_slopes and qq_bias"):
        _call_deterministic_extend(
            alibi_slopes=torch.ones(8, dtype=torch.float32, device="cuda")
        )
    with pytest.raises(NotImplementedError, match="alibi_slopes and qq_bias"):
        _call_deterministic_extend(
            qq_bias=torch.zeros(4, 4, dtype=torch.float32, device="cuda")
        )


@requires_det_prefill
def test_triton_unified_attn_deterministic_extend_backend_name_any_case() -> None:
    _call_deterministic_extend(backend="TRITON")
    with pytest.raises(NotImplementedError, match="Triton backend"):
        _call_deterministic_extend(backend="GLUON")


@pytest.mark.parametrize("arch", _DETERMINISTIC_PREFILL_ARCHS)
def test_triton_unified_attn_deterministic_prefill_config_has_one_entry(arch) -> None:
    """Deterministic prefill must run every batch with the same config: its table
    may hold only an "any" entry, and every head size must select that entry. Inputs
    that follow the batch must not change the config either."""
    from aiter.ops.triton.utils.unified_attention_utils import _load, _lookup

    table, axes, _ = _load("attn_2d_deterministic", "triton", arch)
    assert set(table) == {"any"}
    for head_size in (64, 128, 256):
        values = {axis: head_size for axis in axes}
        assert _lookup(table, axes, values) == ("any", table["any"])
    # the reduction order over the KV range, so the output is batch-invariant
    assert table["any"]["TILE_SIZE"] == 64
    assert table["any"]["SPLIT_UNMASKED_LOOP"] is False

    def params(head_size, **batch):
        fields = {
            "head_size": head_size,
            "head_size_v": head_size,
            "max_seqlen_q": 2,
            "max_seqlen_k": 2048,
            "sliding_window": 0,
            "shuffled_kv_cache": False,
            "q_dtype": torch.bfloat16,
            "kv_cache_dtype": torch.bfloat16,
            "v_cache_dtype": torch.bfloat16,
            "block_size": 16,
            "num_queries_per_kv": 8,
            "num_seqs": 1,
            "num_2d_prgms": 8,
            "num_sms": 304,
        }
        fields.update(batch)
        return SimpleNamespace(**fields)

    for head_size in (64, 128):
        expected = get_unified_attention_config(
            "attn_2d_deterministic", params(head_size), arch=arch
        )
        for batch in (
            {"num_seqs": 64, "num_2d_prgms": 4096},
            {"max_seqlen_q": 8192, "max_seqlen_k": 32768},
            {"max_seqlen_q": 3, "max_seqlen_k": 17, "num_seqs": 7, "num_2d_prgms": 512},
            {"sliding_window": 128, "max_seqlen_k": 8192},
        ):
            assert (
                get_unified_attention_config(
                    "attn_2d_deterministic", params(head_size, **batch), arch=arch
                )
                == expected
            ), (head_size, batch)


@requires_det_prefill
@pytest.mark.parametrize("key_value", [-0.5, -32.0])
@torch.inference_mode()
def test_triton_unified_attn_deterministic_prefill_negative_scores(key_value) -> None:
    """A row whose visible scores are all negative, with no sinks, must not change
    when an earlier tile is fully masked by the window: the masked tile may not
    move the running max (it once went to 0, giving other rounding, or NaN)."""
    device, block_size, sliding_window = "cuda", 16, 128
    total, cached = 193, 191
    num_blocks = 1024 // block_size
    torch.manual_seed(0)
    query = torch.ones(total, 64, 64, dtype=torch.bfloat16, device=device)
    key_cache = torch.full(
        (num_blocks, block_size, 8, 64), key_value, dtype=torch.bfloat16, device=device
    )
    key_cache += 0.01 * torch.randn_like(key_cache)
    value_cache = torch.randn_like(key_cache)
    blocks = torch.arange(num_blocks, dtype=torch.int32, device=device)
    window = (sliding_window - 1, 0)
    whole = _prefill_batch(
        [(query, total, blocks)], key_cache, value_cache, window, None
    )[0][cached:]
    tail = _prefill_batch(
        [(query[cached:], total, blocks)], key_cache, value_cache, window, None
    )[0]
    assert not whole.isnan().any()
    assert _same_bits(whole, tail)


@requires_det_prefill
@torch.inference_mode()
def test_triton_unified_attn_deterministic_one_token_row_per_path() -> None:
    """A one-token row has the same bits in every decode-only batch, and the same
    bits in every batch that also holds a prefill row (max_seqlen_q > 1, the
    prefill schedule). The two paths may differ from each other (docstring)."""
    device, block_size, kv_len = "cuda", 16, 600
    num_blocks = 4 * ((kv_len + block_size - 1) // block_size)
    torch.manual_seed(0)
    key_cache = torch.randn(
        num_blocks, block_size, 8, 64, dtype=torch.bfloat16, device=device
    )
    value_cache = torch.randn_like(key_cache)
    per_seq = num_blocks // 4
    tables = [
        torch.arange(i * per_seq, (i + 1) * per_seq, dtype=torch.int32, device=device)
        for i in range(4)
    ]
    row = torch.randn(1, 64, 64, dtype=torch.bfloat16, device=device)
    mate1 = torch.randn(1, 64, 64, dtype=torch.bfloat16, device=device)
    prefill = torch.randn(512, 64, 64, dtype=torch.bfloat16, device=device)
    window = (-1, -1)

    def run(parts, min_seqlen_q):
        out = _prefill_batch(
            parts, key_cache, value_cache, window, None, min_seqlen_q=min_seqlen_q
        )
        return out[0]

    decode_alone = run([(row, kv_len, tables[0])], 1)
    decode_mates = run([(row, kv_len, tables[0]), (mate1, 300, tables[1])], 1)
    assert _same_bits(decode_alone, decode_mates)
    mixed_a = run([(row, kv_len, tables[0]), (prefill, 512, tables[2])], 2)
    mixed_b = run(
        [
            (row, kv_len, tables[0]),
            (mate1, 300, tables[1]),
            (prefill[:37], 37, tables[3]),
        ],
        2,
    )
    assert _same_bits(mixed_a, mixed_b)
    torch.testing.assert_close(mixed_a, decode_alone, atol=2e-2, rtol=2e-2)


@requires_det_prefill
@pytest.mark.parametrize("deterministic", [True, False])
@torch.inference_mode()
def test_triton_unified_attn_nan_in_unused_page_slots(deterministic) -> None:
    """Keys past the sequence end get zero weight, but 0 * NaN is NaN: NaN in the
    unused slots of the last page must not reach the output, also when the page is
    as wide as the tile (64), where the key loads need no mask."""
    device, block_size, kv_len = "cuda", 64, 100  # the last page holds 36 tokens
    torch.manual_seed(0)
    key_cache = torch.randn(4, block_size, 8, 64, dtype=torch.bfloat16, device=device)
    value_cache = torch.randn_like(key_cache)
    blocks = torch.arange(4, dtype=torch.int32, device=device)
    query = torch.randn(kv_len, 64, 64, dtype=torch.bfloat16, device=device)
    # the Triton kernels (the default path on gfx950 would run Gluon)
    run = functools.partial(
        _prefill_batch,
        [(query, kv_len, blocks)],
        window_size=(-1, -1),
        sinks=None,
        deterministic=deterministic,
        backend="triton",
    )
    clean = run(key_cache=key_cache, value_cache=value_cache)[0]
    key_cache[1, kv_len - block_size :] = float("nan")
    value_cache[1, kv_len - block_size :] = float("nan")
    dirty = run(key_cache=key_cache, value_cache=value_cache)[0]
    assert not dirty.isnan().any()
    assert _same_bits(dirty, clean)


@pytest.mark.parametrize("decode", [False, True])
@torch.inference_mode()
def test_triton_unified_attn_window_without_sinks_negative_scores(decode) -> None:
    """The default path (deterministic=False) with a 128-token window and no sinks,
    on rows whose visible scores are all negative: a fully masked tile must not move
    the softmax state there either. Prefill runs the 2d kernel; decode over a long
    context the split-KV kernel. Compared with the reference."""
    device, block_size, sliding_window = "cuda", 16, 128
    kv_len = 4096 if decode else 193
    q_len = 1 if decode else kv_len
    num_blocks = kv_len // block_size + 1
    torch.manual_seed(0)
    query = torch.ones(q_len, 64, 64, dtype=torch.bfloat16, device=device)
    key_cache = torch.full(
        (num_blocks, block_size, 8, 64), -0.5, dtype=torch.bfloat16, device=device
    )
    key_cache += 0.01 * torch.randn_like(key_cache)
    value_cache = torch.randn_like(key_cache)
    blocks = torch.arange(num_blocks, dtype=torch.int32, device=device)
    out = _prefill_batch(
        [(query, kv_len, blocks)],
        key_cache,
        value_cache,
        (sliding_window - 1, 0),
        None,
        deterministic=False,
        min_seqlen_q=1,
        backend="triton",
    )[0]
    ref = ref_paged_attn(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=[q_len],
        kv_lens=[kv_len],
        block_tables=blocks[None, :],
        scale=64**-0.5,
        out_dtype=torch.bfloat16,
        sliding_window=sliding_window,
    )
    assert not out.isnan().any()
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@requires_det_prefill
def test_triton_unified_attn_deterministic_extend_rejects_unverified_dtypes() -> None:
    kv8 = torch.empty(4, 16, 8, 64, dtype=torch.bfloat16, device="cuda").to(e4m3_dtype)
    with pytest.raises(NotImplementedError, match="bf16"):
        _call_deterministic_extend(k=kv8, v=kv8)
    with pytest.raises(NotImplementedError, match="bf16"):
        _call_deterministic_extend(shuffled_kv_cache=True)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    # torch.equal treats +0 and -0 as equal; compare the bf16 bits instead
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def _prefill_batch(
    parts,
    key_cache,
    value_cache,
    window_size,
    sinks,
    deterministic=True,
    min_seqlen_q=2,
    backend=None,
):
    """One extend per part: (q rows, kv_len, block-table row). max_seqlen_q is at
    least min_seqlen_q: 2 runs an extend batch, 1 lets one-token parts run as decode."""
    device = key_cache.device
    lens = [q.shape[0] for q, _, _ in parts]
    cu = torch.tensor([0] + lens, dtype=torch.int32, device=device).cumsum(0)
    cu = cu.to(torch.int32)
    max_blocks = max(b.numel() for _, _, b in parts)
    block_tables = torch.zeros(len(parts), max_blocks, dtype=torch.int32, device=device)
    for i, (_, _, b) in enumerate(parts):
        block_tables[i, : b.numel()] = b
    query = torch.cat([q for q, _, _ in parts])
    output = query.new_empty(*query.shape[:-1], value_cache.shape[-1])
    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=cu,
        seqused_k=torch.tensor(
            [n for _, n, _ in parts], dtype=torch.int32, device=device
        ),
        max_seqlen_q=max(min_seqlen_q, max(lens)),
        max_seqlen_k=max(n for _, n, _ in parts),
        softmax_scale=query.shape[-1] ** -0.5,
        causal=True,
        window_size=window_size,
        block_table=block_tables,
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        sinks=sinks,
        deterministic=deterministic,
        backend=backend,
    )
    return output.split(lens)


@requires_det_prefill
@pytest.mark.parametrize(
    "num_heads,head_size,head_size_v,sliding_window,use_sinks",
    [
        ((64, 8), 64, 64, None, True),
        ((64, 8), 64, 64, 128, True),
        ((32, 8), 128, 128, None, False),
        ((32, 8), 128, 64, None, False),
    ],
)
@torch.inference_mode()
def test_triton_unified_attn_deterministic_prefill(
    num_heads, head_size, head_size_v, sliding_window, use_sinks
) -> None:
    """With deterministic=True a prompt's rows are the same bits however the prompt
    is extended: whole, over a cached prefix of any length, in chunks cut anywhere,
    or beside batchmates of other lengths (including one-token extends)."""
    rng = random.Random(0)
    torch.manual_seed(0)
    device, block_size = "cuda", 16
    num_query_heads, num_kv_heads = num_heads
    num_blocks = 2 * 8192 // block_size
    key_cache = torch.randn(
        num_blocks,
        block_size,
        num_kv_heads,
        head_size,
        dtype=torch.bfloat16,
        device=device,
    )
    value_cache = torch.randn(
        num_blocks,
        block_size,
        num_kv_heads,
        head_size_v,
        dtype=torch.bfloat16,
        device=device,
    )
    sinks = (
        torch.randn(num_query_heads, dtype=torch.float32, device=device)
        if use_sinks
        else None
    )
    window_size = (sliding_window - 1, 0) if sliding_window else (-1, -1)

    def prompt(n):
        blocks = torch.randint(
            0,
            num_blocks,
            ((n + block_size - 1) // block_size,),
            dtype=torch.int32,
            device=device,
        )
        q = torch.randn(
            n, num_query_heads, head_size, dtype=torch.bfloat16, device=device
        )
        return q, blocks

    def run(parts):
        return _prefill_batch(parts, key_cache, value_cache, window_size, sinks)

    for total in (7, 129, 1031, 4097):
        q, blocks = prompt(total)
        whole = run([(q, total, blocks)])[0]
        ref = ref_paged_attn(
            query=q,
            key_cache=key_cache,
            value_cache=value_cache,
            query_lens=[total],
            kv_lens=[total],
            block_tables=blocks.unsqueeze(0),
            scale=head_size**-0.5,
            out_dtype=torch.bfloat16,
            sliding_window=sliding_window,
            sinks=sinks,
        )
        torch.testing.assert_close(whole, ref, atol=2e-2, rtol=2e-2)
        cuts = sorted({1, total - 1, *rng.sample(range(1, total), min(4, total - 1))})
        for cached in cuts:
            tail = run([(q[cached:], total, blocks)])[0]
            assert _same_bits(
                tail, whole[cached:]
            ), f"{total - cached} rows over {cached} cached differ from the whole prompt"
        ends = cuts + [total]
        chunks = [run([(q[a:b], b, blocks)])[0] for a, b in zip([0] + cuts, ends)]
        assert _same_bits(torch.cat(chunks), whole), "the chunked prompt differs"
        for bs in (2, 9, 33):
            mates = []
            for _ in range(bs - 1):
                n = rng.choice((1, 2, rng.randrange(1, 2048)))
                mq, mb = prompt(n)
                mates.append((mq, n, mb))
            pos = rng.randrange(bs)
            cached = rng.choice(cuts)
            parts = mates[:pos] + [(q[cached:], total, blocks)] + mates[pos:]
            assert _same_bits(run(parts)[pos], whole[cached:]), (
                f"the prompt's last {total - cached} rows at position {pos} of {bs} "
                "differ from the whole prompt"
            )


@pytest.mark.parametrize(
    ("max_seqlen_k", "num_2d_prgms", "expected_2d"),
    [
        (2048, 4, True),
        (2048, 16, True),
        (2049, 15, False),
        (2049, 16, False),
        (2049, 17, True),
    ],
)
def test_use_2d_kernel_gfx1201_config_boundaries(
    monkeypatch, max_seqlen_k, num_2d_prgms, expected_2d
):
    from types import SimpleNamespace

    from aiter.ops.triton.attention import unified_attention as ua_mod
    from aiter.ops.triton.utils import unified_attention_utils as uau

    monkeypatch.setattr(ua_mod, "DEVICE_ARCH", "gfx1201")
    monkeypatch.setattr(ua_mod, "IS_DEVICE_ARCH_GFX12", False)
    monkeypatch.setattr(uau.arch_info, "get_arch", lambda: "gfx1201")
    uau._get_unified_attention_config_cached.cache_clear()
    try:
        # 64 CUs -> target_num_prgms = 256; USE_2D_PRGM_GATE_DIV = 16 -> gate = 16
        params = SimpleNamespace(
            sliding_window=0,
            max_seqlen_q=1,
            max_seqlen_k=max_seqlen_k,
            head_size=256,
            head_size_v=256,
            all_decode=True,
            shuffled_kv_cache=False,
            block_size=64,
            q_dtype=torch.bfloat16,
            kv_cache_dtype=torch.bfloat16,
            v_cache_dtype=torch.bfloat16,
            num_seqs=1,
            num_queries_per_kv=4,
            num_sms=64,
            target_num_prgms=256,
            num_2d_prgms=num_2d_prgms,
        )
        assert ua_mod.use_2d_kernel(params, backend="triton") is expected_2d
    finally:
        uau._get_unified_attention_config_cached.cache_clear()


_DECODE_192 = [(1, 2049), (1, 517)]
_VERIFY_192 = [(8, 8200), (8, 517), (1, 8193), (8, 64)]
_VERIFY_192_LARGE = [(8, 600 + 7 * i) for i in range(128)]


@pytest.mark.parametrize(
    "seq_lens, v_head_size, dtype",
    [
        # decode, 3D split-KV
        (_DECODE_192, 128, torch.bfloat16),
        # spec-decode verify, 3D split-KV, next to a decode row; 4 * 8200 KV rows
        # reach the KV_GEQ_32768 entries. Also fp16, and V head 192 (= Q/K head),
        # which keeps the padded dot.
        (_VERIFY_192, 128, torch.bfloat16),
        (_VERIFY_192, 128, torch.float16),
        (_VERIFY_192, None, torch.bfloat16),
        # verify under 32768 KV rows (4 * 2049): the single padded dot
        ([(16, 2049), (3, 517), (1, 1025), (16, 64)], 128, torch.bfloat16),
        # a long prefill chunk, 2D
        ([(2048, 2048)], 128, torch.bfloat16),
    ],
)
def test_triton_unified_attn_split_head(seq_lens, v_head_size, dtype):
    # Q/K head 192 with V head 128 on page-1 16-bit caches reaches the gfx950
    # configs that set HEAD_SIZE_LO / HEAD_SIZE_HI; fp16 shares bf16's config tag.
    # Only the pages the block table needs: test_triton_unified_attn skips queries
    # over 1024 tokens with more than 2048 pages.
    test_triton_unified_attn(
        seq_lens=seq_lens,
        num_heads=(16, 1),
        head_size=192,
        sliding_window=None,
        block_size=1,
        soft_cap=None,
        num_blocks=len(seq_lens) * max(kv_len for _, kv_len in seq_lens),
        q_dtype=dtype,
        kv_dtype=dtype,
        out_dtype=dtype,
        use_q_descale=False,
        use_kv_descale=False,
        use_out_scale=False,
        shuffled_kv_cache=False,
        backend="triton",
        v_head_size=v_head_size,
    )


@pytest.mark.parametrize(
    "seq_lens, num_heads, head_size, v_head_size, sliding_window, backend",
    [
        # verify batches over 4 2D programs per CU at 256 CUs: 16 query heads on
        # 1 KV head with no backend, which is the arch default, and on 16 KV heads
        (_VERIFY_192_LARGE, (16, 1), 192, 128, None, None),
        (_VERIFY_192_LARGE[:48], (16, 16), 192, 128, None, "triton"),
        # a Q/K head under 192 with V head 192: verify and a prefill chunk
        (_VERIFY_192, (16, 1), 128, 192, None, "triton"),
        ([(2048, 2048)], (16, 1), 128, 192, None, "triton"),
        # decode with a 128-key window
        (_DECODE_192, (16, 1), 192, 128, 128, "triton"),
    ],
)
def test_triton_unified_attn_head192_page1(
    seq_lens, num_heads, head_size, v_head_size, sliding_window, backend
):
    # Page-1 bf16 calls at, and next to, the shape of the gfx950 head-192 configs:
    # Q/K head 192 with V head 128.
    test_triton_unified_attn(
        seq_lens=seq_lens,
        num_heads=num_heads,
        head_size=head_size,
        sliding_window=sliding_window,
        block_size=1,
        soft_cap=None,
        num_blocks=len(seq_lens) * max(kv_len for _, kv_len in seq_lens),
        q_dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        use_q_descale=False,
        use_kv_descale=False,
        use_out_scale=False,
        shuffled_kv_cache=False,
        backend=backend,
        v_head_size=v_head_size,
    )
