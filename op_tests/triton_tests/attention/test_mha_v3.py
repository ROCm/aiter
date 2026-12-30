# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import math

import pytest
import torch
from einops import rearrange, repeat

from aiter.ops.triton._triton_kernels.attention.dao_ai.utils import (
    ANY_FP8_ARCHS,
)
from aiter.ops.triton.attention.mha_v3 import (
    flash_attn_fp8_func,
    flash_attn_func,
    flash_attn_varlen_fp8_func,
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.types import get_fp8_e4m3_dtype
from aiter.test_mha_common import (
    attention_ref as _mha_common_attention_ref,
)
from aiter.test_mha_common import (
    attention_ref_with_tol,
    generate_qkv,
    generate_random_padding_mask,
)

_arch = get_arch()
_supports_fp8 = _arch in ANY_FP8_ARCHS

SEED = 0


# adopted from
# https://github.com/Dao-AILab/flash-attention/blob/main/hopper/test_flash_attn_triton_amd.py#L628-L959


def construct_local_mask(
    seqlen_q,
    seqlen_k,
    window_size=(-1, -1),
    query_padding_mask=None,
    key_padding_mask=None,
    device=None,
    key_leftpad=None,
):
    row_idx = rearrange(
        torch.arange(seqlen_q, device=device, dtype=torch.long), "s -> s 1"
    )
    col_idx = torch.arange(seqlen_k, device=device, dtype=torch.long)
    if key_leftpad is not None:
        key_leftpad = rearrange(key_leftpad, "b -> b 1 1 1")
        col_idx = repeat(col_idx, "s -> b 1 1 s", b=key_leftpad.shape[0])
        col_idx = torch.where(col_idx >= key_leftpad, col_idx - key_leftpad, 2**32)
    sk = (
        seqlen_k
        if key_padding_mask is None
        else rearrange(key_padding_mask.sum(-1), "b -> b 1 1 1")
    )
    sq = (
        seqlen_q
        if query_padding_mask is None
        else rearrange(query_padding_mask.sum(-1), "b -> b 1 1 1")
    )
    # Each side masks where its bound is set; a negative bound is UNBOUNDED on that side
    # (matches the kernel's `WINDOW_SIZE_* < 0` semantics). (-1, -1) is dense and never
    # reaches this helper. No right-edge cap is needed: col_idx < seqlen_k already.
    right_mask = col_idx > row_idx + sk - sq + window_size[1]
    left_mask = col_idx < row_idx + sk - sq - window_size[0]
    if window_size[0] < 0:
        return right_mask
    if window_size[1] < 0:
        return left_mask
    return torch.logical_or(left_mask, right_mask)


def attention_ref(
    q,
    k,
    v,
    query_padding_mask=None,
    key_padding_mask=None,
    attn_bias=None,
    dropout_p=0.0,
    dropout_mask=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    upcast=True,
    reorder_ops=False,
    key_leftpad=None,
):
    """
    q: (batch_size, seqlen_q, nheads, head_dim)
    k: (batch_size, seqlen_k, nheads_k, head_dim)
    v: (batch_size, seqlen_k, nheads_k, head_dim)
    """
    if causal:
        window_size = (window_size[0], 0)
    dtype_og = q.dtype
    if upcast:
        q, k, v = q.float(), k.float(), v.float()
    seqlen_q, seqlen_k = q.shape[1], k.shape[1]
    k = repeat(k, "b s h d -> b s (h g) d", g=q.shape[2] // k.shape[2])
    v = repeat(v, "b s h d -> b s (h g) d", g=q.shape[2] // v.shape[2])
    d = q.shape[-1]
    if not reorder_ops:
        scores = torch.einsum("bthd,bshd->bhts", q / math.sqrt(d), k)
    else:
        scores = torch.einsum("bthd,bshd->bhts", q, k / math.sqrt(d))
    if softcap > 0:
        scores = scores / softcap
        scores = scores.tanh()
        scores = scores * softcap
    if key_padding_mask is not None:
        scores.masked_fill_(
            rearrange(~key_padding_mask, "b s -> b 1 1 s"), float("-inf")
        )
    if window_size[0] >= 0 or window_size[1] >= 0:
        local_mask = construct_local_mask(
            seqlen_q,
            seqlen_k,
            window_size,
            query_padding_mask,
            key_padding_mask,
            q.device,
            key_leftpad=key_leftpad,
        )
        scores.masked_fill_(local_mask, float("-inf"))
    if attn_bias is not None:
        scores = scores + attn_bias
    attention = torch.softmax(scores, dim=-1).to(v.dtype)
    if window_size[0] >= 0 or window_size[1] >= 0:
        attention = attention.masked_fill(
            torch.all(local_mask, dim=-1, keepdim=True), 0.0
        )
    if query_padding_mask is not None:
        attention = attention.masked_fill(
            rearrange(~query_padding_mask, "b s -> b 1 s 1"), 0.0
        )
    dropout_scaling = 1.0 / (1 - dropout_p)
    if dropout_mask is not None:
        attention_drop = attention.masked_fill(~dropout_mask, 0.0)
    else:
        attention_drop = attention
    output = torch.einsum("bhts,bshd->bthd", attention_drop, v * dropout_scaling)
    if query_padding_mask is not None:
        output.masked_fill_(rearrange(~query_padding_mask, "b s -> b s 1 1"), 0.0)
    return output.to(dtype=dtype_og), attention.to(dtype=dtype_og)


def _generate_block_kvcache(
    seqlen_k, paged_kv_block_size, batch_size, nheads_k, d, device, dtype
):
    """Create a paged KV cache with a random block table, returning both the
    paged tensors and the equivalent dense view for reference comparison."""
    num_blocks = math.ceil(seqlen_k / paged_kv_block_size) * batch_size * 3
    k_cache_paged = torch.randn(
        num_blocks, paged_kv_block_size, nheads_k, d, device=device, dtype=dtype
    )
    v_cache_paged = torch.randn(
        num_blocks, paged_kv_block_size, nheads_k, d, device=device, dtype=dtype
    )
    block_table = rearrange(
        torch.randperm(num_blocks, dtype=torch.int32, device=device),
        "(b nblocks) -> b nblocks",
        b=batch_size,
    )
    k_cache = rearrange(
        k_cache_paged[block_table.to(dtype=torch.long).flatten()],
        "(b nblocks) block_size ... -> b (nblocks block_size) ...",
        b=batch_size,
    )[:, :seqlen_k]
    v_cache = rearrange(
        v_cache_paged[block_table.to(dtype=torch.long).flatten()],
        "(b nblocks) block_size ... -> b (nblocks block_size) ...",
        b=batch_size,
    )[:, :seqlen_k]
    return k_cache, v_cache, block_table, k_cache_paged, v_cache_paged, num_blocks


def _generate_interleaved_block_kvcache(
    seqlen_k, paged_kv_block_size, batch_size, nheads_k, d, device, dtype
):
    """Paged KV cache stored block-major with K and V interleaved per block
    ([num_blocks, 2, block_size, nheads_k, d]) -- the layout vLLM hybrid
    attention+mamba models use.

    The per-component K/V caches are *non-contiguous* views of the backing
    buffer: their block stride is ``2 * block_size * nheads_k * d`` (twice what a
    contiguous ``[num_blocks, block_size, nheads_k, d]`` cache would have). This
    is the case the split-K decode kernel must honor by reading the real
    ``stride(0)`` instead of assuming ``block_size * slot_stride``.
    """
    num_blocks = math.ceil(seqlen_k / paged_kv_block_size) * batch_size * 3
    kv_cache_paged = torch.randn(
        num_blocks,
        2,
        paged_kv_block_size,
        nheads_k,
        d,
        device=device,
        dtype=dtype,
    )
    k_cache_paged = kv_cache_paged[:, 0]  # non-contiguous view, stride(0) = 2*...
    v_cache_paged = kv_cache_paged[:, 1]
    block_table = rearrange(
        torch.randperm(num_blocks, dtype=torch.int32, device=device),
        "(b nblocks) -> b nblocks",
        b=batch_size,
    )
    k_cache = rearrange(
        k_cache_paged[block_table.to(dtype=torch.long).flatten()],
        "(b nblocks) block_size ... -> b (nblocks block_size) ...",
        b=batch_size,
    )[:, :seqlen_k]
    v_cache = rearrange(
        v_cache_paged[block_table.to(dtype=torch.long).flatten()],
        "(b nblocks) block_size ... -> b (nblocks block_size) ...",
        b=batch_size,
    )[:, :seqlen_k]
    return k_cache, v_cache, block_table, k_cache_paged, v_cache_paged, num_blocks


@pytest.mark.parametrize("mha_type", ["mha", "gqa"])
@pytest.mark.parametrize("new_kv", [False, True])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("seqlen_new_eq_seqlen_q", [True, False])
@pytest.mark.parametrize("paged_kv_block_size", [None, 256])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (1, 339),
        (3, 1024),
        (3, 799),
        (64, 2048),
        (128, 128),
        (8, 3131),
        (1, 1024),
    ],
)
@pytest.mark.parametrize("d", [64, 128])
def test_flash_attn_kvcache(
    seqlen_q,
    seqlen_k,
    d,
    paged_kv_block_size,
    seqlen_new_eq_seqlen_q,
    causal,
    new_kv,
    mha_type,
):
    dtype = torch.bfloat16
    if seqlen_q > seqlen_k and new_kv:
        pytest.skip()

    device = "cuda"
    torch.random.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    batch_size = 2
    nheads = 6
    nheads_k = nheads if mha_type == "mha" else (1 if mha_type == "mqa" else 3)
    assert nheads % nheads_k == 0

    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)

    seqlen_new = (
        seqlen_q
        if seqlen_new_eq_seqlen_q
        else torch.randint(1, seqlen_q + 1, (1,), device=device).item()
    )
    if new_kv:
        k = torch.randn(batch_size, seqlen_new, nheads_k, d, device=device, dtype=dtype)
        v = torch.randn(batch_size, seqlen_new, nheads_k, d, device=device, dtype=dtype)
    else:
        k, v = None, None

    if paged_kv_block_size is None:
        k_cache = torch.randn(
            batch_size, seqlen_k, nheads_k, d, device=device, dtype=dtype
        )
        v_cache = torch.randn(
            batch_size, seqlen_k, nheads_k, d, device=device, dtype=dtype
        )
        block_table = None
    else:
        (
            k_cache,
            v_cache,
            block_table,
            k_cache_paged,
            v_cache_paged,
            _num_blocks,
        ) = _generate_block_kvcache(
            seqlen_k, paged_kv_block_size, batch_size, nheads_k, d, device, dtype
        )

    cache_seqlens = torch.randint(
        0 if new_kv else 1,
        (seqlen_k - seqlen_new + 1) if new_kv else (seqlen_k + 1),
        (batch_size,),
        dtype=torch.int32,
        device=device,
    )

    arange = rearrange(torch.arange(seqlen_k, device=device), "s -> 1 s")
    cache_seqlens_expanded = rearrange(cache_seqlens, "b -> b 1")
    key_padding_mask = arange < cache_seqlens_expanded + (seqlen_new if new_kv else 0)

    k_cache_ref = k_cache.clone()
    v_cache_ref = v_cache.clone()
    if new_kv:
        update_mask = torch.logical_and(
            cache_seqlens_expanded <= arange,
            arange < cache_seqlens_expanded + seqlen_new,
        )
        k_cache_ref[update_mask] = rearrange(k, "b s ... -> (b s) ...")
        v_cache_ref[update_mask] = rearrange(v, "b s ... -> (b s) ...")

    k_cache_rep = repeat(k_cache_ref, "b s h d -> b s (h g) d", g=nheads // nheads_k)
    v_cache_rep = repeat(v_cache_ref, "b s h d -> b s (h g) d", g=nheads // nheads_k)

    out = flash_attn_with_kvcache(
        q,
        k_cache if paged_kv_block_size is None else k_cache_paged,
        v_cache if paged_kv_block_size is None else v_cache_paged,
        k,
        v,
        cache_seqlens=cache_seqlens,
        page_table=block_table,
        causal=causal,
    )
    torch.cuda.synchronize()

    if isinstance(out, tuple):
        out = out[0]
    out = out.to(dtype)

    out_ref, _ = attention_ref(
        q,
        k_cache_rep,
        v_cache_rep,
        None,
        key_padding_mask,
        None,
        0.0,
        None,
        causal=causal,
        window_size=(-1, -1),
    )

    out_pt, _ = attention_ref(
        q,
        k_cache_rep,
        v_cache_rep,
        None,
        key_padding_mask,
        None,
        0.0,
        None,
        causal=causal,
        window_size=(-1, -1),
        upcast=False,
        reorder_ops=True,
    )

    if new_kv:
        if paged_kv_block_size is None:
            k_cache_select = k_cache
            v_cache_select = v_cache
        else:
            k_cache_select = rearrange(
                k_cache_paged[block_table.to(dtype=torch.long).flatten()],
                "(b nblocks) block_size ... -> b (nblocks block_size) ...",
                b=batch_size,
            )[:, :seqlen_k]
            v_cache_select = rearrange(
                v_cache_paged[block_table.to(dtype=torch.long).flatten()],
                "(b nblocks) block_size ... -> b (nblocks block_size) ...",
                b=batch_size,
            )[:, :seqlen_k]
        assert torch.allclose(
            k_cache_select, k_cache_ref, rtol=1e-3, atol=1e-3
        ), "k_cache was not updated correctly"
        assert torch.equal(
            v_cache_select, v_cache_ref
        ), "v_cache was not updated correctly"

    pt_max_diff = (out_pt - out_ref).abs().max().item()
    our_max_diff = (out - out_ref).abs().max().item()
    mult = 3
    assert our_max_diff <= mult * pt_max_diff + 1e-5, (
        f"Output max diff {our_max_diff:.6e} exceeds "
        f"{mult}x Pytorch baseline diff {pt_max_diff:.6e} + 1e-5"
    )


# Decode + sliding window: test_flash_attn_kvcache's big matrix hardcodes a dense window,
# so the decode kernel's SWA path was untested. This covers it over a few window shapes
# without multiplying that matrix. The decode kernel masks the window off the same
# `seqlen_k - seqlen_q` shift the reference uses (fwd_decode.py), so window_size threads
# straight into the kernel call and attention_ref. The cache is FULL (cache_seqlens =
# seqlen_k): a look-back window over a partial cache can fall entirely in the padding
# (empty softmax -> NaN), which is a positioning concern, not the window path under test.
@pytest.mark.parametrize("mha_type", ["mha", "gqa"])
@pytest.mark.parametrize(
    "causal, window_size",
    [
        (True, (256, 0)),  # causal sliding window (the common decode SWA)
        (False, (256, 256)),  # non-causal symmetric window
        (False, (-1, 128)),  # non-causal infinite-left window
        (False, (128, -1)),  # non-causal infinite-right window
    ],
)
@pytest.mark.parametrize("seqlen_q, seqlen_k", [(1, 1024), (8, 2048)])
@pytest.mark.parametrize("d", [128])
def test_flash_attn_kvcache_sliding_window(
    seqlen_q, seqlen_k, d, causal, window_size, mha_type
):
    dtype = torch.bfloat16
    device = "cuda"
    torch.random.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    batch_size = 2
    nheads = 6
    nheads_k = nheads if mha_type == "mha" else 3
    assert nheads % nheads_k == 0

    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)
    k_cache = torch.randn(batch_size, seqlen_k, nheads_k, d, device=device, dtype=dtype)
    v_cache = torch.randn(batch_size, seqlen_k, nheads_k, d, device=device, dtype=dtype)

    # Full cache -> no key padding, and the window always overlaps the valid region.
    cache_seqlens = torch.full(
        (batch_size,), seqlen_k, dtype=torch.int32, device=device
    )
    key_padding_mask = torch.ones(batch_size, seqlen_k, dtype=torch.bool, device=device)

    k_cache_rep = repeat(k_cache, "b s h d -> b s (h g) d", g=nheads // nheads_k)
    v_cache_rep = repeat(v_cache, "b s h d -> b s (h g) d", g=nheads // nheads_k)

    out = flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        cache_seqlens=cache_seqlens,
        causal=causal,
        window_size=window_size,
    )
    torch.cuda.synchronize()
    if isinstance(out, tuple):
        out = out[0]
    out = out.to(dtype)

    out_ref, _ = attention_ref(
        q,
        k_cache_rep,
        v_cache_rep,
        None,
        key_padding_mask,
        None,
        0.0,
        None,
        causal=causal,
        window_size=window_size,
    )
    out_pt, _ = attention_ref(
        q,
        k_cache_rep,
        v_cache_rep,
        None,
        key_padding_mask,
        None,
        0.0,
        None,
        causal=causal,
        window_size=window_size,
        upcast=False,
        reorder_ops=True,
    )

    pt_max_diff = (out_pt - out_ref).abs().max().item()
    our_max_diff = (out - out_ref).abs().max().item()
    mult = 3
    assert our_max_diff <= mult * pt_max_diff + 1e-5, (
        f"Output max diff {our_max_diff:.6e} exceeds "
        f"{mult}x Pytorch baseline diff {pt_max_diff:.6e} + 1e-5"
    )


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("softmax_scale", [None, 1.0])
def test_flash_attn_kvcache_fp8_softmax_scale(d, softmax_scale):
    """The FP8 kvcache path applies softmax_scale to the scores, not to the FP8 Q.

    A Q multiplied by softmax_scale * log2(e) and rounded back to FP8 moves every
    score. With the default scale and a Q of 1, -5.2 in log2 units becomes -5.41
    (d = 64) or -5.10 (d = 128); with a scale of 1, the largest FP8 value times
    log2(e) does not fit in FP8 at all. Each query has one score of 0 and 32 of
    -5.2; with V = 0 at the peak and 1 elsewhere the output is the share of those
    32. The operands themselves are exact in FP8.
    """
    if not _supports_fp8:
        pytest.skip(f"FP8 not supported on {_arch}")

    fp8 = get_fp8_e4m3_dtype()
    heads, seqlen_q, seqlen_k = 2, 16, 33
    scale = d**-0.5 if softmax_scale is None else softmax_scale
    q_value = 1.0 if softmax_scale is None else torch.finfo(fp8).max
    q = torch.zeros((1, seqlen_q, heads, d), dtype=torch.float32, device="cuda")
    k = torch.zeros((1, seqlen_k, heads, d), dtype=torch.float32, device="cuda")
    v = torch.ones((1, seqlen_k, heads, d), dtype=torch.float32, device="cuda")
    q[..., 0] = q_value
    k[:, 1:, :, 0] = -1.0
    v[:, 0] = 0.0
    # score = q8 . k8 * q_descale * k_descale * scale = -5.2 * ln(2) off the peak
    q_descale = torch.full(
        (1, heads),
        5.2 * math.log(2.0) / (q_value * scale),
        dtype=torch.float32,
        device="cuda",
    )
    ones = torch.ones((1, heads), dtype=torch.float32, device="cuda")

    out = flash_attn_with_kvcache(
        q.to(fp8),
        k.to(fp8),
        v.to(fp8),
        cache_seqlens=seqlen_k,
        causal=False,
        softmax_scale=softmax_scale,
        q_descale=q_descale,
        k_descale=ones,
        v_descale=ones,
    )

    tail = (seqlen_k - 1) * 2.0**-5.2
    expected = torch.full_like(out.float(), tail / (1.0 + tail))
    torch.testing.assert_close(out.float(), expected, atol=0.01, rtol=0.0)


@pytest.mark.parametrize("mha_type", ["mha", "gqa"])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("paged_kv_block_size", [16, 256])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (1, 339),
        (3, 1024),
        (17, 156),
    ],
)
@pytest.mark.parametrize("d", [64, 128])
def test_flash_attn_kvcache_noncontiguous_paged(
    seqlen_q,
    seqlen_k,
    d,
    paged_kv_block_size,
    causal,
    mha_type,
):
    """Paged decode against a non-contiguous (K/V-interleaved) paged cache.

    Regression guard for the split-K decode kernel previously hard-coding the
    paged block stride as ``block_size * slot_stride`` (contiguous-only). With an
    interleaved ``[num_blocks, 2, block_size, nheads_k, d]`` cache the real block
    stride is ``2 * block_size * nheads_k * d``; before the fix the kernel read
    K/V-straddling block memory and produced garbage attention. The dense
    reference is gathered from the same paged buffer, so this pins correct
    numerics for any regular paged layout, contiguous or interleaved.
    """
    dtype = torch.bfloat16
    device = "cuda"
    torch.random.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    batch_size = 2
    nheads = 6
    nheads_k = nheads if mha_type == "mha" else 3
    assert nheads % nheads_k == 0

    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)

    (
        k_cache,
        v_cache,
        block_table,
        k_cache_paged,
        v_cache_paged,
        _num_blocks,
    ) = _generate_interleaved_block_kvcache(
        seqlen_k, paged_kv_block_size, batch_size, nheads_k, d, device, dtype
    )

    # Sanity: the views must really be non-contiguous (block stride == 2x), else
    # this test would silently degrade to the contiguous case and stop guarding
    # the fix.
    assert not k_cache_paged.is_contiguous()
    assert not v_cache_paged.is_contiguous()
    assert k_cache_paged.stride(0) == 2 * paged_kv_block_size * nheads_k * d

    cache_seqlens = torch.randint(
        1, seqlen_k + 1, (batch_size,), dtype=torch.int32, device=device
    )

    arange = rearrange(torch.arange(seqlen_k, device=device), "s -> 1 s")
    key_padding_mask = arange < rearrange(cache_seqlens, "b -> b 1")

    k_cache_rep = repeat(k_cache, "b s h d -> b s (h g) d", g=nheads // nheads_k)
    v_cache_rep = repeat(v_cache, "b s h d -> b s (h g) d", g=nheads // nheads_k)

    out = flash_attn_with_kvcache(
        q,
        k_cache_paged,
        v_cache_paged,
        cache_seqlens=cache_seqlens,
        page_table=block_table,
        causal=causal,
    )
    torch.cuda.synchronize()
    if isinstance(out, tuple):
        out = out[0]
    out = out.to(dtype)

    out_ref, _ = attention_ref(
        q,
        k_cache_rep,
        v_cache_rep,
        None,
        key_padding_mask,
        None,
        0.0,
        None,
        causal=causal,
        window_size=(-1, -1),
    )
    out_pt, _ = attention_ref(
        q,
        k_cache_rep,
        v_cache_rep,
        None,
        key_padding_mask,
        None,
        0.0,
        None,
        causal=causal,
        window_size=(-1, -1),
        upcast=False,
        reorder_ops=True,
    )

    pt_max_diff = (out_pt - out_ref).abs().max().item()
    our_max_diff = (out - out_ref).abs().max().item()
    mult = 3
    assert our_max_diff <= mult * pt_max_diff + 1e-5, (
        f"Non-contiguous paged output max diff {our_max_diff:.6e} exceeds "
        f"{mult}x Pytorch baseline diff {pt_max_diff:.6e} + 1e-5"
    )

    # The exact same data laid out in a *contiguous* paged cache must produce the
    # same result -- this directly pins the kernel to the real block stride
    # rather than the contiguous-only assumption.
    out_contig = flash_attn_with_kvcache(
        q,
        k_cache_paged.contiguous(),
        v_cache_paged.contiguous(),
        cache_seqlens=cache_seqlens,
        page_table=block_table,
        causal=causal,
    )
    torch.cuda.synchronize()
    if isinstance(out_contig, tuple):
        out_contig = out_contig[0]
    out_contig = out_contig.to(dtype)
    contig_diff = (out - out_contig).abs().max().item()
    assert contig_diff < 1e-5, (
        f"Non-contiguous vs contiguous paged cache differ by {contig_diff:.6e} "
        "(> 1e-5): the kernel is not honoring the real paged block stride"
    )


# torch.compile tests
@pytest.mark.parametrize("new_kv", [False, True])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("mha_type", ["mha", "gqa"])
def test_flash_attn_kvcache_torch_compile(
    mha_type,
    causal,
    new_kv,
):
    d = 128
    device = "cuda"
    torch.random.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    batch_size = 2
    seqlen_q = 1
    seqlen_k = 1024
    nheads = 6
    nheads_k = nheads if mha_type == "mha" else 3
    dtype = torch.bfloat16

    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)
    k_cache = torch.randn(batch_size, seqlen_k, nheads_k, d, device=device, dtype=dtype)
    v_cache = torch.randn(batch_size, seqlen_k, nheads_k, d, device=device, dtype=dtype)
    cache_seqlens = torch.randint(
        1, seqlen_k + 1, (batch_size,), dtype=torch.int32, device=device
    )

    if new_kv:
        k_new = torch.randn(
            batch_size, seqlen_q, nheads_k, d, device=device, dtype=dtype
        )
        v_new = torch.randn(
            batch_size, seqlen_q, nheads_k, d, device=device, dtype=dtype
        )
    else:
        k_new, v_new = None, None

    def fn(q, k_cache, v_cache, k_new, v_new, cache_seqlens):
        return flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            k=k_new,
            v=v_new,
            cache_seqlens=cache_seqlens,
            causal=causal,
        )

    k_cache_eager = k_cache.clone()
    v_cache_eager = v_cache.clone()
    out_eager = fn(q, k_cache_eager, v_cache_eager, k_new, v_new, cache_seqlens.clone())
    if isinstance(out_eager, tuple):
        out_eager = out_eager[0]
    torch.cuda.synchronize()

    compiled_fn = torch.compile(fn, dynamic=False)
    k_cache_compiled = k_cache.clone()
    v_cache_compiled = v_cache.clone()
    out_compiled = compiled_fn(
        q, k_cache_compiled, v_cache_compiled, k_new, v_new, cache_seqlens.clone()
    )
    if isinstance(out_compiled, tuple):
        out_compiled = out_compiled[0]
    torch.cuda.synchronize()

    assert not torch.isnan(out_compiled).any(), "torch.compile produced NaN"
    diff = (out_eager - out_compiled).abs().max().item()
    assert diff < 1e-5, f"torch.compile vs eager max diff {diff:.6e} exceeds 1e-5"


# Manual graph capture tests


@pytest.mark.parametrize("new_kv", [False, True])
@pytest.mark.parametrize("mha_type", ["mha", "gqa"])
def test_flash_attn_kvcache_graph_capture(mha_type, new_kv):
    d = 128
    device = "cuda"
    torch.random.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    batch_size = 2
    seqlen_q = 1
    seqlen_k = 4096
    initial_cache_len = 128
    nheads = 8
    nheads_k = nheads if mha_type == "mha" else 2
    dtype = torch.bfloat16

    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)
    k_cache = torch.randn(batch_size, seqlen_k, nheads_k, d, device=device, dtype=dtype)
    v_cache = torch.randn(batch_size, seqlen_k, nheads_k, d, device=device, dtype=dtype)
    cache_seqlens = torch.full(
        (batch_size,), initial_cache_len, dtype=torch.int32, device=device
    )

    if new_kv:
        k_new = torch.randn(
            batch_size, seqlen_q, nheads_k, d, device=device, dtype=dtype
        )
        v_new = torch.randn(
            batch_size, seqlen_q, nheads_k, d, device=device, dtype=dtype
        )
    else:
        k_new, v_new = None, None

    q_orig = q.clone()
    k_cache_orig = k_cache.clone()
    v_cache_orig = v_cache.clone()
    k_new_orig = k_new.clone() if k_new is not None else None
    v_new_orig = v_new.clone() if v_new is not None else None

    # warmup (Triton JIT compiles kernels on first invocation)
    for _ in range(3):
        _ = flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            k=k_new,
            v=v_new,
            cache_seqlens=cache_seqlens,
            causal=True,
        )
    torch.cuda.synchronize()

    # reset buffers
    q.copy_(q_orig)
    k_cache.copy_(k_cache_orig)
    v_cache.copy_(v_cache_orig)
    cache_seqlens.fill_(initial_cache_len)
    if k_new is not None:
        k_new.copy_(k_new_orig)
        v_new.copy_(v_new_orig)

    # capture graph
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_graph = flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            k=k_new,
            v=v_new,
            cache_seqlens=cache_seqlens,
            causal=True,
        )

    # reset again before first replay so state is identical to eager
    q.copy_(q_orig)
    k_cache.copy_(k_cache_orig)
    v_cache.copy_(v_cache_orig)
    cache_seqlens.fill_(initial_cache_len)
    if k_new is not None:
        k_new.copy_(k_new_orig)
        v_new.copy_(v_new_orig)

    g.replay()
    torch.cuda.synchronize()

    if isinstance(out_graph, tuple):
        out_graph = out_graph[0]

    q_eager = q_orig.clone()
    k_cache_eager = k_cache_orig.clone()
    v_cache_eager = v_cache_orig.clone()
    cache_seqlens_eager = torch.full(
        (batch_size,), initial_cache_len, dtype=torch.int32, device=device
    )
    out_eager = flash_attn_with_kvcache(
        q_eager,
        k_cache_eager,
        v_cache_eager,
        k=k_new_orig,
        v=v_new_orig,
        cache_seqlens=cache_seqlens_eager,
        causal=True,
    )
    torch.cuda.synchronize()

    if isinstance(out_eager, tuple):
        out_eager = out_eager[0]

    assert not torch.isnan(out_graph).any(), "graph replay 1 produced NaN"
    diff1 = (out_eager - out_graph).abs().max().item()
    assert diff1 < 1e-5, f"graph replay 1 vs eager max diff {diff1:.6e} exceeds 1e-5"

    # second replay with new data (simulates next decode step)
    q_new_data = torch.randn_like(q)
    q.copy_(q_new_data)
    k_cache.copy_(k_cache_orig)
    v_cache.copy_(v_cache_orig)
    new_cache_len = 256
    cache_seqlens.fill_(new_cache_len)
    if k_new is not None:
        k_new_data = torch.randn_like(k_new)
        v_new_data = torch.randn_like(v_new)
        k_new.copy_(k_new_data)
        v_new.copy_(v_new_data)
    else:
        k_new_data, v_new_data = None, None

    g.replay()
    torch.cuda.synchronize()

    out_graph_2 = out_graph.clone()

    out_eager_2 = flash_attn_with_kvcache(
        q_new_data,
        k_cache_orig.clone(),
        v_cache_orig.clone(),
        k=k_new_data,
        v=v_new_data,
        cache_seqlens=torch.full(
            (batch_size,), new_cache_len, dtype=torch.int32, device=device
        ),
        causal=True,
    )
    torch.cuda.synchronize()

    if isinstance(out_eager_2, tuple):
        out_eager_2 = out_eager_2[0]

    assert not torch.isnan(out_graph_2).any(), "graph replay 2 produced NaN"
    diff2 = (out_eager_2 - out_graph_2).abs().max().item()
    assert diff2 < 1e-5, f"graph replay 2 vs eager max diff {diff2:.6e} exceeds 1e-5"


# ===========================================================================
# Additional mha_v3 tests: FP8 fwd/bwd, paged graph capture, and
# flash_attn_func / flash_attn_varlen_func graph capture.
# ===========================================================================


def assert_cosine_similarity(actual, expected, threshold=0.96, norm_floor=1e-3):
    a = actual.float().flatten()
    b = expected.float().flatten()
    if b.norm().item() > norm_floor:
        cos_sim = torch.nn.functional.cosine_similarity(
            a.unsqueeze(0), b.unsqueeze(0)
        ).item()
        assert cos_sim >= threshold, f"Cosine similarity {cos_sim:.6f} < {threshold}"


def fp8_assert_close(tensor_a, tensor_b, atol=1.0, cos_sim_threshold=0.96):
    a = tensor_a.float().flatten()
    b = tensor_b.float().flatten()
    max_abs = (a - b).abs().max().item()
    assert max_abs <= atol, f"Max absolute error {max_abs:.4f} > {atol}"
    assert_cosine_similarity(tensor_a, tensor_b, cos_sim_threshold)


@pytest.mark.parametrize("BATCH", [1, 4])
@pytest.mark.parametrize("SEQLEN_Q, SEQLEN_K", [(128, 128), (512, 2048)])
@pytest.mark.parametrize("NUM_Q_HEADS, NUM_K_HEADS", [(8, 8), (16, 4)])
@pytest.mark.parametrize("HEAD_SZ", [64, 128])
@pytest.mark.parametrize("CAUSAL", [True, False])
def test_mha_fp8(
    BATCH: int,
    SEQLEN_Q: int,
    SEQLEN_K: int,
    NUM_Q_HEADS: int,
    NUM_K_HEADS: int,
    HEAD_SZ: int,
    CAUSAL: bool,
    dtype=torch.float16,
):
    if not _supports_fp8:
        pytest.skip(f"FP8 not supported on {_arch}")

    torch.cuda.empty_cache()
    torch.manual_seed(20)
    q = torch.randn((BATCH, SEQLEN_Q, NUM_Q_HEADS, HEAD_SZ), device="cuda", dtype=dtype)
    k = torch.randn((BATCH, SEQLEN_K, NUM_K_HEADS, HEAD_SZ), device="cuda", dtype=dtype)
    v = torch.randn((BATCH, SEQLEN_K, NUM_K_HEADS, HEAD_SZ), device="cuda", dtype=dtype)

    triton_out = flash_attn_fp8_func(q, k, v, causal=CAUSAL)

    torch_out, _, _ = _mha_common_attention_ref(q, k, v, causal=CAUSAL)

    fp8_assert_close(triton_out, torch_out.to(triton_out.dtype))


def _fp8_attention(PATH: str, q, k, v, **scales):
    """q, k and v cast to FP8, through the prefill or the kvcache kernel."""
    fp8 = get_fp8_e4m3_dtype()
    q, k, v = q.to(fp8), k.to(fp8), v.to(fp8)
    if PATH == "prefill":
        return flash_attn_func(q, k, v, causal=False, **scales)
    return flash_attn_with_kvcache(
        q, k, v, cache_seqlens=k.shape[1], causal=False, **scales
    )


@pytest.mark.parametrize("PATH", ["prefill", "kvcache"])
@pytest.mark.parametrize("SEQLEN_K", [4096, 4117])
@pytest.mark.parametrize("PEAK", ["first", "last"])
@pytest.mark.parametrize("CONSTANT_V", [False, True])
def test_mha_fp8_small_probabilities(
    PATH: str, SEQLEN_K: int, PEAK: str, CONSTANT_V: bool
):
    """Many small probabilities must survive the FP8 cast of P (#6137).

    Each query has one score of 0 and SEQLEN_K - 1 scores of -8. exp(-8) is below
    half the smallest e4m3 subnormal, so an unscaled cast drops every one of them
    from the numerator, and together they outweigh the peak. With V = 0 at the peak
    and 1 elsewhere the output is the tail's share, tail / (1 + tail); with a
    constant V it is 1. Every operand is exact in FP8, so no quantizer is involved.

    PEAK "first" puts the small probabilities after the row maximum, where the cast
    must keep exp(-8); "last" puts SEQLEN_K - 1 probabilities of 1 before it, which
    the scaled cast must not overflow.
    """
    if not _supports_fp8:
        pytest.skip(f"FP8 not supported on {_arch}")

    # 32 heads: the kvcache path then runs 256 keys per split; each split has its own
    # running maximum, so only the peak's split can lose its small probabilities.
    heads, seqlen_q = 32, 96
    peak = 0 if PEAK == "first" else SEQLEN_K - 1
    q = torch.zeros((1, seqlen_q, heads, 128), dtype=torch.float32, device="cuda")
    k = torch.zeros((1, SEQLEN_K, heads, 128), dtype=torch.float32, device="cuda")
    v = torch.ones((1, SEQLEN_K, heads, 128), dtype=torch.float32, device="cuda")
    q[..., 0] = 1.0
    k[..., 0] = -1.0
    k[:, peak] = 0.0
    if not CONSTANT_V:
        v[:, peak] = 0.0
    # score = q8 . k8 * q_descale * k_descale * softmax_scale = -8 off the peak.
    # softmax_scale = ln 2 keeps Q exact in the kvcache kernel, which multiplies the
    # FP8 Q by softmax_scale * log2(e) before the dot.
    ones = torch.ones((1, heads), dtype=torch.float32, device="cuda")
    out = _fp8_attention(
        PATH,
        q,
        k,
        v,
        softmax_scale=math.log(2.0),
        q_descale=ones * (8.0 / math.log(2.0)),
        k_descale=ones,
        v_descale=ones,
    )

    tail = (SEQLEN_K - 1) * math.exp(-8.0)
    expected = 1.0 if CONSTANT_V else tail / (1.0 + tail)
    torch.testing.assert_close(
        out.float(), torch.full_like(out.float(), expected), atol=0.01, rtol=0.0
    )


@pytest.mark.parametrize("PATH", ["prefill", "kvcache"])
@pytest.mark.parametrize("SCORE_EXP", [20, 27])
def test_mha_fp8_large_constant_scores(PATH: str, SCORE_EXP: int):
    """The scaled cast of P must not depend on the size of the scores.

    Every score is 2**SCORE_EXP * ln 2 and V alternates between 1 and 0, so the
    output is 0.5. A headroom folded into the row maximum is rounded with it: at
    2**27 the peak leaves the FP8 range, and at 2**20 it is no longer 128, which FP8
    holds exactly.
    """
    if not _supports_fp8:
        pytest.skip(f"FP8 not supported on {_arch}")

    heads, seqlen_q, seqlen_k = 2, 16, 256
    q = torch.zeros((1, seqlen_q, heads, 128), dtype=torch.float32, device="cuda")
    k = torch.zeros((1, seqlen_k, heads, 128), dtype=torch.float32, device="cuda")
    v = torch.zeros((1, seqlen_k, heads, 128), dtype=torch.float32, device="cuda")
    q[..., 0] = 1.0
    k[..., 0] = 1.0
    v[:, ::2] = 1.0
    ones = torch.ones((1, heads), dtype=torch.float32, device="cuda")
    out = _fp8_attention(
        PATH,
        q,
        k,
        v,
        softmax_scale=math.log(2.0),
        q_descale=ones * 2.0**SCORE_EXP,
        k_descale=ones,
        v_descale=ones,
    )

    torch.testing.assert_close(
        out.float(), torch.full_like(out.float(), 0.5), atol=1e-3, rtol=0.0
    )


@pytest.mark.parametrize("PATH", ["prefill", "kvcache"])
def test_mha_fp8_float16_descale(PATH: str):
    """float16 descale factors keep their range.

    All scores are 0 and V is 64 * 2**-20 everywhere, which is then the output.
    2**-20 is a float16 subnormal, so the 1/128 that undoes the scaled P cannot be
    applied to it in float16.
    """
    if not _supports_fp8:
        pytest.skip(f"FP8 not supported on {_arch}")

    heads, seqlen_q, seqlen_k = 2, 16, 256
    q = torch.zeros((1, seqlen_q, heads, 128), dtype=torch.float32, device="cuda")
    k = torch.zeros((1, seqlen_k, heads, 128), dtype=torch.float32, device="cuda")
    v = torch.full((1, seqlen_k, heads, 128), 64.0, dtype=torch.float32, device="cuda")
    ones = torch.ones((1, heads), dtype=torch.float16, device="cuda")
    out = _fp8_attention(
        PATH, q, k, v, q_descale=ones, k_descale=ones, v_descale=ones * 2.0**-20
    )

    torch.testing.assert_close(
        out.float(), torch.full_like(out.float(), 64.0 * 2.0**-20), atol=0.0, rtol=1e-3
    )


@pytest.mark.parametrize("BATCH", [1, 4])
@pytest.mark.parametrize("SEQLEN_Q, SEQLEN_K", [(128, 128), (512, 2048)])
@pytest.mark.parametrize("NUM_Q_HEADS, NUM_K_HEADS", [(8, 8), (16, 4)])
@pytest.mark.parametrize("HEAD_SZ", [64, 128])
@pytest.mark.parametrize("CAUSAL", [True, False])
def test_mha_varlen_fp8(
    BATCH: int,
    SEQLEN_Q: int,
    SEQLEN_K: int,
    NUM_Q_HEADS: int,
    NUM_K_HEADS: int,
    HEAD_SZ: int,
    CAUSAL: bool,
    dtype=torch.float16,
):
    if not _supports_fp8:
        pytest.skip(f"FP8 not supported on {_arch}")

    torch.cuda.empty_cache()
    torch.manual_seed(20)
    q = torch.randn((BATCH, SEQLEN_Q, NUM_Q_HEADS, HEAD_SZ), device="cuda", dtype=dtype)
    k = torch.randn((BATCH, SEQLEN_K, NUM_K_HEADS, HEAD_SZ), device="cuda", dtype=dtype)
    v = torch.randn((BATCH, SEQLEN_K, NUM_K_HEADS, HEAD_SZ), device="cuda", dtype=dtype)
    query_padding_mask = generate_random_padding_mask(
        SEQLEN_Q, BATCH, "cuda", mode="random"
    )
    key_padding_mask = generate_random_padding_mask(
        SEQLEN_K, BATCH, "cuda", mode="random"
    )
    (
        q_unpad,
        k_unpad,
        v_unpad,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        q,
        k,
        v,
        output_pad_fn,
        _dq_pad_fn,
        _dk_pad_fn,
    ) = generate_qkv(q, k, v, query_padding_mask, key_padding_mask, kvpacked=False)

    triton_out = flash_attn_varlen_fp8_func(
        q_unpad,
        k_unpad,
        v_unpad,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        causal=CAUSAL,
    )
    triton_out = output_pad_fn(triton_out)

    torch_out, _, _ = _mha_common_attention_ref(
        q,
        k,
        v,
        query_padding_mask=query_padding_mask,
        key_padding_mask=key_padding_mask,
        causal=CAUSAL,
    )

    fp8_assert_close(triton_out, torch_out.to(triton_out.dtype))


@pytest.mark.parametrize("SEQLEN_Q", [512, 2048])
@pytest.mark.parametrize("SEQLEN_K", [512, 2048])
@pytest.mark.parametrize("NUM_Q_HEADS", [32, 64])
@pytest.mark.parametrize("CAUSAL", [True, False])
def test_mha_backward_fp8(
    SEQLEN_Q: int,
    SEQLEN_K: int,
    NUM_Q_HEADS: int,
    CAUSAL: bool,
    dtype=torch.float16,
):
    BATCH = 3
    NUM_K_HEADS = 8
    HEAD_SZ = 128
    if not _supports_fp8:
        pytest.skip(f"FP8 not supported on {_arch}")

    torch.cuda.empty_cache()
    torch.manual_seed(20)

    q = torch.randn(BATCH, SEQLEN_Q, NUM_Q_HEADS, HEAD_SZ, device="cuda", dtype=dtype)
    k = torch.randn(BATCH, SEQLEN_K, NUM_K_HEADS, HEAD_SZ, device="cuda", dtype=dtype)
    v = torch.randn(BATCH, SEQLEN_K, NUM_K_HEADS, HEAD_SZ, device="cuda", dtype=dtype)
    q.requires_grad = True
    k.requires_grad = True
    v.requires_grad = True
    do = torch.randn_like(q)

    with torch.enable_grad():
        triton_out = flash_attn_fp8_func(q, k, v, causal=CAUSAL)
    triton_dq, triton_dk, triton_dv = torch.autograd.grad(
        triton_out, (q, k, v), do.clone()
    )

    torch_out, torch_grads, fwd_tol, bwd_tols = attention_ref_with_tol(
        q,
        k,
        v,
        do,
        is_fp8=True,
        causal=CAUSAL,
    )
    torch_dq, torch_dk, torch_dv = torch_grads

    triton_vals = [triton_out, triton_dq, triton_dk, triton_dv]
    ref_vals = [torch_out, torch_dq, torch_dk, torch_dv]
    tols = [fwd_tol] + bwd_tols
    for tri, ref, (atol, rtol) in zip(triton_vals, ref_vals, tols):
        torch.testing.assert_close(tri, ref.to(tri.dtype), atol=atol, rtol=rtol)
        assert_cosine_similarity(tri, ref)


@pytest.mark.parametrize(
    "CAUSAL, WINDOW_SIZE",
    [
        (True, (64, 0)),  # causal sliding window
        (False, (64, 64)),  # non-causal symmetric window
        (False, (-1, 64)),  # non-causal infinite-left window
        (False, (64, -1)),  # non-causal infinite-right window
    ],
)
@pytest.mark.parametrize("SEQLEN_Q, SEQLEN_K", [(512, 512), (512, 1024)])
def test_mha_backward_fp8_sliding_window(
    SEQLEN_Q: int,
    SEQLEN_K: int,
    CAUSAL: bool,
    WINDOW_SIZE: tuple,
    dtype=torch.float16,
):
    """FP8 backward combined with sliding-window attention.

    test_mha_backward_fp8 exercises the FP8 bwd without a window; this pins the
    window x IS_FP8 interaction in the bwd kernels (the per-element mask is
    applied to P before the FP8 dP/dS compute). Checks out/dq/dk/dv against the
    FP8 PyTorch reference with the same window, including seqlen_q != seqlen_k.
    """
    if not _supports_fp8:
        pytest.skip(f"FP8 not supported on {_arch}")

    BATCH = 2
    NUM_Q_HEADS = 16
    NUM_K_HEADS = 8  # GQA
    HEAD_SZ = 128

    torch.cuda.empty_cache()
    torch.manual_seed(20)

    q = torch.randn(BATCH, SEQLEN_Q, NUM_Q_HEADS, HEAD_SZ, device="cuda", dtype=dtype)
    k = torch.randn(BATCH, SEQLEN_K, NUM_K_HEADS, HEAD_SZ, device="cuda", dtype=dtype)
    v = torch.randn(BATCH, SEQLEN_K, NUM_K_HEADS, HEAD_SZ, device="cuda", dtype=dtype)
    q.requires_grad = True
    k.requires_grad = True
    v.requires_grad = True
    do = torch.randn_like(q)

    with torch.enable_grad():
        triton_out = flash_attn_fp8_func(
            q, k, v, causal=CAUSAL, window_size=WINDOW_SIZE
        )
    triton_dq, triton_dk, triton_dv = torch.autograd.grad(
        triton_out, (q, k, v), do.clone()
    )

    torch_out, torch_grads, fwd_tol, bwd_tols = attention_ref_with_tol(
        q,
        k,
        v,
        do,
        is_fp8=True,
        causal=CAUSAL,
        window_size=WINDOW_SIZE,
    )
    torch_dq, torch_dk, torch_dv = torch_grads

    triton_vals = [triton_out, triton_dq, triton_dk, triton_dv]
    ref_vals = [torch_out, torch_dq, torch_dk, torch_dv]
    tols = [fwd_tol] + bwd_tols
    for tri, ref, (atol, rtol) in zip(triton_vals, ref_vals, tols):
        torch.testing.assert_close(tri, ref.to(tri.dtype), atol=atol, rtol=rtol)
        assert_cosine_similarity(tri, ref)


@pytest.mark.parametrize("SEQLEN_Q", [512, 2048])
@pytest.mark.parametrize("SEQLEN_K", [512, 2048])
@pytest.mark.parametrize("NUM_Q_HEADS", [32, 64])
@pytest.mark.parametrize("CAUSAL", [True, False])
def test_mha_backward_varlen_fp8(
    SEQLEN_Q: int,
    SEQLEN_K: int,
    NUM_Q_HEADS: int,
    CAUSAL: bool,
    dtype=torch.float16,
):
    BATCH = 3
    NUM_K_HEADS = 8
    HEAD_SZ = 128
    if not _supports_fp8:
        pytest.skip(f"FP8 not supported on {_arch}")

    torch.cuda.empty_cache()
    torch.manual_seed(20)

    q = torch.randn(BATCH, SEQLEN_Q, NUM_Q_HEADS, HEAD_SZ, device="cuda", dtype=dtype)
    k = torch.randn(BATCH, SEQLEN_K, NUM_K_HEADS, HEAD_SZ, device="cuda", dtype=dtype)
    v = torch.randn(BATCH, SEQLEN_K, NUM_K_HEADS, HEAD_SZ, device="cuda", dtype=dtype)
    q.requires_grad = True
    k.requires_grad = True
    v.requires_grad = True

    query_padding_mask = generate_random_padding_mask(
        SEQLEN_Q, BATCH, "cuda", mode="random"
    )
    key_padding_mask = generate_random_padding_mask(
        SEQLEN_K, BATCH, "cuda", mode="random"
    )
    (
        q_unpad,
        k_unpad,
        v_unpad,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        q,
        k,
        v,
        output_pad_fn,
        dq_pad_fn,
        dk_pad_fn,
    ) = generate_qkv(q, k, v, query_padding_mask, key_padding_mask, kvpacked=False)

    q_unpad.requires_grad = True
    k_unpad.requires_grad = True
    v_unpad.requires_grad = True
    do = torch.randn_like(q)

    with torch.enable_grad():
        triton_out = flash_attn_varlen_fp8_func(
            q_unpad,
            k_unpad,
            v_unpad,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            causal=CAUSAL,
        )
    triton_out = output_pad_fn(triton_out)
    triton_dq, triton_dk, triton_dv = torch.autograd.grad(
        triton_out, (q_unpad, k_unpad, v_unpad), do.clone()
    )
    triton_dq = dq_pad_fn(triton_dq)
    triton_dk = dk_pad_fn(triton_dk)
    triton_dv = dk_pad_fn(triton_dv)

    torch_out, torch_grads, fwd_tol, bwd_tols = attention_ref_with_tol(
        q,
        k,
        v,
        do,
        is_fp8=True,
        query_padding_mask=query_padding_mask,
        key_padding_mask=key_padding_mask,
        causal=CAUSAL,
    )
    torch_dq, torch_dk, torch_dv = torch_grads

    triton_vals = [triton_out, triton_dq, triton_dk, triton_dv]
    ref_vals = [torch_out, torch_dq, torch_dk, torch_dv]
    tols = [fwd_tol] + bwd_tols
    for tri, ref, (atol, rtol) in zip(triton_vals, ref_vals, tols):
        torch.testing.assert_close(tri, ref.to(tri.dtype), atol=atol, rtol=rtol)
        assert_cosine_similarity(tri, ref)


@pytest.mark.parametrize("VARLEN", [False, True])
@pytest.mark.parametrize(
    "SEQLEN_Q, SEQLEN_K, NUM_Q_HEADS, NUM_K_HEADS",
    [
        (128, 128, 8, 8),  # baseline: equal seqlens, MHA
        (128, 256, 8, 8),  # seqlen_q != seqlen_k exercises causal_offset / delta_qk
        (128, 128, 16, 4),  # GQA combined with sliding window
    ],
)
@pytest.mark.parametrize(
    "CAUSAL, WINDOW_SIZE",
    [
        (True, (32, 0)),  # causal sliding window
        (False, (16, 16)),  # non-causal symmetric window
        (False, (-1, 32)),  # non-causal infinite-left window
        (False, (32, -1)),  # non-causal infinite-right window
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.float32],
    ids=["fp16", "fp32"],
)
def test_mha_v3_sliding_window_bwd(
    CAUSAL: bool,
    WINDOW_SIZE: tuple,
    SEQLEN_Q: int,
    SEQLEN_K: int,
    NUM_Q_HEADS: int,
    NUM_K_HEADS: int,
    VARLEN: bool,
    dtype: torch.dtype,
):
    """Exercise the FA3 (interface_v3) backward path with sliding-window attention.

    The dao_ai tests cover interface_v2; this pins the interface_v3 bwd, whose
    sliding-window guard was removed alongside v2's. Checks out/dq/dk/dv against
    the PyTorch reference for causal, symmetric, and infinite-left windows, across
    equal/unequal seqlens and GQA, dense and varlen.
    """
    _check_sliding_window_bwd(
        CAUSAL,
        WINDOW_SIZE,
        SEQLEN_Q,
        SEQLEN_K,
        NUM_Q_HEADS,
        NUM_K_HEADS,
        VARLEN,
        dtype,
    )


@pytest.mark.parametrize("VARLEN", [False, True])
@pytest.mark.parametrize(
    "SEQLEN_Q, SEQLEN_K, NUM_Q_HEADS, NUM_K_HEADS, CAUSAL, WINDOW_SIZE",
    [
        # Production-size sequence lengths (beyond the upstream 2048 cap) paired
        # with large windows (128/256). seqlen >> window means the window spans
        # many key blocks, so the bwd full/partial/skipped block classification
        # is exercised across many blocks -- the small (seqlen 128, window 16/32)
        # cases above barely span more than one block.
        (4096, 4096, 8, 8, True, (256, 0)),  # large causal window
        (4096, 4096, 16, 4, False, (128, 128)),  # GQA large symmetric window
        (8192, 8192, 8, 8, True, (256, 0)),  # larger causal window
        (4096, 8192, 8, 8, True, (256, 0)),  # large causal, seqlen_q != seqlen_k
    ],
)
def test_mha_v3_sliding_window_bwd_large(
    CAUSAL: bool,
    WINDOW_SIZE: tuple,
    SEQLEN_Q: int,
    SEQLEN_K: int,
    NUM_Q_HEADS: int,
    NUM_K_HEADS: int,
    VARLEN: bool,
):
    """Production-size FA3 sliding-window backward.

    Same checks as ``test_mha_v3_sliding_window_bwd`` but at sequence lengths past
    the upstream 2048 ceiling and with 128/256-wide windows. fp16 only: the fp32
    reference materializes full [batch, heads, seqlen_q, seqlen_k] scores, so the
    cross-product with fp32 would be needlessly heavy without adding coverage the
    smaller fp32 matrix doesn't already give.
    """
    _check_sliding_window_bwd(
        CAUSAL,
        WINDOW_SIZE,
        SEQLEN_Q,
        SEQLEN_K,
        NUM_Q_HEADS,
        NUM_K_HEADS,
        VARLEN,
        torch.float16,
    )


def _check_sliding_window_bwd(
    CAUSAL: bool,
    WINDOW_SIZE: tuple,
    SEQLEN_Q: int,
    SEQLEN_K: int,
    NUM_Q_HEADS: int,
    NUM_K_HEADS: int,
    VARLEN: bool,
    dtype: torch.dtype,
    BATCH: int = 2,
    HEAD_SZ: int = 64,
):
    """Run one FA3 sliding-window backward and check out/dq/dk/dv vs the PyTorch
    reference. Shared by the small-matrix and production-size tests above."""
    # The Triton attention path uses approximate dot/exp implementations for fp32
    # too. Keep fp32 in the matrix to exercise the code path, but use tolerances
    # consistent with the non-FP8 backward tests.
    fwd_atol, fwd_rtol = 1e-2, 1e-2
    bwd_atol, bwd_rtol = 1.5e-2, 1.5e-2
    torch.cuda.empty_cache()
    torch.manual_seed(20)

    q = torch.randn(
        BATCH,
        SEQLEN_Q,
        NUM_Q_HEADS,
        HEAD_SZ,
        device="cuda",
        dtype=dtype,
        requires_grad=True,
    )
    k = torch.randn(
        BATCH,
        SEQLEN_K,
        NUM_K_HEADS,
        HEAD_SZ,
        device="cuda",
        dtype=dtype,
        requires_grad=True,
    )
    v = torch.randn(
        BATCH,
        SEQLEN_K,
        NUM_K_HEADS,
        HEAD_SZ,
        device="cuda",
        dtype=dtype,
        requires_grad=True,
    )

    if VARLEN:
        query_padding_mask = generate_random_padding_mask(
            SEQLEN_Q, BATCH, "cuda", mode="full"
        )
        key_padding_mask = generate_random_padding_mask(
            SEQLEN_K, BATCH, "cuda", mode="full"
        )
        (
            q_unpad,
            k_unpad,
            v_unpad,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            q,
            k,
            v,
            output_pad_fn,
            dq_pad_fn,
            dk_pad_fn,
        ) = generate_qkv(q, k, v, query_padding_mask, key_padding_mask, kvpacked=False)
        q_unpad.requires_grad_(True)
        k_unpad.requires_grad_(True)
        v_unpad.requires_grad_(True)
        triton_out = flash_attn_varlen_func(
            q_unpad,
            k_unpad,
            v_unpad,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            causal=CAUSAL,
            window_size=WINDOW_SIZE,
        )
    else:
        query_padding_mask = None
        key_padding_mask = None
        triton_out = flash_attn_func(q, k, v, causal=CAUSAL, window_size=WINDOW_SIZE)

    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)
    torch_out, _ = attention_ref(
        q_ref,
        k_ref,
        v_ref,
        query_padding_mask=query_padding_mask,
        key_padding_mask=key_padding_mask,
        causal=CAUSAL,
        window_size=WINDOW_SIZE,
    )

    if VARLEN:
        triton_out = output_pad_fn(triton_out)
    torch.testing.assert_close(
        triton_out,
        torch_out,
        atol=fwd_atol,
        rtol=fwd_rtol,
        msg=lambda m: f"FA3 sliding-window fwd mismatch\n\n{m}\n",
    )

    do = torch.randn_like(torch_out)
    if VARLEN:
        triton_dq, triton_dk, triton_dv = torch.autograd.grad(
            triton_out, (q_unpad, k_unpad, v_unpad), do
        )
        triton_dq = dq_pad_fn(triton_dq)
        triton_dk = dk_pad_fn(triton_dk)
        triton_dv = dk_pad_fn(triton_dv)
    else:
        triton_dq, triton_dk, triton_dv = torch.autograd.grad(triton_out, (q, k, v), do)

    torch_dq, torch_dk, torch_dv = torch.autograd.grad(
        torch_out, (q_ref, k_ref, v_ref), do
    )

    torch.testing.assert_close(
        triton_dq,
        torch_dq,
        atol=bwd_atol,
        rtol=bwd_rtol,
        msg=lambda m: f"FA3 sliding-window bwd dq mismatch\n\n{m}\n",
    )
    torch.testing.assert_close(
        triton_dk,
        torch_dk,
        atol=bwd_atol,
        rtol=bwd_rtol,
        msg=lambda m: f"FA3 sliding-window bwd dk mismatch\n\n{m}\n",
    )
    torch.testing.assert_close(
        triton_dv,
        torch_dv,
        atol=bwd_atol,
        rtol=bwd_rtol,
        msg=lambda m: f"FA3 sliding-window bwd dv mismatch\n\n{m}\n",
    )


@pytest.mark.parametrize("mha_type", ["mha", "gqa"])
def test_flash_attn_kvcache_paged_graph(mha_type):
    """graph capture with paged KV cache (block_table)."""
    d = 128
    device = "cuda"
    torch.random.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    batch_size = 2
    seqlen_q = 1
    num_blocks_per_seq = 32
    block_size = 16
    max_cache_len = num_blocks_per_seq * block_size - 3  # 509
    nheads = 8
    nheads_k = nheads if mha_type == "mha" else 2
    dtype = torch.bfloat16

    num_blocks = batch_size * num_blocks_per_seq
    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)
    k_cache = torch.randn(
        num_blocks, block_size, nheads_k, d, device=device, dtype=dtype
    )
    v_cache = torch.randn_like(k_cache)
    block_table = (
        torch.arange(num_blocks, device=device, dtype=torch.int32)
        .view(batch_size, num_blocks_per_seq)
        .contiguous()
    )
    cache_seqlens = torch.full(
        (batch_size,), max_cache_len, device=device, dtype=torch.int32
    )

    q_orig = q.clone()

    # warmup (Triton JIT)
    for _ in range(3):
        _ = flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            cache_seqlens=cache_seqlens,
            softmax_scale=d ** (-0.5),
            causal=False,
            page_table=block_table,
        )
    torch.cuda.synchronize()

    q.copy_(q_orig)

    # capture
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_graph = flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            cache_seqlens=cache_seqlens,
            softmax_scale=d ** (-0.5),
            causal=False,
            page_table=block_table,
        )

    q.copy_(q_orig)
    g.replay()
    torch.cuda.synchronize()

    if isinstance(out_graph, tuple):
        out_graph = out_graph[0]

    # eager reference
    out_eager = flash_attn_with_kvcache(
        q_orig.clone(),
        k_cache.clone(),
        v_cache.clone(),
        cache_seqlens=cache_seqlens.clone(),
        softmax_scale=d ** (-0.5),
        causal=False,
        page_table=block_table.clone(),
    )
    torch.cuda.synchronize()
    if isinstance(out_eager, tuple):
        out_eager = out_eager[0]

    assert not torch.isnan(out_graph).any(), "Paged graph replay produced NaN"
    diff = (out_eager - out_graph).abs().max().item()
    assert diff < 1e-5, f"Paged graph replay vs eager max diff {diff:.6e} exceeds 1e-5"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "batch,sq,sk,heads,dim,packed",
    [
        (2, 256, 256, 8, 160, False),
        (2, 257, 257, 8, 160, False),
        (1, 4250, 4250, 24, 64, True),
        (2, 1024, 1024, 20, 64, False),
        (1, 1537, 1537, 24, 64, False),
        (2, 1024, 77, 8, 160, False),
        (2, 1024, 77, 8, 80, False),
        (2, 1024, 77, 16, 64, False),
        (1, 1088, 1088, 24, 128, False),
        (1, 2048, 2048, 16, 128, False),
        (1, 4095, 256, 40, 128, False),
        (1, 4095, 257, 40, 128, False),
        (2, 4176, 4176, 24, 128, False),
        (1, 8160, 8160, 32, 128, False),
        (1, 4032, 8128, 32, 128, False),
    ],
)
def test_flash_attn_dense_prefill(batch, sq, sk, heads, dim, packed, dtype):
    """Check dense prefill with packed QKV, unequal lengths and tail blocks."""
    torch.manual_seed(SEED)
    if packed:
        q, k, v = torch.randn(
            batch, sq, 3, heads, dim, device="cuda", dtype=dtype
        ).unbind(2)
    else:
        q, k, v = (
            torch.randn(batch, length, heads, dim, device="cuda", dtype=dtype)
            for length in (sq, sk, sk)
        )

    out = flash_attn_func(q, k, v, causal=False)
    # Include both ends of the sequence without allocating a full score matrix.
    rows = [0, sq // 2, sq - 1]
    ref = torch.nn.functional.scaled_dot_product_attention(
        q[:, rows].transpose(1, 2).float(),
        k.transpose(1, 2).float(),
        v.transpose(1, 2).float(),
    ).transpose(1, 2)
    tol = 1e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out[:, rows].float(), ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("mha_type", ["mha", "gqa"])
def test_flash_attn_func_graph(mha_type):
    """graph capture for flash_attn_func (basic forward)."""
    d = 128
    device = "cuda"
    torch.manual_seed(SEED)
    batch_size = 2
    seqlen = 128
    nheads = 8
    nheads_k = nheads if mha_type == "mha" else 2
    dtype = torch.bfloat16

    q = torch.randn(batch_size, seqlen, nheads, d, device=device, dtype=dtype)
    k = torch.randn(batch_size, seqlen, nheads_k, d, device=device, dtype=dtype)
    v = torch.randn(batch_size, seqlen, nheads_k, d, device=device, dtype=dtype)

    q_orig = q.clone()
    k_orig = k.clone()
    v_orig = v.clone()

    # warmup
    for _ in range(3):
        _ = flash_attn_func(q, k, v, causal=True)
    torch.cuda.synchronize()

    q.copy_(q_orig)
    k.copy_(k_orig)
    v.copy_(v_orig)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_graph = flash_attn_func(q, k, v, causal=True)

    q.copy_(q_orig)
    k.copy_(k_orig)
    v.copy_(v_orig)
    g.replay()
    torch.cuda.synchronize()

    out_eager = flash_attn_func(
        q_orig.clone(), k_orig.clone(), v_orig.clone(), causal=True
    )
    torch.cuda.synchronize()

    assert not torch.isnan(out_graph).any(), "Graph replay produced NaN"
    diff = (out_eager - out_graph).abs().max().item()
    assert diff < 1e-5, f"Graph replay vs eager max diff {diff:.6e} exceeds 1e-5"


@pytest.mark.parametrize("mha_type", ["mha", "gqa"])
def test_flash_attn_varlen_func_graph(mha_type):
    """graph capture for flash_attn_varlen_func."""
    d = 128
    device = "cuda"
    torch.manual_seed(SEED)
    batch_size = 2
    seqlen = 128
    nheads = 8
    nheads_k = nheads if mha_type == "mha" else 2
    dtype = torch.bfloat16

    q = torch.randn(batch_size, seqlen, nheads, d, device=device, dtype=dtype)
    k = torch.randn(batch_size, seqlen, nheads_k, d, device=device, dtype=dtype)
    v = torch.randn(batch_size, seqlen, nheads_k, d, device=device, dtype=dtype)
    query_padding_mask = generate_random_padding_mask(
        seqlen, batch_size, device, mode="full"
    )
    key_padding_mask = generate_random_padding_mask(
        seqlen, batch_size, device, mode="full"
    )
    (
        q_unpad,
        k_unpad,
        v_unpad,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        q,
        k,
        v,
        _output_pad_fn,
        _dq_pad_fn,
        _dk_pad_fn,
    ) = generate_qkv(q, k, v, query_padding_mask, key_padding_mask, kvpacked=False)

    q_orig = q_unpad.clone()
    k_orig = k_unpad.clone()
    v_orig = v_unpad.clone()

    # warmup
    for _ in range(3):
        _ = flash_attn_varlen_func(
            q_unpad,
            k_unpad,
            v_unpad,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            causal=True,
        )
    torch.cuda.synchronize()

    with torch.no_grad():
        q_unpad.copy_(q_orig)
        k_unpad.copy_(k_orig)
        v_unpad.copy_(v_orig)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_graph = flash_attn_varlen_func(
            q_unpad,
            k_unpad,
            v_unpad,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            causal=True,
        )

    with torch.no_grad():
        q_unpad.copy_(q_orig)
        k_unpad.copy_(k_orig)
        v_unpad.copy_(v_orig)
    g.replay()
    torch.cuda.synchronize()

    out_eager = flash_attn_varlen_func(
        q_orig.clone(),
        k_orig.clone(),
        v_orig.clone(),
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        causal=True,
    )
    torch.cuda.synchronize()

    if isinstance(out_graph, tuple):
        out_graph = out_graph[0]
    if isinstance(out_eager, tuple):
        out_eager = out_eager[0]

    assert not torch.isnan(out_graph).any(), "Graph replay produced NaN"
    diff = (out_eager - out_graph).abs().max().item()
    assert diff < 1e-5, f"Graph replay vs eager max diff {diff:.6e} exceeds 1e-5"
