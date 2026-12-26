# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""BLASST block skipping in the Triton unified attention 2D kernel."""

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import triton

from aiter.ops.triton.attention.unified_attention import (
    unified_attention,
    use_2d_kernel,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.device_info import get_num_sms
from aiter.ops.triton.utils.unified_attention_utils import (
    get_unified_attention_config,
)
from op_tests.triton_tests.attention.test_unified_attention import (
    generate_data,
    ref_paged_attn,
)

DEVICE_ARCH = arch_info.get_arch()

pytestmark = pytest.mark.skipif(
    DEVICE_ARCH in ("gfx1250", "gfx1250-strict"),
    reason="gfx1250 routes prefill with its own Gluon heuristics",
)

RCP_LN2 = 1.4426950408889634
# Kernel and golden S differ by ~1e-6 (fp32 rounding); decisions closer than this
# to the threshold may flip.
DECISION_MARGIN = 1e-4

# Full prefill, and short chunks over a cached prefix. Query lengths are
# multiples of every BLOCK_Q in the configs, so no q block is partial.
SEQ_LENS = [
    pytest.param([(1024, 1024), (2048, 2048), (1536, 1536)], id="prefill"),
    pytest.param([(128, 2048)] * 4 + [(128, 1536)] * 4, id="chunked"),
]


def _make_inputs(seq_lens):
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
        *_,
    ) = generate_data(
        seq_lens=seq_lens,
        num_blocks=2048,
        block_size=16,
        head_size=128,
        num_heads=(32, 8),
    )
    return SimpleNamespace(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        output=output,
        cu_query_lens=cu_query_lens,
        kv_lens=kv_lens,
        query_lens=[q for q, _ in seq_lens],
        kv_lens_list=[k for _, k in seq_lens],
        max_query_len=max_query_len,
        max_kv_len=max_kv_len,
        scale=scale,
        window_size=window_size,
        block_tables=block_tables,
    )


def _run(d, **kwargs):
    unified_attention(
        q=d.query,
        k=d.key_cache,
        v=d.value_cache,
        out=d.output,
        cu_seqlens_q=d.cu_query_lens,
        max_seqlen_q=d.max_query_len,
        seqused_k=d.kv_lens,
        max_seqlen_k=d.max_kv_len,
        softmax_scale=d.scale,
        causal=True,
        window_size=d.window_size,
        block_table=d.block_tables,
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        backend="triton",
        **kwargs,
    )


def _launch_params(d):
    """The wrapper's _UAParams fields for this call."""
    num_tokens, num_query_heads, head_size = d.query.shape
    num_blocks, block_size, num_kv_heads, _ = d.key_cache.shape
    nqpkv = num_query_heads // num_kv_heads
    num_seqs = len(d.query_lens)
    block_q = (16 if nqpkv <= 16 else triton.next_power_of_2(nqpkv)) // nqpkv
    total_num_q_blocks = num_tokens // block_q + num_seqs
    num_sms = get_num_sms()
    return SimpleNamespace(
        q=d.query,
        k=d.key_cache,
        v=d.value_cache,
        out=d.output,
        cu_seqlens_q=d.cu_query_lens,
        seqused_k=d.kv_lens,
        block_table=d.block_tables,
        softmax_scale=d.scale,
        softcap=0,
        causal=True,
        sliding_window=1 + d.window_size[0],
        max_seqlen_q=d.max_query_len,
        max_seqlen_k=d.max_kv_len,
        num_tokens=num_tokens,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        num_queries_per_kv=nqpkv,
        head_size=head_size,
        head_size_v=d.value_cache.shape[-1],
        num_seqs=num_seqs,
        total_num_q_blocks=total_num_q_blocks,
        num_2d_prgms=total_num_q_blocks * num_kv_heads,
        num_blocks=num_blocks,
        block_size=block_size,
        k_width=8,
        scale_k_width=4,
        block_scales_size=16,
        q_dtype=d.query.dtype,
        kv_cache_dtype=d.key_cache.dtype,
        v_cache_dtype=d.value_cache.dtype,
        all_decode=d.max_query_len == 1,
        spec_decode=False,
        shuffled_kv_cache=False,
        use_alibi_slopes=False,
        use_qq_bias=False,
        bidirectional_query_block=False,
        num_sms=num_sms,
        target_num_prgms=num_sms * 4,
        attn_work=0,
        sinks=None,
        alibi_slopes=None,
        qq_bias=None,
        q_scales=None,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        output_scale=None,
        skip_reduce=False,
        force_fp8_pv_on_fp4_kv_cache=False,
        deterministic=False,
    )


def _assert_routes_2d_triton(params):
    assert params.sliding_window == 0 and not params.all_decode
    assert use_2d_kernel(params, backend="triton"), "shape routes to the 3D kernel"


def _tile_config(params):
    """BLOCK_M, BLOCK_Q, TILE_SIZE, SPLIT_UNMASKED_LOOP of _unified_attention_2d_triton."""
    config = get_unified_attention_config("attn_2d", params, backend="triton")
    block_m = max(config["BLOCK_M"], triton.next_power_of_2(params.num_queries_per_kv))
    block_q = block_m // params.num_queries_per_kv
    return (
        block_m,
        block_q,
        config["TILE_SIZE"],
        config.get("SPLIT_UNMASKED_LOOP", False),
    )


def _to_rows(x, block_q, nqpkv, q_len):
    """[kv_heads, q_blocks, BLOCK_M, ...] -> [q_len, query_heads, ...]."""
    num_kv_heads, n_qb = x.shape[:2]
    x = x.reshape(num_kv_heads, n_qb, block_q, nqpkv, *x.shape[3:])
    x = x.permute(1, 2, 0, 3, *range(4, x.dim()))
    return x.reshape(n_qb * block_q, num_kv_heads * nqpkv, *x.shape[4:])[:q_len]


def _blasst_golden(d, threshold, block_m, block_q, tile_size, split_unmasked_loop):
    """Kernel's 2D online softmax with tile elision, all programs of a sequence at once."""
    assert threshold > 0
    log2_thr = math.log2(threshold)
    dev = d.query.device
    num_tokens, num_query_heads, _ = d.query.shape
    _, block_size, num_kv_heads, head_size = d.key_cache.shape
    v_head_size = d.value_cache.shape[-1]
    nqpkv = num_query_heads // num_kv_heads
    assert block_m == block_q * nqpkv
    qk_scale = d.scale * RCP_LN2
    neg_inf = float("-inf")

    out = torch.zeros(
        num_tokens, num_query_heads, v_head_size, dtype=torch.float32, device=dev
    )
    decided = torch.zeros(num_tokens, num_query_heads, dtype=torch.bool, device=dev)
    elided = torch.zeros((), dtype=torch.int64, device=dev)
    visited = excluded_tiles = programs = excluded_programs = 0
    start = 0
    for i, (q_len, kv_len) in enumerate(zip(d.query_lens, d.kv_lens_list)):
        ctx = kv_len - q_len
        n_qb = triton.cdiv(q_len, block_q)
        n_tiles = triton.cdiv(kv_len, tile_size)
        qb = torch.arange(n_qb, device=dev)
        # AttentionProgram.initialize: tile range and unmasked prefix per q block
        prefix = torch.clamp(
            ctx + qb * block_q + (block_m - 1) // nqpkv + 1, max=kv_len
        )
        tile_end = (prefix + tile_size - 1) // tile_size
        if split_unmasked_loop:
            unmasked_end = torch.minimum(
                (ctx + qb * block_q + 1) // tile_size, tile_end
            )
        else:
            unmasked_end = torch.zeros_like(tile_end)

        pages = d.block_tables[i, : triton.cdiv(kv_len, block_size)].long()
        pad = n_tiles * tile_size - kv_len
        k = d.key_cache[pages].reshape(-1, num_kv_heads, head_size)[:kv_len].float()
        v = d.value_cache[pages].reshape(-1, num_kv_heads, v_head_size)[:kv_len].float()
        k = F.pad(k, (0, 0, 0, 0, 0, pad)).transpose(0, 1)
        v = F.pad(v, (0, 0, 0, 0, 0, pad)).transpose(0, 1)

        # row r of q block b, kv head h: position b * BLOCK_Q + r // nqpkv,
        # query head h * nqpkv + r % nqpkv; padded rows load as zeros
        q = d.query[start : start + q_len].float()
        q = F.pad(q, (0, 0, 0, 0, 0, n_qb * block_q - q_len))
        q = q.view(n_qb, block_q, num_kv_heads, nqpkv, head_size)
        q = q.permute(2, 0, 1, 3, 4).reshape(num_kv_heads, n_qb * block_m, head_size)
        pos = qb[:, None] * block_q + torch.arange(block_m, device=dev) // nqpkv
        row_valid = pos < q_len

        shape = (num_kv_heads, n_qb, block_m)
        M = torch.full(shape, neg_inf, dtype=torch.float32, device=dev)
        L = torch.ones(shape, dtype=torch.float32, device=dev)
        acc = torch.zeros(*shape, v_head_size, dtype=torch.float32, device=dev)
        margin = torch.full(shape[:2], math.inf, dtype=torch.float32, device=dev)
        for j in range(n_tiles):
            tile = slice(j * tile_size, (j + 1) * tile_size)
            S = torch.matmul(q, k[:, tile].transpose(1, 2)) * qk_scale
            S = S.view(*shape, tile_size)
            seq_offset = torch.arange(tile_size, device=dev) + j * tile_size
            causal = ctx + pos[:, :, None] - seq_offset >= 0
            unmasked = (j < unmasked_end)[:, None, None]
            S = S.masked_fill(~((causal & row_valid[:, :, None]) | unmasked), neg_inf)
            s_max = S.amax(-1)
            active = (j < tile_end)[None, :]

            # rows skip when s_max - M < log2(thr), NaN never; elide when all rows skip
            diff = s_max - M
            worst = torch.where(torch.isnan(diff), math.inf, diff).amax(-1)
            elide = active & (worst < log2_thr)
            margin = torch.where(
                active, torch.minimum(margin, (worst - log2_thr).abs()), margin
            )
            elided += elide.sum()
            keep = active & ~elide

            # softmax_update + compute_pv
            m_j = torch.maximum(M, s_max)
            m_safe = torch.where(m_j > neg_inf, m_j, 0.0)
            P = torch.exp2(S - m_safe[..., None])
            alpha = torch.exp2(M - m_safe)
            pv = torch.matmul(
                P.to(d.value_cache.dtype).float().view(num_kv_heads, -1, tile_size),
                v[:, tile],
            ).view(*shape, v_head_size)
            M = torch.where(keep[..., None], m_j, M)
            L = torch.where(keep[..., None], L * alpha + P.sum(-1), L)
            acc = torch.where(keep[..., None, None], acc * alpha[..., None] + pv, acc)

        rows = slice(start, start + q_len)
        out[rows] = _to_rows(acc / L[..., None], block_q, nqpkv, q_len)
        close = margin < DECISION_MARGIN
        decided[rows] = _to_rows(
            ~close[:, :, None].expand(shape), block_q, nqpkv, q_len
        )
        visited += int(tile_end.sum()) * num_kv_heads
        excluded_tiles += int((close * tile_end).sum())
        programs += n_qb * num_kv_heads
        excluded_programs += int(close.sum())
        start += q_len

    return SimpleNamespace(
        out=out,
        decided=decided,
        elided=int(elided),
        visited=visited,
        excluded_tiles=excluded_tiles,
        programs=programs,
        excluded_programs=excluded_programs,
    )


@pytest.mark.parametrize("seq_lens", SEQ_LENS)
@pytest.mark.parametrize(
    "kwargs", [{}, {"block_skip_threshold": 0.0}], ids=["omitted", "zero"]
)
@torch.inference_mode()
def test_unified_attn_blasst_threshold_zero(seq_lens, kwargs):
    d = _make_inputs(seq_lens)
    _assert_routes_2d_triton(_launch_params(d))
    _run(d, **kwargs)
    ref = ref_paged_attn(
        query=d.query,
        key_cache=d.key_cache,
        value_cache=d.value_cache,
        query_lens=d.query_lens,
        kv_lens=d.kv_lens_list,
        block_tables=d.block_tables,
        scale=d.scale,
        out_dtype=d.output.dtype,
    )
    torch.testing.assert_close(d.output.float(), ref.float(), atol=1.5e-2, rtol=1e-2)


@pytest.mark.parametrize("seq_lens", SEQ_LENS)
@pytest.mark.parametrize("threshold", [1.5, 4.0])
@torch.inference_mode()
def test_unified_attn_blasst_elision(seq_lens, threshold):
    d = _make_inputs(seq_lens)
    params = _launch_params(d)
    _assert_routes_2d_triton(params)
    block_m, block_q, tile_size, split = _tile_config(params)
    assert all(q % block_q == 0 for q in d.query_lens), "partial q block"

    counter = torch.zeros(2, dtype=torch.int64, device="cuda")
    _run(d, block_skip_threshold=threshold, skip_counter=counter)
    g = _blasst_golden(d, threshold, block_m, block_q, tile_size, split)

    assert g.elided > 0.05 * g.visited, f"golden elides {g.elided}/{g.visited} tiles"
    assert (
        g.excluded_programs < 0.05 * g.programs
    ), f"{g.excluded_programs}/{g.programs} programs have a decision near the threshold"
    # only programs with a near-threshold decision may elide differently
    kernel_elided = counter[1].item()
    assert abs(kernel_elided - g.elided) <= g.excluded_tiles, (
        f"kernel elided {kernel_elided}, golden {g.elided} "
        f"(+-{g.excluded_tiles}), split={split}"
    )
    torch.testing.assert_close(
        d.output.float()[g.decided],
        g.out.to(d.output.dtype).float()[g.decided],
        atol=1.5e-2,
        rtol=1e-2,
    )
