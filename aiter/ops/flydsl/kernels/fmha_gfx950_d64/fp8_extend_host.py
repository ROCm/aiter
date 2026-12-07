# Adapted from vllm PR 69191 (vllm/v1/attention/ops/rocm_fp8_extend.py).
"""Host wrapper for the FP8 extend kernel: argument validation and launch."""

import torch

from aiter.ops.flydsl.kernels.fmha_gfx950_d64 import fp8_extend_gfx950

HEAD_SIZES = (64, 128)
# A wave holds 32 query columns, so the GQA ratio must divide 32.
GQA_RATIOS = (1, 2, 4, 8, 16, 32)
# log2 of P at the running maximum (P is 256 there, as in FA3's FP8 path).
P_MAX_LOG2 = 8.0


def extend(
    query,
    key_cache,
    value_cache,
    output,
    cu_seqlens_q,
    seq_lens,
    block_table,
    q_scale,
    k_scale,
    v_scale,
    softmax_scale: float,
    sliding_window: int,
    exp_free: bool = False,
    q_descale=None,
    max_seqlen_k: int = 0,
) -> None:
    """Causal attention of each request's new tokens (BF16 `query`
    `[tokens, heads, head_size]`) over its `seq_lens` cached tokens; writes BF16
    `output`. With `q_descale` (one-element f32 tensor), `query` is FP8 e4m3 and the
    true q is `query * q_descale`; `q_scale` is then ignored. Caches are `[pages, page, kv_heads, head_size]` FP8 e4m3 views.
    """
    num_tokens = query.shape[0]
    head_size = key_cache.shape[3]
    q = query.view(num_tokens, -1, head_size)
    out = output.view(num_tokens, -1, head_size)
    assert (
        head_size in HEAD_SIZES
        and q.dtype
        == (torch.float8_e4m3fn if q_descale is not None else torch.bfloat16)
        and out.dtype == torch.bfloat16
        and q.stride(2) == 1
        and q.stride(1) == head_size
        and out.stride(2) == 1
        and out.stride(1) == head_size
        and key_cache.dtype == torch.float8_e4m3fn
        and value_cache.dtype == torch.float8_e4m3fn
        and key_cache.stride() == value_cache.stride()
        and key_cache.stride(3) == 1
        and key_cache.shape[1] % 16 == 0
        and q.shape[1] // key_cache.shape[2] in GQA_RATIOS
        and q.shape[1] % key_cache.shape[2] == 0
        and block_table.stride(1) == 1
        and seq_lens.is_contiguous()
        and cu_seqlens_q.is_contiguous()
        and seq_lens.numel() == block_table.shape[0] == cu_seqlens_q.numel() - 1
    )
    if q_descale is not None:
        q_scale = q_descale
    fp8_extend_gfx950.fp8_extend_attention(
        q,
        key_cache,
        value_cache,
        out,
        cu_seqlens_q.to(torch.int32),
        seq_lens.to(torch.int32),
        block_table.to(torch.int32),
        q_scale.reshape(1).to(torch.float32),
        k_scale.reshape(1).to(torch.float32),
        v_scale.reshape(1).to(torch.float32),
        softmax_scale,
        window=max(sliding_window, 0),
        bias=P_MAX_LOG2,
        exp_free=exp_free,
        q_is_fp8=q_descale is not None,
        max_seqlen_k=int(max_seqlen_k),
    )
