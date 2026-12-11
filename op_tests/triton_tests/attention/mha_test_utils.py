from types import SimpleNamespace

import pytest
import torch
import triton

from aiter.ops.triton.attention.mha import gluon_forward_unsupported_reason
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.types import e4m3_dtype, get_fp8_e4m3_dtype
from aiter.test_mha_common import (
    attention_ref,
    generate_qkv,
    generate_random_padding_mask,
    quantize_fp8_per_bh,
)


def skip_if_gluon_unsupported(backend: str, **feature_flags):
    """
    Skip forward tests the Gluon backend can't run.
    """
    if backend != "gluon":
        return
    reason = gluon_forward_unsupported_reason(**feature_flags)
    if reason:
        pytest.skip(reason)


def skip_if_triton_padded_head_miscompiled(
    backend: str, HEAD_SZ: int, CAUSAL: bool, SEQLEN_K: int, NUM_K_HEADS: int
):
    """
    Skip Triton forward tests miscompiled by the pinned ROCm Triton build.

    Remove this function once the Triton compiler pinned by AITER CI is updated.
    """
    if (
        backend == "triton"
        and HEAD_SZ == 33
        and CAUSAL
        and SEQLEN_K >= 2048
        and NUM_K_HEADS == 1
        and arch_info.get_arch() == "gfx950"
    ):
        pytest.skip(
            "gfx950: padded head size 33 is miscompiled by the pinned ROCm "
            "Triton build for causal long-sequence single-KV-head cases; "
            "passes on triton-lang/triton@2074a1b"
        )


def pad_rearrange_dropout_mask(
    S_dmask,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    seqlen_q,
    seqlen_k,
    num_q_heads,
):
    batch_size = cu_seqlens_q.numel() - 1

    padded_dropout_mask = torch.ones(
        (batch_size, num_q_heads, seqlen_q, seqlen_k),
        device="cuda",
        dtype=torch.float32,
    )
    for b in range(batch_size):
        start_q = cu_seqlens_q[b].item()
        end_q = cu_seqlens_q[b + 1].item()
        start_k = cu_seqlens_k[b].item()
        end_k = cu_seqlens_k[b + 1].item()

        seqlen_q = end_q - start_q
        seqlen_k = end_k - start_k
        for h in range(S_dmask.shape[1]):
            padded_dropout_mask[b, h, :max_seqlen_q, :max_seqlen_k] = S_dmask[
                b, h, :, :
            ]

    return padded_dropout_mask


def make_varlen_fp8_inputs(
    batch: int,
    seqlen_q: int,
    seqlen_k: int,
    num_q_heads: int,
    num_k_heads: int,
    head_sz: int,
    dtype=torch.bfloat16,
    fp8_dtype=None,
):
    """Random padded varlen q/k/v, plus their per-(batch, head) fp8 quantization."""
    torch.manual_seed(20)
    torch.cuda.empty_cache()
    q = torch.randn((batch, seqlen_q, num_q_heads, head_sz), device="cuda", dtype=dtype)
    k = torch.randn((batch, seqlen_k, num_k_heads, head_sz), device="cuda", dtype=dtype)
    v = torch.randn((batch, seqlen_k, num_k_heads, head_sz), device="cuda", dtype=dtype)
    query_padding_mask = generate_random_padding_mask(
        seqlen_q, batch, "cuda", mode="random"
    )
    key_padding_mask = generate_random_padding_mask(
        seqlen_k, batch, "cuda", mode="random"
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
        _,
        _,
    ) = generate_qkv(q, k, v, query_padding_mask, key_padding_mask, kvpacked=False)

    # generate_qkv returns grad-tracking tensors; detach so the quantization below
    # doesn't build an autograd graph for this forward-only kernel.
    fp8_dtype = fp8_dtype or get_fp8_e4m3_dtype()
    q_fp8, q_descale = quantize_fp8_per_bh(q_unpad.detach(), fp8_dtype, cu_seqlens_q)
    k_fp8, k_descale = quantize_fp8_per_bh(k_unpad.detach(), fp8_dtype, cu_seqlens_k)
    v_fp8, v_descale = quantize_fp8_per_bh(v_unpad.detach(), fp8_dtype, cu_seqlens_k)
    return SimpleNamespace(
        q=q,
        k=k,
        v=v,
        query_padding_mask=query_padding_mask,
        key_padding_mask=key_padding_mask,
        q_fp8=q_fp8,
        k_fp8=k_fp8,
        v_fp8=v_fp8,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        output_pad_fn=output_pad_fn,
    )


def varlen_fp8_reference(inputs, causal: bool):
    out, _, _ = attention_ref(
        inputs.q,
        inputs.k,
        inputs.v,
        query_padding_mask=inputs.query_padding_mask,
        key_padding_mask=inputs.key_padding_mask,
        causal=causal,
    )
    return out


def paged_decode_case(
    generate_data, num_heads, batch_size, max_kv_len, q_fp8, use_sinks
):
    """A GQA paged decode batch over an fp8 KV cache (page 64, head 64) for exact
    parity tests of unified-attention decode producers. Row 0 is at max_kv_len, rows 1-3
    at one page, one page + 1 and one token, the rest unequal, then two empty trailing
    slots; every block-table row covers its length with in-range pages.

    generate_data is the unified-attention test's data generator. Returns the
    unified_attention keyword arguments and the tensors a replay changes.
    """
    seq_lens = [
        (1, max(1, max_kv_len - (i % 7) * 63 - (i % 3))) for i in range(batch_size)
    ]
    seq_lens[1:4] = [(1, 64), (1, 65), (1, 1)]
    seq_lens += [(0, 0), (0, 0)]
    (
        query,
        key_cache,
        value_cache,
        _,
        _,
        sinks,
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
        q_descale,
        k_descale,
        v_descale,
        _,
    ) = generate_data(
        seq_lens=seq_lens,
        num_blocks=len(seq_lens) * triton.cdiv(max_kv_len, 64),
        block_size=64,
        head_size=64,
        num_heads=num_heads,
        # fp8 Q comes with a scalar q_descale; QK and PV then run in fp8
        q_dtype=e4m3_dtype if q_fp8 else torch.bfloat16,
        kv_dtype=e4m3_dtype,
        out_dtype=torch.bfloat16,
        device="cuda",
    )
    assert block_tables.shape == (len(seq_lens), triton.cdiv(max_kv_len, 64))
    assert ((block_tables >= 0) & (block_tables < key_cache.shape[0])).all()
    assert int(kv_lens[1]) == 64 and int(kv_lens[2]) == 65 and int(kv_lens[3]) == 1
    kwargs = {
        "q": query,
        "k": key_cache,
        "v": value_cache,
        "cu_seqlens_q": cu_query_lens,
        "seqused_k": kv_lens,
        "max_seqlen_q": max_query_len,
        "max_seqlen_k": max_kv_len,
        "softmax_scale": scale,
        "causal": True,
        "window_size": window_size,
        "block_table": block_tables,
        "softcap": 0,
        "q_descale": q_descale,
        "k_descale": k_descale,
        "v_descale": v_descale,
        "sinks": sinks if use_sinks else None,
    }
    return SimpleNamespace(
        kwargs=kwargs,
        query=query,
        kv_lens=kv_lens,
        output=output,
        live=int(cu_query_lens[-1].item()),
        q_fp8=q_fp8,
    )


def assert_steered_parity(
    case, launch, steer, reference, candidate, *, equal_nan=False
):
    """The candidate launch stores the reference launch's bits, eagerly and inside a
    CUDA graph captured with the candidate and replayed with new Q and lengths that move
    rows 1 and 2 between a full and a partial last tile (64 <-> 65).

    case comes from paged_decode_case. launch(out=..., **case.kwargs) runs the attention
    (unified_attention). steer(**choices) makes the next launch take a choice;
    reference and candidate are those choices. With equal_nan, matching NaNs
    are accepted. Returns the live reference output from the final replay.
    """

    def run(choices, out):
        steer(**choices)
        launch(out=out, **case.kwargs)

    def check(out, ref, step=None):
        torch.cuda.synchronize()
        live = case.live
        if not equal_nan:
            assert torch.isfinite(out[:live]).all(), step
        torch.testing.assert_close(
            out[:live], ref[:live], rtol=0, atol=0, equal_nan=equal_nan
        )

    reference_out = torch.full_like(case.output, float("nan"))
    candidate_out = torch.full_like(case.output, float("nan"))
    run(reference, reference_out)
    run(candidate, candidate_out)
    check(candidate_out, reference_out)

    steer(**candidate)
    graph_out = torch.empty_like(case.output)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        launch(out=graph_out, **case.kwargs)
    for step, (len1, len2) in enumerate(((64, 65), (65, 64), (64, 65))):
        case.kv_lens[1] = len1
        case.kv_lens[2] = len2
        if case.q_fp8:  # flip the sign bit: fp8 tensors have no neg_
            case.query.view(torch.uint8).bitwise_xor_(0x80)
        else:
            case.query.neg_()
        graph_out.fill_(float("nan"))
        g.replay()
        run(reference, reference_out)
        check(graph_out, reference_out, step)
    return reference_out[: case.live]
