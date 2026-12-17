# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import ast
import contextlib
import importlib.util
import inspect
import itertools
import json
import math
import os
import tempfile

import pandas as pd
import pytest
import torch
from torch.profiler import ProfilerActivity, profile

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx, get_gfx_runtime
from aiter.ops import mha as mha_ops
from aiter.ops.mha import fmha_fwd_bf16_opus_paged_fwd, fmha_fwd_bf16_opus_varlen_fwd
from aiter.test_common import benchmark, checkAllclose, run_perftest
from aiter.test_mha_common import (
    attention_ref,
    attn_bias_from_alibi_slopes,
    ck_randval_to_dropout_mask,
    convert_flash_attn_S_to_softmax,
    generate_qkv,
    generate_random_padding_mask,
    opus_check_lse,
    opus_ref_lse,
    pad_rearrange_dropout_mask_hts_to_bhss,
)


def run_torch(
    q,
    k,
    v,
    query_padding_mask,
    key_padding_mask,
    bias=None,
    alibi_slopes=None,
    dout=None,
    dropout_p=0.0,
    dropout_mask=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    upcast=True,
    reorder_ops=False,
):
    b, seqlen_q, _, _ = q.shape
    _, seqlen_k, _, _ = k.shape

    if bias is not None:
        attn_bias = bias.reshape(b, 1, seqlen_q, seqlen_k)
    elif alibi_slopes is not None:
        attn_bias = attn_bias_from_alibi_slopes(
            alibi_slopes,
            seqlen_q,
            seqlen_k,
            query_padding_mask,
            key_padding_mask,
            causal=causal,
        )
    else:
        attn_bias = None

    out, _, _ = attention_ref(
        q,
        k,
        v,
        query_padding_mask,
        key_padding_mask,
        attn_bias,
        dropout_p,
        dropout_mask,
        causal=causal,
        window_size=window_size,
        upcast=upcast,
        reorder_ops=reorder_ops,
    )

    if dout is None:
        return out
    else:
        dq, dk, dv = torch.autograd.grad(out, (q, k, v), dout)
        return out, dq, dk, dv


def run_ck(
    q,
    k,
    v,
    query_padding_mask,
    key_padding_mask,
    min_seqlen_q=0,
    bias=None,
    alibi_slopes=None,
    dout=None,
    dropout_p=0.0,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    deterministic=False,
    return_lse=False,
    return_attn_probs=False,
    cu_seqlens_q_padded=None,
    cu_seqlens_k_padded=None,
    input_layout="BSHD",
):
    _, _, nhead, d = q.shape
    _, _, _, d_v = v.shape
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
    ) = generate_qkv(
        q,
        k,
        v,
        query_padding_mask,
        key_padding_mask,
        kvpacked=(input_layout == "KVPACKED"),
        qkvpacked=(input_layout == "QKVPACKED"),
        input_layout=input_layout,
    )
    batch_size = q.shape[0]

    if bias is not None:
        # TODO - implement generate_bias() to unpad
        total_q = q_unpad.shape[0]
        assert total_q == batch_size * max_seqlen_q
        assert q.shape[1] == max_seqlen_q
        assert k.shape[1] == max_seqlen_k
        bias_unpad = bias.reshape(batch_size * max_seqlen_q, max_seqlen_k)
    else:
        bias_unpad = None

    (outputs), us_fwd = run_perftest(
        aiter.flash_attn_varlen_func,
        q_unpad,
        k_unpad,
        v_unpad,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        min_seqlen_q=min_seqlen_q,
        dropout_p=dropout_p,
        causal=causal,
        window_size=window_size,
        bias=bias_unpad,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_lse=return_lse,
        return_attn_probs=return_attn_probs,
        cu_seqlens_q_padded=cu_seqlens_q_padded,
        cu_seqlens_k_padded=cu_seqlens_k_padded,
        num_rotate_args=1,
    )

    if type(outputs) is tuple:
        out = output_pad_fn(outputs[0])
    else:
        out = output_pad_fn(outputs)

    if dropout_p > 0.0 and return_attn_probs:
        _, seqlen_q, _, d = q.shape
        _, seqlen_k, _, d = k.shape
        S_dmask = outputs[-1]
        S_dmask = ck_randval_to_dropout_mask(S_dmask, dropout_p)
        S_dmask = pad_rearrange_dropout_mask_hts_to_bhss(
            S_dmask, cu_seqlens_q, seqlen_q, seqlen_k
        )
        S_dmask_converted = convert_flash_attn_S_to_softmax(
            S_dmask,
            seqlen_q,
            seqlen_k,
            query_padding_mask,
            key_padding_mask,
            d,
            dropout_p > 0.0,
            causal=causal,
            window_size=window_size,
        )
        dropout_mask = S_dmask_converted >= 0
    else:
        dropout_mask = None

    fwd_flop = 0
    fwd_num_bytes = 0
    bwd_flop = 0
    bwd_num_bytes = 0
    dtype_bytes = torch.finfo(q.dtype).bits // 8
    lse_dtype_bytes = torch.finfo(torch.float).bits // 8
    for i in range(len(cu_seqlens_q) - 1):
        real_seqlen_q = cu_seqlens_q[i + 1].item() - cu_seqlens_q[i].item()
        real_seqlen_k = cu_seqlens_k[i + 1].item() - cu_seqlens_k[i].item()
        fwd_flop = (
            fwd_flop
            + nhead * 2 * real_seqlen_q * real_seqlen_k * d
            + nhead * 2 * real_seqlen_q * real_seqlen_k * d_v
        )
        fwd_num_bytes = fwd_num_bytes + nhead * dtype_bytes * (
            real_seqlen_q * d
            + real_seqlen_k * d
            + real_seqlen_k * d_v
            + real_seqlen_q * d_v
        )
        bwd_flop = (
            bwd_flop
            + nhead * 3 * 2 * real_seqlen_q * real_seqlen_k * d
            + nhead * 2 * 2 * real_seqlen_q * real_seqlen_k * d_v
        )
        bwd_num_bytes = (
            bwd_num_bytes
            + nhead
            * dtype_bytes
            * (
                real_seqlen_q * d
                + real_seqlen_k * d
                + real_seqlen_k * d_v
                + real_seqlen_q * d_v
            )
            * 2
            + nhead * lse_dtype_bytes * real_seqlen_q
        )
    fwd_flop = fwd_flop / 2 if causal else fwd_flop
    bwd_flop = bwd_flop / 2 if causal else bwd_flop
    if dout is None or not return_lse:
        return out, dropout_mask, None, None, None, (us_fwd, fwd_flop, fwd_num_bytes)
    else:
        (dq_unpad, dk_unpad, dv_unpad), us_bwd = run_perftest(
            torch.autograd.grad,
            out,
            (q_unpad, k_unpad, v_unpad),
            dout,
            retain_graph=True,
            num_rotate_args=1,
        )
        dq = dq_pad_fn(dq_unpad)
        dk = dk_pad_fn(dk_unpad)
        dv = dk_pad_fn(dv_unpad)
        return (
            out,
            dropout_mask,
            dq,
            dk,
            dv,
            (us_fwd, fwd_flop, fwd_num_bytes, us_bwd, bwd_flop, bwd_num_bytes),
        )


def run_ck_seq_padding(
    q,
    k,
    v,
    q_actual_lens,
    k_actual_lens,
    q_padded_lens,
    k_padded_lens,
    deterministic=False,
    causal=False,
    window_size=(-1, -1),
    alibi_slopes=None,
    dout=None,
):
    """Run CK varlen forward with physically padded inputs."""

    device = q.device
    dtype = q.dtype
    batch_size = q.size(0)
    nheads = q.size(2)
    d = q.size(3)
    d_v = v.size(3)

    assert len(q_actual_lens) == batch_size
    assert len(k_actual_lens) == batch_size
    assert len(q_padded_lens) == batch_size
    assert len(k_padded_lens) == batch_size

    q_actual = torch.tensor(q_actual_lens, dtype=torch.int32, device=device)
    k_actual = torch.tensor(k_actual_lens, dtype=torch.int32, device=device)
    cu_seqlens_q = torch.nn.functional.pad(
        q_actual.cumsum(0, dtype=torch.int32), (1, 0)
    )
    cu_seqlens_k = torch.nn.functional.pad(
        k_actual.cumsum(0, dtype=torch.int32), (1, 0)
    )

    q_padded = torch.tensor(q_padded_lens, dtype=torch.int32, device=device)
    k_padded = torch.tensor(k_padded_lens, dtype=torch.int32, device=device)
    cu_seqlens_q_padded = torch.nn.functional.pad(
        q_padded.cumsum(0, dtype=torch.int32), (1, 0)
    )
    cu_seqlens_k_padded = torch.nn.functional.pad(
        k_padded.cumsum(0, dtype=torch.int32), (1, 0)
    )

    def _flatten(tensor, padded_lens):
        pieces = []
        for i in range(batch_size):
            pieces.append(tensor[i, : padded_lens[i]])
        return torch.cat(pieces, dim=0)

    q_flat = _flatten(q, q_padded_lens).requires_grad_(True)
    k_flat = _flatten(k, k_padded_lens).requires_grad_(True)
    v_flat = _flatten(v, k_padded_lens).requires_grad_(True)

    outputs = aiter.flash_attn_varlen_func(
        q_flat,
        k_flat,
        v_flat,
        cu_seqlens_q,
        cu_seqlens_k,
        max(q_actual_lens),
        max(k_actual_lens),
        dropout_p=0.0,
        causal=causal,
        window_size=window_size,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_lse=True,
        return_attn_probs=False,
        cu_seqlens_q_padded=cu_seqlens_q_padded,
        cu_seqlens_k_padded=cu_seqlens_k_padded,
    )

    out_flat = outputs[0] if isinstance(outputs, tuple) else outputs

    out_batches = []
    for i in range(batch_size):
        start = int(cu_seqlens_q_padded[i].item())
        int(cu_seqlens_q_padded[i + 1].item())
        keep = q_actual_lens[i]
        out_batch = torch.zeros(q.size(1), nheads, d_v, dtype=dtype, device=device)
        out_batch[:keep] = out_flat[start : start + keep]
        out_batches.append(out_batch)

    out_stack = torch.stack(out_batches, dim=0)

    if dout is None:
        return out_stack

    dout_flat = _flatten(dout, q_padded_lens)

    dq_flat, dk_flat, dv_flat = torch.autograd.grad(
        outputs=out_flat,
        inputs=(q_flat, k_flat, v_flat),
        grad_outputs=dout_flat,
        create_graph=False,
        retain_graph=True,
        allow_unused=True,
    )

    def _unflatten(flat, padded_lens, max_padded_len, head_dim, value_dim):
        pieces = []
        start = 0
        for i in range(batch_size):
            end = start + padded_lens[i]
            t = torch.zeros(
                max_padded_len,
                head_dim,
                value_dim,
                device=flat.device,
                dtype=flat.dtype,
            )
            t[: padded_lens[i]] = flat[start:end]
            pieces.append(t)
            start = end
        return torch.stack(pieces, dim=0)

    dq = _unflatten(dq_flat, q_padded_lens, max(q_padded_lens), nheads, d)
    dk = _unflatten(dk_flat, k_padded_lens, max(k_padded_lens), k.size(2), d)
    dv = _unflatten(dv_flat, k_padded_lens, max(k_padded_lens), k.size(2), d_v)

    return out_stack, dq, dk, dv


@pytest.mark.parametrize("input_layout", ["BSHD", "KVPACKED"])
@pytest.mark.parametrize("dtype", [dtypes.fp16, dtypes.bf16])
@pytest.mark.parametrize("gqa_ratio", [1, 8])
@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("bias_type", ["no", "alibi"])
@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("min_seqlen_q", [0])
@pytest.mark.parametrize("dropout_p", [0.0, 0.17])
@pytest.mark.parametrize("batch_size", [4])
@pytest.mark.parametrize("nheads", [9])
@pytest.mark.parametrize(
    "d,d_v",
    [
        (32, 32),
        (40, 40),
        (59, 59),
        (64, 64),
        (96, 96),
        (111, 111),
        (128, 128),
        (160, 160),
        (192, 192),
        (224, 224),
        (256, 256),
    ],
)
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (1, 147),
        (113, 203),
        (128, 217),
        (113, 211),
        (108, 256),
        (256, 512),
        (512, 256),
        (1024, 1024),
        (1023, 1024),
        (1024, 1023),
        (2048, 2048),
    ],
)
def test_flash_attn_varlen_func(
    batch_size,
    nheads,
    seqlen_q,
    seqlen_k,
    d,
    d_v,
    min_seqlen_q,
    dropout_p,
    causal,
    local,
    bias_type,
    deterministic,
    gqa_ratio,
    dtype,
    input_layout,
):
    return_lse = True
    torch.random.manual_seed(0)
    assert nheads % gqa_ratio == 0
    nheads_k = nheads // gqa_ratio
    window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))

    q = torch.randn(
        batch_size, seqlen_q, nheads, d, device="cuda", dtype=dtype, requires_grad=True
    )
    k = torch.randn(
        batch_size,
        seqlen_k,
        nheads_k,
        d,
        device="cuda",
        dtype=dtype,
        requires_grad=True,
    )
    v = torch.randn(
        batch_size,
        seqlen_k,
        nheads_k,
        d_v,
        device="cuda",
        dtype=dtype,
        requires_grad=True,
    )
    if bias_type == "bias":
        # TODO - We need to implement unpad bias [batch_size, seqlen_q, seqlen_k] -> [total_q, max_seqlen_k]
        # Let total_q = batch_size * seqlen_q to pass the test for now
        query_padding_mask = generate_random_padding_mask(
            seqlen_q, batch_size, "cuda", mode="full"
        )
        key_padding_mask = generate_random_padding_mask(
            seqlen_k, batch_size, "cuda", mode="full"
        )
    else:
        query_padding_mask = generate_random_padding_mask(
            seqlen_q, batch_size, "cuda", mode="random"
        )
        key_padding_mask = generate_random_padding_mask(
            seqlen_k, batch_size, "cuda", mode="random"
        )

    if input_layout == "QKVPACKED":
        query_padding_mask = None
        key_padding_mask = None

    attn_bias = None
    alibi_slopes = None
    if bias_type == "bias":
        attn_bias = torch.randn(
            batch_size,
            seqlen_q,
            seqlen_k,
            device="cuda",
            dtype=dtype,
            requires_grad=True,
        )
    elif bias_type == "alibi":
        alibi_slopes = torch.rand(batch_size, nheads, device="cuda", dtype=dtypes.fp32)

    dout = torch.randn(
        batch_size,
        seqlen_q,
        nheads,
        d_v,
        device="cuda",
        dtype=dtype,
        requires_grad=True,
    )

    # return_attn_probs is just for host verification (to produce same dropout mask)
    # no need to use in actual case
    if dropout_p > 0:
        return_attn_probs = True
    else:
        return_attn_probs = False

    (
        out,
        dropout_mask,
        dq,
        dk,
        dv,
        (us_fwd, fwd_flop, fwd_num_bytes, us_bwd, bwd_flop, bwd_num_bytes),
    ) = run_ck(
        q,
        k,
        v,
        query_padding_mask,
        key_padding_mask,
        min_seqlen_q,
        attn_bias,
        alibi_slopes,
        dout,
        dropout_p,
        causal,
        window_size,
        deterministic,
        return_lse,
        return_attn_probs,
        None,
        None,
        input_layout,
    )

    out_ref, dq_ref, dk_ref, dv_ref = run_torch(
        q,
        k,
        v,
        query_padding_mask,
        key_padding_mask,
        attn_bias,
        alibi_slopes,
        dout,
        dropout_p,
        dropout_mask,
        causal,
        window_size,
    )

    out_pt, dq_pt, dk_pt, dv_pt = run_torch(
        q,
        k,
        v,
        query_padding_mask,
        key_padding_mask,
        attn_bias,
        alibi_slopes,
        dout,
        dropout_p,
        dropout_mask,
        causal,
        window_size,
        upcast=False,
        reorder_ops=True,
    )

    abs_diff = (out - out_ref).abs()
    out_diff = abs_diff.max().item()
    ref_diff = (out_pt - out_ref).abs().max().item()
    max_val = max(out.abs().max().item(), out_ref.abs().max().item(), 1e-7)
    nrms = (abs_diff / max_val).pow(2).mean().sqrt().item()
    print(f"Output max diff: {out_diff}")
    print(f"Output mean diff: {abs_diff.mean().item()}")
    print(f"Output NRMS: {nrms}")
    print(f"Output Pytorch max diff: {ref_diff}")
    out_tol = max(4 * ref_diff, 0.01)
    assert out_diff <= out_tol, f"forward diff {out_diff} exceeds tolerance {out_tol}"
    # A max bound cannot see bf16 truncation (it lands exactly on 2x); the mean
    # error can: truncating stays above the torch reference, rounding below it.
    if dtype == dtypes.bf16:
        mean_diff = abs_diff.float().mean().item()
        ref_mean_diff = (out_pt - out_ref).abs().float().mean().item()
        assert (
            mean_diff <= ref_mean_diff
        ), f"forward mean diff {mean_diff} exceeds the torch bf16 reference {ref_mean_diff}"

    # TODO: Support varlen bwd for bias
    if bias_type == "bias":
        pytest.skip("Does not support varlen bwd for bias")

    if dq is not None:
        print(f"dQ max diff: {(dq - dq_ref).abs().max().item()}")
        print(f"dK max diff: {(dk - dk_ref).abs().max().item()}")
        print(f"dV max diff: {(dv - dv_ref).abs().max().item()}")
        print(f"dQ Pytorch max diff: {(dq_pt - dq_ref).abs().max().item()}")
        print(f"dK Pytorch max diff: {(dk_pt - dk_ref).abs().max().item()}")
        print(f"dV Pytorch max diff: {(dv_pt - dv_ref).abs().max().item()}")

        dq_tol = max(10 * (dq_pt - dq_ref).abs().max().item(), 0.01)
        dk_tol = max(10 * (dk_pt - dk_ref).abs().max().item(), 0.01)
        dv_tol = max(10 * (dv_pt - dv_ref).abs().max().item(), 0.01)

        assert (dq - dq_ref).abs().max().item() <= dq_tol
        assert (dk - dk_ref).abs().max().item() <= dk_tol
        assert (dv - dv_ref).abs().max().item() <= dv_tol
    ret = {}
    ret["fwd_us"] = us_fwd
    ret["fwd_tflops"] = (fwd_flop) / 1.0e6 / us_fwd
    ret["fwd_gb_per_sec"] = (fwd_num_bytes) / 1.0e3 / us_fwd
    ret["bwd_us"] = us_bwd
    ret["bwd_tflops"] = (bwd_flop) / 1.0e6 / us_bwd
    ret["bwd_gb_per_sec"] = (bwd_num_bytes) / 1.0e3 / us_bwd
    return ret


@benchmark()
def flash_attn_varlen_func_benchmark(
    batch_size,
    nheads,
    seqlen_q,
    seqlen_k,
    d,
    d_v,
    min_seqlen_q,
    dropout_p,
    causal,
    local,
    bias_type,
    deterministic,
    gqa_ratio,
    dtype,
    input_layout,
):
    return test_flash_attn_varlen_func(
        batch_size=batch_size,
        nheads=nheads,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        d=d,
        d_v=d_v,
        min_seqlen_q=min_seqlen_q,
        dropout_p=dropout_p,
        causal=causal,
        local=local,
        bias_type=bias_type,
        deterministic=deterministic,
        gqa_ratio=gqa_ratio,
        dtype=dtype,
        input_layout=input_layout,
    )


# Query heads of test_varlen_flash_attn_seq_padding, which takes no head count of its own.
SEQ_PADDING_NHEADS = 8


EXPANDED_LAYOUTS = ["q", "k", "v", "q_one_token", "kv_one_token", "kv_mqa"]


@pytest.mark.parametrize("d", [128, 256])
@pytest.mark.parametrize("layout", EXPANDED_LAYOUTS)
def test_flash_attn_varlen_func_expanded_inputs(layout, d, monkeypatch):
    """Expanded q/k/v must match a dense copy and reach the kernel uncopied.

    The ASM varlen kernels misread a token stride of 0, with no error. One-token
    and MQA inputs must stay on the same kernel as the dense call. hd256 runs
    self-attention, which gfx950 sends to mha_v4's THD rows.
    """
    torch.manual_seed(0)
    batch = 1 if layout.endswith("one_token") else 13
    seqlen_k = 1 if layout == "kv_one_token" else 32
    seqlen_q = 1
    if d == 256:
        seqlen_q = seqlen_k = 1 if layout.endswith("one_token") else 32
    nheads, nheads_k = 4, 2
    q = torch.randn(batch * seqlen_q, nheads, d, device="cuda", dtype=dtypes.bf16)
    k = torch.randn(batch * seqlen_k, nheads_k, d, device="cuda", dtype=dtypes.bf16)
    v = torch.randn_like(k)

    def zero_token_stride(x):
        return x.as_strided(x.shape, (0, *x.stride()[1:]))

    if layout == "q_one_token":
        q = zero_token_stride(q)
    elif layout == "kv_one_token":
        k, v = zero_token_stride(k), zero_token_stride(v)
    elif layout == "kv_mqa":
        k, v = k[:, :1].expand_as(k), v[:, :1].expand_as(v)
    elif layout == "q":
        q = q[:1].expand_as(q)
    elif layout == "k":
        k = k[:1].expand_as(k)
    else:
        v = v[:1].expand_as(v)
    cu_seqlens_q = torch.arange(batch + 1, dtype=torch.int32, device="cuda") * seqlen_q
    cu_seqlens_k = cu_seqlens_q if d == 256 else cu_seqlens_q * seqlen_k
    args = (cu_seqlens_q, cu_seqlens_k, seqlen_q, seqlen_k)

    seen = []

    def spy(name, fn):
        def wrapped(q, k, v, *a, **kw):
            seen.append((name, q.data_ptr(), k.data_ptr(), v.data_ptr()))
            return fn(q, k, v, *a, **kw)

        return wrapped

    for name in (
        "fmha_v3_varlen_fwd",
        "fmha_fwd_bf16_opus_varlen_fwd",
        "mha_varlen_fwd",
    ):
        monkeypatch.setattr(mha_ops, name, spy(name, getattr(mha_ops, name)))
    v4_entry = mha_ops._mha_v4_thd_entry()
    if v4_entry is not None:
        v4_spy = (spy("mha_v4", v4_entry[0]), *v4_entry[1:])
        monkeypatch.setattr(mha_ops, "_mha_v4_thd_entry", lambda: v4_spy)

    def dense(x):
        return torch.empty(x.shape, dtype=x.dtype, device=x.device).copy_(x)

    out, lse = aiter.flash_attn_varlen_func(q, k, v, *args, return_lse=True)
    out_ref, lse_ref = aiter.flash_attn_varlen_func(
        dense(q), dense(k), dense(v), *args, return_lse=True
    )
    torch.testing.assert_close(out, out_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse, lse_ref, atol=1e-3, rtol=1e-3)
    assert seen[0][1:] == (q.data_ptr(), k.data_ptr(), v.data_ptr())
    if layout in ("q_one_token", "kv_one_token", "kv_mqa"):
        assert seen[0][0] == seen[-1][0]


PAGED_KV_HEAD_CONFIGS = [(64, 8, 2), (96, 8, 2), (128, 8, 2), (256, 8, 8)]


@pytest.mark.parametrize("dtype", [dtypes.fp16, dtypes.bf16])
@pytest.mark.parametrize("d, nheads, nheads_k", PAGED_KV_HEAD_CONFIGS)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("seqlens_q", [[1, 5, 16], [1, 1, 1]])
def test_flash_attn_varlen_func_paged_kv(
    dtype, d, nheads, nheads_k, causal, return_lse, seqlens_q
):
    """block_table path must match the fp32 PyTorch reference.

    Cache slots that the block table does not reference hold +/-100, so a
    kernel that reads the wrong page or past a sequence end fails.
    """
    torch.random.manual_seed(0)
    page_size = 128
    seqlens_k = [300, 129, 16]
    num_pages = [(s + page_size - 1) // page_size for s in seqlens_k]
    total_pages = sum(num_pages) + 4
    k = torch.randn(sum(seqlens_k), nheads_k, d, device="cuda", dtype=dtype)
    v = torch.randn_like(k)
    k_cache = torch.full(
        (total_pages, page_size, nheads_k, d), 100.0, device="cuda", dtype=dtype
    )
    v_cache = torch.full_like(k_cache, -100.0)
    pages = torch.randperm(total_pages, device="cuda", dtype=torch.int32)
    block_table = torch.zeros(
        len(seqlens_q), max(num_pages), device="cuda", dtype=torch.int32
    )
    page, start = 0, 0
    for i, (n, s) in enumerate(zip(num_pages, seqlens_k)):
        block_table[i, :n] = pages[page : page + n]
        page += n
        for j, p in enumerate(block_table[i, :n].tolist()):
            lo, hi = start + j * page_size, min(start + (j + 1) * page_size, start + s)
            k_cache[p, : hi - lo] = k[lo:hi]
            v_cache[p, : hi - lo] = v[lo:hi]
        start += s
    cu_seqlens_q = torch.tensor(
        [0] + list(itertools.accumulate(seqlens_q)), dtype=torch.int32, device="cuda"
    )
    cu_seqlens_k = torch.tensor(
        [0] + list(itertools.accumulate(seqlens_k)), dtype=torch.int32, device="cuda"
    )
    q = torch.randn(sum(seqlens_q), nheads, d, device="cuda", dtype=dtype)

    out = aiter.flash_attn_varlen_func(
        q,
        k_cache,
        v_cache,
        cu_seqlens_q,
        cu_seqlens_k,
        max(seqlens_q),
        max(seqlens_k),
        causal=causal,
        return_lse=return_lse,
        block_table=block_table,
    )
    if return_lse:
        out, lse = out

    seqs = [
        (q[cq : cq + sq][None], k[ck : ck + sk][None], v[ck : ck + sk][None])
        for cq, sq, ck, sk in zip(
            cu_seqlens_q.tolist(), seqlens_q, cu_seqlens_k.tolist(), seqlens_k
        )
    ]

    def ref(**kwargs):
        return torch.cat(
            [run_torch(*s, None, None, causal=causal, **kwargs)[0] for s in seqs]
        )

    out_ref = ref()
    out_pt = ref(upcast=False, reorder_ops=True)
    out_diff = (out - out_ref).abs().max().item()
    out_tol = max(4 * (out_pt - out_ref).abs().max().item(), 0.01)
    assert out_diff <= out_tol, f"forward diff {out_diff} exceeds tolerance {out_tol}"
    if return_lse:
        lse_ref = torch.cat(
            [opus_ref_lse(qi, ki, causal)[0] for qi, ki, _ in seqs], dim=1
        )
        opus_check_lse("paged_kv", lse, lse_ref)


def ck_splitkv_q_tile(d):
    return 32 if d <= 32 else 64


def ck_splitkv_kv_tile(d):
    return 64 if d <= 64 else 128


def clamp_num_splits_to_kv_tiles(num_splits, num_n_blocks):
    """Python mirror of clamp_num_splits_to_kv_tiles in csrc/include/mha_common.h."""
    n = max(1, min(num_splits, num_n_blocks))
    while n > 1 and -(-num_n_blocks // n) == -(-num_n_blocks // (n - 1)):
        n -= 1
    return n


def ck_splitkv_num_splits_ref(
    batch, nheads, max_seqlen_q, max_seqlen_k, d, num_sms, max_splits=128
):
    """Python mirror of override_num_splits_if_necessary in csrc/include/mha_common.h.

    It mirrors the C++ so that the expected split count follows the device's CU count. The
    shape table below pins whether each shape splits at all, so a wrong mirror cannot hide
    behind a kernel that is wrong in the same way.
    """
    num_m_blocks = -(-max_seqlen_q // ck_splitkv_q_tile(d))
    num_n_blocks = -(-max_seqlen_k // ck_splitkv_kv_tile(d))
    batch_nheads_mblocks = batch * nheads * num_m_blocks
    if batch_nheads_mblocks >= 0.8 * num_sms:
        return 1
    max_splits = min(max_splits, num_sms)
    eff = []
    for n in range(1, max_splits + 1):
        waves = batch_nheads_mblocks * n / num_sms
        eff.append(waves / math.ceil(waves))
    best = max(eff)
    fill_splits = next(n for n in range(1, max_splits + 1) if eff[n - 1] >= 0.85 * best)
    return clamp_num_splits_to_kv_tiles(fill_splits, num_n_blocks)


# seqlens_q, seqlens_k, nheads, nheads_k, d, causal, splits
# splits: the shape cannot fill the device and has several KV tiles, so the KV must be split.
# The first grid dimension is splits * q-tiles, with q-tiles from ck_splitkv_q_tile.
PAGED_KV_SPLIT_SHAPES = [
    ([1], [5184], 8, 8, 128, False, True),  # decode, far from filling the device
    ([1] * 2, [4096] * 2, 32, 8, 128, False, True),  # GQA decode
    ([1] * 16, [2048] * 16, 8, 8, 64, False, True),
    ([16] * 4, [2048] * 4, 32, 8, 128, False, True),  # short prefill chunk
    ([64] * 2, [4096] * 2, 32, 8, 128, False, True),  # q-tile of 64 rows, full
    ([80] * 2, [2048] * 2, 32, 8, 128, False, True),  # two q-tiles of 64 rows
    ([1], [5184], 8, 8, 32, False, True),  # head dim 32
    ([48] * 2, [2048] * 2, 8, 8, 32, False, True),  # two q-tiles of 32 rows
    ([1] * 16, [5184] * 16, 8, 8, 32, False, True),
    ([1] * 4, [16, 300, 5184, 129], 8, 8, 128, False, True),  # mixed KV lengths
    ([1, 16, 32], [2048] * 3, 8, 8, 128, True, True),  # causal, mixed q lengths
    ([1], [16], 8, 8, 128, False, False),  # one KV tile: nothing to split
    ([1], [256], 8, 8, 128, False, True),  # short KV: capped by the KV tiles
    ([1] * 8, [256] * 8, 32, 8, 128, False, True),
    ([1] * 8, [1024] * 8, 32, 8, 128, False, True),  # clamped to fewer splits
    ([1], [256], 8, 8, 32, False, True),
    ([16] * 16, [512] * 16, 32, 8, 128, False, False),  # fills the device: no split
]


def paged_kv_grid(call):
    """Launch grid of the split-KV kernel of call(), read from the profiler trace.

    Like test_aiter_add.py, this re-profiles because the profiler now and then records no
    kernel for a short run.
    """
    names = []
    for _ in range(3):
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            call()
            torch.cuda.synchronize()
        with tempfile.TemporaryDirectory() as tmp:
            trace = os.path.join(tmp, "trace.json")
            prof.export_chrome_trace(trace)
            with open(trace) as f:
                events = json.load(f)["traceEvents"]
        kernels = [e for e in events if e.get("cat") == "kernel"]
        names = [e["name"] for e in kernels]
        # CK class names: FmhaFwdSplitKVKernel and FmhaFwdSplitKVCombineKernel
        main = [
            e for e in kernels if "SplitKV" in e["name"] and "Combine" not in e["name"]
        ]
        if main:
            assert len(main) == 1, f"expected one split-KV kernel, got {names}"
            return main[0]["args"]["grid"]
    raise AssertionError(
        f"no split-KV kernel in the profiler trace, kernels seen: {names}"
    )


@pytest.mark.parametrize("dtype", [dtypes.fp16, dtypes.bf16])
@pytest.mark.parametrize(
    "seqlens_q, seqlens_k, nheads, nheads_k, d, causal, splits", PAGED_KV_SPLIT_SHAPES
)
def test_flash_attn_varlen_func_paged_kv_num_splits(
    dtype, seqlens_q, seqlens_k, nheads, nheads_k, d, causal, splits
):
    """The paged-KV path must split the KV when batch * heads * q-tiles cannot fill the GPU.

    The split count is read from the launch grid of the split-KV kernel, which is
    [splits * q-tiles, heads, batch]. A decode step with GQA (seqlen_q == 1) is packed into
    the q-tile, so the kernel then launches nheads_k instead of nheads in the second dimension.
    The output must match the fp32 reference, as in test_flash_attn_varlen_func_paged_kv.
    """
    torch.random.manual_seed(0)
    page_size, batch = 128, len(seqlens_q)
    num_pages = [(s + page_size - 1) // page_size for s in seqlens_k]
    k = torch.randn(sum(seqlens_k), nheads_k, d, device="cuda", dtype=dtype)
    v = torch.randn_like(k)
    # Slots that the block table does not reference hold +/-100, so a kernel that reads
    # past a sequence end, as an empty split might, fails.
    k_cache = torch.full(
        (sum(num_pages), page_size, nheads_k, d), 100.0, device="cuda", dtype=dtype
    )
    v_cache = torch.full_like(k_cache, -100.0)
    pages = torch.randperm(sum(num_pages), device="cuda", dtype=torch.int32)
    block_table = torch.zeros(batch, max(num_pages), device="cuda", dtype=torch.int32)
    page, start = 0, 0
    for i, (n, s) in enumerate(zip(num_pages, seqlens_k)):
        block_table[i, :n] = pages[page : page + n]
        page += n
        for j, p in enumerate(block_table[i, :n].tolist()):
            lo, hi = start + j * page_size, min(start + (j + 1) * page_size, start + s)
            k_cache[p, : hi - lo] = k[lo:hi]
            v_cache[p, : hi - lo] = v[lo:hi]
        start += s
    cu_seqlens_q = torch.tensor(
        [0] + list(itertools.accumulate(seqlens_q)), dtype=torch.int32, device="cuda"
    )
    cu_seqlens_k = torch.tensor(
        [0] + list(itertools.accumulate(seqlens_k)), dtype=torch.int32, device="cuda"
    )
    q = torch.randn(sum(seqlens_q), nheads, d, device="cuda", dtype=dtype)

    def call():
        return aiter.flash_attn_varlen_func(
            q,
            k_cache,
            v_cache,
            cu_seqlens_q,
            cu_seqlens_k,
            max(seqlens_q),
            max(seqlens_k),
            causal=causal,
            block_table=block_table,
        )

    out = call()  # also builds the module outside the profiled region
    torch.cuda.synchronize()
    grid = paged_kv_grid(call)

    device = torch.cuda.current_device()  # the C++ asks hipGetDevice for the CU count
    num_sms = 2 * torch.cuda.get_device_properties(device).multi_processor_count
    expected = ck_splitkv_num_splits_ref(
        batch, nheads, max(seqlens_q), max(seqlens_k), d, num_sms
    )
    q_tiles = -(-max(seqlens_q) // ck_splitkv_q_tile(d))
    assert (
        expected > 1
    ) == splits, f"mirror returned {expected} splits, table says {splits}"
    heads_launched = nheads_k if max(seqlens_q) == 1 else nheads
    assert grid[:3] == [expected * q_tiles, heads_launched, batch], grid

    seqs = [
        (q[cq : cq + sq][None], k[ck : ck + sk][None], v[ck : ck + sk][None])
        for cq, sq, ck, sk in zip(
            cu_seqlens_q.tolist(), seqlens_q, cu_seqlens_k.tolist(), seqlens_k
        )
    ]

    def ref(**kwargs):
        return torch.cat(
            [run_torch(*s, None, None, causal=causal, **kwargs)[0] for s in seqs]
        )

    out_ref = ref()
    out_pt = ref(upcast=False, reorder_ops=True)
    out_diff = (out - out_ref).abs().max().item()
    out_tol = max(4 * (out_pt - out_ref).abs().max().item(), 0.01)
    assert out_diff <= out_tol, f"forward diff {out_diff} exceeds tolerance {out_tol}"


@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("gqa_ratio", [1, 8])
@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize(
    "padding_scenario",
    ["mixed", "q_only", "k_only", "no_padding"],
)
@pytest.mark.parametrize("dtype", [dtypes.fp16, dtypes.bf16])
@pytest.mark.parametrize(
    "d,d_v",
    [
        (32, 32),
        (40, 40),
        (59, 59),
        (64, 64),
        (96, 96),
        (111, 111),
        (128, 128),
        (160, 160),
        (192, 192),
        (224, 224),
        (256, 256),
    ],
)
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (113, 203),
        (128, 217),
        (113, 211),
        (108, 256),
        (256, 512),
        (512, 256),
        (1024, 1024),
        (1023, 1024),
        (1024, 1023),
        (2048, 2048),
    ],
)
@pytest.mark.parametrize("local", [False, True])
def test_varlen_flash_attn_seq_padding(
    batch_size,
    gqa_ratio,
    deterministic,
    padding_scenario,
    dtype,
    d,
    d_v,
    seqlen_q,
    seqlen_k,
    local,
):
    """End-to-end check that CK group-mode varlen path respects padded tokens."""
    torch.random.manual_seed(0)

    nheads = SEQ_PADDING_NHEADS
    device = "cuda"

    assert nheads % gqa_ratio == 0
    nheads_k = nheads // gqa_ratio

    # Dynamically generate padding configurations
    q_padded_lens = torch.randint(seqlen_q // 2, seqlen_q + 1, (batch_size,)).tolist()
    q_actual_lens = [
        torch.randint(max(1, l // 2), l + 1, (1,)).item() for l in q_padded_lens
    ]
    k_padded_lens = torch.randint(seqlen_k // 2, seqlen_k + 1, (batch_size,)).tolist()
    k_actual_lens = [
        torch.randint(max(1, l // 2), l + 1, (1,)).item() for l in k_padded_lens
    ]

    if padding_scenario == "q_only":
        k_actual_lens = k_padded_lens
    elif padding_scenario == "k_only":
        q_actual_lens = q_padded_lens
    elif padding_scenario == "no_padding":
        q_actual_lens = q_padded_lens
        k_actual_lens = k_padded_lens

    q_s = max(q_padded_lens)
    k_s = max(k_padded_lens)
    window_size = (-1, -1) if not local else torch.randint(0, k_s, (2,))

    q = torch.zeros(batch_size, q_s, nheads, d, device=device, dtype=dtype)
    k = torch.zeros(batch_size, k_s, nheads_k, d, device=device, dtype=dtype)
    v = torch.zeros(batch_size, k_s, nheads_k, d_v, device=device, dtype=dtype)

    for i in range(batch_size):
        q[i, : q_actual_lens[i]] = torch.randn(
            q_actual_lens[i], nheads, d, device=device, dtype=dtype
        )
        k[i, : k_actual_lens[i]] = torch.randn(
            k_actual_lens[i], nheads_k, d, device=device, dtype=dtype
        )
        v[i, : k_actual_lens[i]] = torch.randn(
            k_actual_lens[i], nheads_k, d_v, device=device, dtype=dtype
        )

    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)

    query_padding_mask = torch.arange(q_s, device=device).unsqueeze(0).expand(
        batch_size, -1
    ) < torch.tensor(q_actual_lens, device=device).unsqueeze(1)
    key_padding_mask = torch.arange(k_s, device=device).unsqueeze(0).expand(
        batch_size, -1
    ) < torch.tensor(k_actual_lens, device=device).unsqueeze(1)

    dout = torch.randn_like(q, dtype=q.dtype, device=device)
    out_ck, dq_ck, dk_ck, dv_ck = run_ck_seq_padding(
        q,
        k,
        v,
        q_actual_lens,
        k_actual_lens,
        q_padded_lens,
        k_padded_lens,
        deterministic,
        causal=True,
        window_size=window_size,
        dout=dout,
    )

    out_ref, dq_ref, dk_ref, dv_ref = run_torch(
        q,
        k,
        v,
        query_padding_mask,
        key_padding_mask,
        bias=None,
        alibi_slopes=None,
        dout=dout,
        dropout_p=0.0,
        dropout_mask=None,
        causal=True,
        window_size=window_size,
    )

    out_pt, dq_pt, dk_pt, dv_pt = run_torch(
        q,
        k,
        v,
        query_padding_mask,
        key_padding_mask,
        bias=None,
        alibi_slopes=None,
        dout=dout,
        dropout_p=0.0,
        dropout_mask=None,
        causal=True,
        window_size=window_size,
        upcast=False,
        reorder_ops=True,
    )

    query_mask = (
        (
            torch.arange(q.shape[1], device=device).unsqueeze(0)
            < torch.tensor(q_actual_lens, device=device).unsqueeze(1)
        )
        .unsqueeze(-1)
        .unsqueeze(-1)
    )

    out_ck_masked = out_ck.masked_fill(~query_mask, 0.0)
    out_ref_masked = out_ref.masked_fill(~query_mask, 0.0)
    out_pt_masked = out_pt.masked_fill(~query_mask, 0.0)

    out_diff = (out_ck_masked - out_ref_masked).abs().max().item()
    ref_diff = (out_pt_masked - out_ref_masked).abs().max().item()

    out_tol = max(4 * ref_diff, 0.01)

    print(
        f"\nGroup Mode Test (bs={batch_size}, {gqa_ratio}, {padding_scenario}, {dtype}, local={local}) | Max diff: {out_diff} | Ref diff: {ref_diff} | Tol: {out_tol}"
    )
    assert out_diff <= out_tol
    if dtype == dtypes.bf16:
        mean_diff = (out_ck_masked - out_ref_masked).abs().float().mean().item()
        ref_mean_diff = (out_pt_masked - out_ref_masked).abs().float().mean().item()
        assert mean_diff <= ref_mean_diff

    def _mask_grad(tensor, lens):
        masked = tensor.clone()
        for i, length in enumerate(lens):
            masked[i, length:] = 0
        return masked

    dq_ref_masked = _mask_grad(dq_ref, q_actual_lens)
    dq_pt_masked = _mask_grad(dq_pt, q_actual_lens)
    dq_ck_masked = _mask_grad(dq_ck, q_actual_lens)

    dk_ref_masked = _mask_grad(dk_ref, k_actual_lens)
    dk_pt_masked = _mask_grad(dk_pt, k_actual_lens)
    dk_ck_masked = _mask_grad(dk_ck, k_actual_lens)

    dv_ref_masked = _mask_grad(dv_ref, k_actual_lens)
    dv_pt_masked = _mask_grad(dv_pt, k_actual_lens)
    dv_ck_masked = _mask_grad(dv_ck, k_actual_lens)

    dq_pt_diff = (dq_pt_masked - dq_ref_masked).abs().max().item()
    dk_pt_diff = (dk_pt_masked - dk_ref_masked).abs().max().item()
    dv_pt_diff = (dv_pt_masked - dv_ref_masked).abs().max().item()
    print(f"dQ Pytorch max diff (masked): {dq_pt_diff}")
    print(f"dK Pytorch max diff (masked): {dk_pt_diff}")
    print(f"dV Pytorch max diff (masked): {dv_pt_diff}")

    dq_tol = max(10 * dq_pt_diff, 0.01)
    dk_tol = max(10 * dk_pt_diff, 0.01)
    dv_tol = max(10 * dv_pt_diff, 0.01)

    dq_ck_diff = (dq_ck_masked - dq_ref_masked).abs().max().item()
    dk_ck_diff = (dk_ck_masked - dk_ref_masked).abs().max().item()
    dv_ck_diff = (dv_ck_masked - dv_ref_masked).abs().max().item()

    print(f"dQ CK max diff (masked): {dq_ck_diff}")
    print(f"dK CK max diff (masked): {dk_ck_diff}")
    print(f"dV CK max diff (masked): {dv_ck_diff}")

    assert dq_ck_diff <= dq_tol
    assert dk_ck_diff <= dk_tol
    assert dv_ck_diff <= dv_tol


@benchmark()
def varlen_flash_attn_seq_padding_benchmark(
    batch_size,
    gqa_ratio,
    deterministic,
    padding_scenario,
    dtype,
    d,
    d_v,
    seqlen_q,
    seqlen_k,
    local,
):
    return test_varlen_flash_attn_seq_padding(
        batch_size=batch_size,
        gqa_ratio=gqa_ratio,
        deterministic=deterministic,
        padding_scenario=padding_scenario,
        dtype=dtype,
        d=d,
        d_v=d_v,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        local=local,
    )


@pytest.mark.parametrize("dtype", [dtypes.fp16, dtypes.bf16])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("min_seqlen_q", [1, 2])
def test_flash_attn_varlen_func_min_seqlen_q_computes_short_seqs(
    dtype, d, causal, min_seqlen_q
):
    """Sequences with seqlen_q <= min_seqlen_q must be computed, not skipped."""
    torch.random.manual_seed(0)
    seqlens_q = [1, 2, 8, 1]
    seqlens_k = [64, 2, 40, 1]
    cu_seqlens_q = torch.tensor(
        [0] + list(itertools.accumulate(seqlens_q)), dtype=torch.int32, device="cuda"
    )
    cu_seqlens_k = torch.tensor(
        [0] + list(itertools.accumulate(seqlens_k)), dtype=torch.int32, device="cuda"
    )
    q = torch.randn(sum(seqlens_q), 8, d, device="cuda", dtype=dtype)
    k = torch.randn(sum(seqlens_k), 8, d, device="cuda", dtype=dtype)
    v = torch.randn_like(k)

    def run(min_q):
        return aiter.flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max(seqlens_q),
            max(seqlens_k),
            min_seqlen_q=min_q,
            causal=causal,
            return_lse=True,
            out=torch.full_like(q, float("nan")),
        )

    out_ref, lse_ref = run(0)
    out, lse = run(min_seqlen_q)
    torch.testing.assert_close(out, out_ref, atol=0, rtol=0)
    torch.testing.assert_close(lse, lse_ref, atol=0, rtol=0)


# gfx950 BF16 hd256 varlen self-attention, which flash_attn_varlen_func runs on mha_v4's THD rows:
# ragged documents with one cu_seqlens tensor for Q and K, any GQA ratio, causal or not, and with
# AITER_FMHA_V4_THD_KV_SPLITS each work-group's key walk in KV slices merged by lse_merge.
# The default BSHD sweep gives Q and K different lengths, so it never reaches these rows; the
# launched kernels are checked in the profiler trace.
_THD_HD256_FWD_KERNEL = "fmha_fwd_hd256_bf16_varlen"
_THD_KV_SPLIT_MERGE_KERNEL = "_lse_merge_kernel"
_THD_KV_SPLITS_ENV = "AITER_FMHA_V4_THD_KV_SPLITS"
# AITER_FMHA_V4_THD=0 turns the route off, and mha_v4 needs Triton, so without either the cases
# below would not reach the THD rows.
_THD_HD256_ENABLED = (
    get_gfx() == "gfx950"
    and os.environ.get("AITER_FMHA_V4_THD", "1") != "0"
    and importlib.util.find_spec("triton") is not None
)
_THD_HD256_CASES = [
    # (gqa_ratio, causal, kv_splits); kv_splits None leaves the default, one slice.
    (1, False, None),
    (1, True, None),
    (6, False, None),
    (6, True, None),
    (6, True, 2),
]


def _launched_gpu_kernels(fn):
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        result = fn()
        torch.cuda.synchronize()
    names = {
        e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
    }
    return result, names


@pytest.mark.skipif(
    not _THD_HD256_ENABLED,
    reason="gfx950 hd256 BF16 THD rows (off on other GPUs, without Triton, or with "
    "AITER_FMHA_V4_THD=0)",
)
@pytest.mark.parametrize("gqa_ratio,causal,kv_splits", _THD_HD256_CASES)
def test_flash_attn_varlen_func_thd_hd256(gqa_ratio, causal, kv_splits):
    torch.random.manual_seed(0)
    batch_size, seqlen, nheads, d = 3, 1024, 12, 256
    nheads_k = nheads // gqa_ratio
    dtype = dtypes.bf16
    q = torch.randn(
        batch_size, seqlen, nheads, d, device="cuda", dtype=dtype, requires_grad=True
    )
    k = torch.randn(
        batch_size, seqlen, nheads_k, d, device="cuda", dtype=dtype, requires_grad=True
    )
    v = torch.randn(
        batch_size, seqlen, nheads_k, d, device="cuda", dtype=dtype, requires_grad=True
    )
    # Ragged documents, the same for Q and K.
    padding_mask = generate_random_padding_mask(
        seqlen, batch_size, "cuda", mode="third"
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
    ) = generate_qkv(q, k, v, padding_mask, padding_mask, qkvpacked=True)
    assert cu_seqlens_k is cu_seqlens_q

    saved_splits = os.environ.get(_THD_KV_SPLITS_ENV)
    if kv_splits is None:
        os.environ.pop(_THD_KV_SPLITS_ENV, None)
    else:
        os.environ[_THD_KV_SPLITS_ENV] = str(kv_splits)
    try:
        (out_unpad, _), kernels = _launched_gpu_kernels(
            lambda: aiter.flash_attn_varlen_func(
                q_unpad,
                k_unpad,
                v_unpad,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                causal=causal,
                return_lse=True,
            )
        )
    finally:
        if saved_splits is None:
            os.environ.pop(_THD_KV_SPLITS_ENV, None)
        else:
            os.environ[_THD_KV_SPLITS_ENV] = saved_splits
    case = f"{gqa_ratio=} {causal=} {kv_splits=}"
    attn_kernels = sorted(
        n for n in kernels if "fmha" in n.lower() or "attn" in n.lower()
    )
    assert any(
        _THD_HD256_FWD_KERNEL in n for n in kernels
    ), f"{case}: expected the THD row {_THD_HD256_FWD_KERNEL}, launched {attn_kernels}"
    merged = any(_THD_KV_SPLIT_MERGE_KERNEL in n for n in kernels)
    assert merged == (
        kv_splits is not None and kv_splits > 1
    ), f"{case}: KV-split merge launched={merged}"

    out = output_pad_fn(out_unpad)
    dout = torch.randn_like(out)
    dq_unpad, dk_unpad, dv_unpad = torch.autograd.grad(
        out, (q_unpad, k_unpad, v_unpad), dout
    )
    dq, dk, dv = dq_pad_fn(dq_unpad), dk_pad_fn(dk_unpad), dk_pad_fn(dv_unpad)

    out_ref, dq_ref, dk_ref, dv_ref = run_torch(
        q, k, v, padding_mask, padding_mask, dout=dout, causal=causal
    )
    out_pt, dq_pt, dk_pt, dv_pt = run_torch(
        q,
        k,
        v,
        padding_mask,
        padding_mask,
        dout=dout,
        causal=causal,
        upcast=False,
        reorder_ops=True,
    )

    out_diff = (out - out_ref).abs().max().item()
    out_tol = max(4 * (out_pt - out_ref).abs().max().item(), 0.01)
    print(f"THD {case}: out max diff {out_diff} (tolerance {out_tol})")
    assert out_diff <= out_tol, f"{case}: forward diff {out_diff} exceeds {out_tol}"
    mean_diff = (out - out_ref).abs().float().mean().item()
    ref_mean_diff = (out_pt - out_ref).abs().float().mean().item()
    assert (
        mean_diff <= ref_mean_diff
    ), f"{case}: forward mean diff {mean_diff} exceeds the torch bf16 reference {ref_mean_diff}"
    for name, grad, grad_ref, grad_pt in (
        ("dQ", dq, dq_ref, dq_pt),
        ("dK", dk, dk_ref, dk_pt),
        ("dV", dv, dv_ref, dv_pt),
    ):
        diff = (grad - grad_ref).abs().max().item()
        tol = max(10 * (grad_pt - grad_ref).abs().max().item(), 0.01)
        print(f"THD {case}: {name} max diff {diff} (tolerance {tol})")
        assert diff <= tol, f"{case}: {name} diff {diff} exceeds {tol}"


# flash_attn_varlen_func runs a FlyDSL kernel on gfx950 for the forward-only bf16 / fp16 calls
# that would otherwise reach CK (aiter/ops/flydsl/fmha_kernels.py, flydsl_mha_varlen_fwd).
# (nheads, nheads_k, d): ViT towers (MHA at head dim 64 and 80) and GQA 4 at head dim 128 and 256.
_FLYDSL_VARLEN_HEADS = ((16, 16, 64), (16, 16, 80), (8, 2, 128), (8, 2, 256))
# (key prefix, causal, window_size, logits_soft_cap, sink, return_lse)
_FLYDSL_VARLEN_CALLS = (
    # SGLang's ViT call: full attention, one cu_seqlens tensor for Q and K.
    (0, False, (-1, -1, 0), 0.0, False, False),
    # Causal self-attention with the LSE.
    (0, True, (-1, -1, 0), 0.0, False, True),
    # Extend: every sequence also attends a cached prefix, so cu_seqlens_k is its own tensor.
    (1024, True, (-1, -1, 0), 0.0, False, False),
    # gpt-oss sliding-window layer: learned sink.
    (0, True, (128, 0, 0), 0.0, True, True),
    # Two-sided window with a soft cap.
    (0, False, (64, 32, 0), 30.0, False, False),
)


def _flydsl_varlen_cases(batch_size=4, dtype_names=("bf16", "fp16")):
    """Argument rows of test_flash_attn_varlen_func_flydsl that the FlyDSL kernel serves."""
    return [
        (batch_size, 1024, 1024 + call[0], *heads, dtypes.d_dtypes[dtype], *call[1:])
        for dtype, heads, call in itertools.product(
            dtype_names, _FLYDSL_VARLEN_HEADS, _FLYDSL_VARLEN_CALLS
        )
        # bf16 without a window, sink or cap stays on ASM v3 at head dim 128, and on
        # mha_v4 at head dim 256 with one cu_seqlens tensor.
        if dtype != "bf16"
        or heads[2] not in (128, 256)
        or call[2] != (-1, -1, 0)
        or (heads[2] == 256 and call[0])
    ]


@contextlib.contextmanager
def _env_var(name, value):
    old = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old


@contextlib.contextmanager
def _record_varlen_kernels():
    """The varlen forward kernels the public entry point asks, in order. The FlyDSL kernel
    is "flydsl" when it serves the call and "flydsl declined" when it hands it back."""
    from aiter.ops.flydsl import fmha_kernels

    seen = []

    def spy(name, fn):
        def wrapped(*args, **kwargs):
            seen.append(name)
            return fn(*args, **kwargs)

        return wrapped

    flydsl = fmha_kernels.flydsl_mha_varlen_fwd

    def flydsl_spy(*args, **kwargs):
        res = flydsl(*args, **kwargs)
        seen.append("flydsl" if res is not None else "flydsl declined")
        return res

    # The dispatch looks every one of them up per call.
    with pytest.MonkeyPatch.context() as patch:
        for name in (
            "fmha_v3_varlen_fwd",
            "fmha_fwd_bf16_opus_varlen_fwd",
            "mha_varlen_fwd",
        ):
            patch.setattr(mha_ops, name, spy(name, getattr(mha_ops, name)))
        v4_entry = mha_ops._mha_v4_thd_entry()
        if v4_entry is not None:
            v4_spy = (spy("mha_v4", v4_entry[0]), *v4_entry[1:])
            patch.setattr(mha_ops, "_mha_v4_thd_entry", lambda: v4_spy)
        patch.setattr(fmha_kernels, "flydsl_mha_varlen_fwd", flydsl_spy)
        yield seen


def _flydsl_varlen_ref(
    q, k, v, lens_q, lens_k, scale, causal, window_size, logits_soft_cap, sink_ptr
):
    """fp32 reference of a packed call whose sequences have seqlen_k >= seqlen_q: the
    output, the [Hq, total_q] LSE and the number of attended (query, key) pairs.

    Row i of a sequence sits at key position i + seqlen_k - seqlen_q and attends the keys
    from position - left to position + right. sink_ptr adds one valueless logit per query
    head.
    """
    left, right = window_size[:2]
    if causal:
        right = 0
    ratio = q.size(1) // k.size(1)
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    lse = torch.empty(q.size(1), q.size(0), dtype=torch.float32, device=q.device)
    pairs = q0 = k0 = 0
    for sq, sk in zip(lens_q, lens_k):
        pos = torch.arange(sq, device=q.device)[:, None] + sk - sq
        key = torch.arange(sk, device=q.device)[None, :]
        keep = torch.ones(sq, sk, dtype=torch.bool, device=q.device)
        if right >= 0:
            keep &= key <= pos + right
        if left >= 0:
            keep &= key >= pos - left
        ks = k[k0 : k0 + sk].float().repeat_interleave(ratio, dim=1)
        vs = v[k0 : k0 + sk].float().repeat_interleave(ratio, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q[q0 : q0 + sq].float(), ks) * scale
        if logits_soft_cap > 0:
            scores = logits_soft_cap * torch.tanh(scores / logits_soft_cap)
        scores = scores.masked_fill(~keep, float("-inf"))
        row_lse = torch.logsumexp(scores, dim=-1)
        if sink_ptr is not None:
            row_lse = torch.logaddexp(row_lse, sink_ptr[:, None])
        probs = torch.exp(scores - row_lse[..., None])
        out[q0 : q0 + sq] = torch.einsum("hqk,khd->qhd", probs, vs)
        lse[:, q0 : q0 + sq] = row_lse
        pairs += int(keep.sum())
        q0 += sq
        k0 += sk
    return out, lse, pairs


_FLYDSL_VARLEN_SKIP = pytest.mark.skipif(
    get_gfx_runtime() != "gfx950", reason="the FlyDSL varlen kernel is gfx950-only"
)


@_FLYDSL_VARLEN_SKIP
@pytest.mark.parametrize(
    "batch_size,seqlen_q,seqlen_k,nheads,nheads_k,d,dtype,causal,window_size,"
    "logits_soft_cap,sink,return_lse",
    _flydsl_varlen_cases(),
)
def test_flash_attn_varlen_func_flydsl(
    batch_size,
    seqlen_q,
    seqlen_k,
    nheads,
    nheads_k,
    d,
    dtype,
    causal,
    window_size,
    logits_soft_cap,
    sink,
    return_lse,
):
    """FlyDSL (the gfx950 default) and CK (AITER_DISABLE_FLYDSL_VARLEN=1) on packed
    sequences of different lengths, called with keywords and no output buffer as SGLang
    does. seqlen_k == seqlen_q is self-attention with one cu_seqlens tensor for Q and K;
    a longer seqlen_k gives each sequence its own key prefix. sink is the learned
    per-head sink (sink_ptr). Each candidate must have run its own backend."""
    torch.manual_seed(19378)
    # The longest sequence, a third of it, one token, and one that ends inside a tile.
    lens_q = [
        (seqlen_q, seqlen_q // 3 + 1, 1, max(seqlen_q - 63, 1))[i % 4]
        for i in range(batch_size)
    ]
    lens_k = [n + (seqlen_k - seqlen_q) // (i + 1) for i, n in enumerate(lens_q)]
    # 4x Q sharpens the softmax, so that a wrong row, mask, sink or cap moves the output
    # far past the tolerance (the scaled scores reach about 13, where a cap of 30 bends).
    q = (torch.randn(sum(lens_q), nheads, d, device="cuda") * 4).to(dtype)
    k = torch.randn(sum(lens_k), nheads_k, d, device="cuda", dtype=dtype)
    v = torch.randn_like(k)
    cu_seqlens_q = torch.tensor(
        [0, *itertools.accumulate(lens_q)], dtype=torch.int32, device="cuda"
    )
    cu_seqlens_k = cu_seqlens_q
    if lens_k != lens_q:
        cu_seqlens_k = torch.tensor(
            [0, *itertools.accumulate(lens_k)], dtype=torch.int32, device="cuda"
        )
    sink_ptr = torch.linspace(-1.0, 3.0, nheads, device="cuda") if sink else None
    kwargs = {
        "q": q,
        "k": k,
        "v": v,
        "cu_seqlens_q": cu_seqlens_q,
        "cu_seqlens_k": cu_seqlens_k,
        "max_seqlen_q": max(lens_q),
        "max_seqlen_k": max(lens_k),
        "softmax_scale": d**-0.5,
        "causal": causal,
        "window_size": window_size,
        "logits_soft_cap": logits_soft_cap,
        "sink_ptr": sink_ptr,
        "return_lse": return_lse,
    }
    o_ref, lse_ref, pairs = _flydsl_varlen_ref(
        q,
        k,
        v,
        lens_q,
        lens_k,
        d**-0.5,
        causal,
        window_size,
        logits_soft_cap,
        sink_ptr,
    )
    # The QK and PV products of the attended pairs.
    total_flops = 4 * nheads * d * pairs
    # Q in, O out, K and V in.
    total_bytes = (2 * q.numel() + k.numel() + v.numel()) * q.element_size()

    rtol, atol = (1e-3, 1e-3) if dtype == dtypes.fp16 else (2e-2, 1e-2)
    ret = {"gfx": get_gfx_runtime()}
    kernels = {
        "flydsl": {"flydsl"},
        "ck": {"flydsl declined", "mha_varlen_fwd"},
    }
    for name, disable in {"flydsl": "0", "ck": "1"}.items():
        with (
            _env_var("AITER_DISABLE_FLYDSL_VARLEN", disable),
            _record_varlen_kernels() as seen,
        ):
            res, us = run_perftest(aiter.flash_attn_varlen_func, **kwargs)
        out, lse = res if return_lse else (res, None)
        assert set(seen) == kernels[name], f"{name}: the calls ran on {set(seen)}"
        assert out.dtype == dtype, f"{name}: output dtype {out.dtype}"
        err = checkAllclose(
            o_ref,
            out.to(dtypes.fp32),
            rtol=rtol,
            atol=atol,
            msg=f"{name}: varlen",
        )
        assert err == 0, f"{name}: {err:.2%} of elements outside rtol/atol"
        if return_lse:
            # [Hq, total_q] natural-log LSE of the scaled scores.
            lse_err = checkAllclose(
                lse_ref, lse, rtol=1e-3, atol=1e-3, msg=f"{name}: varlen LSE"
            )
            assert lse_err == 0, f"{name}: {lse_err:.2%} of LSE values off"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = total_flops / us / 1e6
        ret[f"{name} TB/s"] = total_bytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


@benchmark()
def flash_attn_varlen_func_flydsl_benchmark(
    batch_size,
    seqlen_q,
    seqlen_k,
    nheads,
    nheads_k,
    d,
    dtype,
    causal,
    window_size,
    logits_soft_cap,
    sink,
    return_lse,
):
    return test_flash_attn_varlen_func_flydsl(
        batch_size,
        seqlen_q,
        seqlen_k,
        nheads,
        nheads_k,
        d,
        dtype,
        causal,
        window_size,
        logits_soft_cap,
        sink,
        return_lse,
    )


@_FLYDSL_VARLEN_SKIP
def test_flash_attn_varlen_func_flydsl_gate():
    """The calls the FlyDSL gate serves and the ones it hands back to ASM / mha_v4 / CK."""
    from aiter.ops.flydsl.fmha_kernels import flydsl_mha_varlen_fwd

    torch.manual_seed(0)
    hq, lens = 8, [100, 156]
    total, max_len = sum(lens), max(lens)
    cu = torch.tensor(
        [0, *itertools.accumulate(lens)], dtype=torch.int32, device="cuda"
    )

    def gate(d=128, d_v=None, dtype=dtypes.fp16, hk=2, cu_k=cu, q=None, k=None, **kw):
        if q is None:
            q = torch.randn(total, hq, d, dtype=dtype, device="cuda")
        if k is None:
            k = torch.randn(total, hk, d, dtype=dtype, device="cuda")
        v = torch.randn(total, hk, d_v or d, dtype=dtype, device="cuda")
        kw = {"causal": True, **kw}
        return flydsl_mha_varlen_fwd(q, k, v, cu, cu_k, max_len, max_len, **kw)

    bf16 = {"dtype": dtypes.bf16}
    sink_ptr = torch.zeros(hq, device="cuda")
    one = torch.ones(1, device="cuda")
    assert gate() is not None, "the FlyDSL gate declined a supported call"
    _, lse = gate(return_lse=True)
    assert lse.shape == (hq, total) and lse.dtype == torch.float32
    out = torch.empty(total, hq, 128, dtype=dtypes.fp16, device="cuda")
    assert gate(out=out) is out
    served = {
        "bf16 hd64": gate(d=64, **bf16),
        "bf16 hd80": gate(d=80, **bf16),
        # The ASM kernels take no window, sink or soft cap, and mha_v4 needs one
        # cu_seqlens tensor.
        "bf16 hd128 window": gate(window_size=(64, 0, 0), **bf16),
        "bf16 hd128 sink_ptr": gate(sink_ptr=sink_ptr, **bf16),
        "bf16 hd128 soft cap": gate(logits_soft_cap=30.0, **bf16),
        "bf16 hd256 GQA, own cu_seqlens_k": gate(d=256, cu_k=cu.clone(), **bf16),
        # Sink tokens exist only left of a left bound.
        "sink tokens without a left bound": gate(window_size=(-1, 0, 4)),
        "soft cap at head dim 256": gate(d=256, causal=False, logits_soft_cap=30.0),
    }
    declined = [name for name, res in served.items() if res is None]
    assert not declined, f"the FlyDSL gate declined supported calls: {declined}"

    offset_q = torch.randn(total * hq * 128 + 1, dtype=dtypes.fp16, device="cuda")
    declined = {
        "bf16 hd128, ASM v3": gate(**bf16),
        "bf16 hd256 MHA, ASM v3": gate(d=256, hk=hq, **bf16),
        "bf16 hd256 one cu_seqlens, mha_v4": gate(d=256, **bf16),
        "head dim 72": gate(d=72),
        "hd_v != hd_q": gate(d=192, d_v=128),
        "fp32": gate(dtype=torch.float32),
        "heads not divisible": gate(hk=3),
        "dropout": gate(dropout_p=0.1),
        "alibi": gate(alibi_slopes=torch.zeros(hq, device="cuda")),
        "bias": gate(bias=torch.zeros(max_len, max_len, device="cuda")),
        "attention probs": gate(return_attn_probs=True),
        "block table": gate(block_table=cu.view(1, -1)),
        "descales": gate(q_descale=one, k_descale=one, v_descale=one),
        "negative scale": gate(softmax_scale=-1.0),
        "int64 cu_seqlens": gate(cu_k=cu.long()),
        # 16-byte Q/K/V loads.
        "Q off a 16-byte boundary": gate(q=offset_q[1:].view(total, hq, 128)),
        "K with a last-dim stride": gate(
            k=torch.randn(total, 2, 256, dtype=dtypes.fp16, device="cuda")[..., ::2]
        ),
        "out of another dtype": gate(out=out.to(dtypes.bf16)),
        # The kernel has no sink tokens.
        "sink tokens under a left window": gate(window_size=(64, 0, 4)),
        # CK is faster.
        "soft cap on 128-row tiles": gate(causal=False, logits_soft_cap=30.0),
    }
    with _env_var("AITER_DISABLE_FLYDSL_VARLEN", "1"):
        declined["disabled by env"] = gate()
    with _env_var("AITER_ENABLE_FMHA_OPUS", "1"):
        declined["bf16 hd64 under the OPUS switch"] = gate(d=64, **bf16)
    with _env_var("CK_TILE_ATTENTION_LOGITS_SOFT_CAP_DEFAULT", "1"):
        declined["softsign soft cap"] = gate(logits_soft_cap=30.0)
    served = [name for name, res in declined.items() if res is not None]
    assert not served, f"the FlyDSL gate served unsupported calls: {served}"


@_FLYDSL_VARLEN_SKIP
def test_flash_attn_varlen_func_flydsl_dispatch_order():
    """The FlyDSL gate is asked ahead of the other varlen kernels, so it must hand back
    every bf16 call that ASM v3, mha_v4 or OPUS takes: each of those calls must still run
    on its kernel. The same call in fp16, which those kernels do not take, is the control
    that the FlyDSL kernel serves it."""
    torch.manual_seed(0)
    lens = [100, 156]
    total, max_len = sum(lens), max(lens)
    cu = torch.tensor(
        [0, *itertools.accumulate(lens)], dtype=torch.int32, device="cuda"
    )

    def kernels(dtype, d, hk, cu_k=cu, opus="0", **kw):
        q = torch.randn(total, 8, d, dtype=dtype, device="cuda")
        k = torch.randn(total, hk, d, dtype=dtype, device="cuda")
        v = torch.randn_like(k)
        with (
            _env_var("AITER_DISABLE_FLYDSL_VARLEN", "0"),
            _env_var("AITER_ENABLE_FMHA_OPUS", opus),
            _env_var("AITER_FMHA_V4_THD", "1"),
            _record_varlen_kernels() as seen,
        ):
            out = aiter.flash_attn_varlen_func(
                q, k, v, cu, cu_k, max_len, max_len, causal=True, **kw
            )
        assert torch.isfinite(out.float()).all()
        return seen

    bf16, fp16 = dtypes.bf16, dtypes.fp16
    served = ["flydsl"]
    asm_v3 = ["flydsl declined", "fmha_v3_varlen_fwd"]
    # Without Triton there is no mha_v4, and ASM v3 takes no GQA at head dim 256.
    v4 = "mha_v4" if mha_ops._mha_v4_thd_entry() is not None else "mha_varlen_fwd"
    cases = {
        "bf16 hd128, ASM v3": (kernels(bf16, 128, 2), asm_v3),
        "fp16 hd128": (kernels(fp16, 128, 2), served),
        "bf16 hd256 MHA, own cu_seqlens_k, ASM v3": (
            kernels(bf16, 256, 8, cu_k=cu.clone()),
            asm_v3,
        ),
        "fp16 hd256 MHA, own cu_seqlens_k": (
            kernels(fp16, 256, 8, cu_k=cu.clone()),
            served,
        ),
        "bf16 hd256 GQA, one cu_seqlens, mha_v4": (
            kernels(bf16, 256, 2),
            ["flydsl declined", v4],
        ),
        "bf16 hd256 GQA, own cu_seqlens_k": (
            kernels(bf16, 256, 2, cu_k=cu.clone()),
            served,
        ),
        "bf16 hd64 under AITER_ENABLE_FMHA_OPUS, OPUS": (
            kernels(bf16, 64, 2, opus="1"),
            ["flydsl declined", "fmha_fwd_bf16_opus_varlen_fwd"],
        ),
        "bf16 hd64": (kernels(bf16, 64, 2), served),
        # The kernel has no sink tokens.
        "fp16 hd128 sink tokens under a left window, CK": (
            kernels(fp16, 128, 2, window_size=(64, 0, 4)),
            ["flydsl declined", "mha_varlen_fwd"],
        ),
    }
    wrong = {name: seen for name, (seen, want) in cases.items() if seen != want}
    assert not wrong, f"calls on other kernels than expected: {wrong}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-b",
        "--batch_size",
        type=int,
        nargs="?",
        default=4,
        help="""Batch size.
    e.g.: -b 16""",
    )
    parser.add_argument(
        "-nh",
        "--nheads",
        type=int,
        nargs="?",
        default=16,
        help="""Number of attention heads.
    e.g. -nh 4""",
    )
    parser.add_argument(
        "-s",
        "--seqlen_q_k",
        type=dtypes.str2tuple,
        nargs="?",
        default=(4, 8),
        help="""Sequence length of query&key.
    e.g. -s 4,8""",
    )
    parser.add_argument(
        "-d_qk_v",
        type=dtypes.str2tuple,
        nargs="+",
        default=[
            (32, 32),
            (40, 40),
            (64, 64),
            (111, 111),
            (128, 128),
            (160, 160),
            (192, 192),
            (256, 256),
        ],
        help="""Dimension of query and key. Default is None.
        e.g.: -qk_v 256,256""",
    )
    parser.add_argument(
        "-dp",
        "--dropout_p",
        type=float,
        nargs="?",
        default=0.0,
        help="""Dropout probability."
    e.g. -dp 0.0""",
    )
    parser.add_argument(
        "-msq",
        "--min_seqlen_q",
        type=int,
        nargs="?",
        default=0,
        help="""Minimum sequence length of query.
    e.g. -msq 1""",
    )
    parser.add_argument(
        "-c",
        "--causal",
        type=dtypes.str2bool,
        nargs="*",
        default=[False, True],
        help="""Causal attention, default is [False, True].
    e.g. -c true  # enable causal attention
         -c false # disable causal attention""",
    )
    parser.add_argument(
        "-l",
        "--local",
        type=dtypes.str2bool,
        nargs="*",
        default=[False, True],
        help="""Local attention, default is [False, True].
        e.g. -l true # enable local attention
             -l false # disable local attention""",
    )
    parser.add_argument(
        "-bt",
        "--bias_type",
        type=str,
        default="no",
        help="Type of bias.",
    )
    parser.add_argument(
        "-det",
        "--deterministic",
        type=dtypes.str2bool,
        nargs="*",
        default=[False, True],
        help="""Deterministic attention, default is [False, True].
    e.g. -det true # enable deterministic attention
         -det false # disable deterministic attention""",
    )
    parser.add_argument(
        "-gr",
        "--gqa_ratio",
        type=int,
        nargs="+",
        choices=[1, 2, 4, 6, 8],
        default=[1, 4, 8],
        help="""gqa ratio.
    e.g. -gr 1""",
    )
    parser.add_argument(
        "-dt",
        "--dtype",
        type=str,
        nargs="+",
        choices=["bf16", "fp16"],
        default=["bf16", "fp16"],
        help="""Data type.
    e.g.: -dt bf16""",
    )
    parser.add_argument(
        "-i",
        "--input_layout",
        type=str,
        choices=["BSHD", "KVPACKED", "QKVPACKED"],
        default="BSHD",
        help="""input_layout.
        e.g.: -i BSHD""",
    )
    args = parser.parse_args()

    seqlen_q, seqlen_k = args.seqlen_q_k

    for dtype, d, causal, min_seqlen_q in itertools.product(
        (dtypes.fp16, dtypes.bf16), (64, 128), (False, True), (1, 2)
    ):
        test_flash_attn_varlen_func_min_seqlen_q_computes_short_seqs(
            dtype, d, causal, min_seqlen_q
        )

    collected = []
    for (
        dtype,
        (dim_qk, dim_v),
        gqa_ratio,
        causal,
        local,
        deterministic,
    ) in itertools.product(
        args.dtype,
        args.d_qk_v,
        args.gqa_ratio,
        args.causal,
        args.local,
        args.deterministic,
    ):
        ret = flash_attn_varlen_func_benchmark(
            args.batch_size,
            args.nheads,
            seqlen_q,
            seqlen_k,
            dim_qk,
            dim_v,
            args.min_seqlen_q,
            args.dropout_p,
            causal,
            local,
            args.bias_type,
            deterministic,
            gqa_ratio,
            dtypes.d_dtypes[dtype],
            args.input_layout,
        )
        collected.append(ret)

    for layout, d in itertools.product(EXPANDED_LAYOUTS, (128, 256)):
        with pytest.MonkeyPatch.context() as mp:
            test_flash_attn_varlen_func_expanded_inputs(layout, d, mp)

    # Run seq_padding benchmark
    padding_collected = []
    for (
        dtype,
        (dim_qk, dim_v),
        gqa_ratio,
        deterministic,
        padding_scenario,
        local,
    ) in itertools.product(
        args.dtype,
        args.d_qk_v,
        args.gqa_ratio,
        args.deterministic,
        ["mixed", "q_only", "k_only", "no_padding"],
        args.local,
    ):
        # Its fixed head count cannot be grouped by every ratio -gr takes (6 does not divide 8).
        if SEQ_PADDING_NHEADS % gqa_ratio:
            continue
        ret = varlen_flash_attn_seq_padding_benchmark(
            args.batch_size,
            gqa_ratio,
            deterministic,
            padding_scenario,
            dtypes.d_dtypes[dtype],
            dim_qk,
            dim_v,
            seqlen_q,
            seqlen_k,
            local,
        )
        padding_collected.append(ret)

    df = pd.DataFrame(collected)
    aiter.logger.info(f"mha_varlen summary:\n{df}")

    df_padding = pd.DataFrame(padding_collected)
    aiter.logger.info(f"mha_varlen_seq_padding summary:\n{df_padding}")

    # The gfx950 hd256 BF16 THD rows, which the sweep above never reaches (CI runs this file
    # as a script, so the pytest cases need this call to run there).
    if (256, 256) in args.d_qk_v and "bf16" in args.dtype and _THD_HD256_ENABLED:
        for gqa_ratio, causal, kv_splits in _THD_HD256_CASES:
            test_flash_attn_varlen_func_thd_hd256(gqa_ratio, causal, kv_splits)

    for dtype, heads, causal, return_lse, seqlens_q in itertools.product(
        args.dtype,
        PAGED_KV_HEAD_CONFIGS,
        args.causal,
        [False, True],
        [[1, 5, 16], [1, 1, 1]],
    ):
        test_flash_attn_varlen_func_paged_kv(
            dtypes.d_dtypes[dtype], *heads, causal, return_lse, seqlens_q
        )

    for dtype, shape in itertools.product(args.dtype, PAGED_KV_SPLIT_SHAPES):
        test_flash_attn_varlen_func_paged_kv_num_splits(dtypes.d_dtypes[dtype], *shape)

    if get_gfx_runtime() == "gfx950":
        test_flash_attn_varlen_func_flydsl_gate()
        test_flash_attn_varlen_func_flydsl_dispatch_order()
        flydsl_rows = [
            flash_attn_varlen_func_flydsl_benchmark(*case)
            for case in _flydsl_varlen_cases(args.batch_size, args.dtype)
        ]
        aiter.logger.info(
            "FlyDSL vs CK varlen (markdown):\n%s",
            pd.DataFrame(flydsl_rows).to_markdown(index=False),
        )
    else:
        aiter.logger.warning(
            "%s: the FlyDSL varlen path is gfx950-only; skipping its checks",
            get_gfx_runtime(),
        )


# ---------------------------------------------------------------------------
# Sink backward tests (mha_varlen_bwd with sink / d_sink)
#
# `sink` is a learnable per-head softmax offset -- one scalar per Q head, shared
# by every sequence in the batch -- so it has shape [H], matching its gradient
# d_sink, which the kernel accumulates into a single cell per head across all
# batches. See the comment block above the sink tests in test_mha.py for the
# derivation of the reference formula.
# ---------------------------------------------------------------------------


def _vsink_run_fwd(q, k, v, softmax_scale, causal, sink=None):
    """
    Run mha_fwd and return (out, lse).

    When `sink` is given it is forwarded as `sink_ptr`, so the returned LSE is
    log(exp(lse_without_sink) + exp(sink)) and `out` is normalised by that same
    denominator -- the state the backward reference assumes. Passing a sink-free
    LSE instead would make P_sink = exp(sink - lse) exceed 1, which no softmax
    can produce.
    """
    out, lse, _, _ = aiter.mha_fwd(
        q,
        k,
        v,
        dropout_p=0.0,
        softmax_scale=softmax_scale,
        is_causal=causal,
        window_size_left=-1,
        window_size_right=0 if causal else -1,
        sink_size=0,
        return_softmax_lse=True,
        return_dropout_randval=False,
        sink_ptr=sink,
    )
    return out, lse


def _vsink_reference_d_sink_varlen(dout, out, lse_group, sink, seqlens_q):
    """
    Reference d_sink for varlen mode.

    dout       : [total_q, H, Dv]
    out        : [total_q, H, Dv]
    lse_group  : [H, total_q]   - group-mode LSE (flattened across batches)
    sink       : [H]            - shared by every sequence in the batch
    seqlens_q  : list of per-batch sequence lengths
    returns d_sink : [H]
    """
    nhead = sink.shape[0]
    d_sink = torch.zeros(nhead, device=sink.device, dtype=torch.float32)

    offset = 0
    for sq in seqlens_q:
        dout_b = dout[offset : offset + sq].float()
        out_b = out[offset : offset + sq].float()
        lse_b = lse_group[:, offset : offset + sq]

        D_qh = (dout_b * out_b).sum(dim=-1)
        D_hq = D_qh.permute(1, 0)
        p_sink = torch.exp(sink.float().unsqueeze(-1) - lse_b)
        d_sink += (-p_sink * D_hq).sum(dim=-1)
        offset += sq

    return d_sink


_VSINK_DTYPES = [dtypes.fp16, dtypes.bf16]
_VSINK_RANGE = (-1.0, 1.0)


@pytest.mark.parametrize("dtype", _VSINK_DTYPES)
def test_mha_varlen_bwd_sink_dsink(dtype):
    """Numerical correctness test: mha_varlen_bwd with sink/d_sink (equal-length sequences)."""
    device = torch.device("cuda")
    batch, seqlen, nhead, hdim = 2, 64, 4, 64
    hdim_v = hdim
    softmax_scale = hdim**-0.5
    seqlens_q = [seqlen] * batch

    cu_seqlens_q = torch.tensor(
        [0, seqlen, seqlen * 2], device=device, dtype=torch.int32
    )
    cu_seqlens_k = cu_seqlens_q.clone()
    total_q = seqlen * batch
    total_k = seqlen * batch

    q = torch.randn(total_q, nhead, hdim, device=device, dtype=dtype)
    k = torch.randn(total_k, nhead, hdim, device=device, dtype=dtype)
    v = torch.randn(total_k, nhead, hdim_v, device=device, dtype=dtype)
    dout = torch.randn(total_q, nhead, hdim_v, device=device, dtype=dtype)

    sink = torch.empty(nhead, device=device, dtype=torch.float32).uniform_(
        *_VSINK_RANGE
    )

    q_b = q.view(batch, seqlen, nhead, hdim)
    k_b = k.view(batch, seqlen, nhead, hdim)
    v_b = v.view(batch, seqlen, nhead, hdim_v)
    out_b, lse_b = _vsink_run_fwd(q_b, k_b, v_b, softmax_scale, causal=False, sink=sink)

    out = out_b.view(total_q, nhead, hdim_v)
    lse = lse_b.permute(1, 0, 2).reshape(nhead, total_q).contiguous()

    d_sink = torch.zeros(nhead, device=device, dtype=torch.float32)

    dq, dk, dv, _ = aiter.mha_varlen_bwd(
        dout,
        q,
        k,
        v,
        out,
        lse,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=seqlen,
        max_seqlen_k=seqlen,
        dropout_p=0.0,
        softmax_scale=softmax_scale,
        zero_tensors=False,
        is_causal=False,
        window_size_left=-1,
        window_size_right=-1,
        deterministic=False,
        sink=sink,
        d_sink=d_sink,
    )

    assert torch.isfinite(d_sink).all(), f"d_sink contains non-finite values: {d_sink}"
    assert d_sink.abs().max() > 0, "mha_varlen_bwd did not update d_sink"
    assert dq.shape == q.shape
    assert dk.shape == k.shape
    assert dv.shape == v.shape

    d_sink_ref = _vsink_reference_d_sink_varlen(dout, out, lse, sink, seqlens_q)
    # See the matching assert in test_mha.py: with a physically reachable LSE
    # the two sides differ only by fp32 accumulation order (~1e-6 relative),
    # so the old rtol=0.02/atol=0.5 is no longer meaningful.
    torch.testing.assert_close(
        d_sink,
        d_sink_ref,
        rtol=1e-3,
        atol=1e-3,
        msg="varlen d_sink mismatch vs reference",
    )


@pytest.mark.parametrize("dtype", _VSINK_DTYPES)
def test_mha_varlen_bwd_sink_variable_lengths(dtype):
    """Varlen sink test with variable-length sequences per batch entry."""
    device = torch.device("cuda")
    nhead, hdim = 4, 64
    hdim_v = hdim
    softmax_scale = hdim**-0.5

    seqlens_q = [48, 80]
    seqlens_k = [48, 80]
    max_seqlen_q = max(seqlens_q)
    max_seqlen_k = max(seqlens_k)
    total_q = sum(seqlens_q)
    total_k = sum(seqlens_k)

    cu_sq = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(seqlens_q), 0).tolist()),
        device=device,
        dtype=torch.int32,
    )
    cu_sk = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(seqlens_k), 0).tolist()),
        device=device,
        dtype=torch.int32,
    )

    q = torch.randn(total_q, nhead, hdim, device=device, dtype=dtype)
    k = torch.randn(total_k, nhead, hdim, device=device, dtype=dtype)
    v = torch.randn(total_k, nhead, hdim_v, device=device, dtype=dtype)
    dout = torch.randn(total_q, nhead, hdim_v, device=device, dtype=dtype)

    sink = torch.empty(nhead, device=device, dtype=torch.float32).uniform_(
        *_VSINK_RANGE
    )

    out_parts, lse_parts = [], []
    offset_q, offset_k = 0, 0
    for sq, sk in zip(seqlens_q, seqlens_k):
        q_b = q[offset_q : offset_q + sq].unsqueeze(0)
        k_b = k[offset_k : offset_k + sk].unsqueeze(0)
        v_b = v[offset_k : offset_k + sk].unsqueeze(0)
        out_b, lse_b = _vsink_run_fwd(
            q_b, k_b, v_b, softmax_scale, causal=False, sink=sink
        )
        out_parts.append(out_b.squeeze(0))
        lse_parts.append(lse_b.squeeze(0).permute(1, 0))
        offset_q += sq
        offset_k += sk

    out = torch.cat(out_parts, dim=0)
    lse = torch.cat(lse_parts, dim=0).permute(1, 0).contiguous()

    d_sink = torch.zeros(nhead, device=device, dtype=torch.float32)

    _dq, _dk, _dv, _ = aiter.mha_varlen_bwd(
        dout,
        q,
        k,
        v,
        out,
        lse,
        cu_seqlens_q=cu_sq,
        cu_seqlens_k=cu_sk,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        dropout_p=0.0,
        softmax_scale=softmax_scale,
        zero_tensors=False,
        is_causal=False,
        window_size_left=-1,
        window_size_right=-1,
        deterministic=False,
        sink=sink,
        d_sink=d_sink,
    )

    assert torch.isfinite(d_sink).all(), f"d_sink has non-finite values: {d_sink}"
    assert d_sink.abs().max() > 0, "mha_varlen_bwd did not update d_sink"

    d_sink_ref = _vsink_reference_d_sink_varlen(dout, out, lse, sink, seqlens_q)
    torch.testing.assert_close(
        d_sink,
        d_sink_ref,
        rtol=1e-3,
        atol=1e-3,
        msg="varlen variable-length d_sink mismatch",
    )


# OPUS gfx950 group/varlen D_QK=192 / D_V=128 via the direct wrapper (packed THD).
# Q and KV take independent cu_seqlens, so entries whose length lists differ are packed
# cross-attention. kv_pad > 0 aligns each group's K/V rows up to that multiple, making
# seqstart_k (real lengths) and seqstart_k_pad (physical offsets) diverge; the gaps are
# NaN-filled so a read past a group's real seqlen_kv surfaces as NaN.
# A kv seqlen of 0 is a group with no keys: out == 0 / lse == -inf exactly.
#   (q seqlens, kv seqlens, nheads, nheads_k, kv_pad)
_OPUS_D192_GROUP_CASES = [
    ([64, 200, 500], [64, 200, 500], 8, 2, 0),  # varlen self-attn, GQA
    ([128, 1000], [128, 1000], 16, 16, 0),  # varlen self-attn, MHA
    ([1023, 65], [1023, 65], 16, 4, 0),  # odd / partial, GQA
    ([777], [777], 8, 2, 0),  # single group, GQA
    ([64] * 17, [64] * 17, 8, 8, 0),  # many groups, MHA
    ([128, 512], [512, 128], 8, 2, 0),  # cross, one group each way, GQA
    ([300, 77, 1024], [700, 200, 300], 4, 4, 0),  # cross, mixed + partial, MHA
    ([1024, 8], [1, 8], 2, 1, 0),  # 1024 queries vs a single key, MQA
    ([1, 1, 1], [256, 512, 64], 16, 4, 0),  # decode-shaped groups, GQA
    ([1024, 1024], [640, 1024], 64, 8, 0),  # 4*64*2 = 512 -> head/tail merge, GQA
    ([200, 64, 700], [200, 64, 700], 8, 2, 256),  # KV padded to 256, GQA
    ([1, 300], [1024, 333], 16, 4, 64),  # KV padded + cross, GQA
    ([256, 256], [0, 256], 8, 2, 0),  # no keys in the first group, GQA
    ([128, 96, 300], [256, 0, 128], 8, 8, 0),  # no keys in a middle group, MHA
    ([600, 100], [0, 33], 4, 1, 0),  # empty group spanning 3 Q blocks, MQA
    ([100, 100], [0, 300], 8, 2, 64),  # empty group + KV padding, GQA
]


def _run_opus_group_case(
    seqlens_q,
    seqlens_kv,
    nheads,
    nheads_k,
    kv_pad,
    causal,
    d_qk,
    d_v,
    window_size_left=-1,
    q_pad=0,
    sink=None,
):
    """Shared body: OPUS group/varlen forward with LSE, per group vs attention_ref.

    `window_size_left` >= 0 adds the left-bounded causal window (D=128 only); -1 keeps
    the unbounded mask. The window is per sequence, so each group's reference gets it
    independently.

    `q_pad` rounds each group's Q rows up to a multiple of it and passes the physical
    offsets as seqstart_q_pad, the mirror of `kv_pad`. The two exercise different
    offsets: KV padding only moves where K/V are READ, while Q padding also moves where
    O and LSE are WRITTEN (q_batch_base / o_batch_base / lse_batch_base all derive from
    seqstart_q_pad), so a kernel that confused the real and physical Q starts would place
    every group's output rows wrong and only this covers it.

    `sink` (fp32 [nheads]) adds a per-head attention sink. It joins every group's
    softmax denominator, so the LSE reference is logaddexp(no-sink LSE, sink), and a
    group with no keys gets O = 0 and LSE = sink.
    """
    assert len(seqlens_q) == len(seqlens_kv)

    torch.manual_seed(0)
    window_size = (window_size_left, 0) if window_size_left >= 0 else (-1, -1)
    tag = (
        f"opus-d{d_qk}-group"
        + (f"-win{window_size_left}" if window_size_left >= 0 else "")
        + ("-sink" if sink is not None else "")
    )

    def _cumsum(lengths):
        return torch.tensor(
            [0] + list(torch.tensor(lengths).cumsum(0).tolist()),
            dtype=torch.int32,
            device="cuda",
        )

    phys_kv = [
        ((s + kv_pad - 1) // kv_pad) * kv_pad if kv_pad else s for s in seqlens_kv
    ]
    phys_q = [((s + q_pad - 1) // q_pad) * q_pad if q_pad else s for s in seqlens_q]
    total_q = sum(phys_q)
    cu_q = _cumsum(seqlens_q)
    cu_q_pad = _cumsum(phys_q)
    cu_k = _cumsum(seqlens_kv)
    cu_k_pad = _cumsum(phys_kv)

    q = torch.randn(total_q, nheads, d_qk, device="cuda", dtype=dtypes.bf16)
    k = torch.randn(sum(phys_kv), nheads_k, d_qk, device="cuda", dtype=dtypes.bf16)
    v = torch.randn(sum(phys_kv), nheads_k, d_v, device="cuda", dtype=dtypes.bf16)
    if kv_pad:
        for g, (real, phys) in enumerate(zip(seqlens_kv, phys_kv)):
            gap = slice(int(cu_k_pad[g]) + real, int(cu_k_pad[g]) + phys)
            k[gap] = float("nan")
            v[gap] = float("nan")
    if q_pad:
        for g, (real, phys) in enumerate(zip(seqlens_q, phys_q)):
            q[slice(int(cu_q_pad[g]) + real, int(cu_q_pad[g]) + phys)] = float("nan")

    with torch.no_grad():
        out, lse = fmha_fwd_bf16_opus_varlen_fwd(
            q,
            k,
            v,
            softmax_scale=d_qk**-0.5,
            causal=causal,
            seqstart_q=cu_q,
            seqstart_k=cu_k,
            seqstart_q_pad=cu_q_pad if q_pad else None,
            seqstart_k_pad=cu_k_pad if kv_pad else None,
            max_seqlen_q=max(seqlens_q),
            max_seqlen_k=max(seqlens_kv),
            return_lse=True,
            window_size_left=window_size_left,
            sink=sink,
        )

    assert tuple(lse.shape) == (nheads, total_q), f"lse shape {tuple(lse.shape)}"
    # Only the real rows: under Q padding the gap rows of out/lse are never written, so
    # they still hold whatever torch.empty left there and a blanket check would be noise.
    for g in range(len(seqlens_q)):
        rows = slice(int(cu_q_pad[g]), int(cu_q_pad[g]) + seqlens_q[g])
        assert not torch.isnan(out[rows]).any(), "read into a padding gap"
        assert not torch.isnan(lse[:, rows]).any(), "read into a padding gap"

    max_diff = 0.0
    for g in range(len(seqlens_q)):
        ql = int(cu_q_pad[g])  # physical start, real length -- as for K/V below
        qh = ql + seqlens_q[g]
        kl = int(cu_k_pad[g])  # physical start, real length
        kh = kl + seqlens_kv[g]
        if seqlens_q[g] == 0:
            # No query rows, so the group owns no output and there is nothing to
            # compare. What matters is that it consumed no Q blocks and left the
            # neighbouring groups' rows alone, which the other groups' checks cover.
            continue
        if seqlens_kv[g] == 0:
            # Assert the contract exactly rather than through attention_ref, whose
            # degenerate-shape behaviour is its own question.
            assert torch.equal(
                out[ql:qh], torch.zeros_like(out[ql:qh])
            ), f"group {g} has no keys, out must be exactly 0"
            if sink is None:
                assert torch.isneginf(
                    lse[:, ql:qh]
                ).all(), f"group {g} has no keys, lse must be -inf"
            else:
                opus_check_lse(
                    f"{tag} g{g} (no keys -> lse = sink)",
                    lse[:, ql:qh],
                    sink[:, None].expand(-1, qh - ql),
                )
            continue
        qg = q[ql:qh].unsqueeze(0)
        kg = k[kl:kh].unsqueeze(0)
        vg = v[kl:kh].unsqueeze(0)
        out_ref, _, _ = attention_ref(
            qg, kg, vg, causal=causal, window_size=window_size, sink=sink
        )
        out_pt, _, _ = attention_ref(
            qg,
            kg,
            vg,
            causal=causal,
            window_size=window_size,
            sink=sink,
            upcast=False,
            reorder_ops=True,
        )
        tol = max(2 * (out_pt - out_ref).abs().max().item(), 0.01)
        diff = (out[ql:qh].unsqueeze(0) - out_ref).abs().max().item()
        max_diff = max(max_diff, diff)
        assert diff <= tol, f"group {g} diff {diff} > tol {tol}"
        lse_ref = opus_ref_lse(qg, kg, causal, window_size_left=window_size_left)[0]
        if sink is not None:
            lse_ref = torch.logaddexp(lse_ref, sink[:, None])
        opus_check_lse(f"{tag} g{g}", lse[:, ql:qh], lse_ref)
    print(f"[{tag}] max diff across groups: {max_diff}")


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "seqlens_q,seqlens_kv,nheads,nheads_k,kv_pad",
    _OPUS_D192_GROUP_CASES,
    ids=[
        f"g{len(a)}_h{h}_hkv{hk}_pad{p}" + ("_emptykv" if 0 in b else "")
        for (a, b, h, hk, p) in _OPUS_D192_GROUP_CASES
    ],
)
def test_fmha_fwd_bf16_opus_d192_v128_group(
    seqlens_q, seqlens_kv, nheads, nheads_k, kv_pad, causal
):
    """OPUS D=192 group/varlen forward with LSE, per group against attention_ref."""
    if get_gfx() != "gfx950":
        pytest.skip("opus D=192 kernel requires gfx950")
    _run_opus_group_case(
        seqlens_q, seqlens_kv, nheads, nheads_k, kv_pad, causal, 192, 128
    )


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "seqlens_q,seqlens_kv,nheads,nheads_k,kv_pad",
    _OPUS_D192_GROUP_CASES,
    ids=[
        f"g{len(a)}_h{h}_hkv{hk}_pad{p}" + ("_emptykv" if 0 in b else "")
        for (a, b, h, hk, p) in _OPUS_D192_GROUP_CASES
    ],
)
def test_fmha_fwd_bf16_opus_d128_group(
    seqlens_q, seqlens_kv, nheads, nheads_k, kv_pad, causal, monkeypatch
):
    """OPUS D=128 group/varlen forward with LSE, per group against attention_ref.

    The same shape matrix as the D=192 test: the two kernels share the group-mode
    contract (packed THD, KV padding, cross-attention, empty groups), so the cases
    that pin it down are the same. Env-gated like the dense D=128 path.
    """
    if get_gfx() != "gfx950":
        pytest.skip("opus D=128 kernel requires gfx950")
    monkeypatch.setenv("AITER_ENABLE_FMHA_OPUS", "1")
    _run_opus_group_case(
        seqlens_q, seqlens_kv, nheads, nheads_k, kv_pad, causal, 128, 128
    )


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "seqlens_q,seqlens_kv,nheads,nheads_k,kv_pad",
    _OPUS_D192_GROUP_CASES,
    ids=[
        f"g{len(a)}_h{h}_hkv{hk}_pad{p}" + ("_emptykv" if 0 in b else "")
        for (a, b, h, hk, p) in _OPUS_D192_GROUP_CASES
    ],
)
def test_fmha_fwd_bf16_opus_d64_group(
    seqlens_q, seqlens_kv, nheads, nheads_k, kv_pad, causal, monkeypatch
):
    """OPUS D=64 group/varlen forward with LSE, per group against attention_ref.

    The symmetric kernel one head dim down, on the same group-mode contract matrix
    as D=128. Env-gated like the dense D=64 path.
    """
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus D=64 kernel requires gfx950")
    monkeypatch.setenv("AITER_ENABLE_FMHA_OPUS", "1")
    _run_opus_group_case(
        seqlens_q, seqlens_kv, nheads, nheads_k, kv_pad, causal, 64, 64
    )


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "seqlens_q,seqlens_kv,nheads,nheads_k,kv_pad",
    _OPUS_D192_GROUP_CASES,
    ids=[
        f"g{len(a)}_h{h}_hkv{hk}_pad{p}" + ("_emptykv" if 0 in b else "")
        for (a, b, h, hk, p) in _OPUS_D192_GROUP_CASES
    ],
)
def test_fmha_fwd_bf16_opus_group_sink(
    seqlens_q, seqlens_kv, nheads, nheads_k, kv_pad, causal, d, monkeypatch
):
    """OPUS symmetric group/varlen forward with a per-head attention sink.

    Same contract matrix as the no-sink group tests: the sink must reach every group,
    including the empty-KV ones, which end at O = 0 and LSE = sink. The logits are
    swept over the heads so both "sink dominates" and "keys dominate" rows occur.
    """
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus symmetric kernel requires gfx950")
    monkeypatch.setenv("AITER_ENABLE_FMHA_OPUS", "1")
    sink = torch.linspace(-4.0, 12.0, nheads, device="cuda", dtype=torch.float32)
    _run_opus_group_case(
        seqlens_q, seqlens_kv, nheads, nheads_k, kv_pad, causal, d, d, sink=sink
    )


# Longer group-mode shapes for D=128, both mask modes. _OPUS_D192_GROUP_CASES pins the
# structural edges (empty groups, KV padding, cross-attention, partial tails) with short
# sequences; these add long sequences, large batches and mixed lengths.
#   (q seqlens, kv seqlens, nheads, nheads_k, kv_pad)
_OPUS_D128_GROUP_LONG_CASES = [
    ([8400] * 4, [8400] * 4, 4, 4, 0),  # long, uniform
    ([7500, 9400, 8100, 8900], [7500, 9400, 8100, 8900], 4, 4, 0),  # long, jagged
    ([8400] * 16, [8400] * 16, 4, 4, 0),  # long, larger batch
    ([16354], [16354], 4, 4, 0),  # one long sequence
    ([512] * 7 + [16354], [512] * 7 + [16354], 4, 4, 0),  # one long among short
    ([2048] * 32, [2048] * 32, 8, 2, 0),  # mid lengths, large batch, GQA
    ([64] * 64, [64] * 64, 8, 2, 0),  # many tiny groups
    ([1] * 64, [4096] * 64, 16, 4, 0),  # decode: one query row against a long context
    ([4096] * 8, [512] * 8, 32, 8, 0),  # cross q>k, GQA 4:1
    ([512] * 8, [4096] * 8, 16, 1, 0),  # cross q<k, MQA
    (
        [3000, 50, 12000, 700],
        [3000, 50, 12000, 700],
        8,
        8,
        0,
    ),  # orders of magnitude apart
    ([9000, 9000], [9000, 9000], 4, 4, 1024),  # long + KV padding
]


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "seqlens_q,seqlens_kv,nheads,nheads_k,kv_pad",
    _OPUS_D128_GROUP_LONG_CASES,
    ids=[
        f"g{len(a)}_max{max(a)}_h{h}_hkv{hk}_pad{p}"
        for (a, b, h, hk, p) in _OPUS_D128_GROUP_LONG_CASES
    ],
)
def test_fmha_fwd_bf16_opus_d128_group_long(
    seqlens_q, seqlens_kv, nheads, nheads_k, kv_pad, causal, monkeypatch
):
    """OPUS D=128 group/varlen with long sequences and large batches.

    Separate from test_fmha_fwd_bf16_opus_d128_group, whose shapes are shared with the
    D=192 test and span only a few Q blocks, so the flat grid, the group lookup and the
    KV traversal are exercised there only at their smallest.
    """
    if get_gfx() != "gfx950":
        pytest.skip("opus D=128 kernel requires gfx950")
    monkeypatch.setenv("AITER_ENABLE_FMHA_OPUS", "1")
    _run_opus_group_case(
        seqlens_q, seqlens_kv, nheads, nheads_k, kv_pad, causal, 128, 128
    )


# Group mode crossed with the left-bounded causal window: the window is per sequence,
# so a group shorter than the window must still mask on the diagonal and a group longer
# than it must drop its early keys. Windows are only causal, hence no causal=False.
#   (q seqlens, kv seqlens, nheads, nheads_k, kv_pad, window_size_left)
_OPUS_D128_GROUP_SWA_CASES = [
    # Window width against a fixed profile: the boundaries LOCAL's bound moves across.
    ([64, 200, 500], [64, 200, 500], 8, 2, 0, 0),  # diagonal key only
    ([64, 200, 500], [64, 200, 500], 8, 2, 0, 1),  # two keys per row
    ([64, 200, 500], [64, 200, 500], 8, 2, 0, 63),  # inside one KV tile
    ([64, 200, 500], [64, 200, 500], 8, 2, 0, 64),  # exactly one KV tile
    ([64, 200, 500], [64, 200, 500], 8, 2, 0, 128),  # wider than the first group
    ([64, 200, 500], [64, 200, 500], 8, 2, 0, 255),  # one row short of a Q block
    ([64, 200, 500], [64, 200, 500], 8, 2, 0, 256),  # exactly a Q block
    ([64, 200, 500], [64, 200, 500], 8, 2, 0, 4096),  # wider than every group
    # Wide windows against groups long enough for them to actually bind -- against the
    # 64/200/500 profile above every one of them would be wider than the whole group and
    # collapse to plain causal.
    ([2000, 3000], [2000, 3000], 8, 2, 0, 1536),
    ([2000, 3000], [2000, 3000], 8, 2, 0, 1537),  # odd window: its bound falls mid-tile
    ([2000, 3000], [2000, 3000], 8, 2, 0, 2048),
    ([2000, 3000], [2000, 3000], 4, 4, 0, 1024),  # MHA
    # Partial tails and odd lengths, where the window and the tail mask interact.
    ([1023, 65], [1023, 65], 16, 4, 0, 100),  # odd lengths, partial tiles
    ([1, 255, 257, 511], [1, 255, 257, 511], 8, 8, 0, 128),  # Q-block boundaries
    ([513, 1025], [513, 1025], 4, 4, 0, 257),  # window straddles a block
    # Structural shapes: these never reach LOCAL in the non-window group cases.
    ([256, 256], [0, 256], 8, 2, 0, 64),  # empty group + window
    ([256, 0, 256], [256, 256, 256], 8, 2, 0, 64),  # empty query group + window
    ([200, 64, 700], [200, 64, 700], 8, 2, 256, 128),  # KV padded + window
    ([100, 100], [0, 300], 8, 2, 64, 32),  # empty kv + KV padding + window
    ([777], [777], 8, 2, 0, 128),  # single group
    ([64] * 17, [64] * 17, 8, 8, 0, 32),  # many groups, all below the window
    # Cross attention: the bottom-right alignment shifts where the window sits.
    ([300, 77, 1024], [700, 200, 300], 4, 4, 0, 64),  # cross, mixed
    ([128, 512], [512, 128], 8, 2, 0, 96),  # cross, one each way
    ([1024, 8], [1, 8], 2, 1, 0, 16),  # 1024 queries vs a single key, MQA
    ([1, 1, 1], [256, 512, 64], 16, 4, 0, 32),  # decode-shaped groups
    # GQA / MQA / MHA fan-out under a window.
    ([512, 1000], [512, 1000], 32, 8, 0, 128),  # GQA 4:1
    ([512, 1000], [512, 1000], 16, 1, 0, 128),  # MQA
    ([512, 1000], [512, 1000], 8, 8, 0, 128),  # MHA
    # Long sequences, alone and beside short ones.
    ([16354], [16354], 4, 4, 0, 256),  # one long sequence
    ([512] * 7 + [16354], [512] * 7 + [16354], 4, 4, 0, 256),  # one long + short
    ([8400] * 4, [8400] * 4, 4, 4, 0, 256),  # long, uniform
]


@pytest.mark.parametrize(
    "seqlens_q,seqlens_kv,nheads,nheads_k,kv_pad,window_size_left",
    _OPUS_D128_GROUP_SWA_CASES,
    ids=[
        f"g{len(a)}_h{h}_hkv{hk}_pad{p}_win{w}"
        for (a, b, h, hk, p, w) in _OPUS_D128_GROUP_SWA_CASES
    ],
)
def test_fmha_fwd_bf16_opus_d128_group_swa(
    seqlens_q, seqlens_kv, nheads, nheads_k, kv_pad, window_size_left, monkeypatch
):
    """OPUS D=128 group/varlen with a sliding window.

    Distinct from test_fmha_fwd_bf16_opus_d128_group because GROUP_MODE and LOCAL are
    separate kernel instances: the group cases never select LOCAL, and the dense SWA
    cases in test_mha.py never select GROUP_MODE. This is the only test that covers
    both at once, where the per-sequence base and the window bound interact.
    """
    if get_gfx() != "gfx950":
        pytest.skip("opus D=128 kernel requires gfx950")
    monkeypatch.setenv("AITER_ENABLE_FMHA_OPUS", "1")
    _run_opus_group_case(
        seqlens_q,
        seqlens_kv,
        nheads,
        nheads_k,
        kv_pad,
        causal=True,
        d_qk=128,
        d_v=128,
        window_size_left=window_size_left,
    )


# Q-side padding: each group's Q rows rounded up, physical offsets in seqstart_q_pad.
# The KV-padded cases above only move where K/V are read; this is the only coverage of
# the offsets that move where O and LSE are WRITTEN.
#   (q seqlens, kv seqlens, nheads, nheads_k, q_pad, window_size_left)
_OPUS_D128_GROUP_QPAD_CASES = [
    ([100, 300], [100, 300], 8, 2, 128, -1),  # pad < one Q block
    ([100, 300], [100, 300], 8, 2, 128, 64),  # same, windowed
    ([257, 513], [257, 513], 4, 4, 256, -1),  # pad == the Q block, partial tails
    ([257, 513], [257, 513], 4, 4, 256, 128),  # same, windowed
    ([1, 1000], [1, 1000], 16, 4, 512, -1),  # pad >> one group's real rows
    ([700, 64, 900], [700, 64, 900], 8, 8, 256, 256),  # three groups, windowed
    ([512, 0, 512], [512, 512, 512], 8, 2, 256, -1),  # empty query group + padding
    ([300, 77], [900, 200], 4, 4, 128, -1),  # cross-attention + padding
]


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "seqlens_q,seqlens_kv,nheads,nheads_k,q_pad,window_size_left",
    _OPUS_D128_GROUP_QPAD_CASES,
    ids=[
        f"g{len(a)}_qpad{p}_h{h}_hkv{hk}_win{w}"
        for (a, b, h, hk, p, w) in _OPUS_D128_GROUP_QPAD_CASES
    ],
)
def test_fmha_fwd_bf16_opus_d128_group_qpad(
    seqlens_q,
    seqlens_kv,
    nheads,
    nheads_k,
    q_pad,
    window_size_left,
    causal,
    monkeypatch,
):
    """OPUS D=128 group/varlen with Q-side padding (seqstart_q_pad).

    The kernel derives q_batch_base, o_batch_base and lse_batch_base from seqstart_q_pad
    but every length and mask bound from seqstart_q. Nothing else covers that split: a
    kernel that used the real starts for the bases would write every group's rows at the
    wrong offset, and with no padding the two arrays are equal so the bug would hide.
    """
    if get_gfx() != "gfx950":
        pytest.skip("opus D=128 kernel requires gfx950")
    if window_size_left >= 0 and not causal:
        pytest.skip("a window needs causal")
    monkeypatch.setenv("AITER_ENABLE_FMHA_OPUS", "1")
    _run_opus_group_case(
        seqlens_q,
        seqlens_kv,
        nheads,
        nheads_k,
        kv_pad=0,
        causal=causal,
        d_qk=128,
        d_v=128,
        window_size_left=window_size_left,
        q_pad=q_pad,
    )


# Paged KV (D=128): group shapes with the KV moved into a page pool.
#   (q seqlens, kv seqlens, nheads, nheads_k)
_OPUS_D128_PAGED_CASES = [
    ([1], [1], 4, 4),  # one key, a partial page
    ([300, 77], [900, 200], 8, 2),  # cross-attention, GQA, partial last pages
    ([256, 256], [0, 256], 8, 2),  # no keys in the first group
    ([128, 96, 300], [256, 0, 128], 8, 8),  # no keys in a middle group
    ([824], [66999], 32, 8),  # long cached prefix, few Q blocks: the split-KV case
    ([824, 37, 300], [66999, 5000, 300], 32, 8),  # long, short and self-attention mixed
    ([1] * 64, [4096] * 64, 16, 4),  # decode: one row against a long context
    ([2048] * 8, [2048] * 8, 8, 2),  # self-attention, multi-block
]


def _opus_cumsum(lengths):
    return torch.tensor(
        [0] + list(torch.tensor(lengths).cumsum(0).tolist()),
        dtype=torch.int32,
        device="cuda",
    )


def _opus_paged_pool(k, v, seqlens_kv):
    """Copy packed K/V into a shuffled page pool laid out like vLLM's ([blocks, H_KV, 128,
    2 * 128], K and V as strided views), with NaN in every row no group owns. Unused
    block_table entries point at a spare all-NaN page, so a read past a group's last key,
    past its last page or into a foreign page shows up.

    Returns (k_cache, v_cache, block_table).
    """
    page, d, nheads_k = 128, k.size(-1), k.size(1)
    npages = [(s + page - 1) // page for s in seqlens_kv]
    num_blocks = sum(npages) + 3
    pool = torch.full(
        (num_blocks, nheads_k, page, 2 * d),
        float("nan"),
        device="cuda",
        dtype=dtypes.bf16,
    )
    k_cache, v_cache = pool.transpose(1, 2).split(d, dim=-1)
    ids = torch.randperm(num_blocks).tolist()  # host-side: no device sync per page
    spare = ids[sum(npages)]  # never written
    table = [[spare] * max(max(npages), 1) for _ in seqlens_kv]
    used = k0 = 0
    for g, (s, n) in enumerate(zip(seqlens_kv, npages)):
        for j in range(n):
            rows = min(page, s - j * page)
            blk = table[g][j] = ids[used + j]
            k_cache[blk, :rows] = k[k0 + j * page : k0 + j * page + rows]
            v_cache[blk, :rows] = v[k0 + j * page : k0 + j * page + rows]
        used += n
        k0 += s
    block_table = torch.tensor(table, device="cuda", dtype=torch.int32)
    return k_cache, v_cache, block_table


def _run_opus_paged_case(seqlens_q, seqlens_kv, nheads, nheads_k, causal, num_splits):
    """OPUS D=128 paged forward with LSE, over the _opus_paged_pool layout.

    num_splits == 1 must match the contiguous group kernel exactly; split runs are
    checked against attention_ref and the contiguous kernel's LSE.
    """
    torch.manual_seed(0)
    d = 128
    cu_q, cu_k = _opus_cumsum(seqlens_q), _opus_cumsum(seqlens_kv)
    q = torch.randn(sum(seqlens_q), nheads, d, device="cuda", dtype=dtypes.bf16)
    k = torch.randn(sum(seqlens_kv), nheads_k, d, device="cuda", dtype=dtypes.bf16)
    v = torch.randn(sum(seqlens_kv), nheads_k, d, device="cuda", dtype=dtypes.bf16)
    k_cache, v_cache, block_table = _opus_paged_pool(k, v, seqlens_kv)

    args = {
        "softmax_scale": d**-0.5,
        "causal": causal,
        "seqstart_q": cu_q,
        "seqstart_k": cu_k,
        "max_seqlen_q": max(seqlens_q),
        "max_seqlen_k": max(max(seqlens_kv), 1),
        "return_lse": True,
    }
    with torch.no_grad():
        out, lse = fmha_fwd_bf16_opus_paged_fwd(
            q, k_cache, v_cache, block_table=block_table, num_splits=num_splits, **args
        )
        out_c, lse_c = fmha_fwd_bf16_opus_varlen_fwd(q, k, v, **args)

    assert not torch.isnan(out).any() and not torch.isnan(lse).any(), "read a NaN row"
    if num_splits == 1:
        assert torch.equal(out, out_c), "paged differs from contiguous"
        assert torch.equal(lse, lse_c), "paged lse differs from contiguous"
        return
    for g in range(len(seqlens_q)):
        ql, qh = int(cu_q[g]), int(cu_q[g + 1])
        kl, kh = int(cu_k[g]), int(cu_k[g + 1])
        if ql == qh:
            continue
        if kl == kh:
            assert torch.equal(
                out[ql:qh], torch.zeros_like(out[ql:qh])
            ), f"group {g}: no keys, out must be 0"
            assert torch.isneginf(
                lse[:, ql:qh]
            ).all(), f"group {g}: no keys, lse must be -inf"
            continue
        qg, kg, vg = q[ql:qh].unsqueeze(0), k[kl:kh].unsqueeze(0), v[kl:kh].unsqueeze(0)
        out_ref, _, _ = attention_ref(qg, kg, vg, causal=causal)
        out_pt, _, _ = attention_ref(
            qg, kg, vg, causal=causal, upcast=False, reorder_ops=True
        )
        tol = max(2 * (out_pt - out_ref).abs().max().item(), 0.01)
        diff = (out[ql:qh].unsqueeze(0) - out_ref).abs().max().item()
        assert diff <= tol, f"group {g} diff {diff} > tol {tol}"
        # Rows that see no keys (causal, more queries than keys) carry -inf in both.
        lg, lcg = lse[:, ql:qh], lse_c[:, ql:qh]
        assert torch.equal(
            torch.isneginf(lg), torch.isneginf(lcg)
        ), f"group {g}: keyless rows differ"
        fin = torch.isfinite(lcg)
        lse_diff = (lg[fin] - lcg[fin]).abs().max().item() if fin.any() else 0.0
        assert lse_diff <= 1e-4, f"group {g} lse diff {lse_diff}"


@pytest.mark.parametrize("num_splits", [1, 0, 3, 16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "seqlens_q,seqlens_kv,nheads,nheads_k",
    _OPUS_D128_PAGED_CASES,
    ids=[
        f"g{len(a)}_maxk{max(b)}_h{h}_hkv{hk}"
        for (a, b, h, hk) in _OPUS_D128_PAGED_CASES
    ],
)
def test_fmha_fwd_bf16_opus_d128_paged(
    seqlens_q, seqlens_kv, nheads, nheads_k, causal, num_splits, monkeypatch
):
    """OPUS D=128 over a paged KV pool, unsplit (bit-identical to the contiguous group
    kernel), auto split, and forced splits that leave some shares empty."""
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus D=128 kernel requires gfx950")
    monkeypatch.setenv("AITER_ENABLE_FMHA_OPUS", "1")
    _run_opus_paged_case(seqlens_q, seqlens_kv, nheads, nheads_k, causal, num_splits)


def test_fmha_fwd_bf16_opus_d128_split_needs_paged():
    """num_splits > 1 is a paged-only option; contiguous KV refuses it."""
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus D=128 kernel requires gfx950")
    q = torch.randn(64, 4, 128, device="cuda", dtype=dtypes.bf16)
    kv = torch.randn(64, 4, 128, device="cuda", dtype=dtypes.bf16)
    cu = torch.tensor([0, 64], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="needs paged KV"):
        mha_ops._fmha_fwd_bf16_opus_fwd(
            q,
            kv,
            kv,
            torch.empty_like(q),
            True,
            128**-0.5,
            None,
            cu,
            cu,
            cu,
            cu,
            64,
            64,
            -1,
            block_table=None,
            num_splits=2,
        )


def _opus_split_case():
    """One 300-row group over 20,000 paged keys: 16 workgroups, so auto split picks 4
    shares on a 256-CU part (fewer CUs may pick fewer; explicit counts always split)."""
    torch.manual_seed(0)
    nheads, nheads_k, d, sq, sk = 8, 2, 128, 300, 20000
    q = torch.randn(sq, nheads, d, device="cuda", dtype=dtypes.bf16)
    k = torch.randn(sk, nheads_k, d, device="cuda", dtype=dtypes.bf16)
    v = torch.randn(sk, nheads_k, d, device="cuda", dtype=dtypes.bf16)
    k_cache, v_cache, block_table = _opus_paged_pool(k, v, [sk])
    return q, k_cache, v_cache, block_table, _opus_cumsum([sq]), _opus_cumsum([sk])


@pytest.mark.parametrize("num_splits", [0, 3])
def test_fmha_fwd_bf16_opus_d128_split_skips_rows_outside_groups(
    num_splits, monkeypatch
):
    """q rows before seqstart_q[0] or past seqstart_q[-1] (padding, e.g. for a CUDA graph)
    belong to no group. A split run must leave their out / lse rows untouched, as the
    unsplit run does."""
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus D=128 kernel requires gfx950")
    monkeypatch.setenv("AITER_ENABLE_FMHA_OPUS", "1")
    q, k_cache, v_cache, block_table, cu_q, cu_k = _opus_split_case()
    sq, sk, pad = q.size(0), int(cu_k[-1]), 37
    q = torch.cat([torch.randn_like(q[:pad]), q, torch.randn_like(q[:pad])])
    cu_q = cu_q + pad
    real, lead, trail = slice(pad, pad + sq), slice(0, pad), slice(pad + sq, None)

    def run(s):
        out = torch.full_like(q, 7.0)
        lse = torch.full((q.size(1), q.size(0)), 7.0, device="cuda")
        with torch.no_grad():
            fmha_fwd_bf16_opus_paged_fwd(
                q,
                k_cache,
                v_cache,
                q.size(-1) ** -0.5,
                True,
                cu_q,
                cu_k,
                block_table,
                sq,
                sk,
                out=out,
                return_lse=True,
                lse=lse,
                num_splits=s,
            )
        return out, lse

    out1, lse1 = run(1)
    out, lse = run(num_splits)
    for rows in (lead, trail):
        assert (out1[rows] == 7.0).all() and (lse1[:, rows] == 7.0).all()
        assert (out[rows] == 7.0).all(), "split wrote out rows outside the groups"
        assert (lse[:, rows] == 7.0).all(), "split wrote lse rows outside the groups"
    assert (out[real].float() - out1[real].float()).abs().max().item() <= 1e-2
    assert (lse[:, real] - lse1[:, real]).abs().max().item() <= 1e-4


def test_fmha_fwd_bf16_opus_d128_auto_split_falls_back(monkeypatch):
    """num_splits=0 runs one share where the combine cannot run: out rows that are not
    8-byte aligned, a padded seqstart_q, or no rows. An explicit num_splits > 1 rejects
    the first two; with no rows there is nothing to split, so it runs one share too."""
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus D=128 kernel requires gfx950")
    monkeypatch.setenv("AITER_ENABLE_FMHA_OPUS", "1")
    q, k_cache, v_cache, block_table, cu_q, cu_k = _opus_split_case()
    sq, sk = q.size(0), int(cu_k[-1])

    def call(q_, out, num_splits, cu_q_=cu_q, cu_q_pad=cu_q, max_q=sq):
        mha_ops._fmha_fwd_bf16_opus_fwd(
            q_,
            k_cache,
            v_cache,
            out,
            True,
            q.size(-1) ** -0.5,
            None,
            cu_q_,
            cu_k,
            cu_q_pad,
            cu_k,
            max_q,
            sk,
            -1,
            block_table=block_table,
            num_splits=num_splits,
        )

    with torch.no_grad():
        ref = torch.empty_like(q)
        call(q, ref, 1)
        # Out rows 260 bytes apart.
        out = torch.empty(sq, q.size(1), 130, device="cuda", dtype=dtypes.bf16)[
            ..., :128
        ]
        call(q, out, 0)
        assert torch.equal(out, ref)
        with pytest.raises(RuntimeError, match="8-byte aligned"):
            call(q, out, 3)
        # A seqstart_q_pad in its own tensor.
        out = torch.empty_like(q)
        call(q, out, 0, cu_q_pad=cu_q.clone())
        assert torch.equal(out, ref)
        with pytest.raises(RuntimeError, match="padded seqstart_q"):
            call(q, out, 3, cu_q_pad=cu_q.clone())
        # No rows, auto and explicit.
        cu0 = _opus_cumsum([0])
        for s in (0, 3):
            call(q[:0], torch.empty_like(q[:0]), s, cu_q_=cu0, cu_q_pad=cu0, max_q=256)


def test_fmha_fwd_bf16_opus_d128_paged_needs_group_mode():
    """A block_table with dense 4-D (batch mode) q/k/v is rejected, not ignored."""
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus D=128 kernel requires gfx950")
    q = torch.randn(1, 128, 4, 128, device="cuda", dtype=dtypes.bf16)
    bt = torch.zeros(1, 1, device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="paged KV needs group mode"):
        mha_ops._fmha_fwd_bf16_opus_fwd(
            q, q, q, torch.empty_like(q), True, 128**-0.5, block_table=bt
        )


def test_fmha_fwd_bf16_opus_d128_paged_row_stride_bound(monkeypatch):
    """Each paged KV tile has its own 32-bit descriptor, so 64 rows of the row stride
    must stay under 2^32 bytes. A stride just under the bound reads every row (offsets up
    to ~2^32 bytes) like contiguous KV; 2^25 elements is rejected instead of wrapping.
    """
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus D=128 kernel requires gfx950")
    wide = 1 << 25  # 64 rows * 2^25 * 2 bytes = 2^32
    if torch.cuda.mem_get_info()[0] < 128 * wide * 2 + (1 << 30):
        pytest.skip("needs ~9 GiB of free device memory")
    monkeypatch.setenv("AITER_ENABLE_FMHA_OPUS", "1")
    torch.manual_seed(0)
    s, d = 128, 128
    cu = _opus_cumsum([s])
    q, k, v = (torch.randn(s, 1, d, device="cuda", dtype=dtypes.bf16) for _ in range(3))
    bt = torch.zeros(1, 1, device="cuda", dtype=torch.int32)
    args = {
        "softmax_scale": d**-0.5,
        "causal": True,
        "seqstart_q": cu,
        "seqstart_k": cu,
        "max_seqlen_q": s,
        "max_seqlen_k": s,
        "return_lse": True,
    }
    # One page and one KV head; K and V share each row, rows `stride` elements apart.
    pool = torch.empty_strided(
        (1, s, 1, 2 * d), (s * wide, wide, 2 * d, 1), device="cuda", dtype=dtypes.bf16
    )
    stride = wide - d
    page = pool.as_strided((1, s, 1, 2 * d), (s * stride, stride, 2 * d, 1))
    page[0, :, 0, :d] = k[:, 0]
    page[0, :, 0, d:] = v[:, 0]
    with torch.no_grad():
        out, lse = fmha_fwd_bf16_opus_paged_fwd(
            q, *page.split(d, dim=-1), block_table=bt, num_splits=1, **args
        )
        out_c, lse_c = fmha_fwd_bf16_opus_varlen_fwd(q, k, v, **args)
    assert torch.equal(out, out_c) and torch.equal(lse, lse_c), "wide stride misread"
    with pytest.raises(RuntimeError, match="32-bit KV tile descriptor"):
        fmha_fwd_bf16_opus_paged_fwd(
            q, *pool.split(d, dim=-1), block_table=bt, num_splits=1, **args
        )


@pytest.mark.parametrize("row_stride", [0, 64])
def test_fmha_fwd_bf16_opus_d128_paged_rejects_overlapping_rows(
    row_stride, monkeypatch
):
    """A paged tile's extent is rows * row stride, so a row stride below the head dim (0 for
    an expand()-ed cache, or overlapping rows) would read valid rows as 0; it is rejected.
    """
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus D=128 kernel requires gfx950")
    monkeypatch.setenv("AITER_ENABLE_FMHA_OPUS", "1")
    s, d = 128, 128
    cu = _opus_cumsum([s])
    q = torch.randn(s, 1, d, device="cuda", dtype=dtypes.bf16)
    base = torch.randn(1, s, 1, d, device="cuda", dtype=dtypes.bf16)
    bad = base.as_strided((1, s, 1, d), (s * d, row_stride, d, 1))
    bt = torch.zeros(1, 1, device="cuda", dtype=torch.int32)
    for k_cache, v_cache in ((bad, base), (base, bad)):
        with pytest.raises(RuntimeError, match="below the head dim"):
            fmha_fwd_bf16_opus_paged_fwd(
                q, k_cache, v_cache, d**-0.5, True, cu, cu, bt, s, s, num_splits=1
            )


def test_fmha_fwd_bf16_opus_d128_paged_block_table_stride_bound(monkeypatch):
    """The block table's row stride is passed to the kernel as int, so a stride past INT_MAX
    is rejected instead of wrapping negative (group 1 would read before the allocation).
    """
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus D=128 kernel requires gfx950")
    if torch.cuda.mem_get_info()[0] < (2**31 + 1) * 4 + (1 << 30):
        pytest.skip("needs ~9 GiB of free device memory")
    monkeypatch.setenv("AITER_ENABLE_FMHA_OPUS", "1")
    s, d = 128, 128
    cu = _opus_cumsum([s, s])
    q = torch.randn(2 * s, 1, d, device="cuda", dtype=dtypes.bf16)
    kv = torch.randn(1, s, 1, d, device="cuda", dtype=dtypes.bf16)
    bt = torch.zeros(2**31 + 1, device="cuda", dtype=torch.int32).as_strided(
        (2, 1), (2**31, 1)
    )
    with pytest.raises(RuntimeError, match="block_table row stride"):
        fmha_fwd_bf16_opus_paged_fwd(
            q, kv, kv, d**-0.5, True, cu, cu, bt, s, s, num_splits=1
        )


# Paged sliding window and attention sink (D=128). A window narrower than the longest
# group runs the SWA kernel; a wider one folds to the causal kernel.
#   (q seqlens, kv seqlens, nheads, nheads_k, window_size_left)
_OPUS_D128_PAGED_SWA_CASES = [
    ([300, 77], [900, 200], 8, 2, 128),  # cross-attention, GQA, partial last pages
    ([256, 256], [0, 256], 8, 2, 64),  # no keys in the first group
    ([1024, 8], [1, 8], 2, 1, 4),  # rows that see no keys (more queries than keys)
    ([513, 1025], [513, 1025], 4, 4, 257),  # odd window, bounds inside a page
    ([1] * 64, [4096] * 64, 16, 4, 1000),  # decode rows
    ([824], [66999], 32, 8, 32767),  # long cached prefix, few Q blocks: the split case
    ([824, 37, 300], [66999, 5000, 300], 32, 8, 4095),  # long, short, self-attention
    ([8192], [24576], 8, 2, 16383),  # an 8192-row chunk over a long prefix
    ([2048] * 4, [2048] * 4, 8, 2, 4096),  # window >= max_seqlen_k: folds to causal
]
_OPUS_PAGED_SPLITS = (1, 0, 3, 16)


def _run_opus_paged_swa_case(
    seqlens_q, seqlens_kv, nheads, nheads_k, window_size_left, sink
):
    """OPUS D=128 paged causal forward with a window and/or sink, at each split count.

    num_splits == 1 must match the contiguous kernel exactly. Every split count is
    checked against attention_ref and an fp32 LSE: logaddexp(window LSE, sink) with a
    sink, so rows with no keys get lse = sink and O = 0.
    """
    torch.manual_seed(0)
    d = 128
    cu_q, cu_k = _opus_cumsum(seqlens_q), _opus_cumsum(seqlens_kv)
    total_q = sum(seqlens_q)
    q = torch.randn(total_q, nheads, d, device="cuda", dtype=dtypes.bf16)
    k = torch.randn(sum(seqlens_kv), nheads_k, d, device="cuda", dtype=dtypes.bf16)
    v = torch.randn(sum(seqlens_kv), nheads_k, d, device="cuda", dtype=dtypes.bf16)
    k_cache, v_cache, block_table = _opus_paged_pool(k, v, seqlens_kv)
    max_q, max_k = max(seqlens_q), max(max(seqlens_kv), 1)

    with torch.no_grad():
        out_c = torch.empty_like(q)
        lse_c = torch.empty(nheads, total_q, device="cuda", dtype=torch.float32)
        mha_ops._fmha_fwd_bf16_opus_fwd(
            q,
            k,
            v,
            out_c,
            True,
            d**-0.5,
            lse_c,
            cu_q,
            cu_k,
            cu_q,
            cu_k,
            max_q,
            max_k,
            window_size_left,
            sink,
        )
        runs = {
            s: fmha_fwd_bf16_opus_paged_fwd(
                q,
                k_cache,
                v_cache,
                d**-0.5,
                True,
                cu_q,
                cu_k,
                block_table,
                max_q,
                max_k,
                return_lse=True,
                num_splits=s,
                window_size_left=window_size_left,
                sink=sink,
            )
            for s in _OPUS_PAGED_SPLITS
        }

    assert torch.equal(runs[1][0], out_c), "paged differs from contiguous"
    assert torch.equal(runs[1][1], lse_c), "paged lse differs from contiguous"
    for s, (out, lse) in runs.items():
        assert not torch.isnan(out).any(), f"S={s}: NaN in out"
        assert not torch.isnan(lse).any(), f"S={s}: NaN in lse"
    if sink is not None and torch.isposinf(sink).all():
        # The sink takes all the weight: O = 0 and lse = +inf on every row.
        for s, (out, lse) in runs.items():
            assert torch.equal(
                out, torch.zeros_like(out)
            ), f"S={s}: +inf sink, out != 0"
            assert torch.isposinf(lse).all(), f"S={s}: +inf sink, lse != +inf"
        return

    window_size = (window_size_left, 0)
    for g in range(len(seqlens_q)):
        ql, qh = int(cu_q[g]), int(cu_q[g + 1])
        kl, kh = int(cu_k[g]), int(cu_k[g + 1])
        if ql == qh:
            continue
        tag = f"opus-paged-win{window_size_left} g{g}"
        if kl == kh:
            lse_ref = torch.full((nheads, qh - ql), float("-inf"), device="cuda")
            if sink is not None:
                lse_ref = torch.logaddexp(lse_ref, sink[:, None])
            for s, (out, lse) in runs.items():
                assert torch.equal(
                    out[ql:qh], torch.zeros_like(out[ql:qh])
                ), f"S={s} group {g}: no keys, out must be 0"
                opus_check_lse(f"{tag} S={s}", lse[:, ql:qh], lse_ref)
            continue
        qg, kg, vg = q[ql:qh].unsqueeze(0), k[kl:kh].unsqueeze(0), v[kl:kh].unsqueeze(0)
        out_ref, _, _ = attention_ref(
            qg, kg, vg, causal=True, window_size=window_size, sink=sink
        )
        out_pt, _, _ = attention_ref(
            qg,
            kg,
            vg,
            causal=True,
            window_size=window_size,
            upcast=False,
            reorder_ops=True,
            sink=sink,
        )
        tol = max(2 * (out_pt - out_ref).abs().max().item(), 0.01)
        lse_ref = opus_ref_lse(qg, kg, True, window_size_left=window_size_left)[0]
        if sink is not None:
            lse_ref = torch.logaddexp(lse_ref, sink[:, None])
        for s, (out, lse) in runs.items():
            diff = (out[ql:qh].unsqueeze(0) - out_ref).abs().max().item()
            assert diff <= tol, f"S={s} group {g}: diff {diff} > tol {tol}"
            opus_check_lse(f"{tag} S={s}", lse[:, ql:qh], lse_ref)


@pytest.mark.parametrize("with_sink", [False, True])
@pytest.mark.parametrize(
    "seqlens_q,seqlens_kv,nheads,nheads_k,window_size_left",
    _OPUS_D128_PAGED_SWA_CASES,
    ids=[
        f"g{len(a)}_maxk{max(b)}_h{h}_hkv{hk}_win{w}"
        for (a, b, h, hk, w) in _OPUS_D128_PAGED_SWA_CASES
    ],
)
def test_fmha_fwd_bf16_opus_d128_paged_swa(
    seqlens_q, seqlens_kv, nheads, nheads_k, window_size_left, with_sink, monkeypatch
):
    """OPUS D=128 over a paged KV pool with a sliding window, with and without a sink,
    unsplit and split. The contiguous window tests never select PAGED or SPLIT."""
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus D=128 kernel requires gfx950")
    monkeypatch.setenv("AITER_ENABLE_FMHA_OPUS", "1")
    gen = torch.Generator(device="cuda").manual_seed(1)
    sink = torch.randn(nheads, generator=gen, device="cuda") * 2 if with_sink else None
    _run_opus_paged_swa_case(
        seqlens_q, seqlens_kv, nheads, nheads_k, window_size_left, sink
    )


@pytest.mark.parametrize(
    "sink_kind", ["large", "dominant", "negligible", "minus_inf", "plus_inf"]
)
@pytest.mark.parametrize("window_size_left", [-1, 300])
def test_fmha_fwd_bf16_opus_d128_paged_sink_range(
    window_size_left, sink_kind, monkeypatch
):
    """Sinks far from the scores, on both D=128 kernels, unsplit and split.

    8 to 12 nats compete with a whole row's mass. +200 nats dominate it, so the kernel
    must rebase onto the sink instead of overflowing exp2. -200 nats change nothing, and
    -inf is no sink at all, also for rows and groups with no keys (lse = -inf, O = 0).
    +inf takes all the weight (O = 0, lse = +inf), with no inf - inf NaN.
    """
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus D=128 kernel requires gfx950")
    monkeypatch.setenv("AITER_ENABLE_FMHA_OPUS", "1")
    nheads = 8
    gen = torch.Generator(device="cuda").manual_seed(2)
    sink = {
        "large": lambda: torch.rand(nheads, generator=gen, device="cuda") * 4 + 8,
        "dominant": lambda: torch.full((nheads,), 200.0, device="cuda"),
        "negligible": lambda: torch.full((nheads,), -200.0, device="cuda"),
        "minus_inf": lambda: torch.full((nheads,), float("-inf"), device="cuda"),
        "plus_inf": lambda: torch.full((nheads,), float("inf"), device="cuda"),
    }[sink_kind]()
    # The last two groups have rows with no keys and no keys at all.
    _run_opus_paged_swa_case(
        [300, 77, 1024, 300, 64],
        [900, 200, 5000, 128, 0],
        nheads,
        2,
        window_size_left,
        sink,
    )


@pytest.mark.parametrize(
    "causal,window_size_left", [(False, -1), (True, -1), (True, 100)]
)
def test_fmha_fwd_bf16_opus_d128_batch_sink(causal, window_size_left, monkeypatch):
    """A sink on the dense batch layout, which uses batch strides in the same store."""
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus D=128 kernel requires gfx950")
    monkeypatch.setenv("AITER_ENABLE_FMHA_OPUS", "1")
    torch.manual_seed(0)
    b, sq, sk, h, hk, d = 2, 300, 500, 8, 2, 128
    q = torch.randn(b, sq, h, d, device="cuda", dtype=dtypes.bf16)
    k = torch.randn(b, sk, hk, d, device="cuda", dtype=dtypes.bf16)
    v = torch.randn(b, sk, hk, d, device="cuda", dtype=dtypes.bf16)
    sink = torch.randn(h, device="cuda") * 2
    out = torch.empty_like(q)
    lse = torch.empty(b, h, sq, device="cuda", dtype=torch.float32)
    with torch.no_grad():
        mha_ops._fmha_fwd_bf16_opus_fwd(
            q,
            k,
            v,
            out,
            causal,
            d**-0.5,
            lse=lse,
            window_size_left=window_size_left,
            sink=sink,
        )
    window_size = (window_size_left, 0) if window_size_left >= 0 else (-1, -1)
    out_ref, _, _ = attention_ref(
        q, k, v, causal=causal, window_size=window_size, sink=sink
    )
    out_pt, _, _ = attention_ref(
        q,
        k,
        v,
        causal=causal,
        window_size=window_size,
        upcast=False,
        reorder_ops=True,
        sink=sink,
    )
    tol = max(2 * (out_pt - out_ref).abs().max().item(), 0.01)
    diff = (out - out_ref).abs().max().item()
    assert diff <= tol, f"diff {diff} > tol {tol}"
    lse_ref = opus_ref_lse(q, k, causal, window_size_left=window_size_left)
    opus_check_lse(
        "opus-batch-sink", lse, torch.logaddexp(lse_ref, sink[None, :, None])
    )


def test_fmha_fwd_bf16_opus_sink_rejects_bad_input():
    """sink must be contiguous fp32 [H]; the D_QK=192 kernel takes none."""
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus kernels require gfx950")
    cu = torch.tensor([0, 64], device="cuda", dtype=torch.int32)

    def call(q, k, v, sink):
        mha_ops._fmha_fwd_bf16_opus_fwd(
            q,
            k,
            v,
            torch.empty(64, 4, 128, device="cuda", dtype=dtypes.bf16),
            True,
            q.size(-1) ** -0.5,
            None,
            cu,
            cu,
            cu,
            cu,
            64,
            64,
            sink=sink,
        )

    q = torch.randn(64, 4, 128, device="cuda", dtype=dtypes.bf16)
    for bad in (
        torch.zeros(4, device="cuda", dtype=dtypes.bf16),  # dtype
        torch.zeros(5, device="cuda"),  # one per query head
        torch.zeros(8, device="cuda")[::2],  # not contiguous
    ):
        with pytest.raises(RuntimeError, match="sink must be"):
            call(q, q, q, bad)
    q192 = torch.randn(64, 4, 192, device="cuda", dtype=dtypes.bf16)
    with pytest.raises(RuntimeError, match="does not support attention sinks"):
        call(q192, q192, q, torch.zeros(4, device="cuda"))


# ---------------------------------------------------------------------------
# OPUS varlen dispatch. Everything above calls fmha_fwd_bf16_opus_varlen_fwd
# directly, which proves the kernel computes the right thing but never executes
# can_impl_fmha_fwd_bf16_opus_varlen -- the gate that decides whether a call
# reaches that kernel at all. These go through the public entry point instead,
# so the conditions the kernel relies on are the ones under test.
# ---------------------------------------------------------------------------


def _opus_varlen_dispatch_record(monkeypatch):
    """Count calls reaching the OPUS varlen entry point from the public API."""
    calls = {"n": 0}
    real = mha_ops.fmha_fwd_bf16_opus_varlen_fwd

    def spy(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(mha_ops, "fmha_fwd_bf16_opus_varlen_fwd", spy)
    return calls


# (id, enabled, hdim, dtype, causal, window_size, expect_opus)
_OPUS_VARLEN_DISPATCH_CASES = [
    ("causal_window", True, 128, "bf16", True, (128, 0, 0), True),
    ("causal_only", True, 128, "bf16", True, (-1, -1, 0), True),
    ("no_mask", True, 128, "bf16", False, (-1, -1, 0), True),
    ("hdim64_causal", True, 64, "bf16", True, (-1, -1, 0), True),
    ("hdim64_no_mask", True, 64, "bf16", False, (-1, -1, 0), True),
    # The gate's rejections. Each is a shape the kernel has no instance for, so
    # reaching it would not be a slowdown but a wrong answer or a bad launch.
    ("env_off", False, 128, "bf16", True, (128, 0, 0), False),
    ("window_without_causal", True, 128, "bf16", False, (128, -1, 0), False),
    ("right_window", True, 128, "bf16", True, (128, 64, 0), False),
    ("right_zero_without_causal", True, 128, "bf16", False, (-1, 0, 0), False),
    ("hdim64_window", True, 64, "bf16", True, (128, 0, 0), False),
    ("fp16", True, 128, "fp16", True, (128, 0, 0), False),
]


@pytest.mark.parametrize(
    "enabled,hdim,dtype_name,causal,window_size,expect_opus",
    [c[1:] for c in _OPUS_VARLEN_DISPATCH_CASES],
    ids=[c[0] for c in _OPUS_VARLEN_DISPATCH_CASES],
)
def test_flash_attn_varlen_func_opus_dispatch(
    enabled, hdim, dtype_name, causal, window_size, expect_opus, monkeypatch
):
    """The public varlen entry point routes to OPUS exactly when the gate allows it.

    The kernel has instances for three masks only, and LOCAL implies CAUSAL, so a
    window without `causal` -- including a bare `window_size_right == 0`, which is a
    right bound of its own -- has no instance to dispatch to. Those cases must land on
    another backend rather than be computed as plain causal. The negative cases are the
    point of this test: the positive ones only confirm the shape would otherwise qualify.
    """
    if get_gfx() != "gfx950":
        pytest.skip("opus varlen kernels require gfx950")
    monkeypatch.setenv("AITER_ENABLE_FMHA_OPUS", "1" if enabled else "0")

    seqlens = [256, 192, 320]
    nheads, nheads_k = 8, 2
    max_seqlen = max(seqlens)
    # Keep the window under max_seqlen_k: the entry point folds a wider one away to -1,
    # which would turn the windowed cases into plain causal before the gate sees them.
    assert window_size[0] < max_seqlen

    torch.manual_seed(0)
    total = sum(seqlens)
    cu_seqlens = torch.tensor(
        [0] + list(itertools.accumulate(seqlens)), device="cuda", dtype=torch.int32
    )
    dtype = dtypes.bf16 if dtype_name == "bf16" else dtypes.fp16
    q = torch.randn(total, nheads, hdim, device="cuda", dtype=dtype)
    k = torch.randn(total, nheads_k, hdim, device="cuda", dtype=dtype)
    v = torch.randn_like(k)

    calls = _opus_varlen_dispatch_record(monkeypatch)
    out = aiter.flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens,
        cu_seqlens,
        max_seqlen,
        max_seqlen,
        causal=causal,
        window_size=window_size,
    )

    assert calls["n"] == (1 if expect_opus else 0), (
        f"opus varlen entry called {calls['n']} times, expected "
        f"{1 if expect_opus else 0}"
    )
    # Whichever backend took it must still produce a usable answer -- a gate that
    # rejects a shape is only correct if something else handles it.
    assert out.shape == (total, nheads, hdim)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("windowed", [False, True])
@pytest.mark.parametrize("d", [64, 128])
def test_flash_attn_varlen_func_opus_sink_dispatch(d, windowed, monkeypatch):
    """A sink reaches the OPUS symmetric kernel through the public entry point,
    except together with a window: the sliding-window kernel does not read it, so
    that call must land on a backend that applies both."""
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus varlen kernels require gfx950")
    monkeypatch.setenv("AITER_ENABLE_FMHA_OPUS", "1")

    seqlens = [256, 192, 320]
    nheads, nheads_k = 8, 2
    max_seqlen = max(seqlens)
    window_size = (128, 0, 0) if windowed else (-1, -1, 0)

    torch.manual_seed(0)
    total = sum(seqlens)
    cu_seqlens = torch.tensor(
        [0] + list(itertools.accumulate(seqlens)), device="cuda", dtype=torch.int32
    )
    q = torch.randn(total, nheads, d, device="cuda", dtype=dtypes.bf16)
    k = torch.randn(total, nheads_k, d, device="cuda", dtype=dtypes.bf16)
    v = torch.randn_like(k)
    sink = torch.linspace(-4.0, 12.0, nheads, device="cuda", dtype=torch.float32)

    calls = _opus_varlen_dispatch_record(monkeypatch)
    with torch.no_grad():
        out = aiter.flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            causal=True,
            window_size=window_size,
            sink_ptr=sink,
        )

    expect = 0 if windowed else 1
    assert (
        calls["n"] == expect
    ), f"opus varlen entry called {calls['n']} times, expected {expect}"
    assert out.shape == (total, nheads, d)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("d", [64, 128])
def test_flash_attn_varlen_func_opus_oversized_kv(d, causal, monkeypatch):
    """One sequence whose K/V buffer is longer than cu_seqlens_k says, as in vLLM's
    fixed-size chunked-context workspace. Group mode reads each sequence's length
    from cu_seqlens, so the stale tail -- NaN here -- must never be attended."""
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus varlen kernels require gfx950")
    monkeypatch.setenv("AITER_ENABLE_FMHA_OPUS", "1")

    seqlen_q, seqlen_kv, buf_kv = 128, 300, 512
    nheads, nheads_k = 8, 2
    torch.manual_seed(0)
    q = torch.randn(seqlen_q, nheads, d, device="cuda", dtype=dtypes.bf16)
    k = torch.randn(buf_kv, nheads_k, d, device="cuda", dtype=dtypes.bf16)
    v = torch.randn_like(k)
    k[seqlen_kv:] = float("nan")
    v[seqlen_kv:] = float("nan")
    sink = torch.linspace(-4.0, 12.0, nheads, device="cuda", dtype=torch.float32)
    cu_q = torch.tensor([0, seqlen_q], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, seqlen_kv], device="cuda", dtype=torch.int32)

    calls = _opus_varlen_dispatch_record(monkeypatch)
    with torch.no_grad():
        out = aiter.flash_attn_varlen_func(
            q,
            k,
            v,
            cu_q,
            cu_k,
            seqlen_q,
            seqlen_kv,
            causal=causal,
            sink_ptr=sink,
        )
    assert calls["n"] == 1, "did not route to the OPUS varlen kernel"
    assert not torch.isnan(out).any(), "attended the stale K/V tail"

    qg = q.unsqueeze(0)
    kg = k[:seqlen_kv].unsqueeze(0)
    vg = v[:seqlen_kv].unsqueeze(0)
    out_ref, _, _ = attention_ref(qg, kg, vg, causal=causal, sink=sink)
    out_pt, _, _ = attention_ref(
        qg, kg, vg, causal=causal, sink=sink, upcast=False, reorder_ops=True
    )
    tol = max(2 * (out_pt - out_ref).abs().max().item(), 0.01)
    diff = (out.unsqueeze(0) - out_ref).abs().max().item()
    assert diff <= tol, f"diff {diff} > tol {tol}"


# ---------------------------------------------------------------------------
# Sink forward dispatch: the fmha_v3_varlen_fwd ASM kernels take no sink
# arguments, so any call with sink_ptr or sink_size must route to CK
# (mha_varlen_fwd) instead.
# ---------------------------------------------------------------------------


def _vsink_dispatch_param_names(fn_name):
    """Parameter names of an op stub in aiter.ops.mha (compile_ops hides them)."""
    for node in ast.parse(inspect.getsource(mha_ops)).body:
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            return [arg.arg for arg in node.args.args]
    raise LookupError(fn_name)


def _vsink_dispatch_record(monkeypatch, asm_name, ck_name):
    """Wrap the ASM and CK entry points; return the calls each receives."""
    calls = {"asm": 0, "ck": []}
    asm_fn = getattr(mha_ops, asm_name)
    ck_fn = getattr(mha_ops, ck_name)
    ck_params = _vsink_dispatch_param_names(ck_name)

    def asm_spy(*args, **kwargs):
        calls["asm"] += 1
        return asm_fn(*args, **kwargs)

    def ck_spy(*args, **kwargs):
        calls["ck"].append({**dict(zip(ck_params, args)), **kwargs})
        return ck_fn(*args, **kwargs)

    monkeypatch.setattr(mha_ops, asm_name, asm_spy)
    monkeypatch.setattr(mha_ops, ck_name, ck_spy)
    return calls


_VSINK_DISPATCH_CASES = [
    ("none", "unbounded"),
    ("none", "covers_seq"),
    ("sink_ptr", "unbounded"),
    ("sink_ptr", "covers_seq"),
    ("sink_size", "covers_seq"),
]


@pytest.mark.parametrize("sink,window", _VSINK_DISPATCH_CASES)
def test_flash_attn_varlen_func_sink_bypasses_v3_asm(sink, window, monkeypatch):
    """BF16 D128 calls that qualify for fmha_v3_varlen_fwd must go to CK with a sink.

    `sink="none"` is the control proving the shape takes the ASM path. A window
    covering the longest sequence is normalized to -1, so it is not SWA and does
    not exclude ASM on its own.
    """
    if get_gfx() not in ("gfx942", "gfx950"):
        pytest.skip("fmha_v3_varlen_fwd ASM kernels require gfx942/gfx950")
    # gfx950 serves the sink calls with its FlyDSL kernel; this is the dispatch behind it.
    monkeypatch.setenv("AITER_DISABLE_FLYDSL_VARLEN", "1")
    seqlens = [256, 192, 320]
    nheads, nheads_k, hdim = 8, 2, 128
    max_seqlen = max(seqlens)
    sink_size = 4 if sink == "sink_size" else 0
    left = -1 if window == "unbounded" else max_seqlen
    window_size = (left, 0, sink_size)

    torch.manual_seed(0)
    total = sum(seqlens)
    cu_seqlens = torch.tensor(
        [0] + list(itertools.accumulate(seqlens)), device="cuda", dtype=torch.int32
    )
    q = torch.randn(total, nheads, hdim, device="cuda", dtype=dtypes.bf16)
    k = torch.randn(total, nheads_k, hdim, device="cuda", dtype=dtypes.bf16)
    v = torch.randn_like(k)
    sink_ptr = (
        torch.randn(nheads, device="cuda", dtype=torch.float32)
        if sink == "sink_ptr"
        else None
    )

    calls = _vsink_dispatch_record(monkeypatch, "fmha_v3_varlen_fwd", "mha_varlen_fwd")
    out = aiter.flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens,
        cu_seqlens,
        max_seqlen,
        max_seqlen,
        causal=True,
        window_size=window_size,
        sink_ptr=sink_ptr,
    )
    assert torch.isfinite(out).all()

    if sink == "none":
        assert calls["asm"] == 1 and not calls["ck"]
        return
    assert calls["asm"] == 0, "sink call was dispatched to fmha_v3_varlen_fwd ASM"
    assert len(calls["ck"]) == 1
    ck_args = calls["ck"][0]
    assert ck_args["window_size_left"] == -1
    assert ck_args["sink_size"] == sink_size
    if sink_ptr is None:
        assert ck_args["sink_ptr"] is None
    else:
        assert torch.equal(ck_args["sink_ptr"], sink_ptr)
