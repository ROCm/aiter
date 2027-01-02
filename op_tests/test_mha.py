# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import ast
import inspect
import itertools
from unittest.mock import patch

import pandas as pd
import pytest
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import (
    get_gfx,
    get_gfx_runtime,
    get_gfx_runtime_for_device,
)
from aiter.ops import mha as mha_ops
from aiter.ops.flash_attn_fwd_gfx1201 import (
    flash_attn_fwd_gfx1201,
    flash_attn_fwd_gfx1201_supported,
)
from aiter.ops.mha import fmha_fwd_bf16_opus_fwd
from aiter.test_common import benchmark, checkAllclose, run_perftest
from aiter.test_mha_common import (
    attention_ref,
    attn_bias_from_alibi_slopes,
    ck_randval_to_dropout_mask,
    convert_flash_attn_S_to_softmax,
    generate_qkv,
    opus_check_lse,
    opus_ref_lse,
)


def run_torch(
    q,
    k,
    v,
    bias=None,
    alibi_slopes=None,
    dout=None,
    dropout_p=0.0,
    dropout_mask=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window,
    upcast=True,
    reorder_ops=False,
    query_padding_mask=None,
    key_padding_mask=None,
):
    _, seqlen_q, _, _ = q.shape
    _, seqlen_k, _, _ = k.shape

    if bias is not None:
        attn_bias = bias
    elif alibi_slopes is not None:
        attn_bias = attn_bias_from_alibi_slopes(
            alibi_slopes, seqlen_q, seqlen_k, causal=causal
        )
    else:
        attn_bias = None

    out, _, softmax_lse = attention_ref(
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
        return out, softmax_lse
    elif bias is not None:
        dq, dk, dv, dbias = torch.autograd.grad(out, (q, k, v, bias), dout)
        # If seqlen_q > seqlen_k with mask, pytorch will output NaN.
        # Align with ck behavior here
        dbias = torch.nan_to_num(dbias, nan=0.0)
        return out, softmax_lse, dq, dk, dv, dbias
    else:
        dq, dk, dv = torch.autograd.grad(out, (q, k, v), dout)
        return out, softmax_lse, dq, dk, dv, None


def run_ck(
    q,
    k,
    v,
    bias=None,
    alibi_slopes=None,
    dout=None,
    dropout_p=0.0,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    deterministic=False,
    return_lse=True,
    return_attn_probs=False,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    num_splits=0,
):
    (out, softmax_lse, S_dmask), us_fwd = run_perftest(
        aiter.flash_attn_func,
        q,
        k,
        v,
        dropout_p,
        None,  # softmax_scale
        causal,
        window_size,
        bias,
        alibi_slopes,
        deterministic,
        return_lse=return_lse,
        return_attn_probs=return_attn_probs,
        how_v3_bf16_cvt=2,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        num_splits=num_splits,
        num_rotate_args=1,
    )

    if dropout_p > 0.0:
        _, seqlen_q, _, d = q.shape
        _, seqlen_k, _, d = k.shape
        _, seqlen_k, _, _d_v = v.shape
        S_dmask = ck_randval_to_dropout_mask(S_dmask, dropout_p)
        S_dmask_converted = convert_flash_attn_S_to_softmax(
            S_dmask,
            seqlen_q,
            seqlen_k,
            None,
            None,
            d,
            dropout_p > 0.0,
            causal=causal,
            window_size=window_size,
        )
        dropout_mask = S_dmask_converted >= 0
    else:
        dropout_mask = None

    if dout is None:
        return out, softmax_lse, dropout_mask, us_fwd
    elif bias is not None:
        (dq, dk, dv, dbias), us_bwd = run_perftest(
            torch.autograd.grad,
            out,
            (q, k, v, bias),
            dout,
            retain_graph=True,
            num_rotate_args=1,
        )
        return out, softmax_lse, dropout_mask, dq, dk, dv, dbias, (us_fwd, us_bwd)
    else:
        (dq, dk, dv), us_bwd = run_perftest(
            torch.autograd.grad,
            out,
            (q, k, v),
            dout,
            retain_graph=True,
            num_rotate_args=1,
        )
        return out, softmax_lse, dropout_mask, dq, dk, dv, None, (us_fwd, us_bwd)


@pytest.mark.parametrize("input_layout", ["BSHD", "BHSD", "SBHD", "KVPACKED"])
@pytest.mark.parametrize("dtype", [dtypes.fp16, dtypes.bf16])
@pytest.mark.parametrize("gqa_ratio", [1, 8])
@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("bias_type", ["no", "bias", "alibi"])
@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dropout_p", [0.0, 0.17])
@pytest.mark.parametrize("batch_size", [5])
@pytest.mark.parametrize("nheads", [6])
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
        (192, 128),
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
def test_flash_attn_output(
    batch_size,
    nheads,
    seqlen_q,
    seqlen_k,
    d,
    d_v,
    dropout_p,
    causal,
    local,
    bias_type,
    deterministic,
    gqa_ratio,
    dtype,
    input_layout,
    num_splits=0,
):
    torch.random.manual_seed(0)
    torch.cuda.empty_cache()
    assert nheads % gqa_ratio == 0
    nheads_k = nheads // gqa_ratio
    window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))

    return_lse = True
    return_attn_probs = True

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

    (
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        q,
        k,
        v,
        _,
        _,
        _,
    ) = generate_qkv(
        q,
        k,
        v,
        None,
        None,
        kvpacked=(input_layout == "KVPACKED"),
        qkvpacked=(input_layout == "QKVPACKED"),
        input_layout=input_layout,
    )

    attn_bias = None
    alibi_slopes = None
    if bias_type == "bias":
        attn_bias = torch.randn(
            seqlen_q, seqlen_k, device="cuda", dtype=dtype, requires_grad=True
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

    out, softmax_lse, dropout_mask, dq, dk, dv, dbias, (us_fwd, us_bwd) = run_ck(
        q,
        k,
        v,
        attn_bias,
        alibi_slopes,
        dout,
        dropout_p,
        causal,
        window_size,
        deterministic,
        return_lse,
        return_attn_probs,
        num_splits=num_splits,
    )

    out_ref, softmax_lse_ref, dq_ref, dk_ref, dv_ref, dbias_ref = run_torch(
        q,
        k,
        v,
        attn_bias,
        alibi_slopes,
        dout,
        dropout_p,
        dropout_mask,
        causal,
        window_size,
    )

    out_pt, softmax_lse_pt, dq_pt, dk_pt, dv_pt, dbias_pt = run_torch(
        q,
        k,
        v,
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

    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Output Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
    out_tol = max(2 * (out_pt - out_ref).abs().max().item(), 0.01)
    assert (out - out_ref).abs().max().item() <= out_tol

    print(f"softmax_lse max diff: {(softmax_lse - softmax_lse_ref).abs().max().item()}")
    print(
        f"softmax_lse Pytorch max diff: {(softmax_lse_pt - softmax_lse_ref).abs().max().item()}"
    )
    max(2 * (softmax_lse_pt - softmax_lse_ref).abs().max().item(), 0.01)
    # assert (softmax_lse - softmax_lse_ref).abs().max().item() <= softmax_lse_tol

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

    if attn_bias is not None:
        print(f"dBias max diff: {(dbias - dbias_ref).abs().max().item()}")
        print(f"dBias Pytorch max diff: {(dbias_pt - dbias_ref).abs().max().item()}")
        dbias_tol = max(10 * (dbias_pt - dbias_ref).abs().max().item(), 0.01)
        assert (dbias - dbias_ref).abs().max().item() <= dbias_tol

    fwd_flop = (
        batch_size
        * nheads
        * (seqlen_q * seqlen_k * d * 2 + seqlen_q * seqlen_k * d_v * 2)
    )
    fwd_flop = fwd_flop / 2 if causal else fwd_flop
    dtype_bytes = torch.finfo(dtype).bits // 8
    fwd_num_bytes = (
        batch_size
        * nheads
        * dtype_bytes
        * (seqlen_q * d + seqlen_k * d + seqlen_k * d_v + seqlen_q * d_v)
    )
    bwd_flop = (
        batch_size
        * nheads
        * (seqlen_q * seqlen_k * d * 2 * 3 + seqlen_q * seqlen_k * d_v * 2 * 2)
    )
    bwd_flop = bwd_flop / 2 if causal else bwd_flop
    bwd_num_bytes = (
        2 * fwd_num_bytes
        + batch_size * nheads * (torch.finfo(torch.float).bits // 8) * seqlen_q
    )

    ret = {}
    ret["fwd_us"] = us_fwd
    ret["fwd_tflops"] = (fwd_flop) / 1.0e6 / us_fwd
    ret["fwd_gb_per_sec"] = (fwd_num_bytes) / 1.0e3 / us_fwd
    ret["bwd_us"] = us_bwd
    ret["bwd_tflops"] = (bwd_flop) / 1.0e6 / us_bwd
    ret["bwd_gb_per_sec"] = (bwd_num_bytes) / 1.0e3 / us_bwd
    return ret


@benchmark()
def flash_attn_output_benchmark(
    batch_size,
    nheads,
    seqlen_q,
    seqlen_k,
    d,
    d_v,
    dropout_p,
    causal,
    local,
    bias_type,
    deterministic,
    gqa_ratio,
    dtype,
    input_layout,
    num_splits=0,
):
    return test_flash_attn_output(
        batch_size,
        nheads,
        seqlen_q,
        seqlen_k,
        d,
        d_v,
        dropout_p,
        causal,
        local,
        bias_type,
        deterministic,
        gqa_ratio,
        dtype,
        input_layout,
        num_splits=num_splits,
    )


@pytest.mark.parametrize(
    "padding_scenario",
    ["mixed", "q_only", "k_only", "no_padding", "q_len_1", "k_len_1"],
)
@pytest.mark.parametrize("dtype", [dtypes.fp16, dtypes.bf16])
@pytest.mark.parametrize("gqa_ratio", [1, 8])
@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("bias_type", ["no"])
@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dropout_p", [0.0])  # Keep dropout 0 for padding test clarity
@pytest.mark.parametrize("batch_size", [4])
@pytest.mark.parametrize("nheads", [6])
@pytest.mark.parametrize(
    "d,d_v",
    [
        (32, 32),
        (40, 40),
        (59, 59),
        (64, 64),
        # (96, 96), # Skip (96, 96) cases due to a known issue in CK.
        (111, 111),
        (128, 128),
        (160, 160),
        (192, 192),
        (224, 224),
        (256, 256),
        (192, 128),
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
def test_flash_attn_seq_padding(
    padding_scenario,
    batch_size,
    nheads,
    seqlen_q,
    seqlen_k,
    d,
    d_v,
    dropout_p,
    causal,
    local,
    bias_type,
    deterministic,
    gqa_ratio,
    dtype,
):

    torch.random.manual_seed(0)
    torch.cuda.empty_cache()
    assert nheads % gqa_ratio == 0
    nheads_k = nheads // gqa_ratio
    window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))

    if bias_type == "bias":
        pytest.skip("Padding test does not include elementwise bias.")

    # Test forward pass only
    return_lse = True
    return_attn_probs = True

    q = torch.randn(
        batch_size, seqlen_q, nheads, d, device="cuda", dtype=dtype, requires_grad=False
    )
    k = torch.randn(
        batch_size,
        seqlen_k,
        nheads_k,
        d,
        device="cuda",
        dtype=dtype,
        requires_grad=False,
    )
    v = torch.randn(
        batch_size,
        seqlen_k,
        nheads_k,
        d_v,
        device="cuda",
        dtype=dtype,
        requires_grad=False,
    )

    # 1. Generate padding masks and cu_seqlens based on padding_type
    # The convention for padding masks in attention_ref is True = valid data, False = padded
    q_seqlens = [seqlen_q] * batch_size
    k_seqlens = [seqlen_k] * batch_size

    if padding_scenario == "q_only":
        for i in range(batch_size // 2):
            q_seqlens[i] = seqlen_q // 2
    elif padding_scenario == "k_only":
        for i in range(batch_size // 2):
            k_seqlens[i] = seqlen_k // 2
    elif padding_scenario == "mixed":  # was "q_and_k"
        for i in range(batch_size // 2):
            q_seqlens[i] = seqlen_q // 2
            k_seqlens[i] = seqlen_k // 2
    elif padding_scenario == "no_padding":
        pass  # lengths remain full
    elif padding_scenario == "q_len_1":
        q_seqlens = [1] * batch_size
    elif padding_scenario == "k_len_1":
        k_seqlens = [1] * batch_size

    query_padding_mask = (
        torch.arange(seqlen_q, device="cuda")[None, :]
        < torch.tensor(q_seqlens, device="cuda")[:, None]
    )
    key_padding_mask = (
        torch.arange(seqlen_k, device="cuda")[None, :]
        < torch.tensor(k_seqlens, device="cuda")[:, None]
    )

    q_seqlens_tensor = torch.tensor(q_seqlens, dtype=torch.int32, device="cuda")
    k_seqlens_tensor = torch.tensor(k_seqlens, dtype=torch.int32, device="cuda")

    cu_seqlens_q = torch.nn.functional.pad(
        q_seqlens_tensor.cumsum(0, dtype=torch.int32), (1, 0)
    )
    cu_seqlens_kv = torch.nn.functional.pad(
        k_seqlens_tensor.cumsum(0, dtype=torch.int32), (1, 0)
    )

    alibi_slopes = None
    if bias_type == "alibi":
        alibi_slopes = torch.rand(batch_size, nheads, device="cuda", dtype=dtypes.fp32)

    # 2. Run CK with cu_seqlens (forward pass only)
    out, _, _, _ = run_ck(
        q,
        k,
        v,
        None,
        alibi_slopes,
        None,
        dropout_p,
        causal,
        window_size,
        deterministic,
        return_lse,
        return_attn_probs,
        cu_seqlens_q,
        cu_seqlens_kv,
    )

    # 3. Run Torch with padding_mask (forward pass only)
    out_ref, _ = run_torch(
        q,
        k,
        v,
        None,
        alibi_slopes,
        None,
        dropout_p,
        None,
        causal,
        window_size,
        query_padding_mask=query_padding_mask,
        key_padding_mask=key_padding_mask,
    )

    out_pt, _ = run_torch(
        q,
        k,
        v,
        None,
        alibi_slopes,
        None,
        dropout_p,
        None,
        causal,
        window_size,
        query_padding_mask=query_padding_mask,
        key_padding_mask=key_padding_mask,
        upcast=False,
    )

    # Mask the output for correct comparison
    output_mask = torch.zeros_like(out, dtype=torch.bool)
    for i in range(batch_size):
        output_mask[i, q_seqlens[i] :, :, :] = True

    out_masked = out.masked_fill(output_mask, 0.0)
    out_ref_masked = out_ref.masked_fill(output_mask, 0.0)
    out_pt_masked = out_pt.masked_fill(output_mask, 0.0)

    print(
        f"\nPadding Test ({padding_scenario}) | Output max diff: {(out_masked - out_ref_masked).abs().max().detach().item()}"
    )

    # Add visualization for debugging
    print("--- Debugging Output Mismatch ---")
    # Print a small slice of the first sequence, first head
    print("Aiter output slice:\n", out_masked[0, :5, 0, :5])
    print("Torch ref output slice:\n", out_ref_masked[0, :5, 0, :5])
    print("Difference slice:\n", (out_masked - out_ref_masked).abs()[0, :5, 0, :5])
    print("---------------------------------")

    # --- Begin Error Location Analysis ---
    diff_tensor = (out_masked - out_ref_masked).abs()
    max_diff_val = diff_tensor.max().item()

    print(f"\nMax difference value is: {max_diff_val}")

    # Find and print coordinates of max difference
    max_diff_indices = torch.unravel_index(torch.argmax(diff_tensor), diff_tensor.shape)
    b, s_q, _h, _d_idx = max_diff_indices
    print(
        f"Coordinates of max difference (batch, seq_q, head, dim): {tuple(x.item() for x in max_diff_indices)}"
    )
    # Check the padding status at this specific query position
    is_q_padded = not query_padding_mask[b, s_q].item()
    print(
        f"Is the query token at position {s_q} in batch {b} a padded token? {'Yes' if is_q_padded else 'No'}, actual length: {q_seqlens[b]}"
    )

    # Also check the original values at the point of maximum difference
    print(f"Value at aiter_out at max_diff_coords: {out_masked[max_diff_indices]}")
    print(f"Value at torch_ref at max_diff_coords: {out_ref_masked[max_diff_indices]}")
    # --- End Error Location Analysis ---

    print(f"Output max diff: {(out_masked - out_ref_masked).abs().max().item()}")
    print(
        f"Output Pytorch max diff: {(out_pt_masked - out_ref_masked).abs().max().item()}"
    )
    out_tol = max(2 * (out_pt_masked - out_ref_masked).abs().max().item(), 0.01)
    diff = (out_masked - out_ref_masked).abs().max().item()
    assert diff <= out_tol


def _make_hip_dense_inputs(b, sq, sk, hq, hkv, layout="bshd", seed=0, k_ramp=0.0):
    """BF16 q [b, sq, hq, 128] and k/v [b, sk, hkv, 128] views in the requested memory layout.

    bshd: contiguous; bhsd: k/v stored [b, h, s, d] and viewed transposed (token stride 128);
    packed: q is a [b * sq, hq, 128] buffer viewed as [b, sq, hq, 128]. k_ramp > 0 scales the
    keys up along the sequence so the row maxima keep rising (exercises the rescale)."""
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rnd(*shape):
        return torch.randn(*shape, generator=g, device="cuda", dtype=torch.float32)

    if layout == "packed":
        q = rnd(b * sq, hq, 128).view(b, sq, hq, 128)
    else:
        q = rnd(b, sq, hq, 128)
    if layout in ("bhsd", "packed"):
        k = rnd(b, hkv, sk, 128).transpose(1, 2)
        v = rnd(b, hkv, sk, 128).transpose(1, 2)
    else:
        k = rnd(b, sk, hkv, 128)
        v = rnd(b, sk, hkv, 128)
    if k_ramp:
        ramp = 1.0 + k_ramp * torch.arange(sk, device="cuda") / max(sk - 1, 1)
        k = k * ramp.view(1, sk, 1, 1)
    return q.bfloat16(), k.bfloat16(), v.bfloat16()


def _hip_dense_ref(q, k, v, scale, causal):
    # attention_ref supplies 1/sqrt(D) and returns LSE in its input dtype.
    qf = q.float() * (scale * q.shape[-1] ** 0.5)
    out, _, lse = attention_ref(qf, k.float(), v.float(), causal=causal)
    return out, lse


def _check_hip_dense(q, k, v, causal, scale=None):
    out, lse = flash_attn_fwd_gfx1201(q, k, v, softmax_scale=scale, causal=causal)
    ref_out, ref_lse = _hip_dense_ref(
        q, k, v, 128**-0.5 if scale is None else scale, causal
    )
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert (
        lse.shape == (q.shape[0], q.shape[2], q.shape[1]) and lse.dtype == torch.float32
    )
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    # the forward contract of test_mha_dao_ai: BF16 output against the FP32 reference
    torch.testing.assert_close(out, ref_out.bfloat16(), atol=1e-2, rtol=1e-2)
    # P is BF16 (truncated), so the normalizer is off by at most about 2^-8 relative
    torch.testing.assert_close(lse, ref_lse, atol=1e-2, rtol=0)


@pytest.mark.skipif(
    torch.version.hip is None
    or not torch.cuda.is_available()
    or get_gfx_runtime_for_device() != "gfx1201",
    reason="gfx1201 HIP kernel",
)
class TestGfx1201DenseForward:
    @pytest.mark.parametrize("token_stride", [0, 8])
    def test_overlapping_out(self, token_stride):
        q, k, v = _make_hip_dense_inputs(1, 8, 8, 2, 2)
        out = q.new_empty_strided(q.shape, (2048, token_stride, 128, 1))
        with patch(
            "aiter.ops.flash_attn_fwd_gfx1201._flash_attn_fwd_gfx1201"
        ) as launch:
            with pytest.raises(ValueError, match="out"):
                flash_attn_fwd_gfx1201(q, k, v, out)
            launch.assert_not_called()

    @pytest.mark.parametrize("causal", [False, True])
    @pytest.mark.parametrize(
        "b, sq, sk, hq, hkv",
        [
            (1, 128, 128, 2, 2),  # one full block, full key tiles
            (2, 200, 200, 3, 3),  # partial query block and key tile
            (1, 100, 333, 8, 2),  # GQA 4, seqlen_q < seqlen_k (bottom-right causal)
            (1, 1, 77, 2, 1),  # single query row
            (1, 400, 1000, 4, 4),  # several blocks, partial first causal block
            (1, 3600, 3600, 2, 2),  # 16-row last block (bench c2 sequence length)
        ],
    )
    def test_shapes(self, b, sq, sk, hq, hkv, causal):
        q, k, v = _make_hip_dense_inputs(b, sq, sk, hq, hkv)
        _check_hip_dense(q, k, v, causal)

    @pytest.mark.parametrize("causal", [False, True])
    @pytest.mark.parametrize("layout", ["bhsd", "packed"])
    def test_strided_layouts(self, layout, causal):
        # the bench_017 layout: q from a [b * s, h, d] buffer, k/v [b, h, s, d] viewed transposed
        q, k, v = _make_hip_dense_inputs(2, 333, 333, 4, 4, layout=layout, seed=1)
        _check_hip_dense(q, k, v, causal)

    @pytest.mark.parametrize("causal", [False, True])
    @pytest.mark.parametrize("scale", [0.02, 0.3])
    def test_scale_and_rising_max(self, scale, causal):
        # keys grow along the sequence: the row max rises past the lazy-rescale threshold repeatedly
        q, k, v = _make_hip_dense_inputs(1, 300, 1500, 2, 2, seed=2, k_ramp=6.0)
        _check_hip_dense(q, k, v, causal, scale=scale)

    def test_short_keys(self):
        q, k, v = _make_hip_dense_inputs(2, 64, 1, 2, 2, seed=3)
        _check_hip_dense(q, k, v, causal=False)
        q, k, v = _make_hip_dense_inputs(1, 1, 1, 2, 2, seed=4)
        _check_hip_dense(q, k, v, causal=True)

    def test_out_in_place(self):
        q, k, v = _make_hip_dense_inputs(1, 160, 160, 2, 2, seed=5)
        out = torch.empty_like(q)
        res, _ = flash_attn_fwd_gfx1201(q, k, v, out, causal=True)
        assert res.data_ptr() == out.data_ptr()
        ref_out, _ = _hip_dense_ref(q, k, v, 128**-0.5, True)
        torch.testing.assert_close(out, ref_out.bfloat16(), atol=1e-2, rtol=1e-2)

    @pytest.mark.parametrize("requires_grad", [False, True])
    def test_triton_fa3_does_not_dispatch_to_hip(self, monkeypatch, requires_grad):
        from aiter.ops.triton.attention.mha_v3 import flash_attn_func

        q, k, v = _make_hip_dense_inputs(1, 100, 333, 4, 2, layout="bhsd", seed=7)
        assert flash_attn_fwd_gfx1201_supported(q, k, v, causal=True)
        monkeypatch.setenv("AITER_FLASH_ATTN_HIP", "1")
        with patch(
            "aiter.ops.flash_attn_fwd_gfx1201._flash_attn_fwd_gfx1201",
            side_effect=AssertionError("Triton FA3 dispatched to HIP"),
        ):
            out = flash_attn_func(q.requires_grad_(requires_grad), k, v, causal=True)
        ref, _ = _hip_dense_ref(q.detach(), k, v, 128**-0.5, True)
        torch.testing.assert_close(out, ref.bfloat16(), atol=1e-2, rtol=1e-2)

    def test_output_layout(self):
        q, k, v = _make_hip_dense_inputs(1, 64, 64, 2, 2)
        padded = q.new_empty((*q.shape[:-1], 128 + 8))
        out = padded[..., :128]
        res, _ = flash_attn_fwd_gfx1201(q, k, v, out, causal=True)
        assert res.data_ptr() == out.data_ptr()
        ref, _ = _hip_dense_ref(q, k, v, 128**-0.5, True)
        torch.testing.assert_close(out, ref.bfloat16(), atol=1e-2, rtol=1e-2)
        for out in (
            q.new_empty((*q.shape[:-1], 128 + 1))[..., :128],
            padded[..., 1 : 128 + 1],
            q.new_empty((*q.shape[:-1], 128 * 2))[..., ::2],
            torch.empty_like(q[:, :-1]),
            torch.empty_like(q, dtype=torch.float16),
        ):
            with pytest.raises(ValueError, match="out"):
                flash_attn_fwd_gfx1201(q, k, v, out)

    @pytest.mark.parametrize("name", ["q", "k", "v", "out"])
    @pytest.mark.parametrize("other_gpu", [False, True], ids=["cpu", "other_gpu"])
    def test_wrong_device(self, name, other_gpu):
        if other_gpu and torch.cuda.device_count() < 2:
            pytest.skip("requires a second GPU")
        q, k, v = _make_hip_dense_inputs(1, 64, 64, 2, 2)
        tensors = {"q": q, "k": k, "v": v, "out": torch.empty_like(q)}
        device = (
            torch.device("cuda", 1 if q.device.index == 0 else 0)
            if other_gpu
            else "cpu"
        )
        tensors[name] = tensors[name].to(device)
        with patch(
            "aiter.ops.flash_attn_fwd_gfx1201._flash_attn_fwd_gfx1201"
        ) as launch:
            with pytest.raises(ValueError, match="device"):
                flash_attn_fwd_gfx1201(**tensors)
            launch.assert_not_called()
        if name != "out":
            assert not flash_attn_fwd_gfx1201_supported(
                tensors["q"], tensors["k"], tensors["v"]
            )

    def test_unsupported(self):
        q, k, v = _make_hip_dense_inputs(1, 64, 64, 2, 2, seed=7)
        assert flash_attn_fwd_gfx1201_supported(q, k, v)
        k3 = k[:, :, :1].expand(1, 64, 3, 128)
        v3 = v[:, :, :1].expand(1, 64, 3, 128)
        bad = [
            ((q.half(), k.half(), v.half()), {}),  # dtype
            ((q[..., :64], k[..., :64], v[..., :64]), {}),  # head size
            (
                (q, k[:, :32], v[:, :32]),
                {"causal": True},
            ),  # causal, seqlen_q > seqlen_k
            ((q, k3, v3), {}),  # heads_q not a multiple of heads_kv
            ((q, k, v), {"softmax_scale": 0.0}),
            ((q, k, v), {"softmax_scale": -0.1}),
            ((q, k, v), {"window_size": (16, 0)}),
            ((q, k, v), {"softcap": 30.0}),
            ((q, k, v), {"dropout_p": 0.1}),
        ]
        for tensors, kw in bad:
            assert not flash_attn_fwd_gfx1201_supported(*tensors, **kw)
        with pytest.raises(ValueError):
            flash_attn_fwd_gfx1201(q.half(), k.half(), v.half())
        with pytest.raises(ValueError):
            flash_attn_fwd_gfx1201(q, k, v, softmax_scale=-1.0)
        # rows must be 16-byte aligned: an odd token stride is rejected
        buf = torch.randn(1, 64, 2, 128 + 1, device="cuda").bfloat16()
        assert not flash_attn_fwd_gfx1201_supported(buf[..., :128], k, v)


parser = argparse.ArgumentParser(
    formatter_class=argparse.RawTextHelpFormatter,
    description="config input of test",
)
parser.add_argument(
    "-b",
    "--batch_size",
    type=int,
    default=2,
    help="""Batch size. Default is 2.
    e.g.: -b 16""",
)
parser.add_argument(
    "-n",
    "--nheads",
    type=int,
    default=16,
    help="""Number of heads. Default is 6.
    e.g.: -n 8""",
)
parser.add_argument(
    "-q",
    "--seqlen_q",
    type=int,
    default=512,
    help="""Sequence length for query. Default is 512.
    e.g.: -q 1024""",
)
parser.add_argument(
    "-k",
    "--seqlen_k",
    type=int,
    default=512,
    help="""Sequence length for key. Default is 512.
    e.g.: -k 1024""",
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
        (192, 128),
    ],
    help="""Dimension of query and key. Default is None.
    e.g.: -qk_v 256,256""",
)
parser.add_argument(
    "-p",
    "--dropout_p",
    type=float,
    default=0.0,
    help="""Dropout probability. Default is 0.0.
    e.g.: -p 0.1""",
)
parser.add_argument(
    "-c",
    "--causal",
    type=dtypes.str2bool,
    nargs="*",
    default=[False, True],
    help="""Causal attention. Default is [False, True].
    e.g. -c true # enable causal attention
         -c false # disable causal attention""",
)
parser.add_argument(
    "-l",
    "--local",
    type=dtypes.str2bool,
    nargs="*",
    default=[False, True],
    help="""Local attention. Default is [False, True].
        e.g. -l true # enable local attention
             -l false # disable local attention""",
)
parser.add_argument(
    "-bt",
    "--bias_type",
    type=str,
    default="no",
    help="""Bias type. Default is 'no'.
    e.g.: -bt no""",
)
parser.add_argument(
    "-det",
    "--deterministic",
    type=dtypes.str2bool,
    nargs="*",
    default=[False, True],
    help="""Deterministic attention. Default is [False, True].
    e.g. -det true # enable deterministic attention
         -det false # disable deterministic attention""",
)
parser.add_argument(
    "-gr",
    "--gqa_ratio",
    type=int,
    nargs="+",
    choices=[1, 8],
    default=[1, 8],
    help="""gqa ratio.
    e.g.: -gr 8""",
)
parser.add_argument(
    "-d",
    "--dtype",
    type=str,
    nargs="+",
    choices=["bf16", "fp16"],
    default=["bf16", "fp16"],
    help="""Data type.
    e.g.: -d bf16""",
)
parser.add_argument(
    "-i",
    "--input_layout",
    type=str,
    choices=["BSHD", "BHSD", "SBHD", "QKVPACKED", "KVPACKED"],
    default="BSHD",
    help="""input_layout.
    e.g.: -i BSHD""",
)
parser.add_argument(
    "-ns",
    "--num_splits",
    type=int,
    default=0,
    help="native split-K num_splits (0=auto/heuristic, 1=disable split-K, >=2 forces native if capable)",
)
if __name__ == "__main__":
    args = parser.parse_args()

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
        ret = flash_attn_output_benchmark(
            args.batch_size,
            args.nheads,
            args.seqlen_q,
            args.seqlen_k,
            dim_qk,
            dim_v,
            args.dropout_p,
            causal,
            local,
            args.bias_type,
            deterministic,
            gqa_ratio,
            dtypes.d_dtypes[dtype],
            args.input_layout,
            args.num_splits,
        )
        collected.append(ret)
        # test_flash_attn_seq_padding(
        #     "mixed",
        #     args.batch_size,
        #     args.nheads,
        #     args.seqlen_q,
        #     args.seqlen_k,
        #     dim_qk,
        #     dim_v,
        #     args.dropout_p,
        #     causal,
        #     local,
        #     args.bias_type if args.bias_type != "bias" else "no",
        #     deterministic,
        #     gqa_ratio,
        #     dtypes.d_dtypes[dtype],
        # )

    df = pd.DataFrame(collected)
    aiter.logger.info(f"mha summary:\n{df}")


# ---------------------------------------------------------------------------
# Sink backward tests (mha_bwd with sink / d_sink)
#
# `sink` is a learnable per-head softmax offset: a virtual extra logit column
# that enters the softmax denominator but contributes nothing to the output
# (its V row is zero).  It therefore has shape [H] -- one scalar per Q head,
# shared by every batch entry -- and its gradient d_sink has the same shape.
#
# Reference formula:
#   D[b, h, q]      = sum_j(dout[b, q, h, j] * out[b, q, h, j]) * p_undrop
#   P_sink[b, h, q] = exp(sink[h] - lse[b, h, q])
#   d_sink[h]       = sum_{b, q} (-P_sink[b, h, q] * D[b, h, q])
# ---------------------------------------------------------------------------


def _sink_make_qkvo(
    batch, seqlen_q, seqlen_k, nhead, nhead_k, hdim, hdim_v, dtype, device
):
    """Return (q, k, v, dout) in BSHD layout, requires_grad=True."""
    q = torch.randn(
        batch, seqlen_q, nhead, hdim, device=device, dtype=dtype
    ).requires_grad_(True)
    k = torch.randn(
        batch, seqlen_k, nhead_k, hdim, device=device, dtype=dtype
    ).requires_grad_(True)
    v = torch.randn(
        batch, seqlen_k, nhead_k, hdim_v, device=device, dtype=dtype
    ).requires_grad_(True)
    dout = torch.randn(batch, seqlen_q, nhead, hdim_v, device=device, dtype=dtype)
    return q, k, v, dout


def _sink_run_fwd(q, k, v, softmax_scale, causal, sink=None):
    """
    Run mha_fwd and return (out, lse).
    When `sink` is given it is forwarded as `sink_ptr`, so the returned LSE is
    log(exp(lse_without_sink) + exp(sink)) and `out` is normalised by that same
    denominator.  Feeding a sink-free LSE to the backward instead would make
    P_sink = exp(sink - lse) unbounded, i.e. a softmax state no forward pass can
    produce; the pair (out, lse) produced here is the physically reachable one.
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


def _sink_reference_d_sink(dout, out, lse, sink, p_undrop=1.0):
    """
    Pure-PyTorch reference for d_sink.

    dout : [B, Sq, H, Dv]
    out  : [B, Sq, H, Dv]
    lse  : [B, H, Sq]       (forward LSE, sink included in the denominator)
    sink : [H]
    returns d_sink : [H]
    """
    D_bsh = (dout.float() * out.float()).sum(dim=-1) * p_undrop  # [B, Sq, H]
    D_bhs = D_bsh.permute(0, 2, 1)  # [B, H, Sq]
    sink_bhs = sink.view(1, -1, 1)  # [1, H, 1], shared across the batch
    p_sink = torch.exp(sink_bhs.float() - lse.float())  # [B, H, Sq]
    d_sink = (-p_sink * D_bhs).sum(dim=(0, 2))  # [H]
    return d_sink.float()


_SINK_DTYPES = [dtypes.fp16, dtypes.bf16]
_SINK_CAUSALS = [False, True]
_SINK_CONFIGS = [
    # (batch, seqlen_q, seqlen_k, nhead, nhead_k, hdim)
    (2, 128, 128, 4, 4, 64),
    (1, 64, 64, 6, 2, 128),
]


@pytest.mark.parametrize("causal", _SINK_CAUSALS)
@pytest.mark.parametrize("dtype", _SINK_DTYPES)
@pytest.mark.parametrize("batch,seqlen_q,seqlen_k,nhead,nhead_k,hdim", _SINK_CONFIGS)
def test_mha_bwd_sink_dsink(
    batch, seqlen_q, seqlen_k, nhead, nhead_k, hdim, dtype, causal
):
    """Verify that mha_bwd correctly accumulates d_sink."""
    device = torch.device("cuda")
    hdim_v = hdim
    softmax_scale = hdim**-0.5

    q, k, v, dout = _sink_make_qkvo(
        batch, seqlen_q, seqlen_k, nhead, nhead_k, hdim, hdim_v, dtype, device
    )
    sink = torch.empty(nhead, device=device, dtype=torch.float32).uniform_(-1.0, 1.0)
    out, lse = _sink_run_fwd(
        q.detach(), k.detach(), v.detach(), softmax_scale, causal, sink
    )
    d_sink = torch.zeros(nhead, device=device, dtype=torch.float32)

    _dq, _dk, _dv, _softmax_d = aiter.mha_bwd(
        dout,
        q.detach(),
        k.detach(),
        v.detach(),
        out,
        lse,
        dropout_p=0.0,
        softmax_scale=softmax_scale,
        is_causal=causal,
        window_size_left=-1,
        window_size_right=0 if causal else -1,
        deterministic=False,
        sink=sink,
        d_sink=d_sink,
    )

    assert d_sink.abs().max() > 0, "d_sink was not updated by mha_bwd"
    d_sink_ref = _sink_reference_d_sink(dout, out, lse, sink)
    torch.testing.assert_close(
        d_sink,
        d_sink_ref,
        rtol=1e-3,
        atol=1e-3,
        msg=f"d_sink mismatch for dtype={dtype}, causal={causal}, B={batch}, Sq={seqlen_q}, H={nhead}",
    )


@pytest.mark.parametrize("causal", _SINK_CAUSALS)
@pytest.mark.parametrize("dtype", _SINK_DTYPES)
@pytest.mark.parametrize("batch,seqlen_q,seqlen_k,nhead,nhead_k,hdim", _SINK_CONFIGS)
def test_mha_bwd_with_sink_dq_dk_dv(
    batch, seqlen_q, seqlen_k, nhead, nhead_k, hdim, dtype, causal
):
    """Verify that passing sink/d_sink does not corrupt the dQ, dK, dV outputs."""
    device = torch.device("cuda")
    hdim_v = hdim
    softmax_scale = hdim**-0.5

    q, k, v, dout = _sink_make_qkvo(
        batch, seqlen_q, seqlen_k, nhead, nhead_k, hdim, hdim_v, dtype, device
    )
    sink_small = torch.full((nhead,), -1000.0, device=device, dtype=torch.float32)

    out, lse = _sink_run_fwd(
        q.detach(), k.detach(), v.detach(), softmax_scale, causal, sink_small
    )

    common_bwd_args = {
        "dropout_p": 0.0,
        "softmax_scale": softmax_scale,
        "is_causal": causal,
        "window_size_left": -1,
        "window_size_right": 0 if causal else -1,
        "deterministic": False,
    }

    dq_base, dk_base, dv_base, _ = aiter.mha_bwd(
        dout, q.detach(), k.detach(), v.detach(), out, lse, **common_bwd_args
    )

    d_sink = torch.zeros(nhead, device=device, dtype=torch.float32)

    dq_sink, dk_sink, dv_sink, _ = aiter.mha_bwd(
        dout,
        q.detach(),
        k.detach(),
        v.detach(),
        out,
        lse,
        **common_bwd_args,
        sink=sink_small,
        d_sink=d_sink,
    )

    rtol, atol = (0.01, 0.01) if dtype == dtypes.fp16 else (0.02, 0.02)
    torch.testing.assert_close(
        dq_sink, dq_base, rtol=rtol, atol=atol, msg="dQ mismatch with small sink"
    )
    torch.testing.assert_close(
        dk_sink, dk_base, rtol=rtol, atol=atol, msg="dK mismatch with small sink"
    )
    torch.testing.assert_close(
        dv_sink, dv_base, rtol=rtol, atol=atol, msg="dV mismatch with small sink"
    )


@pytest.mark.parametrize("dtype", _SINK_DTYPES)
def test_mha_bwd_sink_null_gives_same_as_no_sink(dtype):
    """Passing sink=None must give identical output to omitting sink entirely."""
    device = torch.device("cuda")
    batch, seqlen, nhead, hdim = 2, 64, 4, 64
    softmax_scale = hdim**-0.5

    q, k, v, dout = _sink_make_qkvo(
        batch, seqlen, seqlen, nhead, nhead, hdim, hdim, dtype, device
    )
    out, lse = _sink_run_fwd(q.detach(), k.detach(), v.detach(), softmax_scale, False)

    common = {
        "dropout_p": 0.0,
        "softmax_scale": softmax_scale,
        "is_causal": False,
        "window_size_left": -1,
        "window_size_right": -1,
        "deterministic": False,
    }

    dq1, dk1, dv1, d1 = aiter.mha_bwd(
        dout, q.detach(), k.detach(), v.detach(), out, lse, **common
    )
    dq2, dk2, dv2, d2 = aiter.mha_bwd(
        dout,
        q.detach(),
        k.detach(),
        v.detach(),
        out,
        lse,
        **common,
        sink=None,
        d_sink=None,
    )

    torch.testing.assert_close(dq1, dq2, msg="dQ differs with sink=None vs omitted")
    torch.testing.assert_close(dk1, dk2, msg="dK differs with sink=None vs omitted")
    torch.testing.assert_close(dv1, dv2, msg="dV differs with sink=None vs omitted")
    torch.testing.assert_close(
        d1, d2, msg="softmax_d differs with sink=None vs omitted"
    )


@pytest.mark.skipif(
    get_gfx() not in ("gfx942", "gfx950"), reason="fmha_v3_bwd asm kernels"
)
def test_fmha_v3_bwd_rng_state_optional_without_dropout():
    """Without dropout, fmha_v3_bwd must accept rng_state=None.

    The varlen and CK backward wrappers allocate a placeholder rng_state when none is
    passed; the batch asm wrapper left it undefined and failed on its data_ptr(). This
    is reachable from callers that bring their own forward (e.g. mha_v4) and call the
    backward without the rng_state that aiter's own forward returns.
    """
    device = torch.device("cuda")
    torch.manual_seed(0)
    batch, seqlen, nhead, hdim = 2, 256, 4, 128
    softmax_scale = hdim**-0.5
    q, k, v, dout = _sink_make_qkvo(
        batch, seqlen, seqlen, nhead, nhead, hdim, hdim, dtypes.bf16, device
    )
    q, k, v = (t.detach() for t in (q, k, v))
    out, lse = _sink_run_fwd(q, k, v, softmax_scale, False)

    def bwd(rng_state):
        # dropout_p, scale, causal, window left/right, deterministic, atomic fp32, bf16 cvt
        return mha_ops.fmha_v3_bwd(
            dout,
            q,
            k,
            v,
            out,
            lse,
            0.0,
            softmax_scale,
            False,
            -1,
            -1,
            False,
            True,
            1,
            rng_state=rng_state,
        )

    dq1, dk1, dv1, _ = bwd(torch.empty(2, dtype=torch.int64, device=device))
    dq2, dk2, dv2, _ = bwd(None)

    torch.testing.assert_close(dq2, dq1, msg="dQ differs with rng_state=None")
    torch.testing.assert_close(dk2, dk1, msg="dK differs with rng_state=None")
    torch.testing.assert_close(dv2, dv1, msg="dV differs with rng_state=None")


# OPUS gfx950 dense (batch) cases, shared by the D=128 and D_QK=192/D_V=128 tests.
# Causal is bottom-right aligned, so seqlen_q > seqlen_kv gives O=0 / LSE=-inf rows.
#   (batch, seqlen_q, seqlen_kv, nheads, nheads_k)
_OPUS_BATCH_CASES = [
    (2, 64, 64, 8, 2),  # 1 KV tile, GQA
    (2, 128, 128, 16, 1),  # 2 KV tiles, MQA
    (2, 100, 100, 8, 2),  # partial last KV tile, GQA
    (2, 129, 129, 32, 8),  # pipelined odd tile count, GQA
    (1, 256, 256, 16, 16),  # exactly one Q block, MHA
    (2, 512, 512, 8, 1),  # multiple Q blocks, MQA
    (2, 1023, 1023, 16, 4),  # partial odd, GQA
    (1, 4096, 4096, 8, 2),  # large, GQA
    (4, 256, 256, 8, 8),  # larger batch, MHA
    (2, 128, 512, 8, 2),  # cross sq < sk, GQA
    (2, 512, 128, 8, 2),  # cross sq > sk, GQA
    (1, 300, 700, 4, 4),  # cross, partial both sides, MHA
    (2, 256, 65, 16, 4),  # cross, sk under one KV tile, GQA
    (2, 1, 1024, 8, 8),  # single query row, MHA
    (2, 1024, 640, 64, 8),  # 4*64*2 = 512 -> causal head/tail merge
    (2, 300, 0, 8, 2),  # no keys at all -> zero KV tiles, every row fully masked
]

_OPUS_BATCH_IDS = [
    f"b{b}_sq{sq}_sk{sk}_h{h}_hkv{hk}" for (b, sq, sk, h, hk) in _OPUS_BATCH_CASES
]


def _select_opus_for_test(monkeypatch):
    """Test OPUS capability independently of the MI355X performance policy."""
    monkeypatch.setenv("AITER_ENABLE_FMHA_OPUS", "1")
    monkeypatch.delenv("AITER_DISABLE_FMHA_OPUS", raising=False)
    monkeypatch.setattr(mha_ops, "_gfx950_bf16_fwd_backend", lambda *a, **kw: "opus")


def _check_public_opus_lse(lse, opus_lse, seqlen_kv):
    # The CK-free public API preserves Triton's zero for empty KV. The
    # direct OPUS API always returns the true log denominator.
    if seqlen_kv == 0 and not mha_ops.ENABLE_CK:
        assert lse.count_nonzero() == 0
    else:
        torch.testing.assert_close(lse, opus_lse)


def _opus_sink(nheads, enabled, hi=False):
    """One learned fp32 logit per query head, or None.

    Swept over the heads so the "sink dominates every score" branch and the
    max-reference path are both exercised within a single case. ``hi`` selects
    logits whose upper range exceeds the key-score max by more than fp32 exp2 can
    represent, forcing the softmax to rebase onto max(m_row, sink).
    """
    if not enabled:
        return None
    lo, up = (60.0, 130.0) if hi else (-4.0, 12.0)
    return torch.linspace(lo, up, nheads, device="cuda", dtype=torch.float32)


def _run_opus_batch_case(
    batch_size,
    seqlen_q,
    seqlen_kv,
    nheads,
    nheads_k,
    d_qk,
    d_v,
    causal,
    window_size_left=-1,
    with_sink=False,
    sink_hi=False,
):
    """Shared body: flash_attn_func with LSE, assert it routed to OPUS, check results.

    `window_size_left` >= 0 adds the left-bounded causal window (D=128 only); -1 keeps
    the unbounded mask the no-window cases use.

    `with_sink` adds one learned logit per query head. A sink is a valueless extra key:
    it leaves the softmax numerator unchanged but grows the denominator, attenuating O
    and raising LSE. Fully-masked rows remain O=0 with LSE equal to the sink logit.
    """
    torch.manual_seed(0)
    q = torch.randn(
        batch_size, seqlen_q, nheads, d_qk, device="cuda", dtype=dtypes.bf16
    )
    k = torch.randn(
        batch_size, seqlen_kv, nheads_k, d_qk, device="cuda", dtype=dtypes.bf16
    )
    v = torch.randn(
        batch_size, seqlen_kv, nheads_k, d_v, device="cuda", dtype=dtypes.bf16
    )

    window_size = (window_size_left, 0) if window_size_left >= 0 else (-1, -1)
    sink = _opus_sink(nheads, with_sink, hi=sink_hi)

    with torch.no_grad():
        out, lse = aiter.flash_attn_func(
            q,
            k,
            v,
            dropout_p=0.0,
            softmax_scale=None,  # -> default 1/sqrt(d_qk), matches attention_ref
            causal=causal,
            window_size=window_size,
            return_lse=True,
            return_attn_probs=False,
            sink_ptr=sink,
        )
        out_opus, opus_lse = fmha_fwd_bf16_opus_fwd(
            q,
            k,
            v,
            softmax_scale=d_qk**-0.5,
            causal=causal,
            return_lse=True,
            window_size_left=window_size_left,
            sink=sink,
        )
    assert torch.equal(
        out, out_opus
    ), f"flash_attn_func did not route to the opus d{d_qk} kernel"

    tag = (
        f"opus-d{d_qk}"
        + (f"-win{window_size_left}" if window_size_left >= 0 else "")
        + ("-sink" if with_sink else "")
    )
    out_ref, _, _ = attention_ref(
        q, k, v, causal=causal, window_size=window_size, sink=sink
    )
    out_pt, _, _ = attention_ref(
        q,
        k,
        v,
        causal=causal,
        window_size=window_size,
        sink=sink,
        upcast=False,
        reorder_ops=True,
    )
    out_tol = max(2 * (out_pt - out_ref).abs().max().item(), 0.01)
    out_diff = (out - out_ref).abs().max().item()
    print(f"[{tag}] out max diff: {out_diff} tol={out_tol}")
    assert out_diff <= out_tol

    # A sink does not create keys, so the no-key (-inf) rows come from the sink-free
    # LSE. With a sink the denominator gains one column, which is exactly
    # logaddexp(no-sink LSE, sink); for a fully-masked row that collapses to the sink
    # logit, matching the kernel's "attend only the sink" result.
    no_key = opus_ref_lse(q, k, causal, window_size_left=window_size_left)
    lse_ref = torch.logaddexp(no_key, sink.view(1, nheads, 1)) if with_sink else no_key
    assert tuple(lse.shape) == (batch_size, nheads, seqlen_q), f"lse {tuple(lse.shape)}"
    _check_public_opus_lse(lse, opus_lse, seqlen_kv)
    opus_check_lse(tag, opus_lse, lse_ref)

    dead = torch.isneginf(no_key)  # rows that see no keys -> O must be exactly 0
    if dead.any():
        dead_o = dead.permute(0, 2, 1).unsqueeze(-1).expand_as(out)
        assert (out[dead_o] == 0).all(), f"{tag}: fully-masked rows must produce O=0"
        print(f"[{tag}] fully-masked rows: {int(dead.sum())}")


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "batch_size,seqlen_q,seqlen_kv,nheads,nheads_k",
    _OPUS_BATCH_CASES,
    ids=_OPUS_BATCH_IDS,
)
def test_flash_attn_func_opus(
    batch_size, seqlen_q, seqlen_kv, nheads, nheads_k, causal, monkeypatch
):
    """OPUS gfx950 dense D=128 forward through flash_attn_func, with LSE.

    Env-gated (AITER_ENABLE_FMHA_OPUS=1); monkeypatched scoped to this test so the
    other cases keep exercising the default v3/CK dispatch.
    """
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus D=128 kernel requires gfx950")
    _select_opus_for_test(monkeypatch)
    _run_opus_batch_case(
        batch_size, seqlen_q, seqlen_kv, nheads, nheads_k, 128, 128, causal
    )


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "batch_size,seqlen_q,seqlen_kv,nheads,nheads_k",
    _OPUS_BATCH_CASES,
    ids=_OPUS_BATCH_IDS,
)
def test_flash_attn_func_opus_d192_v128(
    batch_size, seqlen_q, seqlen_kv, nheads, nheads_k, causal, monkeypatch
):
    """Exercise all supported OPUS D192/V128 shapes independently of tuning."""
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus D=192 kernel requires gfx950")
    _select_opus_for_test(monkeypatch)
    _run_opus_batch_case(
        batch_size, seqlen_q, seqlen_kv, nheads, nheads_k, 192, 128, causal
    )


# OPUS gfx950 dense D=128 with a left-bounded causal window. The window only exists
# together with `causal`, so these are causal-only. The sizes walk the boundaries the
# kernel's LOCAL branch turns on: inside one KV tile, across tiles, and wide enough that
# the launch layer folds the window away and the plain causal kernel runs instead.
#   (batch, seqlen_q, seqlen_kv, nheads, nheads_k, window_size_left)
_OPUS_SWA_CASES = [
    (2, 512, 512, 8, 2, 0),  # diagonal key only
    (2, 512, 512, 8, 2, 1),  # two keys per row
    (2, 512, 512, 8, 2, 63),  # inside one 64-wide KV tile
    (2, 512, 512, 8, 2, 64),  # exactly one KV tile
    (2, 512, 512, 16, 4, 127),  # spans two KV tiles, GQA
    (1, 1024, 1024, 4, 4, 256),  # one Q block of window, MHA
    (2, 1023, 1023, 16, 4, 100),  # odd seqlen, partial tiles
    (2, 300, 700, 8, 2, 128),  # cross sq < sk, window inside the offset
    (2, 700, 300, 8, 2, 128),  # cross sq > sk -> fully-masked rows too
    (
        1,
        256,
        256,
        16,
        16,
        4096,
    ),  # window wider than seqlen_kv -> folded to plain causal
    (2, 1, 1024, 8, 8, 32),  # single query row
]

_OPUS_SWA_IDS = [
    f"b{b}_sq{sq}_sk{sk}_h{h}_hkv{hk}_win{w}"
    for (b, sq, sk, h, hk, w) in _OPUS_SWA_CASES
]


@pytest.mark.parametrize(
    "batch_size,seqlen_q,seqlen_kv,nheads,nheads_k,window_size_left",
    _OPUS_SWA_CASES,
    ids=_OPUS_SWA_IDS,
)
def test_flash_attn_func_opus_swa(
    batch_size, seqlen_q, seqlen_kv, nheads, nheads_k, window_size_left, monkeypatch
):
    """OPUS gfx950 dense D=128 sliding-window forward through flash_attn_func, with LSE.

    Same env gate as test_flash_attn_func_opus. Distinct from that test because the
    window selects the kernel's LOCAL instance, a different mask path: the no-window
    cases never reach it, and the reference has to bound the scores on the left too.
    """
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus D=128 kernel requires gfx950")
    _select_opus_for_test(monkeypatch)
    _run_opus_batch_case(
        batch_size,
        seqlen_q,
        seqlen_kv,
        nheads,
        nheads_k,
        128,
        128,
        causal=True,
        window_size_left=window_size_left,
    )


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "batch_size,seqlen_q,seqlen_kv,nheads,nheads_k",
    _OPUS_BATCH_CASES,
    ids=_OPUS_BATCH_IDS,
)
def test_flash_attn_func_opus_d64(
    batch_size, seqlen_q, seqlen_kv, nheads, nheads_k, causal, monkeypatch
):
    """OPUS gfx950 dense D=64 forward through flash_attn_func, with LSE.

    The symmetric kernel is traits-parameterised on D; this is the same coverage
    as the D=128 test one head dim down. Env-gated like the D=128 case.
    """
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus D=64 kernel requires gfx950")
    _select_opus_for_test(monkeypatch)
    _run_opus_batch_case(
        batch_size, seqlen_q, seqlen_kv, nheads, nheads_k, 64, 64, causal
    )


# Sink correctness: a representative subset, including cross-attention with
# fully-masked causal rows and a no-key case, so the "attend only the sink" result
# is exercised both inside a block that has keys and on the no-keys early exit.
#   (batch, seqlen_q, seqlen_kv, nheads, nheads_k)
_OPUS_SINK_CASES = [
    (2, 64, 64, 8, 2),  # GQA
    (2, 128, 128, 16, 1),  # MQA
    (1, 256, 256, 8, 8),  # MHA
    (2, 1023, 1023, 16, 4),  # partial odd, multiple Q blocks, GQA
    (2, 512, 128, 8, 2),  # cross sq > sk -> fully-masked causal rows
    (2, 300, 0, 8, 2),  # no keys -> every row attends only the sink
]
_OPUS_SINK_IDS = [
    f"b{b}_sq{sq}_sk{sk}_h{h}_hkv{hk}" for (b, sq, sk, h, hk) in _OPUS_SINK_CASES
]


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "batch_size,seqlen_q,seqlen_kv,nheads,nheads_k",
    _OPUS_SINK_CASES,
    ids=_OPUS_SINK_IDS,
)
def test_flash_attn_func_opus_sink(
    batch_size, seqlen_q, seqlen_kv, nheads, nheads_k, causal, d, monkeypatch
):
    """OPUS symmetric kernel with a per-head attention sink (D in {64, 128}).

    Checks O against attention_ref and the fp32 LSE against logaddexp(no-sink LSE,
    sink) -- the LSE is the sharp check since the sink lives in the denominator.
    """
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus symmetric kernel requires gfx950")
    _select_opus_for_test(monkeypatch)
    _run_opus_batch_case(
        batch_size, seqlen_q, seqlen_kv, nheads, nheads_k, d, d, causal, with_sink=True
    )


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "batch_size,seqlen_q,seqlen_kv,nheads,nheads_k",
    [(2, 64, 64, 8, 2), (1, 256, 256, 8, 8)],
    ids=["b2_sq64_sk64_h8_hkv2", "b1_sq256_sk256_h8_hkv8"],
)
def test_flash_attn_func_opus_sink_dominant(
    batch_size, seqlen_q, seqlen_kv, nheads, nheads_k, causal, d, monkeypatch
):
    """A dominant sink must remain finite by becoming the softmax reference max."""
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus symmetric kernel requires gfx950")
    _select_opus_for_test(monkeypatch)
    _run_opus_batch_case(
        batch_size,
        seqlen_q,
        seqlen_kv,
        nheads,
        nheads_k,
        d,
        d,
        causal,
        with_sink=True,
        sink_hi=True,
    )


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_flash_attn_func_opus_sink_posinf(causal, d, monkeypatch):
    """A +inf sink receives all probability: O is zero and LSE is +inf."""
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus symmetric kernel requires gfx950")
    _select_opus_for_test(monkeypatch)
    torch.manual_seed(0)
    nheads, nheads_k = 8, 2
    q = torch.randn(2, 64, nheads, d, device="cuda", dtype=dtypes.bf16)
    k = torch.randn(2, 64, nheads_k, d, device="cuda", dtype=dtypes.bf16)
    v = torch.randn(2, 64, nheads_k, d, device="cuda", dtype=dtypes.bf16)
    sink = torch.full((nheads,), float("inf"), device="cuda", dtype=torch.float32)
    with torch.no_grad():
        out, lse = aiter.flash_attn_func(
            q, k, v, causal=causal, return_lse=True, sink_ptr=sink
        )
        out_opus = fmha_fwd_bf16_opus_fwd(
            q, k, v, softmax_scale=d**-0.5, causal=causal, sink=sink
        )
    assert torch.equal(out, out_opus), "did not route to the OPUS kernel"
    assert torch.isposinf(
        lse
    ).all(), f"+inf sink must give LSE=+inf, got {lse.unique()}"
    assert (out == 0).all(), "+inf sink must receive all probability"


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("seqlen_kv", [128, 0], ids=["masked_rows", "no_keys"])
def test_flash_attn_func_opus_sink_below_sentinel(seqlen_kv, d, monkeypatch):
    """A finite sink below the kernel's -1e30 row-max sentinel: rows with no unmasked
    key still get LSE = sink and O = 0; elsewhere the sink is negligible."""
    if get_gfx_runtime() != "gfx950":
        pytest.skip("opus symmetric kernel requires gfx950")
    _select_opus_for_test(monkeypatch)
    torch.manual_seed(0)
    nheads, nheads_k = 8, 2
    # Causal with seqlen_q > seqlen_kv: the top rows are fully masked inside non-empty KV.
    q = torch.randn(2, 512, nheads, d, device="cuda", dtype=dtypes.bf16)
    k = torch.randn(2, seqlen_kv, nheads_k, d, device="cuda", dtype=dtypes.bf16)
    v = torch.randn(2, seqlen_kv, nheads_k, d, device="cuda", dtype=dtypes.bf16)
    sink = torch.full((nheads,), -1e31, device="cuda", dtype=torch.float32)
    with torch.no_grad():
        out, lse = aiter.flash_attn_func(
            q, k, v, causal=True, return_lse=True, sink_ptr=sink
        )
        out_opus, opus_lse = fmha_fwd_bf16_opus_fwd(
            q, k, v, softmax_scale=d**-0.5, causal=True, sink=sink, return_lse=True
        )
        out_nosink = fmha_fwd_bf16_opus_fwd(q, k, v, softmax_scale=d**-0.5, causal=True)
    assert torch.equal(out, out_opus), "did not route to the OPUS kernel"
    no_key = opus_ref_lse(q, k, True)
    dead = torch.isneginf(no_key)
    assert dead.any()
    _check_public_opus_lse(lse, opus_lse, seqlen_kv)
    torch.testing.assert_close(
        opus_lse[dead],
        sink.view(1, nheads, 1).expand_as(opus_lse)[dead],
        rtol=1e-6,
        atol=0,
    )
    opus_check_lse(f"opus-d{d}-sink-below-sentinel", opus_lse[~dead], no_key[~dead])
    torch.testing.assert_close(out, out_nosink)


@pytest.mark.parametrize("grad_on", ["qkv", "sink"])
@pytest.mark.parametrize("d", [64, 128])
def test_flash_attn_func_sink_requires_grad(d, grad_on):
    """Dense FlyDSL differentiates the sink. Other backends retain their guard."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU to build q/k/v")
    torch.manual_seed(42)
    nheads, nheads_k = 8, 2
    qkv_kw = {
        "device": "cuda",
        "dtype": dtypes.bf16,
        "requires_grad": grad_on == "qkv",
    }
    q = torch.randn(2, 64, nheads, d, **qkv_kw)
    k = torch.randn(2, 64, nheads_k, d, **qkv_kw)
    v = torch.randn(2, 64, nheads_k, d, **qkv_kw)
    sink = torch.randn(
        nheads, device="cuda", dtype=torch.float32, requires_grad=grad_on == "sink"
    )
    if mha_ops._supports_dense_flydsl(q, v):
        out = aiter.flash_attn_func(q, k, v, sink_ptr=sink)
        ref = attention_ref(q.float(), k.float(), v.float(), sink=sink)[0]
        inputs = (q, k, v) if grad_on == "qkv" else (sink,)
        dout = torch.randn_like(out) * 0.25
        actual = torch.autograd.grad(out, inputs, dout)
        expected = torch.autograd.grad(ref, inputs, dout.float())
        for grad, target in zip(actual, expected):
            torch.testing.assert_close(grad, target, atol=0.01, rtol=0.02)
    else:
        with pytest.raises(NotImplementedError, match="sink"):
            aiter.flash_attn_func(q, k, v, sink_ptr=sink)


@pytest.mark.parametrize("enable_ck", [False, True])
@pytest.mark.parametrize("with_sink", [False, True])
@pytest.mark.parametrize(
    "d,dv,enable_opus",
    [(80, 80, False), (128, 128, False), (128, 128, True), (192, 128, False)],
)
def test_dense_empty_kv_gfx950(d, dv, enable_opus, with_sink, enable_ck, monkeypatch):
    """Check the public compatibility values, direct API and analytic gradients."""
    if get_gfx_runtime() != "gfx950" or not mha_ops._FLYDSL_AVAILABLE:
        pytest.skip("requires gfx950 dense FlyDSL")
    monkeypatch.setattr(mha_ops, "ENABLE_CK", enable_ck)
    monkeypatch.setenv("AITER_ENABLE_FMHA_OPUS", str(int(enable_opus)))
    monkeypatch.delenv("AITER_DISABLE_FMHA_OPUS", raising=False)
    q = torch.randn(2, 8, 4, d, device="cuda", dtype=dtypes.bf16, requires_grad=True)
    k = q.new_empty((2, 0, 2, d), requires_grad=True)
    v = q.new_empty((2, 0, 2, dv), requires_grad=True)
    sink = (
        torch.linspace(-1, 1, 4, device=q.device, requires_grad=True)
        if with_sink
        else None
    )
    out, lse = aiter.flash_attn_func(
        q, k, v, causal=True, sink_ptr=sink, return_lse=True
    )
    assert out.shape == (2, 8, 4, dv) and out.count_nonzero() == 0
    assert lse.shape == (2, 4, 8) and lse.dtype == torch.float32
    sink_only = enable_ck and enable_opus and with_sink
    if not enable_ck:
        assert lse.count_nonzero() == 0
    elif sink_only:
        torch.testing.assert_close(lse, sink[None, :, None].expand_as(lse))
    elif enable_opus or (d == 192 and not with_sink):
        assert torch.isneginf(lse).all()
    else:
        assert torch.isposinf(lse).all()

    dlse = torch.randn_like(lse)
    torch.autograd.backward((out, lse), (torch.ones_like(out), dlse))
    for x in (q, k, v):
        assert x.grad is not None and x.grad.count_nonzero() == 0
    if with_sink:
        expected = dlse.sum((0, 2)) if sink_only else torch.zeros_like(sink)
        torch.testing.assert_close(sink.grad, expected)

    direct, direct_lse, _, _ = aiter.mha_fwd(
        q.detach(),
        k.detach(),
        v.detach(),
        0.0,
        d**-0.5,
        True,
        -1,
        -1,
        0,
        True,
        False,
        sink_ptr=None if sink is None else sink.detach(),
    )
    assert direct.count_nonzero() == 0 and torch.isposinf(direct_lse).all()


@pytest.mark.parametrize("enable_ck", [False, True])
def test_dense_masked_rows_and_fp8_empty_kv_gfx950(enable_ck, monkeypatch):
    if get_gfx_runtime() != "gfx950" or not mha_ops._FLYDSL_AVAILABLE:
        pytest.skip("requires gfx950 dense FlyDSL")
    monkeypatch.setattr(mha_ops, "ENABLE_CK", enable_ck)
    q, k, v = torch.randn(3, 1, 8, 4, 64, device="cuda", dtype=dtypes.bf16)
    for sink in (None, torch.linspace(-1, 1, 4, device=q.device)):
        # Nonempty KV with bottom-right causal masking hides the first five rows.
        out, lse = aiter.flash_attn_func(
            q, k[:, :3], v[:, :3], causal=True, return_lse=True, sink_ptr=sink
        )
        assert out[:, :5].count_nonzero() == 0
        assert lse[:, :, 5:].isfinite().all()
        if sink is None:
            assert torch.isneginf(lse[:, :, :5]).all()
        else:
            torch.testing.assert_close(
                lse[:, :, :5], sink[None, :, None].expand(1, 4, 5)
            )

    scale = torch.tensor([0.25], device=q.device)
    out, lse = aiter.flash_attn_func(
        q.to(dtypes.fp8),
        k[:, :0].to(dtypes.fp8),
        v[:, :0].to(dtypes.fp8),
        return_lse=True,
        q_descale=scale,
        k_descale=scale,
        v_descale=scale,
    )
    assert out.count_nonzero() == 0 and torch.isneginf(lse).all()


def test_dense_fp8_ck_disabled_output(monkeypatch):
    """The CK-free per-tensor interface preserves its FP32 accumulator."""
    if get_gfx_runtime() != "gfx950" or not mha_ops._FLYDSL_AVAILABLE:
        pytest.skip("requires gfx950 dense FlyDSL")
    monkeypatch.setattr(mha_ops, "ENABLE_CK", False)
    torch.manual_seed(42)
    scales = [torch.tensor([x], device="cuda") for x in (0.125, 0.25, 0.0625)]
    qkv = [
        (torch.randn(2, s, h, 64, device="cuda") / scale).to(dtypes.fp8)
        for (s, h), scale in zip(((17, 4), (33, 2), (33, 2)), scales)
    ]
    out = mha_ops.flash_attn_fp8_pertensor_func(*qkv, *scales)
    ref = attention_ref(*(x.float() * s for x, s in zip(qkv, scales)))[0]
    assert out.dtype == torch.float32
    assert checkAllclose(ref, out, atol=0.005, rtol=0.01) == 0


@pytest.mark.parametrize("enable_ck", [True, False])
@pytest.mark.parametrize(
    "feature",
    [
        "mha",
        "gqa",
        "dropout",
        "sink",
        "bias",
        "broadcast_bias",
        "alibi",
        "causal_alibi",
        "window",
    ],
)
def test_dense_autograd_gfx950(feature, enable_ck, monkeypatch):
    """Compare output-only, LSE-only and combined gradients with FP32 autograd."""
    if get_gfx_runtime() != "gfx950" or not mha_ops._FLYDSL_AVAILABLE:
        pytest.skip("requires gfx950 dense FlyDSL")
    from aiter.ops.flydsl import fmha_kernels as fm
    from aiter.ops.flydsl.kernels import fmha_dense_bwd_gfx950 as general

    monkeypatch.setattr(mha_ops, "ENABLE_CK", enable_ck)
    torch.manual_seed(42)
    # Aligned D64 uses the tiled implementation. Odd lengths and unequal
    # head dimensions exercise the general backward and its tail masks.
    tiled = feature in ("mha", "gqa", "dropout")
    b, h, hk = 2, 4, 4 if feature == "mha" else 2
    sq, sk, d, dv = (32, 96, 64, 64) if tiled else (17, 23, 32, 24)
    causal = feature in ("causal_alibi", "broadcast_bias")
    window = (4, 2) if feature == "window" else (-1, -1)
    dropout = 0.25 if feature == "dropout" else 0.0

    def tensor(*shape, dtype=torch.float32):
        return (torch.randn(*shape, device="cuda", dtype=dtype) * 0.5).requires_grad_()

    q = tensor(b, sq, h, d, dtype=torch.bfloat16)
    k = tensor(b, sk, hk, d, dtype=torch.bfloat16)
    v = tensor(b, sk, hk, dv, dtype=torch.bfloat16)
    params = {}
    if feature == "sink":
        params["sink_ptr"] = tensor(h)
    elif feature == "bias":
        params["bias"] = tensor(b, h, sq, sk)
    elif feature == "broadcast_bias":
        params["bias"] = tensor(sq, sk)
    elif feature in ("alibi", "causal_alibi"):
        shape = (h,) if causal else (b, h)
        params["alibi_slopes"] = (
            torch.linspace(0.01, 0.1, b * h if not causal else h, device="cuda")
            .view(shape)
            .requires_grad_()
        )

    out, lse, scores = aiter.flash_attn_func(
        q,
        k,
        v,
        dropout_p=dropout,
        causal=causal,
        window_size=window,
        return_lse=True,
        return_attn_probs=True,
        **params,
    )
    mask = None
    if dropout:
        if enable_ck:
            assert scores.dtype == torch.uint8
            mask = ck_randval_to_dropout_mask(scores, dropout) >= 0
        else:
            assert scores.dtype == torch.float32
            mask = ~torch.signbit(scores)
        assert mask.any() and not mask.all()
    elif not enable_ck:
        assert scores is None

    inputs = [q, k, v, *params.values()]
    refs = [x.detach().float().requires_grad_() for x in inputs]
    ref_params = dict(zip(params, refs[3:]))
    bias = ref_params.get("bias")
    if "alibi_slopes" in ref_params:
        slopes = ref_params["alibi_slopes"].expand(b, h)
        # CK's vertical ALiBi uses the absolute key index. Shifting
        # every row by a constant would change LSE and its gradient.
        if causal:
            bias = slopes[:, :, None, None] * torch.arange(sk, device=q.device)
        else:
            bias = attn_bias_from_alibi_slopes(slopes, sq, sk)
    ref_out, _, ref_lse = attention_ref(
        *refs[:3],
        attn_bias=bias,
        sink=ref_params.get("sink_ptr"),
        causal=causal,
        window_size=window,
        dropout_p=dropout,
        dropout_mask=mask,
    )
    torch.testing.assert_close(out.float(), ref_out, atol=0.01, rtol=0.02)
    torch.testing.assert_close(lse, ref_lse, atol=1e-4, rtol=1e-4)

    dout = torch.randn_like(out) * 0.25
    dlse = torch.randn_like(lse) * 0.25

    def losses(o, l):
        output_loss = (o.float() * dout).sum()
        lse_loss = (l * dlse).sum()
        return output_loss, lse_loss, output_loss + lse_loss

    module, name = (fm, "_dense_tiled_bwd") if tiled else (general, "build_dense_bwd")
    for mode, loss, ref_loss in zip(
        ("out", "lse", "both"), losses(out, lse), losses(ref_out, ref_lse)
    ):
        with patch.object(module, name, wraps=getattr(module, name)) as backend:
            grads = torch.autograd.grad(loss, inputs, retain_graph=True)
            assert backend.called
        targets = torch.autograd.grad(
            ref_loss, refs, retain_graph=True, allow_unused=True
        )
        for param, grad, target in zip(("q", "k", "v", *params), grads, targets):
            if mode == "lse" and param == "v":
                assert target is None and grad.count_nonzero() == 0
                continue
            assert target is not None
            assert (
                checkAllclose(
                    target, grad.float(), atol=0.005, rtol=0.02, msg=f"{mode} d{param}"
                )
                == 0
            )


@pytest.mark.parametrize("grad_on", ["qkv", "sink"])
@pytest.mark.parametrize("d", [64, 128])
def test_flash_attn_varlen_func_sink_requires_grad_rejected(d, grad_on):
    """The public varlen API applies the same forward-only sink guard."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU to build q/k/v")
    nheads, nheads_k = 8, 2
    qkv_kw = {
        "device": "cuda",
        "dtype": dtypes.bf16,
        "requires_grad": grad_on == "qkv",
    }
    q = torch.randn(80, nheads, d, **qkv_kw)
    k = torch.randn(80, nheads_k, d, **qkv_kw)
    v = torch.randn(80, nheads_k, d, **qkv_kw)
    sink = torch.randn(
        nheads, device="cuda", dtype=torch.float32, requires_grad=grad_on == "sink"
    )
    cu = torch.tensor([0, 32, 80], dtype=torch.int32, device="cuda")
    with pytest.raises(NotImplementedError, match="varlen"):
        aiter.flash_attn_varlen_func(q, k, v, cu, cu, 48, 48, sink_ptr=sink)


# ---------------------------------------------------------------------------
# Sink forward dispatch: the fmha_v3_fwd ASM kernels take no sink arguments,
# so sink_ptr and sink_size must route to the dense fallback (mha_fwd).
# ---------------------------------------------------------------------------


def _sink_dispatch_param_names(fn_name):
    """Parameter names of an op stub in aiter.ops.mha (compile_ops hides them)."""
    for node in ast.parse(inspect.getsource(mha_ops)).body:
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            return [arg.arg for arg in node.args.args]
    raise LookupError(fn_name)


def _sink_dispatch_record(monkeypatch, asm_name, ck_name):
    """Wrap the ASM and CK entry points; return the calls each receives."""
    calls = {"asm": 0, "ck": []}
    asm_fn = getattr(mha_ops, asm_name)
    ck_fn = getattr(mha_ops, ck_name)
    ck_params = _sink_dispatch_param_names(ck_name)

    def asm_spy(*args, **kwargs):
        calls["asm"] += 1
        return asm_fn(*args, **kwargs)

    def ck_spy(*args, **kwargs):
        calls["ck"].append({**dict(zip(ck_params, args)), **kwargs})
        return ck_fn(*args, **kwargs)

    monkeypatch.setattr(mha_ops, asm_name, asm_spy)
    monkeypatch.setattr(mha_ops, ck_name, ck_spy)
    return calls


_SINK_DISPATCH_CASES = [
    ("none", "unbounded"),
    ("none", "covers_seq"),
    ("sink_ptr", "unbounded"),
    ("sink_ptr", "covers_seq"),
    ("sink_size", "covers_seq"),
]


@pytest.mark.parametrize("sink,window", _SINK_DISPATCH_CASES)
def test_flash_attn_func_sink_bypasses_v3_asm(sink, window, monkeypatch):
    """BF16 D128 calls that qualify for fmha_v3_fwd must bypass it with a sink.

    `sink="none"` is the control proving the shape takes the ASM path. A window
    covering the whole sequence is normalized to -1, so it is not SWA and does
    not exclude ASM on its own.
    """
    if get_gfx() not in ("gfx942", "gfx950"):
        pytest.skip("fmha_v3_fwd ASM kernels require gfx942/gfx950")
    batch_size, seqlen, nheads, nheads_k, hdim = 2, 256, 8, 2, 128
    if mha_ops._use_dense_flydsl():
        # Use a causal D128 shape in the ASM region of the gfx950 router.
        seqlen, nheads, nheads_k = 2048, 32, 8
    sink_size = 4 if sink == "sink_size" else 0
    left = -1 if window == "unbounded" else seqlen
    window_size = (left, 0, sink_size)

    torch.manual_seed(0)
    q = torch.randn(batch_size, seqlen, nheads, hdim, device="cuda", dtype=dtypes.bf16)
    k = torch.randn(
        batch_size, seqlen, nheads_k, hdim, device="cuda", dtype=dtypes.bf16
    )
    v = torch.randn_like(k)
    sink_ptr = (
        torch.randn(nheads, device="cuda", dtype=torch.float32)
        if sink == "sink_ptr"
        else None
    )

    calls = _sink_dispatch_record(monkeypatch, "fmha_v3_fwd", "mha_fwd")
    out = aiter.flash_attn_func(
        q, k, v, causal=True, window_size=window_size, sink_ptr=sink_ptr
    )
    assert torch.isfinite(out).all()

    if sink == "none":
        assert calls["asm"] == 1 and not calls["ck"]
        return
    assert calls["asm"] == 0, "sink call was dispatched to fmha_v3_fwd ASM"
    assert len(calls["ck"]) == 1
    ck_args = calls["ck"][0]
    assert ck_args["window_size_left"] == -1
    assert ck_args["sink_size"] == sink_size
    if sink_ptr is None:
        assert ck_args["sink_ptr"] is None
    else:
        assert torch.equal(ck_args["sink_ptr"], sink_ptr)
