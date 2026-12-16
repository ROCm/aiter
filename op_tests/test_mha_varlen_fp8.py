# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import contextlib
import itertools
import math

import numpy as np
import pandas as pd
import pytest
import torch

import aiter
import aiter.ops.mha as mha_ops
from aiter import dtypes, per_tensor_quant
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.mha import _flash_attn_varlen_forward
from aiter.test_common import benchmark as benchmark_args
from aiter.test_common import checkAllclose, run_perftest
from aiter.test_mha_common import (
    attention_ref,
    generate_qkv,
    generate_random_padding_mask,
    run_fp8_mha_or_skip,
)

benchmark = {}


def run_ck(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    min_seqlen_q,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    q_descale=None,
    k_descale=None,
    v_descale=None,
    return_lse=False,
):
    if q.dtype == dtypes.fp8 and k.dtype == dtypes.fp8 and v.dtype == dtypes.fp8:
        if return_lse:

            def run_fp8_lse():
                out, lse, _, _ = _flash_attn_varlen_forward(
                    q,
                    k,
                    v,
                    cu_seqlens_q,
                    cu_seqlens_k,
                    None,
                    None,
                    max_seqlen_q,
                    max_seqlen_k,
                    min_seqlen_q,
                    0.0,
                    q.shape[-1] ** -0.5,
                    causal=causal,
                    logits_soft_cap=0.0,
                    window_size_left=int(window_size[0]),
                    window_size_right=int(window_size[1]),
                    sink_size=0,
                    bias=None,
                    alibi_slopes=None,
                    q_descale=q_descale,
                    k_descale=k_descale,
                    v_descale=v_descale,
                    return_lse=True,
                    return_softmax=False,
                )
                return out, lse

            return run_perftest(run_fp8_lse)
        return run_perftest(
            aiter.flash_attn_varlen_fp8_pertensor_func,
            q,
            k,
            v,
            q_descale,
            k_descale,
            v_descale,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            min_seqlen_q,
            causal=causal,
            window_size=window_size,
        )
    else:
        return run_perftest(
            aiter.flash_attn_varlen_func,
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            min_seqlen_q=min_seqlen_q,
            dropout_p=0.0,
            causal=causal,
            window_size=window_size,
            bias=None,
            alibi_slopes=None,
            deterministic=True,
            return_lse=False,
            return_attn_probs=False,
        )


# @pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("local", [False])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("min_seqlen_q", [0])
@pytest.mark.parametrize("batch_size", [1, 8])
@pytest.mark.parametrize("nheads, nheads_k", [(8, 1), (40, 8), (32, 8), (5, 1)])
@pytest.mark.parametrize(
    "d,d_v",
    [
        (128, 128),
        (192, 128),
        (128, 64),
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
        # (512, 256),
        (1024, 1024),
        (1023, 1024),
        (1024, 1023),
        (2048, 2048),
        (4096, 4096),
    ],
)
def test_flash_attn_varlen_output(
    batch_size,
    nheads,
    nheads_k,
    seqlen_q,
    seqlen_k,
    d,
    d_v,
    min_seqlen_q,
    causal,
    local,
    return_lse=False,
):
    torch.random.manual_seed(0)
    torch.cuda.empty_cache()
    window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))
    dtype = torch.bfloat16
    quant_dtype = dtypes.fp8

    q_pad = torch.rand(batch_size, seqlen_q, nheads, d, device="cuda", dtype=dtype)
    k_pad = torch.rand(
        batch_size,
        seqlen_k,
        nheads_k,
        d,
        device="cuda",
        dtype=dtype,
    )
    v_pad = torch.rand(
        batch_size,
        seqlen_k,
        nheads_k,
        d_v,
        device="cuda",
        dtype=dtype,
    )

    query_padding_mask = generate_random_padding_mask(
        seqlen_q, batch_size, "cuda", mode="random"
    )
    key_padding_mask = generate_random_padding_mask(
        seqlen_k, batch_size, "cuda", mode="random"
    )

    (
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        q_pad,
        k_pad,
        v_pad,
        _,
        _,
        _,
    ) = generate_qkv(
        q_pad, k_pad, v_pad, query_padding_mask, key_padding_mask, kvpacked=False
    )

    q.requires_grad_(False)
    k.requires_grad_(False)
    v.requires_grad_(False)

    q_quant, q_descale = per_tensor_quant(q, quant_dtype=quant_dtype)
    k_quant, k_descale = per_tensor_quant(k, quant_dtype=quant_dtype)
    v_quant, v_descale = per_tensor_quant(v, quant_dtype=quant_dtype)

    quant_result, us_quant_fwd = run_fp8_mha_or_skip(
        lambda: run_ck(
            q_quant,
            k_quant,
            v_quant,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            min_seqlen_q,
            causal,
            window_size,
            q_descale,
            k_descale,
            v_descale,
            return_lse,
        )
    )
    if return_lse:
        out, lse = quant_result
    else:
        out = quant_result

    out_ref, us_fwd = run_ck(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        min_seqlen_q,
        causal,
        window_size,
    )

    abs_diff = (out - out_ref).abs()
    max_diff = abs_diff.max().item()

    # calculate nrms
    square_diff = (abs_diff / out_ref.abs()).pow(2)
    square_diff = torch.where(out_ref == 0.0, 1.0, square_diff)
    max_item = max(out.abs().max().item(), out_ref.abs().max().item(), 10**-7)
    nrms = square_diff.sum().sqrt() / (math.sqrt(out_ref.numel()) * max_item)

    print(f"Output nrms: {nrms}")
    print(f"Output max diff: {max_diff}")
    assert max_diff < 0.055

    if return_lse:
        q_dequant = q_quant.float() * q_descale
        k_dequant = k_quant.float() * k_descale
        v_dequant = v_quant.float() * v_descale
        lse_ref_parts = []
        for i in range(len(cu_seqlens_q) - 1):
            q_start, q_end = cu_seqlens_q[i : i + 2].tolist()
            k_start, k_end = cu_seqlens_k[i : i + 2].tolist()
            _, _, lse_ref_part = attention_ref(
                q_dequant[q_start:q_end].unsqueeze(0),
                k_dequant[k_start:k_end].unsqueeze(0),
                v_dequant[k_start:k_end].unsqueeze(0),
                causal=causal,
                window_size=window_size,
                upcast=True,
            )
            lse_ref_parts.append(lse_ref_part.squeeze(0))
        lse_ref = torch.cat(lse_ref_parts, dim=1)
        finite = torch.isfinite(lse_ref)
        assert torch.equal(torch.isneginf(lse), torch.isneginf(lse_ref))
        lse_max_diff = (lse[finite] - lse_ref[finite]).abs().max().item()
        print(f"LSE max diff: {lse_max_diff}")
        assert lse_max_diff < 0.01
        benchmark["lse_max_diff"] = lse_max_diff

    fwd_flop = 0
    dtype_bytes = torch.finfo(dtype).bits // 8
    quant_dtype_bytes = torch.finfo(quant_dtype).bits // 8
    fwd_num_bytes = 0
    quant_fwd_num_bytes = 0
    for i in range(len(cu_seqlens_q) - 1):
        real_seqlen_q = cu_seqlens_q[i + 1].item() - cu_seqlens_q[i].item()
        real_seqlen_k = cu_seqlens_k[i + 1].item() - cu_seqlens_k[i].item()
        fwd_flop = (
            fwd_flop
            + nheads * 2 * real_seqlen_q * real_seqlen_k * d
            + nheads * 2 * real_seqlen_q * real_seqlen_k * d_v
        )
        fwd_num_bytes = fwd_num_bytes + nheads * dtype_bytes * (
            real_seqlen_q * d
            + real_seqlen_k * d
            + real_seqlen_k * d_v
            + real_seqlen_q * d_v
        )
        quant_fwd_num_bytes = fwd_num_bytes + nheads * quant_dtype_bytes * (
            real_seqlen_q * d
            + real_seqlen_k * d
            + real_seqlen_k * d_v
            + real_seqlen_q * d_v
        )

    benchmark["quant_fwd_us"] = us_quant_fwd
    benchmark["quant_fwd_tflops"] = (fwd_flop) / 1.0e6 / us_quant_fwd
    benchmark["quant_fwd_gb_per_sec"] = (quant_fwd_num_bytes) / 1.0e3 / us_quant_fwd
    benchmark["fwd_us"] = us_fwd
    benchmark["fwd_tflops"] = (fwd_flop) / 1.0e6 / us_fwd
    benchmark["fwd_gb_per_sec"] = (fwd_num_bytes) / 1.0e3 / us_fwd


# ---------------------------------------------------------------------------------
# Options of the fp8 forward. On gfx950 the FlyDSL kernel
# (aiter/ops/flydsl/kernels/fp8_pertensor_fwd_gfx950.py) takes every fp8 call that
# went to the CK fp8bf16 kernels. CK has no fp8 kernel for a bias, ALiBi, dropout,
# paged K / V or an LSE with a mask, so the reference is fp32 torch with CK's rules
# for the mask, ALiBi and the dropout bytes, not another aiter kernel.
# ---------------------------------------------------------------------------------
FP8_OPTION_GFX = ["gfx950"]
FP8_OPTIONS = [
    "window_lse",
    "padded",
    "zero_tensors",
    "no_descale",
    "head_descale",
    "sink_tokens",
    "bias",
    "soft_cap_bias",
    "alibi",
    "block_table_16",
    "block_table_256",
    "dropout",
]
# (batch, heads, kv heads, seqlen_q, seqlen_k, d, d_v). The second has more 64-row
# workgroups than an MI355X has CUs, so it runs the 128-row tiles; the third has head
# dims that are not multiples of 8.
FP8_OPTION_SHAPES = [
    (3, 4, 2, 300, 300, 128, 128),
    (2, 40, 8, 1024, 1100, 64, 64),
    (3, 6, 3, 200, 260, 100, 60),
]
# The probabilities go to fp8 for the second GEMM (3 mantissa bits). With normal
# inputs the output error is 0.08 at most and 2% rms on MI355X; an option that is
# not applied is 15% rms or more.
FP8_OPTION_ATOL = 0.12
FP8_OPTION_RTOL = 0.05
FP8_OPTION_RMS = 0.035


def fp8_mask_ref(sq, sk, causal, left, right, sink, max_seqlen_k, device):
    """CK's bottom-right mask of one sequence (block_masking.hpp): bool [sq, sk],
    or None for no mask."""
    left = -1 if left < 0 or left >= max_seqlen_k else left
    right = -1 if right < 0 or right >= max_seqlen_k else right
    if causal:
        right = 0
    if left < 0 and right < 0:
        return None
    i = torch.arange(sq, device=device)[:, None]
    j = torch.arange(sk, device=device)[None, :]
    x = 1 + (right if right >= 0 else sq - 1) + sk - sq
    y = 1 + (left if left >= 0 else sk - 1) + sq - sk
    vis = (j >= i - y + 1) & (j < torch.clamp(i + x, max=sk))
    if sink > 0 and left >= 0:
        # IsOutOfSinkBound: the first keys stay visible left of a left bound.
        vis = vis | ((j < sink) & (j < i + x) & (y < sq) & (i < sk))
    return vis


def fp8_dropout_bytes_ref(seed, offset, index, sq, sk, device):
    """CK's dropout bytes of sequence-head ``index`` = batch * heads + head
    (block_dropout.hpp, philox_rand.hpp): uint8 [sq, sk]."""
    u = np.uint64
    m32, s32 = u(0xFFFFFFFF), u(32)
    m = np.arange(sq, dtype=np.uint64)[:, None] + u(0) * np.arange(sk, dtype=np.uint64)
    n = np.arange(sk, dtype=np.uint64)[None, :] + u(0) * m
    lane = n % u(32) + ((m % u(16)) // u(8)) * u(32)
    byte = (m % u(32)) // u(16) * u(8) + m % u(8)
    ctr = u(offset) + u(index * 64) + lane
    c = [ctr & m32, ctr >> s32, m // u(32), n // u(32)]
    key = [u(seed) & m32, u(seed) >> s32]
    with np.errstate(over="ignore"):
        for r in range(7):
            p0 = u(0xD2511F53) * c[0]
            p1 = u(0xCD9E8D57) * c[2]
            c = [
                (p1 >> s32) ^ c[1] ^ key[0],
                p1 & m32,
                (p0 >> s32) ^ c[3] ^ key[1],
                p0 & m32,
            ]
            if r < 6:
                key = [(key[0] + u(0x9E3779B9)) & m32, (key[1] + u(0xBB67AE85)) & m32]
    word = np.choose((byte // u(4)).astype(np.int64), c)
    out = (word >> (u(8) * (byte % u(4)))) & u(0xFF)
    return torch.from_numpy(out.astype(np.uint8)).to(device)


def fp8_attention_ref(
    q,
    k,
    v,
    descales,
    lens_q,
    lens_k,
    start_q,
    start_k,
    softmax_scale,
    max_seqlen_k,
    causal=False,
    window=(-1, -1, 0),
    cap=0.0,
    sink_ptr=None,
    bias=None,
    alibi=None,
    keep=None,
    keep_scale=1.0,
):
    """fp32 reference of the fp8 forward on packed tensors.

    ``descales``: three tensors of one element or [batch, kv heads] (None is 1).
    ``lens_*`` are the lengths and ``start_*`` the first rows of the sequences.
    ``bias`` [rows, keys]; ``alibi`` [heads] or [batch, heads]; ``keep`` bool
    [heads, rows, keys] with ``keep_scale`` = 1 / (1 - p): the dropout.
    Returns (out [rows, heads, d_v], 0 in the rows of no sequence; lse [heads, rows]).
    """
    dev = q.device
    hq, hk = q.shape[1], k.shape[1]
    out = torch.zeros(q.shape[0], hq, v.shape[-1], dtype=torch.float32, device=dev)
    lse = torch.full((hq, q.shape[0]), float("-inf"), dtype=torch.float32, device=dev)

    def scaled(x, d, b, lo, hi):
        if d is None:
            return x[lo:hi].float()
        d = d.to(dev).float()
        return x[lo:hi].float() * (d[b][None, :, None] if d.dim() == 2 else d)

    left, right, sink = window
    for b, (sq, sk) in enumerate(zip(lens_q, lens_k, strict=True)):
        q0, k0 = int(start_q[b]), int(start_k[b])
        if sq == 0 or sk == 0:
            continue
        qd, kd, vd = descales
        if qd is not None and qd.dim() == 2:
            qd = qd.repeat_interleave(hq // hk, dim=1)
        qi = scaled(q, qd, b, q0, q0 + sq)
        ki = scaled(k, kd, b, k0, k0 + sk).repeat_interleave(hq // hk, dim=1)
        vi = scaled(v, vd, b, k0, k0 + sk).repeat_interleave(hq // hk, dim=1)
        z = torch.einsum("qhd,khd->hqk", qi, ki) * softmax_scale
        # CK has no kernel with a cap and a bias; the FlyDSL kernel caps, then adds.
        if cap > 0:
            z = cap * torch.tanh(z / cap)
        if bias is not None:
            z = z + bias[q0 : q0 + sq, :sk].float()[None]
        elif alibi is not None:
            slope = (alibi[b] if alibi.dim() == 2 else alibi).float()[:, None, None]
            i = torch.arange(sq, device=dev)[:, None].float()
            j = torch.arange(sk, device=dev)[None, :].float()
            wl = -1 if left < 0 or left >= max_seqlen_k else left
            wr = -1 if right < 0 or right >= max_seqlen_k else right
            if wl < 0 and (causal or wr == 0):
                z = z + slope * j  # block_position_encoding.hpp, VERTICAL
            else:
                z = z - slope * (i + sk - sq - j).abs()  # FROM_BOTTOM_RIGHT
        vis = fp8_mask_ref(sq, sk, causal, left, right, sink, max_seqlen_k, dev)
        if vis is not None:
            z = z.masked_fill(~vis[None], float("-inf"))
        if sink_ptr is not None:
            extra = sink_ptr.float()[:, None, None].expand(-1, sq, 1)
            z = torch.cat([z, extra], dim=-1)
        lse[:, q0 : q0 + sq] = torch.logsumexp(z, dim=-1)
        p = torch.softmax(z, dim=-1).nan_to_num_(0.0)[..., :sk]
        if keep is not None:
            p = p * keep[:, q0 : q0 + sq, :sk].float() * keep_scale
        out[q0 : q0 + sq] = torch.einsum("hqk,khd->qhd", p, vi)
    return out, lse


def fp8_pages(k, v, lens_k, start_k, page):
    """K / V of packed sequences as pages [blocks, page, kv heads, dim] in a random
    order, with unused pages between them, and the block table [batch, blocks]."""
    blocks = [(n + page - 1) // page for n in lens_k]
    total = sum(blocks) + 3
    order = torch.randperm(total)
    table = torch.zeros(len(lens_k), max(blocks), dtype=torch.int32)
    kp = torch.zeros(total, page, *k.shape[1:], dtype=k.dtype, device=k.device)
    vp = torch.zeros(total, page, *v.shape[1:], dtype=v.dtype, device=v.device)
    used = 0
    for b, n in enumerate(lens_k):
        for i in range(blocks[b]):
            blk = int(order[used])
            used += 1
            table[b, i] = blk
            lo = int(start_k[b]) + i * page
            m = min(page, n - i * page)
            kp[blk, :m] = k[lo : lo + m]
            vp[blk, :m] = v[lo : lo + m]
    return kp, vp, table.to(k.device)


@contextlib.contextmanager
def fp8_no_ck(names):
    """Fail the call if the dispatcher sends it to a CK entry."""

    def refuse(*args, **kwargs):
        raise AssertionError("the fp8 call went to a CK kernel")

    saved = {n: getattr(mha_ops, n) for n in names}
    for n in names:
        setattr(mha_ops, n, refuse)
    try:
        yield
    finally:
        for n, f in saved.items():
            setattr(mha_ops, n, f)


def fp8_option_case(option, lens_q, lens_k, nheads, nheads_k, d, d_v, causal):
    """Inputs of one option: packed e4m3fn Q / K / V with their descales, the row
    layout, the arguments of the forward and of the reference."""
    dev = "cuda"
    batch = len(lens_q)
    padded = option in ("padded", "zero_tensors")
    # Padded sequences: rows after the length of a sequence that no result can use.
    phys_q = [n + 5 + b for b, n in enumerate(lens_q)] if padded else lens_q
    phys_k = [n + 9 + 2 * b for b, n in enumerate(lens_k)] if padded else lens_k

    def cumulative(lens):
        return torch.tensor([0, *np.cumsum(lens).tolist()], dtype=torch.int32).to(dev)

    # Normal inputs (4x on Q for the soft cap, so the cap is reached): the attention
    # of a row is peaked, and a mask, a bias or a row offset that is wrong shows.
    q = torch.randn(sum(phys_q), nheads, d, device=dev)
    if option == "soft_cap_bias":
        q = q * 4.0
    k = torch.randn(sum(phys_k), nheads_k, d, device=dev)
    v = torch.randn(sum(phys_k), nheads_k, d_v, device=dev)
    q, q_descale = per_tensor_quant(q, quant_dtype=dtypes.fp8)
    k, k_descale = per_tensor_quant(k, quant_dtype=dtypes.fp8)
    v, v_descale = per_tensor_quant(v, quant_dtype=dtypes.fp8)
    descales = [q_descale, k_descale, v_descale]
    if option == "no_descale":
        descales = [None, None, None]
    elif option == "head_descale":
        # A different value for each (batch, kv head).
        f = torch.linspace(0.5, 2.0, batch * nheads_k, device=dev)
        descales = [s * f.reshape(batch, nheads_k) for s in descales]
    case = {
        "q": q,
        "k": k,
        "v": v,
        "descales": descales,
        "lens_q": lens_q,
        "lens_k": lens_k,
        "cu_q": cumulative(lens_q),
        "cu_k": cumulative(lens_k),
        "start_q": cumulative(phys_q),
        "start_k": cumulative(phys_k),
        "padded": padded,
    }
    max_k = max(lens_k)
    fwd = {"window": (-1, -1, 0)}  # arguments of the forward
    ref = {}  # the same options for the reference
    # A window also keeps the call off the ASM v3 kernels (head dim 128 with a
    # power-of-2 GQA ratio), which on gfx950 read only element [0, 0] of a
    # [batch, kv heads] descale.
    if option in ("window_lse", "bias", "padded", "zero_tensors", "head_descale"):
        fwd["window"] = (64, 0 if causal else 16, 0)
    elif option == "sink_tokens":
        fwd["window"] = (64, 0 if causal else 16, 8)
    if option in ("bias", "soft_cap_bias"):
        # Wider than the keys of a row, as a view of a larger tensor.
        fwd["bias"] = torch.randn(q.shape[0], max_k + 3, device=dev)[:, :max_k]
        ref["bias"] = fwd["bias"]
    if option == "soft_cap_bias":
        fwd["logits_soft_cap"] = 5.0
        ref["cap"] = 5.0
    if option == "alibi":
        fwd["alibi_slopes"] = torch.rand(batch, nheads, device=dev) * 0.05 + 0.01
        ref["alibi"] = fwd["alibi_slopes"]
    if option.startswith("block_table"):
        page = int(option.rsplit("_", 1)[1])
        case["kp"], case["vp"], fwd["block_table"] = fp8_pages(
            k, v, lens_k, case["start_k"], page
        )
    if option == "dropout":
        fwd["dropout_p"] = 0.25
    return case, fwd, ref


@benchmark_args()
def test_fp8_varlen_option(
    option, batch_size, nheads, nheads_k, seqlen_q, seqlen_k, d, d_v, causal
):
    torch.random.manual_seed(0)
    # A different length for each sequence; the first has the full length.
    lens_q = [max(1, seqlen_q - 61 * b) for b in range(batch_size)]
    lens_k = [max(1, seqlen_k - 43 * b) for b in range(batch_size)]
    case, fwd, ref_kw = fp8_option_case(
        option, lens_q, lens_k, nheads, nheads_k, d, d_v, causal
    )
    q, k, v = case["q"], case["k"], case["v"]
    window = fwd["window"]
    dropout_p = fwd.get("dropout_p", 0.0)
    scale = d**-0.5
    rows = torch.zeros(q.shape[0], dtype=torch.bool, device=q.device)
    for b, n in enumerate(lens_q):
        rows[int(case["start_q"][b]) : int(case["start_q"][b]) + n] = True
    # A preallocated output with a sentinel: a row that the kernel must not write
    # keeps it, and a row that it must write and does not fails the comparison.
    out_buf = torch.full(
        (q.shape[0], nheads, d_v), float("nan"), dtype=dtypes.bf16, device=q.device
    )

    def run_flydsl():
        with fp8_no_ck(["mha_varlen_fwd", "mha_fwd"]):
            return _flash_attn_varlen_forward(
                q,
                case.get("kp", k),
                case.get("vp", v),
                case["cu_q"],
                case["cu_k"],
                case["start_q"] if case["padded"] else None,
                case["start_k"] if case["padded"] else None,
                max(lens_q),
                max(lens_k),
                0,
                dropout_p,
                scale,
                causal=causal,
                logits_soft_cap=fwd.get("logits_soft_cap", 0.0),
                window_size_left=window[0],
                window_size_right=window[1],
                sink_size=window[2],
                bias=fwd.get("bias"),
                alibi_slopes=fwd.get("alibi_slopes"),
                q_descale=case["descales"][0],
                k_descale=case["descales"][1],
                v_descale=case["descales"][2],
                return_lse=True,
                return_softmax=dropout_p > 0.0,
                block_table=fwd.get("block_table"),
                out=out_buf,
                zero_tensors=option == "zero_tensors",
            )

    candidates = {"flydsl": run_flydsl}
    flops = sum(
        2 * nheads * sq * sk * (d + d_v) for sq, sk in zip(lens_q, lens_k, strict=True)
    )
    nbytes = (
        q[rows].numel()
        + sum(lens_k) * nheads_k * (d + d_v)
        + int(rows.sum()) * nheads * d_v * 2
    )
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        out_buf.fill_(float("nan"))
        (out, lse, randval, rng_state), us = run_perftest(fn)
        if dropout_p > 0.0:
            # The bytes of the dropout are CK's, for the seed and offset returned.
            seed, offset = (int(x) % 2**64 for x in rng_state.tolist())
            want = torch.zeros_like(randval)
            seen = torch.zeros_like(randval, dtype=torch.bool)
            for b, (sq, sk) in enumerate(zip(lens_q, lens_k, strict=True)):
                q0 = int(case["start_q"][b])
                vis = fp8_mask_ref(sq, sk, causal, *window, max(lens_k), q.device)
                for h in range(nheads):
                    want[h, q0 : q0 + sq, :sk] = fp8_dropout_bytes_ref(
                        seed, offset, b * nheads + h, sq, sk, q.device
                    )
                    seen[h, q0 : q0 + sq, :sk] = True if vis is None else vis
            assert torch.equal(randval[seen], want[seen]), f"{name}: dropout bytes"
            ref_kw["keep"] = want <= math.floor((1.0 - dropout_p) * 255.0)
            ref_kw["keep_scale"] = 1.0 / (1.0 - dropout_p)
        ref, lse_ref = fp8_attention_ref(
            q,
            k,
            v,
            case["descales"],
            lens_q,
            lens_k,
            case["start_q"],
            case["start_k"],
            scale,
            max(lens_k),
            causal=causal,
            window=window,
            **ref_kw,
        )
        got = out.to(dtypes.fp32)
        if option == "no_descale":
            # Without descales the values are those of the e4m3fn bytes.
            peak = ref.abs().max()
            got, ref = got / peak, ref / peak
        err = checkAllclose(
            ref[rows],
            got[rows],
            rtol=FP8_OPTION_RTOL,
            atol=FP8_OPTION_ATOL,
            msg=f"{name} {option}: ",
        )
        assert err == 0, f"{name} {option}: {err:.2%} of elements outside rtol/atol"
        rms = ((got[rows] - ref[rows]).pow(2).mean() / ref[rows].pow(2).mean()).sqrt()
        assert rms < FP8_OPTION_RMS, f"{name} {option}: rms error {rms.item():.4f}"
        if case["padded"]:
            # zero_tensors clears the rows of no sequence; else they are not written.
            pad = out[~rows].float()
            if option == "zero_tensors":
                assert bool((pad == 0).all()), f"{name}: padding rows are not 0"
                assert bool(torch.isneginf(lse[:, ~rows]).all())
            else:
                assert bool(pad.isnan().all()), f"{name}: padding rows were written"
        # A row with no visible key has LSE = -inf.
        lse_got, lse_want = lse[:, rows], lse_ref[:, rows]
        finite = torch.isfinite(lse_want)
        assert torch.equal(torch.isfinite(lse_got), finite), f"{name} {option}: LSE"
        lse_err = (lse_got - lse_want)[finite].abs()
        if option == "no_descale":
            lse_err = lse_err / lse_want[finite].abs().clamp_min(1.0)
        assert lse_err.max().item() < 0.01, f"{name} {option}: LSE {lse_err.max()}"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


# main() runs the sweep and prints its table; pytest runs it one case at a time.
test_fp8_varlen_option.__test__ = False


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("shape", FP8_OPTION_SHAPES)
@pytest.mark.parametrize("option", FP8_OPTIONS)
def test_fp8_varlen_options(option, shape, causal):
    if get_gfx_runtime() not in FP8_OPTION_GFX:
        pytest.skip(f"fp8 forward options: no kernel on {get_gfx_runtime()}")
    test_fp8_varlen_option(option, *shape, causal)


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
    default=5,
    help="""Number of heads. Default is 5.
    e.g.: -n 8""",
)
parser.add_argument(
    "-nk",
    "--nheads_k",
    type=int,
    default=-1,
    help="""Number of heads. -1 means equal to n (nheads).
    e.g.: -nk 1""",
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
    default=-1,
    help="""Sequence length for key. -1 means equal to q (seqlen_q).
    e.g.: -k 1024""",
)
parser.add_argument(
    "-d",
    "--d_qk",
    type=int,
    default=128,
    help="""Dimension of query and key. Default is 128.
    e.g.: -d 128""",
)
parser.add_argument(
    "-dv",
    "--d_v",
    type=int,
    default=-1,
    help="""Dimension of query and key. -1 means equal to d (d_qk).
    e.g.: -dv 128""",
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
    action="store_true",
    help="""Causal attention. Default is False.
    -c or --causal    # enable causal attention""",
)
parser.add_argument(
    "-l",
    "--local",
    action="store_true",
    help="""Local attention. Default is False.
    -l or --local    # enable local attention""",
)
parser.add_argument(
    "--lse",
    action="store_true",
    help="Request and verify log-sum-exp output.",
)
parser.add_argument(
    "--fp8_option",
    type=str,
    nargs="*",
    choices=FP8_OPTIONS,
    default=FP8_OPTIONS,
    help="""Options of the fp8 forward to check on gfx950. Default is all.
    e.g.: --fp8_option bias dropout""",
)
parser.add_argument(
    "--fp8_option_shape",
    type=dtypes.str2tuple,
    nargs="*",
    default=FP8_OPTION_SHAPES,
    help="""Shapes of the fp8 option check:
    batch,heads,kv_heads,seqlen_q,seqlen_k,d,d_v
    e.g.: --fp8_option_shape 3,4,2,300,300,128,128""",
)


def main():
    args = parser.parse_args()

    nheads_k = args.nheads_k if args.nheads_k > 0 else args.nheads
    seqlen_k = args.seqlen_k if args.seqlen_k > 0 else args.seqlen_q
    d_v = args.d_v if args.d_v > 0 else args.d_qk

    collected = []
    test_flash_attn_varlen_output(
        args.batch_size,
        args.nheads,
        nheads_k,
        args.seqlen_q,
        seqlen_k,
        args.d_qk,
        d_v,
        args.min_seqlen_q,
        args.causal,
        args.local,
        args.lse,
    )
    collected.append(benchmark)

    df = pd.DataFrame(collected)
    aiter.logger.info(f"mha summary:\n{df}")

    if get_gfx_runtime() not in FP8_OPTION_GFX:
        aiter.logger.warning(
            "fp8 forward options: no kernel on %s; skipping", get_gfx_runtime()
        )
        return
    rows = [
        test_fp8_varlen_option(option, *shape, causal)
        for option, shape, causal in itertools.product(
            args.fp8_option, args.fp8_option_shape, [False, True]
        )
    ]
    aiter.logger.info(
        "fp8 varlen forward options summary (markdown):\n%s",
        pd.DataFrame(rows).to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
